"""Compare uncertainty-set inclusion with decision-regret coverage.

Using the fixed small-instance split and ``GLOBAL_SEED``, this runner evaluates
the SPO+ conformal regret set alongside three conformal Cost-RO baselines:
Residual-L2, contextual Box, and KNN-Ellipsoid.  The value predictor and all
auxiliary uncertainty models are fitted on training data; separate calibration
scores determine a split-conformal threshold for each method and alpha; the
held-out test split supplies parameter-inclusion and realized-regret evidence.

Work is checkpointed as one atomic CSV per method-alpha pair.  On resume, an
existing shard is accepted only after schema, population, sample-ID, and solver
validation.  The SPO+ shard is derived from the exhaustively validated
small-instance results, whereas each Cost-RO decision receives a fresh
full-uncertainty-set regret-oracle certificate.  Complete runs are merged,
revalidated, and converted into the two coverage tables used by the manuscript.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from codes.config import GLOBAL_SEED, VALIDATION_CONFIG, ExperimentConfig
from codes.experiment_common import conformal_threshold
from codes.fk_baseline_rr_gurobi import (
    BaselineRegretOracle,
    ContextualBoxSet,
    KNNEllipsoidSet,
    ResidualL2Set,
    SetSpec,
)
from codes.fk_cost_ro_gurobi import (
    CostROResult,
    solve_contextual_box_cost_ro,
    solve_knn_ellipsoid_cost_ro,
    solve_residual_l2_cost_ro,
)
from codes.fk_predictors import (
    FittedKNNStatistics,
    KNNStatistics,
    fit_box_scale_model,
    fit_predictor,
    knn_mahalanobis_score,
)
from codes.fractional_knapsack import (
    FractionalKnapsackSplit,
    decision_feasibility_residual,
    generate_splits,
    solve_fk_lp,
)
from codes.set_coverage_reporting import (
    RAW_COLUMNS,
    SET_COVERAGE_ALPHAS,
    SET_COVERAGE_METHODS,
    aggregate_set_coverage,
    build_set_coverage_tables,
    validate_set_coverage_frame,
)


FORMAL_CONFIG = VALIDATION_CONFIG
SET_COVERAGE_OUTPUT_ROOT = Path("codes/results/section6_set_coverage")
FORMAL_VALIDATION_SOURCE = Path(
    "codes/results/section6_full_action/raw/validation.csv"
)
FORMAL_OUTPUT = SET_COVERAGE_OUTPUT_ROOT / "raw" / "set_coverage.csv"
SUPPORT_UPPER = -1e-6
METHOD_TO_SCORE = {
    "Residual-L2 Cost-RO": "Residual-L2",
    "Contextual Box Cost-RO": "Box",
    "KNN-Ellipsoid Cost-RO": "KNN-Ellipsoid",
}


@dataclass(frozen=True)
class PreparedSetCoverage:
    """Immutable fitted state and calibration evidence shared across shards.

    Predictions, contextual box scales, KNN statistics, hindsight objectives,
    nonconformity scores, and per-alpha thresholds are computed once from the
    same deterministic split.  Reusing this bundle across baseline shards keeps
    comparisons paired by test context without any refitting on calibration or
    test observations.
    """

    train: FractionalKnapsackSplit
    calibration: FractionalKnapsackSplit
    test: FractionalKnapsackSplit
    calibration_predictions: np.ndarray
    test_predictions: np.ndarray
    calibration_box_scales: np.ndarray
    test_box_scales: np.ndarray
    knn_cache: FittedKNNStatistics
    calibration_knn: tuple[KNNStatistics, ...]
    hindsight_objectives: np.ndarray
    scores: dict[str, np.ndarray]
    thresholds: dict[str, dict[float, float]]


def _within(lhs: float, rhs: float) -> bool:
    """Compare a realized quantity with a bound at reporting tolerance."""
    return bool(lhs <= rhs + 1e-6 * max(1.0, abs(rhs)))


def prepare_set_coverage(
    config: ExperimentConfig = FORMAL_CONFIG,
    *,
    n_test: int | None = None,
) -> PreparedSetCoverage:
    """Prepare training-only models and baseline conformal calibration scores.

    The configured predictor is fitted once on ``train``.  Absolute training
    residuals fit the contextual box-scale models, and training features and
    costs fit the 100-neighbor covariance cache.  Calibration observations then
    produce Residual-L2, standardized Box, and local Mahalanobis scores, whose
    exact split-conformal order statistics define every baseline threshold.

    ``n_test`` may select a deterministic prefix for non-formal diagnostics;
    calibration always uses the full configured calibration split.
    """
    if config.alphas != SET_COVERAGE_ALPHAS:
        raise ValueError("set coverage requires the five prescribed alpha levels")
    count = config.n_test if n_test is None else n_test
    if not isinstance(count, int) or count <= 0 or count > config.n_test:
        raise ValueError("n_test must be a positive test-prefix length")
    train, calibration, test = generate_splits(config, seed=GLOBAL_SEED)
    predictor = fit_predictor(config.predictor, train.Z, train.values)
    train_predictions = -predictor.predict(train.Z)
    calibration_predictions = -predictor.predict(calibration.Z)
    test_predictions = -predictor.predict(test.Z)
    box_model = fit_box_scale_model(
        train.Z, np.abs(train.costs - train_predictions)
    )
    calibration_box_scales = box_model.predict(calibration.Z)
    test_box_scales = box_model.predict(test.Z)
    knn_cache = FittedKNNStatistics.fit(train.Z, train.costs, k=100)
    calibration_knn = knn_cache.query_many(calibration.Z)
    hindsight_objectives = np.asarray(
        [
            solve_fk_lp(
                test.costs[index],
                test.prices[index],
                float(test.budgets[index]),
                sense="min",
            )[1].objective
            for index in range(count)
        ],
        dtype=float,
    )
    scores = {
        "Residual-L2": np.linalg.norm(
            calibration.costs - calibration_predictions, axis=1
        ),
        "Box": np.max(
            np.abs(calibration.costs - calibration_predictions)
            / calibration_box_scales,
            axis=1,
        ),
        "KNN-Ellipsoid": np.asarray(
            [
                knn_mahalanobis_score(
                    calibration.costs[index], statistics
                )
                for index, statistics in enumerate(calibration_knn)
            ],
            dtype=float,
        ),
    }
    if any(
        values.shape != (config.n_calibration,)
        or not np.all(np.isfinite(values))
        or np.any(values < 0.0)
        for values in scores.values()
    ):
        raise RuntimeError("baseline calibration score arrays are invalid")
    thresholds = {
        name: {
            alpha: conformal_threshold(values, alpha) for alpha in config.alphas
        }
        for name, values in scores.items()
    }
    return PreparedSetCoverage(
        train,
        calibration,
        test,
        calibration_predictions,
        test_predictions,
        calibration_box_scales,
        test_box_scales,
        knn_cache,
        calibration_knn,
        hindsight_objectives,
        scores,
        thresholds,
    )


def _slug(method: str) -> str:
    """Convert a displayed method name into a stable shard-file stem."""
    return (
        method.lower()
        .replace("+", "plus")
        .replace("-", "_")
        .replace(" ", "_")
    )


def shard_path(output_root: Path, method: str, alpha: float) -> Path:
    """Return the validated checkpoint path for one method-alpha shard."""
    if method not in SET_COVERAGE_METHODS or alpha not in SET_COVERAGE_ALPHAS:
        raise ValueError("unsupported set-coverage shard")
    alpha_tag = f"{int(round(100 * alpha)):02d}"
    return (
        Path(output_root)
        / "raw"
        / "by_method_alpha"
        / f"{_slug(method)}_alpha_{alpha_tag}.csv"
    )


def _atomic_csv(frame: pd.DataFrame, output: Path) -> None:
    """Write a CSV through a same-directory temporary file and atomic replace."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, output)


def _validate_shard(
    frame: pd.DataFrame,
    *,
    method: str,
    alpha: float,
    config: ExperimentConfig,
    n_test: int,
    sample_ids: tuple[int, ...],
) -> pd.DataFrame:
    """Validate one shard against its exact method, alpha, and test population."""
    return validate_set_coverage_frame(
        frame,
        expected_n_test=n_test,
        expected_n_items=config.n_items,
        expected_methods=(method,),
        expected_alphas=(alpha,),
        expected_sample_ids=sample_ids,
    )


def _load_spop_source(
    path: Path,
    *,
    config: ExperimentConfig,
    n_test: int,
    sample_ids: tuple[int, ...],
) -> pd.DataFrame:
    """Load the exhaustively validated continuous-SPO+ source evidence.

    The source must contain the complete test-by-alpha grid from the exact
    validation runner.  Stable Boolean parsing, active-set enumeration flags,
    seed, predictor, dimension, and sample identifiers are all checked before
    any rows are converted into set-coverage evidence.
    """
    try:
        source = pd.read_csv(path)
    except (FileNotFoundError, OSError) as error:
        raise RuntimeError(f"cannot read full SPO+ validation source: {path}") from error
    required = {
        "seed",
        "alpha",
        "test_index",
        "sample_id",
        "n_items",
        "predictor",
        "method",
        "eta",
        "realized_regret",
        "certificate",
        "solver_status",
        "solver_gap",
        "max_feasibility_residual",
        "decision_feasibility_residual",
        "spop_score",
        "score_inclusion",
        "set_relative_coverage",
        "active_enumeration_match",
        "gamma_enumeration_match",
        "paired_runtime",
    }
    missing = sorted(required - set(source.columns))
    if missing:
        raise ValueError(f"SPO+ validation source is missing columns: {missing}")
    result = source[source["method"] == "SPO+ Continuous RR"].copy()
    result = result[result["test_index"].astype(int) < n_test]
    if len(result) != n_test * len(config.alphas):
        raise ValueError("SPO+ validation source has an incomplete full-result grid")
    if result.duplicated(["alpha", "test_index"]).any():
        raise ValueError("SPO+ validation source keys are not unique")
    if set(result["seed"].astype(int)) != {GLOBAL_SEED}:
        raise ValueError("SPO+ validation source seed is inconsistent")
    if set(result["n_items"].astype(int)) != {config.n_items}:
        raise ValueError("SPO+ validation source item dimension is inconsistent")
    if set(result["predictor"]) != {config.predictor}:
        raise ValueError("SPO+ validation source predictor is inconsistent")
    def strict_booleans(series: pd.Series, name: str) -> pd.Series:
        """Parse only explicit Boolean encodings and reject ambiguous values."""
        mapping = {
            True: True,
            False: False,
            "true": True,
            "false": False,
            "1": True,
            "0": False,
            1: True,
            0: False,
        }
        normalized = series.map(
            lambda value: (
                value
                if isinstance(value, (bool, np.bool_, int, np.integer))
                else str(value).strip().lower()
            )
        )
        if not normalized.isin(mapping).all():
            raise ValueError(f"SPO+ validation source {name} must be Boolean")
        return normalized.map(mapping).astype(bool)

    for column in (
        "score_inclusion",
        "set_relative_coverage",
        "active_enumeration_match",
        "gamma_enumeration_match",
    ):
        result[column] = strict_booleans(result[column], column)
    if (
        not result["active_enumeration_match"].all()
        or not result["gamma_enumeration_match"].all()
    ):
        raise ValueError("SPO+ source does not contain complete active-set validation")
    observed_ids = tuple(
        result.drop_duplicates("test_index")
        .sort_values("test_index")["sample_id"]
        .astype(int)
    )
    if observed_ids != sample_ids:
        raise ValueError("SPO+ validation source sample IDs are inconsistent")
    observed_alphas = tuple(sorted(result["alpha"].astype(float).unique()))
    if not np.allclose(
        observed_alphas, config.alphas, rtol=0.0, atol=1e-12
    ):
        raise ValueError("SPO+ validation source alpha grid is inconsistent")
    return result


def _spop_shard(
    source: pd.DataFrame,
    test: FractionalKnapsackSplit,
    *,
    alpha: float,
) -> pd.DataFrame:
    """Translate validated continuous-SPO+ rows into coverage-study rows.

    Parameter inclusion combines the SPO+ score threshold with the declared
    cost support; decision-regret coverage is independently recomputed from the
    saved realized regret and certificate.  Any disagreement with the source
    flags stops the conversion.
    """
    rows: list[dict[str, object]] = []
    subset = source[np.isclose(source["alpha"], alpha, rtol=0.0, atol=1e-12)]
    for _, saved in subset.sort_values("test_index").iterrows():
        index = int(saved["test_index"])
        score = max(0.0, float(saved["spop_score"]))
        eta = float(saved["eta"])
        realized = max(0.0, float(saved["realized_regret"]))
        certificate = max(0.0, float(saved["certificate"]))
        true_cost_max = float(np.max(test.costs[index]))
        support_covered = _within(true_cost_max, 0.0)
        parameter_covered = support_covered and _within(score, eta)
        regret_covered = _within(realized, certificate)
        if parameter_covered != bool(saved["score_inclusion"]):
            raise ValueError("recomputed SPO+ parameter coverage disagrees with source")
        if regret_covered != bool(saved["set_relative_coverage"]):
            raise ValueError("recomputed SPO+ regret coverage disagrees with source")
        residual = max(
            float(saved["max_feasibility_residual"]),
            float(saved["decision_feasibility_residual"]),
        )
        rows.append(
            {
                "section": "set_coverage",
                "seed": GLOBAL_SEED,
                "alpha": alpha,
                "test_index": index,
                "sample_id": int(saved["sample_id"]),
                "n_items": int(saved["n_items"]),
                "predictor": str(saved["predictor"]),
                "method": "SPO+ CRS",
                "eta": eta,
                "set_score": score,
                "support_upper": 0.0,
                "true_cost_max": true_cost_max,
                "support_covered": support_covered,
                "parameter_covered": parameter_covered,
                "decision_rule": "Continuous RR",
                "realized_regret": realized,
                "regret_certificate": certificate,
                "decision_regret_covered": regret_covered,
                "certificate_slack": certificate - realized,
                "decision_status": str(saved["solver_status"]),
                "decision_gap": float(saved["solver_gap"]),
                "decision_residual": residual,
                "decision_runtime": float(saved["paired_runtime"]),
                "certificate_status": str(saved["solver_status"]),
                "certificate_gap": float(saved["solver_gap"]),
                "certificate_residual": residual,
                "certificate_runtime": 0.0,
                "knn_k": np.nan,
                "covariance_min_eigenvalue": np.nan,
                "covariance_jitter": np.nan,
                "certificate_scope": "SPO+ full active set",
                "source": "reused full validation",
            }
        )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _set_and_decision(
    prepared: PreparedSetCoverage,
    *,
    method: str,
    alpha: float,
    index: int,
) -> tuple[SetSpec, CostROResult, KNNStatistics | None]:
    """Construct one baseline uncertainty set and solve its Cost-RO decision.

    Residual-L2 and contextual Box sets are centered at the predictor output;
    the KNN-Ellipsoid uses a training-fitted local mean and covariance.  The
    returned set object is retained for parameter scoring and full regret-oracle
    certification of the resulting decision.
    """
    predicted = prepared.test_predictions[index]
    prices = prepared.test.prices[index]
    budget = float(prepared.test.budgets[index])
    eta = prepared.thresholds[METHOD_TO_SCORE[method]][alpha]
    if method == "Residual-L2 Cost-RO":
        spec = ResidualL2Set(predicted, eta, support_upper=SUPPORT_UPPER)
        decision = solve_residual_l2_cost_ro(predicted, eta, prices, budget)
        return spec, decision, None
    if method == "Contextual Box Cost-RO":
        scale = prepared.test_box_scales[index]
        spec = ContextualBoxSet(
            predicted, scale, eta, support_upper=SUPPORT_UPPER
        )
        decision = solve_contextual_box_cost_ro(
            predicted, scale, eta, prices, budget
        )
        return spec, decision, None
    if method == "KNN-Ellipsoid Cost-RO":
        statistics = prepared.knn_cache.query(prepared.test.Z[index])
        spec = KNNEllipsoidSet(
            statistics.mean,
            statistics.covariance,
            eta,
            k=statistics.k,
            min_eigenvalue=statistics.min_eigenvalue,
            jitter=statistics.jitter,
            support_upper=SUPPORT_UPPER,
        )
        decision = solve_knn_ellipsoid_cost_ro(
            statistics.mean,
            statistics.covariance,
            eta,
            prices,
            budget,
        )
        return spec, decision, statistics
    raise ValueError(f"unsupported baseline method: {method}")


def _baseline_shard(
    prepared: PreparedSetCoverage,
    *,
    method: str,
    alpha: float,
    n_test: int,
    progress: bool,
) -> pd.DataFrame:
    """Evaluate one Cost-RO method-alpha shard on a fixed test prefix.

    For each context this routine records true-cost set inclusion, realized
    regret relative to hindsight, the full-set worst-case regret certificate,
    independent feasibility evidence, solver gaps, runtimes, and KNN covariance
    diagnostics when applicable.
    """
    rows: list[dict[str, object]] = []
    eta = prepared.thresholds[METHOD_TO_SCORE[method]][alpha]
    for index in range(n_test):
        test = prepared.test
        sample_id = int(test.sample_ids[index])
        true_cost = test.costs[index]
        prices = test.prices[index]
        budget = float(test.budgets[index])
        try:
            decision_started = perf_counter()
            spec, decision_result, statistics = _set_and_decision(
                prepared, method=method, alpha=alpha, index=index
            )
            decision_runtime = perf_counter() - decision_started
            realized = max(
                0.0,
                float(
                    true_cost @ decision_result.decision
                    - prepared.hindsight_objectives[index]
                ),
            )
            certificate_started = perf_counter()
            oracle = BaselineRegretOracle(spec, prices, budget)
            try:
                certificate_result = oracle.evaluate(decision_result.decision)
            finally:
                oracle._model.dispose()
            certificate_runtime = perf_counter() - certificate_started
        except (RuntimeError, ValueError) as error:
            raise RuntimeError(
                "section=set_coverage, "
                f"method={method}, alpha={alpha}, test_index={index}, "
                f"sample_id={sample_id}: {error}"
            ) from error
        certificate = max(0.0, float(certificate_result.value))
        score = max(0.0, float(spec.score(true_cost)))
        true_cost_max = float(np.max(true_cost))
        support_covered = _within(true_cost_max, SUPPORT_UPPER)
        parameter_covered = support_covered and _within(score, eta)
        regret_covered = _within(realized, certificate)
        independent_residual = decision_feasibility_residual(
            decision_result.decision, prices, budget
        )
        row = {
            "section": "set_coverage",
            "seed": GLOBAL_SEED,
            "alpha": alpha,
            "test_index": index,
            "sample_id": sample_id,
            "n_items": prepared.test.costs.shape[1],
            "predictor": FORMAL_CONFIG.predictor,
            "method": method,
            "eta": eta,
            "set_score": score,
            "support_upper": SUPPORT_UPPER,
            "true_cost_max": true_cost_max,
            "support_covered": support_covered,
            "parameter_covered": parameter_covered,
            "decision_rule": "Cost-RO",
            "realized_regret": realized,
            "regret_certificate": certificate,
            "decision_regret_covered": regret_covered,
            "certificate_slack": certificate - realized,
            "decision_status": decision_result.status,
            "decision_gap": decision_result.gap,
            "decision_residual": max(
                decision_result.feasibility_residual, independent_residual
            ),
            "decision_runtime": decision_runtime,
            "certificate_status": certificate_result.status,
            "certificate_gap": certificate_result.gap,
            "certificate_residual": certificate_result.residuals.maximum,
            "certificate_runtime": certificate_runtime,
            "knn_k": np.nan if statistics is None else statistics.k,
            "covariance_min_eigenvalue": (
                np.nan if statistics is None else statistics.min_eigenvalue
            ),
            "covariance_jitter": (
                np.nan if statistics is None else statistics.jitter
            ),
            "certificate_scope": f"{method} uncertainty set",
            "source": "fresh Cost-RO and full regret oracle",
        }
        rows.append(row)
        if progress and ((index + 1) % 10 == 0 or index + 1 == n_test):
            print(
                f"method={method} alpha={alpha:.2f} completed {index + 1}/{n_test}",
                flush=True,
            )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def assemble_set_coverage(
    *,
    output_root: Path = SET_COVERAGE_OUTPUT_ROOT,
    config: ExperimentConfig = FORMAL_CONFIG,
    n_test: int | None = None,
    sample_ids: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Validate and combine all shards, then build the reported coverage tables.

    Assembly requires every prescribed method-alpha file and the exact expected
    test population.  The merged raw CSV is atomically replaced only after the
    cross-shard validator succeeds; table generation consumes that validated
    frame.
    """
    count = config.n_test if n_test is None else n_test
    if sample_ids is None:
        _, _, test = generate_splits(config, seed=GLOBAL_SEED)
        sample_ids = tuple(int(value) for value in test.sample_ids[:count])
    frames = []
    for method in SET_COVERAGE_METHODS:
        for alpha in config.alphas:
            path = shard_path(output_root, method, alpha)
            if not path.exists():
                raise FileNotFoundError(f"missing set-coverage shard: {path}")
            frames.append(pd.read_csv(path))
    validated = validate_set_coverage_frame(
        pd.concat(frames, ignore_index=True),
        expected_n_test=count,
        expected_n_items=config.n_items,
        expected_methods=SET_COVERAGE_METHODS,
        expected_alphas=config.alphas,
        expected_sample_ids=sample_ids,
    )
    output = Path(output_root) / "raw" / "set_coverage.csv"
    _atomic_csv(validated, output)
    build_set_coverage_tables(validated, output_root=output_root)
    main_table = aggregate_set_coverage(validated, alphas=(0.05, 0.10, 0.20), decimals=2)
    _atomic_csv(main_table, output_root / "tables" / "set_coverage_main.csv")
    return validated


def run_set_coverage(
    *,
    output_root: Path = SET_COVERAGE_OUTPUT_ROOT,
    validation_source: Path = FORMAL_VALIDATION_SOURCE,
    config: ExperimentConfig = FORMAL_CONFIG,
    methods: tuple[str, ...] = SET_COVERAGE_METHODS,
    alphas: tuple[float, ...] = SET_COVERAGE_ALPHAS,
    limit: int | None = None,
    resume: bool = True,
    progress: bool = False,
) -> pd.DataFrame:
    """Run or resume independently checkpointed method-alpha experiments.

    Existing shards are never trusted by filename alone: each is reloaded and
    validated against method, alpha, configuration, test-prefix size, and sample
    IDs.  Missing SPO+ shards reuse exact validation evidence; missing Cost-RO
    shards share one freshly prepared training/calibration bundle and are
    written atomically after per-shard validation.

    A complete method-alpha selection triggers full assembly and table
    generation.  Partial selections return validated rows only and cannot
    overwrite the formal output root when a reduced test prefix is requested.
    """
    root = Path(output_root)
    if limit is not None and root.resolve() == SET_COVERAGE_OUTPUT_ROOT.resolve():
        raise ValueError("a limited run requires a non-formal output root")
    if config != FORMAL_CONFIG and root.resolve() == SET_COVERAGE_OUTPUT_ROOT.resolve():
        raise ValueError("a non-formal configuration requires a non-formal output root")
    if any(method not in SET_COVERAGE_METHODS for method in methods):
        raise ValueError("unsupported set-coverage method selection")
    if any(alpha not in config.alphas for alpha in alphas):
        raise ValueError("unsupported set-coverage alpha selection")
    n_test = config.n_test if limit is None else limit
    if not isinstance(n_test, int) or n_test <= 0 or n_test > config.n_test:
        raise ValueError("limit must be a positive test-prefix length")
    _, _, test = generate_splits(config, seed=GLOBAL_SEED)
    sample_ids = tuple(int(value) for value in test.sample_ids[:n_test])
    source = None
    missing_spop = any(
        not (resume and shard_path(root, "SPO+ CRS", alpha).exists())
        for alpha in alphas
    )
    if "SPO+ CRS" in methods and missing_spop:
        source = _load_spop_source(
            validation_source,
            config=config,
            n_test=n_test,
            sample_ids=sample_ids,
        )

    prepared: PreparedSetCoverage | None = None
    completed: list[pd.DataFrame] = []
    for method in methods:
        for alpha in alphas:
            output = shard_path(root, method, alpha)
            if resume and output.exists():
                shard = _validate_shard(
                    pd.read_csv(output),
                    method=method,
                    alpha=alpha,
                    config=config,
                    n_test=n_test,
                    sample_ids=sample_ids,
                )
                if progress:
                    print(f"resume hit: {output}", flush=True)
            elif method == "SPO+ CRS":
                assert source is not None
                shard = _validate_shard(
                    _spop_shard(source, test, alpha=alpha),
                    method=method,
                    alpha=alpha,
                    config=config,
                    n_test=n_test,
                    sample_ids=sample_ids,
                )
                _atomic_csv(shard, output)
            else:
                if prepared is None:
                    prepared = prepare_set_coverage(config, n_test=n_test)
                shard = _validate_shard(
                    _baseline_shard(
                        prepared,
                        method=method,
                        alpha=alpha,
                        n_test=n_test,
                        progress=progress,
                    ),
                    method=method,
                    alpha=alpha,
                    config=config,
                    n_test=n_test,
                    sample_ids=sample_ids,
                )
                _atomic_csv(shard, output)
            completed.append(shard)

    selected = pd.concat(completed, ignore_index=True)
    complete_selection = (
        tuple(methods) == SET_COVERAGE_METHODS
        and tuple(alphas) == config.alphas
    )
    if complete_selection:
        return assemble_set_coverage(
            output_root=root,
            config=config,
            n_test=n_test,
            sample_ids=sample_ids,
        )
    return selected


def _parser() -> argparse.ArgumentParser:
    """Build CLI controls for sharding, resume behavior, and assembly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=SET_COVERAGE_OUTPUT_ROOT)
    parser.add_argument("--validation-source", type=Path, default=FORMAL_VALIDATION_SOURCE)
    parser.add_argument("--method", action="append", choices=SET_COVERAGE_METHODS)
    parser.add_argument("--alpha", action="append", type=float)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--assemble-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute selected shards or assemble existing validated checkpoints."""
    arguments = _parser().parse_args(argv)
    if arguments.assemble_only:
        frame = assemble_set_coverage(output_root=arguments.output_root)
    else:
        methods = (
            SET_COVERAGE_METHODS
            if arguments.method is None
            else tuple(arguments.method)
        )
        alphas = (
            SET_COVERAGE_ALPHAS
            if arguments.alpha is None
            else tuple(arguments.alpha)
        )
        frame = run_set_coverage(
            output_root=arguments.output_root,
            validation_source=arguments.validation_source,
            methods=methods,
            alphas=alphas,
            limit=arguments.limit,
            resume=not arguments.no_resume,
            progress=True,
        )
    print(f"completed {len(frame)} set-coverage rows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
