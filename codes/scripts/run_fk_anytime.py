"""Evaluate certified gap-ordered prefixes of the SPO+ active-piece set.

This runner studies the computation/certificate tradeoff obtained by retaining
increasing, tie-safe prefixes of active pieces ordered by predicted objective
gap.  For both pure and continuous regret refinement it records the restricted
certificate ``R_tau``, the omitted-piece bound ``B_tau``, the certified upper
bound ``U_tau``, and the resulting absolute and threshold-normalized gaps.

The run deliberately does not refit a predictor or recalibrate SPO+.  It loads
signed test predictions from the formal predictor evidence, the threshold from
the main performance results, complete active-piece counts from the distribution
audit, and full-set reference certificates supported by the cap audit.
Population identifiers, thresholds, cap behavior, solver tolerances, and
reference values are cross-checked before any prefix solve.

Results are checkpointed atomically per test context.  Resume accepts a shard
only after revalidating its full prefix/domain grid and matching it to the
current input evidence; the final merged CSV receives the same validation before
the anytime tables and figures are built.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype

from codes.config import (
    GLOBAL_SEED,
    MAIN_CONFIG,
    PERFORMANCE_OUTPUT_ROOT,
)
from codes.fk_adjacency import search_active_vertices
from codes.fk_anytime import gap_block_prefix
from codes.fk_spop_gurobi import SPORefinementResult, solve_spop_refinements
from codes.fractional_knapsack import (
    FractionalKnapsackSplit,
    decision_feasibility_residual,
    generate_splits,
    solve_fk_lp,
)
from codes.gurobi_common import scale_aware_tolerance
from codes.main_prediction_evidence import (
    FORMAL_PREDICTION_CACHE,
    load_formal_prediction_evidence,
)
from codes.scripts.run_fk_performance import validate_performance_frame


ALPHA = 0.10
REQUESTED_PREFIXES = (1, 5, 10, 25, 50, 100)
DOMAINS = ("Pure RR", "Continuous RR")
DOMAIN_SLUG = {"Pure RR": "pure", "Continuous RR": "continuous"}
DEFAULT_OUTPUT_ROOT = Path("codes/results/section6_anytime")
COMPLETE_COUNTS = (
    PERFORMANCE_OUTPUT_ROOT
    / "diagnostics"
    / "active_piece_distribution"
    / "active_piece_counts.csv"
)
CAP_AUDIT = (
    PERFORMANCE_OUTPUT_ROOT
    / "diagnostics"
    / "active_piece_cap_audit"
    / "cap_audit.csv"
)
PERFORMANCE_RESULTS = PERFORMANCE_OUTPUT_ROOT / "raw" / "performance.csv"
RAW_COLUMNS = (
    "seed",
    "alpha",
    "test_index",
    "sample_id",
    "domain",
    "requested_K",
    "effective_K",
    "tie_expansion",
    "tau",
    "total_active_count",
    "full_set_reached",
    "R_tau",
    "B_tau",
    "U_tau",
    "certified_gap_abs",
    "certified_gap_eta",
    "exact_certified",
    "R_star_reference",
    "bound_validation_flags",
    "prefix_search_seconds",
    "solve_seconds",
    "solver_status",
    "solver_gap",
    "residual",
    "iterations",
    "cuts",
)
BOOLEAN_COLUMNS = {"full_set_reached", "exact_certified"}
TEXT_COLUMNS = {"domain", "bound_validation_flags", "solver_status"}
INTEGER_COLUMNS = {
    "seed",
    "test_index",
    "sample_id",
    "requested_K",
    "effective_K",
    "tie_expansion",
    "total_active_count",
    "iterations",
    "cuts",
}


@dataclass(frozen=True)
class AnytimeInputs:
    """Cross-validated formal evidence reused without fitting or calibration.

    ``test_predictions`` and ``eta`` define the fixed SPO+ score geometry;
    ``active_counts`` gives the complete screened population per test context;
    and ``references`` maps each context and decision domain to its independently
    audited full-set certificate.
    """

    test: FractionalKnapsackSplit
    test_predictions: np.ndarray
    eta: float
    active_counts: np.ndarray
    references: dict[tuple[int, str], float]


def _within(left: float, right: float) -> bool:
    """Test an ordered inequality with the shared scale-aware tolerance."""
    return bool(float(left) <= float(right) + scale_aware_tolerance(left, right))


def _equal(left: float, right: float) -> bool:
    """Test scalar equality with the shared scale-aware tolerance."""
    return bool(abs(float(left) - float(right)) <= scale_aware_tolerance(left, right))


def _flag_payload(flags: dict[str, bool]) -> str:
    """Serialize a row only when every bound-validation condition passes."""
    expected = {
        "exact_reference_match",
        "full_prefix_reference_match",
        "lower_bound_valid",
        "next_gap_separated",
        "prefix_keys_match",
        "reference_audit_pass",
        "upper_bound_valid",
    }
    if set(flags) != expected or not all(flags.values()):
        raise RuntimeError("all prescribed anytime validation flags must pass")
    return "PASS"


def _parse_flag_payload(value: object) -> None:
    """Reject a checkpoint row lacking the complete bound-validation marker."""
    if value != "PASS":
        raise ValueError("bound_validation_flags must equal PASS")


def _load_formal_inputs(
    *,
    prediction_cache: Path = FORMAL_PREDICTION_CACHE,
    performance_path: Path = PERFORMANCE_RESULTS,
    counts_path: Path = COMPLETE_COUNTS,
    audit_path: Path = CAP_AUDIT,
) -> AnytimeInputs:
    """Load and cross-check all prerequisite evidence without KRR fitting.

    The signed prediction cache must match the regenerated training split.
    Performance rows must pass the full six-method validator and supply one
    finite SPO+ threshold.  Complete counts must align with every test index and
    sample ID.  Finally, the cap audit must certify every context whose
    performance search was truncated and must reproduce the saved pure and
    continuous reference certificates.

    These checks make the anytime runner a consumer of frozen experimental
    evidence rather than an alternative training or calibration path.
    """
    train, _, test = generate_splits(MAIN_CONFIG, seed=GLOBAL_SEED)
    try:
        evidence = load_formal_prediction_evidence(
            MAIN_CONFIG,
            train,
            cache_path=prediction_cache,
        )
    except ValueError as error:
        raise ValueError(
            "the validated formal predictor evidence is missing or incompatible; "
            "the anytime runner never retrains KRR"
        ) from error
    test_predictions = evidence.test_predictions
    if float(np.max(test_predictions)) > scale_aware_tolerance(
        float(np.max(test_predictions)), 0.0
    ):
        raise ValueError("formal predictions violate the nonpositive cost convention")

    performance = validate_performance_frame(
        pd.read_csv(performance_path),
        expected_n_test=MAIN_CONFIG.n_test,
        expected_n_items=MAIN_CONFIG.n_items,
        expected_sample_ids=tuple(int(value) for value in test.sample_ids),
        expected_predictor=MAIN_CONFIG.predictor,
    )
    spop = performance[performance["method"].str.startswith("SPO+")].copy()
    eta_values = spop["eta"].drop_duplicates().to_numpy(dtype=float)
    if eta_values.shape != (1,) or not np.isfinite(float(eta_values[0])):
        raise ValueError("performance results do not contain one finite SPO+ threshold")
    eta = float(eta_values[0])
    if eta <= 0.0:
        raise ValueError("the formal SPO+ threshold must be positive and finite")

    counts = pd.read_csv(counts_path).sort_values("test_index", kind="mergesort")
    required_count_columns = {
        "test_index",
        "sample_id",
        "eta",
        "active_piece_count",
    }
    if not required_count_columns.issubset(counts.columns):
        raise ValueError("complete active-count evidence is missing required columns")
    if (
        len(counts) != MAIN_CONFIG.n_test
        or counts["test_index"].duplicated().any()
        or tuple(counts["test_index"].astype(int)) != tuple(range(MAIN_CONFIG.n_test))
        or tuple(counts["sample_id"].astype(int))
        != tuple(int(value) for value in test.sample_ids)
        or not np.allclose(
            counts["eta"].to_numpy(dtype=float), eta, rtol=0.0, atol=1e-10
        )
    ):
        raise ValueError("complete active-count evidence does not match the formal split")
    active_counts = counts["active_piece_count"].to_numpy(dtype=float)
    if (
        not np.all(np.isfinite(active_counts))
        or np.any(active_counts < 1.0)
        or not np.equal(active_counts, np.round(active_counts)).all()
    ):
        raise ValueError("complete active counts must be positive integers")
    active_counts = active_counts.astype(int)

    references: dict[tuple[int, str], float] = {}
    method_by_domain = {
        "Pure RR": "SPO+ Pure RR",
        "Continuous RR": "SPO+ Continuous RR",
    }
    for domain, method in method_by_domain.items():
        rows = performance[performance["method"] == method].sort_values(
            "test_index", kind="mergesort"
        )
        if tuple(rows["test_index"].astype(int)) != tuple(range(MAIN_CONFIG.n_test)):
            raise ValueError("performance reference coverage is incomplete")
        for row in rows.itertuples(index=False):
            reference = float(row.certificate)
            if not np.isfinite(reference) or reference < 0.0:
                raise ValueError("full-set reference values must be finite and nonnegative")
            references[(int(row.test_index), domain)] = reference

    pair = spop.pivot(index="test_index", columns="method")
    for index, total_count in enumerate(active_counts):
        for method in method_by_domain.values():
            used_count = int(pair.loc[index, ("active_piece_count", method)])
            truncated = bool(pair.loc[index, ("active_search_truncated", method)])
            if used_count != min(total_count, 100) or truncated != (total_count > 100):
                raise ValueError("performance prefix evidence disagrees with complete counts")

    audit = pd.read_csv(audit_path)
    required_audit_columns = {
        "test_index",
        "sample_id",
        "exact_active_piece_count",
        "cap",
        "prefix_match",
        "structural_pass",
        "solver_pass",
        "audit_pass",
        "max_solver_gap",
        "max_feasibility_residual",
        "pure_capped_certificate",
        "pure_full_certificate",
        "pure_certificate_gap",
        "pure_pass",
        "continuous_capped_certificate",
        "continuous_full_certificate",
        "continuous_certificate_gap",
        "continuous_pass",
    }
    if not required_audit_columns.issubset(audit.columns):
        raise ValueError("cap audit is missing required exactness evidence")
    expected_audit_indices = tuple(np.flatnonzero(active_counts > 100))
    audit = audit[audit["cap"].astype(int) == 100].sort_values(
        "test_index", kind="mergesort"
    )
    audit_flags = [
        "prefix_match",
        "structural_pass",
        "solver_pass",
        "audit_pass",
        "pure_pass",
        "continuous_pass",
    ]
    if (
        tuple(audit["test_index"].astype(int)) != expected_audit_indices
        or any(not is_bool_dtype(audit[column]) for column in audit_flags)
        or not audit[audit_flags].all().all()
        or not np.all(
            np.isfinite(
                audit[["max_solver_gap", "max_feasibility_residual"]].to_numpy(
                    dtype=float
                )
            )
        )
        or (audit[["max_solver_gap", "max_feasibility_residual"]] > 1e-6)
        .any()
        .any()
    ):
        raise ValueError("the cap-100 audit does not certify every large active set")
    for row in audit.itertuples(index=False):
        index = int(row.test_index)
        if (
            int(row.sample_id) != int(test.sample_ids[index])
            or int(row.exact_active_piece_count) != int(active_counts[index])
        ):
            raise ValueError("cap audit identifiers disagree with complete counts")
        for domain in DOMAINS:
            slug = DOMAIN_SLUG[domain]
            capped = float(getattr(row, f"{slug}_capped_certificate"))
            full = float(getattr(row, f"{slug}_full_certificate"))
            gap = float(getattr(row, f"{slug}_certificate_gap"))
            reference = references[(index, domain)]
            if not (
                _equal(capped, full)
                and _equal(full, reference)
                and abs(gap) <= scale_aware_tolerance(capped, full)
            ):
                raise ValueError("cap audit does not support a full-set reference")

    return AnytimeInputs(
        test=test,
        test_predictions=np.asarray(test_predictions, dtype=float),
        eta=eta,
        active_counts=active_counts,
        references=references,
    )


def _bound_row(
    *,
    index: int,
    sample_id: int,
    domain: str,
    requested_k: int,
    effective_k: int,
    tie_expansion: int,
    tau: float,
    total_count: int,
    full_set_reached: bool,
    result: SPORefinementResult,
    reference: float,
    predicted: np.ndarray,
    prices: np.ndarray,
    budget: float,
    prefix_keys_match: bool,
    next_gap_separated: bool,
    prefix_search_seconds: float,
    solve_seconds: float,
    eta: float,
) -> dict[str, object]:
    """Construct one certified prefix row for a refinement decision domain.

    ``R_tau`` is the certificate over retained pieces.  ``B_tau`` bounds every
    omitted piece using the next gap ``tau`` and the current decision, and
    ``U_tau`` is their maximum.  Exactness is certified when the full set is
    reached or the omitted bound cannot exceed ``R_tau``.  The row is emitted
    only if the known full-set reference lies between the restricted and upper
    certificates and all structural prefix checks pass.
    """
    if domain not in DOMAIN_SLUG:
        raise ValueError("domain must identify a prescribed RR decision domain")
    solution = result.pure if domain == "Pure RR" else result.continuous
    restricted_value = float(solution.certificate)
    omitted_bound = max(
        0.0,
        float(
            eta
            + 2.0 * predicted @ (solution.decision - result.nominal_decision)
            - 2.0 * tau
        ),
    )
    upper_bound = max(restricted_value, omitted_bound)
    exact_certified = bool(
        full_set_reached
        or omitted_bound
        <= restricted_value
        + scale_aware_tolerance(omitted_bound, restricted_value)
    )
    certified_gap = (
        0.0
        if exact_certified
        else max(0.0, upper_bound - restricted_value)
    )
    residual = max(
        float(solution.feasibility_residual),
        decision_feasibility_residual(
            solution.decision, prices, budget
        ),
    )
    flags = {
        "prefix_keys_match": bool(prefix_keys_match),
        "next_gap_separated": bool(next_gap_separated),
        "lower_bound_valid": _within(restricted_value, reference),
        "upper_bound_valid": _within(reference, upper_bound),
        "full_prefix_reference_match": (
            not full_set_reached or _equal(restricted_value, reference)
        ),
        "exact_reference_match": (
            not exact_certified or _equal(restricted_value, reference)
        ),
        "reference_audit_pass": True,
    }
    return {
        "seed": GLOBAL_SEED,
        "alpha": ALPHA,
        "test_index": index,
        "sample_id": sample_id,
        "domain": domain,
        "requested_K": requested_k,
        "effective_K": effective_k,
        "tie_expansion": tie_expansion,
        "tau": tau,
        "total_active_count": total_count,
        "full_set_reached": full_set_reached,
        "R_tau": restricted_value,
        "B_tau": omitted_bound,
        "U_tau": upper_bound,
        "certified_gap_abs": certified_gap,
        "certified_gap_eta": certified_gap / eta,
        "exact_certified": exact_certified,
        "R_star_reference": reference,
        "bound_validation_flags": _flag_payload(flags),
        "prefix_search_seconds": prefix_search_seconds,
        "solve_seconds": solve_seconds,
        "solver_status": solution.status,
        "solver_gap": solution.relative_gap,
        "residual": residual,
        "iterations": solution.outer_iterations,
        "cuts": len(solution.generated_cuts),
    }


def _run_context(inputs: AnytimeInputs, index: int) -> pd.DataFrame:
    """Evaluate all requested tie-safe prefixes for one held-out context.

    Active-piece screening runs to completion once and records cumulative search
    time at each discovered piece count.  Requested prefix sizes are expanded
    across equal-gap blocks, and refinements sharing an effective prefix reuse
    the same solve.  Both pure and continuous bound rows are produced for every
    requested size.
    """
    test = inputs.test
    sample_id = int(test.sample_ids[index])
    predicted = inputs.test_predictions[index]
    prices = test.prices[index]
    budget = float(test.budgets[index])
    nominal, _ = solve_fk_lp(predicted, prices, budget, sense="min")
    cumulative_search_seconds: dict[int, float] = {}
    search_started = perf_counter()

    def record_search_time(active_count: int, _: float) -> None:
        """Record cumulative screening time when an active piece is accepted."""
        cumulative_search_seconds[active_count] = perf_counter() - search_started

    full_search = search_active_vertices(
        nominal,
        predicted,
        inputs.eta,
        prices,
        budget,
        on_active_vertex=record_search_time,
    )
    total_count = int(inputs.active_counts[index])
    if full_search.truncated or full_search.active_count != total_count:
        raise RuntimeError(
            f"test_index={index}: full search disagrees with complete active-count evidence"
        )

    rows: list[dict[str, object]] = []
    solve_cache: dict[int, tuple[SPORefinementResult, float]] = {}
    for requested_k in REQUESTED_PREFIXES:
        prefix = gap_block_prefix(
            full_search,
            predicted,
            full_search.vertices[0],
            requested_k,
        )
        prefix_seconds = cumulative_search_seconds[prefix.effective_k]
        if prefix.total_active_count != total_count:
            raise RuntimeError("tie-safe prefix lost the full active-set count")

        cached_solve = solve_cache.get(prefix.effective_k)
        if cached_solve is None:
            solve_started = perf_counter()
            result = solve_spop_refinements(
                predicted,
                inputs.eta,
                prices,
                budget,
                max_active_pieces=prefix.effective_k,
                max_cuts_per_iteration=None,
                precomputed_active_search=full_search,
            )
            solve_seconds = perf_counter() - solve_started
            solve_cache[prefix.effective_k] = (result, solve_seconds)
        else:
            result, solve_seconds = cached_solve
        prefix_match = result.active_keys == prefix.canonical_keys
        if (
            result.active_count != prefix.effective_k
            or result.active_search_truncated != (not prefix.full_set_reached)
        ):
            raise RuntimeError("refinement result disagrees with its tie-safe prefix")
        for domain in DOMAINS:
            rows.append(
                _bound_row(
                    index=index,
                    sample_id=sample_id,
                    domain=domain,
                    requested_k=requested_k,
                    effective_k=prefix.effective_k,
                    tie_expansion=prefix.tie_expansion,
                    tau=prefix.tau,
                    total_count=total_count,
                    full_set_reached=prefix.full_set_reached,
                    result=result,
                    reference=inputs.references[(index, domain)],
                    predicted=predicted,
                    prices=prices,
                    budget=budget,
                    prefix_keys_match=prefix_match,
                    next_gap_separated=prefix.next_gap_separated,
                    prefix_search_seconds=prefix_seconds,
                    solve_seconds=solve_seconds,
                    eta=inputs.eta,
                )
            )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def validate_anytime_frame(
    frame: pd.DataFrame,
    *,
    expected_test_indices: tuple[int, ...],
    expected_sample_ids: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Validate the complete prefix-by-domain evidence for selected contexts.

    The validator enforces exact schema and population grids, numeric types,
    accepted solver statuses, gap and feasibility tolerances, tie-expansion
    arithmetic, and the identities defining ``U_tau`` and the certified gap.
    It checks ``R_tau <= R_star_reference <= U_tau``, exact-certificate reference
    agreement, monotonic restricted certificates and thresholds, and stable
    sample IDs.  Canonical row order is returned only after all checks pass.
    """
    if not isinstance(frame, pd.DataFrame) or tuple(frame.columns) != RAW_COLUMNS:
        raise ValueError("anytime results must have exactly the prescribed raw schema")
    indices = tuple(int(value) for value in expected_test_indices)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("expected_test_indices must be nonempty and unique")
    result = frame.copy()
    expected_rows = len(indices) * len(REQUESTED_PREFIXES) * len(DOMAINS)
    if len(result) != expected_rows:
        raise ValueError("anytime population row count is incomplete")
    if result.duplicated(["test_index", "domain", "requested_K"]).any():
        raise ValueError("anytime result keys must be unique")
    if set(result["test_index"].astype(int)) != set(indices):
        raise ValueError("anytime test-index coverage is incomplete")
    if set(result["domain"]) != set(DOMAINS):
        raise ValueError("anytime decision domains are incomplete")
    if set(result["requested_K"].astype(int)) != set(REQUESTED_PREFIXES):
        raise ValueError("anytime requested-prefix grid is incomplete")
    for column in BOOLEAN_COLUMNS:
        if not is_bool_dtype(result[column]):
            raise ValueError(f"{column} must contain stable boolean values")
    numeric_columns = [
        column
        for column in RAW_COLUMNS
        if column not in TEXT_COLUMNS | BOOLEAN_COLUMNS
    ]
    numeric = result[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if not np.all(np.isfinite(numeric.to_numpy(dtype=float))):
        raise ValueError("all anytime numeric evidence must be finite")
    if not np.equal(
        numeric[list(INTEGER_COLUMNS)],
        np.round(numeric[list(INTEGER_COLUMNS)]),
    ).all().all():
        raise ValueError("anytime integer evidence must be integral")
    nonnegative = [
        "effective_K",
        "tie_expansion",
        "tau",
        "total_active_count",
        "R_tau",
        "B_tau",
        "U_tau",
        "certified_gap_abs",
        "certified_gap_eta",
        "R_star_reference",
        "prefix_search_seconds",
        "solve_seconds",
        "solver_gap",
        "residual",
        "iterations",
        "cuts",
    ]
    if (numeric[nonnegative] < 0.0).any().any():
        raise ValueError("anytime evidence must be nonnegative")
    if set(numeric["seed"].astype(int)) != {GLOBAL_SEED} or not np.allclose(
        numeric["alpha"].to_numpy(dtype=float), ALPHA, rtol=0.0, atol=1e-12
    ):
        raise ValueError("anytime seed or alpha is inconsistent")
    if not result["solver_status"].isin(("OPTIMAL", "MARGIN_SKIP")).all():
        raise ValueError("anytime rows contain an unaccepted solver status")
    if (numeric["solver_gap"] > 1e-6).any() or (numeric["residual"] > 1e-6).any():
        raise ValueError("anytime solver evidence exceeds tolerance")
    for value in result["bound_validation_flags"]:
        _parse_flag_payload(value)

    requested = numeric["requested_K"].astype(int).to_numpy()
    effective = numeric["effective_K"].astype(int).to_numpy()
    total = numeric["total_active_count"].astype(int).to_numpy()
    expansion = numeric["tie_expansion"].astype(int).to_numpy()
    if (
        np.any(effective < np.minimum(requested, total))
        or np.any(effective > total)
        or not np.array_equal(expansion, effective - np.minimum(requested, total))
    ):
        raise ValueError("anytime tie-expansion evidence is inconsistent")
    reached = effective == total
    if not np.array_equal(reached, result["full_set_reached"].to_numpy(dtype=bool)):
        raise ValueError("full_set_reached disagrees with effective_K")

    r_value = numeric["R_tau"].to_numpy(dtype=float)
    b_value = numeric["B_tau"].to_numpy(dtype=float)
    u_value = numeric["U_tau"].to_numpy(dtype=float)
    reference = numeric["R_star_reference"].to_numpy(dtype=float)
    expected_upper = np.maximum(r_value, b_value)
    if not np.allclose(u_value, expected_upper, rtol=1e-10, atol=1e-10):
        raise ValueError("U_tau disagrees with the certified upper-bound rule")
    exact_expected = np.asarray(
        [
            bool(full or b <= r + scale_aware_tolerance(b, r))
            for full, b, r in zip(reached, b_value, r_value)
        ]
    )
    expected_gap = np.where(
        exact_expected,
        0.0,
        np.maximum(0.0, u_value - r_value),
    )
    if not np.allclose(
        numeric["certified_gap_abs"].to_numpy(dtype=float),
        expected_gap,
        rtol=1e-10,
        atol=1e-10,
    ):
        raise ValueError("certified_gap_abs disagrees with U_tau - R_tau")
    if any(
        not _within(lower, upper)
        for lower, upper in zip(r_value, reference)
    ) or any(
        not _within(lower, upper)
        for lower, upper in zip(reference, u_value)
    ):
        raise ValueError("anytime rows violate R_tau <= R_star <= U_tau")
    if not np.array_equal(
        exact_expected, result["exact_certified"].to_numpy(dtype=bool)
    ):
        raise ValueError("exact_certified disagrees with the certified rule")
    for exact, restricted, full_reference in zip(
        exact_expected, r_value, reference
    ):
        if exact and not _equal(restricted, full_reference):
            raise ValueError("an exact certificate disagrees with R_star_reference")

    ordered = result.sort_values(
        ["test_index", "domain", "requested_K"], kind="mergesort"
    )
    for (_, _), group in ordered.groupby(["test_index", "domain"], sort=False):
        if tuple(group["requested_K"].astype(int)) != REQUESTED_PREFIXES:
            raise ValueError("anytime prefix order is inconsistent")
        if group["R_star_reference"].nunique(dropna=False) != 1:
            raise ValueError("R_star_reference must be fixed within a context-domain")
        if group["total_active_count"].nunique(dropna=False) != 1:
            raise ValueError("total_active_count must be fixed within a context-domain")
        r_sequence = group["R_tau"].to_numpy(dtype=float)
        if any(
            later < earlier - scale_aware_tolerance(later, earlier)
            for earlier, later in zip(r_sequence[:-1], r_sequence[1:])
        ):
            raise ValueError("R_tau must be nondecreasing with requested_K")
        effective_sequence = group["effective_K"].to_numpy(dtype=int)
        tau_sequence = group["tau"].to_numpy(dtype=float)
        if np.any(np.diff(effective_sequence) < 0) or any(
            later < earlier - scale_aware_tolerance(later, earlier)
            for earlier, later in zip(tau_sequence[:-1], tau_sequence[1:])
        ):
            raise ValueError("effective_K and tau must be nondecreasing")
        for position in range(1, len(group)):
            if effective_sequence[position] == effective_sequence[position - 1]:
                if not (
                    _equal(r_sequence[position], r_sequence[position - 1])
                    and _equal(tau_sequence[position], tau_sequence[position - 1])
                ):
                    raise ValueError("duplicate effective prefixes must have equal results")

    context_rows = result.drop_duplicates("test_index").sort_values(
        "test_index", kind="mergesort"
    )
    if expected_sample_ids is not None:
        if len(expected_sample_ids) != len(indices):
            raise ValueError("expected_sample_ids must align with expected_test_indices")
        expected_map = dict(zip(indices, expected_sample_ids))
        actual_map = dict(
            zip(
                context_rows["test_index"].astype(int),
                context_rows["sample_id"].astype(int),
            )
        )
        if actual_map != {int(key): int(value) for key, value in expected_map.items()}:
            raise ValueError("anytime sample IDs disagree with the expected split")

    domain_order = {"Pure RR": 0, "Continuous RR": 1}
    result["_domain_order"] = result["domain"].map(domain_order)
    return result.sort_values(
        ["test_index", "requested_K", "_domain_order"], kind="mergesort"
    ).drop(columns="_domain_order").reset_index(drop=True)


def _validate_eta_normalization(frame: pd.DataFrame, eta: float) -> None:
    """Verify that every normalized certificate gap uses the loaded SPO+ eta."""
    expected = frame["certified_gap_abs"].to_numpy(dtype=float) / float(eta)
    actual = frame["certified_gap_eta"].to_numpy(dtype=float)
    if not np.allclose(actual, expected, rtol=1e-10, atol=1e-10):
        raise ValueError("certified_gap_eta must equal certified_gap_abs / eta")


def _atomic_write(frame: pd.DataFrame, path: Path) -> None:
    """Atomically replace a context checkpoint or merged raw CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _shard_path(shard_dir: Path, index: int) -> Path:
    """Return the stable context-level resume path for a test index."""
    return shard_dir / f"test_{index:04d}.csv"


def _validate_against_inputs(
    frame: pd.DataFrame,
    inputs: AnytimeInputs,
    indices: tuple[int, ...],
) -> pd.DataFrame:
    """Validate a frame and bind its counts and references to loaded inputs."""
    validated = validate_anytime_frame(
        frame,
        expected_test_indices=indices,
        expected_sample_ids=tuple(int(inputs.test.sample_ids[index]) for index in indices),
    )
    _validate_eta_normalization(validated, inputs.eta)
    for index in indices:
        rows = validated[validated["test_index"].astype(int) == index]
        if set(rows["total_active_count"].astype(int)) != {
            int(inputs.active_counts[index])
        }:
            raise ValueError("checkpoint total count disagrees with formal evidence")
        for domain in DOMAINS:
            references = rows.loc[
                rows["domain"] == domain, "R_star_reference"
            ].to_numpy(dtype=float)
            expected = inputs.references[(index, domain)]
            if any(not _equal(value, expected) for value in references):
                raise ValueError("checkpoint reference disagrees with performance.csv")
    return validated


def run_anytime(
    *,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    limit: int | None = None,
    resume: bool = True,
    progress: bool = False,
    prediction_cache: Path = FORMAL_PREDICTION_CACHE,
    performance_path: Path = PERFORMANCE_RESULTS,
    counts_path: Path = COMPLETE_COUNTS,
    audit_path: Path = CAP_AUDIT,
) -> pd.DataFrame:
    """Run or resume context-atomic prefixes and publish one validated CSV.

    A reduced ``limit`` is permitted only outside the formal output root.
    Existing context shards are revalidated against current predictions,
    active counts, eta, references, sample IDs, and prefix rules before reuse.
    Missing shards are solved and atomically saved one context at a time.

    After all requested contexts are present, the runner revalidates the merged
    population, checks its exact row count, and atomically writes
    ``anytime_prefixes.csv`` for reporting.
    """
    root = Path(output_root)
    if limit is not None and (
        not isinstance(limit, int) or limit <= 0 or limit > MAIN_CONFIG.n_test
    ):
        raise ValueError("limit must be a positive test-prefix length")
    if limit is not None and root.resolve() == DEFAULT_OUTPUT_ROOT.resolve():
        raise ValueError("a limited run requires a non-formal output root")
    inputs = _load_formal_inputs(
        prediction_cache=Path(prediction_cache),
        performance_path=Path(performance_path),
        counts_path=Path(counts_path),
        audit_path=Path(audit_path),
    )
    n_test = MAIN_CONFIG.n_test if limit is None else limit
    indices = tuple(range(n_test))
    shard_dir = root / "raw" / "by_context"

    for ordinal, index in enumerate(indices, start=1):
        shard_path = _shard_path(shard_dir, index)
        if resume and shard_path.exists():
            shard = pd.read_csv(shard_path)
            _validate_against_inputs(shard, inputs, (index,))
            if progress:
                print(
                    f"context {ordinal}/{n_test}: test_index={index} resume=hit",
                    flush=True,
                )
            continue
        started = perf_counter()
        shard = _run_context(inputs, index)
        validated = _validate_against_inputs(shard, inputs, (index,))
        _atomic_write(validated, shard_path)
        if progress:
            exact_rate = float(validated["exact_certified"].mean())
            print(
                f"context {ordinal}/{n_test}: test_index={index} "
                f"rows={len(validated)} exact_rate={exact_rate:.3f} "
                f"runtime={perf_counter() - started:.3f}s",
                flush=True,
            )

    shards = [pd.read_csv(_shard_path(shard_dir, index)) for index in indices]
    combined = _validate_against_inputs(
        pd.concat(shards, ignore_index=True).loc[:, RAW_COLUMNS],
        inputs,
        indices,
    )
    expected_rows = n_test * len(REQUESTED_PREFIXES) * len(DOMAINS)
    if len(combined) != expected_rows:
        raise RuntimeError("validated anytime aggregation has an incomplete row count")
    raw_output = root / "raw" / "anytime_prefixes.csv"
    _atomic_write(combined, raw_output)
    if progress:
        print(f"complete: rows={len(combined)} output={raw_output}", flush=True)
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    arguments = parser.parse_args()
    expected_n_test = (
        MAIN_CONFIG.n_test if arguments.limit is None else arguments.limit
    )
    if arguments.aggregate_only:
        raw_path = arguments.output_root / "raw" / "anytime_prefixes.csv"
        formal_frame = pd.read_csv(raw_path)
    else:
        formal_frame = run_anytime(
            output_root=arguments.output_root,
            limit=arguments.limit,
            resume=not arguments.no_resume,
            progress=arguments.progress,
        )

    from codes.anytime_reporting import build_anytime_reports

    artifact_paths = build_anytime_reports(
        formal_frame,
        output_root=arguments.output_root,
        expected_n_test=expected_n_test,
    )
    if arguments.progress:
        print(
            "artifacts: "
            + ", ".join(f"{name}={path}" for name, path in artifact_paths.items()),
            flush=True,
        )
