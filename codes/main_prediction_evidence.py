"""Formal polynomial-KRR selection and reusable prediction evidence.

The main experiments share one training-only grid search and one signed cache
of train, calibration, and test cost predictions.  This module validates the
complete cross-validation table, selected hyperparameters, data/configuration
signature, metadata, and cached array shapes before any downstream reuse.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    GLOBAL_SEED,
    MAIN_CONFIG,
    METHOD_NAMES,
    PERFORMANCE_OUTPUT_ROOT,
    ExperimentConfig,
)
from .fk_predictors import (
    POLYNOMIAL_KRR_ALPHAS,
    POLYNOMIAL_KRR_CV_FOLDS,
    POLYNOMIAL_KRR_DEGREES,
    fit_predictor,
)
from .fractional_knapsack import FractionalKnapsackSplit, generate_splits


FORMAL_PREDICTION_CACHE = (
    PERFORMANCE_OUTPUT_ROOT / "cache" / "formal_predictions.npz"
)
FORMAL_SELECTION_ROOT = (
    PERFORMANCE_OUTPUT_ROOT / "diagnostics" / "poly_krr_grid"
)
FORMAL_CV_RESULTS = FORMAL_SELECTION_ROOT / "cv_results.csv"
FORMAL_SELECTION_METADATA = FORMAL_SELECTION_ROOT / "selected_model.json"
SELECTION_SCHEMA_VERSION = 1
FROZEN_SELECTED_ALPHA = 2.154434690031882
FROZEN_SELECTED_DEGREE = 2
CV_COLUMNS = (
    "alpha",
    "degree",
    "mean_validation_mse",
    "std_validation_mse",
    "rank",
)


@dataclass(frozen=True)
class PolynomialKRRSelection:
    """Validated winning configuration from the complete training-only grid."""

    alpha: float
    degree: int
    mean_cv_mse: float


@dataclass(frozen=True)
class FormalPredictionEvidence:
    """Selected model record and signed predictions for all formal splits."""

    selection: PolynomialKRRSelection
    signature: str
    train_predictions: np.ndarray
    calibration_predictions: np.ndarray
    test_predictions: np.ndarray
    cache_hit: bool

    def __post_init__(self) -> None:
        """Store finite prediction matrices as immutable arrays."""
        for field in (
            "train_predictions",
            "calibration_predictions",
            "test_predictions",
        ):
            array = np.asarray(getattr(self, field), dtype=float)
            if array.ndim != 2 or not np.all(np.isfinite(array)):
                raise ValueError("formal predictions must be finite matrices")
            readonly = array.copy()
            readonly.setflags(write=False)
            object.__setattr__(self, field, readonly)


def prediction_cache_signature(
    config: ExperimentConfig,
    train: FractionalKnapsackSplit,
    selection: PolynomialKRRSelection,
) -> str:
    """Hash the formal split, selected model, and complete training data."""
    digest = hashlib.sha256()
    digest.update(
        repr((GLOBAL_SEED, config, selection.alpha, selection.degree)).encode(
            "utf-8"
        )
    )
    for values in (train.Z, train.values):
        array = np.ascontiguousarray(values)
        digest.update(str((array.shape, array.dtype.str)).encode("utf-8"))
        digest.update(array.view(np.uint8))
    return digest.hexdigest()


def validate_polynomial_cv_results(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, PolynomialKRRSelection]:
    """Validate the exact 30-candidate grid and return its unique winner."""
    if set(frame.columns) != set(CV_COLUMNS):
        raise ValueError("polynomial KRR CV results have an unexpected schema")
    table = frame.loc[:, CV_COLUMNS].copy()
    for column in CV_COLUMNS:
        table[column] = pd.to_numeric(table[column], errors="raise")
    if not np.all(np.isfinite(table.to_numpy(dtype=float))):
        raise ValueError("polynomial KRR CV results must be finite")
    if (
        np.any(table["alpha"] <= 0.0)
        or np.any(table["degree"] <= 0)
        or np.any(table["mean_validation_mse"] < 0.0)
        or np.any(table["std_validation_mse"] < 0.0)
    ):
        raise ValueError("polynomial KRR CV results contain invalid values")
    if not np.allclose(
        table["degree"].to_numpy(dtype=float),
        table["degree"].to_numpy(dtype=int),
    ):
        raise ValueError("polynomial KRR degrees must be integers")
    if not np.allclose(
        table["rank"].to_numpy(dtype=float),
        table["rank"].to_numpy(dtype=int),
    ):
        raise ValueError("polynomial KRR ranks must be integers")
    table["degree"] = table["degree"].astype(int)
    table["rank"] = table["rank"].astype(int)

    expected = tuple(
        (float(alpha), int(degree))
        for alpha in POLYNOMIAL_KRR_ALPHAS
        for degree in POLYNOMIAL_KRR_DEGREES
    )
    matched_rows: set[int] = set()
    for alpha, degree in expected:
        matches = table.index[
            (table["degree"] == degree)
            & np.isclose(table["alpha"], alpha, rtol=1e-12, atol=0.0)
        ].tolist()
        if len(matches) != 1:
            raise ValueError(
                "polynomial KRR CV results do not cover the declared grid"
            )
        matched_rows.add(matches[0])
    if len(table) != len(expected) or len(matched_rows) != len(expected):
        raise ValueError("polynomial KRR CV results do not cover the declared grid")
    if set(table["rank"]) != set(range(1, len(expected) + 1)):
        raise ValueError("polynomial KRR CV ranks must be a complete permutation")
    winner = table[table["rank"] == 1]
    if len(winner) != 1:
        raise ValueError("polynomial KRR CV results require one rank-one model")
    row = winner.iloc[0]
    selection = PolynomialKRRSelection(
        alpha=float(row["alpha"]),
        degree=int(row["degree"]),
        mean_cv_mse=float(row["mean_validation_mse"]),
    )
    minimum_mse = float(table["mean_validation_mse"].min())
    if not np.isclose(
        selection.mean_cv_mse,
        minimum_mse,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError("polynomial KRR rank-one model does not minimize CV MSE")
    if not np.isclose(
        selection.alpha,
        FROZEN_SELECTED_ALPHA,
        rtol=0.0,
        atol=1e-14,
    ) or selection.degree != FROZEN_SELECTED_DEGREE:
        raise ValueError("polynomial KRR winner differs from the frozen paper model")
    return table.sort_values("rank", kind="mergesort").reset_index(drop=True), selection


def _metadata_payload(
    signature: str,
    selection: PolynomialKRRSelection,
) -> dict[str, object]:
    """Build the stable, human-readable model-selection record."""
    return {
        "schema_version": SELECTION_SCHEMA_VERSION,
        "predictor": MAIN_CONFIG.predictor,
        "seed": GLOBAL_SEED,
        "cv_folds": POLYNOMIAL_KRR_CV_FOLDS,
        "alpha_grid": [float(value) for value in POLYNOMIAL_KRR_ALPHAS],
        "degree_grid": [int(value) for value in POLYNOMIAL_KRR_DEGREES],
        "selected_alpha": selection.alpha,
        "selected_degree": selection.degree,
        "mean_cv_mse": selection.mean_cv_mse,
        "prediction_signature": signature,
        "cv_results_file": FORMAL_CV_RESULTS.name,
        "prediction_cache_file": FORMAL_PREDICTION_CACHE.name,
    }


def _write_metadata(
    path: Path,
    signature: str,
    selection: PolynomialKRRSelection,
) -> None:
    """Atomically write the selected-model metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(
            _metadata_payload(signature, selection),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _validate_metadata(
    path: Path,
    signature: str,
    selection: PolynomialKRRSelection,
) -> None:
    """Require metadata to match the current grid, winner, and data signature."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("formal selected-model metadata is missing or invalid") from error
    if payload != _metadata_payload(signature, selection):
        raise ValueError("formal selected-model metadata is stale or inconsistent")


def load_prediction_cache(
    path: Path,
    signature: str,
    config: ExperimentConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Load the signed cache only when signature, shapes, and values are valid."""
    try:
        with np.load(path, allow_pickle=False) as payload:
            if str(payload["signature"].item()) != signature:
                return None
            arrays = (
                np.asarray(payload["train_predictions"], dtype=float),
                np.asarray(payload["calibration_predictions"], dtype=float),
                np.asarray(payload["test_predictions"], dtype=float),
            )
    except (FileNotFoundError, KeyError, OSError, ValueError):
        return None
    expected_shapes = (
        (config.n_train, config.n_items),
        (config.n_calibration, config.n_items),
        (config.n_test, config.n_items),
    )
    if tuple(array.shape for array in arrays) != expected_shapes:
        return None
    if any(not np.all(np.isfinite(array)) for array in arrays):
        return None
    return arrays


def save_prediction_cache(
    path: Path,
    signature: str,
    train_predictions: np.ndarray,
    calibration_predictions: np.ndarray,
    test_predictions: np.ndarray,
) -> None:
    """Atomically save the three signed prediction matrices."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(
        temporary,
        signature=np.asarray(signature),
        train_predictions=train_predictions,
        calibration_predictions=calibration_predictions,
        test_predictions=test_predictions,
    )
    os.replace(temporary, path)


def load_formal_prediction_evidence(
    config: ExperimentConfig,
    train: FractionalKnapsackSplit,
    *,
    cache_path: Path = FORMAL_PREDICTION_CACHE,
    cv_results_path: Path = FORMAL_CV_RESULTS,
    metadata_path: Path = FORMAL_SELECTION_METADATA,
) -> FormalPredictionEvidence:
    """Load and cross-check the complete formal predictor evidence bundle."""
    try:
        cv_frame = pd.read_csv(cv_results_path, float_precision="round_trip")
    except (FileNotFoundError, OSError, pd.errors.ParserError) as error:
        raise ValueError("formal polynomial KRR CV results are missing or invalid") from error
    _, selection = validate_polynomial_cv_results(cv_frame)
    signature = prediction_cache_signature(config, train, selection)
    _validate_metadata(metadata_path, signature, selection)
    arrays = load_prediction_cache(cache_path, signature, config)
    if arrays is None:
        raise ValueError("formal prediction cache is missing or incompatible")
    return FormalPredictionEvidence(selection, signature, *arrays, cache_hit=True)


def _grid_search_table(search: object) -> pd.DataFrame:
    """Convert a fitted GridSearchCV object into the formal compact schema."""
    return pd.DataFrame(
        {
            "alpha": search.cv_results_[
                "param_regressor__kernel_ridge__alpha"
            ].astype(float),
            "degree": search.cv_results_[
                "param_regressor__kernel_ridge__degree"
            ].astype(int),
            "mean_validation_mse": -search.cv_results_["mean_test_score"],
            "std_validation_mse": search.cv_results_["std_test_score"],
            "rank": search.cv_results_["rank_test_score"],
        }
    )


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write one CSV through an atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def prepare_main_prediction_evidence(
    *,
    force: bool = False,
    cache_path: Path = FORMAL_PREDICTION_CACHE,
    cv_results_path: Path = FORMAL_CV_RESULTS,
    metadata_path: Path = FORMAL_SELECTION_METADATA,
) -> FormalPredictionEvidence:
    """Reuse valid formal evidence or run the training-only grid search once.

    A legacy pair consisting of the validated CV table and signed prediction
    cache may be upgraded by adding metadata without refitting.  Otherwise,
    missing evidence is created from scratch.  Partially present or invalid
    evidence is never silently overwritten; ``force=True`` is required.
    """
    train, calibration, test = generate_splits(MAIN_CONFIG, seed=GLOBAL_SEED)
    paths = (cache_path, cv_results_path, metadata_path)
    if not force:
        try:
            return load_formal_prediction_evidence(
                MAIN_CONFIG,
                train,
                cache_path=cache_path,
                cv_results_path=cv_results_path,
                metadata_path=metadata_path,
            )
        except ValueError as load_error:
            if cv_results_path.is_file() and cache_path.is_file() and not metadata_path.exists():
                cv_table, selection = validate_polynomial_cv_results(
                    pd.read_csv(cv_results_path, float_precision="round_trip")
                )
                signature = prediction_cache_signature(MAIN_CONFIG, train, selection)
                arrays = load_prediction_cache(cache_path, signature, MAIN_CONFIG)
                if arrays is None:
                    raise ValueError(
                        "legacy formal prediction evidence is incompatible; "
                        "rerun with --force"
                    ) from load_error
                _write_metadata(metadata_path, signature, selection)
                return FormalPredictionEvidence(
                    selection,
                    signature,
                    *arrays,
                    cache_hit=True,
                )
            if any(path.exists() for path in paths):
                raise ValueError(
                    "formal predictor evidence is incomplete or inconsistent; "
                    "rerun with --force"
                ) from load_error

    predictor = fit_predictor(MAIN_CONFIG.predictor, train.Z, train.values)
    search = predictor.estimator
    cv_table, selection = validate_polynomial_cv_results(
        _grid_search_table(search)
    )
    predictions = (
        -predictor.predict(train.Z),
        -predictor.predict(calibration.Z),
        -predictor.predict(test.Z),
    )
    signature = prediction_cache_signature(MAIN_CONFIG, train, selection)
    _atomic_write_csv(cv_table, cv_results_path)
    save_prediction_cache(cache_path, signature, *predictions)
    _write_metadata(metadata_path, signature, selection)
    return FormalPredictionEvidence(
        selection,
        signature,
        *predictions,
        cache_hit=False,
    )


def load_formal_spop_threshold(
    performance_path: Path,
    test: FractionalKnapsackSplit,
    *,
    config: ExperimentConfig = MAIN_CONFIG,
) -> float:
    """Load the unique SPO+ threshold from the completed performance evidence."""
    try:
        frame = pd.read_csv(performance_path)
    except (FileNotFoundError, OSError, pd.errors.ParserError) as error:
        raise ValueError("formal performance evidence is missing or invalid") from error
    required = {"test_index", "sample_id", "method", "predictor", "eta"}
    if not required.issubset(frame.columns):
        raise ValueError("formal performance evidence is missing threshold fields")
    expected_rows = config.n_test * len(METHOD_NAMES)
    if len(frame) != expected_rows:
        raise ValueError("formal performance evidence has an incomplete method grid")
    if set(frame["method"]) != set(METHOD_NAMES):
        raise ValueError("formal performance evidence has unexpected methods")
    if set(frame["predictor"]) != {config.predictor}:
        raise ValueError("formal performance evidence uses an unexpected predictor")
    frame = frame.copy()
    frame["test_index"] = pd.to_numeric(frame["test_index"], errors="raise").astype(int)
    frame["sample_id"] = pd.to_numeric(frame["sample_id"], errors="raise").astype(int)
    if frame.duplicated(["test_index", "method"]).any():
        raise ValueError("formal performance evidence has a duplicate method grid")
    method_counts = frame.groupby("test_index", sort=False)["method"].nunique()
    if (
        len(method_counts) != config.n_test
        or not np.all(method_counts.to_numpy(dtype=int) == len(METHOD_NAMES))
    ):
        raise ValueError("formal performance evidence has an incomplete method grid")
    expected_ids = {
        index: int(sample_id)
        for index, sample_id in enumerate(test.sample_ids)
    }
    observed = (
        frame.loc[:, ["test_index", "sample_id"]]
        .drop_duplicates()
        .sort_values("test_index", kind="mergesort")
    )
    if (
        len(observed) != config.n_test
        or observed["test_index"].astype(int).tolist()
        != list(range(config.n_test))
        or observed["sample_id"].astype(int).tolist()
        != [expected_ids[index] for index in range(config.n_test)]
    ):
        raise ValueError("formal performance evidence has mismatched test identities")
    spop = frame[frame["method"].str.startswith("SPO+")]
    values = pd.to_numeric(spop["eta"], errors="raise").drop_duplicates()
    if len(spop) != 2 * config.n_test or len(values) != 1:
        raise ValueError("formal performance evidence lacks one shared SPO+ threshold")
    eta = float(values.iloc[0])
    if not np.isfinite(eta) or eta <= 0.0:
        raise ValueError("formal SPO+ threshold must be positive and finite")
    return eta
