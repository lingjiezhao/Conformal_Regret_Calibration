"""Training-only model selection for the predictor-quality robustness study.

Each candidate predictor is selected by five-fold cross-validation on the
training split alone, then refitted and evaluated on the fixed training,
calibration, and test splits.  The resulting nonnegative value predictions,
selected hyperparameters, cross-validation diagnostics, and a content-derived
cache signature are persisted beneath the prediction-quality output root.

Cache reuse is conservative: a hit requires the same experiment configuration,
estimator specification, global seed, and byte-identical training features and
targets, followed by exact prediction-shape checks.  The polynomial KRR entry
reuses the separately prepared formal selection and prediction cache so the
predictor comparison and the main method comparison refer to the same fitted
predictor evidence.

This module is the authoritative implementation of the five-model supplementary
comparison.  Same-named fixed estimators in :mod:`codes.fk_predictors` are
lightweight generic presets and are not used to produce this comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    GLOBAL_SEED,
    PREDICTION_QUALITY_OUTPUT_ROOT,
    ExperimentConfig,
)
from .fk_predictors import Predictor
from .main_prediction_evidence import (
    FORMAL_CV_RESULTS,
    load_formal_prediction_evidence,
)
from .fractional_knapsack import FractionalKnapsackSplit


PREDICTOR_NAMES = (
    "Ridge",
    "Polynomial KRR",
    "RBF KRR",
    "MLP",
    "Random Forest",
)
CV_FOLDS = 5
CV_N_JOBS = 4


@dataclass(frozen=True)
class PredictionBundle:
    """Validated predictions and model-selection evidence for one predictor.

    Arrays cover the training, calibration, and test populations in that order
    and are copied into read-only storage.  ``selected_parameters`` and
    ``cv_mse`` record the winning training-fold configuration, while
    ``cache_hit`` distinguishes loaded evidence from a fit performed during the
    current invocation.
    """

    name: str
    train_values: np.ndarray
    calibration_values: np.ndarray
    test_values: np.ndarray
    selected_parameters: dict[str, object]
    cv_mse: float
    cache_hit: bool

    def __post_init__(self) -> None:
        """Enforce finite, nonnegative, read-only prediction evidence."""
        arrays = (
            np.asarray(self.train_values, dtype=float),
            np.asarray(self.calibration_values, dtype=float),
            np.asarray(self.test_values, dtype=float),
        )
        if any(array.ndim != 2 or not np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("prediction arrays must be finite matrices")
        if any(np.any(array < 0.0) for array in arrays):
            raise ValueError("value predictions must be nonnegative")
        for field, array in zip(
            ("train_values", "calibration_values", "test_values"), arrays
        ):
            readonly = array.copy()
            readonly.setflags(write=False)
            object.__setattr__(self, field, readonly)
        if self.name not in PREDICTOR_NAMES:
            raise ValueError("unknown prediction-quality predictor")
        if not np.isfinite(self.cv_mse) or self.cv_mse < 0.0:
            raise ValueError("cv_mse must be finite and nonnegative")


def _slug(name: str) -> str:
    """Convert a supported display name into its stable cache-file stem."""
    return name.lower().replace(" ", "_")


def _scaled_regressor(model: object, step_name: str) -> TransformedTargetRegressor:
    """Wrap an estimator with fold-local feature and target standardization.

    Placing preprocessing inside the cross-validation estimator ensures that
    every validation fold is transformed using statistics from its associated
    training folds rather than from the full dataset.
    """
    return TransformedTargetRegressor(
        regressor=Pipeline(
            [("feature_scaler", StandardScaler()), (step_name, model)]
        ),
        transformer=StandardScaler(),
    )


def _search_spec(
    name: str,
    n_features: int,
) -> tuple[object, dict[str, tuple[object, ...]]]:
    """Return the declared estimator and hyperparameter grid for a predictor.

    Stochastic estimators receive ``GLOBAL_SEED`` and the Random Forest remains
    single-threaded internally so outer grid-search parallelism is controlled.
    Polynomial KRR is intentionally excluded because its selected configuration
    is imported from the decision-performance evidence.
    """
    if name == "Ridge":
        estimator = _scaled_regressor(Ridge(), "ridge")
        grid = {
            "regressor__ridge__alpha": tuple(np.logspace(-4, 4, 9)),
        }
    elif name == "RBF KRR":
        estimator = _scaled_regressor(
            KernelRidge(kernel="rbf"),
            "kernel_ridge",
        )
        grid = {
            "regressor__kernel_ridge__alpha": (
                1e-3,
                1e-2,
                1e-1,
                1.0,
                10.0,
            ),
            "regressor__kernel_ridge__gamma": tuple(
                factor / n_features for factor in (0.25, 0.5, 1.0, 2.0)
            ),
        }
    elif name == "MLP":
        estimator = _scaled_regressor(
            MLPRegressor(
                activation="relu",
                solver="adam",
                max_iter=500,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=30,
                random_state=GLOBAL_SEED,
            ),
            "mlp",
        )
        grid = {
            "regressor__mlp__hidden_layer_sizes": ((64,), (128, 64)),
            "regressor__mlp__alpha": (1e-5, 1e-4, 1e-3),
            "regressor__mlp__learning_rate_init": (3e-4, 1e-3),
        }
    elif name == "Random Forest":
        estimator = RandomForestRegressor(
            random_state=GLOBAL_SEED,
            n_jobs=1,
        )
        grid = {
            "n_estimators": (200, 400),
            "min_samples_leaf": (1, 2, 5),
            "max_features": (0.5, 1.0),
        }
    else:
        raise ValueError(f"no new grid search is prescribed for {name}")
    return estimator, grid


def _cache_signature(
    name: str,
    config: ExperimentConfig,
    train: FractionalKnapsackSplit,
) -> str:
    """Hash every input that determines a newly selected predictor.

    The digest covers the global seed, experiment dimensions and split sizes,
    estimator parameters, search grid, fold count, and byte representation of
    training features and targets.  It therefore invalidates stale predictions
    when either data or model-selection policy changes.
    """
    estimator, grid = _search_spec(name, config.n_features)
    digest = hashlib.sha256()
    digest.update(
        repr(
            (
                GLOBAL_SEED,
                config,
                name,
                estimator.get_params(deep=True),
                grid,
                CV_FOLDS,
            )
        ).encode("utf-8")
    )
    for values in (train.Z, train.values):
        array = np.ascontiguousarray(values)
        digest.update(str((array.shape, array.dtype.str)).encode("utf-8"))
        digest.update(array.view(np.uint8))
    return digest.hexdigest()


def _prediction_paths(
    name: str,
    output_root: Path,
) -> tuple[Path, Path, Path]:
    """Return prediction, selected-model, and CV-diagnostic paths for a model."""
    cache = output_root / "cache"
    diagnostics = output_root / "diagnostics"
    slug = _slug(name)
    return (
        cache / f"predictions_{slug}.npz",
        cache / f"selected_{slug}.json",
        diagnostics / f"cv_results_{slug}.csv",
    )


def _load_cached_bundle(
    name: str,
    config: ExperimentConfig,
    signature: str,
    output_root: Path,
) -> PredictionBundle | None:
    """Load a cache only when its signature, metadata, and shapes are valid.

    Missing, incomplete, corrupt, or stale files are treated as cache misses
    rather than partial evidence.  A successful load still passes through
    :class:`PredictionBundle` validation before it can reach an experiment
    runner.
    """
    predictions_path, selected_path, _ = _prediction_paths(name, output_root)
    try:
        with np.load(predictions_path, allow_pickle=False) as payload:
            if str(payload["signature"].item()) != signature:
                return None
            arrays = (
                np.asarray(payload["train_values"], dtype=float),
                np.asarray(payload["calibration_values"], dtype=float),
                np.asarray(payload["test_values"], dtype=float),
            )
        selected = json.loads(selected_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, KeyError, OSError, ValueError, json.JSONDecodeError):
        return None
    expected = (
        (config.n_train, config.n_items),
        (config.n_calibration, config.n_items),
        (config.n_test, config.n_items),
    )
    if tuple(array.shape for array in arrays) != expected:
        return None
    return PredictionBundle(
        name,
        *arrays,
        selected_parameters=dict(selected["selected_parameters"]),
        cv_mse=float(selected["cv_mse"]),
        cache_hit=True,
    )


def _atomic_save_predictions(
    path: Path,
    *,
    signature: str,
    train_values: np.ndarray,
    calibration_values: np.ndarray,
    test_values: np.ndarray,
) -> None:
    """Atomically persist the signature and predictions for all three splits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(
        temporary,
        signature=np.asarray(signature),
        train_values=train_values,
        calibration_values=calibration_values,
        test_values=test_values,
    )
    os.replace(temporary, path)


def _json_value(value: object) -> object:
    """Convert NumPy scalars and tuple parameters to JSON-compatible values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    return value


def _save_selected(
    path: Path,
    *,
    name: str,
    selected_parameters: dict[str, object],
    cv_mse: float,
) -> None:
    """Atomically save the selected parameters and training-fold CV error."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "predictor": name,
        "cv_folds": CV_FOLDS,
        "scoring": "mean_squared_error",
        "selected_parameters": {
            key: _json_value(value) for key, value in selected_parameters.items()
        },
        "cv_mse": float(cv_mse),
    }
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _cv_table(search: GridSearchCV) -> pd.DataFrame:
    """Extract a stable, rank-ordered table of cross-validation diagnostics.

    Negative scikit-learn scores are converted back to mean squared error, and
    parameter columns are sorted so the CSV schema does not depend on mapping
    insertion order.
    """
    table = pd.DataFrame(search.cv_results_)
    parameter_columns = sorted(
        column for column in table.columns if column.startswith("param_")
    )
    selected = [
        *parameter_columns,
        "mean_test_score",
        "std_test_score",
        "rank_test_score",
        "mean_fit_time",
    ]
    result = table[selected].copy()
    result["mean_validation_mse"] = -result.pop("mean_test_score")
    result = result.rename(
        columns={
            "std_test_score": "std_validation_score",
            "rank_test_score": "rank",
        }
    )
    return result.sort_values("rank", kind="mergesort")


def fit_or_load_predictions(
    name: str,
    config: ExperimentConfig,
    train: FractionalKnapsackSplit,
    calibration: FractionalKnapsackSplit,
    test: FractionalKnapsackSplit,
    *,
    output_root: Path = PREDICTION_QUALITY_OUTPUT_ROOT,
) -> PredictionBundle:
    """Load valid prediction evidence or perform training-only model selection.

    On a cache miss, five shuffled folds seeded by ``GLOBAL_SEED`` select the
    lowest-MSE configuration.  The winning estimator is refitted by
    ``GridSearchCV`` on the full training split, then used without refitting for
    train, calibration, and test predictions.  Prediction arrays, the complete
    CV table, and selected-model metadata are written atomically where needed.

    The polynomial KRR route delegates to
    :func:`load_existing_polynomial_predictions` so no second selection run can
    create a predictor mismatch between reported experiments.
    """
    if name == "Polynomial KRR":
        return load_existing_polynomial_predictions(
            config,
            train,
            calibration,
            test,
            output_root=output_root,
        )
    signature = _cache_signature(name, config, train)
    cached = _load_cached_bundle(name, config, signature, output_root)
    if cached is not None:
        return cached

    estimator, grid = _search_spec(name, config.n_features)
    search = GridSearchCV(
        estimator,
        grid,
        scoring="neg_mean_squared_error",
        cv=KFold(n_splits=CV_FOLDS, shuffle=True, random_state=GLOBAL_SEED),
        n_jobs=CV_N_JOBS,
        pre_dispatch=CV_N_JOBS,
        refit=True,
        error_score="raise",
    )
    with parallel_backend("loky", inner_max_num_threads=1):
        search.fit(train.Z, train.values)
    predictor = Predictor(search.best_estimator_, None, None)
    arrays = (
        predictor.predict(train.Z),
        predictor.predict(calibration.Z),
        predictor.predict(test.Z),
    )
    predictions_path, selected_path, cv_path = _prediction_paths(
        name,
        output_root,
    )
    cv_path.parent.mkdir(parents=True, exist_ok=True)
    _cv_table(search).to_csv(cv_path, index=False)
    _atomic_save_predictions(
        predictions_path,
        signature=signature,
        train_values=arrays[0],
        calibration_values=arrays[1],
        test_values=arrays[2],
    )
    selected_parameters = {
        key: _json_value(value) for key, value in search.best_params_.items()
    }
    cv_mse = float(-search.best_score_)
    _save_selected(
        selected_path,
        name=name,
        selected_parameters=selected_parameters,
        cv_mse=cv_mse,
    )
    return PredictionBundle(
        name,
        *arrays,
        selected_parameters=selected_parameters,
        cv_mse=cv_mse,
        cache_hit=False,
    )


def load_existing_polynomial_predictions(
    config: ExperimentConfig,
    train: FractionalKnapsackSplit,
    calibration: FractionalKnapsackSplit,
    test: FractionalKnapsackSplit,
    *,
    output_root: Path = PREDICTION_QUALITY_OUTPUT_ROOT,
) -> PredictionBundle:
    """Reuse and document the shared formal polynomial KRR evidence.

    The source cache stores minimization costs, so the arrays are converted back
    to nonnegative item values and checked against the current split shapes.
    Selected alpha, degree, and CV error are copied into the predictor-quality
    diagnostics, while the prediction arrays are consumed directly from the
    sole formal cache.
    """
    evidence = load_formal_prediction_evidence(config, train)
    arrays = (
        -evidence.train_predictions,
        -evidence.calibration_predictions,
        -evidence.test_predictions,
    )
    expected = (train.values.shape, calibration.values.shape, test.values.shape)
    if tuple(array.shape for array in arrays) != expected:
        raise ValueError("the polynomial KRR prediction cache has unexpected shapes")
    arrays = tuple(np.maximum(array, 0.0) for array in arrays)
    parameters = {
        "regressor__kernel_ridge__alpha": evidence.selection.alpha,
        "regressor__kernel_ridge__degree": evidence.selection.degree,
    }
    source_cv = FORMAL_CV_RESULTS
    cv_table = pd.read_csv(source_cv)
    cv_mse = evidence.selection.mean_cv_mse

    _, selected_path, cv_path = _prediction_paths(
        "Polynomial KRR",
        output_root,
    )
    _save_selected(
        selected_path,
        name="Polynomial KRR",
        selected_parameters=parameters,
        cv_mse=cv_mse,
    )
    cv_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_cv, cv_path)
    return PredictionBundle(
        "Polynomial KRR",
        *arrays,
        selected_parameters=parameters,
        cv_mse=cv_mse,
        cache_hit=True,
    )
