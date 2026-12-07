"""Prediction interfaces for the main fractional-knapsack workflow.

This module supplies the formal main-model interface, the validation model,
and lightweight fixed predictor presets used by focused tests.  The separate
``prediction_quality_predictors`` module is authoritative for the formal
five-model supplementary comparison; in particular, the same-named Ridge,
RBF KRR, MLP, and Random Forest branches here are not substitutes for its
cross-validated estimators.

Fitting remains confined to the training split, deterministic random seeds
are applied where an estimator is stochastic, and predicted item values are
converted to the nonnegative support assumed by the data-generating process.

It also implements the contextual scales and local KNN covariance estimates
used by the Box and KNN-Ellipsoid Cost-RO baselines.  Those uncertainty models
are fitted from training observations only; calibration and test contexts are
queries and never influence their fitted parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from joblib import parallel_backend
from sklearn.compose import TransformedTargetRegressor
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from .config import GLOBAL_SEED


POLYNOMIAL_KRR_ALPHAS = tuple(np.logspace(-3, 3, 10))
POLYNOMIAL_KRR_DEGREES = (2, 3, 4)
POLYNOMIAL_KRR_CV_FOLDS = 5
POLYNOMIAL_KRR_N_JOBS = 4


def _validate_training_data(Z: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize aligned feature and multi-item target matrices.

    Both arrays must contain the same positive number of observations and only
    finite values.  Returning float arrays here gives every downstream
    estimator a common input contract without changing the train/calibration
    separation enforced by its caller.
    """
    Z = np.asarray(Z, dtype=float)
    V = np.asarray(V, dtype=float)
    if Z.ndim != 2 or V.ndim != 2 or Z.shape[0] != V.shape[0] or Z.shape[0] == 0:
        raise ValueError("features and targets must be nonempty matching matrices")
    if not np.all(np.isfinite(Z)) or not np.all(np.isfinite(V)):
        raise ValueError("features and targets must be finite")
    return Z, V


@dataclass
class Predictor:
    """Uniform prediction wrapper for the supported value estimators.

    Some estimators contain their own feature and target transformations,
    whereas Ridge, RBF KRR, and MLP use scalers stored explicitly on this
    wrapper.  ``predict`` reverses any target scaling, restores a two-dimensional
    item matrix, and clips tiny or genuine negative value predictions to the
    nonnegative support used by the optimization experiments.
    """

    estimator: object
    feature_scaler: StandardScaler | None
    target_scaler: StandardScaler | None

    def predict(self, Z: np.ndarray) -> np.ndarray:
        """Predict nonnegative item values for a finite feature matrix.

        The same transformations fitted on the training split are reused
        without refitting.  A single-output estimator is promoted to a column
        matrix so callers always receive shape ``(n_contexts, n_items)``.
        """
        Z = np.asarray(Z, dtype=float)
        if Z.ndim != 2:
            raise ValueError("features must be a matrix")
        transformed = self.feature_scaler.transform(Z) if self.feature_scaler is not None else Z
        prediction = np.asarray(self.estimator.predict(transformed), dtype=float)
        if prediction.ndim == 1:
            prediction = prediction[:, None]
        if self.target_scaler is not None:
            prediction = self.target_scaler.inverse_transform(prediction)
        return np.maximum(prediction, 0.0)


def _polynomial_krr_regressor(
    n_features: int,
    *,
    alpha: float = 1.0,
    degree: int = 3,
) -> TransformedTargetRegressor:
    """Construct the scaled multi-output polynomial kernel-ridge estimator.

    Feature and target standardization are fitted inside the estimator, which
    lets cross-validation refit preprocessing independently within every
    training fold.  ``gamma`` is normalized by the feature dimension and
    ``coef0=1`` retains lower-order terms in the polynomial kernel.
    """
    return TransformedTargetRegressor(
        regressor=Pipeline(
            [
                ("feature_scaler", StandardScaler()),
                (
                    "kernel_ridge",
                    KernelRidge(
                        alpha=alpha,
                        kernel="poly",
                        degree=degree,
                        gamma=1.0 / n_features,
                        coef0=1.0,
                    ),
                ),
            ]
        ),
        transformer=StandardScaler(),
    )


def fit_predictor(name: str, Z: np.ndarray, V: np.ndarray) -> Predictor:
    """Fit one named value predictor using training observations only.

    ``Polynomial Kernel Ridge CV`` performs five-fold training-only selection
    over the declared alpha-degree grid.  Random Forest and MLP use
    ``GLOBAL_SEED``; Ridge and RBF KRR are deterministic fixed configurations.
    Models requiring explicit scaling fit both feature and target scalers on
    ``Z`` and ``V`` before estimator fitting.

    The returned :class:`Predictor` standardizes prediction shape and
    nonnegativity.  Calibration and test arrays are intentionally absent from
    this API, preventing accidental leakage into model selection.
    """
    Z, V = _validate_training_data(Z, V)
    if name == "Polynomial Kernel Ridge CV":
        estimator = GridSearchCV(
            _polynomial_krr_regressor(Z.shape[1]),
            {
                "regressor__kernel_ridge__alpha": POLYNOMIAL_KRR_ALPHAS,
                "regressor__kernel_ridge__degree": POLYNOMIAL_KRR_DEGREES,
            },
            scoring="neg_mean_squared_error",
            cv=POLYNOMIAL_KRR_CV_FOLDS,
            n_jobs=POLYNOMIAL_KRR_N_JOBS,
            pre_dispatch=POLYNOMIAL_KRR_N_JOBS,
        )
        with parallel_backend("loky", inner_max_num_threads=1):
            estimator.fit(Z, V)
        return Predictor(estimator, None, None)
    if name == "Random Forest":
        estimator = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=GLOBAL_SEED, n_jobs=1)
        estimator.fit(Z, V)
        return Predictor(estimator, None, None)
    feature_scaler = StandardScaler().fit(Z)
    target_scaler = StandardScaler().fit(V)
    standardized_Z = feature_scaler.transform(Z)
    standardized_V = target_scaler.transform(V)
    if name == "Ridge":
        estimator = Ridge(alpha=1.0)
    elif name == "RBF Kernel Ridge":
        estimator = KernelRidge(alpha=0.1, kernel="rbf", gamma=0.03)
    elif name == "MLP":
        estimator = MLPRegressor(
            hidden_layer_sizes=(128, 64), activation="relu", solver="adam", alpha=1e-4,
            learning_rate_init=1e-3, max_iter=500, early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=30, random_state=GLOBAL_SEED,
        )
    else:
        raise ValueError(f"unsupported predictor: {name}")
    estimator.fit(standardized_Z, standardized_V)
    return Predictor(estimator, feature_scaler, target_scaler)


@dataclass
class BoxScaleModel:
    """Per-item conditional residual scales for the contextual box baseline.

    Each component model estimates the 0.8 conditional quantile of the
    corresponding absolute training residual.  Predictions are floored at a
    small positive value so standardized box scores remain finite.
    """

    models: tuple[GradientBoostingRegressor, ...]

    def predict(self, Z: np.ndarray) -> np.ndarray:
        """Return strictly positive itemwise residual scales for each context."""
        Z = np.asarray(Z, dtype=float)
        if Z.ndim != 2:
            raise ValueError("features must be a matrix")
        return np.maximum(np.column_stack([model.predict(Z) for model in self.models]), 1e-6)


def fit_box_scale_model(Z: np.ndarray, absolute_residuals: np.ndarray) -> BoxScaleModel:
    """Fit one deterministic quantile-boosting scale model per item.

    Inputs are training features and nonnegative absolute residuals from the
    fitted value predictor.  Separate item models preserve contextual and
    coordinate-specific scale, which is later calibrated through the maximum
    standardized residual score of the Box Cost-RO uncertainty set.
    """
    Z, absolute_residuals = _validate_training_data(Z, absolute_residuals)
    if np.any(absolute_residuals < 0.0):
        raise ValueError("absolute_residuals must be nonnegative")
    models = []
    for item in range(absolute_residuals.shape[1]):
        model = GradientBoostingRegressor(loss="quantile", alpha=0.8, n_estimators=40, max_depth=2, random_state=GLOBAL_SEED)
        model.fit(Z, absolute_residuals[:, item])
        models.append(model)
    return BoxScaleModel(tuple(models))


@dataclass(frozen=True)
class KNNStatistics:
    """Local cost center and regularized covariance for one query context.

    ``min_eigenvalue`` records the covariance spectrum before optional jitter;
    ``jitter`` records the added diagonal value.  Saving both fields makes the
    positive-definiteness safeguard independently auditable in result rows.
    """

    k: int
    mean: np.ndarray
    covariance: np.ndarray
    min_eigenvalue: float
    jitter: float


def knn_mahalanobis_score(
    cost: np.ndarray, statistics: KNNStatistics
) -> float:
    """Compute one nonnegative local KNN-Ellipsoid calibration score."""
    vector = np.asarray(cost, dtype=float)
    mean = np.asarray(statistics.mean, dtype=float)
    covariance = np.asarray(statistics.covariance, dtype=float)
    if (
        vector.ndim != 1
        or mean.ndim != 1
        or vector.shape != mean.shape
        or covariance.shape != (mean.size, mean.size)
    ):
        raise ValueError(
            "cost, KNN mean, and covariance must have compatible dimensions"
        )
    if (
        not np.all(np.isfinite(vector))
        or not np.all(np.isfinite(mean))
        or not np.all(np.isfinite(covariance))
    ):
        raise ValueError("cost and KNN statistics must be finite")
    displacement = vector - mean
    squared = float(
        displacement @ np.linalg.solve(covariance, displacement)
    )
    if squared < -1e-10:
        raise RuntimeError(
            "KNN Mahalanobis calibration score is numerically negative"
        )
    return float(np.sqrt(max(0.0, squared)))


def _knn_statistics(neighbors: np.ndarray, k: int) -> KNNStatistics:
    """Estimate a positive-definite Ledoit-Wolf covariance from KNN costs.

    The covariance is symmetrized and receives scale-aware diagonal jitter only
    when its smallest eigenvalue is below the prescribed threshold.  The final
    positive-definiteness check prevents an invalid Mahalanobis score or
    ellipsoidal Cost-RO solve from entering reported evidence.
    """
    covariance = LedoitWolf(assume_centered=False).fit(neighbors).covariance_
    covariance = (covariance + covariance.T) / 2.0
    min_eigenvalue = float(np.linalg.eigvalsh(covariance).min())
    jitter = 1e-8 * float(np.trace(covariance)) / covariance.shape[0] if min_eigenvalue < 1e-10 else 0.0
    if jitter:
        covariance = covariance + jitter * np.eye(covariance.shape[0])
    if float(np.linalg.eigvalsh(covariance).min()) <= 0.0:
        raise ValueError("KNN covariance is not positive definite after prescribed jitter")
    return KNNStatistics(k, neighbors.mean(axis=0), covariance, min_eigenvalue, jitter)


@dataclass(frozen=True)
class FittedKNNStatistics:
    """Training-fitted KNN state shared by calibration and test queries.

    Feature standardization and the cost reference population are fixed once
    from the training split.  Read-only arrays guard against accidental mutation
    while repeated queries compute deterministic nearest-neighbor sets using a
    stable sort.  This makes calibration and test statistics comparable without
    allowing either split to alter the fitted neighborhood geometry.
    """

    standardized_training: np.ndarray
    costs_training: np.ndarray
    scaler: StandardScaler
    k: int = 100

    @classmethod
    def fit(
        cls, Z_train: np.ndarray, costs_train: np.ndarray, k: int = 100
    ) -> "FittedKNNStatistics":
        """Fit the prescribed 100-neighbor feature metric on training data.

        The method stores standardized training contexts and their aligned cost
        vectors.  It rejects smaller training populations and alternative
        neighborhood sizes so reproduced KNN-Ellipsoid results cannot silently
        use a different baseline.
        """
        Z_train, costs_train = _validate_training_data(Z_train, costs_train)
        if k != 100:
            raise ValueError("the prescribed KNN neighborhood size is 100")
        if Z_train.shape[0] < k:
            raise ValueError("training split must contain at least 100 observations")
        scaler = StandardScaler().fit(Z_train)
        standardized = np.asarray(scaler.transform(Z_train), dtype=float)
        standardized.setflags(write=False)
        costs = np.asarray(costs_train, dtype=float).copy()
        costs.setflags(write=False)
        return cls(standardized, costs, scaler, k)

    def query(self, query: np.ndarray) -> KNNStatistics:
        """Compute local cost statistics for one finite feature vector.

        Squared Euclidean distances are evaluated in training-standardized
        feature space.  Stable sorting provides deterministic tie handling, and
        the selected cost vectors are summarized by :func:`_knn_statistics`.
        """
        query = np.asarray(query, dtype=float)
        if query.shape != (self.standardized_training.shape[1],) or not np.all(np.isfinite(query)):
            raise ValueError("query must be one finite feature vector")
        standardized_query = self.scaler.transform(query[None, :])[0]
        distances = np.sum((self.standardized_training - standardized_query) ** 2, axis=1)
        indices = np.argsort(distances, kind="mergesort")[: self.k]
        return _knn_statistics(self.costs_training[indices], self.k)

    def query_many(self, queries: np.ndarray) -> tuple[KNNStatistics, ...]:
        """Query an aligned feature matrix without changing fitted KNN state."""
        queries = np.asarray(queries, dtype=float)
        if (
            queries.ndim != 2
            or queries.shape[1] != self.standardized_training.shape[1]
            or not np.all(np.isfinite(queries))
        ):
            raise ValueError("queries must be a finite feature matrix")
        return tuple(self.query(query) for query in queries)


def knn_local_statistics(Z_train: np.ndarray, costs_train: np.ndarray, query: np.ndarray, k: int = 100) -> KNNStatistics:
    """Build one-off training-standardized KNN statistics for a single query.

    This convenience path is mathematically equivalent to fitting
    :class:`FittedKNNStatistics` and calling ``query`` once: features are scaled
    from training data, the nearest 100 contexts are chosen by stable distance
    ordering, and their costs define a regularized Ledoit-Wolf covariance.
    """
    Z_train, costs_train = _validate_training_data(Z_train, costs_train)
    query = np.asarray(query, dtype=float)
    if query.shape != (Z_train.shape[1],) or not np.all(np.isfinite(query)):
        raise ValueError("query must be one finite feature vector")
    if k != 100:
        raise ValueError("the prescribed KNN neighborhood size is 100")
    if Z_train.shape[0] < k:
        raise ValueError("training split must contain at least 100 observations")
    scaler = StandardScaler().fit(Z_train)
    distances = np.sum((scaler.transform(Z_train) - scaler.transform(query[None, :])) ** 2, axis=1)
    indices = np.argsort(distances, kind="mergesort")[:k]
    neighbors = costs_train[indices]
    return _knn_statistics(neighbors, k)
