"""Reproducibility constants shared by the fractional-knapsack experiments.

The two frozen configurations define the data dimensions, split sizes,
miscoverage levels, and predictor names used by the validation and main
experiments.  Every runner draws the train/calibration/test split with
``GLOBAL_SEED`` and writes only beneath the output roots declared here, which
makes the population behind each reported table explicit and repeatable.

Solver tolerances are centralized alongside the experimental design so that
independent feasibility and optimality checks use the same numerical contract.
The historical ``section6_*`` directory names are retained only for artifact
compatibility; they are not references to manuscript section numbering.
"""

from dataclasses import dataclass
from pathlib import Path


GLOBAL_SEED = 42
VERTEX_TOL = 1e-9
GUROBI_MIP_GAP = 1e-6
GUROBI_FEASIBILITY_TOL = 1e-7
GUROBI_OPTIMALITY_TOL = 1e-7
OUTPUT_ROOT = Path("codes/results/section6_full_action")
PERFORMANCE_OUTPUT_ROOT = Path("codes/results/section6_cost_ro")
PREDICTION_QUALITY_OUTPUT_ROOT = Path(
    "codes/results/section6_prediction_quality"
)
METHOD_NAMES = (
    "Nominal PTO",
    "SPO+ Pure RR",
    "SPO+ Continuous RR",
    "Conformal Residual-L2 Cost-RO",
    "Conformal Box Cost-RO",
    "KNN-Ellipsoid Cost-RO",
)


@dataclass(frozen=True)
class ExperimentConfig:
    """Immutable specification of one train/calibration/test experiment.

    ``n_train`` observations are available for predictor fitting and
    training-only model selection.  ``n_calibration`` distinct observations
    determine split-conformal thresholds for every value in ``alphas``;
    ``n_test`` further observations are reserved for final evaluation.
    ``n_items`` fixes the downstream fractional-knapsack dimension and
    ``n_features`` fixes the contextual feature dimension.

    Construction validates the population sizes and alpha grid immediately so
    a malformed configuration cannot silently label an output file as a formal
    experiment.
    """

    n_items: int
    n_features: int
    n_train: int
    n_calibration: int
    n_test: int
    alphas: tuple[float, ...]
    predictor: str

    def __post_init__(self) -> None:
        """Reject invalid dimensions, split sizes, alpha grids, or predictor tags."""
        if any(value <= 0 for value in (self.n_items, self.n_features, self.n_train, self.n_calibration, self.n_test)):
            raise ValueError("all dimensions and split sizes must be positive")
        if self.n_features < 2:
            raise ValueError("n_features must allow two irrelevant features")
        if not self.alphas or any(not 0.0 < alpha < 1.0 for alpha in self.alphas):
            raise ValueError("alphas must lie strictly between zero and one")
        if len(set(self.alphas)) != len(self.alphas):
            raise ValueError("alphas must be unique")
        if not self.predictor:
            raise ValueError("predictor must be nonempty")


VALIDATION_CONFIG = ExperimentConfig(
    n_items=8,
    n_features=8,
    n_train=2000,
    n_calibration=1000,
    n_test=500,
    alphas=(0.05, 0.10, 0.20, 0.30, 0.40),
    predictor="RBF Kernel Ridge",
)
MAIN_CONFIG = ExperimentConfig(
    n_items=20,
    n_features=15,
    n_train=5000,
    n_calibration=2000,
    n_test=500,
    alphas=(0.10,),
    predictor="Polynomial Kernel Ridge CV",
)
