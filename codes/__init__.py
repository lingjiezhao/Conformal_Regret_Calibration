"""Reproducible fractional-knapsack experiments for Conformal Regret Sets.

The package exposes immutable formal configurations while keeping generation,
optimization, validation, and manuscript reporting in auditable modules.
"""

from .config import GLOBAL_SEED, MAIN_CONFIG, VALIDATION_CONFIG

__all__ = ["GLOBAL_SEED", "MAIN_CONFIG", "VALIDATION_CONFIG"]
