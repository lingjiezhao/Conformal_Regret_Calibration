"""Prepare the single formal polynomial-KRR model-selection record and cache."""

from __future__ import annotations

import argparse

from codes.main_prediction_evidence import prepare_main_prediction_evidence


def main(*, force: bool = False) -> None:
    """Reuse validated evidence or perform the formal grid search once."""
    evidence = prepare_main_prediction_evidence(force=force)
    selection = evidence.selection
    state = "reused" if evidence.cache_hit else "fitted"
    print(
        f"{state} formal polynomial KRR: "
        f"alpha={selection.alpha:.12g}, degree={selection.degree}, "
        f"cv_mse={selection.mean_cv_mse:.12g}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force",
        action="store_true",
        help="rerun CV and replace incomplete or stale formal predictor evidence",
    )
    arguments = parser.parse_args()
    main(force=arguments.force)
