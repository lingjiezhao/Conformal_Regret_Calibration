"""Run the documented experiment workflow without duplicating scientific logic."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Callable, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ReproductionStep:
    """One fail-fast invocation of an existing experiment entry point."""

    name: str
    command: tuple[str, ...]


_FULL_STEPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("prepare main predictor", "prepare_main_predictor", ()),
    ("run decision performance", "run_fk_performance", ()),
    (
        "count active pieces",
        "analyze_active_piece_distribution",
        (),
    ),
    ("audit the active-piece cap", "audit_active_piece_cap", ()),
    (
        "build performance artifacts",
        "build_manuscript_artifacts",
        ("--performance-only",),
    ),
    ("run validation", "run_fk_validation", ()),
    (
        "build validation artifacts",
        "build_manuscript_artifacts",
        ("--validation-only",),
    ),
    ("run calibrated-set coverage", "run_fk_set_coverage", ()),
    (
        "run predictor-quality comparison",
        "run_fk_prediction_quality",
        ("--predictor", "all"),
    ),
    ("run anytime experiment", "run_fk_anytime", ("--progress",)),
)

_AGGREGATE_STEPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "build performance artifacts",
        "build_manuscript_artifacts",
        ("--performance-only",),
    ),
    (
        "build validation artifacts",
        "build_manuscript_artifacts",
        ("--validation-only",),
    ),
    (
        "assemble calibrated-set coverage",
        "run_fk_set_coverage",
        ("--assemble-only",),
    ),
    (
        "aggregate predictor-quality comparison",
        "run_fk_prediction_quality",
        ("--aggregate-only",),
    ),
    (
        "aggregate anytime experiment",
        "run_fk_anytime",
        ("--aggregate-only",),
    ),
)


def build_command_plan(
    mode: str,
    *,
    python_executable: str | None = None,
) -> tuple[ReproductionStep, ...]:
    """Return the ordered commands for one documented reproduction mode."""
    if mode == "full":
        specifications = _FULL_STEPS
    elif mode == "aggregate-only":
        specifications = _AGGREGATE_STEPS
    else:
        raise ValueError(f"unsupported reproduction mode: {mode!r}")

    interpreter = sys.executable if python_executable is None else python_executable
    return tuple(
        ReproductionStep(
            name=name,
            command=(
                interpreter,
                "-m",
                f"codes.scripts.{module}",
                *arguments,
            ),
        )
        for name, module, arguments in specifications
    )


def format_command(command: Sequence[str]) -> str:
    """Format an argv sequence for unambiguous, cross-platform display."""
    return shlex.join(command)


def execute_plan(
    steps: Sequence[ReproductionStep],
    *,
    dry_run: bool = False,
    runner: Callable[..., subprocess.CompletedProcess[object]] = subprocess.run,
) -> None:
    """Print and execute steps in order, stopping at the first failure."""
    total = len(steps)
    for index, step in enumerate(steps, start=1):
        print(
            f"[{index}/{total}] {step.name}: {format_command(step.command)}",
            flush=True,
        )
        if not dry_run:
            runner(step.command, cwd=REPOSITORY_ROOT, check=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("full", "aggregate-only"),
        default="full",
        help="run all experiments or only rebuild artifacts from raw evidence",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the ordered commands without executing them",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    execute_plan(
        build_command_plan(arguments.mode),
        dry_run=arguments.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
