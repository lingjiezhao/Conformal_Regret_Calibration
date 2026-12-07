# Conformal Regret Calibration

Reproduction code for **Beyond Prediction Residuals: Conformal Regret Calibration for Robust Contextual Linear Optimization** (AAAI-27) by Lingjie Zhao, Hansheng Jiang, and Wei Qi.

## Run the experiments

Use Python 3.12 and a valid Gurobi license that supports the full models. From the repository root, run

```bash
python -m pip install -r requirements.txt
python -m codes.scripts.run_reproduction --mode full
```

The full run performs cross-validation, solves the optimization models, checks the certificates, and generates the tables and figures. It can take several hours. Use `--dry-run` to inspect the commands. After a complete run, `--mode aggregate-only` rebuilds the reports from the local experiment records.

## Data and settings

All data are synthetic. [The generator](codes/fractional_knapsack.py) creates the training, calibration, and test splits with seed 42 using the [paper configurations](codes/config.py). No data download is required.

| Experiment | Items | Features | Train | Calibration | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact validation and set coverage | 8 | 8 | 2,000 | 1,000 | 500 |
| Decision performance, anytime certificates, and predictor comparison | 20 | 15 | 5,000 | 2,000 | 500 |

The dependency versions match Appendix B.11 (Python 3.12.7). Solver timings depend on the machine. Table 3 reports search time in milliseconds and solve time in seconds. The raw timing columns use seconds.

## Find the outputs

The runner writes to `codes/results/`. Each folder below contains its own `tables/` or `figures/` directory. Tables are available as CSV files and figures as PDF and PNG files.

| Paper | Folder | File stem |
| --- | --- | --- |
| Figure 1 | `section6_full_action` | `section6_geometry` |
| Figure 2 | `section6_full_action` | `validation_active_margin` |
| Figure 3 | `section6_anytime` | `anytime_certification` |
| Figure 4 | `section6_cost_ro` | `performance_quantiles` |
| Table 1 | `section6_set_coverage` | `set_coverage_main` |
| Table 2 | `section6_cost_ro` | `performance_main` |
| Table 3 | `section6_anytime` | `anytime_summary` |
| Table 4 | `section6_set_coverage` | `set_coverage_comparison` |
| Table 5 | `section6_set_coverage` | `set_certificate_scale` |
| Table 6 | `section6_full_action` | `validation_coverage` |
| Table 7 | `section6_prediction_quality` | `prediction_quality` |

The main experiment also writes vertex and active-piece counts to `section6_cost_ro/diagnostics/active_piece_distribution/` and checks the 100-piece cap under `section6_cost_ro/diagnostics/active_piece_cap_audit/`.
