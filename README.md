# Adaptive CDCL SAT Solver

A Conflict-Driven Clause Learning (CDCL) SAT solver in Python combined with structural CNF feature extraction and a machine learning selector (`extra_trees`) that chooses a branching heuristic (`first`, `dlis`, `jeroslow_wang`, `vsids`) before solving.

## Overview

In SAT solving, no single branching heuristic dominates across every formula structure. Clause lengths, clause-to-variable ratios, constraint tightness, polarity skew, and structural patterns (such as graph coloring or XOR constraints) all influence search efficiency. This project pairs a complete CDCL solver with a machine learning heuristic selector trained on a 480-instance benchmark dataset spanning eight structural regimes.

## Key Capabilities & Architecture

- **CDCL Solver (`solver/`):**
  - DIMACS `.cnf` file parsing and clause representation.
  - Unit propagation supporting both scan-based and two-watched-literals modes.
  - 1-UIP conflict analysis, learned clause generation, and non-chronological backtracking.
  - Four branching heuristics: `first`, `dlis`, `jeroslow_wang`, and `vsids`.
- **Structural Feature Extraction & Analysis (`features/`):**
  - Extracts structural features from CNF formulas (clause counts and length distributions, literal polarity counts/balance, variable occurrence statistics, and constraint ratios).
  - Computes between-class variance to examine which structural features separate winning heuristics.
- **Dataset Generation, Training & Evaluation (`ml/`):**
  - Generates 480 variable-clause-length CNF instances across 8 regimes (`60` instances per regime), benchmarks all four heuristics per instance, and assigns ground-truth `best_heuristic` labels.
  - Trains and cross-validates candidate classifiers (`random_forest`, `extra_trees`, `gradient_boosting`, `hist_gradient_boosting`, `logistic_regression`) using a `384` / `96` (`80/20`) train/holdout split and saves the selected bundle (`extra_trees`) to `models/heuristic_selector.joblib`.
  - Evaluates `ml_adaptive` against fixed heuristics and an oracle baseline across runtime, decisions, conflicts, propagations, learned clauses, backtracks, oracle match rate, and near-optimal rate.

## Repository Structure

```text
├── main.py                        # CLI entry point (--adaptive or --strategy / --propagation)
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
├── solver/                        # CDCL solver, parser, propagation, conflict analysis, heuristics
├── features/                      # CNF feature extraction and between-class feature analysis
├── ml/                            # 480-instance dataset generation, training, and evaluation
├── data/
│   ├── heuristic_dataset.csv      # 480-instance benchmark dataset
│   ├── project_dataset_480.csv    # Dedicated copy of the 480-instance project dataset
│   └── dimacs_480/                # Exported 480 benchmark instances in DIMACS .cnf format
├── models/
│   └── heuristic_selector.joblib  # Saved trained ML heuristic selector bundle
└── artifacts/                     # Feature analysis and evaluation outputs (CSV summaries and plots)
```

## Installation

Install the dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Usage

### Solve a DIMACS CNF Instance

Run with ML-adaptive heuristic selection (`extra_trees`):

```bash
python main.py data/benchmarks/sample.cnf --adaptive
```

Run with a fixed heuristic and propagation strategy:

```bash
python main.py data/benchmarks/sample.cnf --strategy dlis --propagation watched
```

### Run the Full Pipeline (480 Instances)

```bash
python -m ml.dataset_generation
python -m features.feature_analysis
python -m ml.train
python -m ml.evaluate
```

## Experimental Results (480-Instance Benchmark)

The dataset consists of 480 instances (382 SAT, 98 UNSAT; 60 per regime) across the following structural regimes:

- `variable_length_ksat`
- `phase_transition_varied`
- `underconstrained_varied`
- `overconstrained_varied`
- `planted_sat_varied`
- `graph_coloring`
- `variable_xor_sat`
- `skewed_polarity_varied`

### Classification Performance (96-Instance Holdout Split)

- **Selected Model:** `extra_trees` (highest cross-validation Macro F1 at 0.3630 ± 0.0484)
- **Holdout Accuracy:** 0.4792
- **Holdout Macro F1:** 0.4732
- **Holdout Weighted F1:** 0.4828
- **Oracle Match Rate:** 0.4792
- **Near-Optimal Rate:** 0.9479

### Solver Performance Across Policies (Mean per Holdout Instance)

| Policy                      | Mean Runtime (s) | Mean Decisions | Mean Conflicts | Mean Propagations | Oracle Match Rate | Near-Optimal Rate |
|-----------------------------|-----------------:|---------------:|---------------:|------------------:|------------------:|------------------:|
| `fixed:first`               |         0.000479 |         10.552 |          1.854 |            28.271 |            0.1979 |            0.8021 |
| `fixed:dlis`                |         0.001866 |          9.594 |          0.865 |            15.365 |            0.4479 |            0.9479 |
| `fixed:jeroslow_wang`       |         0.002136 |         10.104 |          0.719 |            13.365 |            0.2292 |            0.9896 |
| `fixed:vsids`               |         0.000490 |         10.563 |          1.969 |            29.146 |            0.1250 |            0.7917 |
| `ml_adaptive` (extra_trees) |         0.001650 |          8.531 |          1.010 |            17.698 |            0.4792 |            0.9479 |
| `oracle_best`               |         0.001416 |          7.688 |          0.594 |            14.656 |            1.0000 |            1.0000 |

`ml_adaptive` (`extra_trees`) achieves the lowest mean decisions (8.531) among all evaluated policies and the highest non-oracle match rate (0.4792), with a 0.9479 near-optimal rate and 0.231 mean conflicts on `planted_sat_varied`.
