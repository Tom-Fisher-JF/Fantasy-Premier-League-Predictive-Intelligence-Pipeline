# Fantasy Premier League Predictive Intelligence Pipeline

> **Status:** Work in progress — architecture, features, and benchmark results are actively evolving.

An end-to-end Python machine learning pipeline for forecasting Fantasy Premier League (FPL) player performance using strict time-series validation and multi-model benchmarking.

## Overview

Evaluating player performance models with random train/test splits leaks future form into past predictions and overstates accuracy. This pipeline enforces chronological validation splits to mirror real-world gameweek forecasting and compares linear, tree-based, and neural network architectures side by side across consistent error metrics (RMSE and MAE).

## Data Source

Historical 2025–26 FPL gameweek data is sourced from [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League/tree/master/data/2025-26).

## Preliminary Benchmark Results

Models are evaluated on held-out time-series splits across two feature/dataframe setups (`LinearDF` and `TreeDF`). Lower RMSE and MAE indicate better performance.

### `LinearDF` Models

| Rank | Model | Key Parameters | RMSE | MAE |
| :---: | :--- | :--- | :---: | :---: |
| 1 | **XGB_LinearDF** | `n_estimators=500`, `learning_rate=0.03`, ... | **1.8799** | **0.9299** |
| 2 | ExtraTrees_LinearDF | `n_estimators=300`, `max_depth=10`, ... | 1.8861 | 0.9516 |
| 3 | MLP_Tabular_Small | `hidden_layer_sizes=(64, 32)` | 1.8959 | 0.9616 |
| 4 | Ridge_Alpha_100.0 | `alpha=100.0` | 1.9012 | 0.9878 |
| 5 | Ridge_Alpha_10.0 | `alpha=10.0` | 1.9036 | 0.9908 |
| 6 | Ridge_Alpha_1.0 | `alpha=1.0` | 1.9042 | 0.9915 |
| 7 | ElasticNet_Balanced | `alpha=0.1`, `l1_ratio=0.5` | 1.9112 | 1.0203 |

### `TreeDF` Models

| Rank | Model | Key Parameters | RMSE | MAE |
| :---: | :--- | :--- | :---: | :---: |
| 1 | **XGB_TreeDF** | `n_estimators=500`, `learning_rate=0.03`, ... | **1.9226** | **0.9485** |
| 2 | LGBM_Deep | `max_depth=6`, `learning_rate=0.05` | 1.9251 | 0.9483 |
| 3 | LGBM_Shallow | `max_depth=3`, `learning_rate=0.05` | 1.9322 | 0.9607 |

**Key Takeaway (so far):** `XGB_LinearDF` currently leads on both RMSE (`1.8799`) and MAE (`0.9299`), outperforming the `TreeDF` variants (`XGB_TreeDF` at `1.9226` RMSE) as well as linear baselines (`Ridge`, `ElasticNet`) and the small tabular MLP.

## Roadmap

- [ ] **Live Data Ingestion:** Integrate automated tools to fetch and process up-to-date FPL data directly, rather than relying solely on updates pushed to `vaastav/Fantasy-Premier-League`.
- [ ] **Historical Expansion (Optional):** Extend the dataset to seasons prior to 2025–26 while handling missing values to avoid `NaN`s.
- [ ] **Interpretability & Scalability:** Evaluate model interpretability (e.g., feature importance / SHAP) and assess how cleanly the pipeline scales to new features and models.

