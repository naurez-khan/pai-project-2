# Code Similarity — scikit-learn ML Pipeline

An end-to-end `scikit-learn` machine learning pipeline that predicts whether two Python programs solve the same coding problem. It combines leakage-free problem-level splitting, safe static code feature extraction (AST and tokenization without code execution), preprocessing and model training inside a unified `Pipeline`, group-aware cross-validated hyperparameter tuning (`GridSearchCV`), held-out test set evaluation, and an interactive Streamlit dashboard.

## Setup

Open PowerShell in the `project2` directory (Python 3.12 or 3.13):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Pipeline Stages

| Stage | Script | Description |
|---|---|---|
| **01** | `pipeline/08_build_pairs_and_split.py` | Splits `problem_id`s 80/20 (train / held-out test) to prevent data leakage, builds balanced solution pairs, and extracts 6 static similarity features. |
| **02** | `pipeline/09_train_and_tune.py` | Runs 5-fold `StratifiedGroupKFold` `GridSearchCV` over a `Pipeline` (`SimpleImputer` -> scaler/passthrough -> `LogisticRegression` / `RandomForestClassifier` / `HistGradientBoostingClassifier`) and saves the best model. |
| **03** | `pipeline/10_evaluate_test_set.py` | Evaluates the saved `.joblib` pipeline once on the held-out test set, computes permutation feature importances, and generates metrics, charts, and a report. |

## Run the ML Pipeline

```powershell
.\.venv\Scripts\python.exe pipeline/08_build_pairs_and_split.py
.\.venv\Scripts\python.exe pipeline/09_train_and_tune.py
.\.venv\Scripts\python.exe pipeline/10_evaluate_test_set.py
```

## Tests and Dashboard

```powershell
# Run automated unit and ML integration tests
.\.venv\Scripts\python.exe -m pytest tests -q

# Launch the Streamlit ML dashboard (includes live code pair comparison)
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Project Structure

- `common.py`: Static AST/token code analyzer (`analyze`) and pairwise similarity features (`pair_features`).
- `stage2.py`: ML pipeline implementation (`build_pairs_and_split`, `train_and_tune`, `evaluate_test_set`, `predict_code_pair`).
- `pipeline/`: Runnable ML stage scripts (`08_build_pairs_and_split.py`, `09_train_and_tune.py`, `10_evaluate_test_set.py`).
- `app.py`: Streamlit dashboard displaying held-out test metrics, cross-validation leaderboard, evaluation charts, and live code comparison.
- `data/`: Input SQLite corpus (`code_similarity.db`) and generated pair datasets (`pairs_train.csv`, `pairs_test.csv`).
- `models/`: Serialized best `scikit-learn` `Pipeline` (`code_similarity_pipeline.joblib`).
- `reports/`: Split summary, CV results, best parameters, held-out test metrics, feature importance, charts (`ml_evaluation.png`), and evaluation report (`model_evaluation.md`).
- `tests/`: Unit tests for static analysis and end-to-end ML pipeline tests.
