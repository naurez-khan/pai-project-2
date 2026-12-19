# How to Run Project 2 — scikit-learn ML Pipeline

## 1. One-Time Setup

Open PowerShell inside the project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(If you are using the shared virtual environment from `stage1_kit`, replace `.\.venv\Scripts\python.exe` with `..\stage1_kit\.venv\Scripts\python.exe`.)*

---

## 2. Run Everything in One Command

```powershell
.\.venv\Scripts\python.exe pipeline/08_build_pairs_and_split.py; .\.venv\Scripts\python.exe pipeline/09_train_and_tune.py; .\.venv\Scripts\python.exe pipeline/10_evaluate_test_set.py; .\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## 3. Run Step by Step

```powershell
# Build leakage-free train/test pairs (split by problem_id)
.\.venv\Scripts\python.exe pipeline/08_build_pairs_and_split.py

# Run 5-fold StratifiedGroupKFold GridSearchCV and save winning Pipeline
.\.venv\Scripts\python.exe pipeline/09_train_and_tune.py

# Evaluate once on the held-out test set and generate plots/report
.\.venv\Scripts\python.exe pipeline/10_evaluate_test_set.py

# Run tests
.\.venv\Scripts\python.exe -m pytest tests --basetemp=.pytest_tmp -q

# Launch Streamlit dashboard (http://localhost:8501)
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## 4. Quick Live Prediction Check

```powershell
.\.venv\Scripts\python.exe -c "import joblib, pandas as pd; m = joblib.load('models/code_similarity_pipeline.joblib'); row = pd.read_csv('data/pairs_test.csv').iloc[[0]]; print('Pred:', m.predict(row[m.feature_names_in_])[0], 'Prob:', round(m.predict_proba(row[m.feature_names_in_])[0,1], 4), 'Actual:', row['label'].iloc[0])"
```
