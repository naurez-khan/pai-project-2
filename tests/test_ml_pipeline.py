"""Offline integration tests for Stage 2 leakage-free splitting, tuning, and evaluation."""
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import FEATURES
from stage2 import predict_code_pair


def _seed_synthetic_db(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for pid in range(25):
        for idx in range(3):
            if pid % 2 == 0:
                code = f"def solve_{pid}_{idx}(n):\n    total = {idx}\n    for i in range(n):\n        total += i\n    return total\n"
            else:
                code = f"def alt_{pid}_{idx}(x, y):\n    if x > y:\n        return x - y + {idx}\n    return y - x + {idx}\n"
            rows.append((f"train:{pid}:{idx}", pid, "interview", code, f"h_{pid}_{idx}", f"ch_{pid}_{idx}", 5, 25, 30))

    with sqlite3.connect(data_dir / "code_similarity.db") as conn:
        conn.execute(
            """CREATE TABLE solutions (
                solution_id TEXT PRIMARY KEY, problem_id INTEGER NOT NULL, difficulty TEXT NOT NULL,
                code TEXT NOT NULL, code_hash TEXT NOT NULL, canonical_hash TEXT NOT NULL UNIQUE,
                lines INTEGER NOT NULL, token_count INTEGER NOT NULL, node_count INTEGER NOT NULL
            )"""
        )
        conn.executemany("INSERT INTO solutions VALUES (?,?,?,?,?,?,?,?,?)", rows)


def test_ml_pipeline_end_to_end(tmp_path):
    _seed_synthetic_db(tmp_path)
    env = {**os.environ, "CODE21_ROOT": str(tmp_path)}

    for script_name in [
        "08_build_pairs_and_split.py",
        "09_train_and_tune.py",
        "10_evaluate_test_set.py",
    ]:
        result = subprocess.run(
            [sys.executable, str(ROOT / "pipeline" / script_name)],
            env=env,
            text=True,
            capture_output=True,
            timeout=180,
        )
        assert result.returncode == 0, f"{script_name}: {result.stdout}\n{result.stderr}"

    train_df = pd.read_csv(tmp_path / "data" / "pairs_train.csv")
    test_df = pd.read_csv(tmp_path / "data" / "pairs_test.csv")
    train_problems = set(train_df["problem_a"]) | set(train_df["problem_b"])
    test_problems = set(test_df["problem_a"]) | set(test_df["problem_b"])
    assert train_problems.isdisjoint(test_problems), "Train and test problem_ids must never overlap."

    model_path = tmp_path / "models" / "code_similarity_pipeline.joblib"
    assert model_path.exists()
    model = joblib.load(model_path)
    probs = model.predict_proba(test_df[["token_jaccard", "shingle_jaccard", "ast_cosine", "line_ratio", "token_ratio", "node_ratio"]])[:, 1]
    assert ((probs >= 0.0) & (probs <= 1.0)).all()

    live = predict_code_pair(
        model,
        "def solve_0_0(n):\n    total = 0\n    for i in range(n):\n        total += i\n    return total\n",
        "def solve_0_0(n):\n    total = 0\n    for i in range(n):\n        total += i\n    return total\n",
    )
    assert isinstance(live["same_problem"], bool)
    assert live["prediction"] in (0, 1)
    assert 0.0 <= live["probability"] <= 1.0
    assert set(live["features"]) == set(FEATURES)

    test_metrics = json.loads((tmp_path / "reports" / "test_metrics.json").read_text(encoding="utf-8"))
    assert 0.0 <= test_metrics["roc_auc"] <= 1.0
    assert 0.0 <= test_metrics["f1"] <= 1.0
    assert test_metrics["train_test_problem_overlap"] == 0

    assert (tmp_path / "reports" / "cv_results.csv").exists()
    assert (tmp_path / "reports" / "best_params.json").exists()
    assert (tmp_path / "reports" / "ml_evaluation.png").exists()
    assert (tmp_path / "reports" / "model_evaluation.md").exists()


def test_predict_code_pair_with_saved_model():
    model_path = ROOT / "models" / "code_similarity_pipeline.joblib"
    if not model_path.exists():
        pytest.skip("Trained pipeline not yet generated.")
    model = joblib.load(model_path)

    sim = predict_code_pair(
        model,
        "def sum_even(nums):\n    t = 0\n    for x in nums:\n        if x % 2 == 0:\n            t += x\n    return t\n",
        "def count_even(arr):\n    ans = 0\n    for val in arr:\n        if val % 2 == 0:\n            ans += val\n    return ans\n",
    )
    assert sim["same_problem"] is True
    assert 0.5 <= sim["probability"] <= 1.0
    assert set(sim["features"]) == set(FEATURES)

    diff = predict_code_pair(
        model,
        "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
        "import json\ndata = json.loads(input())\nprint(sorted(data.keys()))\n",
    )
    assert diff["same_problem"] is False
    assert 0.0 <= diff["probability"] < 0.5


def test_predict_code_pair_rejects_invalid_syntax(tmp_path):
    class _DummyModel:
        def predict(self, X):
            return np.array([1])

        def predict_proba(self, X):
            return np.array([[0.1, 0.9]])

    with pytest.raises(SyntaxError):
        predict_code_pair(_DummyModel(), "def broken(:", "x = 1\n")

    safe_res = predict_code_pair(
        _DummyModel(),
        "raise RuntimeError('must never execute')\n",
        "raise RuntimeError('must never execute')\n",
    )
    assert safe_res["same_problem"] is True
    assert set(safe_res["features"]) == set(FEATURES)
