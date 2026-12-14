"""Stage 2: Leakage-free pair dataset, scikit-learn Pipeline tuning, and held-out test evaluation."""
import itertools
import random
import sqlite3

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from common import DATA, FEATURES, REPORTS, ROOT, SEED, pair_features, read_json, save_json

MODELS = ROOT / "models"


def _build_pairs(df, seed):
    """Build balanced positive (same problem_id) and negative (different problem_id) pairs."""
    records = df[["solution_id", "problem_id", "code"]].to_dict("records")
    by_problem = {}
    for row in records:
        by_problem.setdefault(int(row["problem_id"]), []).append(row)

    positive_pairs = []
    for pid in sorted(by_problem):
        sols = by_problem[pid]
        for a, b in itertools.combinations(sols, 2):
            positive_pairs.append((a, b, 1, pid))

    if not positive_pairs:
        raise RuntimeError("No positive solution pairs could be constructed from the split.")

    rng = random.Random(seed)
    negative_pairs = []
    seen_neg = set()
    n_records = len(records)
    max_attempts = max(len(positive_pairs) * 50, 5000)
    attempts = 0
    while len(negative_pairs) < len(positive_pairs) and attempts < max_attempts:
        attempts += 1
        i, j = rng.sample(range(n_records), 2)
        a, b = records[i], records[j]
        if int(a["problem_id"]) == int(b["problem_id"]):
            continue
        key = tuple(sorted((a["solution_id"], b["solution_id"])))
        if key in seen_neg:
            continue
        seen_neg.add(key)
        negative_pairs.append((a, b, 0, int(a["problem_id"])))

    rows = []
    for a, b, label, group_id in positive_pairs + negative_pairs:
        feats = pair_features(a["code"], b["code"])
        rows.append({
            "solution_a": a["solution_id"],
            "solution_b": b["solution_id"],
            "problem_a": int(a["problem_id"]),
            "problem_b": int(b["problem_id"]),
            "group_id": int(group_id),
            "label": int(label),
            **feats,
        })
    return pd.DataFrame(rows)


def build_pairs_and_split():
    """Split problem_ids into 80% train / 20% held-out test and extract pairwise features."""
    db_path = DATA / "code_similarity.db"
    if not db_path.exists():
        raise RuntimeError(f"Database not found at {db_path}. Run Stage 1 first.")

    with sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True) as conn:
        frame = pd.read_sql_query(
            "SELECT solution_id, problem_id, code FROM solutions ORDER BY problem_id, solution_id",
            conn,
        )

    problem_ids = sorted(frame["problem_id"].astype(int).unique().tolist())
    train_pids, test_pids = train_test_split(problem_ids, test_size=0.2, random_state=SEED)
    train_set, test_set = set(train_pids), set(test_pids)
    assert train_set.isdisjoint(test_set), "Train and test problem_id sets must be disjoint."

    train_solutions = frame[frame["problem_id"].isin(train_set)].reset_index(drop=True)
    test_solutions = frame[frame["problem_id"].isin(test_set)].reset_index(drop=True)

    train_pairs = _build_pairs(train_solutions, seed=SEED)
    test_pairs = _build_pairs(test_solutions, seed=SEED + 1)

    DATA.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    train_pairs.to_csv(DATA / "pairs_train.csv", index=False)
    test_pairs.to_csv(DATA / "pairs_test.csv", index=False)

    summary = {
        "seed": SEED,
        "total_problems": len(problem_ids),
        "train_problems": len(train_pids),
        "test_problems": len(test_pids),
        "problem_overlap": len(train_set & test_set),
        "train_pairs": int(len(train_pairs)),
        "train_positive_pairs": int((train_pairs["label"] == 1).sum()),
        "train_negative_pairs": int((train_pairs["label"] == 0).sum()),
        "test_pairs": int(len(test_pairs)),
        "test_positive_pairs": int((test_pairs["label"] == 1).sum()),
        "test_negative_pairs": int((test_pairs["label"] == 0).sum()),
    }
    save_json(REPORTS / "split_summary.json", summary)
    print(f"Built {len(train_pairs)} train pairs and {len(test_pairs)} test pairs with zero problem overlap.")


def train_and_tune():
    """Run group-aware cross-validated GridSearchCV over a scikit-learn Pipeline."""
    train_path = DATA / "pairs_train.csv"
    if not train_path.exists():
        raise RuntimeError(f"Training pairs not found at {train_path}. Run Stage 08 first.")

    df = pd.read_csv(train_path)
    X = df[FEATURES]
    y = df["label"]
    groups = df["group_id"]

    cv = StratifiedGroupKFold(n_splits=5)

    dummy_scores = cross_validate(
        DummyClassifier(strategy="most_frequent"),
        X,
        y,
        cv=cv,
        groups=groups,
        scoring={"roc_auc": "roc_auc", "accuracy": "accuracy"},
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                FEATURES,
            )
        ]
    )

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])

    param_grid = [
        {
            "preprocessor__num__scaler": [StandardScaler(), RobustScaler()],
            "clf": [LogisticRegression(max_iter=1000, random_state=SEED)],
            "clf__C": [0.1, 1.0, 10.0],
        },
        {
            "preprocessor__num__scaler": ["passthrough"],
            "clf": [RandomForestClassifier(random_state=SEED, n_jobs=-1)],
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [6, 12, None],
            "clf__min_samples_leaf": [1, 4],
        },
        {
            "preprocessor__num__scaler": ["passthrough"],
            "clf": [HistGradientBoostingClassifier(random_state=SEED)],
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_depth": [4, 8],
            "clf__max_iter": [100, 200],
        },
    ]

    search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=cv,
        scoring={"roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy"},
        refit="roc_auc",
        return_train_score=True,
        n_jobs=-1,
    )
    search.fit(X, y, groups=groups)

    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    model_path = MODELS / "code_similarity_pipeline.joblib"
    joblib.dump(search.best_estimator_, model_path)

    cv_df = pd.DataFrame(search.cv_results_)
    cv_df["model_name"] = cv_df["param_clf"].map(lambda c: type(c).__name__)
    cv_df["scaler_name"] = cv_df["param_preprocessor__num__scaler"].map(
        lambda s: s if isinstance(s, str) else type(s).__name__
    )
    keep_cols = [
        "rank_test_roc_auc",
        "model_name",
        "scaler_name",
        "mean_test_roc_auc",
        "std_test_roc_auc",
        "mean_train_roc_auc",
        "mean_test_f1",
        "mean_test_accuracy",
        "params",
    ]
    cv_summary = cv_df[keep_cols].sort_values("mean_test_roc_auc", ascending=False).reset_index(drop=True)
    cv_summary.to_csv(REPORTS / "cv_results.csv", index=False)

    best_idx = search.best_index_
    best_params_clean = {
        k: (v if isinstance(v, (int, float, bool, str, type(None))) else str(v))
        for k, v in search.best_params_.items()
    }
    best_summary = {
        "winning_model": type(search.best_estimator_.named_steps["clf"]).__name__,
        "best_params": best_params_clean,
        "best_cv_roc_auc": float(search.best_score_),
        "best_cv_f1": float(cv_df.loc[best_idx, "mean_test_f1"]),
        "best_cv_accuracy": float(cv_df.loc[best_idx, "mean_test_accuracy"]),
        "best_train_roc_auc": float(cv_df.loc[best_idx, "mean_train_roc_auc"]),
        "dummy_baseline_roc_auc": float(dummy_scores["test_roc_auc"].mean()),
        "dummy_baseline_accuracy": float(dummy_scores["test_accuracy"].mean()),
        "cv_folds": 5,
        "candidates_evaluated": int(len(cv_df)),
    }
    save_json(REPORTS / "best_params.json", best_summary)
    print(
        f"Best model: {best_summary['winning_model']} | "
        f"CV ROC-AUC: {best_summary['best_cv_roc_auc']:.4f} | "
        f"CV F1: {best_summary['best_cv_f1']:.4f}"
    )


def evaluate_test_set():
    """Evaluate the tuned pipeline once on the held-out test set and generate plots and report."""
    model_path = MODELS / "code_similarity_pipeline.joblib"
    train_path = DATA / "pairs_train.csv"
    test_path = DATA / "pairs_test.csv"
    if not model_path.exists() or not test_path.exists():
        raise RuntimeError("Trained model or test pairs missing. Run Stages 08 and 09 first.")

    model = joblib.load(model_path)
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_problems = set(train_df["problem_a"].astype(int)) | set(train_df["problem_b"].astype(int))
    test_problems = set(test_df["problem_a"].astype(int)) | set(test_df["problem_b"].astype(int))
    overlap = train_problems & test_problems
    assert not overlap, f"Leakage detected: overlapping problem_ids {overlap}"

    X_test = test_df[FEATURES]
    y_test = test_df["label"].astype(int)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    metrics = {
        "test_pairs": int(len(test_df)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "f1": float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "train_test_problem_overlap": 0,
    }
    save_json(REPORTS / "test_metrics.json", metrics)

    perm = permutation_importance(
        model, X_test, y_test, n_repeats=10, random_state=SEED, scoring="roc_auc", n_jobs=-1
    )
    importance_df = pd.DataFrame({
        "feature": FEATURES,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=True)
    importance_df.to_csv(REPORTS / "feature_importance.csv", index=False)

    # Generate 3-panel evaluation plot
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    # Panel 1: ROC curve
    axes[0].plot(fpr, tpr, color="#015cbf", lw=2.2, label=f"Model (AUC = {metrics['roc_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", lw=1.2, label="Random (AUC = 0.500)")
    axes[0].set_title("Held-Out ROC Curve", fontweight="bold", color="#015cbf")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", frameon=True)
    axes[0].grid(alpha=0.25)

    # Panel 2: Confusion matrix
    cm = [[tn, fp], [fn, tp]]
    axes[1].imshow(cm, cmap="Blues")
    axes[1].set_title("Confusion Matrix", fontweight="bold", color="#015cbf")
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Diff Problem (0)", "Same Problem (1)"])
    axes[1].set_yticklabels(["Diff Problem (0)", "Same Problem (1)"])
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")
    max_cm = max(tn, fp, fn, tp, 1)
    for row_idx in range(2):
        for col_idx in range(2):
            val = cm[row_idx][col_idx]
            text_color = "#ffffff" if val > max_cm * 0.55 else "#0f172a"
            axes[1].text(col_idx, row_idx, f"{val:,}", ha="center", va="center", color=text_color, fontsize=12, fontweight="bold")

    # Panel 3: Permutation feature importance
    axes[2].barh(importance_df["feature"], importance_df["importance_mean"], color="#015cbf", edgecolor="#fed600", linewidth=1.2)
    axes[2].set_title("Permutation Importance (ROC-AUC)", fontweight="bold", color="#015cbf")
    axes[2].set_xlabel("Mean Decrease in ROC-AUC")
    axes[2].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(REPORTS / "ml_evaluation.png", dpi=160)
    plt.close(fig)

    best_info = read_json(REPORTS / "best_params.json") if (REPORTS / "best_params.json").exists() else {}
    split_info = read_json(REPORTS / "split_summary.json") if (REPORTS / "split_summary.json").exists() else {}
    top_features = importance_df.sort_values("importance_mean", ascending=False).reset_index(drop=True)

    cv_auc = best_info.get("best_cv_roc_auc", 0.0)
    train_auc = best_info.get("best_train_roc_auc", 0.0)
    dummy_acc = best_info.get("dummy_baseline_accuracy", 0.5)
    winning_model = best_info.get("winning_model", type(model.named_steps["clf"]).__name__)

    report = f"""# Stage 2: Machine Learning Model Evaluation Report

## Overview
This report summarizes the training, cross-validated hyperparameter search, and held-out test set evaluation for predicting whether two Python solutions solve the same programming problem.

## Leakage-Free Data Split
* **Split Strategy:** Partitioned strictly by `problem_id` (80% training / 20% held-out test) before creating solution pairs so the model is evaluated on completely unseen programming tasks.
* **Training Set:** {split_info.get('train_problems', 'N/A')} problems generating {split_info.get('train_pairs', 'N/A')} balanced pairs.
* **Held-Out Test Set:** {split_info.get('test_problems', 'N/A')} problems generating {metrics['test_pairs']:,} balanced pairs.
* **Verified Overlap:** {metrics['train_test_problem_overlap']} shared problems between train and test.

## Selected Pipeline & Hyperparameter Tuning
* **Winning Classifier:** `{winning_model}` inside an end-to-end `scikit-learn` `Pipeline` (`ColumnTransformer` [`SimpleImputer` -> scaling/passthrough] -> classifier).
* **Cross-Validation Strategy:** 5-fold `StratifiedGroupKFold` grouped by `problem_id` over {best_info.get('candidates_evaluated', 'N/A')} candidate configurations.
* **Dummy Baseline Accuracy:** {dummy_acc:.3f} (majority class reference).
* **Training vs. CV ROC-AUC:** Mean train ROC-AUC = {train_auc:.4f} vs. Mean CV ROC-AUC = {cv_auc:.4f}.

## Held-Out Test Set Performance
* **ROC-AUC:** {metrics['roc_auc']:.4f}
* **PR-AUC (Average Precision):** {metrics['pr_auc']:.4f}
* **F1-Score:** {metrics['f1']:.4f}
* **Precision / Recall:** {metrics['precision']:.4f} / {metrics['recall']:.4f}
* **Accuracy:** {metrics['accuracy']:.4f}
* **Confusion Matrix:** TN = {tn:,}, FP = {fp:,}, FN = {fn:,}, TP = {tp:,}

## Most Influential Similarity Features
Based on permutation importance measured on the held-out test set:
1. `{top_features.iloc[0]['feature']}` (mean ROC-AUC drop: {top_features.iloc[0]['importance_mean']:.4f})
2. `{top_features.iloc[1]['feature']}` (mean ROC-AUC drop: {top_features.iloc[1]['importance_mean']:.4f})
3. `{top_features.iloc[2]['feature']}` (mean ROC-AUC drop: {top_features.iloc[2]['importance_mean']:.4f})

## Limitations & Next Steps
* Same-problem labels indicate functional task similarity rather than confirmed academic plagiarism.
* Future work can expand lexical/AST features or incorporate pretrained code embeddings for higher recall on structurally diverse solutions.
"""
    (REPORTS / "model_evaluation.md").write_text(report, encoding="utf-8")
    print(
        f"Held-out Test Evaluation -> ROC-AUC: {metrics['roc_auc']:.4f} | "
        f"F1: {metrics['f1']:.4f} | Accuracy: {metrics['accuracy']:.4f}"
    )


def predict_code_pair(model, code_a: str, code_b: str) -> dict:
    """Safely extract static pair features and run the trained ML pipeline on two Python snippets."""
    feats = pair_features(code_a, code_b)
    X = pd.DataFrame([feats])[FEATURES]
    pred = int(model.predict(X)[0])
    prob = float(model.predict_proba(X)[0, 1])
    return {
        "prediction": pred,
        "same_problem": pred == 1,
        "probability": prob,
        "features": feats,
    }

