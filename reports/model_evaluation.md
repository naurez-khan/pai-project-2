# Stage 2: Machine Learning Model Evaluation Report

## Overview
This report summarizes the training, cross-validated hyperparameter search, and held-out test set evaluation for predicting whether two Python solutions solve the same programming problem.

## Leakage-Free Data Split
* **Split Strategy:** Partitioned strictly by `problem_id` (80% training / 20% held-out test) before creating solution pairs so the model is evaluated on completely unseen programming tasks.
* **Training Set:** 400 problems generating 6922 balanced pairs.
* **Held-Out Test Set:** 100 problems generating 1,800 balanced pairs.
* **Verified Overlap:** 0 shared problems between train and test.

## Selected Pipeline & Hyperparameter Tuning
* **Winning Classifier:** `HistGradientBoostingClassifier` inside an end-to-end `scikit-learn` `Pipeline` (`ColumnTransformer` [`SimpleImputer` -> scaling/passthrough] -> classifier).
* **Cross-Validation Strategy:** 5-fold `StratifiedGroupKFold` grouped by `problem_id` over 26 candidate configurations.
* **Dummy Baseline Accuracy:** 0.499 (majority class reference).
* **Training vs. CV ROC-AUC:** Mean train ROC-AUC = 0.9878 vs. Mean CV ROC-AUC = 0.9804.

## Held-Out Test Set Performance
* **ROC-AUC:** 0.9783
* **PR-AUC (Average Precision):** 0.9768
* **F1-Score:** 0.9221
* **Precision / Recall:** 0.9102 / 0.9344
* **Accuracy:** 0.9211
* **Confusion Matrix:** TN = 817, FP = 83, FN = 59, TP = 841

## Most Influential Similarity Features
Based on permutation importance measured on the held-out test set:
1. `shingle_jaccard` (mean ROC-AUC drop: 0.3124)
2. `token_jaccard` (mean ROC-AUC drop: 0.0252)
3. `ast_cosine` (mean ROC-AUC drop: 0.0034)

## Limitations & Next Steps
* Same-problem labels indicate functional task similarity rather than confirmed academic plagiarism.
* Future work can expand lexical/AST features or incorporate pretrained code embeddings for higher recall on structurally diverse solutions.
