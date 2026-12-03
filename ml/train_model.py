import os
import json
import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("ml/artifacts", exist_ok=True)

df = pd.read_csv("ml/data/features.csv")
print(f"Dataset size: {len(df):,} rows | Solve rate: {df['solved'].mean():.1%}")

FEATURE_COLS = [
    "user_rating",
    "problem_rating",
    "rating_diff",
    "total_attempted",
    "total_solved",
    "overall_solve_rate",
    "max_rating_solved",
    "gap_to_max_solved",
    "avg_tag_solved",
    "avg_tag_solve_rate",
    "tag_max_rating",
    "gap_to_tag_max",
    "recent_30d_solved",
    "num_tags",
]

X = df[FEATURE_COLS]
y = df["solved"]
groups = df["handle"]

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# 1. Baseline (Logistic Regression)
baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
baseline.fit(X_train, y_train)
base_probs = baseline.predict_proba(X_test)[:, 1]
base_auc = roc_auc_score(y_test, base_probs)
base_brier = brier_score_loss(y_test, base_probs)

# 2. Regularized LightGBM (shallower trees to stop overfitting)
model = LGBMClassifier(
    n_estimators=150,
    learning_rate=0.03,
    max_depth=4,
    num_leaves=10,
    min_child_samples=60,
    reg_alpha=1.0,
    reg_lambda=5.0,
    colsample_bytree=0.8,
    subsample=0.8,
    random_state=42,
    class_weight="balanced", verbose=-1,
)
model.fit(X_train, y_train)

probs = model.predict_proba(X_test)[:, 1]
lgb_auc = roc_auc_score(y_test, probs)
lgb_brier = brier_score_loss(y_test, probs)

print(f"Baseline (LogReg)  -> ROC-AUC: {base_auc:.4f} | Brier Score: {base_brier:.4f}")
print(f"LightGBM (Tuned)   -> ROC-AUC: {lgb_auc:.4f} | Brier Score: {lgb_brier:.4f}")

# 3. SHAP check
explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(X_test.iloc[:1])
if isinstance(sv, list):
    sv = sv[1]
sv_row = np.asarray(sv).reshape(-1)
top3 = sorted(zip(FEATURE_COLS, sv_row), key=lambda x: abs(x[1]), reverse=True)[:3]
print("Sample SHAP top-3 drivers:", [(k, round(float(v), 3)) for k, v in top3])

# 4. Save artifacts
joblib.dump({"model": model, "features": FEATURE_COLS}, "ml/artifacts/lgbm_model.joblib")
metrics = {
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "solve_rate": round(float(df["solved"].mean()), 4),
    "baseline_roc_auc": round(float(base_auc), 4),
    "baseline_brier": round(float(base_brier), 4),
    "lgbm_roc_auc": round(float(lgb_auc), 4),
    "lgbm_brier": round(float(lgb_brier), 4),
}
with open("ml/artifacts/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("DONE! Tuned model saved.")
