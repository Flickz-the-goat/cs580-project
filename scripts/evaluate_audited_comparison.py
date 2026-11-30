
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

# --------------------------------------------------
# FILES
# --------------------------------------------------
AUDIT_FILE = Path("data/audit/independent_validation_completed.xlsx")
BASELINE_FILE = Path("data/processed/detector_comparison_results.csv")

OUT_DIR = Path("results/metrics")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD
# --------------------------------------------------
audit = pd.read_excel(AUDIT_FILE)
baseline = pd.read_csv(BASELINE_FILE)

print("Audit rows:", len(audit))
print("Baseline rows:", len(baseline))

# --------------------------------------------------
# NORMALIZE QUESTION IDs
# --------------------------------------------------
audit["question_id"] = audit["question_id"].astype(str).str.strip()
baseline["question_id"] = baseline["question_id"].astype(str).str.strip()

# --------------------------------------------------
# CONVERT AUDITED VERDICTS TO BINARY LABELS
# 1 = incorrect answer
# 0 = correct answer
# --------------------------------------------------
def to_incorrect(value):
    if pd.isna(value):
        return np.nan

    value = str(value).strip().lower()

    if value in ["false", "incorrect", "wrong", "0"]:
        return 1

    if value in ["true", "correct", "right", "1"]:
        return 0

    return np.nan

audit["incorrect"] = audit["independent_verdict"].apply(to_incorrect)

# --------------------------------------------------
# SELECT ORIGINAL DETECTOR SCORES
# --------------------------------------------------
required_baseline = [
    "question_id",
    "disagreement_score",
    "semantic_entropy_score"
]

missing = [
    c for c in required_baseline
    if c not in baseline.columns
]

if missing:
    raise ValueError(f"Missing baseline columns: {missing}")

baseline = baseline[required_baseline].copy()

# --------------------------------------------------
# JOIN BY QUESTION ID
# --------------------------------------------------
merged = audit.merge(
    baseline,
    on="question_id",
    how="inner",
    validate="one_to_one"
)

# Remove unanswered/ambiguous audit verdicts
merged = merged.dropna(subset=["incorrect"]).copy()

merged["incorrect"] = merged["incorrect"].astype(int)

# Remove rows where either detector score is missing
merged = merged.dropna(
    subset=["semantic_entropy_score", "disagreement_score"]
)

print("\nMatched and evaluated questions:", len(merged))
print("Incorrect:", int(merged["incorrect"].sum()))
print("Correct:", int((merged["incorrect"] == 0).sum()))

# --------------------------------------------------
# EVALUATE
# --------------------------------------------------
y = merged["incorrect"]

if y.nunique() < 2:
    raise ValueError("Evaluation requires both correct and incorrect labels.")

results = []

methods = {
    "Semantic Entropy": "semantic_entropy_score",
    "Answer Disagreement": "disagreement_score"
}

for method, column in methods.items():
    scores = merged[column]

    results.append({
        "method": method,
        "n_questions": len(merged),
        "incorrect_answers": int(y.sum()),
        "correct_answers": int((y == 0).sum()),
        "AUROC": roc_auc_score(y, scores),
        "Average_Precision": average_precision_score(y, scores)
    })

metrics = pd.DataFrame(results)

# --------------------------------------------------
# SAVE
# --------------------------------------------------
merged.to_csv(
    OUT_DIR / "audited_detector_comparison_data.csv",
    index=False
)

metrics.to_csv(
    OUT_DIR / "audited_detector_comparison_metrics.csv",
    index=False
)

print("\n" + "=" * 60)
print("AUDITED DETECTOR COMPARISON")
print("=" * 60)

print(metrics.to_string(index=False))

print("\nSaved:")
print(OUT_DIR / "audited_detector_comparison_data.csv")
print(OUT_DIR / "audited_detector_comparison_metrics.csv")
