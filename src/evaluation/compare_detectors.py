import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve
)

# Input files
ENTROPY_FILE = "semantic_entropy_results.csv"
AUDIT_FILE = "manual_correctness_audit_suggested.csv"
CONSISTENCY_FILE = "consistency_baseline_results.csv"

# Output files
OUTPUT_METRICS = "detector_comparison_metrics.csv"
OUTPUT_RESULTS = "detector_comparison_results.csv"
ROC_PLOT = "detector_comparison_roc.png"
PR_PLOT = "detector_comparison_pr.png"

# Load files
entropy = pd.read_csv(ENTROPY_FILE)
audit = pd.read_csv(AUDIT_FILE)
consistency = pd.read_csv(CONSISTENCY_FILE)

# Merge correctness labels with semantic entropy
df = entropy.merge(
    audit[["question_id", "manual_correctness"]],
    on="question_id",
    how="inner"
)

# Merge disagreement scores
if "disagreement_score" not in consistency.columns:
    raise ValueError("disagreement_score not found in consistency results.")

df = df.merge(
    consistency[["question_id", "disagreement_score"]],
    on="question_id",
    how="inner"
)

# Convert labels to numeric
df["manual_correctness"] = df["manual_correctness"].astype(bool)

# Incorrect answers are the positive class
df["incorrect"] = (~df["manual_correctness"]).astype(int)

# Detector scores: higher = more likely incorrect
df["semantic_entropy_score"] = df["semantic_entropy_bits"]
df["disagreement_score"] = df["disagreement_score"]

# Ensure scores are numeric
df["semantic_entropy_score"] = pd.to_numeric(
    df["semantic_entropy_score"], errors="coerce"
)
df["disagreement_score"] = pd.to_numeric(
    df["disagreement_score"], errors="coerce"
)

df = df.dropna(
    subset=["incorrect", "semantic_entropy_score", "disagreement_score"]
)

y = df["incorrect"]

detectors = {
    "Semantic Entropy": df["semantic_entropy_score"],
    "Answer Disagreement": df["disagreement_score"]
}

# Calculate ranking metrics
metrics = []

for name, scores in detectors.items():
    metrics.append({
        "Detector": name,
        "Questions": len(df),
        "Incorrect": int(y.sum()),
        "Correct": int((y == 0).sum()),
        "AUROC": roc_auc_score(y, scores),
        "Average_Precision": average_precision_score(y, scores)
    })

metrics_df = pd.DataFrame(metrics)

# Save metrics
metrics_df.to_csv(OUTPUT_METRICS, index=False)

# Save merged per-question results
df.to_csv(OUTPUT_RESULTS, index=False)

# ROC curves
plt.figure(figsize=(8, 6))

for name, scores in detectors.items():
    fpr, tpr, _ = roc_curve(y, scores)
    auc = roc_auc_score(y, scores)

    plt.plot(fpr, tpr, label=f"{name} (AUROC={auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve: Hallucination Detection")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(ROC_PLOT, dpi=300)
plt.close()

# Precision-Recall curves
plt.figure(figsize=(8, 6))

for name, scores in detectors.items():
    precision, recall, _ = precision_recall_curve(y, scores)
    ap = average_precision_score(y, scores)

    plt.plot(recall, precision, label=f"{name} (AP={ap:.3f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve: Hallucination Detection")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(PR_PLOT, dpi=300)
plt.close()

# Display results
print("\n" + "=" * 60)
print("DETECTOR COMPARISON")
print("=" * 60)

print(f"Questions evaluated: {len(df)}")
print(f"Incorrect answers: {int(y.sum())}")
print(f"Correct answers: {int((y == 0).sum())}")

print("\nMetrics:")
print(metrics_df.to_string(index=False))

print("\nFiles created:")
print(OUTPUT_METRICS)
print(OUTPUT_RESULTS)
print(ROC_PLOT)
print(PR_PLOT)

print("\nComparison complete.")