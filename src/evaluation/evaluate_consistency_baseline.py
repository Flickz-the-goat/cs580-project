
import ast
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

ENTROPY_FILE = "semantic_entropy_results.csv"
AUDIT_FILE = "manual_correctness_audit_suggested.csv"

OUTPUT_FILE = "consistency_baseline_results.csv"
METRICS_FILE = "consistency_baseline_metrics.csv"


# Load files
entropy = pd.read_csv(ENTROPY_FILE)
audit = pd.read_csv(AUDIT_FILE)

# Parse cluster sizes
entropy["cluster_sizes"] = entropy["cluster_sizes"].apply(
    ast.literal_eval
)

# Dominant cluster proportion
entropy["consistency_score"] = entropy["cluster_sizes"].apply(
    lambda sizes: max(sizes) / sum(sizes)
)

# Disagreement/uncertainty score:
# Higher score means greater disagreement.
entropy["disagreement_score"] = (
    1 - entropy["consistency_score"]
)

# Use manually reviewed labels as target.
# True = correct answer; False = incorrect answer.
audit["manual_correctness"] = audit["manual_correctness"].astype(bool)

merged = entropy.merge(
    audit[["question_id", "manual_correctness"]],
    on="question_id",
    how="inner"
)

# Define incorrectness as the positive class.
merged["is_incorrect"] = (~merged["manual_correctness"]).astype(int)

# Save per-question results
merged.to_csv(OUTPUT_FILE, index=False)

y_true = merged["is_incorrect"]
scores = merged["disagreement_score"]

# Evaluate
metrics = {}

metrics["questions"] = len(merged)
metrics["incorrect_answers"] = int(y_true.sum())
metrics["correct_answers"] = int((1 - y_true).sum())

metrics["AUROC"] = roc_auc_score(y_true, scores)
metrics["Average_Precision"] = average_precision_score(y_true, scores)

# Fixed baseline threshold:
# disagreement >= 0.5 predicts incorrect.
predictions = (scores >= 0.5).astype(int)

metrics["Threshold"] = 0.5
metrics["Accuracy"] = accuracy_score(y_true, predictions)
metrics["Precision"] = precision_score(
    y_true, predictions, zero_division=0
)
metrics["Recall"] = recall_score(
    y_true, predictions, zero_division=0
)
metrics["F1"] = f1_score(
    y_true, predictions, zero_division=0
)

metrics_df = pd.DataFrame(
    list(metrics.items()),
    columns=["Metric", "Value"]
)

metrics_df.to_csv(METRICS_FILE, index=False)

print("=" * 60)
print("ANSWER CONSISTENCY BASELINE")
print("=" * 60)

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nSaved per-question scores:", OUTPUT_FILE)
print("Saved evaluation metrics:", METRICS_FILE)
print("=" * 60)
