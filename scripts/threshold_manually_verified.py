import pandas as pd
from sklearn.metrics import confusion_matrix

audit = pd.read_csv("data/audit/expansion_manually_verified.csv")
scores = pd.read_csv("data/processed/expansion_detector_scores.csv")

d = scores.drop(columns=["manual_verdict"], errors="ignore").merge(
    audit[["question_id", "manual_verdict"]],
    on="question_id",
    validate="one_to_one"
)

y = (d["manual_verdict"] == "incorrect").astype(int)

detectors = {
    "Semantic Entropy": d["semantic_entropy_bits"],
    "Answer Disagreement": d["disagreement_score"]
}

threshold = 0.5
results = []

for name, score in detectors.items():
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    balanced_accuracy = (recall + specificity) / 2

    results.append({
        "Detector": name,
        "Threshold": threshold,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F1": f1,
        "Accuracy": accuracy,
        "Balanced_Accuracy": balanced_accuracy
    })

    print(f"\n{name}")
    for key, value in results[-1].items():
        if key != "Detector":
            print(f"{key}: {value}")

out = pd.DataFrame(results)
out.to_csv("results/metrics/expansion_manually_verified_threshold_metrics.csv", index=False)
print("\nSaved threshold metrics CSV.")
