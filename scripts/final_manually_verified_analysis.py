import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve
)
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage

OUT = "results/metrics/expansion_manually_verified"
os.makedirs(OUT, exist_ok=True)

# Load and align verified labels with detector scores
audit = pd.read_csv("data/audit/expansion_manually_verified.csv")
scores = pd.read_csv("data/processed/expansion_detector_scores.csv")
threshold_metrics = pd.read_csv(
    "results/metrics/expansion_manually_verified_threshold_metrics.csv"
)
bootstrap = pd.read_csv(
    "results/metrics/expansion_manually_verified_bootstrap.csv"
)

d = scores.drop(columns=["manual_verdict"], errors="ignore").merge(
    audit[["question_id", "manual_verdict", "review_notes", "source_url", "source_evidence"]],
    on="question_id",
    validate="one_to_one"
)

y = (d["manual_verdict"] == "incorrect").astype(int)
detectors = {
    "Semantic Entropy": d["semantic_entropy_bits"],
    "Answer Disagreement": d["disagreement_score"]
}

# Performance metrics
performance = []
curve_data = []

for name, score in detectors.items():
    score = np.asarray(score)

    auc = roc_auc_score(y, score)
    ap = average_precision_score(y, score)

    performance.append({
        "Detector": name,
        "AUROC": auc,
        "Average_Precision": ap,
        "N": len(y),
        "Incorrect": int(y.sum()),
        "Correct": int((y == 0).sum()),
        "Incorrect_Prevalence": float(y.mean())
    })

    # ROC curve
    fpr, tpr, roc_thresholds = roc_curve(y, score)
    for x, val, thr in zip(fpr, tpr, roc_thresholds):
        curve_data.append({
            "Detector": name,
            "Curve": "ROC",
            "X": x,
            "Y": val,
            "Threshold": thr
        })

    # Precision-recall curve
    precision, recall, pr_thresholds = precision_recall_curve(y, score)
    for i, (x, val) in enumerate(zip(recall, precision)):
        thr = pr_thresholds[i] if i < len(pr_thresholds) else np.nan
        curve_data.append({
            "Detector": name,
            "Curve": "PR",
            "X": x,
            "Y": val,
            "Threshold": thr
        })

performance = pd.DataFrame(performance)
curve_data = pd.DataFrame(curve_data)

# Save CSVs
performance.to_csv(f"{OUT}/performance_metrics.csv", index=False)
threshold_metrics.to_csv(f"{OUT}/threshold_metrics.csv", index=False)
curve_data.to_csv(f"{OUT}/roc_pr_curve_data.csv", index=False)
d.to_csv(f"{OUT}/manually_verified_dataset.csv", index=False)

# Bootstrap confidence intervals
ci_rows = []
ci_mapping = {
    "Semantic Entropy AUROC": "SE_AUROC",
    "Semantic Entropy AP": "SE_AP",
    "Answer Disagreement AUROC": "AD_AUROC",
    "Answer Disagreement AP": "AD_AP",
    "AUROC Difference (SE - AD)": "AUROC_Difference",
    "AP Difference (SE - AD)": "AP_Difference"
}

for label, column in ci_mapping.items():
    values = bootstrap[column]
    ci_rows.append({
        "Metric": label,
        "Lower_95_CI": np.percentile(values, 2.5),
        "Upper_95_CI": np.percentile(values, 97.5)
    })

ci_summary = pd.DataFrame(ci_rows)
ci_summary.to_csv(f"{OUT}/bootstrap_confidence_intervals.csv", index=False)

# ROC plot
plt.figure()
for name, score in detectors.items():
    fpr, tpr, _ = roc_curve(y, score)
    auc = roc_auc_score(y, score)
    plt.plot(fpr, tpr, label=f"{name} (AUROC={auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Manually Verified Expansion")
plt.legend()
plt.tight_layout()
roc_path = f"{OUT}/ROC_manually_verified.png"
plt.savefig(roc_path, dpi=300)
plt.close()

# PR plot
plt.figure()
for name, score in detectors.items():
    precision, recall, _ = precision_recall_curve(y, score)
    ap = average_precision_score(y, score)
    plt.plot(recall, precision, label=f"{name} (AP={ap:.3f})")

plt.axhline(y.mean(), linestyle="--", label=f"Prevalence={y.mean():.3f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves - Manually Verified Expansion")
plt.legend()
plt.tight_layout()
pr_path = f"{OUT}/PR_manually_verified.png"
plt.savefig(pr_path, dpi=300)
plt.close()

# Excel workbook
xlsx_path = f"{OUT}/CS580_manually_verified_final_analysis.xlsx"

with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
    performance.to_excel(writer, sheet_name="Performance_Metrics", index=False)
    threshold_metrics.to_excel(writer, sheet_name="Threshold_Metrics", index=False)
    ci_summary.to_excel(writer, sheet_name="Bootstrap_CIs", index=False)
    bootstrap.to_excel(writer, sheet_name="Bootstrap_Data", index=False)
    curve_data.to_excel(writer, sheet_name="ROC_PR_Curve_Data", index=False)
    d.to_excel(writer, sheet_name="Verified_Dataset", index=False)

# Insert plots into workbook
wb = load_workbook(xlsx_path)
ws = wb.create_sheet("Visualizations")

ws["A1"] = "ROC Curve"
img1 = XLImage(roc_path)
ws.add_image(img1, "A3")

ws["A35"] = "Precision-Recall Curve"
img2 = XLImage(pr_path)
ws.add_image(img2, "A37")

wb.save(xlsx_path)

print("\nFINAL ANALYSIS COMPLETE")
print("Output directory:", OUT)
print("Workbook:", xlsx_path)
print("ROC plot:", roc_path)
print("PR plot:", pr_path)
print("\nUpdated performance metrics:")
print(performance.to_string(index=False))
print("\nBootstrap confidence intervals:")
print(ci_summary.to_string(index=False))
print("\nThreshold metrics:")
print(threshold_metrics.to_string(index=False))
