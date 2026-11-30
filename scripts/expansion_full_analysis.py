import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve,
    precision_recall_curve, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)

from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage

# --------------------------------------------------
# FILES
# --------------------------------------------------
PILOT_FILE = "data/processed/detector_comparison_results.csv"
EXPANSION_FILE = "data/processed/expansion_detector_scores.csv"

OUT_DIR = "results/metrics/expansion_full_analysis"
PLOT_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

THRESHOLD = 0.5

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
pilot = pd.read_csv(PILOT_FILE)
expansion = pd.read_csv(EXPANSION_FILE)

# Pilot labels: 1 = incorrect, 0 = correct
pilot["is_incorrect"] = pd.to_numeric(pilot["incorrect"])

# Expansion labels: exclude uncertain
expansion = expansion[expansion["manual_verdict"].isin(["correct", "incorrect"])].copy()
expansion["is_incorrect"] = (expansion["manual_verdict"] == "incorrect").astype(int)

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------
datasets = {
    "Pilot (50)": pilot,
    "Expansion (174 audited)": expansion
}

metric_rows = []
curve_rows = []
threshold_rows = []

for dataset_name, df in datasets.items():
    y = df["is_incorrect"].astype(int).values

    detectors = {
        "Semantic Entropy": df["semantic_entropy_bits"].astype(float).values,
        "Disagreement": df["disagreement_score"].astype(float).values
    }

    for detector_name, scores in detectors.items():
        auc = roc_auc_score(y, scores)
        ap = average_precision_score(y, scores)

        pred = (scores >= THRESHOLD).astype(int)

        accuracy = accuracy_score(y, pred)
        precision = precision_score(y, pred, zero_division=0)
        recall = recall_score(y, pred, zero_division=0)
        f1 = f1_score(y, pred, zero_division=0)

        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        specificity = tn / (tn + fp) if (tn + fp) else 0

        metric_rows.append({
            "Dataset": dataset_name,
            "Detector": detector_name,
            "N": len(df),
            "Incorrect": int(y.sum()),
            "Correct": int((y == 0).sum()),
            "AUROC": auc,
            "AP": ap,
            "Threshold": THRESHOLD,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "Specificity": specificity,
            "F1": f1,
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp)
        })

        fpr, tpr, roc_thresholds = roc_curve(y, scores)
        pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y, scores)

        for i in range(len(fpr)):
            curve_rows.append({
                "Dataset": dataset_name,
                "Detector": detector_name,
                "Curve": "ROC",
                "X": fpr[i],
                "Y": tpr[i],
                "Threshold": roc_thresholds[i] if i < len(roc_thresholds) else np.nan
            })

        for i in range(len(pr_precision)):
            curve_rows.append({
                "Dataset": dataset_name,
                "Detector": detector_name,
                "Curve": "PR",
                "X": pr_recall[i],
                "Y": pr_precision[i],
                "Threshold": pr_thresholds[i] if i < len(pr_thresholds) else np.nan
            })

        threshold_rows.append({
            "Dataset": dataset_name,
            "Detector": detector_name,
            "Threshold": THRESHOLD,
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "Specificity": specificity,
            "F1": f1
        })

metrics_df = pd.DataFrame(metric_rows)
curves_df = pd.DataFrame(curve_rows)
threshold_df = pd.DataFrame(threshold_rows)

# --------------------------------------------------
# ROC PLOTS
# --------------------------------------------------
for dataset_name, df in datasets.items():
    plt.figure(figsize=(8, 6))
    y = df["is_incorrect"].astype(int).values

    for detector_name, scores in {
        "Semantic Entropy": df["semantic_entropy_bits"].astype(float).values,
        "Disagreement": df["disagreement_score"].astype(float).values
    }.items():
        fpr, tpr, _ = roc_curve(y, scores)
        auc = roc_auc_score(y, scores)
        plt.plot(fpr, tpr, label=f"{detector_name} (AUROC={auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curves — {dataset_name}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    filename = dataset_name.replace(" ", "_").replace("(", "").replace(")", "")
    plt.savefig(os.path.join(PLOT_DIR, f"ROC_{filename}.png"), dpi=300)
    plt.close()

# --------------------------------------------------
# PRECISION-RECALL PLOTS
# --------------------------------------------------
for dataset_name, df in datasets.items():
    plt.figure(figsize=(8, 6))
    y = df["is_incorrect"].astype(int).values

    for detector_name, scores in {
        "Semantic Entropy": df["semantic_entropy_bits"].astype(float).values,
        "Disagreement": df["disagreement_score"].astype(float).values
    }.items():
        precision_vals, recall_vals, _ = precision_recall_curve(y, scores)
        ap = average_precision_score(y, scores)
        plt.plot(recall_vals, precision_vals, label=f"{detector_name} (AP={ap:.3f})")

    baseline = y.mean()
    plt.axhline(baseline, linestyle="--", label=f"Prevalence={baseline:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curves — {dataset_name}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    filename = dataset_name.replace(" ", "_").replace("(", "").replace(")", "")
    plt.savefig(os.path.join(PLOT_DIR, f"PR_{filename}.png"), dpi=300)
    plt.close()

# --------------------------------------------------
# EXCEL WORKBOOK
# --------------------------------------------------
excel_path = os.path.join(OUT_DIR, "CS580_expansion_full_analysis.xlsx")

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    metrics_df.to_excel(writer, sheet_name="Performance_Metrics", index=False)
    threshold_df.to_excel(writer, sheet_name="Threshold_Metrics", index=False)
    curves_df.to_excel(writer, sheet_name="ROC_PR_Curve_Data", index=False)
    pilot.to_excel(writer, sheet_name="Pilot_Raw_Data", index=False)
    expansion.to_excel(writer, sheet_name="Expansion_Raw_Data", index=False)

# Insert plot images
wb = load_workbook(excel_path)
ws = wb.create_sheet("Visualizations")

images = [
    ("ROC_Pilot_50.png", "A1"),
    ("PR_Pilot_50.png", "A32"),
    ("ROC_Expansion_174_audited.png", "J1"),
    ("PR_Expansion_174_audited.png", "J32"),
]

for image_name, cell in images:
    path = os.path.join(PLOT_DIR, image_name)
    if os.path.exists(path):
        img = XLImage(path)
        img.width = 640
        img.height = 480
        ws.add_image(img, cell)

wb.save(excel_path)

# --------------------------------------------------
# SAVE CSV OUTPUTS
# --------------------------------------------------
metrics_df.to_csv(os.path.join(OUT_DIR, "performance_metrics.csv"), index=False)
threshold_df.to_csv(os.path.join(OUT_DIR, "threshold_metrics.csv"), index=False)
curves_df.to_csv(os.path.join(OUT_DIR, "roc_pr_curve_data.csv"), index=False)

print("\n" + "=" * 60)
print("FULL ANALYSIS COMPLETE")
print("=" * 60)
print("\nPerformance metrics:")
print(metrics_df.to_string(index=False))

print("\nFiles saved:")
print(excel_path)
print(os.path.join(OUT_DIR, "performance_metrics.csv"))
print(os.path.join(OUT_DIR, "threshold_metrics.csv"))
print(os.path.join(OUT_DIR, "roc_pr_curve_data.csv"))
print(PLOT_DIR)
