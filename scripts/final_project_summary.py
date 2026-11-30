from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("results/metrics")
PLOTS = Path("results/plots")

metrics = pd.read_csv(
    OUT / "bootstrap_confidence_intervals.csv"
)

comparison = pd.read_csv(
    OUT / "audited_detector_comparison_metrics.csv"
)

# Extract the audited evaluation values
rows = []

for detector in ["Semantic Entropy", "Answer Disagreement"]:
    row = comparison[
        comparison["method"] == detector
    ]

    if row.empty:
        continue

    row = row.iloc[0]

    rows.append({
        "Detector": detector,
        "AUROC": row["AUROC"],
        "Average Precision": row["Average_Precision"],
    })

results = pd.DataFrame(rows)

# Reference baselines
reference = pd.DataFrame([
    {
        "Detector": "Chance AUROC reference",
        "AUROC": 0.50,
        "Average Precision": None
    },
    {
        "Detector": "Prevalence AP reference",
        "AUROC": None,
        "Average Precision": 0.86
    }
])

final_table = pd.concat(
    [results, reference],
    ignore_index=True
)

final_table.to_csv(
    OUT / "final_project_results_summary.csv",
    index=False
)

print("\nFINAL PROJECT RESULTS")
print(final_table.to_string(index=False))

# Generate AUROC figure
plt.figure()
plt.bar(
    results["Detector"],
    results["AUROC"]
)
plt.axhline(
    0.50,
    linestyle="--",
    label="Chance reference"
)
plt.ylabel("AUROC")
plt.ylim(0, 1)
plt.title("Audited Hallucination Detection AUROC")
plt.legend()
plt.tight_layout()
plt.savefig(
    PLOTS / "final_auroc_comparison.png",
    dpi=300
)
plt.close()

# Generate Average Precision figure
plt.figure()
plt.bar(
    results["Detector"],
    results["Average Precision"]
)
plt.axhline(
    0.86,
    linestyle="--",
    label="Incorrect-answer prevalence (0.86)"
)
plt.ylabel("Average Precision")
plt.ylim(0, 1)
plt.title("Audited Hallucination Detection Average Precision")
plt.legend()
plt.tight_layout()
plt.savefig(
    PLOTS / "final_ap_comparison.png",
    dpi=300
)
plt.close()

print("\nCreated:")
print(OUT / "final_project_results_summary.csv")
print(PLOTS / "final_auroc_comparison.png")
print(PLOTS / "final_ap_comparison.png")