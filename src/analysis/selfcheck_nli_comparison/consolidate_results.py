import pandas as pd
from pathlib import Path

base = Path("results/selfcheck_nli_comparison")

points = pd.read_csv(base / "point_metrics.csv")
cis = pd.read_csv(base / "bootstrap_confidence_intervals.csv")

rows = []

for _, row in points.iterrows():
    detector = row["Detector"]
    auroc_ci = cis[(cis["Detector"] == detector) & (cis["Metric"] == "AUROC")].iloc[0]
    ap_ci = cis[(cis["Detector"] == detector) & (cis["Metric"] == "AP")].iloc[0]

    rows.append({
        "Detector": detector,
        "AUROC": row["AUROC"],
        "AUROC_Lower_95_CI": auroc_ci["Lower_95_CI"],
        "AUROC_Upper_95_CI": auroc_ci["Upper_95_CI"],
        "Average_Precision": row["Average_Precision"],
        "AP_Lower_95_CI": ap_ci["Lower_95_CI"],
        "AP_Upper_95_CI": ap_ci["Upper_95_CI"],
    })

final = pd.DataFrame(rows)
output = base / "final_detector_comparison.csv"
final.to_csv(output, index=False)

print(final.round(4).to_string(index=False))
print(f"\nSaved to: {output}")
