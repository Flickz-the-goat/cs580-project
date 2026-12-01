import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path("results/selfcheck_nli_comparison")
FIGURES = BASE / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

points = pd.read_csv(BASE / "point_metrics.csv")
cis = pd.read_csv(BASE / "bootstrap_confidence_intervals.csv")
diffs = pd.read_csv(BASE / "paired_bootstrap_differences.csv")

detector_order = [
    "Semantic Entropy",
    "Answer Disagreement",
    "SelfCheck NLI",
]

# ------------------------------
# Individual detector metric plots
# ------------------------------

def plot_metric(metric, point_column, ci_metric, ylabel, filename):
    data = points.set_index("Detector").loc[detector_order].reset_index()

    lower = []
    upper = []

    for detector in detector_order:
        row = cis[
            (cis["Detector"] == detector) &
            (cis["Metric"] == ci_metric)
        ].iloc[0]

        lower.append(row["Lower_95_CI"])
        upper.append(row["Upper_95_CI"])

    values = data[point_column].values
    lower_errors = values - pd.Series(lower).values
    upper_errors = pd.Series(upper).values - values

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        detector_order,
        values,
        yerr=[lower_errors, upper_errors],
        capsize=5
    )

    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    ax.set_title(f"{ylabel} Comparison (95% Bootstrap CI)")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()

    fig.savefig(FIGURES / f"{filename}.png", dpi=300)
    fig.savefig(FIGURES / f"{filename}.pdf")
    plt.close(fig)


plot_metric(
    metric="AUROC",
    point_column="AUROC",
    ci_metric="AUROC",
    ylabel="AUROC",
    filename="auroc_comparison"
)

plot_metric(
    metric="Average Precision",
    point_column="Average_Precision",
    ci_metric="AP",
    ylabel="Average Precision",
    filename="ap_comparison"
)

# ------------------------------
# Paired bootstrap difference plots
# ------------------------------

def plot_differences(metric, filename):
    data = diffs[diffs["Metric"] == metric].copy()

    comparisons = [
        "SelfCheck NLI - Semantic Entropy",
        "SelfCheck NLI - Answer Disagreement",
        "Semantic Entropy - Answer Disagreement",
    ]

    data = data.set_index("Comparison").loc[comparisons].reset_index()

    means = data["Mean_Bootstrap_Difference"].values
    lower = means - data["Lower_95_CI"].values
    upper = data["Upper_95_CI"].values - means

    fig, ax = plt.subplots(figsize=(9, 5))

    positions = range(len(comparisons))

    ax.errorbar(
        means,
        positions,
        xerr=[lower, upper],
        fmt="o",
        capsize=5
    )

    ax.axvline(0, linestyle="--")

    ax.set_yticks(list(positions))
    ax.set_yticklabels(comparisons)
    ax.set_xlabel(f"Paired Bootstrap Difference in {metric}")
    ax.set_title(f"Paired Detector Differences ({metric}, 95% CI)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()

    fig.savefig(FIGURES / f"{filename}.png", dpi=300)
    fig.savefig(FIGURES / f"{filename}.pdf")
    plt.close(fig)


plot_differences("AUROC", "paired_auroc_differences")
plot_differences("AP", "paired_ap_differences")

print("All plots saved to:", FIGURES.resolve())
print("\nGenerated files:")
for file in sorted(FIGURES.iterdir()):
    print(file.name)