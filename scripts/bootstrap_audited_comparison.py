
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score

# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = Path("results/metrics/audited_detector_comparison_data.csv")
METRICS_DIR = Path("results/metrics")
PLOTS_DIR = Path("results/plots")

N_BOOTSTRAPS = 5000
SEED = 42

METRICS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

required = [
    "incorrect",
    "semantic_entropy_score",
    "disagreement_score",
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df[required].dropna().copy()

y = df["incorrect"].astype(int).to_numpy()
entropy = df["semantic_entropy_score"].astype(float).to_numpy()
disagreement = df["disagreement_score"].astype(float).to_numpy()

positive_idx = np.where(y == 1)[0]
negative_idx = np.where(y == 0)[0]

if len(positive_idx) == 0 or len(negative_idx) == 0:
    raise ValueError("Both correct and incorrect answers must be present.")

print("=" * 65)
print("BOOTSTRAP EVALUATION: AUDITED DETECTOR COMPARISON")
print("=" * 65)
print(f"Questions: {len(y)}")
print(f"Incorrect: {len(positive_idx)}")
print(f"Correct: {len(negative_idx)}")
print(f"Bootstrap repetitions: {N_BOOTSTRAPS}")

# ============================================================
# ORIGINAL METRICS
# ============================================================

original_metrics = {
    "Semantic Entropy": {
        "AUROC": roc_auc_score(y, entropy),
        "Average Precision": average_precision_score(y, entropy),
    },
    "Answer Disagreement": {
        "AUROC": roc_auc_score(y, disagreement),
        "Average Precision": average_precision_score(y, disagreement),
    },
}

# ============================================================
# STRATIFIED BOOTSTRAP
# Keep the original number of positive and negative examples
# in each bootstrap sample.
# ============================================================

rng = np.random.default_rng(SEED)

bootstrap_results = []

for b in range(N_BOOTSTRAPS):

    sampled_positive = rng.choice(
        positive_idx, size=len(positive_idx), replace=True
    )
    sampled_negative = rng.choice(
        negative_idx, size=len(negative_idx), replace=True
    )

    sampled_idx = np.concatenate(
        [sampled_positive, sampled_negative]
    )

    y_b = y[sampled_idx]
    entropy_b = entropy[sampled_idx]
    disagreement_b = disagreement[sampled_idx]

    entropy_auc = roc_auc_score(y_b, entropy_b)
    entropy_ap = average_precision_score(y_b, entropy_b)

    disagreement_auc = roc_auc_score(y_b, disagreement_b)
    disagreement_ap = average_precision_score(y_b, disagreement_b)

    bootstrap_results.append({
        "bootstrap": b + 1,
        "entropy_AUROC": entropy_auc,
        "entropy_AP": entropy_ap,
        "disagreement_AUROC": disagreement_auc,
        "disagreement_AP": disagreement_ap,
        "AUROC_difference": entropy_auc - disagreement_auc,
        "AP_difference": entropy_ap - disagreement_ap,
    })

boot = pd.DataFrame(bootstrap_results)

# ============================================================
# CONFIDENCE INTERVALS
# ============================================================

def ci(values):
    return np.percentile(values, [2.5, 97.5])


summary_rows = []

for method, metric_name, values in [
    ("Semantic Entropy", "AUROC", boot["entropy_AUROC"]),
    ("Semantic Entropy", "Average Precision", boot["entropy_AP"]),
    ("Answer Disagreement", "AUROC", boot["disagreement_AUROC"]),
    ("Answer Disagreement", "Average Precision", boot["disagreement_AP"]),
]:

    lower, upper = ci(values)

    summary_rows.append({
        "method": method,
        "metric": metric_name,
        "original_estimate": original_metrics[method][metric_name],
        "bootstrap_mean": values.mean(),
        "CI_95_lower": lower,
        "CI_95_upper": upper,
    })

# ============================================================
# PAIRED DIFFERENCE CONFIDENCE INTERVALS
# Positive difference means Semantic Entropy is higher.
# ============================================================

for metric_name, values in [
    ("AUROC", boot["AUROC_difference"]),
    ("Average Precision", boot["AP_difference"]),
]:

    lower, upper = ci(values)

    summary_rows.append({
        "method": "Semantic Entropy minus Answer Disagreement",
        "metric": metric_name,
        "original_estimate": (
            original_metrics["Semantic Entropy"][metric_name]
            - original_metrics["Answer Disagreement"][metric_name]
        ),
        "bootstrap_mean": values.mean(),
        "CI_95_lower": lower,
        "CI_95_upper": upper,
    })

summary = pd.DataFrame(summary_rows)

# ============================================================
# SAVE RESULTS
# ============================================================

boot.to_csv(
    METRICS_DIR / "bootstrap_distribution.csv",
    index=False
)

summary.to_csv(
    METRICS_DIR / "bootstrap_confidence_intervals.csv",
    index=False
)

# ============================================================
# PRINT SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("METRICS AND 95% BOOTSTRAP CONFIDENCE INTERVALS")
print("=" * 65)

print(summary.to_string(index=False))

print("\n" + "=" * 65)
print("PAIRED DIFFERENCES")
print("=" * 65)

for metric_name in ["AUROC", "Average Precision"]:

    row = summary[
        (summary["method"] ==
         "Semantic Entropy minus Answer Disagreement")
        & (summary["metric"] == metric_name)
    ].iloc[0]

    print(f"\n{metric_name}")
    print(f"Difference: {row['original_estimate']:.6f}")
    print(
        f"95% CI: [{row['CI_95_lower']:.6f}, "
        f"{row['CI_95_upper']:.6f}]"
    )

    if row["CI_95_lower"] <= 0 <= row["CI_95_upper"]:
        print("Interpretation: CI includes zero.")
    else:
        print("Interpretation: CI excludes zero.")

# ============================================================
# PLOT 1: DETECTOR METRIC COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

methods = ["Semantic Entropy", "Answer Disagreement"]
metrics_to_plot = ["AUROC", "Average Precision"]

x = np.arange(len(metrics_to_plot))
width = 0.35

for i, method in enumerate(methods):

    vals = [
        original_metrics[method][metric]
        for metric in metrics_to_plot
    ]

    ax.bar(
        x + (i - 0.5) * width,
        vals,
        width,
        label=method
    )

ax.set_xticks(x)
ax.set_xticklabels(metrics_to_plot)
ax.set_ylim(0, 1)
ax.set_ylabel("Score")
ax.set_title("Audited Detector Performance")
ax.legend()
fig.tight_layout()

fig.savefig(
    PLOTS_DIR / "audited_detector_comparison.png",
    dpi=300
)
plt.close(fig)

# ============================================================
# PLOT 2: BOOTSTRAP AUROC DISTRIBUTIONS
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(
    boot["entropy_AUROC"],
    bins=40,
    alpha=0.6,
    label="Semantic Entropy"
)

ax.hist(
    boot["disagreement_AUROC"],
    bins=40,
    alpha=0.6,
    label="Answer Disagreement"
)

ax.set_xlabel("AUROC")
ax.set_ylabel("Bootstrap Frequency")
ax.set_title("Bootstrap AUROC Distributions")
ax.legend()

fig.tight_layout()

fig.savefig(
    PLOTS_DIR / "bootstrap_auroc_distributions.png",
    dpi=300
)
plt.close(fig)

# ============================================================
# PLOT 3: PAIRED AUROC DIFFERENCE
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(
    boot["AUROC_difference"],
    bins=40
)

ax.axvline(0, linestyle="--")

ax.set_xlabel("Semantic Entropy AUROC - Answer Disagreement AUROC")
ax.set_ylabel("Bootstrap Frequency")
ax.set_title("Paired Bootstrap AUROC Difference")

fig.tight_layout()

fig.savefig(
    PLOTS_DIR / "paired_auroc_difference.png",
    dpi=300
)
plt.close(fig)

# ============================================================
# PLOT 4: PAIRED AP DIFFERENCE
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(
    boot["AP_difference"],
    bins=40
)

ax.axvline(0, linestyle="--")

ax.set_xlabel("Semantic Entropy AP - Answer Disagreement AP")
ax.set_ylabel("Bootstrap Frequency")
ax.set_title("Paired Bootstrap Average Precision Difference")

fig.tight_layout()

fig.savefig(
    PLOTS_DIR / "paired_ap_difference.png",
    dpi=300
)
plt.close(fig)

print("\nSaved files:")
print(METRICS_DIR / "bootstrap_distribution.csv")
print(METRICS_DIR / "bootstrap_confidence_intervals.csv")
print(PLOTS_DIR / "audited_detector_comparison.png")
print(PLOTS_DIR / "bootstrap_auroc_distributions.png")
print(PLOTS_DIR / "paired_auroc_difference.png")
print(PLOTS_DIR / "paired_ap_difference.png")

print("\nBOOTSTRAP EVALUATION COMPLETE.")
