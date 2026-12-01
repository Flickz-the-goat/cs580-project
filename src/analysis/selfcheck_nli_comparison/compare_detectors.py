import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)

ORIGINAL_DATA = os.path.join(
    PROJECT_ROOT,
    "results",
    "metrics",
    "expansion_manually_verified",
    "manually_verified_dataset.csv",
)

NLI_DATA = os.path.join(
    PROJECT_ROOT,
    "results",
    "selfcheck_nli",
    "scores.csv",
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "selfcheck_nli_comparison",
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_SEED = 42
N_BOOTSTRAP = 5000

# --------------------------------------------------
# Load and merge data
# --------------------------------------------------

original = pd.read_csv(ORIGINAL_DATA)
nli = pd.read_csv(NLI_DATA)

nli = nli[["question_id", "selfcheck_nli_score"]]

data = original.merge(
    nli,
    on="question_id",
    how="inner",
    validate="one_to_one",
)

if len(data) != 175:
    raise ValueError(f"Expected 175 matched questions, got {len(data)}")

if not data["manual_verdict"].isin(["correct", "incorrect"]).all():
    raise ValueError("Unexpected ground-truth labels found.")

y = (data["manual_verdict"] == "incorrect").astype(int).to_numpy()

scores = {
    "Semantic Entropy": data["semantic_entropy_bits"].to_numpy(),
    "Answer Disagreement": data["disagreement_score"].to_numpy(),
    "SelfCheck NLI": data["selfcheck_nli_score"].to_numpy(),
}

print("Matched questions:", len(data))
print("Labels:", data["manual_verdict"].value_counts().to_dict())

# --------------------------------------------------
# Point estimates
# --------------------------------------------------

results = []

for detector, score in scores.items():
    results.append({
        "Detector": detector,
        "AUROC": roc_auc_score(y, score),
        "Average_Precision": average_precision_score(y, score),
    })

point_metrics = pd.DataFrame(results)

print("\n===== Detector Point Metrics =====")
print(point_metrics.to_string(index=False))

point_metrics.to_csv(
    os.path.join(OUTPUT_DIR, "point_metrics.csv"),
    index=False,
)

# --------------------------------------------------
# Paired bootstrap confidence intervals
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)

bootstrap_metrics = {
    detector: {"AUROC": [], "AP": []}
    for detector in scores
}

bootstrap_differences = {
    "SelfCheck NLI - Semantic Entropy": {"AUROC": [], "AP": []},
    "SelfCheck NLI - Answer Disagreement": {"AUROC": [], "AP": []},
    "Semantic Entropy - Answer Disagreement": {"AUROC": [], "AP": []},
}

n = len(y)

for _ in range(N_BOOTSTRAP):
    indices = rng.choice(n, size=n, replace=True)
    y_boot = y[indices]

    # Skip bootstrap replicates containing only one class.
    if len(np.unique(y_boot)) < 2:
        continue

    boot_values = {}

    for detector, score in scores.items():
        score_boot = score[indices]

        auc = roc_auc_score(y_boot, score_boot)
        ap = average_precision_score(y_boot, score_boot)

        bootstrap_metrics[detector]["AUROC"].append(auc)
        bootstrap_metrics[detector]["AP"].append(ap)

        boot_values[detector] = {
            "AUROC": auc,
            "AP": ap,
        }

    comparisons = [
        ("SelfCheck NLI - Semantic Entropy",
         "SelfCheck NLI", "Semantic Entropy"),
        ("SelfCheck NLI - Answer Disagreement",
         "SelfCheck NLI", "Answer Disagreement"),
        ("Semantic Entropy - Answer Disagreement",
         "Semantic Entropy", "Answer Disagreement"),
    ]

    for comparison, first, second in comparisons:
        for metric in ["AUROC", "AP"]:
            difference = (
                boot_values[first][metric]
                - boot_values[second][metric]
            )
            bootstrap_differences[comparison][metric].append(difference)

# --------------------------------------------------
# Confidence intervals for individual detectors
# --------------------------------------------------

ci_results = []

for detector in scores:
    for metric in ["AUROC", "AP"]:
        values = np.array(bootstrap_metrics[detector][metric])

        ci_results.append({
            "Detector": detector,
            "Metric": metric,
            "Lower_95_CI": np.percentile(values, 2.5),
            "Upper_95_CI": np.percentile(values, 97.5),
            "Bootstrap_Replicates": len(values),
        })

ci_df = pd.DataFrame(ci_results)

print("\n===== Individual Detector Bootstrap CIs =====")
print(ci_df.to_string(index=False))

ci_df.to_csv(
    os.path.join(OUTPUT_DIR, "bootstrap_confidence_intervals.csv"),
    index=False,
)

# --------------------------------------------------
# Confidence intervals for paired differences
# --------------------------------------------------

difference_results = []

for comparison, metrics in bootstrap_differences.items():
    for metric, values in metrics.items():
        values = np.array(values)

        difference_results.append({
            "Comparison": comparison,
            "Metric": metric,
            "Mean_Bootstrap_Difference": np.mean(values),
            "Lower_95_CI": np.percentile(values, 2.5),
            "Upper_95_CI": np.percentile(values, 97.5),
            "Bootstrap_Replicates": len(values),
        })

difference_df = pd.DataFrame(difference_results)

print("\n===== Paired Bootstrap Differences =====")
print(difference_df.to_string(index=False))

difference_df.to_csv(
    os.path.join(OUTPUT_DIR, "paired_bootstrap_differences.csv"),
    index=False,
)

# --------------------------------------------------
# Save merged comparison dataset
# --------------------------------------------------

data.to_csv(
    os.path.join(OUTPUT_DIR, "merged_comparison_data.csv"),
    index=False,
)

# --------------------------------------------------
# Save summary JSON
# --------------------------------------------------

summary = {
    "dataset": "TriviaQA_expanded_175",
    "num_questions": len(data),
    "num_incorrect": int(y.sum()),
    "num_correct": int((y == 0).sum()),
    "positive_class": "incorrect",
    "bootstrap_replicates_requested": N_BOOTSTRAP,
    "random_seed": RANDOM_SEED,
    "detectors": point_metrics.to_dict(orient="records"),
    "paired_bootstrap_differences": difference_df.to_dict(
        orient="records"
    ),
}

with open(
    os.path.join(OUTPUT_DIR, "comparison_summary.json"),
    "w",
    encoding="utf-8",
) as f:
    json.dump(summary, f, indent=4)

print("\nAll comparison files saved to:")
print(OUTPUT_DIR)
