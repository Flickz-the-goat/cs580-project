
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
)
from scipy.stats import spearmanr


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "results/metrics/audited_detector_comparison_data.csv"
)

METRICS_DIR = Path("results/metrics")
PLOTS_DIR = Path("results/plots")

METRICS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TOP_N = 10

DETECTORS = {
    "Semantic Entropy": "semantic_entropy_score",
    "Answer Disagreement": "disagreement_score",
}


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

print("=" * 65)
print("ERROR ANALYSIS AND ROBUSTNESS EVALUATION")
print("=" * 65)

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "question_id",
    "question",
    "primary_answer",
    "incorrect",
    "semantic_entropy_score",
    "disagreement_score",
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df["incorrect"] = pd.to_numeric(
    df["incorrect"], errors="coerce"
)

for column in DETECTORS.values():
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna(
    subset=["incorrect"] + list(DETECTORS.values())
).copy()

df["incorrect"] = df["incorrect"].astype(int)

if not set(df["incorrect"].unique()).issubset({0, 1}):
    raise ValueError("The incorrect column must contain only 0 and 1.")

y = df["incorrect"].to_numpy()

if len(np.unique(y)) != 2:
    raise ValueError("Both correct and incorrect answers are required.")

print(f"\nQuestions evaluated: {len(df)}")
print(f"Incorrect answers: {(y == 1).sum()}")
print(f"Correct answers: {(y == 0).sum()}")


# ============================================================
# 1. SCORE DISTRIBUTION ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("1. SCORE DISTRIBUTION ANALYSIS")
print("=" * 65)

distribution_rows = []

for detector, column in DETECTORS.items():
    for label, group in df.groupby("incorrect"):
        scores = group[column]

        distribution_rows.append({
            "detector": detector,
            "answer_type": (
                "Incorrect" if label == 1 else "Correct"
            ),
            "count": len(scores),
            "mean": scores.mean(),
            "median": scores.median(),
            "std": scores.std(),
            "minimum": scores.min(),
            "maximum": scores.max(),
        })

distribution_df = pd.DataFrame(distribution_rows)

distribution_df.to_csv(
    METRICS_DIR / "score_distribution_analysis.csv",
    index=False,
)

print(distribution_df.to_string(index=False))


# ============================================================
# 2. RANKING AND DETECTOR COMPARISON
# ============================================================

print("\n" + "=" * 65)
print("2. RANKING ANALYSIS")
print("=" * 65)

ranking_rows = []

for detector, column in DETECTORS.items():
    df[f"{column}_rank"] = df[column].rank(
        ascending=False,
        method="average",
    )

    ranking_rows.append({
        "detector": detector,
        "AUROC": roc_auc_score(y, df[column]),
        "Average_Precision": average_precision_score(
            y, df[column]
        ),
        "Spearman_score_label": spearmanr(
            df[column], y
        ).statistic,
    })

ranking_df = pd.DataFrame(ranking_rows)

ranking_df.to_csv(
    METRICS_DIR / "detector_ranking_analysis.csv",
    index=False,
)

print(ranking_df.to_string(index=False))

rank_correlation = spearmanr(
    df[DETECTORS["Semantic Entropy"]],
    df[DETECTORS["Answer Disagreement"]],
).statistic

print(
    "\nSpearman correlation between detector scores:",
    round(rank_correlation, 4),
)


# ============================================================
# 3. QUESTION-LEVEL ERROR ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("3. QUESTION-LEVEL ERROR ANALYSIS")
print("=" * 65)

error_df = df.copy()

for detector, column in DETECTORS.items():
    error_df[f"{detector}_rank"] = error_df[column].rank(
        ascending=False,
        method="min",
    )

    error_df[f"{detector}_risk_percentile"] = (
        error_df[column].rank(pct=True) * 100
    )

# Questions ranked highly by both detectors
error_df["average_rank"] = (
    error_df["Semantic Entropy_rank"]
    + error_df["Answer Disagreement_rank"]
) / 2

error_df["both_detectors_top_10"] = (
    (error_df["Semantic Entropy_rank"] <= TOP_N)
    & (error_df["Answer Disagreement_rank"] <= TOP_N)
)

error_columns = [
    "question_id",
    "question",
    "primary_answer",
    "incorrect",
    "review_notes",
    "source_evidence",
    "semantic_entropy_score",
    "disagreement_score",
    "Semantic Entropy_rank",
    "Answer Disagreement_rank",
    "average_rank",
    "both_detectors_top_10",
]

available_error_columns = [
    c for c in error_columns if c in error_df.columns
]

error_df[available_error_columns].sort_values(
    "average_rank"
).to_csv(
    METRICS_DIR / "question_level_error_analysis.csv",
    index=False,
)

print("\nTop questions ranked as highest risk by both detectors:")

top_both = error_df[
    error_df["both_detectors_top_10"]
].sort_values("average_rank")

if len(top_both):
    print(
        top_both[
            [
                "question_id",
                "incorrect",
                "semantic_entropy_score",
                "disagreement_score",
            ]
        ].to_string(index=False)
    )
else:
    print("No questions appeared in both top-10 lists.")


# ============================================================
# 4. THRESHOLD ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("4. THRESHOLD ANALYSIS")
print("=" * 65)

threshold_rows = []
best_threshold_rows = []

threshold_data = {}

for detector, column in DETECTORS.items():
    scores = df[column].to_numpy()

    # Evaluate thresholds across the observed score range.
    thresholds = np.unique(
        np.quantile(scores, np.linspace(0, 1, 101))
    )

    detector_rows = []

    for threshold in thresholds:
        predictions = (scores >= threshold).astype(int)

        precision = precision_score(
            y, predictions, zero_division=0
        )
        recall = recall_score(
            y, predictions, zero_division=0
        )
        f1 = f1_score(
            y, predictions, zero_division=0
        )
        accuracy = accuracy_score(y, predictions)

        tn, fp, fn, tp = confusion_matrix(
            y, predictions, labels=[0, 1]
        ).ravel()

        row = {
            "detector": detector,
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "F1": f1,
            "accuracy": accuracy,
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
        }

        threshold_rows.append(row)
        detector_rows.append(row)

    detector_thresholds = pd.DataFrame(detector_rows)
    threshold_data[detector] = detector_thresholds

    best = detector_thresholds.loc[
        detector_thresholds["F1"].idxmax()
    ]

    best_threshold_rows.append({
        "detector": detector,
        "best_threshold_by_F1": best["threshold"],
        "precision": best["precision"],
        "recall": best["recall"],
        "F1": best["F1"],
        "accuracy": best["accuracy"],
        "TP": best["TP"],
        "FP": best["FP"],
        "TN": best["TN"],
        "FN": best["FN"],
    })

threshold_df = pd.DataFrame(threshold_rows)
best_threshold_df = pd.DataFrame(best_threshold_rows)

threshold_df.to_csv(
    METRICS_DIR / "threshold_analysis.csv",
    index=False,
)

best_threshold_df.to_csv(
    METRICS_DIR / "best_threshold_results.csv",
    index=False,
)

print("\nBest threshold by F1 for each detector:")
print(best_threshold_df.to_string(index=False))


# ============================================================
# 5. PRECISION-RECALL ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("5. PRECISION-RECALL ANALYSIS")
print("=" * 65)

pr_rows = []

plt.figure(figsize=(8, 6))

for detector, column in DETECTORS.items():
    precision, recall, _ = precision_recall_curve(
        y, df[column]
    )

    ap = average_precision_score(y, df[column])

    plt.plot(
        recall,
        precision,
        label=f"{detector} (AP={ap:.4f})",
    )

    pr_rows.append({
        "detector": detector,
        "average_precision": ap,
    })

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "precision_recall_curves.png",
    dpi=300,
)

plt.close()

pd.DataFrame(pr_rows).to_csv(
    METRICS_DIR / "precision_recall_results.csv",
    index=False,
)


# ============================================================
# 6. PLOT SCORE DISTRIBUTIONS
# ============================================================

for detector, column in DETECTORS.items():
    correct_scores = df.loc[
        df["incorrect"] == 0, column
    ]

    incorrect_scores = df.loc[
        df["incorrect"] == 1, column
    ]

    plt.figure(figsize=(8, 6))

    plt.boxplot(
        [correct_scores, incorrect_scores],
        tick_labels=["Correct", "Incorrect"],
    )

    plt.ylabel("Detector score")
    plt.title(f"{detector}: Correct vs Incorrect Answers")
    plt.grid(True, axis="y")
    plt.tight_layout()

    filename = (
        detector.lower().replace(" ", "_")
        + "_score_distribution.png"
    )

    plt.savefig(
        PLOTS_DIR / filename,
        dpi=300,
    )

    plt.close()


# ============================================================
# 7. PLOT THRESHOLD PERFORMANCE
# ============================================================

for detector, results in threshold_data.items():
    plt.figure(figsize=(8, 6))

    plt.plot(
        results["threshold"],
        results["precision"],
        label="Precision",
    )

    plt.plot(
        results["threshold"],
        results["recall"],
        label="Recall",
    )

    plt.plot(
        results["threshold"],
        results["F1"],
        label="F1",
    )

    plt.xlabel("Risk threshold")
    plt.ylabel("Metric value")
    plt.title(f"{detector}: Threshold Performance")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    filename = (
        detector.lower().replace(" ", "_")
        + "_threshold_performance.png"
    )

    plt.savefig(
        PLOTS_DIR / filename,
        dpi=300,
    )

    plt.close()


# ============================================================
# 8. SAVE ANALYSIS SUMMARY
# ============================================================

summary = {
    "questions": len(df),
    "incorrect_answers": int((y == 1).sum()),
    "correct_answers": int((y == 0).sum()),
    "incorrect_prevalence": float(np.mean(y)),
    "detector_score_spearman_correlation": float(
        rank_correlation
    ),
    "note": (
        "Best thresholds are exploratory and selected on "
        "the same small dataset. They are not independent "
        "estimates of future performance."
    ),
}

pd.DataFrame([summary]).to_csv(
    METRICS_DIR / "error_robustness_summary.csv",
    index=False,
)

print("\n" + "=" * 65)
print("ANALYSIS COMPLETE")
print("=" * 65)

print("\nGenerated metric files:")
for path in sorted(METRICS_DIR.glob("*analysis*.csv")):
    print(path)

for filename in [
    "best_threshold_results.csv",
    "threshold_analysis.csv",
    "precision_recall_results.csv",
    "error_robustness_summary.csv",
]:
    print(METRICS_DIR / filename)

print("\nGenerated plots:")
for path in sorted(PLOTS_DIR.glob("*.png")):
    print(path)

print("\nNo model responses were regenerated.")
