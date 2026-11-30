
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

# ============================================================
# CONFIGURATION
# ============================================================

INPUT = Path("results/metrics/audited_detector_comparison_data.csv")
OUT = Path("results/metrics")
PLOTS = Path("results/plots")

OUT.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

DETECTORS = {
    "Semantic Entropy": "semantic_entropy_score",
    "Answer Disagreement": "disagreement_score",
}

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("CORRECTED THRESHOLD AND ERROR ANALYSIS")
print("=" * 65)

df = pd.read_csv(INPUT)

required = [
    "question_id", "question", "primary_answer", "incorrect",
    "semantic_entropy_score", "disagreement_score"
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

df["incorrect"] = pd.to_numeric(df["incorrect"], errors="coerce")

for col in DETECTORS.values():
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(
    subset=["incorrect"] + list(DETECTORS.values())
).copy()

df["incorrect"] = df["incorrect"].astype(int)

if not set(df["incorrect"].unique()).issubset({0, 1}):
    raise ValueError("incorrect must contain only 0 and 1.")

y = df["incorrect"].to_numpy()

if len(np.unique(y)) != 2:
    raise ValueError("Both correct and incorrect answers are required.")

print(f"\nQuestions: {len(df)}")
print(f"Incorrect: {(y == 1).sum()}")
print(f"Correct: {(y == 0).sum()}")
print(f"Incorrect prevalence: {y.mean():.3f}")


# ============================================================
# THRESHOLD EVALUATION
# ============================================================

all_threshold_rows = []
best_rows = []
error_cases = []

for detector, col in DETECTORS.items():

    print("\n" + "=" * 65)
    print(detector.upper())
    print("=" * 65)

    scores = df[col].to_numpy()

    # Use midpoints between unique observed scores.
    unique_scores = np.sort(np.unique(scores))

    if len(unique_scores) < 2:
        raise ValueError(f"Not enough unique scores for {detector}")

    thresholds = np.concatenate([
        [unique_scores[0] - 1e-9],
        (unique_scores[:-1] + unique_scores[1:]) / 2,
        [unique_scores[-1] + 1e-9],
    ])

    detector_rows = []

    for threshold in thresholds:

        pred = (scores >= threshold).astype(int)

        # Exclude trivial all-positive and all-negative predictions.
        if len(np.unique(pred)) < 2:
            continue

        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()

        precision = precision_score(
            y, pred, zero_division=0
        )
        recall = recall_score(
            y, pred, zero_division=0
        )
        f1 = f1_score(
            y, pred, zero_division=0
        )
        accuracy = accuracy_score(y, pred)
        balanced = balanced_accuracy_score(y, pred)

        row = {
            "detector": detector,
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "F1": f1,
            "accuracy": accuracy,
            "balanced_accuracy": balanced,
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "predicted_incorrect": int(pred.sum()),
            "predicted_correct": int((pred == 0).sum()),
        }

        detector_rows.append(row)
        all_threshold_rows.append(row)

    results = pd.DataFrame(detector_rows)

    if results.empty:
        raise ValueError(f"No non-trivial thresholds for {detector}")

    # Select the threshold with highest F1.
    # Ties: prefer higher balanced accuracy, then higher precision.
    best = results.sort_values(
        ["F1", "balanced_accuracy", "precision"],
        ascending=False,
    ).iloc[0]

    best_rows.append(best.to_dict())

    print("\nBest non-trivial exploratory threshold:")
    print(best.to_string())

    threshold = best["threshold"]
    pred = (scores >= threshold).astype(int)

    # Save individual false positives and false negatives.
    for index, (_, row) in enumerate(df.iterrows()):
        actual = int(row["incorrect"])
        predicted = int(pred[index])

        if actual == 0 and predicted == 1:
            error_type = "False Positive"
        elif actual == 1 and predicted == 0:
            error_type = "False Negative"
        elif actual == 1 and predicted == 1:
            error_type = "True Positive"
        else:
            error_type = "True Negative"

        error_cases.append({
            "detector": detector,
            "question_id": row["question_id"],
            "question": row["question"],
            "primary_answer": row["primary_answer"],
            "actual_incorrect": actual,
            "predicted_incorrect": predicted,
            "score": scores[index],
            "selected_threshold": threshold,
            "error_type": error_type,
            "review_notes": row.get("review_notes", ""),
            "source_evidence": row.get("source_evidence", ""),
        })

    # Threshold plot
    plt.figure(figsize=(9, 6))
    plt.plot(results["threshold"], results["precision"], label="Precision")
    plt.plot(results["threshold"], results["recall"], label="Recall")
    plt.plot(results["threshold"], results["F1"], label="F1")
    plt.plot(
        results["threshold"],
        results["balanced_accuracy"],
        label="Balanced Accuracy",
    )
    plt.axvline(
        threshold,
        linestyle="--",
        label="Selected exploratory threshold",
    )
    plt.xlabel("Risk threshold")
    plt.ylabel("Metric")
    plt.title(f"{detector}: Non-trivial Threshold Analysis")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    filename = detector.lower().replace(" ", "_")
    plt.savefig(
        PLOTS / f"{filename}_corrected_thresholds.png",
        dpi=300,
    )
    plt.close()


# ============================================================
# SAVE RESULTS
# ============================================================

threshold_df = pd.DataFrame(all_threshold_rows)
best_df = pd.DataFrame(best_rows)
errors_df = pd.DataFrame(error_cases)

threshold_df.to_csv(
    OUT / "corrected_threshold_analysis.csv",
    index=False,
)

best_df.to_csv(
    OUT / "corrected_best_thresholds.csv",
    index=False,
)

errors_df.to_csv(
    OUT / "corrected_question_error_cases.csv",
    index=False,
)

# ============================================================
# ERROR SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("FALSE POSITIVE / FALSE NEGATIVE SUMMARY")
print("=" * 65)

error_summary = (
    errors_df.groupby(["detector", "error_type"])
    .size()
    .unstack(fill_value=0)
)

print(error_summary.to_string())

error_summary.to_csv(
    OUT / "corrected_error_summary.csv"
)

# ============================================================
# DETECTOR COMPARISON
# ============================================================

print("\n" + "=" * 65)
print("DETECTOR COMPARISON")
print("=" * 65)

comparison_rows = []

for detector, col in DETECTORS.items():
    comparison_rows.append({
        "detector": detector,
        "AUROC": roc_auc_score(y, df[col]),
        "Average_Precision": average_precision_score(y, df[col]),
        "mean_score_correct": df.loc[y == 0, col].mean(),
        "mean_score_incorrect": df.loc[y == 1, col].mean(),
    })

comparison = pd.DataFrame(comparison_rows)

print(comparison.to_string(index=False))

comparison.to_csv(
    OUT / "corrected_detector_comparison.csv",
    index=False,
)

# ============================================================
# INVESTIGATE HIGH UNCERTAINTY BUT CORRECT ANSWERS
# ============================================================

print("\n" + "=" * 65)
print("HIGH UNCERTAINTY BUT CORRECT ANSWERS")
print("=" * 65)

correct = df[df["incorrect"] == 0].copy()

for detector, col in DETECTORS.items():
    print(f"\n{detector}:")
    print(
        correct.sort_values(col, ascending=False)[
            ["question_id", "question", "primary_answer", col]
        ].head(5).to_string(index=False)
    )

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("CORRECTED ANALYSIS COMPLETE")
print("=" * 65)

print("\nSaved CSV files:")
for name in [
    "corrected_threshold_analysis.csv",
    "corrected_best_thresholds.csv",
    "corrected_question_error_cases.csv",
    "corrected_error_summary.csv",
    "corrected_detector_comparison.csv",
]:
    print(OUT / name)

print("\nSaved plots:")
for detector in DETECTORS:
    filename = detector.lower().replace(" ", "_")
    print(PLOTS / f"{filename}_corrected_thresholds.png")

print("\nThresholds are exploratory, not independently validated.")
print("No model responses were regenerated.")
