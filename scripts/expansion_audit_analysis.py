import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

input_file = "data/audit/expansion_openai_verified.csv"
output_file = "results/metrics/expansion_audit_analysis.xlsx"

df = pd.read_csv(input_file)
audited = df[df["manual_verdict"].isin(["correct", "incorrect"])].copy()

audited["screening_prediction"] = audited["screening_class"].map({
    "exact_match": "correct",
    "non_match": "incorrect"
})

y_true = audited["manual_verdict"]
y_pred = audited["screening_prediction"]

tn, fp, fn, tp = confusion_matrix(
    y_true == "incorrect",
    y_pred == "incorrect",
    labels=[False, True]
).ravel()

metrics = pd.DataFrame({
    "metric": [
        "Sample size", "Excluded uncertain", "Accuracy",
        "Precision (incorrect)", "Recall (incorrect)", "Specificity",
        "F1 (incorrect)", "True negatives", "False positives",
        "False negatives", "True positives"
    ],
    "value": [
        len(audited), len(df)-len(audited),
        accuracy_score(y_true, y_pred),
        precision_score(y_true, y_pred, pos_label="incorrect"),
        recall_score(y_true, y_pred, pos_label="incorrect"),
        tn/(tn+fp) if (tn+fp) else 0,
        f1_score(y_true, y_pred, pos_label="incorrect"),
        tn, fp, fn, tp
    ]
})

cross_tab = pd.crosstab(df["screening_class"], df["manual_verdict"], margins=True)

verdict_counts = df["manual_verdict"].value_counts().rename_axis("manual_verdict").reset_index(name="count")
screening_counts = df["screening_class"].value_counts().rename_axis("screening_class").reset_index(name="count")

group_summary = pd.crosstab(
    df["screening_class"], df["manual_verdict"], normalize="index"
) * 100

disagreements = audited[audited["screening_prediction"] != audited["manual_verdict"]].copy()
uncertain = df[df["manual_verdict"] == "uncertain"].copy()

with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
    metrics.to_excel(writer, sheet_name="Binary_Metrics", index=False)
    cross_tab.to_excel(writer, sheet_name="Cross_Tabulation")
    verdict_counts.to_excel(writer, sheet_name="Verdict_Counts", index=False)
    screening_counts.to_excel(writer, sheet_name="Screening_Counts", index=False)
    group_summary.to_excel(writer, sheet_name="Group_Percentages")
    disagreements.to_excel(writer, sheet_name="Disagreements", index=False)
    uncertain.to_excel(writer, sheet_name="Uncertain", index=False)
    df.to_excel(writer, sheet_name="All_175_Audits", index=False)

print("Saved:", output_file)
print(metrics.to_string(index=False))
print("\nCross-tabulation:\n", cross_tab)
print("\nDisagreements:", len(disagreements))
print("Uncertain:", len(uncertain))
