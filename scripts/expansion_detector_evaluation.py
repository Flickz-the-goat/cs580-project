import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

INPUT_FILE = "data/processed/expansion_detector_scores.csv"
OUTPUT_DIR = "results/metrics"

df = pd.read_csv(INPUT_FILE)
df = df[df["manual_verdict"].isin(["correct", "incorrect"])].copy()

df["y_true"] = (df["manual_verdict"] == "incorrect").astype(int)

y = df["y_true"].values
entropy = df["semantic_entropy_bits"].values
disagreement = df["disagreement_score"].values

print("Dataset:", len(df))
print("Incorrect:", int(y.sum()))
print("Correct:", int((y == 0).sum()))

print("\n--- Detector Performance ---")
for name, scores in [
    ("Semantic Entropy", entropy),
    ("Disagreement", disagreement)
]:
    print(f"\n{name}")
    print("AUROC:", round(roc_auc_score(y, scores), 4))
    print("AP:", round(average_precision_score(y, scores), 4))

# Paired bootstrap: both detectors evaluated on identical resampled questions
rng = np.random.default_rng(580)
n = len(df)
iterations = 2000

auc_entropy = []
auc_disagreement = []
ap_entropy = []
ap_disagreement = []
diff_auc = []
diff_ap = []

for _ in range(iterations):
    indices = rng.choice(n, size=n, replace=True)
    y_boot = y[indices]

    if len(np.unique(y_boot)) < 2:
        continue

    e = entropy[indices]
    d = disagreement[indices]

    ae = roc_auc_score(y_boot, e)
    ad = roc_auc_score(y_boot, d)
    pe = average_precision_score(y_boot, e)
    pd_ = average_precision_score(y_boot, d)

    auc_entropy.append(ae)
    auc_disagreement.append(ad)
    ap_entropy.append(pe)
    ap_disagreement.append(pd_)

    diff_auc.append(ae - ad)
    diff_ap.append(pe - pd_)

def ci(values):
    return np.percentile(values, [2.5, 97.5])

print("\n--- 95% Bootstrap Confidence Intervals ---")

for name, values in [
    ("Entropy AUROC", auc_entropy),
    ("Disagreement AUROC", auc_disagreement),
    ("Entropy AP", ap_entropy),
    ("Disagreement AP", ap_disagreement),
    ("AUROC difference (Entropy - Disagreement)", diff_auc),
    ("AP difference (Entropy - Disagreement)", diff_ap)
]:
    lower, upper = ci(values)
    print(f"{name}: [{lower:.4f}, {upper:.4f}]")

summary = pd.DataFrame([
    {
        "detector": "semantic_entropy",
        "AUROC": roc_auc_score(y, entropy),
        "AP": average_precision_score(y, entropy)
    },
    {
        "detector": "disagreement",
        "AUROC": roc_auc_score(y, disagreement),
        "AP": average_precision_score(y, disagreement)
    }
])

summary.to_csv(
    f"{OUTPUT_DIR}/expansion_detector_performance.csv",
    index=False
)

bootstrap_results = pd.DataFrame([
    {"comparison": "entropy_auroc", "lower_95": ci(auc_entropy)[0], "upper_95": ci(auc_entropy)[1]},
    {"comparison": "disagreement_auroc", "lower_95": ci(auc_disagreement)[0], "upper_95": ci(auc_disagreement)[1]},
    {"comparison": "entropy_ap", "lower_95": ci(ap_entropy)[0], "upper_95": ci(ap_entropy)[1]},
    {"comparison": "disagreement_ap", "lower_95": ci(ap_disagreement)[0], "upper_95": ci(ap_disagreement)[1]},
    {"comparison": "paired_auc_difference", "lower_95": ci(diff_auc)[0], "upper_95": ci(diff_auc)[1]},
    {"comparison": "paired_ap_difference", "lower_95": ci(diff_ap)[0], "upper_95": ci(diff_ap)[1]}
])

bootstrap_results.to_csv(
    f"{OUTPUT_DIR}/expansion_bootstrap_confidence_intervals.csv",
    index=False
)

print("\nSaved:")
print(f"{OUTPUT_DIR}/expansion_detector_performance.csv")
print(f"{OUTPUT_DIR}/expansion_bootstrap_confidence_intervals.csv")
