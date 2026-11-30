import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

audit = pd.read_csv("data/audit/expansion_manually_verified.csv")
scores = pd.read_csv("data/processed/expansion_detector_scores.csv")

# Use the manually verified labels only
d = scores.drop(columns=["manual_verdict"], errors="ignore").merge(
    audit[["question_id", "manual_verdict"]],
    on="question_id",
    validate="one_to_one"
)

y = (d["manual_verdict"] == "incorrect").astype(int).to_numpy()
entropy = d["semantic_entropy_bits"].to_numpy()
disagreement = d["disagreement_score"].to_numpy()

rng = np.random.default_rng(42)
n = len(y)
results = []

for i in range(2000):
    idx = rng.choice(n, size=n, replace=True)
    yt = y[idx]

    if len(np.unique(yt)) < 2:
        continue

    se_auc = roc_auc_score(yt, entropy[idx])
    se_ap = average_precision_score(yt, entropy[idx])
    ad_auc = roc_auc_score(yt, disagreement[idx])
    ad_ap = average_precision_score(yt, disagreement[idx])

    results.append({
        "SE_AUROC": se_auc,
        "SE_AP": se_ap,
        "AD_AUROC": ad_auc,
        "AD_AP": ad_ap,
        "AUROC_Difference": se_auc - ad_auc,
        "AP_Difference": se_ap - ad_ap
    })

boot = pd.DataFrame(results)

metrics = {
    "Semantic Entropy AUROC": boot["SE_AUROC"],
    "Semantic Entropy AP": boot["SE_AP"],
    "Answer Disagreement AUROC": boot["AD_AUROC"],
    "Answer Disagreement AP": boot["AD_AP"],
    "AUROC Difference (SE - AD)": boot["AUROC_Difference"],
    "AP Difference (SE - AD)": boot["AP_Difference"]
}

print("Bootstrap resamples:", len(boot))
print("\n95% Bootstrap Confidence Intervals:")
for name, values in metrics.items():
    low, high = np.percentile(values, [2.5, 97.5])
    print(f"{name}: [{low:.6f}, {high:.6f}]")

boot.to_csv("results/metrics/expansion_manually_verified_bootstrap.csv", index=False)
print("\nBootstrap data saved.")
