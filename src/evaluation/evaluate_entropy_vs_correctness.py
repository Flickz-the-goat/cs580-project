import json
import re
import string
import pandas as pd

ANSWER_FILE = "answer_pilot_backup.json"
ENTROPY_FILE = "semantic_entropy_results.csv"
OUTPUT_FILE = "entropy_correctness_evaluation.csv"


def normalize(text):
    text = str(text).lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text


with open(ANSWER_FILE, encoding="utf-8") as f:
    answers = json.load(f)

entropy_df = pd.read_csv(ENTROPY_FILE)

answer_df = pd.DataFrame(answers)

merged = answer_df.merge(
    entropy_df,
    on="question_id",
    how="inner",
    suffixes=("_answer", "_entropy")
)

results = []

for _, row in merged.iterrows():
    primary = normalize(row["primary_answer"])
    references = [normalize(ref) for ref in row["references"]]

    matched_reference = next(
        (ref for ref in references if primary == ref),
        None
    )

    is_correct = matched_reference is not None

    results.append({
        "question_id": row["question_id"],
        "question": row["question_answer"],
        "primary_answer": row["primary_answer"],
        "is_correct": is_correct,
        "matched_reference": matched_reference if is_correct else "",
        "semantic_entropy_bits": row["semantic_entropy_bits"],
        "num_semantic_clusters": row["num_semantic_clusters"],
        "threshold": row["threshold"]
    })

df = pd.DataFrame(results)

df.to_csv(OUTPUT_FILE, index=False)

print("=" * 60)
print("ENTROPY VS CORRECTNESS EVALUATION")
print("=" * 60)

print("Questions evaluated:", len(df))
print("Correct answers:", int(df["is_correct"].sum()))
print("Incorrect answers:", int((~df["is_correct"]).sum()))
print("Accuracy:", round(df["is_correct"].mean(), 4))

print("\nMean entropy by correctness:")
print(df.groupby("is_correct")["semantic_entropy_bits"].mean())

print("\nMedian entropy by correctness:")
print(df.groupby("is_correct")["semantic_entropy_bits"].median())

if df["is_correct"].nunique() > 1:
    correlation = df["is_correct"].astype(int).corr(
        df["semantic_entropy_bits"]
    )
    print("\nPearson correlation between correctness and entropy:")
    print(round(correlation, 4))

print("\nSaved:", OUTPUT_FILE)
print("=" * 60)