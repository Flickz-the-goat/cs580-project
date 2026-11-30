import pandas as pd

INPUT_FILE = "entropy_correctness_evaluation.csv"
OUTPUT_FILE = "manual_correctness_audit.csv"

df = pd.read_csv(INPUT_FILE)

audit = df[[
    "question_id",
    "question",
    "primary_answer",
    "is_correct",
    "semantic_entropy_bits",
    "num_semantic_clusters"
]].copy()

audit["manual_correctness"] = ""
audit["review_notes"] = ""

audit.to_csv(OUTPUT_FILE, index=False)

print("Created:", OUTPUT_FILE)
print("Rows:", len(audit))
print("\nOpen the CSV in Excel.")
print("Fill manual_correctness with TRUE or FALSE.")
print("Use review_notes to explain questionable cases.")