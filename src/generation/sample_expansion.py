import json
import os
import sys
import time
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate import generate_answer, unload_model

INPUT_FILE = "data/audit/expansion_openai_verified.csv"
OUTPUT_FILE = "data/processed/expansion_sampled_answers.json"

NUM_SAMPLES = 10
TEMPERATURE = 0.7

df = pd.read_csv(INPUT_FILE)

if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE, encoding="utf-8") as f:
        results = json.load(f)
    completed_ids = {row["question_id"] for row in results}
    print(f"Resuming: {len(completed_ids)} questions already saved.")
else:
    results = []
    completed_ids = set()

for _, row in df.iterrows():
    qid = str(row["question_id"])

    if qid in completed_ids:
        continue

    question = row["question"]
    print(f"\nQuestion {len(results)+1}/{len(df)} | {qid}")
    sampled_answers = []

    for j in range(NUM_SAMPLES):
        answer = generate_answer(question, temperature=TEMPERATURE)
        sampled_answers.append(answer)
        print(f"Sample {j+1}/{NUM_SAMPLES}: {answer}")

    new_row = {
        "question_id": qid,
        "question": question,
        "primary_answer": row["primary_answer"],
        "references": row["references"],
        "screening_class": row["screening_class"],
        "manual_verdict": row["manual_verdict"],
        "sampled_answers": sampled_answers
    }

    results.append(new_row)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    if len(results) % 10 == 0:
        unload_model()
        print(f"Checkpoint saved: {len(results)} expansion questions.")

print("\nSampling complete!")
print("Total saved:", len(results))
print("File:", OUTPUT_FILE)
