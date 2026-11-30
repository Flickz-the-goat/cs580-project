import json
import re
import string
from pathlib import Path

INPUT_FILE = Path("data/raw/expansion_primary_answers.json")
OUTPUT_FILE = Path("data/raw/expansion_initial_assessment.json")
CSV_FILE = Path("data/raw/expansion_initial_assessment.csv")


def normalize(text):
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


with open(INPUT_FILE, encoding="utf-8") as f:
    data = json.load(f)

assessed = []

for row in data:
    answer = row["primary_answer"]
    references = row["references"]

    normalized_answer = normalize(answer)
    normalized_references = {
        normalize(ref) for ref in references if ref.strip()
    }

    is_correct = normalized_answer in normalized_references

    assessed.append({
        **row,
        "initial_correctness": is_correct,
        "assessment_method": "normalized_exact_alias_match"
    })

correct = sum(r["initial_correctness"] for r in assessed)
incorrect = len(assessed) - correct

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(assessed, f, indent=2, ensure_ascii=False)

import csv

with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "question_id",
            "question",
            "primary_answer",
            "references",
            "initial_correctness"
        ]
    )
    writer.writeheader()

    for row in assessed:
        writer.writerow({
            "question_id": row["question_id"],
            "question": row["question"],
            "primary_answer": row["primary_answer"],
            "references": " | ".join(row["references"]),
            "initial_correctness": row["initial_correctness"]
        })

print("\nInitial assessment complete.")
print(f"Total questions: {len(assessed)}")
print(f"Exact-match correct: {correct}")
print(f"Exact-match incorrect: {incorrect}")
print(f"Initial correct rate: {correct / len(assessed):.2%}")
print(f"Saved JSON: {OUTPUT_FILE}")
print(f"Saved CSV: {CSV_FILE}")