import csv
import json
import random
from pathlib import Path

INPUT_FILE = Path("data/raw/expansion_initial_assessment.json")
OUTPUT_FILE = Path("data/audit/expansion_manual_audit_shortlist.csv")

SEED = 580
NUM_NEGATIVE_CANDIDATES = 100

if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"{OUTPUT_FILE} already exists. Refusing to overwrite."
    )

with open(INPUT_FILE, encoding="utf-8") as f:
    data = json.load(f)

apparent_correct = [
    row for row in data if row["initial_correctness"]
]

apparent_incorrect = [
    row for row in data if not row["initial_correctness"]
]

rng = random.Random(SEED)

negative_sample = rng.sample(
    apparent_incorrect,
    NUM_NEGATIVE_CANDIDATES
)

shortlist = apparent_correct + negative_sample
rng.shuffle(shortlist)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

fields = [
    "question_id",
    "question",
    "primary_answer",
    "references",
    "screening_class",
    "manual_verdict",
    "review_notes",
    "source_url",
    "source_evidence"
]

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for row in shortlist:
        writer.writerow({
            "question_id": row["question_id"],
            "question": row["question"],
            "primary_answer": row["primary_answer"],
            "references": " | ".join(row["references"]),
            "screening_class": (
                "exact_match"
                if row["initial_correctness"]
                else "non_match"
            ),
            "manual_verdict": "",
            "review_notes": "",
            "source_url": "",
            "source_evidence": ""
        })

print("Audit shortlist created.")
print(f"Exact-match candidates: {len(apparent_correct)}")
print(f"Sampled non-matches: {len(negative_sample)}")
print(f"Total to audit: {len(shortlist)}")
print(f"Saved to: {OUTPUT_FILE}")
print(f"Sampling seed: {SEED}")