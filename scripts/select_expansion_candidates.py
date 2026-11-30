import json
from pathlib import Path
from datasets import load_dataset

PILOT_FILE = Path("data/raw/answer.json")
OUTPUT_FILE = Path("data/raw/expansion_candidates.json")

NUM_CANDIDATES = 700
SEED = 580

if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"{OUTPUT_FILE} already exists. Refusing to overwrite."
    )

with open(PILOT_FILE, encoding="utf-8") as f:
    pilot = json.load(f)

existing_ids = {row["question_id"] for row in pilot}

print(f"Existing pilot questions: {len(existing_ids)}")

ds = load_dataset(
    "mandarjoshi/trivia_qa",
    "rc.nocontext",
    split="validation"
)

ds = ds.filter(lambda row: row["question_id"] not in existing_ids)
ds = ds.shuffle(seed=SEED).select(range(NUM_CANDIDATES))

candidates = []

for row in ds:
    candidates.append({
    "question_id": row["question_id"],
    "question": row["question"],
    "references": row["answer"]["aliases"],
    "primary_reference": row["answer"]["value"],
})

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(candidates, f, indent=2, ensure_ascii=False)

print(f"Saved {len(candidates)} candidates to {OUTPUT_FILE}")
print("Pilot question IDs excluded.")
print("Selection seed:", SEED)