import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path("src/generation").resolve()))

from generate import generate_answer, unload_model

INPUT_FILE = Path("data/raw/expansion_candidates.json")
OUTPUT_FILE = Path("data/raw/expansion_primary_answers.json")

if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"{OUTPUT_FILE} already exists. Refusing to overwrite."
    )

with open(INPUT_FILE, encoding="utf-8") as f:
    candidates = json.load(f)

results = []

for i, row in enumerate(candidates):
    print(f"\nQuestion {i + 1}/{len(candidates)}")

    answer = generate_answer(row["question"], temperature=0.0)

    results.append({
        **row,
        "primary_answer": answer
    })

    if (i + 1) % 10 == 0:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        unload_model()
        print(f"Saved progress: {i + 1}/{len(candidates)}")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print("\nGeneration complete!")
print(f"Saved {len(results)} answers to {OUTPUT_FILE}")