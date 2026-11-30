import json
import os
from generate import generate_answer, unload_model

INPUT_FILE = "answer_pilot_backup.json"
OUTPUT_FILE = "answer_stochastic.json"
NUM_SAMPLES = 10
TEMPERATURE = 0.7

if os.path.exists(OUTPUT_FILE):
    raise FileExistsError(f"{OUTPUT_FILE} already exists. Not overwriting it.")

with open(INPUT_FILE, encoding="utf-8") as f:
    data = json.load(f)

results = []

for i, row in enumerate(data):
    print(f"\nQuestion {i+1}/{len(data)}")

    sampled_answers = []
    for j in range(NUM_SAMPLES):
        answer = generate_answer(
            row["question"],
            temperature=TEMPERATURE
        )
        sampled_answers.append(answer)
        print(f"Sample {j+1}/{NUM_SAMPLES} completed")

    new_row = dict(row)
    new_row["sampled_answers"] = sampled_answers
    results.append(new_row)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    if (i + 1) % 10 == 0:
        unload_model()
        print(f"Saved progress: {i+1}/{len(data)} questions")

print("\nSampling complete!")
print("Saved to", OUTPUT_FILE)
