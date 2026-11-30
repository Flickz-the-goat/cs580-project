import json

with open("evaluation_results.json", encoding="utf-8") as f:
    results = json.load(f)

print("--- MATCHED ANSWERS ---")
for r in results:
    if r["correct"]:
        print("Question:", r["question"])
        print("Prediction:", r["prediction"])
        print("Matched reference:", r["matched_reference"])
        print()

print("--- FIRST 5 UNMATCHED ---")
count = 0
for r in results:
    if not r["correct"]:
        print("Question:", r["question"])
        print("Prediction:", r["prediction"])
        print()
        count += 1
        if count == 5:
            break
