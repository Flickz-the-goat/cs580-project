import json
import re
import unicodedata

def normalize(text):
    text = str(text).lower().strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"\*\*", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def matches_reference(prediction, reference):
    prediction = normalize(prediction)
    reference = normalize(reference) 

    if not reference:
        return False

    return re.search(r"\b" + re.escape(reference) + r"\b", prediction) is not None

with open("answer.json", encoding="utf-8") as f:
    data = json.load(f)

results = []

for row in data:
    prediction = row["primary_answer"]
    matched_reference = next(
        (ref for ref in row["references"] if matches_reference(prediction, ref)),
        None
    )

    results.append({
        "question_id": row["question_id"],
        "question": row["question"],
        "prediction": prediction,
        "correct": matched_reference is not None,
        "matched_reference": matched_reference
    })

total = len(results)
correct_count = sum(r["correct"] for r in results)

print(f"Total questions: {total}")
print(f"Correct: {correct_count}")
print(f"Incorrect: {total - correct_count}")
print(f"Accuracy: {correct_count / total:.2%}")

with open("evaluation_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
