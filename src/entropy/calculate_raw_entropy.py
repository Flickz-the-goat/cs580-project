import json
import math

INPUT_FILE = "answer_stochastic.json"

with open(INPUT_FILE, encoding="utf-8") as f:
    data = json.load(f)

entropies = []

for row in data:
    samples = row["sampled_answers"]
    counts = {}

    for answer in samples:
        answer = answer.strip()
        counts[answer] = counts.get(answer, 0) + 1

    probabilities = [count / len(samples) for count in counts.values()]

    entropy = -sum(p * math.log2(p) for p in probabilities)
    entropies.append(entropy)

print("Questions:", len(data))
print("Average raw response entropy:", round(sum(entropies) / len(entropies), 4), "bits")
print("Minimum entropy:", round(min(entropies), 4))
print("Maximum entropy:", round(max(entropies), 4))
print("\nFirst 10 questions:")
for i, row in enumerate(data[:10]):
    print(f"Q{i+1}: {entropies[i]:.4f} bits | {row['question']}")
