import json
import ollama
import numpy as np

with open("answer_stochastic.json", encoding="utf-8") as f:
    data = json.load(f)

row = data[0]  # Manually audited Spice Girls question
samples = row["sampled_answers"]

# Manual ground truth: all 10 answers are semantically distinct
manual_clusters = list(range(len(samples)))

embeddings = ollama.embed(
    model="nomic-embed-text",
    input=samples
)["embeddings"]

embeddings = np.array(embeddings)
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
normalized = embeddings / norms
similarity_matrix = normalized @ normalized.T

thresholds = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

print("QUESTION:", row["question"])
print("=" * 70)

for threshold in thresholds:
    predicted_pairs = set()

    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            if similarity_matrix[i, j] >= threshold:
                predicted_pairs.add((i, j))

    # Manual labels say all pairs are distinct
    false_merges = len(predicted_pairs)

    print(f"\nThreshold: {threshold:.2f}")
    print(f"Predicted merged pairs: {len(predicted_pairs)}")
    print(f"False merges: {false_merges}")
    print(f"Correctly separated pairs: {45 - false_merges}")
