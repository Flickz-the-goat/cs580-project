import json
import ollama
import numpy as np

with open("answer_stochastic.json", encoding="utf-8") as f:
    data = json.load(f)

# Manually assigned semantic clusters
# Spice Girls: all 10 answers are distinct
# Ohm: preliminary annotation; review the anomalous "Omicron" answer
manual_labels = {
    0: list(range(10)),
    3: [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
}

thresholds = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

for question_index, true_clusters in manual_labels.items():
    row = data[question_index]
    samples = row["sampled_answers"]

    embeddings = ollama.embed(
        model="nomic-embed-text",
        input=samples
    )["embeddings"]

    embeddings = np.array(embeddings)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / norms
    similarity_matrix = normalized @ normalized.T

    # Ground-truth pair labels
    true_pairs = set()

    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            if true_clusters[i] == true_clusters[j]:
                true_pairs.add((i, j))

    print("\n" + "=" * 70)
    print("QUESTION:", row["question"])
    print("=" * 70)

    for threshold in thresholds:
        predicted_pairs = set()

        for i in range(len(samples)):
            for j in range(i + 1, len(samples)):
                if similarity_matrix[i, j] >= threshold:
                    predicted_pairs.add((i, j))

        tp = len(predicted_pairs & true_pairs)
        fp = len(predicted_pairs - true_pairs)
        fn = len(true_pairs - predicted_pairs)

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0
        )

        print(f"\nThreshold: {threshold:.2f}")
        print(f"TP: {tp} | FP: {fp} | FN: {fn}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1:        {f1:.4f}")