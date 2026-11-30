import json
import ollama
import numpy as np

with open("answer_stochastic.json", encoding="utf-8") as f:
    data = json.load(f)

questions_to_test = [0, 3]  # Spice Girls and ohm

thresholds = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

for question_index in questions_to_test:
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

    print("\n" + "=" * 70)
    print("QUESTION:", row["question"])
    print("=" * 70)

    for threshold in thresholds:
        clusters = []
        assigned = set()

        for i in range(len(samples)):
            if i in assigned:
                continue

            cluster = [i]
            assigned.add(i)

            for j in range(i + 1, len(samples)):
                if j not in assigned and similarity_matrix[i, j] >= threshold:
                    cluster.append(j)
                    assigned.add(j)

            clusters.append(cluster)

        print(f"\nThreshold: {threshold:.2f} | Clusters: {len(clusters)}")

        for cluster in clusters:
            print("  ", [samples[i] for i in cluster])
