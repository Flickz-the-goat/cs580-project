import json
import ollama
import numpy as np
import pandas as pd

INPUT_FILE = "data/processed/expansion_sampled_answers.json"
OUTPUT_FILE = "data/processed/expansion_detector_scores.csv"
THRESHOLD = 0.75

with open(INPUT_FILE, encoding="utf-8") as f:
    data = json.load(f)

results = []

for q_index, row in enumerate(data):
    samples = row["sampled_answers"]

    embeddings = ollama.embed(
        model="nomic-embed-text",
        input=samples
    )["embeddings"]

    embeddings = np.array(embeddings)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / norms
    similarity_matrix = normalized @ normalized.T

    n = len(samples)
    adjacency = [[] for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            if similarity_matrix[i, j] >= THRESHOLD:
                adjacency[i].append(j)
                adjacency[j].append(i)

    visited = set()
    clusters = []

    for i in range(n):
        if i in visited:
            continue

        stack = [i]
        cluster = []
        visited.add(i)

        while stack:
            node = stack.pop()
            cluster.append(node)

            for neighbor in adjacency[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)

        clusters.append(cluster)

    cluster_sizes = [len(c) for c in clusters]
    probabilities = np.array(cluster_sizes) / n

    entropy = -np.sum(probabilities * np.log2(probabilities))
    disagreement = 1 - max(cluster_sizes) / n

    results.append({
        "question_id": row["question_id"],
        "question": row["question"],
        "primary_answer": row["primary_answer"],
        "screening_class": row["screening_class"],
        "manual_verdict": row["manual_verdict"],
        "num_samples": n,
        "num_semantic_clusters": len(clusters),
        "cluster_sizes": str(cluster_sizes),
        "semantic_entropy_bits": float(entropy),
        "disagreement_score": float(disagreement),
        "threshold": THRESHOLD
    })

    print(f"\nQuestion {q_index+1}/{len(data)}")
    print("ID:", row["question_id"])
    print("Clusters:", len(clusters))
    print("Sizes:", cluster_sizes)
    print("Entropy:", round(entropy, 4))
    print("Disagreement:", round(disagreement, 4))

    if (q_index + 1) % 10 == 0:
        ollama.generate(
            model="nomic-embed-text",
            prompt="",
            keep_alive=0
        )

df = pd.DataFrame(results)
df.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 60)
print("EXPANSION SCORE CALCULATION COMPLETE")
print("Saved:", OUTPUT_FILE)
print("Questions:", len(df))
print("Average entropy:", round(df["semantic_entropy_bits"].mean(), 4))
print("Average disagreement:", round(df["disagreement_score"].mean(), 4))
print("=" * 60)
