import json
import ollama
import numpy as np
import pandas as pd

INPUT_FILE = "answer_stochastic.json"
OUTPUT_FILE = "semantic_entropy_results.csv"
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

    # Build similarity graph
    n = len(samples)
    adjacency = [[] for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            if similarity_matrix[i, j] >= THRESHOLD:
                adjacency[i].append(j)
                adjacency[j].append(i)

    # Find connected components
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

    # Empirical probabilities of clusters
    cluster_sizes = [len(cluster) for cluster in clusters]
    probabilities = np.array(cluster_sizes) / n

    # Shannon entropy across semantic clusters (bits)
    entropy = -np.sum(probabilities * np.log2(probabilities))

    results.append({
        "question_id": row.get("question_id", q_index),
        "question": row["question"],
        "num_samples": n,
        "num_semantic_clusters": len(clusters),
        "cluster_sizes": str(cluster_sizes),
        "semantic_entropy_bits": float(entropy),
        "threshold": THRESHOLD
    })

    print(f"\nQuestion {q_index + 1}/{len(data)}")
    print("Question:", row["question"])
    print("Clusters:", len(clusters))
    print("Cluster sizes:", cluster_sizes)
    print("Semantic entropy:", round(entropy, 4), "bits")

    # Unload embedding model periodically
    if (q_index + 1) % 10 == 0:
        ollama.generate(
            model="nomic-embed-text",
            prompt="",
            keep_alive=0
        )

df = pd.DataFrame(results)
df.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 60)
print("Completed!")
print("Saved:", OUTPUT_FILE)
print("Questions:", len(results))
print("Average semantic entropy:",
      round(df["semantic_entropy_bits"].mean(), 4), "bits")
print("=" * 60)