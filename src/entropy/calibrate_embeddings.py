import json
import ollama
import numpy as np

with open("answer_stochastic.json", encoding="utf-8") as f:
    data = json.load(f)

questions_to_test = [0, 3]  # Spice Girls and ohm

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

    pairs = []

    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            pairs.append((similarity_matrix[i, j], i, j))

    pairs.sort(reverse=True)

    print("\n" + "=" * 80)
    print("QUESTION:", row["question"])
    print("=" * 80)

    for similarity, i, j in pairs[:15]:
        print(f"\nSimilarity: {similarity:.4f}")
        print(f"Answer {i+1}: {samples[i]}")
        print(f"Answer {j+1}: {samples[j]}")

