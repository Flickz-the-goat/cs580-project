import ollama
import numpy as np

pairs = [
    ("Ω", "The Greek letter omega."),
    ("Nadia Comăneci", "A Romanian gymnast who scored the first perfect ten: Nadia Comăneci."),
    ("The Spice Girls debuted with Wannabe.", "The Spice Girls debuted with Shake It Off.")
]

for a, b in pairs:
    embeddings = ollama.embed(
        model="nomic-embed-text",
        input=[a, b]
    )["embeddings"]

    similarity = np.dot(embeddings[0], embeddings[1]) / (
        np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
    )

    print(f"\nA: {a}")
    print(f"B: {b}")
    print(f"Cosine similarity: {similarity:.4f}")
