import pandas as pd

df = pd.read_csv("semantic_entropy_results.csv")

print("=" * 60)
print("SEMANTIC ENTROPY SUMMARY")
print("=" * 60)

print(df["semantic_entropy_bits"].describe())

print("\nLOWEST ENTROPY QUESTIONS")
print("-" * 60)

low = df.sort_values("semantic_entropy_bits").head(5)

for _, row in low.iterrows():
    print(f"\nEntropy: {row['semantic_entropy_bits']:.4f}")
    print(f"Clusters: {row['num_semantic_clusters']}")
    print(f"Question: {row['question']}")

print("\nHIGHEST ENTROPY QUESTIONS")
print("-" * 60)

high = df.sort_values("semantic_entropy_bits", ascending=False).head(5)

for _, row in high.iterrows():
    print(f"\nEntropy: {row['semantic_entropy_bits']:.4f}")
    print(f"Clusters: {row['num_semantic_clusters']}")
    print(f"Question: {row['question']}")

print("\n" + "=" * 60)