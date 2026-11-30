import json

with open("answer_stochastic.json", encoding="utf-8") as f:
    data = json.load(f)

row = data[3]

print("QUESTION:", row["question"])
print("=" * 80)

for i, answer in enumerate(row["sampled_answers"], start=1):
    print(f"{i}. {answer}")