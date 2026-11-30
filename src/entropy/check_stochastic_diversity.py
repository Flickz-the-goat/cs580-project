import json

with open("answer_stochastic.json", encoding="utf-8") as f:
    data = json.load(f)

total_unique = 0
identical_questions = 0

for row in data:
    samples = row["sampled_answers"]
    unique = len(set(samples))
    total_unique += unique

    if unique == 1:
        identical_questions += 1

print("Total questions:", len(data))
print("Questions with 10 identical samples:", identical_questions)
print("Average unique samples per question:", total_unique / len(data))
print("\nFirst 10 questions:")
for row in data[:10]:
    print("Question:", row["question"])
    print("Unique samples:", len(set(row["sampled_answers"])))
    print("Samples:", row["sampled_answers"])
    print()
