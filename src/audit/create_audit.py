import json
import csv

with open("answer.json", encoding="utf-8") as f:
    data = json.load(f)

with open("evaluation_results.json", encoding="utf-8") as f:
    evaluated = json.load(f)

with open("answer_audit.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Question ID",
        "Question",
        "Primary Answer",
        "Reference Answers",
        "Current Match",
        "Manual Correctness"
    ])

    for row, ev in zip(data, evaluated):
        writer.writerow([
            row["question_id"],
            row["question"],
            row["primary_answer"],
            " | ".join(row["references"]),
            ev["matched_reference"] if ev["correct"] else "",
            ""
        ])

print("Created answer_audit.csv with", len(data), "questions.")
