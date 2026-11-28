import ollama
from data import get_data
from generate import generate_answer, unload_model
import json

def main():
    ds = get_data()
    results = []
    print("Generating answers")

    for row in ds:
        question = row["question"]
        references = row["answer"]["aliases"]

        primary_answer = generate_answer(question)

        sampled_answers = [
            generate_answer(question)
            for _ in range(10)
        ]

        results.append({
            "question_id": row["question_id"],
            "question": question,
            "references": references,
            "primary_answer": primary_answer,
            "sampled_answers": sampled_answers
        })

        if len(results) % 20 == 0:
            unload_model()

        print(f"Completed {len(results)}/{len(ds)}")


    with open("answer.json", "w") as f:
        json.dump(results, f)







if __name__ == "__main__":
    main()
