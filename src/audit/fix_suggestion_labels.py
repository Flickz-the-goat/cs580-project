import pandas as pd

FILE = "manual_correctness_audit_suggested.csv"

df = pd.read_csv(FILE)

# Fix the answer to the 42nd state question (row index 12)
df.loc[12, "manual_correctness"] = False
df.loc[12, "review_notes"] = (
    "Incorrect: the answer given was Vermont; Washington was the 42nd state."
)

df.to_csv(FILE, index=False)

print("Corrected row 12.")
print(df.loc[12, ["question", "primary_answer", "manual_correctness", "review_notes"]])