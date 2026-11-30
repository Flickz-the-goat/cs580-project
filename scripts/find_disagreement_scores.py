
from pathlib import Path
import pandas as pd
import json

ROOT = Path(".")
keywords = [
    "disagreement",
    "entropy",
    "cluster",
    "score",
    "evaluation",
    "result"
]

print("=" * 70)
print("SEARCHING PROJECT FILES FOR ORIGINAL DISAGREEMENT SCORES")
print("=" * 70)

# Search CSV and Excel files
for file in ROOT.rglob("*"):
    if ".venv" in str(file) or "venv" in str(file):
        continue

    if file.suffix.lower() not in [".csv", ".xlsx"]:
        continue

    try:
        if file.suffix.lower() == ".csv":
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file)

        matching_columns = [
            col for col in df.columns
            if any(word in str(col).lower() for word in keywords)
        ]

        if matching_columns:
            print("\nFILE:", file)
            print("MATCHING COLUMNS:", matching_columns)
            print("ROWS:", len(df))
            print(df[matching_columns].head(3).to_string(index=False))

    except Exception as e:
        print("Could not read:", file, "|", e)

# Search JSON files
for file in ROOT.rglob("*.json"):
    if ".venv" in str(file) or "venv" in str(file):
        continue

    try:
        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if any(word in file.name.lower() for word in keywords):
            print("\nJSON FILE:", file)
            print(str(data)[:1000])

    except Exception:
        pass

print("\nSEARCH COMPLETE")
