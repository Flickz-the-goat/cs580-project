import pandas as pd

AUDIT_FILE = "manual_correctness_audit.csv"
SUGGESTIONS_FILE = "manual_review_suggestions.csv"
OUTPUT_FILE = "manual_correctness_audit_suggested.csv"

audit = pd.read_csv(AUDIT_FILE)
suggestions = pd.read_csv(SUGGESTIONS_FILE)

if len(audit) != len(suggestions):
    raise ValueError(f"Row mismatch: audit={len(audit)}, suggestions={len(suggestions)}")

if suggestions["row_index"].tolist() != list(range(len(audit))):
    raise ValueError("Row indices do not match the expected 0-49 sequence.")

audit["manual_correctness"] = suggestions["suggested_manual_correctness"].values
audit["review_notes"] = suggestions["suggested_review_notes"].values

audit.to_csv(OUTPUT_FILE, index=False)

print("Created:", OUTPUT_FILE)
print("Rows:", len(audit))
print("\nSuggested labels:")
print(audit["manual_correctness"].value_counts())
print("\nOriginal audit file was not modified.")