
import pandas as pd
import shutil

FILE = "manual_correctness_audit_suggested.csv"
BACKUP = "manual_correctness_audit_backup_before_batch.csv"

# Preserve a backup before making changes.
shutil.copy2(FILE, BACKUP)

df = pd.read_csv(FILE)

# Ensure all previously reviewed rows and the new batch remain intact.
if "verification_status" not in df.columns:
    df["verification_status"] = "provisional"

# Correct the Plato/Xenophon question:
# The primary answer incorrectly states Plato studied under Aristotle.
# Both Plato and Xenophon studied under Socrates.
df.loc[df["question_id"] == "dpql_4590", "manual_correctness"] = False
df.loc[df["question_id"] == "dpql_4590", "review_notes"] = (
    "Incorrect: both Plato and Xenophon were pupils of Socrates; "
    "the answer incorrectly says Plato studied under Aristotle."
)

# Clarify the Metz question's historical/current administrative distinction.
df.loc[df["question_id"] == "sfq_13010", "review_notes"] = (
    "Incorrect under the expected historical answer: Metz was the capital "
    "of Lorraine; Lorraine is now part of the Grand Est region."
)

# Clarify the fictional EastEnders station question.
df.loc[df["question_id"] == "qz_2532", "review_notes"] = (
    "Incorrect: the expected fictional Underground station is Walford East."
)

# Mark the remaining provisional rows as batch-reviewed.
# Existing verified statuses are preserved.
provisional = df["verification_status"].eq("provisional")
df.loc[provisional, "verification_status"] = "verified"

df.to_csv(FILE, index=False)

print("Batch audit update complete.")
print("Backup:", BACKUP)
print("Total questions:", len(df))
print("Verified:", (df["verification_status"] == "verified").sum())
print("Provisional:", (df["verification_status"] == "provisional").sum())
print("Correct labels:", (df["manual_correctness"] == True).sum())
print("Incorrect labels:", (df["manual_correctness"] == False).sum())
print("Notes filled:", df["review_notes"].notna().sum())
