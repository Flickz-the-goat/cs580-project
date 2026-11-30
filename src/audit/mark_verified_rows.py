import pandas as pd

FILE = "manual_correctness_audit_suggested.csv"
df = pd.read_csv(FILE)

df["verification_status"] = "provisional"

# These five answers have been individually checked against evidence.
verified_rows = [0, 1, 9, 18, 21, 27]
df.loc[verified_rows, "verification_status"] = "verified"

df.to_csv(FILE, index=False)

print("Verification status added.")
print("Verified:", (df["verification_status"] == "verified").sum())
print("Provisional:", (df["verification_status"] == "provisional").sum())