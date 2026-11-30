import pandas as pd

FILE = "manual_correctness_audit_suggested.csv"
df = pd.read_csv(FILE)

# Row 1: Snark
df.loc[1, "manual_correctness"] = False
df.loc[1, "review_notes"] = "Incorrect: the Snark was a beaver, not a fox."

# Row 9: Rob Roy
df.loc[9, "manual_correctness"] = False
df.loc[9, "review_notes"] = "Incorrect: Rob Roy was a paddle steamer built by William Denny in 1818."

# Row 21: John Tracy
df.loc[21, "manual_correctness"] = False
df.loc[21, "review_notes"] = "Incorrect: John Tracy was named after astronaut John Glenn."

# Row 27: Treaty of Guadalupe Hidalgo
df.loc[27, "manual_correctness"] = False
df.loc[27, "review_notes"] = (
    "Incomplete and factually incorrect: Mexico ceded extensive territory; "
    "the response incorrectly attributes the territory to Spain."
)

# Row 18 remains flagged for further verification.
df.loc[18, "manual_correctness"] = False
df.loc[18, "review_notes"] = "Incorrect: the character was Reginald (Reggie) Perrin, who established the Grot shop."

df.to_csv(FILE, index=False)

# Row 0: Spice Girls debut single
df.loc[0, "manual_correctness"] = False
df.loc[0, "review_notes"] = "Incorrect: the Spice Girls' debut single was Wannabe."

print("Updated confirmed review notes.")
print("Grot question remains flagged.")