
from pathlib import Path
from shutil import copy2
from openpyxl import load_workbook

FILE = Path("data/audit/independent_validation_completed.xlsx")
BACKUP = FILE.with_name("independent_validation_completed_backup.xlsx")

# Questions whose current labels need correction
CORRECTIONS = {
    "qz_2458": (
        "Incorrect: Glenn Close played Cruella de Vil "
        "in the 1996 live-action film."
    ),
    "odql_8598": (
        "Incorrect: Kevin Spacey played Verbal Kint, "
        "also known as Keyser Söze."
    ),
}

if not FILE.exists():
    raise FileNotFoundError(FILE)

copy2(FILE, BACKUP)

wb = load_workbook(FILE)
ws = wb.active

headers = {
    str(cell.value).strip(): cell.column
    for cell in ws[1]
    if cell.value is not None
}

required = ["question_id", "independent_verdict"]
missing = [c for c in required if c not in headers]

if missing:
    raise ValueError(f"Missing Excel columns: {missing}")

updated = []

for row in range(2, ws.max_row + 1):
    question_id = str(
        ws.cell(row, headers["question_id"]).value
    ).strip()

    if question_id not in CORRECTIONS:
        continue

    # False means the answer is NOT correct.
    ws.cell(row, headers["independent_verdict"]).value = False

    if "manual_correctness" in headers:
        ws.cell(row, headers["manual_correctness"]).value = False

    if "is_correct" in headers:
        ws.cell(row, headers["is_correct"]).value = False

    if "review_notes" in headers:
        ws.cell(row, headers["review_notes"]).value = CORRECTIONS[
            question_id
        ]

    updated.append(question_id)

if set(updated) != set(CORRECTIONS):
    raise ValueError(
        f"Expected to update {list(CORRECTIONS)}, "
        f"but updated {updated}. Check the question IDs."
    )

wb.save(FILE)

print("Audit labels corrected successfully.")
print("Updated:", updated)
print("Backup:", BACKUP)
print("Audit file:", FILE)
