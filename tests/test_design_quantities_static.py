"""The book's list of quantities (docs/DESIGN.md "How to build a screen" › "Quantities"; #4383, owner decision
27.11.2026): each row names a role and points to its records in the style sheets, and repeats no number. A pointer to
a record that no sheet declares is a dangling page of the book; a number in the list is a second copy that drifts."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "docs" / "DESIGN.md"


def quantities_table(design: str) -> list[str]:
    """The rows of the Quantities table under "How to build a screen" (header and rule excluded); [] when absent."""
    section = re.search(r"^## How to build a screen\n(.*?)(?=^## )", design, flags=re.M | re.S)
    table = re.search(r"^### Quantities\n(.*?)(?=^#|\Z)", section.group(1), flags=re.M | re.S) if section else None
    rows = [line for line in (table.group(1).splitlines() if table else []) if line.startswith("|")]
    return rows[2:]


def quantity_faults(design: str, sheets: dict[str, str]) -> list[str]:
    rows = quantities_table(design)
    if not rows:
        return ["no Quantities table under How to build a screen"]
    declared = {sheet: set(re.findall(r"^\s*(--[\w-]+)\s*:", css, flags=re.M)) for sheet, css in sheets.items()}
    faults = []
    for row in rows:
        role, record = [cell.strip() for cell in row.strip("|").split("|")][:2]
        if re.search(r"\d", role) or re.search(r"(?<![\w-])\d", re.sub(r"`[^`]*`", "", record)):
            faults.append(f"a number in the row {role!r}: the sheet holds the value")
        owners = re.findall(r"\(`(web/[\w./-]+\.css)`\)", record)
        tokens = re.findall(r"`(--[\w-]+\*?)`", record)
        if not owners or not tokens:
            faults.append(f"the row {role!r} names no record and its sheet")
        for token in tokens:
            known = set().union(*(declared.get(owner, set()) for owner in owners))
            found = any(name.startswith(token[:-1]) for name in known) if token.endswith("*") else token in known
            if not found:
                faults.append(f"{token} in the row {role!r} is declared in none of {owners}")
    return faults


def test_the_quantities_point_to_declared_records_and_repeat_no_number():
    sheets = {f"web/{path.name}": path.read_text(encoding="utf-8") for path in (ROOT / "web").glob("*.css")}
    assert quantity_faults(DESIGN.read_text(encoding="utf-8"), sheets) == []
    # Both directions on a book written for the case: a dangling record, a repeated number, a row without a record.
    book = ("## How to build a screen\n\n### Quantities\n\n| Role | Record |\n| --- | --- |\n"
            "| Spacing | `--space-*` (`web/ui.css`) |\n| Edge depth | `--edge-length` (`web/ui.css`) |\n"
            "| Blur | `--blur-gone` (`web/ui.css`) |\n| Glass | 18px, `--glass` (`web/ui.css`) |\n| Ink | the dark one |\n\n## Next\n")
    sheet = {"web/ui.css": ":root {\n  --space-1: 4px;\n  --edge-length: 32px;\n  --glass: blur(18px);\n}\n"}
    assert quantity_faults(book, sheet) == [
        "--blur-gone in the row 'Blur' is declared in none of ['web/ui.css']",
        "a number in the row 'Glass': the sheet holds the value",
        "the row 'Ink' names no record and its sheet",
    ]
    assert quantity_faults("## Design bible\n\n## How to build a screen\n\nNo table.\n\n## Next\n", sheet) == [
        "no Quantities table under How to build a screen"]
