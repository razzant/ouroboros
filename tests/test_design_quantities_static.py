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
    section = re.search(r"^## How to build a screen\n(.*?)(?=^## |\Z)", design, flags=re.M | re.S)
    table = re.search(r"^### Quantities\n(.*?)(?=^#|\Z)", section.group(1), flags=re.M | re.S) if section else None
    rows = [line for line in (table.group(1).splitlines() if table else []) if line.startswith("|")]
    return rows[2:]


# A record's own names: a token (or a token family) and its sheet. Any other digit in a row, in code spans or not and
# with its sign, is a number the book repeats.
RECORD_NAMES = r"`(?:--[\w-]+\*?|web/[\w./-]+\.css)`"


def quantity_faults(design: str, sheets: dict[str, str]) -> list[str]:
    rows = quantities_table(design)
    if not rows:
        return ["no Quantities table under How to build a screen"]
    declared = {sheet: set(re.findall(r"^\s*(--[\w-]+)\s*:", re.sub(r"/\*.*?\*/", "", css, flags=re.S), flags=re.M))
                for sheet, css in sheets.items()}
    faults = []
    for row in rows:
        role, record = [cell.strip() for cell in row.strip("|").split("|")][:2]
        number = re.search(r"\d", role) or re.search(r"(?<![\w-])[-+]?\d[\w.]*", re.sub(RECORD_NAMES, "", record))
        if number:
            faults.append(f"a number in the row {role!r} ({number.group()}): the sheet holds the value")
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
    # Both directions on a book written for the case: a dangling record, a repeated number (plain or in a code span,
    # signed or not), a row without a record, a token that stands only inside a comment of its sheet.
    book = ("## How to build a screen\n\n### Quantities\n\n| Role | Record |\n| --- | --- |\n"
            "| Spacing | `--space-*` (`web/ui.css`) |\n| Edge depth | `--edge-length` (`web/ui.css`) |\n"
            "| Blur | `--blur-gone` (`web/ui.css`) |\n| Glass | 18px, `--glass` (`web/ui.css`) |\n"
            "| Radius | `12px`, `--radius-inner` (`web/ui.css`) |\n| Offset | -12px, `--space-*` (`web/ui.css`) |\n"
            "| Inset | `-12px`, `--space-*` (`web/ui.css`) |\n| Ink | the dark one |\n"
            "| Veil | `--scrim-filter` (`web/ui.css`) |\n\n## Next\n")
    sheet = {"web/ui.css": (":root {\n  --space-1: 4px;\n  --edge-length: 32px;\n  --glass: blur(18px);\n"
                            "  --radius-inner: 12px;\n/*\n  --scrim-filter: blur(4px);\n*/\n}\n")}
    assert quantity_faults(book, sheet) == [
        "--blur-gone in the row 'Blur' is declared in none of ['web/ui.css']",
        "a number in the row 'Glass' (18px): the sheet holds the value",
        "a number in the row 'Radius' (12px): the sheet holds the value",
        "a number in the row 'Offset' (-12px): the sheet holds the value",
        "a number in the row 'Inset' (-12px): the sheet holds the value",
        "the row 'Ink' names no record and its sheet",
        "--scrim-filter in the row 'Veil' is declared in none of ['web/ui.css']",
    ]
    assert quantity_faults("## Design bible\n\n## How to build a screen\n\nNo table.\n\n## Next\n", sheet) == [
        "no Quantities table under How to build a screen"]
    # The entry may be the book's last section.
    assert quantity_faults(book.split("\n## Next\n")[0] + "\n", sheet) == quantity_faults(book, sheet)
