"""The accepted terms of owner words (docs/DESIGN.md principle 7) without a browser.

The string literals of ``web/modules/*.js`` are read the way the review's words section reads them, and the check
names every place a withdrawn phrasing (helpers, tool servers, working copies…) is shown to the
owner. An ``aliases`` array keeps old names on purpose, so Settings search still finds a page by its former name.
"""

from __future__ import annotations

import pathlib
import re

from ouroboros.review_words import Literal, has_words, source_literals

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

# The glossary (docs/DESIGN.md principle 7): an accepted term → the withdrawn phrasings that replaced it in owner
# words. Only phrasings with no other ordinary sense here; "window", "work" or "pictures" stay the reviewer's call.
GLOSSARY = {
    "subagent(s)": (r"\bhelpers?\b",),
    "MCP server(s)": (r"\btool servers?\b",),
    "worktree(s)": (r"\bworking cop(?:y|ies)\b",),
    "Pre-review": (r"\bearly look\b",),
    "Model": (r"^\s*(?:the supervisor )?thinks with\b",),
    "Max output tokens": (r"\bmaximum response\b",),
    "Workspace write": (r"^working files$",),
    "vision": (r"\bmodels? that (?:can|cannot) see\b",),
}


# Setup speaks to someone who has not met the product's terms yet: its "helpers" are the owner's own words for that sheet
# (pictures accepted 25 December 2026). Everywhere after it they are subagents.
SPOKEN = {f"web/modules/onboarding_{part}.js": {"subagent(s)"} for part in ("signin", "sheet", "summary", "wizard")}


def glossary_violations(sources=None) -> list:
    """Owner-shown literals of ``web/modules/*.js`` (or of a fixture's ``(path, text)`` rows) that use a withdrawn
    phrasing, with the term that replaces it."""
    if sources is None:
        sources = [(path.relative_to(REPO_ROOT).as_posix(), path.read_text(encoding="utf-8"))
                   for path in sorted((REPO_ROOT / "web" / "modules").glob("*.js")) if has_words(path.name)]
    found = []
    for path, text in sources:
        try:
            literals = source_literals(path, text)
        except ValueError:  # a grammar it cannot parse (a page's script in a string): its lines, comments aside
            literals = [Literal(path, "module", number, line) for number, line in enumerate(text.splitlines(), 1)
                        if not re.match(r"\s*(?://|/?\*|import\b)", line)]
        for literal in literals:
            if "aliases" in literal.place.split("."):
                continue
            for term, phrasings in GLOSSARY.items():
                if term not in SPOKEN.get(path, ()) and any(re.search(pattern, literal.text, re.IGNORECASE) for pattern in phrasings):
                    found.append((literal, term))
    return found

FIXTURE = """
export const ROWS = [
    { id: 'a', name: 'Use tool servers', meta: 'Helpers one task may run at the same time.',
      aliases: ['Hand work to helpers', 'Tool servers', 'Folder for working copies'] },
    { id: 'b', name: 'MCP servers', meta: 'Subagents one task may run at the same time.', aliases: ['Tool servers'] },
];
"""


def test_the_tree_shows_no_withdrawn_phrasing():
    found = [f"{lit.path}:{lit.line} {lit.text!r} → {term}" for lit, term in glossary_violations()]
    assert found == []


def test_a_planted_phrasing_is_found_and_an_alias_is_not():
    found = glossary_violations(sources=[("web/modules/fixture.js", FIXTURE)])
    assert sorted((lit.text, term) for lit, term in found) == [
        ("Helpers one task may run at the same time.", "subagent(s)"),
        ("Use tool servers", "MCP server(s)"),
    ]
    assert all("aliases" not in lit.place.split(".") for lit, _ in found)
    assert {lit.line for lit, _ in found} == {3}
    assert len(GLOSSARY) <= 10
