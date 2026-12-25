"""Bundled starter buttons exercise the same manifest catalog as user skills, and so does the look the recipe gives."""
import re
from pathlib import Path

from ouroboros.contracts.skill_manifest import parse_skill_manifest_text


def test_templates_are_instruction_contributions_that_project_to_drafts():
    from ouroboros.extension_contributions import project_contributions
    from ouroboros.extension_ui_validation import validate_contributions

    directory = Path(__file__).resolve().parents[1] / "skills" / "templates"
    manifest = parse_skill_manifest_text((directory / "SKILL.md").read_text(encoding="utf-8"))
    assert manifest.validate() == []
    assert manifest.type == "instruction"
    entries, problems = validate_contributions(manifest, skill_dir=directory)
    assert problems == []
    rows = project_contributions(directory.name, entries, "test-revision", manifest.name)
    assert [(row["label"], row["action"]["text"]) for row in rows] == [
        ("Explain simpler", "Explain your last answer more simply, with an example."),
        ("Summarize this chat", "Summarize what we decided in this chat and what is still open."),
        ("Check my text", "Check the text below for mistakes and unclear places, then show a corrected version:\n\n"),
    ]
    assert [row["order"] for row in rows] == [1, 2, 3], "the \"+\" menu keeps the manifest's order"
    for row in rows:
        assert row["key"] == f"templates:{row['id']}" and row["skill_label"] == "Templates"
        assert row["placement"] == "composer.plus"
        assert row["action"]["verb"] == "draft.insert"
        assert row["render"]["kind"] == "declarative"
        assert row["revision"] == "test-revision"


def test_the_look_recipe_is_a_skill_the_host_takes_and_its_css_names_what_the_page_has(tmp_path):
    """The four files as the recipe gives them: a mind copies them, so they may not drift from the contract or the page."""
    from ouroboros.extension_ui_validation import validate_contributions

    root = Path(__file__).resolve().parents[1]
    look = (root / "skills/templates/SKILL.md").read_text(encoding="utf-8").split("# Your own look\n")[1].split("\n# ")[0]
    names, bodies = re.findall(r"^`([\w./]+)`$", look, re.M), re.findall(r"^```\w+\n(.*?)^```$", look, re.M | re.S)
    assert names == ["SKILL.md", "plugin.py", "ui/look.js", "ui/look.css"] and len(bodies) == 4
    (tmp_path / "ui").mkdir()
    for name, body in zip(names, bodies):
        (tmp_path / name).write_text(body, encoding="utf-8")
    manifest = parse_skill_manifest_text(bodies[0])
    assert manifest.validate() == [] and list(manifest.permissions) == ["page_module"]
    entries, problems = validate_contributions(manifest, skill_dir=tmp_path)
    assert problems == [] and [entry["render"]["kind"] for entry in entries] == ["host"]
    assert entries[0]["render"]["entry"] == names[2] and "ctx.style('./look.css')" in bodies[2]
    [selector, declarations] = re.fullmatch(r"(\S+) \{(.*)\}\n", bodies[3]).groups()
    page = (root / "web/style.css").read_text(encoding="utf-8")
    rules = "".join(rule for rule in re.findall(r"[^{}]+\{[^{}]*\}", page) if selector in rule)
    tokens = re.findall(r"--[\w-]+", declarations)
    assert selector == ".chat-send-inline" and tokens == ["--tone-crimson", "--tone-crimson-hover"]
    assert all(f"background: var({token})" in rules for token in tokens), "the button is painted with these tokens"
