"""K7(d) (call-fit consensus v3): the Installed Skills list states the manifest read's syntax once.

Each entry keeps its bucket, name, purpose line and fallback; the call they complete,
``read_file(root='skill_payload', ...)``, is stated once per form. A card whose manifest is ``SKILL.md`` gives its
bucket alone (council 8.12.2026): the read's ``skill_name`` is the name on the card and its path is ``SKILL.md``, both
said in that one statement; every other address (another manifest file, a schedule source, a cut purpose) stays whole.
A card without a trigger prints no trigger line. Lossless in every mode (block C changes once): the exact call is
rebuilt from each entry and the statement.
"""
import json
import re
from types import SimpleNamespace

from ouroboros import context_sections
from ouroboros.context_sections import _MANIFEST_READ, _build_installed_skills_section
from ouroboros.memory_floor import view_tokens
from ouroboros.skill_loader import discover_skills, save_enabled, summarize_skills

_ADDRESS = re.compile(r"(Instructions: |Schedule source: |Whole text: )(bucket='[^']*', skill_name='[^']*', path='[^']*')")
_CARD, _BUCKET_ALONE = re.compile(r"- (\S+) \("), re.compile(r"(  Instructions: )(bucket='[^']*')")


def _install(drive, bucket, name, *, enabled=True, reviewed=True, description="", schedule=False, manifest_name="",
             trigger=True):
    folder = drive / "skills" / bucket / name
    folder.mkdir(parents=True)
    lines = [f"name: {manifest_name or name}", f"description: {json.dumps(description or f'Purpose of {name}.')}",
             "version: '1'", "type: instruction", *([f"when_to_use: When {name} applies."] if trigger else [])]
    if schedule:
        lines += ["permissions: [supervised_task]", "scheduled_tasks:", "  - name: weekly-check",
                  "    cron: '0 9 * * 1'", "    timezone: UTC", "    description: Check the week.",
                  "    prompt: Check the week."]
    (folder / "SKILL.md").write_text("---\n" + "\n".join(lines) + "\n---\nBody.\n", encoding="utf-8")
    (drive / "state" / "skills" / name).mkdir(parents=True)
    save_enabled(drive, name, enabled, actor="owner_ui")
    if reviewed:
        [loaded] = [skill for skill in discover_skills(drive) if skill.name == name]
        (drive / "state" / "skills" / name / "review.json").write_text(
            json.dumps({"status": "pass", "content_hash": loaded.content_hash}), encoding="utf-8")


def _drive(tmp_path, monkeypatch):
    """Several buckets, a schedule source, a long Off purpose and a long purpose no review admits (both cut, each
    naming where it is whole), one card whose manifest address is unknown (its fallback), one whose manifest is not
    SKILL.md, one whose manifest calls itself by another name than its folder, and one without a trigger."""
    long = "Guidance for judging pages by eye. " * 10 + "PURPOSE_TAIL"
    _install(tmp_path, "external", "atlas", schedule=True)
    _install(tmp_path, "clawhub", "bravo")
    _install(tmp_path, "ouroboroshub", "charlie")
    _install(tmp_path, "external", "delta-off", enabled=False, description=long)
    _install(tmp_path, "clawhub", "echo-unreviewed", reviewed=False, description=long)
    _install(tmp_path, "external", "hotel", manifest_name="Hotel Display Name")
    _install(tmp_path, "external", "india", trigger=False)
    rows = summarize_skills(tmp_path)["skills"]
    bravo = next(row for row in rows if row["name"] == "bravo")
    rows.append({**{key: value for key, value in bravo.items() if key not in ("location", "manifest_file")},
                 "name": "foxtrot", "description": "Purpose of foxtrot."})
    rows.append({**bravo, "name": "golf", "description": "Purpose of golf.", "manifest_file": "skill.json"})
    monkeypatch.setattr("ouroboros.skill_loader.summarize_skills", lambda *_: {"skills": rows})
    return rows


def _spelled(text):
    """The text with each address read back into the call it completes, by the one statement of that call (a card's
    bucket alone takes the name on its card and SKILL.md), and that statement gone."""
    assert text.count(_MANIFEST_READ) == 1
    assert "read_file(root='skill_payload', bucket=..., skill_name=..., path=...)" in _MANIFEST_READ
    assert "skill_name=<the card's name> and path='SKILL.md'" in _MANIFEST_READ
    out, card = [], ""
    for line in text.replace(_MANIFEST_READ + "\n", "").split("\n"):
        card = head.group(1) if (head := _CARD.match(line)) else card
        if alone := _BUCKET_ALONE.fullmatch(line):
            line = f"{alone.group(1)}read_file(root='skill_payload', {alone.group(2)}, skill_name={card!r}, path='SKILL.md')"
        out.append(_ADDRESS.sub(r"\1read_file(root='skill_payload', \2)", line))
    return "\n".join(out)


def test_every_address_rebuilds_the_exact_call_and_every_purpose_line_stays(tmp_path, monkeypatch):
    rows = _drive(tmp_path, monkeypatch)
    env = SimpleNamespace(drive_root=tmp_path)
    shown = _build_installed_skills_section(env)
    # The same section with every address spelled as the whole call, the way each entry read before this form.
    monkeypatch.setattr(context_sections, "_manifest", lambda row, card=False, real=context_sections._manifest: (
        f"read_file(root='skill_payload', {real(row)})" if real(row) else ""))
    spelled = _build_installed_skills_section(env)
    for new, old in ((shown.full_text, spelled.full_text), (shown.operative_view, spelled.operative_view)):
        assert "read_file(root='skill_payload', bucket=" not in new.replace(_MANIFEST_READ, "") and _spelled(new) == old
    calls = set(re.findall(r"read_file\(root='skill_payload', [^)]*\)", spelled.full_text))
    assert calls == {f"read_file(root='skill_payload', bucket={row['location']!r}, skill_name={row['name']!r}, "
                     f"path={row['manifest_file']!r})" for row in rows if row.get("location")}
    assert {row["location"] for row in rows if row.get("location")} >= {"external", "clawhub", "ouroboroshub"}
    assert re.search(r"\n- foxtrot \([^)]*\): Purpose of foxtrot\.\n  Trigger: When bravo applies\.\n"
                     r"  Instructions: source address unavailable\.\n", shown.operative_view)  # the fallback, unchanged
    assert "Schedule source: bucket='external', skill_name='atlas', path='SKILL.md'." in shown.full_text
    for form in (shown.full_text, shown.operative_view):
        # A SKILL.md card gives its bucket alone; another manifest file keeps its whole address.
        assert "\n  Trigger: When bravo applies.\n  Instructions: bucket='clawhub'\n" in form
        assert "\n  Instructions: bucket='clawhub', skill_name='golf', path='skill.json'\n" in form
        # The name on a card is the folder's, the one the read takes, whatever the manifest calls itself.
        assert "\n- hotel (" in form and "Hotel Display Name" not in form
        # A card without a trigger prints no trigger line; one with a trigger prints it.
        assert re.search(r"\n- india \([^)]*\): Purpose of india\.\n  Instructions: bucket='external'\n", form)
        assert "Not specified" not in form and "\n  Trigger: When hotel applies.\n" in form
    for form in (shown.full_text, shown.operative_view):  # host syntax first, then the untrusted metadata (pr2rev1 G23)
        assert form.index(_MANIFEST_READ) < form.index(context_sections._INSTALLED_SKILLS_HEADING[1])
    print(f"\nK7(d) measure: full {view_tokens(spelled.full_text)} -> {view_tokens(shown.full_text)}, "
          f"operative {view_tokens(spelled.operative_view)} -> {view_tokens(shown.operative_view)} est. tokens")


def test_a_form_that_names_no_address_states_no_call(tmp_path, monkeypatch):
    """Only Off skills: the shorter form lists their names and holds no address, so it carries no statement of the
    call; the full form, whose cut purpose names where it is whole, carries it once."""
    _install(tmp_path, "external", "delta-off", enabled=False, description="Guidance. " * 40 + "PURPOSE_TAIL")
    section = _build_installed_skills_section(SimpleNamespace(drive_root=tmp_path))
    assert _MANIFEST_READ not in section.operative_view and "delta-off" in section.operative_view
    assert section.full_text.count(_MANIFEST_READ) == 1 and "Whole text: bucket='external'" in section.full_text
