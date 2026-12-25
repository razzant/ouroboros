"""The checklist layer is the ONE external switch of governance delivery.

For the `core` layer (the subject is not the Ouroboros body) the final
reviewer prompt of every triad delivery — api packet, agent session and
native retrieving episode — carries no BIBLE, no standing-disclosure archive,
no handbook/architecture book material and no body-only rules, and it carries
the subject's own document navigation plus its required-source manifest. For
the `body` layer every delivery is byte-identical to the default (today's)
behaviour. The governance root is always the installed system repository;
the subject root is the reviewed repository.
"""

from __future__ import annotations

import pathlib
from types import SimpleNamespace

import pytest

from ouroboros.review_records import ReviewSlot
from ouroboros.tools import review
from ouroboros.tools.governance_context import (
    NOT_APPLICABLE_DISPOSITION,
    SHARED_CHECKLIST_SECTION,
    governance_context,
)
from ouroboros.tools.review_helpers import (
    REVIEW_PREAMBLE,
    REVIEW_PREAMBLE_CORE,
    REPO_ANTI_PATTERN_LOCK_GUARD,
    load_checklist_layers,
)
from ouroboros.triad_review import REVIEW_JSON_ARRAY_CONTRACT
from ouroboros.tools.review_multi_model import TRIAD_USER_TURN, triad_api_messages
from ouroboros.tools.review_subject import build_triad_session_task

# Body-only material a core-layer prompt must never carry. Each marker is a
# sentence written ONLY into the fake governance root below, or the name of a
# document that belongs to the body.
BIBLE_TEXT = "P1 Continuity governs the reviewer."
ARCHIVE_TEXT = "A standing disclosure of the body."
RELEASE_SYNC_TEXT = "Keep the release-sync carriers byte-identical."
HERMETIC_TEXT = "Run the hermetic pytest lane before tagging."
ARCH_TEXT = "The loop lives in ouroboros/loop.py."
BODY_ITEM = "bible_compliance"
SUBJECT_README = "This project ships a CLI; see docs/GUIDE.md for its promises."
SUBJECT_GUIDE = "The subject's own guide: exit codes are documented here."
TOUCHED = ["src/cli.py"]


@pytest.fixture()
def governance_root(tmp_path: pathlib.Path) -> pathlib.Path:
    root = tmp_path / "system_repo"
    (root / "docs" / "development").mkdir(parents=True)
    (root / "docs" / "architecture").mkdir(parents=True)
    (root / "BIBLE.md").write_text(f"# Constitution\n\n{BIBLE_TEXT}\n", encoding="utf-8", newline="\n")
    (root / "docs" / "CHECKLISTS_ARCHIVE.md").write_text(
        f"# Archive\n\n{ARCHIVE_TEXT}\n", encoding="utf-8", newline="\n")
    (root / "docs" / "CHECKLISTS.md").write_text(
        "# Checklists\n\n## Change Review Checklist\n\n| 1 | secrets_check | x | critical |\n\n---\n\n"
        f"## Ouroboros Body Layer\n\n| 10 | {BODY_ITEM} | x | critical |\n\n"
        f"## {SHARED_CHECKLIST_SECTION}\n\nThe reviewed tree's copy of the shared rule.\n",
        encoding="utf-8", newline="\n")
    (root / "docs" / "DESIGN.md").write_text("# Design\n\nThe design system.\n", encoding="utf-8", newline="\n")
    (root / "docs" / "development" / "05-review-and-commit-protocol.md").write_text(
        f"# Protocol\n\nIntro.\n\n## Release\n\n{RELEASE_SYNC_TEXT} {HERMETIC_TEXT} Touches src/cli.py.\n",
        encoding="utf-8", newline="\n")
    (root / "docs" / "DEVELOPMENT.md").write_text(
        "# Development\n\nThe handbook.\n\n## Chapters\n\n"
        "- [05-review-and-commit-protocol.md](development/05-review-and-commit-protocol.md)\n",
        encoding="utf-8", newline="\n")
    (root / "docs" / "architecture" / "01-core.md").write_text(
        f"# 01-core.md\n\nIntro.\n\n## Core loop\n\n{ARCH_TEXT} Also src/cli.py.\n",
        encoding="utf-8", newline="\n")
    (root / "docs" / "ARCHITECTURE.md").write_text(
        "# Architecture\n\nThe map.\n\n## Chapters\n\n- [01-core.md](architecture/01-core.md)\n",
        encoding="utf-8", newline="\n")
    return root


@pytest.fixture()
def subject_root(tmp_path: pathlib.Path) -> pathlib.Path:
    root = tmp_path / "subject_repo"
    (root / "docs").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "README.md").write_text(f"# Subject\n\n{SUBJECT_README}\n", encoding="utf-8", newline="\n")
    (root / "docs" / "GUIDE.md").write_text(f"# Guide\n\n## Exit codes\n\n{SUBJECT_GUIDE}\n",
                                           encoding="utf-8", newline="\n")
    (root / "src" / "cli.py").write_text("def main():\n    return 0\n", encoding="utf-8")
    return root


def _ctx(governance_root: pathlib.Path):
    return type("_Ctx", (), {"repo_dir": str(governance_root)})()


def _system_text(messages: list) -> str:
    content = messages[0]["content"]
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content)


def _packet_prompt(governance_root, *, layer: str, subject_root=None, explicit: bool = True) -> str:
    """The api packet exactly as `_prepare_unified_review` assembles it: the
    stable template over the layered checklist and the shared governance
    builder, the governance tail opening the dynamic half, then the
    constitutional head `triad_api_messages` prepends for a body row."""
    layer_kwargs = {"layer": layer, "subject_root": subject_root} if explicit else {}
    checklist = load_checklist_layers(layer, governance_root / "docs" / "CHECKLISTS.md")
    governance = review._triad_governance_context(
        _ctx(governance_root), list(TOUCHED), checklist, ["openai/packet"],
        [ReviewSlot(slot_id="triad_slot_1", model="openai/packet")], **layer_kwargs)
    stable = review._REVIEW_PROMPT_TEMPLATE_STABLE.format(
        preamble=REVIEW_PREAMBLE_CORE if layer == "core" else REVIEW_PREAMBLE,
        json_contract=REVIEW_JSON_ARRAY_CONTRACT,
        anti_pattern_lock_guard=REPO_ANTI_PATTERN_LOCK_GUARD,
        checklist_section=checklist,
    ) + (f"\n{governance.stable_inline}\n" if governance.stable_inline.strip() else "")
    tail = "\n\n".join(part for part in (governance.selected_inline, governance.navigation) if part.strip())
    dynamic = (f"{tail}\n\n" if tail else "") + review._REVIEW_PROMPT_TEMPLATE_DYNAMIC.format(
        goal_section="## Goal\n\ngoal", scope_section="## Scope\n\nscope",
        current_files_section="(files)", rebuttal_section="", review_history_section="",
        diff_text="(diff)", changed_files="src/cli.py", task_evidence_section="")
    prompt = stable + "\n" + dynamic
    messages, _bible = triad_api_messages(prompt, len(stable) + 1, TRIAD_USER_TURN,
                                          **({"layer": layer} if explicit else {}))
    return _system_text(messages)


def _session_prompt(governance_root, *, layer: str, subject_root=None, explicit: bool = True) -> str:
    """A hosted session's Part 1: the governance tiers as `build_retrieving_brief` asks for them, no touched path."""
    layer_kwargs = {"layer": layer, "subject_root": subject_root} if explicit else {}
    checklist = load_checklist_layers(layer, governance_root / "docs" / "CHECKLISTS.md")
    return build_triad_session_task(
        goal_section="## Goal\n\ngoal", scope_section="## Scope\n\nscope", checklist_section=checklist,
        rebuttal_section="", review_history_section="", subject_section="(subject)",
        governance=governance_context(governance_root, surface="triad", delivery="retrieving",
                                      checklist_section_text=checklist, **layer_kwargs),
        **({"layer": layer} if explicit else {}))


def _native_prompt(governance_root, *, layer: str, subject_root=None, explicit: bool = True) -> str:
    """A native retrieving episode: the shared governance builder in retrieving
    delivery, handed to the session-task builder as `build_retrieving_brief` does."""
    layer_kwargs = {"layer": layer, "subject_root": subject_root} if explicit else {}
    checklist = load_checklist_layers(layer, governance_root / "docs" / "CHECKLISTS.md")
    governance = review._triad_governance_context(
        _ctx(governance_root), list(TOUCHED), checklist, ["openai/native"],
        [ReviewSlot(slot_id="triad_1", model="openai/native")], delivery="retrieving", **layer_kwargs)
    return build_triad_session_task(
        goal_section="## Goal\n\ngoal", scope_section="## Scope\n\nscope",
        checklist_section=checklist, rebuttal_section="", review_history_section="",
        subject_section="(subject)", governance=governance, **({"layer": layer} if explicit else {}))


DELIVERIES = {"packet": _packet_prompt, "session": _session_prompt, "native": _native_prompt}


def test_a_packet_is_the_same_bytes_wherever_its_governance_root_lies(governance_root, tmp_path, _wide_window):
    """A tool-less seat opens no path: its DESIGN map names the document inside the repository, as its other
    addresses do. So two checkouts of one body at different path lengths send the same packet, and a delivery
    measured on one cannot turn red on a deeper one; a seat that reads with its own tools still gets the exact
    file of its own root."""
    import shutil

    deeper = tmp_path / "a_deeper_checkout" / "of_the_same_body" / "system_repo"  # short enough for any system's paths
    shutil.copytree(governance_root, deeper)
    assert len(str(deeper)) - len(str(governance_root)) > 30
    near, far = (_packet_prompt(root, layer="body") for root in (governance_root, deeper))
    assert near == far and "Source: docs/DESIGN.md." in near
    assert str(governance_root) not in near and str(deeper) not in far
    for root in (governance_root, deeper):
        assert f"Source: {root / 'docs' / 'DESIGN.md'}." in _native_prompt(root, layer="body")


def test_the_packets_own_room_settles_what_the_inline_share_selected(governance_root):
    """The inline share is a first selection; the packet's physical room has the last word, in the share's order
    (razzant/ouroboros#4419). Where the packet fits, the matched units the share left out are carried while it
    still holds them, nothing already in it displaced; where it does not fit, the share's units are taken out and
    return in that order while it holds them, so a larger unit never costs the review; a packet with no room
    carries nothing more, and one that cannot fit bare is the irreducible packet a refusal names."""
    from ouroboros.tools.governance_context import governance_context, settled_by_fit
    from ouroboros.utils import estimate_tokens

    def governed(window):
        return governance_context(governance_root, surface="triad", touched_paths=TOUCHED,
                                  usable_window_tokens=window, delivery="packet")

    def size(governance):
        return estimate_tokens("\n\n".join((governance.stable_inline, governance.selected_inline, governance.navigation)))

    def state(governance):
        return {row["path"]: (row["disposition"], row["reason"]) for row in governance.manifest}

    protocol, section = "docs/development/05-review-and-commit-protocol.md", "docs/architecture/01-core.md#Core loop"
    for path, words in ((protocol, "A further step of the protocol. "), (section.split("#")[0], "A further fact of the loop. ")):
        with (governance_root / path).open("a", encoding="utf-8") as stream:  # units larger than a line that names them
            stream.write("\n" + words * (60 if path == protocol else 30) + "\n")
    roomy, bare = governed(1_000_000), governed(0)
    assert [path for path, _cost in roomy.share_admitted] == [protocol, section] and not roomy.left_out
    assert [path for path, _cost in bare.left_out] == [protocol, section] and not bare.share_admitted
    assert RELEASE_SYNC_TEXT in roomy.selected_inline and ARCH_TEXT in roomy.selected_inline and not bare.selected_inline
    # The packet's own measure of each selection (a carried unit also leaves the line that named it as left out, so
    # a sum of standalone prices is not it): the protocol alone, the section alone, both.
    one, two, whole = (size(bare.resettle(dict.fromkeys(paths, True))) for paths in ((protocol,), (section,), (protocol, section)))
    assert size(bare) < two < one < whole, (size(bare), two, one, whole)
    # It fits and has room for both: carried, the same units a roomy share selects, and the manifest says how.
    both = settled_by_fit(bare, size(bare), whole, size)
    assert both.selected_inline == roomy.selected_inline and both.stable_inline == bare.stable_inline
    assert all(state(both)[path][0] == "inline" and "carried beyond the inline share" in state(both)[path][1]
               for path in (protocol, section))
    assert "inline share exhausted" in state(bare)[protocol][1] and state(bare)[protocol][0] == "navigation"
    # Room for the first in the share's order only: that one, not a later one that would also fit alone.
    first = settled_by_fit(bare, size(bare), whole - 1, size)
    assert RELEASE_SYNC_TEXT in first.selected_inline and ARCH_TEXT not in first.selected_inline
    # Room for the smaller, later one only: the larger is passed over, the smaller rides.
    later = settled_by_fit(bare, size(bare), one - 1, size)
    assert ARCH_TEXT in later.selected_inline and RELEASE_SYNC_TEXT not in later.selected_inline
    # Not even the smaller one fits: the same context.
    assert settled_by_fit(bare, size(bare), two - 1, size) is bare
    # It does not fit with what the share selected: the units give way in order instead of the review.
    tight = settled_by_fit(roomy, size(roomy), whole - 1, size)
    assert tight.selected_inline == first.selected_inline and size(tight) <= whole - 1
    assert state(tight)[section][0] == "navigation" and "left out" in state(tight)[section][1]
    # The share's own unit returns before one it had refused, though that one was considered first: a share that
    # holds the smaller section and not the protocol, in a rendering one token past a room for either of them alone.
    mid = next(g for g in map(governed, range(0, 400_000, 250)) if [path for path, _cost in g.share_admitted] == [section])
    assert [path for path, _cost in mid.left_out] == [protocol]
    own = settled_by_fit(mid, one + 1, one, size)
    assert ARCH_TEXT in own.selected_inline and RELEASE_SYNC_TEXT not in own.selected_inline
    # A packet's seat is told on its own wire which matched addresses it was not given, and only then.
    from ouroboros.tools.governance_context import PACKET_LEFT_OUT, RETRIEVING_DELIVERY

    assert f"{PACKET_LEFT_OUT}: `{section}`." in tight.navigation and PACKET_LEFT_OUT not in both.navigation
    assert f"`{protocol}`; `{section}`" in bare.navigation and PACKET_LEFT_OUT not in governance_context(
        governance_root, surface="triad", touched_paths=TOUCHED, usable_window_tokens=0,
        delivery=RETRIEVING_DELIVERY).navigation  # a retrieving seat opens them itself
    # Not even bare: nothing of the share's is left in what the refusal measures.
    irreducible = settled_by_fit(roomy, size(roomy), size(bare) - 1, size)
    assert not irreducible.selected_inline and size(irreducible) == size(bare) and not irreducible.share_admitted
    # A layer with nothing to settle is returned as it is.
    core = governance_context(governance_root, surface="triad", touched_paths=TOUCHED, layer="core")
    assert settled_by_fit(core, 10, 5, size) is core


PROTOCOL_CHAPTER, CORE_CHAPTER = "docs/development/05-review-and-commit-protocol.md", "docs/architecture/01-core.md"
CORE_SECTION = f"{CORE_CHAPTER}#Core loop"


def _grown_books(governance_root, tmp_path):
    """The fixture books with units larger than a line naming them, and a candidate checkout holding the same text."""
    import shutil

    for path, words in ((PROTOCOL_CHAPTER, "A further step of the protocol. " * 60),
                        (CORE_CHAPTER, "A further fact of the loop. " * 30)):
        with (governance_root / path).open("a", encoding="utf-8", newline="\n") as stream:
            stream.write("\n" + words + "\n")
    shutil.copytree(governance_root, tmp_path / "candidate")
    return tmp_path / "candidate"


def _packet_governance(governance_root, candidate, pack):
    """The packet's selection as its builders ask for it: the pack's own word on what it carries, read from the
    candidate's files with the pack's arguments (``review_admission.pack_carries``)."""
    from ouroboros.tools.review_admission import pack_carries

    def governed(window, touched=(*TOUCHED, PROTOCOL_CHAPTER)):
        return governance_context(governance_root, surface="triad", touched_paths=list(touched),
                                  usable_window_tokens=window, delivery="packet",
                                  full_files=pack_carries(candidate, list(touched), pack))
    return governed


def _named(governance):
    from ouroboros.tools.governance_context import PACKET_LEFT_OUT

    told = [line for line in governance.navigation.splitlines() if line.startswith(PACKET_LEFT_OUT)]
    return told[0].split(". Their text", 1)[0] if told else ""


def _packet_size(governance):
    from ouroboros.utils import estimate_tokens

    return estimate_tokens("\n\n".join((governance.stable_inline, governance.selected_inline, governance.navigation)))


def test_a_unit_rides_its_documents_file_only_while_the_packet_carries_the_installed_text(governance_root, tmp_path):
    """A matched unit the share refuses rides in its document's full file only where the packet's own touched-file
    pack carries that file whole with the installed text: the touched name is no such fact. A candidate that rewrote
    the rule, a file the pack withholds or lacks, and a packet that dropped its files (``without_full_files``, the fit
    ladder's fit note) leave the unit out like any other, returned where the packet holds it, the share's own first,
    and named where it does not (#4922). A section rides with its chapter's file by the same fact."""
    from ouroboros.tools.governance_context import settled_by_fit

    candidate = _grown_books(governance_root, tmp_path)
    pack = {"represent_binary": False, "m0_tree": "", "staged_tree": "", "exclude_paths": set()}
    governed, size = _packet_governance(governance_root, candidate, pack), _packet_size
    protocol, section = PROTOCOL_CHAPTER, CORE_SECTION

    def out(governance):
        return [path for path, _cost in governance.left_out]

    bare, roomy = governed(0), governed(1_000_000)
    assert out(bare) == [section] and f"`{protocol}`" not in _named(bare)  # its file holds the installed text
    assert governed(0, TOUCHED).without_full_files is None  # no unit rides a file: nothing to drop
    loose = bare.without_full_files()
    assert loose.without_full_files is None and loose.selected_inline == bare.selected_inline == ""
    assert out(loose) == [protocol, section] and _named(loose).endswith(f"`{protocol}`; `{section}`")
    # The packet fits at once: without full files the protocol is carried where the packet holds it, the first unit
    # considered; with them its file carries it, so the room goes to the section instead.
    room = size(loose.resettle({protocol: True}))
    carried, kept = settled_by_fit(loose, size(loose), room, size), settled_by_fit(bare, size(bare), room, size)
    assert RELEASE_SYNC_TEXT in carried.selected_inline and _named(carried).endswith(f"`{section}`")
    assert RELEASE_SYNC_TEXT not in kept.selected_inline and ARCH_TEXT in kept.selected_inline and not _named(kept)
    # No rendering holds both units the share selected: the touched protocol, the share's first, returns first...
    tight = roomy.without_full_files()
    assert [path for path, _cost in tight.share_admitted] == [protocol, section]
    one = size(tight.resettle({section: False}))
    first = settled_by_fit(tight, size(tight), one, size)
    assert RELEASE_SYNC_TEXT in first.selected_inline and ARCH_TEXT not in first.selected_inline
    assert _named(first).endswith(f"`{section}`") and size(first) == one
    # ...and where neither fits beside the packet, both are named, none silently gone.
    neither = settled_by_fit(tight, size(tight), size(tight.resettle({protocol: False, section: False})), size)
    assert not neither.selected_inline and _named(neither).endswith(f"`{protocol}`; `{section}`")
    # The candidate's file is not the installed rule: a rewritten protocol, a file the pack withholds, a file the
    # candidate lacks, a rewritten protocol whose installed entry another touched file quotes word for word (the pack
    # holds that text, but not as the protocol's own entry). Each leaves the installed text out like any other unit,
    # carried where the packet holds it. The files section is the builder's own pack, joined from the entries read.
    from ouroboros.tools.review_admission import pack_carries
    from ouroboros.tools.review_file_pack import build_touched_file_pack
    from ouroboros.tools.review_prompt_text import format_prompt_code_block

    installed, touched = (governance_root / protocol).read_text(encoding="utf-8"), [*TOUCHED, protocol]
    quoted = f"### {protocol}\n{format_prompt_code_block(installed, 'md')}\n"
    for state in ("rewritten", "withheld", "missing", "elsewhere"):
        (candidate / protocol).write_text(installed + "A proposed step.\n" * (state in ("rewritten", "elsewhere")),
                                          encoding="utf-8", newline="\n")
        pack["exclude_paths"] = {protocol} if state == "withheld" else set()
        if state == "missing":
            (candidate / protocol).unlink()
        if state == "elsewhere":
            (candidate / "src").mkdir()
            (candidate / TOUCHED[0]).write_text(f"QUOTED = {quoted!r}\n'''\n{quoted}'''\n", encoding="utf-8", newline="\n")
        unlike = governed(0)
        assert out(unlike) == [protocol, section] and unlike.without_full_files is None, state
        assert _named(unlike).endswith(f"`{protocol}`; `{section}`"), state
        assert RELEASE_SYNC_TEXT in settled_by_fit(unlike, size(unlike), room, size).selected_inline, state
        sent = pack_carries(candidate, touched, pack).section()
        assert sent == build_touched_file_pack(candidate, touched, **pack) and (quoted in sent[0]) == (state == "elsewhere")
    (candidate / protocol).write_text(installed, encoding="utf-8", newline="\n")
    (candidate / TOUCHED[0]).unlink()
    pack["exclude_paths"] = set()
    # A section of a touched chapter rides with that chapter's file while it holds the installed text, and only then.
    chapter = (*TOUCHED, protocol, CORE_CHAPTER)
    assert out(governed(0, chapter)) == [] and not _named(governed(0, chapter))
    assert [path for path, _cost in governed(0, chapter).without_full_files().left_out] == [protocol, section]
    (candidate / CORE_CHAPTER).write_text((governance_root / CORE_CHAPTER).read_text(encoding="utf-8") + "Proposed.\n",
                                          encoding="utf-8", newline="\n")
    assert out(governed(0, chapter)) == [section] and _named(governed(0, chapter)).endswith(f"`{section}`")


def test_a_selection_without_the_files_is_handed_the_fallback_already_built(governance_root, tmp_path):
    """The ladder re-enters its fallback with the full files, so the selection without them is handed the one the
    packet's first selection already built (the same object, its books not read again), and that fallback keeps the
    unit its file carries. A settled selection has none, as before."""
    candidate = _grown_books(governance_root, tmp_path)
    for root in (governance_root, candidate):  # a chapter opening the navigation already carries names a touched file
        (root / CORE_CHAPTER).write_text(
            f"# 01-core.md\n\nThe entry point is src/cli.py.\n\n## Core loop\n\n{ARCH_TEXT} Also src/cli.py.\n",
            encoding="utf-8", newline="\n")
    pack = {"represent_binary": False, "m0_tree": "", "staged_tree": "", "exclude_paths": set()}
    first = _packet_governance(governance_root, candidate, pack)(0)
    loose = first.without_full_files()
    assert first.fallback is not None and loose.fallback is first.fallback and first.fallback.fallback is None
    assert first.fallback.without_full_files is not None
    assert PROTOCOL_CHAPTER not in [path for path, _cost in first.fallback.left_out]
    assert PROTOCOL_CHAPTER in [path for path, _cost in loose.left_out]
    assert first.resettle({PROTOCOL_CHAPTER: True}).fallback is None


@pytest.mark.parametrize("layer", ["body", "core"])
@pytest.mark.parametrize("delivery", sorted(DELIVERIES))
def test_countercheck_reaches_each_layer_and_delivery_once(delivery, layer, governance_root, subject_root):
    prompt = DELIVERIES[delivery](governance_root, layer=layer, subject_root=subject_root)

    assert prompt.count(REPO_ANTI_PATTERN_LOCK_GUARD.strip()) == 1
    assert "deliberate SECOND pass" not in prompt


@pytest.fixture(autouse=True)
def _wide_window(monkeypatch):
    monkeypatch.setattr(review, "reviewer_context_window", lambda *_a, **_k: 200_000)


@pytest.mark.parametrize("delivery", sorted(DELIVERIES))
def test_core_layer_prompt_carries_no_body_governance_in_any_delivery(delivery, governance_root, subject_root):
    prompt = DELIVERIES[delivery](governance_root, layer="core", subject_root=subject_root)

    for marker in (BIBLE_TEXT, ARCHIVE_TEXT, RELEASE_SYNC_TEXT, HERMETIC_TEXT, ARCH_TEXT, BODY_ITEM,
                   "BIBLE", "CHECKLISTS_ARCHIVE", "DEVELOPMENT.md", "ARCHITECTURE.md", "DESIGN.md",
                   "Constitution", SHARED_CHECKLIST_SECTION):
        assert marker not in prompt, (delivery, marker)
    assert REVIEW_PREAMBLE_CORE.strip() in prompt
    assert REVIEW_PREAMBLE.strip() not in prompt
    assert "## Change Review Checklist" in prompt
    assert "## Ouroboros Body Layer" not in prompt


@pytest.mark.parametrize("delivery", sorted(DELIVERIES))
def test_core_layer_prompt_carries_the_subject_documents_and_source_manifest(delivery, governance_root, subject_root):
    prompt = DELIVERIES[delivery](governance_root, layer="core", subject_root=subject_root)

    assert "## Governance navigation (core layer)" in prompt
    assert "### Subject documents" in prompt
    assert "README.md (navigation map)" in prompt and "docs/GUIDE.md (navigation map)" in prompt
    assert "Exit codes — lines 3-5" in prompt, "the subject's own heading map is the navigation"
    assert SUBJECT_GUIDE not in prompt, "a map, never the subject's text"
    assert "REQUIRED SOURCES" in prompt
    assert "not the Ouroboros body" in prompt
    if delivery == "packet":
        assert "were NOT delivered" in prompt
    else:
        assert "read any range you need with your own tools" in prompt


@pytest.mark.parametrize("delivery", sorted(DELIVERIES))
def test_body_layer_is_byte_identical_to_the_default_delivery(delivery, governance_root):
    explicit = DELIVERIES[delivery](governance_root, layer="body")
    default = DELIVERIES[delivery](governance_root, layer="body", explicit=False)

    assert explicit == default
    for marker in (BODY_ITEM, "## Ouroboros Body Layer", "05-review-and-commit-protocol.md",
                   SHARED_CHECKLIST_SECTION):
        assert marker in explicit, (delivery, marker)
    if delivery != "session":
        # Sized deliveries inline the tier-2 chapter naming the touched file;
        # the bare session fallback (no usable window) names it in navigation.
        assert RELEASE_SYNC_TEXT in explicit and HERMETIC_TEXT in explicit
    if delivery == "packet":
        # BIBLE rides the constitutional head (the install's own BIBLE.md, or
        # the loud "could not be loaded" line), never the governance root's copy.
        assert "BIBLE.md" in explicit and "## REVIEW INSTRUCTIONS" in explicit
    else:
        assert BIBLE_TEXT in explicit
    assert REVIEW_PREAMBLE.strip() in explicit
    assert REVIEW_PREAMBLE_CORE.strip() not in explicit


def test_core_layer_manifest_names_what_was_withheld(governance_root, subject_root):
    context = governance_context(
        governance_root, surface="triad", touched_paths=TOUCHED, usable_window_tokens=200_000,
        delivery="retrieving", checklist_section_text="## Change Review Checklist\n\n| 1 | x |",
        layer="core", subject_root=subject_root)

    assert context.layer == "core"
    by_path = {row["path"]: row for row in context.manifest}
    for path in ("BIBLE.md", "docs/CHECKLISTS_ARCHIVE.md", "docs/DEVELOPMENT.md", "docs/DESIGN.md",
                 "docs/ARCHITECTURE.md", f"docs/CHECKLISTS.md#{SHARED_CHECKLIST_SECTION}"):
        assert by_path[path]["disposition"] == NOT_APPLICABLE_DISPOSITION, path
    assert by_path["docs/CHECKLISTS.md"]["disposition"] == "inline"
    assert by_path["subject:README.md"]["disposition"] == "navigation"
    assert by_path["subject:docs/GUIDE.md"]["tier"] == 3
    assert context.stable_inline == "" and context.selected_inline == ""
    assert len({row["path"] for row in context.manifest}) == len(context.manifest)


def test_core_layer_without_a_subject_root_discloses_the_gap(governance_root):
    context = governance_context(
        governance_root, surface="triad", touched_paths=TOUCHED, delivery="packet",
        checklist_section_text="## Change Review Checklist\n\n| 1 | x |", layer="core")

    assert "No subject root was supplied" in context.navigation
    assert "REQUIRED SOURCES" in context.navigation
    assert not any(row["path"].startswith("subject:") for row in context.manifest)


def test_an_unknown_layer_is_refused(governance_root):
    with pytest.raises(ValueError, match="layer"):
        governance_context(governance_root, surface="triad", layer="plan")


# --- the skill layer (owner 21.10 1A/F1) --------------------------------------------------------

SKILL_RULE_TEXT = {
    "docs/architecture/10-key-invariants.md": "Key invariant: skill gates do not collapse.",
    "docs/architecture/12-host-service-companions-and-chat-ids.md": "Companion processes are declared.",
    "docs/architecture/13-external-skills-layer.md": "The external skills layer binds the payload.",
    "docs/development/03-module-size-and-complexity.md": "Modules target roughly 1000 lines.",
}
PLACES_CHAPTER, CALLS_CHAPTER = "docs/architecture/12-places-links-and-meetings.md", "docs/architecture/13-live-calls-and-built-in-skills.md"
KIND_RULE_TEXT = {PLACES_CHAPTER: "A Silent place holds my words.", CALLS_CHAPTER: "`skills/phone_bridge/` has a voice."}
PLUGIN_API_TEXT = "class PluginAPI:\n    def register_tool(self): ...\n"
UI_VALIDATION_TEXT = "WIDGET_START_MODES = ('auto', 'manual', 'retain')\n"
CREATING_SKILLS_TEXT = "# Creating skills\n\nIntro.\n\n## Manifest schema\n\nFields.\n\n## Lifecycle\n\nSteps.\n"


@pytest.fixture()
def skill_governance_root(governance_root: pathlib.Path) -> pathlib.Path:
    root = governance_root
    for rel, text in {**SKILL_RULE_TEXT, **KIND_RULE_TEXT}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {rel.rsplit('/', 1)[-1]}\n\n{text}\n", encoding="utf-8", newline="\n")
    (root / "ouroboros" / "contracts").mkdir(parents=True)
    (root / "ouroboros" / "contracts" / "plugin_api.py").write_text(PLUGIN_API_TEXT, encoding="utf-8")
    (root / "ouroboros" / "extension_ui_validation.py").write_text(UI_VALIDATION_TEXT, encoding="utf-8")
    (root / "docs" / "CREATING_SKILLS.md").write_text(CREATING_SKILLS_TEXT, encoding="utf-8", newline="\n")
    (root / "docs" / "ARCHITECTURE.md").write_text(
        "# Architecture\n\nThe map.\n\n## Chapters\n\n- [01-core.md](architecture/01-core.md)\n"
        "- [10-key-invariants.md](architecture/10-key-invariants.md)\n"
        + "".join(f"- [{pathlib.PurePosixPath(rel).name}]({rel.removeprefix('docs/')})\n" for rel in KIND_RULE_TEXT), encoding="utf-8", newline="\n")
    return root


SKILL_SECTION = "## Skill Review Checklist\n\n| 1 | manifest_schema | x | critical |"


def _skill_context(root, *, delivery, facts):
    return governance_context(root, surface="skill", delivery=delivery, checklist_section_text=SKILL_SECTION,
                              layer="skill", manifest_facts=facts)


@pytest.mark.parametrize("delivery", ["packet", "retrieving"])
def test_the_skill_layer_tiers_the_rules_and_names_what_each_delivery_did_not_receive(skill_governance_root, delivery):
    context = _skill_context(skill_governance_root, delivery=delivery, facts={"type": "script", "declares": set()})
    by_path = {row["path"]: row for row in context.manifest}

    assert context.layer == "skill"
    assert by_path["docs/CHECKLISTS.md"]["disposition"] == "inline" and by_path["BIBLE.md"]["disposition"] == "inline"
    assert by_path[f"docs/CHECKLISTS.md#{SHARED_CHECKLIST_SECTION}"]["disposition"] == NOT_APPLICABLE_DISPOSITION
    assert by_path["docs/CHECKLISTS_ARCHIVE.md"]["disposition"] == NOT_APPLICABLE_DISPOSITION
    tier2 = "inline" if delivery == "packet" else "required"
    for path in SKILL_RULE_TEXT:
        assert (by_path[path]["tier"], by_path[path]["disposition"]) == (2, tier2), path
    # A script skill declaring nothing owes neither host contract and no chapter about another kind of skill: named, never
    # dropped, never delivered.
    for path in ("ouroboros/contracts/plugin_api.py", "ouroboros/extension_ui_validation.py", *KIND_RULE_TEXT):
        assert (by_path[path]["tier"], by_path[path]["disposition"]) == (2, "navigation"), path
    for path in ("docs/ARCHITECTURE.md", "docs/DEVELOPMENT.md", "docs/CREATING_SKILLS.md", "docs/architecture/01-core.md"):
        assert (by_path[path]["tier"], by_path[path]["disposition"]) == (3, "navigation"), path
    assert BIBLE_TEXT in context.stable_inline and ARCHIVE_TEXT not in context.stable_inline
    rules_delivered = all(text in context.selected_inline for text in SKILL_RULE_TEXT.values())
    assert rules_delivered == (delivery == "packet")
    assert PLUGIN_API_TEXT.strip() not in context.selected_inline
    assert ARCH_TEXT not in context.stable_inline + context.selected_inline, "tier 3 is never inlined whole"
    assert "## Manifest schema" in context.navigation or "Manifest schema" in context.navigation
    if delivery == "packet":
        assert "NOT delivered" in context.navigation and "one read away" not in context.navigation
    else:
        assert "read each in full" in context.navigation and "one read away" in context.navigation
        assert "`docs/architecture/10-key-invariants.md`" in context.navigation
    assert len({row["path"] for row in context.manifest}) == len(context.manifest)


@pytest.mark.parametrize("facts, plugin_api, ui", [
    ({"type": "extension", "declares": set()}, True, True),
    ({"type": "script", "declares": {"env_from_settings"}}, True, False),
    ({"type": "instruction", "declares": {"scheduled_tasks"}}, True, False),
    ({"type": "instruction", "declares": set()}, False, False),
])
def test_host_contracts_follow_the_manifests_facts_in_both_directions(skill_governance_root, facts, plugin_api, ui):
    context = _skill_context(skill_governance_root, delivery="packet", facts=facts)
    by_path = {row["path"]: row for row in context.manifest}
    assert (by_path["ouroboros/contracts/plugin_api.py"]["disposition"] == "inline") is plugin_api
    assert (by_path["ouroboros/extension_ui_validation.py"]["disposition"] == "inline") is ui
    assert (PLUGIN_API_TEXT.strip() in context.selected_inline) is plugin_api
    assert (UI_VALIDATION_TEXT.strip() in context.selected_inline) is ui
    for path, delivered in (("ouroboros/contracts/plugin_api.py", plugin_api), ("ouroboros/extension_ui_validation.py", ui)):
        assert ("by manifest facts" in by_path[path]["reason"]) and (by_path[path]["chars"] > 0)
        if not delivered:
            assert "declares no" in by_path[path]["reason"]


@pytest.mark.parametrize("folder, permissions, owed", [
    ("demo", ["presence", "net"], {PLACES_CHAPTER}), ("demo", ["live_conversation", "page_module"], {CALLS_CHAPTER}),
    ("demo", ["realtime_provider"], {CALLS_CHAPTER}), ("demo", ["call_peer"], {PLACES_CHAPTER, CALLS_CHAPTER}),
    ("demo", ["tool", "net", "inject_chat", "companion_process", "notify_owner", "project_notice"], set()),
    ("phone_bridge", ["tool", "net"], {CALLS_CHAPTER}), ("bridge", ["tool", "net"], set()), ("", [], set()),
])
@pytest.mark.parametrize("delivery, given", [("packet", "inline"), ("retrieving", "required")])
def test_a_chapter_about_one_kind_of_skill_is_owed_by_its_permission_or_its_folder_and_named_to_every_other(
        skill_governance_root, delivery, given, folder, permissions, owed):
    from ouroboros.tools.review_skill import manifest_facts

    facts = {**manifest_facts(SimpleNamespace(type="extension", permissions=permissions)), "folder": folder}
    context = _skill_context(skill_governance_root, delivery=delivery, facts=facts)
    rows = {row["path"]: row for row in context.manifest}
    for path, text in KIND_RULE_TEXT.items():
        assert rows[path]["disposition"] == (given if path in owed else "navigation") and rows[path]["chars"] > 0
        assert (text in context.selected_inline) is (path in owed and delivery == "packet")
        assert path.rsplit("/", 1)[-1] in context.navigation
    assert len(rows) == len(context.manifest), "each source has one row"
    assert all(rows[path]["disposition"] == given for path in SKILL_RULE_TEXT), "what binds any skill is owed whatever it declares"


def test_the_books_own_words_give_a_built_in_skill_the_chapter_that_describes_it():
    """The folder rule reads the chapter itself: prose that stops naming ``skills/<folder>/`` would take the only text about
    that skill from its reviewers without a sound."""
    for folder, owed in {"telegram": {PLACES_CHAPTER, CALLS_CHAPTER}, "desktop_agents": {CALLS_CHAPTER}, "unix_computer_use": {CALLS_CHAPTER},
                         "windows_computer_use": {CALLS_CHAPTER}, "consilium": set()}.items():
        context = _skill_context(pathlib.Path(__file__).resolve().parents[1], delivery="retrieving", facts={"type": "extension", "folder": folder})
        assert {row["path"] for row in context.manifest if row["disposition"] == "required" and row["path"] in KIND_RULE_TEXT} == owed, folder


def test_triad_api_messages_core_head_carries_no_constitution():
    core_messages, core_bible = triad_api_messages("STABLE\nDYNAMIC", 7, TRIAD_USER_TURN, layer="core")
    body_messages, body_bible = triad_api_messages("STABLE\nDYNAMIC", 7, TRIAD_USER_TURN)

    core_text = _system_text(core_messages)
    assert core_bible == ""
    assert core_text.startswith("## REVIEW INSTRUCTIONS\n\nSTABLE\n")
    assert "BIBLE" not in core_text and "Constitution" not in core_text
    assert core_messages[1] == {"role": "user", "content": TRIAD_USER_TURN}
    # The body head is today's: the constitutional preamble, then the prompt.
    body_text = _system_text(body_messages)
    assert body_text.endswith("## REVIEW INSTRUCTIONS\n\nSTABLE\nDYNAMIC")
    assert (body_bible == "") == ("(BIBLE.md could not be loaded)" in body_text)
    assert body_messages == triad_api_messages("STABLE\nDYNAMIC", 7, TRIAD_USER_TURN, layer="body")[0]
