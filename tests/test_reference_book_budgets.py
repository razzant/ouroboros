"""A change does not make what a mind is sent larger, and a book chapter stays within one read (the official line's rule).

The change is compared with the commit it started from. There is no stored number and no reserve, so text a change adds is
paid in the same change by text that leaves (DEVELOPMENT "Paying down a size cap"):

- the assembled first request of a small task, ``messages`` and ``tools[]``, in Low, Max and Nano, each revision by its own
  code (``tests/_first_request_budget.py``), ends no larger. BIBLE.md, ``prompts/SYSTEM.md``, the Body Map, the tool
  descriptions and the host's own lines are its parts and have no limit of their own;
- the prompts that request does not carry (every ``prompts/*.md`` but ``SYSTEM.md``) end no larger together, not counting
  what ``SYSTEM.md`` lost, so words moved out of every request into one of them cost nothing.

A side that cannot be measured, whatever the reason, is a failure, never a zero and never "absent". A book chapter is read
on demand, so its limit is physical and needs no base (``reference_books.chapters_over_one_read``).

The opt-in ``size_ratchet`` lane is excluded from default local runs. ``OURO_SIZE_RATCHET_BASE_REF`` names the base; a run
that names none (manual and tag CI) compares nothing. ``OURO_BOOK_GROWTH_MODE=approved`` is the repository owner's
``book-growth`` label, which allows a growth of either total; the check after a merge reads it (``scripts/post_merge_check.py
growth``). Every local surface reports the sizes without blocking (BIBLE P3 c5).
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

from ouroboros.context_layout import design_bible_section
from ouroboros.reference_books import (
    BOOK_ENTRYPOINTS, UnmeasuredText, body_map, chapters_over_one_read, load_reference_book, ruled_text_sizes,
)
from tests._first_request_budget import _measure_tree, first_difference, first_request_texts, message_texts, request_parts
from tests._reference_book_fixtures import BODY, CHAPTER, _book_repo

REPO = pathlib.Path(__file__).resolve().parents[1]
BASE_REF_ENV = "OURO_SIZE_RATCHET_BASE_REF"
MODE_ENV = "OURO_BOOK_GROWTH_MODE"


def _git(repo: pathlib.Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, check=check, capture_output=True)


def measures_one_change(environ) -> bool:
    """A pull request or a push to ``ouroboros`` is one change; a push to ``main`` or
    ``ouroboros-stable`` spans a whole release, which the pairwise rule cannot attribute."""
    return environ.get("GITHUB_EVENT_NAME") != "push" or environ.get("GITHUB_REF") == "refs/heads/ouroboros"


def growth_base(repo: pathlib.Path, ref: str | None) -> str:
    """The commit this change is measured from: where HEAD left ``ref``. A target that moved on since lends the change
    neither its growth nor its cuts. ``""`` when the rule does not apply.

    A run without a resolvable event base skips: a local or manual run has none, a tag push
    carries all zeros, and HEAD's parent is not where a multi-commit change began.
    """
    ref = (ref or "").strip()
    if not ref:
        return ""
    fork = _git(repo, "merge-base", "HEAD", ref, check=False)
    return fork.stdout.decode("ascii").strip() if fork.returncode == 0 else ""


def why_no_base(repo: pathlib.Path, ref: str | None) -> str:
    """Why ``growth_base`` gave none. A shallow clone can hold the named commit without the way to it, and what a target
    did since the change left it would then be read as the change's."""
    ref = (ref or "").strip()
    if ref and _git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False).returncode == 0:
        return f"this clone holds {ref} without the history between it and HEAD (git fetch --unshallow)"
    return f"{BASE_REF_ENV} names no base commit this clone holds, so this change cannot be measured"


def first_requests(ref: str, modes) -> dict[str, dict[str, int]]:
    """The first request of each of ``modes`` by its parts, as the checkout stands or at ``ref``."""
    return {f"The first request ({mode.title()})": request_parts(first_request_texts(REPO, ref)[mode]) for mode in modes}


def other_prompts(ref: str = "") -> dict[str, dict[str, int]]:
    """The prompts the first request does not carry, together, by file."""
    return {"The prompts outside the first request": ruled_text_sizes(REPO, "prompts", ref) or {}}


def left_system(base: str) -> int:
    """What ``SYSTEM.md`` lost since ``base``: words moved out of it into another prompt cost nothing."""
    then, now = (sum((ruled_text_sizes(REPO, "system", ref) or {}).values()) for ref in (base, ""))
    return max(0, then - now)


def growth_verdict(name: str, base: dict, tip: dict, mode: str, paid: int = 0) -> tuple[bool, str]:
    """``(passes, message)`` for one total, given by its parts at both sides; ``paid`` is what left ``SYSTEM.md`` for it.
    The message is empty when the total owes nothing and names the parts that moved when it does."""
    before, after = sum(base.values()), sum(tip.values())
    if after - before <= paid:
        return True, ""
    by = f"by {after - before} bytes ({before} -> {after})"
    if mode == "approved":
        return True, f"{name} grows {by}; the repository owner allowed it (book-growth label)."
    if mode == "warn":
        return True, f"{name} grows {by}; advisory for outside contributors and forks."
    moved = [(tip.get(part, 0) - base.get(part, 0), part) for part in {*base, *tip}]
    moved = [f"{part} {delta:+d}" for delta, part in sorted(moved, key=lambda row: (-abs(row[0]), row[1])) if delta]
    return False, (f"{name} grew {by}: {', '.join(moved[:8])}{f' and {len(moved) - 8} more' if len(moved) > 8 else ''}."
                   f"{f' SYSTEM.md lost {paid} in the same change.' if paid else ''} Pay with text that leaves in the same "
                   "change, as DEVELOPMENT \"Paying down a size cap\" says (the owner's book-growth label on the pull "
                   "request is the only exception).")


def _assert_no_unapproved_growth(capsys, path: str, measure, paid=lambda base: 0) -> None:
    """Fails on each total of ``measure(ref)`` that grew by more than ``paid(base)``, unless allowed or advisory, and in
    every mode on a side that cannot be measured: an unknown size is never one that fits, and never an absent text."""
    if not measures_one_change(os.environ):
        pytest.skip("a push to a release branch spans many changes; the rule measures one")
    named = os.environ.get(BASE_REF_ENV)
    base = growth_base(REPO, named)
    if not base:
        pytest.skip(why_no_base(REPO, named))
    mode = (os.environ.get(MODE_ENV) or "block").strip()
    try:
        after, before, free = measure(""), measure(base), paid(base)
    except UnmeasuredText as exc:
        pytest.fail(f"The growth since {base[:12]} is unknown: {exc}. A change that renamed what the reading calls teaches it "
                    "both names (tests/_first_request_budget.py).")
    faults: list[str] = []
    for name, parts in after.items():
        passes, message = growth_verdict(name, before[name], parts, mode, free)
        if message and passes:  # an annotation in the job log; a captured print would never reach it
            with capsys.disabled():
                print(f"::{'notice' if mode == 'approved' else 'warning'} file={path}::{message}")
        elif message:
            faults.append(message)
    assert not faults, f"Growth since {base[:12]}:\n" + "\n".join(faults)


@pytest.mark.size_ratchet
@pytest.mark.parametrize("modes", [("low", "max"), ("nano",)], ids=["low-max", "nano"])
def test_a_change_does_not_grow_the_first_request(capsys, modes):
    """Two tests, because the check after a merge finds one culprit per name, and one merge of its window may grow Nano
    alone while another grows only Low and Max."""
    _assert_no_unapproved_growth(capsys, "ouroboros/context.py", lambda ref: first_requests(ref, modes))


@pytest.mark.size_ratchet
def test_a_change_does_not_grow_the_other_prompts(capsys):
    _assert_no_unapproved_growth(capsys, "prompts", other_prompts, left_system)


@pytest.mark.size_ratchet
def test_every_book_chapter_fits_one_default_read():
    """Physical, so measured at the tip alone and in every run of the lane; an unreadable book raises."""
    over = {book_id: chapters_over_one_read(REPO, book_id) for book_id in BOOK_ENTRYPOINTS}
    assert not any(over.values()), (
        f"chapters past one default read_file (path, lines, characters): {over}; split each by subject with its "
        "reasons kept (DEVELOPMENT \"Paying down a size cap\")")


# ---------------------------------------------------------------- the decision, unmarked

@pytest.mark.parametrize("base,tip,mode,passes,said", [
    ({"a": 1000}, {"a": 1001}, "", False, "grew by 1 bytes (1000 -> 1001): a +1."),  # an unknown mode is never a pass
    ({"a": 400, "b": 600}, {"a": 900, "c": 580}, "block", False, "(1000 -> 1480): b -600, c +580, a +500."),
    ({}, {part: 1 for part in "abcdefghij"}, "block", False, "g +1, h +1 and 2 more."),  # a cut list says it is cut
    ({"a": 1000}, {"a": 1480}, "warn", True, "grows by 480 bytes (1000 -> 1480); advisory"),
    ({"a": 1000}, {"a": 1480}, "approved", True, "grows by 480 bytes (1000 -> 1480); the repository owner allowed it"),
    ({"a": 1000}, {"a": 100, "b": 900}, "block", True, ""),  # what one part gained another paid
])
def test_growth_verdict(base, tip, mode, passes, said):
    verdict = growth_verdict("The first request (Nano)", base, tip, mode)
    assert verdict[0] is passes
    assert (said in verdict[1] and verdict[1].startswith("The first request (Nano) ")) if said else verdict[1] == ""


@pytest.fixture
def a_measured_change(monkeypatch):
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)
    monkeypatch.delenv(MODE_ENV, raising=False)
    monkeypatch.setattr(sys.modules[__name__], "growth_base", lambda repo, ref: "base")


@pytest.mark.parametrize("grown", ["low", "max", "nano"])
def test_each_mode_of_the_first_request_is_held_by_itself(a_measured_change, monkeypatch, capsys, grown):
    """What one mode saved does not pay for another: Nano carries thirteen tools, so a shorter description it does not
    carry leaves its request as large as it was."""
    monkeypatch.setattr(sys.modules[__name__], "first_requests", lambda ref="", modes=(): {
        mode: {"BIBLE.md": 100 if ref else 101 if mode == grown else 50} for mode in modes})
    mine, other = (("nano",), ("low", "max")) if grown == "nano" else (("low", "max"), ("nano",))
    test_a_change_does_not_grow_the_first_request(capsys, other)
    with pytest.raises(AssertionError) as red:
        test_a_change_does_not_grow_the_first_request(capsys, mine)
    assert f"{grown} grew by 1 bytes (100 -> 101): BIBLE.md +1." in str(red.value)
    assert [mode for mode in ("low", "max", "nano") if f"{mode} grew" in str(red.value)] == [grown]


@pytest.mark.parametrize("unread", ["", "base"], ids=["tip", "base"])
def test_a_side_that_cannot_be_measured_is_unknown_even_when_growth_is_allowed(a_measured_change, monkeypatch, capsys, unread):
    def first_requests(ref="", modes=()):
        if ref == unread:
            raise UnmeasuredText("abc: no answer")
        return {"The first request (Low)": {"a": 1}}

    monkeypatch.setenv(MODE_ENV, "approved")
    monkeypatch.setattr(sys.modules[__name__], "first_requests", first_requests)
    with pytest.raises(pytest.fail.Exception, match="unknown: abc: no answer"):
        test_a_change_does_not_grow_the_first_request(capsys, ("low",))


def test_words_moved_out_of_system_cost_the_other_prompts_nothing(a_measured_change, tmp_path, monkeypatch, capsys):
    repo = _book_repo(tmp_path, official=False)
    (repo / "prompts").mkdir()
    for name, text in {"SYSTEM.md": "one two three\n", "SAFETY.md": "safe\n"}.items():
        (repo / "prompts" / name).write_text(text, encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "two prompts")
    monkeypatch.setattr(sys.modules[__name__], "REPO", repo)
    monkeypatch.setattr(sys.modules[__name__], "growth_base", lambda repo, ref: "HEAD")

    def red(**files):
        for name, text in files.items():
            (repo / "prompts" / f"{name}.md").write_text(text, encoding="utf-8", newline="\n")
        try:
            return test_a_change_does_not_grow_the_other_prompts(capsys)
        except AssertionError as exc:
            return str(exc)

    assert red(SYSTEM="one two\n", SAFETY="safe three\n") is None
    assert "grew by 11 bytes (5 -> 16): prompts/SAFETY.md +11. SYSTEM.md lost 6 in the same change." in red(SAFETY="safe three four\n")
    # What SYSTEM.md itself gained is the first request's to pay, and a new prompt counts here.
    assert "grew by 4 bytes (5 -> 9): prompts/NEW.md +4. Pay" in red(SYSTEM="one two three four\n", SAFETY="safe\n", NEW="new\n")


def test_a_request_is_told_by_the_parts_that_add_up_to_it():
    text = json.dumps({"messages": [{"role": "system", "content": [{"text": "I am.\n## Tools\nУм\n"}, {"text": "# BIBLE.md\nP0\n"}]},
                                    {"role": "user", "content": "go"}],
                       "tools": [{"function": {"name": "read_file", "lines": 2000}}]}, ensure_ascii=False)
    parts = request_parts(text)
    assert sum(parts.values()) == len(text.encode("utf-8"))
    assert {name: size for name, size in parts.items() if not name.startswith(("JSON", "tool "))} == {
        "the system message": 6, "Tools": 14, "BIBLE.md": 14, "the user message": 2}


@pytest.mark.size_ratchet
def test_one_revision_read_twice_is_the_same_request(tmp_path, monkeypatch):
    """A checkout and ``git archive`` of its commit assemble the same text, letter for letter, though the second is read
    beside one more server of another install (POSIX hosts ask ``pgrep`` and ``ps``; one such pid is 7 bytes). Where they
    part, a fact of this computer entered the measure, and the growth above would be blamed on a change."""
    first = first_request_texts(REPO, "")  # the very reading the growth above was judged by
    for program, answer in (("pgrep", "99999"), ("ps", "99999 python3 /elsewhere/ouroboros/server.py")):
        (tmp_path / program).write_text(f"#!/bin/sh\necho '{answer}'\n", encoding="utf-8")
        (tmp_path / program).chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path), os.environ["PATH"]]))
    changed = _git(REPO, "status", "--porcelain").stdout.strip()  # uncommitted work is not in HEAD: the checkout again
    second = first_request_texts.__wrapped__(REPO, "" if changed else "HEAD")
    whole = {path: (REPO / path).read_text(encoding="utf-8").strip() for path in ("BIBLE.md", "prompts/SYSTEM.md")}
    whole["the Body Map"] = body_map(*(load_reference_book(REPO, book) for book in ("architecture", "development")))[0].text.strip()
    whole["the design bible"] = design_bible_section((REPO / "docs/DESIGN.md").read_text(encoding="utf-8")).strip()
    for mode in ("low", "max", "nano"):
        assert first[mode] == second[mode], f"{mode}: read as two requests: {first_difference(first[mode], second[mode])}"
        request = json.loads(first[mode])
        words = "\n".join(text for _role, text in message_texts(request))
        # A text only this reading loses would count as a saving, and could then grow unseen.
        assert [name for name, text in whole.items() if text not in words] == [], f"{mode}: not whole in the measured request"
        assert "## DESIGN.md (navigation map)" in words and "## Connections" in words and request["tools"], mode
        assert "connections map could not be built" not in words, mode


def test_a_revision_the_reading_cannot_assemble_is_unmeasured_and_says_why(tmp_path):
    (tmp_path / "ouroboros").mkdir()
    (tmp_path / "ouroboros" / "__init__.py").write_text("", encoding="utf-8")
    with pytest.raises(UnmeasuredText, match="old: first-request assembler failed: .*context"):  # from before this code
        _measure_tree(tmp_path, "old")
    (tmp_path / "ouroboros" / "__init__.py").write_text(  # an import that fails while a database is still open
        "import atexit, os, pathlib, sqlite3\n"
        "db = pathlib.Path(os.environ['OUROBOROS_DATA_DIR']) / 'current.sqlite'\n"
        "conn = sqlite3.connect(db)\n"
        "@atexit.register\n"
        "def release():\n"
        "    conn.close()\n"
        "    if db.exists():\n"
        "        pathlib.Path('db-at-exit').write_text(str(db), encoding='utf-8')\n", encoding="utf-8")
    (tmp_path / "ouroboros" / "context.py").write_text("import ouroboros.missing_internal_dep\n", encoding="utf-8")
    with pytest.raises(UnmeasuredText, match="broken: .*missing_internal_dep"):
        _measure_tree(tmp_path, "broken")
    witness = tmp_path / "db-at-exit"
    assert witness.exists(), "the child lost its database before releasing the handle"
    assert not pathlib.Path(witness.read_text(encoding="utf-8")).parent.exists()


def test_a_chapter_past_one_read_is_named_and_an_unreadable_book_is_an_error(tmp_path):
    repo = _book_repo(tmp_path, official=False)
    assert chapters_over_one_read(repo, "architecture") == ()
    long = BODY + "line\n" * 2000
    (repo / CHAPTER).write_text(long, encoding="utf-8", newline="\n")
    assert chapters_over_one_read(repo, "architecture") == ((CHAPTER, len(long.splitlines()), len(long)),)
    (repo / CHAPTER).unlink()
    with pytest.raises(OSError):  # unmeasured is unknown, never within the band
        chapters_over_one_read(repo, "architecture")


def test_growth_base_is_where_the_change_left_the_named_commit(tmp_path):
    _git(tmp_path, "init", "-q")
    shas = []
    for text in ("one\n", "one\ntwo\n"):
        (tmp_path / "f.txt").write_text(text, encoding="utf-8")
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", text)
        shas.append(_git(tmp_path, "rev-parse", "HEAD").stdout.decode().strip())
    assert growth_base(tmp_path, shas[0]) == shas[0]
    assert growth_base(tmp_path, f" {shas[0][:12]} ") == shas[0]
    for absent in (None, "", "   ", "0" * 40, "f" * 40):
        assert growth_base(tmp_path, absent) == "", absent
    _git(tmp_path, "checkout", "-q", "-b", "change", shas[0])
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "mine")
    assert growth_base(tmp_path, shas[1]) == shas[0]  # the target moved on: what it did since is not this change's
    (tmp_path / ".git" / "shallow").write_text(_git(tmp_path, "rev-parse", "HEAD").stdout.decode(), encoding="utf-8")
    assert growth_base(tmp_path, shas[1]) == ""  # no way to it in this clone: not measured, and the skip says how to get it
    assert "without the history" in why_no_base(tmp_path, shas[1]) and "names no base" in why_no_base(tmp_path, "f" * 40)


@pytest.mark.parametrize(("environ", "applies"), [
    ({}, True),  # a local run with an explicit base
    ({"GITHUB_EVENT_NAME": "push", "GITHUB_REF": "refs/heads/ouroboros-stable"}, False),
    ({"GITHUB_EVENT_NAME": "push", "GITHUB_REF": "refs/heads/main"}, False),
])
def test_the_rule_measures_one_change_not_a_release_range(environ, applies):
    assert measures_one_change(environ) is applies


# ------------------------------------------------------ whom the rule binds, from raw events

def _label(event, login, name="book-growth"):
    return {"event": event, "actor": {"login": login}, "label": {"name": name}}


OWNER_ADDS = _label("labeled", "razzant")


@pytest.mark.parametrize("repo,event,association,events,mode", [
    ("razzant/ouroboros", "pull_request", "COLLABORATOR", [], "block"),
    ("razzant/ouroboros", "pull_request", "OWNER", [], "block"),
    ("razzant/ouroboros", "pull_request", "MEMBER", [], "block"),
    ("razzant/ouroboros", "pull_request", "CONTRIBUTOR", [], "warn"),
    ("razzant/ouroboros", "pull_request", "FIRST_TIME_CONTRIBUTOR", [], "warn"),
    ("someone/fork", "pull_request", "OWNER", [OWNER_ADDS], "warn"),  # a fork's own CI never blocks
    ("razzant/ouroboros", "push", "", [], "warn"),  # without a target ref this is not an official-line push
    ("razzant/ouroboros", "pull_request", "COLLABORATOR", [OWNER_ADDS], "approved"),
    # Ouroboros's own token can apply the label, but only the repository owner's approves.
    ("razzant/ouroboros", "pull_request", "COLLABORATOR", [_label("labeled", "ouroboros-agent")], "block"),
    ("razzant/ouroboros", "pull_request", "COLLABORATOR", None, "block"),  # unreadable label events
])
def test_the_growth_mode_is_decided_from_raw_label_events(repo, event, association, events, mode):
    from scripts.book_growth_mode import decide

    assert decide(repo, "razzant", event, association, events) == mode


def test_the_mode_step_reads_events_only_for_a_binding_pull_request_and_fails_closed(tmp_path):
    from scripts.book_growth_mode import main

    output, calls = tmp_path / "output", []
    base = {"REPO": "razzant/ouroboros", "OWNER": "razzant", "EVENT": "pull_request",
            "ASSOCIATION": "COLLABORATOR", "PR_NUMBER": "7", "GITHUB_OUTPUT": str(output)}

    def read(repo, number, token):
        calls.append((repo, number))
        return [OWNER_ADDS]

    def unreadable(repo, number, token):
        raise OSError("403")

    assert main(base, read) == "approved" and calls == [("razzant/ouroboros", "7")]
    assert main({**base, "ASSOCIATION": "CONTRIBUTOR"}, read) == "warn" and len(calls) == 1
    assert main(base, unreadable) == "block"
    assert output.read_text(encoding="utf-8").splitlines() == ["mode=approved", "mode=warn", "mode=block"]


@pytest.mark.parametrize("job", ["quick-test", "full-test-runs"])
def test_both_ci_jobs_feed_the_size_lane_the_decided_mode(job):
    import yaml

    workflow = yaml.safe_load((REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"][job]["steps"]
    mode = next(step for step in steps if step.get("id") == "book_mode")
    size = next(step for step in steps if step.get("id") == "tests_size")
    assert mode["run"] == "python scripts/book_growth_mode.py"
    assert mode["env"]["SHA"] == "${{ github.sha }}"
    assert mode["env"]["REF"] == "${{ github.ref }}"
    assert steps.index(mode) < steps.index(size)
    assert size["env"][MODE_ENV] == "${{ steps.book_mode.outputs.mode }}"
    # PR label events for this mode; issue label events for the accepted-failure check.
    assert workflow["jobs"][job]["permissions"] == {"contents": "read", "pull-requests": "read", "issues": "read"}


PUSH_SHA = "a" * 40
PUSH_ENV = {"REPO": "razzant/ouroboros", "OWNER": "razzant", "EVENT": "push",
            "SHA": PUSH_SHA, "REF": "refs/heads/ouroboros"}
API_ROOT = "https://api.github.com/repos/razzant/ouroboros/"
PULLS_URL = f"{API_ROOT}commits/{PUSH_SHA}/pulls?per_page=100"


def _pull(number, *, repo="razzant/ouroboros", target="ouroboros", sha=PUSH_SHA, merged=True):
    return {"number": number, "state": "closed" if merged else "open",
            "merged_at": "2026-10-09T09:00:00Z" if merged else None, "merge_commit_sha": sha,
            "base": {"ref": target, "repo": {"full_name": repo}}}


def _events_url(number):
    return f"{API_ROOT}issues/{number}/events?per_page=100"


def _github_pages(monkeypatch, pages):
    """Serve raw API JSON through the real reader, including any pagination links."""
    import io
    import json
    from scripts import book_growth_mode

    calls = []

    def urlopen(request, timeout):
        calls.append(request.full_url)
        assert timeout == 30
        body, link = pages[request.full_url]
        response = io.BytesIO(json.dumps(body).encode("utf-8"))
        response.headers = {"Link": link} if link else {}
        return response

    monkeypatch.setattr(book_growth_mode.urllib.request, "urlopen", urlopen)
    return calls


@pytest.mark.parametrize(("merged_approved", "reverse"), [
    pytest.param(False, False, id='unapproved-merge-open-first'),
    pytest.param(True, True, id='approved-merge-merged-first'),
])
def test_push_approval_belongs_to_the_exact_merged_pr(monkeypatch, reverse, merged_approved):
    from scripts.book_growth_mode import main

    pulls = [_pull(7, merged=False), _pull(8)]
    if reverse:
        pulls.reverse()
    calls = _github_pages(monkeypatch, {
        PULLS_URL: (pulls, ""),
        _events_url(7): ([OWNER_ADDS], ""),
        _events_url(8): ([OWNER_ADDS] if merged_approved else [], ""),
    })
    assert main(PUSH_ENV) == ("approved" if merged_approved else "block")
    assert calls == [PULLS_URL, _events_url(8)]


@pytest.mark.parametrize("pulls", [
    [],  # a direct push has no PR exception
    [_pull(7, sha="b" * 40)],
    [{**_pull(7), "state": "closed", "merged_at": None}],  # closed without merging
], ids=["absent", "wrong-sha", "closed-unmerged"])
def test_push_rejects_unrelated_approval(monkeypatch, pulls):
    from scripts.book_growth_mode import main

    calls = _github_pages(monkeypatch, {
        PULLS_URL: (pulls, ""), _events_url(7): ([OWNER_ADDS], ""),
    })
    assert main(PUSH_ENV) == "block"
    assert calls == [PULLS_URL]


@pytest.mark.parametrize(("event", "events", "expected"), [
    pytest.param("pull_request", [OWNER_ADDS], "approved", id='pull_request-owner'),
    pytest.param("pull_request", [_label("labeled", "ouroboros-agent")], "block", id='pull_request-non-owner'),
    pytest.param("pull_request", [OWNER_ADDS, _label("unlabeled", "someone"), _label("labeled", "someone")], "block", id='pull_request-non-owner-reapplied'),
    pytest.param("pull_request", [OWNER_ADDS, _label("unlabeled", "someone", "other")], "approved", id='pull_request-unrelated-removal'),
    pytest.param("push", [_label("labeled", "razzant", "other")], "block", id='push-unrelated-label'),
    pytest.param("push", [OWNER_ADDS, _label("unlabeled", "razzant")], "block", id='push-removed'),
    pytest.param("push", [_label("labeled", "someone"), _label("unlabeled", "someone"), OWNER_ADDS], "approved", id='push-owner-reapplied'),
])
def test_raw_label_history_controls_the_exception(monkeypatch, event, events, expected):
    from scripts.book_growth_mode import main

    pages = {PULLS_URL: ([_pull(7)], ""), _events_url(7): (events, "")}
    _github_pages(monkeypatch, pages)
    env = {**PUSH_ENV, "EVENT": event, "PR_NUMBER": "7", "ASSOCIATION": "COLLABORATOR"}
    assert main(env) == expected


def test_rerunning_the_same_push_uses_current_label_history(monkeypatch):
    from scripts.book_growth_mode import main

    events = [OWNER_ADDS]
    calls = _github_pages(monkeypatch, {
        PULLS_URL: ([_pull(7)], ""), _events_url(7): (events, ""),
    })
    assert main(PUSH_ENV) == "approved"
    events.append(_label("unlabeled", "someone"))
    assert main(PUSH_ENV) == "block"
    events.append(_label("labeled", "someone"))
    assert main(PUSH_ENV) == "block"
    events.extend([_label("unlabeled", "razzant"), OWNER_ADDS])
    assert main(PUSH_ENV) == "approved"
    assert calls == [PULLS_URL, _events_url(7)] * 4


@pytest.mark.parametrize("last_event,expected", [
    (_label("unlabeled", "someone"), "block"),
    (OWNER_ADDS, "approved"),
])
def test_push_reads_all_associated_pr_and_label_event_pages(monkeypatch, last_event, expected):
    from scripts.book_growth_mode import main

    next_pulls = PULLS_URL + "&page=2"
    next_events = _events_url(8) + "&page=2"
    calls = _github_pages(monkeypatch, {
        PULLS_URL: ([_pull(7, merged=False)], f'<{next_pulls}>; rel="next"'),
        next_pulls: ([_pull(8)], ""),
        _events_url(8): ([OWNER_ADDS, _label("unlabeled", "someone")], f'<{next_events}>; rel="next"'),
        next_events: ([last_event], ""),
    })
    assert main(PUSH_ENV) == expected
    assert calls == [PULLS_URL, next_pulls, _events_url(8), next_events]


def test_push_checks_every_matching_pr_instead_of_taking_the_first(monkeypatch):
    from scripts.book_growth_mode import main

    calls = _github_pages(monkeypatch, {
        PULLS_URL: ([_pull(7), _pull(8)], ""),
        _events_url(7): ([], ""), _events_url(8): ([OWNER_ADDS], ""),
    })
    assert main(PUSH_ENV) == "approved"
    assert calls == [PULLS_URL, _events_url(7), _events_url(8)]


@pytest.mark.parametrize("failed_endpoint", [PULLS_URL, _events_url(7)])
def test_unreadable_push_evidence_leaves_growth_strict(monkeypatch, failed_endpoint, capsys):
    from scripts import book_growth_mode

    pages = {PULLS_URL: ([_pull(7)], ""), _events_url(7): ([OWNER_ADDS], "")}
    _github_pages(monkeypatch, pages)
    read = book_growth_mode.urllib.request.urlopen

    def unavailable(request, timeout):
        if request.full_url == failed_endpoint:
            raise OSError("unavailable")
        return read(request, timeout)

    monkeypatch.setattr(book_growth_mode.urllib.request, "urlopen", unavailable)
    assert book_growth_mode.main(PUSH_ENV) == "block"
    assert "no exception applied" in capsys.readouterr().out


@pytest.mark.parametrize("env,expected", [
    (PUSH_ENV, "block"),
    ({**PUSH_ENV, "SHA": "", "PR_NUMBER": "7"}, "block"),  # no arbitrary PR-number fallback
    ({**PUSH_ENV, "REPO": "someone/fork"}, "warn"),
    ({}, "warn"),
])
def test_only_official_development_pushes_are_strict(monkeypatch, env, expected):
    from scripts.book_growth_mode import main

    calls = _github_pages(monkeypatch, {PULLS_URL: ([], "")})
    assert main(env) == expected
    assert calls == ([PULLS_URL] if env == PUSH_ENV else [])


@pytest.mark.parametrize("approved,tip,passes", [
    (False, 101, False), (True, 101, True), (False, 99, True),
])
def test_push_mode_reaches_the_size_lane_and_only_growth_fails(monkeypatch, capsys, tmp_path, approved, tip, passes):
    from scripts.book_growth_mode import main

    _github_pages(monkeypatch, {
        PULLS_URL: ([_pull(7)], ""), _events_url(7): ([OWNER_ADDS] if approved else [], ""),
    })
    output = tmp_path / "step-output"
    main({**PUSH_ENV, "GITHUB_OUTPUT": str(output)})
    monkeypatch.setenv(MODE_ENV, output.read_text(encoding="utf-8").strip().removeprefix("mode="))
    capsys.readouterr()
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_REF", PUSH_ENV["REF"])
    consumer = sys.modules[__name__]
    monkeypatch.setattr(consumer, "growth_base", lambda repo, ref: "base")
    monkeypatch.setattr(consumer, "other_prompts", lambda ref="": {"The prompts": {"prompts/SAFETY.md": 100 if ref else tip}})
    monkeypatch.setattr(consumer, "left_system", lambda base: 0)
    if passes:
        test_a_change_does_not_grow_the_other_prompts(capsys)
    else:
        with pytest.raises(AssertionError, match="grew by 1 bytes"):
            test_a_change_does_not_grow_the_other_prompts(capsys)
