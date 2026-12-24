"""A change does not make what a mind is sent larger, and a book chapter stays within one read (the official line's rule).

Two totals are compared between this change and the commit it started from. There is no stored number and no reserve, so
text a change adds is paid in the same change by text that leaves (DEVELOPMENT "Paying down a size cap"):

- the assembled first request of a small task, ``messages`` and ``tools[]``, in Low, Max and Nano, each revision by its own
  code (``tests/_first_request_budget.py``). BIBLE.md, ``prompts/SYSTEM.md``, the Body Map, the tool descriptions and the
  host's own lines are its parts and have no limit of their own;
- the prompts that request does not carry, together (every ``prompts/*.md`` but ``SYSTEM.md``).

A text there but unmeasurable, at the tip or at the base, is a failure, never a zero and never "absent". A book chapter is
read on demand, so its limit is physical and needs no base (``reference_books.chapters_over_one_read``).

The opt-in ``size_ratchet`` lane is excluded from default local runs. ``OURO_SIZE_RATCHET_BASE_REF`` names the base; a run
that names none (manual and tag CI) compares nothing. ``OURO_BOOK_GROWTH_MODE=approved`` is the repository owner's
``book-growth`` label, which allows a growth of either total; the check after a merge reads it (``scripts/post_merge_check.py
growth``). Every local surface reports the sizes without blocking (BIBLE P3 c5).
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

from ouroboros.reference_books import (
    BOOK_ENTRYPOINTS, UnmeasuredText, chapters_over_one_read, ruled_text_sizes,
)
from tests._first_request_budget import _measure_tree, first_difference, first_request_texts, request_parts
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
    """The commit this change is measured from; ``""`` when the rule does not apply.

    A run without a resolvable event base skips: a local or manual run has none, a tag push
    carries all zeros, and HEAD's parent is not where a multi-commit change began.
    """
    ref = (ref or "").strip()
    if not ref:
        return ""
    resolved = _git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False)
    return resolved.stdout.decode("ascii").strip() if resolved.returncode == 0 else ""


def first_request(repo: pathlib.Path, mode: str, ref: str = "") -> dict[str, int] | None:
    """The measured first request by its parts, as the checkout stands or at ``ref``."""
    texts = first_request_texts(repo, ref)
    return None if texts is None else request_parts(texts[mode])


def other_prompts(repo: pathlib.Path, ref: str = "") -> dict[str, int]:
    """The prompts the first request does not carry, by file. A base also counts what ``SYSTEM.md`` lost since: words
    moved out of it into another prompt cost nothing."""
    files = ruled_text_sizes(repo, "prompts", ref) or {}
    if ref:
        then, now = (sum((ruled_text_sizes(repo, "system", side) or {}).values()) for side in (ref, ""))
        files["what left SYSTEM.md"] = max(0, then - now)
    return files


def _measured(measure, ref: str) -> dict[str, int] | None | UnmeasuredText:
    try:
        return measure(ref)
    except UnmeasuredText as exc:  # there but unreadable: unknown, never absent
        return exc


def growth_verdict(name: str, base, tip, mode: str) -> tuple[bool, str]:
    """``(passes, message)`` for one total, given by its parts; the message is empty when it did not grow and names the
    parts that moved when it did. ``None`` is a revision whose code assembles no such request (one from before it, or
    from before a rename of its functions), ``UnmeasuredText`` one that could not be measured: a tip that was not
    measured, and a base there but unreadable, fail in every mode. An unknown size is never a size that fits, and an
    unreadable base is never a base without the text."""
    for side, value in (("tip", tip), ("base", base)):
        if isinstance(value, UnmeasuredText) or (side == "tip" and value is None):
            why = f" ({value})" if isinstance(value, UnmeasuredText) else ""
            return False, f"{name} could not be measured at this change's {side}{why}, so its growth is unknown."
    if base is None:
        return True, f"{name} was compared with nothing: this change's base assembles no such request."
    before, after = sum(base.values()), sum(tip.values())
    if after <= before:
        return True, ""
    if mode == "approved":
        return True, f"{name} grows by {after - before} bytes; the repository owner allowed it (book-growth label)."
    moved = sorted(((tip.get(part, 0) - base.get(part, 0), part) for part in {*base, *tip}), key=lambda row: (-abs(row[0]), row[1]))
    return False, (f"{name} grew by {after - before} bytes ({before} -> {after}): "
                   f"{', '.join(f'{part} {delta:+d}' for delta, part in moved[:8] if delta)}. A change ends it no larger than "
                   "at its base, so pay with text that leaves it as DEVELOPMENT \"Paying down a size cap\" says (the "
                   "owner's book-growth label on the pull request is the only exception).")


def _assert_no_unapproved_growth(capsys, measured) -> None:
    """``measured``: ``(name, annotated file, measure(ref))`` per total; growth fails unless the owner allowed it."""
    if not measures_one_change(os.environ):
        pytest.skip("a push to a release branch spans many changes; the rule measures one")
    base = growth_base(REPO, os.environ.get(BASE_REF_ENV))
    if not base:
        pytest.skip(f"{BASE_REF_ENV} names no base commit this clone holds, so this change cannot be measured")
    mode = (os.environ.get(MODE_ENV) or "block").strip()
    faults: list[str] = []
    for name, path, measure in measured:
        passes, message = growth_verdict(name, _measured(measure, base), _measured(measure, ""), mode)
        if message and passes:  # an annotation in the job log; a captured print would never reach it
            with capsys.disabled():
                print(f"::notice file={path}::{message}")
        elif message:
            faults.append(message)
    assert not faults, f"Growth since {base[:12]}:\n" + "\n".join(faults)


@pytest.mark.size_ratchet
def test_a_change_does_not_grow_the_first_request(capsys):
    _assert_no_unapproved_growth(capsys, [
        (f"The first request ({mode.title()})", "ouroboros/context.py",
         lambda ref, mode=mode: first_request(REPO, mode, ref)) for mode in ("low", "max", "nano")])


@pytest.mark.size_ratchet
def test_a_change_does_not_grow_the_other_prompts(capsys):
    _assert_no_unapproved_growth(capsys, [
        ("The prompts outside the first request", "prompts", lambda ref: other_prompts(REPO, ref))])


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
    ({"a": 1000}, {"a": 1480}, "approved", True, "grows by 480 bytes; the repository owner allowed it"),
    ({"a": 1000}, {"a": 100, "b": 900}, "block", True, ""),  # what one part gained another paid
    (None, {"a": 5000}, "block", True, "was compared with nothing"),  # said, never a silent pass
    ({"a": 1000}, None, "block", False, "could not be measured"),  # an unmeasured tip is unknown, never zero
    ({"a": 1000}, None, "approved", False, "could not be measured"),
    (UnmeasuredText("unreadable"), {"a": 1}, "approved", False, "at this change's base (unreadable)"),  # never "absent"
    ({"a": 1000}, UnmeasuredText("denied"), "approved", False, "at this change's tip (denied)"),
])
def test_growth_verdict(base, tip, mode, passes, said):
    verdict = growth_verdict("The first request (Nano)", base, tip, mode)
    assert verdict[0] is passes
    assert (said in verdict[1] and verdict[1].startswith("The first request (Nano) ")) if said else verdict[1] == ""


def test_a_request_is_told_by_the_parts_that_add_up_to_it():
    import json

    text = json.dumps({"messages": [{"role": "system", "content": [{"text": "I am.\n## Tools\nУм\n"}, {"text": "# BIBLE.md\nP0\n"}]},
                                    {"role": "user", "content": "go"}],
                       "tools": [{"function": {"name": "read_file"}}]}, ensure_ascii=False)
    parts = request_parts(text)
    assert sum(parts.values()) == len(text.encode("utf-8"))
    assert {name: size for name, size in parts.items() if name not in ("JSON", "tool read_file")} == {
        "the system message": 6, "Tools": 14, "BIBLE.md": 14, "the user message": 2}


@pytest.mark.size_ratchet
def test_one_revision_read_twice_is_the_same_request(tmp_path, monkeypatch):
    """A checkout and ``git archive`` of its commit assemble the same text, letter for letter, though the second is read
    beside one more server of another install (POSIX hosts ask ``pgrep`` and ``ps``; one such pid is 7 bytes). Where they
    part, a fact of this computer entered the measure, and the growth above would be blamed on a change."""
    first = first_request_texts(REPO)
    for program, answer in (("pgrep", "99999"), ("ps", "99999 python3 /elsewhere/ouroboros/server.py")):
        (tmp_path / program).write_text(f"#!/bin/sh\necho '{answer}'\n", encoding="utf-8")
        (tmp_path / program).chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path), os.environ["PATH"]]))
    changed = _git(REPO, "status", "--porcelain").stdout.strip()  # uncommitted work is not in HEAD: the checkout again
    second = first_request_texts.__wrapped__(REPO, "" if changed else "HEAD")
    for mode in ("low", "max", "nano"):  # the whole request, never a fallback view of it
        assert all(part in first[mode] for part in ("# BIBLE.md", "## Body map", "## Connections", '"tools": [{'))
        assert first[mode] == second[mode], f"{mode}: read as two requests: {first_difference(first[mode], second[mode])}"


def test_a_revision_without_the_assembler_is_absent_and_a_broken_one_is_unmeasured(tmp_path):
    # Missing entry-point file -> None (a revision from before it).
    absent_repo = tmp_path / "absent_repo"
    (absent_repo / "ouroboros").mkdir(parents=True)
    assert _measure_tree(absent_repo, "absent") is None

    # Present entry-point files with a broken import behind them -> UnmeasuredText (never None).
    broken_repo = tmp_path / "broken_repo"
    (broken_repo / "ouroboros").mkdir(parents=True)
    (broken_repo / "ouroboros" / "__init__.py").write_text("", encoding="utf-8")
    (broken_repo / "ouroboros" / "context.py").write_text(
        # A revision can cache an open SQLite handle until interpreter exit, including on a failed import.
        "import atexit, os, pathlib, sqlite3\n"
        "db = pathlib.Path(os.environ['OUROBOROS_DATA_DIR']) / 'current.sqlite'\n"
        "conn = sqlite3.connect(db)\n"
        "@atexit.register\n"
        "def release():\n"
        "    conn.close()\n"
        "    if db.exists():\n"
        "        pathlib.Path('db-at-exit').write_text(str(db), encoding='utf-8')\n"
        "import ouroboros.missing_internal_dep\ndef _capture_context_core(): pass\n_build_context_fit_plan = None\n",
        encoding="utf-8",
    )
    (broken_repo / "ouroboros" / "context_fit.py").write_text("def build_context_fit_plan(): pass\n", encoding="utf-8")
    (broken_repo / "ouroboros" / "tool_policy.py").write_text("def initial_tool_schemas(): pass\n", encoding="utf-8")
    (broken_repo / "ouroboros" / "settings_integrity.py").write_text(
        "def task_settings_scope(): pass\ndef task_settings_snapshot(): pass\n", encoding="utf-8"
    )
    (broken_repo / "ouroboros" / "loop_messages.py").write_text("def context_facts_line(): pass\n", encoding="utf-8")
    (broken_repo / "ouroboros" / "context_measurement.py").write_text("def measure_main_fit(): pass\n", encoding="utf-8")
    (broken_repo / "ouroboros" / "send_clock.py").write_text(
        "def main_clock_policy(): pass\ndef render_clock_note(): pass\n", encoding="utf-8"
    )
    with pytest.raises(UnmeasuredText, match="missing_internal_dep"):
        _measure_tree(broken_repo, "broken")
    witness = broken_repo / "db-at-exit"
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


def test_growth_base_is_the_event_base_and_nothing_else(tmp_path):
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
    monkeypatch.setattr(consumer, "other_prompts", lambda repo, ref="": {"prompts/SAFETY.md": 100 if ref else tip})
    if passes:
        test_a_change_does_not_grow_the_other_prompts(capsys)
        assert ("allowed it" in capsys.readouterr().out) is (tip > 100)
    else:
        with pytest.raises(AssertionError, match="grew by 1 bytes"):
            test_a_change_does_not_grow_the_other_prompts(capsys)


def test_words_moved_out_of_system_cost_the_other_prompts_nothing(tmp_path):
    repo = _book_repo(tmp_path, official=False)
    (repo / "prompts").mkdir()
    for name, text in {"SYSTEM.md": "one two three\n", "SAFETY.md": "safe\n"}.items():
        (repo / "prompts" / name).write_text(text, encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "two prompts")

    def verdict(**files):
        for name, text in files.items():
            (repo / "prompts" / f"{name}.md").write_text(text, encoding="utf-8", newline="\n")
        return growth_verdict("The other prompts", other_prompts(repo, "HEAD"), other_prompts(repo), "block")

    assert verdict(SYSTEM="one two\n", SAFETY="safe three\n") == (True, "")
    passes, said = verdict(SAFETY="safe three four\n")  # more than SYSTEM.md lost
    assert not passes and "grew by 5 bytes (11 -> 16): prompts/SAFETY.md +11, what left SYSTEM.md -6." in said
    passes, said = verdict(SYSTEM="one two three four\n", SAFETY="safe\n", NEW="new\n")  # SYSTEM.md's own growth is the
    assert not passes and "grew by 4 bytes (5 -> 9): prompts/NEW.md +4." in said  # request's, and a new prompt counts here


@pytest.mark.parametrize("grown", ["low", "max", "nano"])
def test_each_mode_of_the_first_request_is_held_by_itself(monkeypatch, capsys, grown):
    """What one mode saved does not pay for another: Nano carries thirteen tools, so a shorter description it does not
    carry leaves its request as large as it was."""
    consumer = sys.modules[__name__]
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)
    monkeypatch.delenv(MODE_ENV, raising=False)
    monkeypatch.setattr(consumer, "growth_base", lambda repo, ref: "base")
    monkeypatch.setattr(consumer, "first_request",
                        lambda repo, mode, ref="": {"BIBLE.md": 100 if ref else 101 if mode == grown else 50})
    with pytest.raises(AssertionError) as red:
        test_a_change_does_not_grow_the_first_request(capsys)
    assert str(red.value).count("grew by") == 1
    assert f"The first request ({grown.title()}) grew by 1 bytes (100 -> 101): BIBLE.md +1." in str(red.value)
