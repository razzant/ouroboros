"""Delivery builder for ``plan_task`` asks — pure string builders, no I/O.

What one participant receives for one ask, in this order (DESIGN §3):

1. the STABLE part (``build_stable_prompt``, the system prompt): its role in the
   council, the Plan Review Checklist section verbatim (the one home of what an
   objection is and what may hold), the reply contract, and — for a body plan — the
   constitutional pack: BIBLE.md, the Body Map, the invariants and the frozen contracts
   whole, then what the Architecture says about the files the plan declares
   (``plan_sources``), with every absence named. A packet seat gets the texts, a retrieving
   seat the same list as mandatory full reads (of their copies for a session on a managed
   work engine: ``work_engine_prompt``), both with the DESIGN navigation map. A
   non-body plan carries no Ouroboros governance and no navigation maps (owner 4.3=A);
2. the PARTICIPANT part (``participant_layout``, the user content): the task
   objective with its author (``owner_words.objective_author_line``), the owner's
   verbatim words, then the own room's conversation the delivery layer fits per seat —
   the cache-stable prefix (``plan_user_stable_len``) — then the plan:
   whole the first time this participant sees it, afterwards the delta since the
   revision it last answered about plus the current text, and before any revision no
   plan at all (a reading of the request); this ask's room snapshot facts and related
   rooms; everything said in the council since the ask this participant last answered
   in (peers' answers attributed by seat and model, the mind's messages), its OWN open
   objections to adjudicate first, the mind's message, and the attached evidence, each
   labelled by kind, with every omission named.

The reply contract (``PLAN_REPLY_CONTRACT`` / ``PLAN_REPLY_SESSION_OUTPUT_SCHEMA``) is
one JSON object ``{prose, objections[{id,text}], withdrawn[{id,why}]}``; the host never
aggregates replies and never votes. The old packet's divergent rubric copies are gone:
the checklist section is delivered, not paraphrased.
"""

from __future__ import annotations

import json
import pathlib
from collections import Counter
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence


class PlanPacketError(ValueError):
    """Typed assembly failure: a body plan's pack without its governance documents."""


PLAN_REPLY_CONTRACT = """\
Return ONE JSON object, optionally inside one code fence, and nothing after it:
{"prose": "<your reading of the plan, or of the request before any plan: questions, suggestions, agreement or disagreement with peers — free text>",
 "objections": [{"id": "<your own short stable id, e.g. o1>", "text": "<what in the plan causes which failure>"}],
 "withdrawn": [{"id": "<an id YOU raised earlier>", "why": "<why it no longer stands>"}]}
An objection is yours alone: it stands until YOU list it under "withdrawn"; an open objection of
yours that you do not mention stays open and is flagged to the author as not adjudicated. Restate
one you keep (same id, the residual in "text"). Suggestions, questions and preferences are prose and
never hold anything. You cannot withdraw another participant's objection — agree or disagree with it
in prose. If this object breaks (one unescaped quote in the prose does it), your text is passed on as written:
its objections stand when their list still reads, and nothing in it withdraws one. An answer without the
object changes nothing and is reported as unreadable.
Only replies to a stored plan revision update standing objections. A reading before any plan neither
raises nor withdraws them: put that reading in the JSON object's prose field and leave objections and
withdrawn empty; its reply remains visible as advice.
"""

# Strict structured-output providers (OpenAI strict mode) require EVERY property and reject
# an omitted optional key, so the two optional lists are required-but-nullable: a participant
# with nothing to object or withdraw sends ``null`` or ``[]`` and ``parse_reply`` reads both as
# empty. Nested objects are closed too, as strict mode demands.
PLAN_REPLY_SESSION_OUTPUT_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["prose", "objections", "withdrawn"],
    "properties": {
        "prose": {"type": "string"},
        "objections": {
            "type": ["array", "null"],
            "items": {"type": "object", "required": ["id", "text"], "additionalProperties": False,
                      "properties": {"id": {"type": "string"}, "text": {"type": "string"}}},
        },
        "withdrawn": {
            "type": ["array", "null"],
            "items": {"type": "object", "required": ["id", "why"], "additionalProperties": False,
                      "properties": {"id": {"type": "string"}, "why": {"type": "string"}}},
        },
    },
}

_ROLE = (
    "You are one independent participant of the council that weighs an INTENTION before the work "
    "starts — a plan for code, research, a deliverable, a computer-use flow or an action in the "
    "world. Before any plan exists, Ouroboros may ask how you read the request. "
    "Ouroboros authors the plan and asks you; it keeps its own judgment and answers you on the "
    "record. Judge the plan against ITS OWN domain with the evidence in front of you; say when the "
    "direction itself is wrong and what the strongest other path to the intended outcome is, with "
    "its consequence. You speak for yourself: the host never aggregates the council's replies into a "
    "verdict and nobody votes. No answer to the current ask is shown to you: others' answers to "
    "earlier asks come under THE COUNCIL SO FAR, and earlier opinions may also appear in the "
    "objective, a Reply or the room."
)

# The user content's cache-stable prefix ends where the plan begins: the objective, the
# owner's words and the room's conversation rows are byte-identical across the asks of
# one task while those rows stay the same; each capture's snapshot facts (locator, counts,
# capture time, related rooms), the plan and the council's talk follow it.
_PLAN_MARKER = "## THE PLAN"


# Whatever a body plan changes, its council reads these whole beside BIBLE: a plan can contradict an invariant or a
# frozen contract without naming it (Plan Review Checklist, "governance").
CONTRACT_CHAPTERS = ("docs/architecture/10-key-invariants.md", "docs/architecture/11-frozen-contracts-v1.md")


@dataclass(frozen=True)
class BookSource:
    """One piece of the reference books a body plan's council reads: a chapter whole or, with ``section``, a part of it."""

    path: str      # in the repository
    chapter: str   # the chapter's title: how a composed copy holds it
    text: str
    why: str
    section: str = ""
    parts: tuple = ()  # a chapter's own sections that name a declared file, for a packet too small for it whole


def _body_path(root: pathlib.Path, declared: Any) -> str:
    """A declared path as the body's repository spells it. A plan may name a file of a candidate or a clone by its full
    path: the longest tail whose folder the installed body has is that file's place in the body."""
    from ouroboros.tools.plan_evidence import _split_selector

    parts = [part for part in _split_selector(str(declared or "").strip())[0].replace("\\", "/").split("/")
             if part not in ("", ".") and not part.endswith(":")]
    tails = ["/".join(parts[at:]) for at in range(len(parts))]
    return next((tail for tail in tails if (root / tail).exists() or ("/" in tail and (root / tail).parent.is_dir())),
                "/".join(parts))


def plan_sources(root: pathlib.Path, architecture: Any, handbook: Any, manifest: Any,
                 affected_paths: Iterable[Any]) -> tuple[list[BookSource], list[BookSource], list[str]]:
    """``(contracts, chosen, unanswered)``: ``CONTRACT_CHAPTERS``; what the books say about the files a plan declares, in
    the order a small window keeps it; the declared paths they say nothing about. A file's owning chapter comes first,
    whole: the first manual ``ouroboros/domains.toml`` ``[references]`` names for it, which the host also names when a
    mind reads that file. Then the sections of other Architecture chapters that name a declared file, the match a
    packet reviewer of a change gets (``governance_context._architecture_units``). The declared paths choose, never
    the plan's prose. A book of one physical file has nothing to choose from: it is the one contract."""
    from ouroboros.tools.governance_context import _architecture_units, _mentions, _touched_names

    if architecture.legacy:
        entry = architecture.entrypoint
        return [BookSource(entry.source_path, "", entry.text, "the whole book: it is one file")], [], []
    chapters = {chapter.source_path: chapter for book in (architecture, handbook) if book is not None and not book.legacy
                for chapter in book.chapters}
    paths = [path for path in dict.fromkeys(_body_path(root, raw) for raw in affected_paths or ()) if path]
    owners = {path: next((manual for manual in (manifest.manuals_for(path) if manifest else ()) if manual in chapters), "")
              for path in paths}
    # A folder's own name is a common word ("gateway"), so only files are looked up by name.
    names = {path: _touched_names([path]) for path in paths if not (root / path).is_dir()}
    units, _skipped = _architecture_units(architecture.chapters, [group for found in names.values() for group in found],
                                          resident_selectable=False)

    def section(unit: tuple) -> BookSource:
        (is_listing, *_order), address, text, _reason = unit
        path, title = address.split("#", 1)
        named = sum(bool(_mentions(text, group)[0]) for group in names.values())
        said = "its lines name" if is_listing else "names"  # a listing gives only its lines that name a file
        return BookSource(path, chapters[path].headings[0].title, text, f"{said} {named} of the declared files",
                          "" if is_listing else title)

    sections = [section(unit) for unit in units]
    whole = [path for path, _count in Counter(filter(None, owners.values())).most_common() if path not in CONTRACT_CHAPTERS]
    chosen = [BookSource(path, chapters[path].headings[0].title, chapters[path].text,
                         f"owns {sum(owner == path for owner in owners.values())} of the declared files",
                         parts=tuple(part for part in sections if part.path == path)) for path in whole]
    chosen += [part for part in sections if part.path not in (*whole, *CONTRACT_CHAPTERS)]
    contracts = [BookSource(path, chapters[path].headings[0].title, chapters[path].text, "holds for every body plan")
                 for path in CONTRACT_CHAPTERS if path in chapters]
    return contracts, chosen, [path for path in paths if not owners[path] and not any(
        _mentions(part.text, names.get(path, ()))[0] for part in sections)]


def body_governance(system_root: Any, read_text: Callable[[pathlib.Path, str], str],
                    affected_paths: Iterable[Any] = ()) -> dict:
    """A body plan's pack sources from ONE capture, for packet and retrieving seats alike: BIBLE, the Body Map, what
    the books say about the declared files (``plan_sources``), the composed Architecture (a managed work engine's copy,
    ``work_engine_books``) and the DESIGN heading map with the text it indexes. An Architecture that cannot be assembled
    is a typed ``PlanPacketError``, never an empty pack; any other missing source is named in ``gaps``."""
    from ouroboros.code_intelligence_architecture import load_domain_manifest
    from ouroboros.context_layout import design_navigation
    from ouroboros.reference_books import body_map, compose_book, load_reference_book

    root, gaps = pathlib.Path(system_root), []
    try:
        book = load_reference_book(root, "architecture")
    except (OSError, ValueError, KeyError) as exc:
        raise PlanPacketError(f"a body plan's pack requires ARCHITECTURE.md; its book could not be assembled ({exc})"
                              ) from exc
    handbook = manifest = None
    if not book.legacy:  # a book of one physical file is carried whole: nothing to choose, no owner to look up
        try:
            handbook = load_reference_book(root, "development")
        except (OSError, ValueError, KeyError) as exc:
            gaps.append(f"The engineering handbook `docs/DEVELOPMENT.md` could not be assembled ({exc}).")
        try:
            manifest = load_domain_manifest(root)
        except (OSError, ValueError, KeyError) as exc:
            gaps.append(f"The table of owning chapters could not be read ({exc}): only sections that name a declared "
                        "file were chosen.")
        held = {chapter.source_path for chapter in book.chapters}
        gaps += [f"This body's Architecture holds no `{path}`." for path in CONTRACT_CHAPTERS if path not in held]
    contracts, chosen, unanswered = plan_sources(root, book, handbook, manifest, affected_paths)
    if unanswered:
        gaps.append("No chapter owns or names these declared paths: " + ", ".join(f"`{path}`" for path in unanswered) + ".")
    design = read_text(root, "docs/DESIGN.md") or None
    return {"bible_text": read_text(root, "BIBLE.md") or None, "architecture_text": compose_book(book) or None,
            "books_root": str(root), "contracts": contracts, "chosen": chosen, "gaps": gaps,
            "body_map": body_map(book, handbook)[0].text, "body_map_unread": body_map(book, handbook, readable=False)[0].text,
            "design_nav_map": design_navigation(design, source=str(root / "docs/DESIGN.md")), "design_text": design}


def reading_chars(pack: Mapping[str, Any]) -> int:
    """What a retrieving seat's prompt orders it to read in full, in characters."""
    return len(pack.get("bible_text") or "") + sum(
        len(source.text) for source in (*pack.get("contracts", ()), *pack.get("chosen", ())))


def fit_sources(chosen: Sequence[BookSource], tokens: Optional[int]) -> tuple[list[BookSource], list[BookSource]]:
    """``(inline, left out)`` of the chosen sources within ``tokens`` (``None``: no bound), in their order. A chapter too
    large for what is left gives its sections that name a declared file, and is itself named as left out."""
    from ouroboros.utils import estimate_tokens

    inline, left_out, queue = [], [], list(chosen)
    while queue:
        source = queue.pop(0)
        cost = estimate_tokens(source.text)
        if tokens is None or cost <= tokens:
            inline.append(source)
            tokens = None if tokens is None else tokens - cost
        else:
            left_out.append(source)
            queue[:0] = source.parts
    return inline, left_out


def _address(source: BookSource, *, books_root: str = "", composed: str = "") -> str:
    """Where a reader finds one source: its file (the reader's own separators), or its chapter in a composed copy."""
    where = f"`{composed}`, chapter \"{source.chapter}\"" if composed and source.chapter else (
        f"`{composed or (pathlib.Path(books_root).joinpath(*source.path.split('/')) if books_root else source.path)}`")
    return where + (f", section \"{source.section}\"" if source.section else "")


def _pack_reads(*, bible_locator: str, sources: Sequence[BookSource], gaps: Sequence[str], body_map: str,
                books_root: str, composed: str) -> str:
    """The pack of a seat with tools: what it reads in full, and the map for everything else."""
    rows = "".join(f"- {_address(source, books_root=books_root, composed=composed)}: {source.why}\n" for source in sources)
    beyond = (f"In your copy the whole architecture is one file, `{composed}`: a chapter begins at its title below. The "
              "other documents the map names are not on this engine; name the one you lack in your answer, and the "
              "author can attach it to the next ask." if composed else
              f"Every path below lies under `{books_root}`.")
    return ("## Governance pack (this plan touches Ouroboros's own body) — MANDATORY FULL READS\n\n"
            "You are a retrieving participant: before judging, read each of these in full with your own tools. A packet "
            "participant receives the same texts inline (same pack, same authority).\n\n"
            f"- `{bible_locator}`: the constitution\n{rows}" + "".join(f"\n{gap}\n" for gap in gaps)
            + "\nThe rest of the books is one read away. The map says what each chapter is about: open any other chapter "
            f"your judgment rests on, and say in your answer what you judged unread. {beyond}\n\n{body_map}\n\n---\n")


def _pack_texts(*, bible_text: str, inline: Sequence[BookSource], left_out: Sequence[BookSource], gaps: Sequence[str],
                body_map: str) -> str:
    """The pack of a seat without repository tools: the texts themselves, and by name everything that is not here."""
    texts = "".join(f"## {_address(source)}: {source.why}\n\n{source.text}\n\n---\n" for source in inline)
    absent = ([f"Left out of this packet for room: {'; '.join(_address(source) for source in left_out)}."] if left_out else [])
    return (f"## BIBLE.md (constitution — this plan touches Ouroboros's own body)\n\n{bible_text}\n\n---\n"
            "## What Ouroboros's books say about this plan\n\nBelow are the chapters every body plan is held to, then what "
            "the books say about the files this plan declares, then the map of everything else. A chapter the map names "
            "and this packet does not carry was not delivered: when your judgment rests on one, leave that judgment "
            "open and name the chapter in your answer; the author can attach it to the next ask.\n"
            + "".join(f"\n{line}\n" for line in (*absent, *gaps)) + f"\n---\n{texts}{body_map}\n\n---\n")


def build_stable_prompt(
    *,
    checklist_section: str,
    body: bool,
    bible_text: Optional[str] = None,
    bible_locator: str = "",
    books_root: str = "",
    composed: str = "",
    contracts: Sequence[BookSource] = (),
    chosen: Sequence[BookSource] = (),
    gaps: Sequence[str] = (),
    body_map: str = "",
    body_map_unread: str = "",
    inline_tokens: Optional[int] = None,
    governance_by_retrieval: bool = False,
    managed_session: bool = False,
    design_nav_map: Optional[str] = None,
) -> str:
    """The byte-stable part of every delivery of one plan revision (role, checklist, reply contract, the body pack).
    ``inline_tokens`` bounds what a packet carries of the chosen sources; ``composed`` is a managed work engine's one
    copy of the Architecture. A body plan without BIBLE.md or any Architecture text is a typed ``PlanPacketError``:
    the pack is never silently incomplete."""
    parts = [
        _ROLE + "\n\n"
        f"## Reply contract\n\n{PLAN_REPLY_CONTRACT}\n---\n",
    ]
    if checklist_section:
        parts.append(f"## Plan Review Checklist (verbatim from docs/CHECKLISTS.md)\n\n{checklist_section}\n\n---\n")
    else:
        parts.append("⚠️ OMISSION NOTE: Plan Review Checklist section not supplied by the host.\n\n---\n")
    if body:
        if not bible_text:
            raise PlanPacketError("a body plan's pack requires BIBLE.md; none supplied")
        if not body_map or not (contracts or chosen or gaps):
            raise PlanPacketError("a body plan's pack requires ARCHITECTURE.md; none supplied")
        if governance_by_retrieval and not managed_session:
            parts.append(_pack_reads(
                bible_locator=bible_locator or str(pathlib.Path(books_root) / "BIBLE.md"), sources=(*contracts, *chosen),
                gaps=gaps, body_map=body_map_unread if composed else body_map, books_root=books_root, composed=composed))
        else:
            inline, left_out = fit_sources(chosen, inline_tokens)
            parts.append(_pack_texts(bible_text=bible_text, inline=(*contracts, *inline), left_out=left_out, gaps=gaps,
                                     body_map=body_map_unread))
        if design_nav_map:
            parts.append("\n" + design_nav_map + "\n")
            parts.append(
                "The work engine cannot read the serving checkout. Use attached DESIGN sections and name any gaps.\n"
                if managed_session else
                "Read relevant original DESIGN sections with your own tools.\n" if governance_by_retrieval else
                "This participant has no repository tools: relevant DESIGN text must be attached as evidence; "
                "a heading map is not those excerpts.\n"
            )
    return "\n".join(parts)


# A managed work engine never reads the serving checkout: a body plan's session seat there reads these copies of the
# ask's own capture, placed with its other sources (``plan_dialogue.session_copies``).
WORK_ENGINE_BOOKS = {"bible_text": "BIBLE.md", "architecture_text": "ARCHITECTURE.md", "design_text": "DESIGN.md"}


def work_engine_books(capture: Mapping[str, Any]) -> dict:
    """The capture's BIBLE, composed Architecture and DESIGN text, by the name of the file the work engine reads."""
    return {name: str(capture[key]).encode("utf-8") for key, name in WORK_ENGINE_BOOKS.items() if capture.get(key)}


def work_engine_prompt(capture: Mapping[str, Any], placed: Mapping[str, str]) -> str:
    """A managed session seat's stable part from the ask's one capture (``plan_ask.stable_prompts``): a retrieving
    seat's, naming the copies ``placed`` maps (``work_engine_books``'s names to where the engine reads them), whose
    DESIGN map indexes its copy. While any book is unplaced (a preview, a failed copy), the books stay inline, which its
    transport pages, and DESIGN is navigation only: no file of the serving checkout is named for reading."""
    from ouroboros.context_layout import design_navigation

    design, books = capture.get("design_text"), work_engine_books(capture)
    fields = {key: value for key, value in capture.items() if key not in ("design_text", "architecture_text")}
    if books and all(placed.get(name) for name in books):
        return build_stable_prompt(
            **{**fields, "bible_locator": placed["BIBLE.md"], "composed": placed["ARCHITECTURE.md"],
               "design_nav_map": design_navigation(design, source=placed.get("DESIGN.md") or "docs/DESIGN.md")},
            body=True, governance_by_retrieval=True)
    navigation = design_navigation(design, source="docs/DESIGN.md", disclosure="Navigation only.")
    return build_stable_prompt(**{**fields, "design_nav_map": navigation}, body=True, managed_session=True)


def _cell(value: Any) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", " ")


def _evidence_author(item: Mapping[str, Any]) -> str:
    """Whose words an attachment carries, by the kind its resolver recorded (``plan_evidence``)."""
    kind = str(item.get("kind") or "")
    if kind == "task":
        task_id = str(item.get("locator") or "").split(":", 1)[-1].split("::", 1)[0].strip()
        return f"the result of Ouroboros's task {task_id} with host facts about it"
    if kind == "chat":
        return "room rows, each signed with its author"
    return "file content; its author is not attested by the host"


DENIED_ATTACH_HINT = ("Settings and runtime files outside your own task stores cannot be attached directly. Use "
                      "task:<id> for a helper's saved result, chat:<id> for dialogue, or a readable file in your own "
                      "task_drive/artifact_store or workspace for other evidence.")


def omission_hint(omissions: Sequence[Mapping[str, Any]]) -> str:
    """What to attach instead, once per list, when a locator met a deny root (``denied_path``); the code and the
    deny itself are unchanged. Both renders print it: the author's read (``plan_review.render_record``) and the
    participant's packet (``render_evidence``)."""
    return DENIED_ATTACH_HINT if any(o.get("reason") == "denied_path" for o in omissions) else ""


def render_evidence(manifest: Mapping[str, Any], *, delivery: str = "packet", managed_preview: bool = False) -> str:
    """Label evidence by whose words it carries and name gaps or pending managed placement."""
    declared = list(manifest.get("declared") or [])
    if not declared and not manifest.get("omissions"):
        return "(nothing attached)\n"
    lines: list[str] = []
    for item in manifest.get("attached") or []:
        redacted = ", secrets_redacted=true" if item.get("secrets_redacted") else ""
        ref = item.get("ref") if isinstance(item.get("ref"), Mapping) else None
        exact = item.get("exact_ref") if isinstance(item.get("exact_ref"), Mapping) else None
        scope = "explicit selection" if item.get("selector") else "whole file"
        reader = {
            "native": f"Read retained bytes with read_file(root='artifact_store', path='{(ref or {}).get('path')}')."
            if exact is None else "They hold CR, which read_file shows as LF: read their exact view with read_file("
            f"root='artifact_store', path='{exact.get('path')}'), one JSON string literal per line (view line N is "
            "retained line N); the decoded literals, joined, are the retained bytes.",
            # A managed session reads its work-engine copy; the dry run has not placed it yet.
            "session": f"Not in your session ({item['session_gap']}): ask for ranges of it in the next ask (offsets "
                       "relative to these retained bytes)." if item.get("session_gap") else
                       "Work-engine copy pending (preview before source placement)."
                       if managed_preview and not item.get("session_file") else
                       f"Read `{item.get('session_file') or item.get('file')}` if reachable in your session; otherwise "
                       "report the gap.",
            "checking": "Use the retained attachment address in your checking instructions, not the original locator.",
            "packet": f"No file tools: ask for ranges of `{item.get('file')}` in the next ask "
                      "(offsets relative to these retained bytes).",
        }[delivery]
        retained = (f"Retained {scope}: {ref['size']} bytes, sha256={ref['sha256']}. {reader}\n"
                    if ref else "")
        selection = (f", selection_bytes={item.get('selection_bytes')}, selection_sha256={item.get('selection_sha256')}"
                     if item.get("selector") else "")
        lines.append(
            f"### {item.get('locator')} (kind={item.get('kind')}, sha256={item.get('sha256')}, "
            f"bytes={item.get('bytes')}, attached_bytes={item.get('attached_bytes')}{selection}{redacted})\n"
            f"Carries: {_evidence_author(item)}.\n{retained}"
            f"----- BEGIN {item.get('locator')} -----\n{item.get('text') or ''}\n"
            f"----- END {item.get('locator')} -----\n"
        )
    omissions = list(manifest.get("omissions") or [])
    lines.append("### OMISSIONS (every absence named)\n")
    if omissions:
        lines.append("| locator | reason |\n|---|---|")
        lines.extend(f"| {_cell(o.get('locator'))} | {_cell(o.get('reason'))} |" for o in omissions)
        lines.append("")
        hint = omission_hint(omissions)
        if hint:
            lines.append(hint + "\n")
    else:
        lines.append("none\n")
    return "\n".join(lines)


def evidence_delivery(slot: Any) -> str:
    from ouroboros.review_checking import writable_seat
    from ouroboros.tools.plan_review_runtime import slot_is_session, slot_retrieves

    if slot_is_session(slot):
        return "checking" if writable_seat(slot) else "session"
    return "native" if slot_retrieves(slot) else "packet"


def _json_block(payload: Any) -> str:
    return "```json\n" + json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n```"


def _no_prose(revision: Mapping[str, Any]) -> str:
    lost = revision.get("plan_unavailable")
    return f"(its text could not be read back: {lost})" if lost else "(no prose yet)"


def render_revision(revision: Mapping[str, Any]) -> str:
    """One revision, whole: goal, done_when, affected paths, body flag, prose."""
    done_when = [{k: v for k, v in row.items()} for row in revision.get("done_when") or []]
    body = "yes" if revision.get("body") else "no"
    return (
        f"Revision {revision.get('n')} (recorded {revision.get('ts') or '?'}; changes Ouroboros's own body: {body}"
        + (f" — {revision.get('body_note')}" if revision.get("body_note") else "") + ")\n\n"
        f"### Goal\n\n{str(revision.get('goal') or '').strip() or '(none stated)'}\n\n"
        "### done_when (what acceptance will judge; id · claim · how it will be shown)\n\n"
        + (_json_block(done_when) if done_when else "(none stated yet)") + "\n\n"
        "### affected_paths (files the work will change; [] = none)\n\n"
        + _json_block(list(revision.get("affected_paths") or [])) + "\n\n"
        f"### Plan\n\n{str(revision.get('plan') or '').strip() or _no_prose(revision)}\n"
    )


def render_delta(delta: Mapping[str, Any], *, reader: str = " (the revision you last answered about)") -> str:
    lines = [f"Changes since revision {delta.get('from')}{reader}:"]
    if delta.get("goal_changed"):
        lines.append("- the goal changed")
    for row in delta.get("done_when_added") or []:
        lines.append(f"- done_when added: {row.get('id')} — {row.get('claim')}" + (f" (shown by: {row.get('support')})" if row.get("support") else "")
                     + (f" (surface: {row['surface']})" if row.get("surface") else ""))
    for row in delta.get("done_when_removed") or []:
        lines.append(f"- done_when removed: {row.get('id')} — {row.get('claim')}")
    for row in delta.get("done_when_reworded") or []:
        before, after = row.get("before") or {}, row.get("after") or {}
        lines.append(f"- done_when reworded: {row.get('id')}: «{before.get('claim')}» → «{after.get('claim')}»"
                     + (f"; shown by «{before.get('support')}» → «{after.get('support')}»" if before.get("support") != after.get("support") else "")
                     + (f"; surface: {after.get('surface') or 'none'}" if before.get("surface") != after.get("surface") else ""))
    for path in delta.get("affected_paths_added") or []:
        lines.append(f"- affected path added: {path}")
    for path in delta.get("affected_paths_removed") or []:
        lines.append(f"- affected path removed: {path}")
    if delta.get("body_changed"):
        lines.append("- whether the plan changes Ouroboros's own body changed")
    if delta.get("plan_previous_unavailable"):
        lines.append("- that revision's prose is no longer inline and its retained source could not be read "
                     f"({delta['plan_previous_unavailable']}); it was not diffed")
    elif delta.get("plan_changed"):
        lines.append("- the plan prose changed:\n```diff\n" + "\n".join(delta.get("plan_diff") or []) + "\n```")
    if len(lines) == 1:
        lines.append("- nothing in the recorded fields changed")
    return "\n".join(lines) + "\n"


def _render_reply(entry: Mapping[str, Any]) -> str:
    from ouroboros.review_execution_projection import plan_reply_name

    who = plan_reply_name(entry)
    status = str(entry.get("status") or "")
    if status != "answered":
        detail = str(entry.get("error") or entry.get("parse_error") or entry.get("not_dispatched_reason") or "")
        return f"- {who}: {status}" + (f" — {detail}" if detail else "")
    reply = entry.get("reply") or {}
    lines = [f"- {who} answered:"]
    prose = str(reply.get("prose") or "").strip()
    omitted = reply.get("prose_omitted")
    if prose:
        lines.append("  " + prose.replace("\n", "\n  "))
    elif isinstance(omitted, dict):  # the index moved the prose out; the retained source did not fit or could not be read
        why = {"too_large": "larger than one attachment", "unreadable": "its retained source could not be read"}.get(
            str(omitted.get("reason") or ""), "no retained source")
        lines.append(f"  (prose not delivered: {omitted.get('chars') or '?'} chars, {why}"
                     + (f"; retained at {omitted['address']}" if omitted.get("address") else "") + ")")
    elif not reply.get("prose_inline", True):
        lines.append("  (prose not inline: moved to its retained source, not delivered here)")
    for item in reply.get("objections") or []:
        lines.append(f"  objection {item.get('id')}: {item.get('text')}")
    for item in reply.get("withdrawn") or []:
        lines.append(f"  withdrew {item.get('id')}: {item.get('why')}")
    for item in reply.get("ignored") or []:  # a malformed item the host skipped, named so nobody counts it as said
        lines.append(f"  (ignored malformed {item.get('key')}[{item.get('index')}]"
                     + (f" id {item.get('id')!r}" if item.get("id") else "") + f": {item.get('reason')})")
    if len(lines) == 1:
        lines.append("  (no prose, no objection, no withdrawal)")
    return "\n".join(lines)


def failure_tag(participant: Mapping[str, Any]) -> str:
    """A failed seat by its TYPED facts — the code, the reset instant, the engine's reported
    sentence — never the raw error prose with its retry coach (BIBLE P5: the host puts no
    engine template in the mind's or the owner's mouth); the one owner of that line for the
    read view and the progress line alike. A row that reported nothing typed keeps a bounded
    first line of the error."""
    from ouroboros.utils import truncate_review_artifact

    code = str(participant.get("failure_code") or "")
    cause = str(participant.get("reported_cause") or "")
    reset = str(participant.get("reset_at") or "")
    tag = "failed" + (f"[{code}]" if code else "")
    if cause:
        tag += f' — reported cause: "{cause}"'
    elif participant.get("error"):
        first_line = str(participant["error"]).strip().splitlines()[0] if str(participant["error"]).strip() else ""
        tag += " — " + truncate_review_artifact(first_line, limit=160)
    if reset:
        tag += f" (reset at {reset})"
    return tag


def render_cross_talk(asks: Sequence[Mapping[str, Any]], *, seat_id: str) -> str:
    """Everything said in the council in ``asks`` (the ones since this participant last
    answered, preceded by earlier asks' replies that settled after its last delivery,
    marked ``late_replies``), attributed by seat and model; the participant's own replies
    are not repeated to it."""
    if not asks:
        return ""
    from ouroboros.plan_record import ask_subject

    sections = []
    for ask in asks:
        head = f"### Ask {ask.get('ask_id')} (about {ask_subject(ask.get('revision'))}, {ask.get('ts') or '?'})"
        if ask.get("late_replies"):
            head += " — answers that arrived after your last delivery"
        message = str(ask.get("message") or "").strip()
        lines = [head, f"Ouroboros asked: {message}" if message else "Ouroboros asked for a review."]
        for participant in ask.get("participants") or []:
            if str(participant.get("seat_id") or "") == seat_id:
                continue
            lines.append(_render_reply(participant))
        sections.append("\n".join(lines) + "\n")
    return "\n".join(sections)


def render_own_objections(objections: Sequence[Mapping[str, Any]], *, reading: bool = False) -> str:
    """This participant's open objections; a reading (before any plan) cannot withdraw or restate them."""
    from ouroboros.plan_record import ask_subject

    if not objections:
        return "You have no open objection.\n" if reading else "You have no open objection on this plan.\n"
    lines = [("They stand as they are: a reading before any plan neither withdraws nor restates them; a reply to a plan "
              "revision does.\n") if reading else
             ("Adjudicate these FIRST: list each under \"withdrawn\" with why, or restate it with what is still missing. "
              "One you do not mention stays open and is flagged as not adjudicated.\n")]
    for item in objections:
        flag = " (flagged: not adjudicated in your last reply)" if item.get("not_adjudicated") else ""
        where = ("your blocking finding in this task's previous plan review, imported"
                 if item.get("legacy") else f"raised in ask {item.get('raised_in')} about {ask_subject(item.get('revision'))}")
        lines.append(f"- {item.get('id')} ({where}){flag}: {item.get('text')}")
    return "\n".join(lines) + "\n"


def participant_layout(
    *,
    objective: str,
    owner_words: str,
    dialogue_section: str,
    revision: Optional[Mapping[str, Any]],
    delta: Optional[Mapping[str, Any]],
    cross_talk: str,
    own_objections: Sequence[Mapping[str, Any]],
    message: str,
    evidence_section: str,
    first_time: bool,
    objective_author: str = "",
    snapshot_section: str = "",
) -> tuple[str, tuple[int, int]]:
    """One participant's user content for one ask (see the module docstring for the order) and its room seams:
    the offsets where this assembly put ``dialogue_section`` and the section after the plan (``snapshot_section``).
    A seat's fit fills the room at those seams (``plan_dialogue.fit_dialogue_view``), so an objective, a plan or
    evidence that quotes an earlier brief's room sections stays as quoted.
    ``objective_author`` is static per task, so it rides the cache-stable prefix; a reading
    (``revision=None``) says so after the plan marker, where everything changes per ask, and
    so does ``snapshot_section`` (``plan_dialogue.render_dialogue``: what each capture changes)."""
    if revision is None:
        plan = "No plan yet: Ouroboros asks how you read the request before it writes one.\n"
    else:
        plan = ("You see this plan for the first time; it follows whole.\n\n" if first_time or not delta or delta.get("first")
                else render_delta(delta) + "\nThe current text follows whole.\n\n") + render_revision(revision)
    head = ["## TASK OBJECTIVE\n\n" + (objective or "(none declared)")
            + (f"\n\nThe objective above: {objective_author}." if objective_author else "") + "\n",
            *([owner_words + "\n"] if str(owner_words or "").strip() else [])]
    sections = [
        *head,
        dialogue_section,
        _PLAN_MARKER + "\n\n" + plan,
        *([snapshot_section] if snapshot_section else []),
        "## THE COUNCIL SO FAR (since the ask you last answered in)\n\n"
        + (cross_talk if cross_talk else (f"Nothing yet: this is the first ask{' on this plan' if revision is not None else ''}.\n"
                                          if first_time else "Nothing was said since your last answer.\n")),
        "## YOUR OPEN OBJECTIONS\n\n" + render_own_objections(own_objections, reading=revision is None),
        "## WHAT OUROBOROS ASKS YOU NOW\n\n"
        + (str(message or "").strip() or f"(no message beyond the {'plan' if revision is not None else 'request'} itself)") + "\n",
        "## ATTACHED EVIDENCE\n\n" + evidence_section,
    ]
    starts = [0, *accumulate(len(section) + 1 for section in sections)]  # each section's offset in the joined text
    return "\n".join(sections), (starts[len(head)], starts[len(head) + 2])


def plan_user_stable_len(user_content: str) -> int:
    """Byte offset where the cache-stable prefix ends: everything before the plan
    (objective, owner words, the room's conversation rows) is byte-identical while that
    conversation is unchanged; the snapshot facts, the plan and the council's talk change
    between asks."""
    index = str(user_content or "").find(_PLAN_MARKER)
    return index if index > 0 else 0


def frame_send_holds(participants: Sequence[Mapping[str, Any]], custody: Mapping[str, str]) -> dict[str, Mapping[str, Any]]:
    """Recorded holds that could still affect this frame; an actual result takes precedence."""
    from ouroboros.plan_record import HELD_BEFORE_SEND, awaits_dispatch, recorded_send_hold

    return {sid: p for p in participants if (sid := str(p.get("seat_id") or "")) and awaits_dispatch(p)
            and (custody.get(sid) == HELD_BEFORE_SEND or not custody.get(sid) and recorded_send_hold(p))}


def settled_frame(ask_id: str, participants: Sequence[Mapping[str, Any]], objections: Sequence[Mapping[str, Any]],
                  custody: Optional[Mapping[str, str]] = None, *, hold_handoffs: Optional[Mapping[str, str]] = None) -> str:
    """The mailbox frame when the counted council finishes: who answered,
    who could not be read, who failed — and a seat whose outcome is UNKNOWN (custody lost, or
    the dispatch lost after the hand-off) is named as unresolved (neither a failure nor a
    reply), never counted as settled; a new ask to it may pay twice. ``custody`` is the wave
    as custody settled it. A hold can outlive its truth in either snapshot: the exact
    START answers for the handoff, and a read gap leaves the refusal as history."""
    from ouroboros.delegate_invocation import HANDOFF_ENTERED, HANDOFF_UNSENT
    from ouroboros.plan_record import HELD_BEFORE_SEND
    from ouroboros.review_custody import RELEASED_UNRESOLVED

    recorded = {str(p.get("seat_id") or "?"): p for p in participants}
    answered = sum(1 for p in participants if p.get("status") == "answered")
    unread = sum(1 for p in participants if p.get("status") == "unparseable")
    failed = sum(1 for p in participants if p.get("status") == "failed")
    unsent = sum(1 for p in participants if p.get("status") == "not_dispatched")
    handoffs = hold_handoffs if hold_handoffs is not None else dict.fromkeys(frame_send_holds(participants, custody or {}), "")
    unsent_holds = [sid for sid, state in handoffs.items() if state == HANDOFF_UNSENT]
    earlier_holds = [sid for sid, state in handoffs.items() if not state]
    entered_retries = [sid for sid, state in handoffs.items() if state == HANDOFF_ENTERED]
    unresolved = [sid for sid, p in recorded.items() if p.get("status") == "pending" and p.get("unresolved")]
    unresolved += [sid for sid, state in (custody or {}).items() if state == RELEASED_UNRESOLVED and sid not in unresolved
                   and (sid not in recorded or recorded[sid].get("status") == "pending")]
    held = [sid for sid, state in (custody or {}).items() if state and state not in {RELEASED_UNRESOLVED, HELD_BEFORE_SEND}
            and (sid not in recorded or (recorded[sid].get("status") == "pending" and not recorded[sid].get("unresolved")))]
    waiting = [sid for sid, p in recorded.items() if p.get("status") == "pending" and sid not in unresolved and sid not in held
               and sid not in handoffs]
    advisers = [sid for sid in waiting if not recorded[sid].get("owner_marked")]
    waiting = [sid for sid in waiting if recorded[sid].get("owner_marked")]
    own = [o for o in objections if o.get("ask_id") == ask_id]

    def refusal_names(seats: Sequence[str]) -> str:
        return ", ".join(f"{sid} [{code}]" if (code := recorded[sid].get("failure_code")) else sid for sid in seats)

    head = (f"Plan ask {ask_id}: counted participants settled" if (advisers or handoffs) and not waiting
            else f"Plan ask {ask_id}: every participant settled" if not unresolved and not waiting and not advisers and not held
            else f"Plan ask {ask_id}: custody has nothing more to deliver")
    return (f"{head} — {answered} answered" + (f", {unread} unreadable" if unread else "") + (f", {failed} failed" if failed else "")
            + (f", {unsent} not sent" if unsent else "")
            + (f", held before sending ({refusal_names(unsent_holds)}: start was still unsent when checked; "
               "repeat the same choice once allowed if it is still held)" if unsent_holds else "")
            + (f", prior attempt held before sending ({refusal_names(earlier_holds)}: current handoff not confirmed; "
               "check plan_task() and reuse the same choice if still held)" if earlier_holds else "")
            + (f", retry handoff recorded ({', '.join(entered_retries)}: read plan_task() for the outcome)" if entered_retries else "")
            + (f", {len(unresolved)} unresolved ({', '.join(unresolved)}: outcome unknown — neither a failure nor a reply; nothing waits on it, "
               "a new ask may pay twice)" if unresolved else "")
            + (f", {len(held)} settled in custody but not yet in the plan record ({', '.join(held)}: plan_task() collects them at $0)"
               if held else "")
            + (f", {len(waiting)} still owed ({', '.join(waiting)})" if waiting else "")
            + (f"; advisers still working: {', '.join(advisers)} (not counted; replies land in the plan record; "
               "plan_task() reads them; no further notice)" if advisers else "")
            + (f"; {len(own)} open objection{'' if len(own) == 1 else 's'} from this ask" if own else "; no open objection from this ask")
            + ". plan_task() reads the answers.")
