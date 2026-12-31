"""Single source of truth for AGENT-context size budgets.

These govern the size of Ouroboros's OWN working context: the main-loop
assembled prompt and the typed context-reclaim request/receipt contract.

They are deliberately SEPARATE from the REVIEW-prompt budget family
(``ouroboros.tools.review_helpers.REVIEW_PROMPT_TOKEN_BUDGET`` and the
``ouroboros.tools.scope_window`` window constants), which sizes reviewer
prompts, not the agent's own context. Merging the two would couple unrelated
concerns and is explicitly avoided.

Constants, frozen context-reclaim records, and pure classification helpers
only. This module must stay import-pure: no imports from ``ouroboros.llm``,
``ouroboros.loop*``, or any other runtime module, so every seam can import
the shared vocabulary without cycles.

Char-based guards assume the ~chars/4 estimate (``ouroboros.utils.estimate_tokens``);
the comments give the approximate token equivalents.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Literal, Mapping, Optional, Tuple

from ouroboros.recorded_text import display_text, has_surrogate, sha256_recorded
from ouroboros.tool_capabilities import TOOL_MEDIA_REFS_KEY as TOOL_MEDIA_REFS_KEY

# Canonical host-row classification; physical requests omit this top-level metadata.
HOST_CONTEXT_KIND_KEY = "_host_context_kind"

# Provenance is typed at delivery, never inferred from text (17.10.2026: a one-letter owner
# answer "A" matched every host row as a substring and shielded 94k tokens of obsolete
# state). A row of the owner's or a principal's inbound words carries ``OWNER_WORDS_KIND``;
# Ouroboros's outward words carry ``owner_dialogue``. Such rows are their own rows, never
# merged with other content, and no host or helper rewrite takes them.
OWNER_WORDS_KIND = "owner_words"
OWNER_ROW_KINDS = frozenset({OWNER_WORDS_KIND, "owner_dialogue"})
REPLY_CITATION_KIND = "reply_citation"  # Context immediately before the owner words that select it, not owner speech.
PROGRAM_HISTORY_KIND = "program_history"  # Selected conversation memory, not an independently foldable turn.
# The host's facts beside my human's words reaching running work (``return_facts``): one line of that run, never a word.
RETURN_FACTS_KIND = "return_facts"
QUOTE_HANDLES_KIND = "owner_quote_handles"  # the turn's held quote handles (``loop_round_limits``): host state

# Bind a host row to its source. If the source needs escaping, a second digest checks
# that the visible row is intact without giving a literal lookalike its identity.
HOST_TEXT_SHA_KEY = "_host_text_sha256"
HOST_DISPLAY_SHA_KEY = "_host_display_sha256"
REPLY_SOURCE_SHA_KEY = "_reply_source_sha256"  # A selection depends on this exact full-source host row.
OWNER_REPLY_CITATION_KEY = "_owner_reply_citation"  # True on a REPLY_CITATION_KIND row belonging to an owner's Reply.
OWNER_INPUT_STAMP_KEY = "_held_owner_input"  # My human's rendered input: its full source row and addressed standing.
START_BOUND_KEY = "_completes_start"  # A return's row completes this start (``start_lease.KeptStart``).
# Left on an assistant row whose native receipt a route change discarded. True: its replay was unconsumed, so the
# exchange stays whole. "partial": the reply showed more than the row holds, so the row alone proves nothing.
NATIVE_TOOL_FOLD_HOLD_KEY = "_native_tool_fold_hold"
NATIVE_VISIBLE_SOURCE_KEY = "_native_visible_source"
FACTS_DELTA_KEY = "_facts_delta_state"  # Structured static-facts baseline bound to an intact context-facts row (5A).
# Provenance of the outer row only: every send copy, estimate and compact view drops these there, never inside native
# payloads, schemas or tool arguments, where same-named fields stay opaque.
ROW_ONLY_HOST_KEYS = frozenset({HOST_DISPLAY_SHA_KEY, REPLY_SOURCE_SHA_KEY, OWNER_REPLY_CITATION_KEY, OWNER_INPUT_STAMP_KEY, START_BOUND_KEY,
                                NATIVE_TOOL_FOLD_HOLD_KEY, NATIVE_VISIBLE_SOURCE_KEY, FACTS_DELTA_KEY,
                                TOOL_MEDIA_REFS_KEY})


def bound_host_row(kind: str, text: str, *, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """A typed host row. Other rows can refer to its original text by ``HOST_TEXT_SHA_KEY``."""
    visible = display_text(text)
    row: Dict[str, Any] = {"role": "user", HOST_CONTEXT_KIND_KEY: kind, "content": visible,
                           HOST_TEXT_SHA_KEY: sha256_recorded(text)}
    if visible != text:
        row[HOST_DISPLAY_SHA_KEY] = sha256_recorded(visible)
    if extra:
        row.update(extra)
    return row


def host_row_intact(row: Any) -> bool:
    """Whether ``row`` is still exactly the host state it was produced as."""
    content = row.get("content") if isinstance(row, dict) else None
    return (isinstance(content, str) and not has_surrogate(content) and not row.get("tool_calls")
            and isinstance(digest := row.get(HOST_TEXT_SHA_KEY), str)
            and row.get(HOST_DISPLAY_SHA_KEY, digest) == sha256_recorded(content))


def append_reply_citation(messages: list, text: str, *, owner: bool = False, also: str = "") -> Dict[str, Any]:
    """Append a ``REPLY_CITATION_KIND`` host row bound to ``text`` and marked whose Reply it serves
    (``OWNER_REPLY_CITATION_KEY``: True for my human's, False for an agent note's), unless a row of that kind bound to
    the same text (or to ``also``, the same words under another heading) is still in ``messages`` exactly as produced
    (marked my human's too when ``owner``); the row that holds the text either way (its binding names it)."""
    row = bound_host_row(REPLY_CITATION_KIND, text, extra={OWNER_REPLY_CITATION_KEY: owner})
    bound = {row[HOST_TEXT_SHA_KEY]}
    if also:
        bound.add(sha256_recorded(also))
    for old in messages:
        if (old.get(HOST_CONTEXT_KIND_KEY) == REPLY_CITATION_KIND
                and old.get(HOST_TEXT_SHA_KEY) in bound and host_row_intact(old)):
            if owner:
                old[OWNER_REPLY_CITATION_KEY] = True
            return old
    messages.append(row)
    return row


# The host's rows that carry what my human's words select or hold, beside those words: a Reply's cited row, passage
# or source and the held quote handles. While the words stand they stand too (``owner_context_rows``).
OWNER_CONTEXT_KINDS = frozenset({REPLY_CITATION_KIND, QUOTE_HANDLES_KIND})


def owner_context_rows(messages: Any) -> set:
    """Positions of the ``OWNER_CONTEXT_KINDS`` rows that belong to my human's words, by typed host key (never
    position or text): any ``REPLY_CITATION_KIND`` row stamped ``OWNER_REPLY_CITATION_KEY`` True (intact when
    text-bound; ``reply_source`` marks every row of my human's Replies, False an agent note's) or unstamped and naming a
    source (``REPLY_SOURCE_SHA_KEY``: a selection an earlier version saved, whose author it did not record), the intact
    source such a row names and the newest intact quote-handles row, the current map. ``context_compaction``'s
    ``owner_protected_unit_ids`` keeps these whole as it keeps the words: a fold must never take the row those words
    name and leave the words alone."""
    rows = [row if isinstance(row, dict) else {} for row in messages or ()]
    owned, sources, handles = set(), set(), None
    for i, row in enumerate(rows):
        kind = row.get(HOST_CONTEXT_KIND_KEY)
        if kind == QUOTE_HANDLES_KIND and host_row_intact(row):
            handles = i
        if (kind == REPLY_CITATION_KIND and row.get(OWNER_REPLY_CITATION_KEY, REPLY_SOURCE_SHA_KEY in row) is True
                and (HOST_TEXT_SHA_KEY not in row or host_row_intact(row))):
            owned.add(i)
            if sha := row.get(REPLY_SOURCE_SHA_KEY):
                sources.add(sha)
    owned.update(i for i, row in enumerate(rows) if row.get(HOST_CONTEXT_KIND_KEY) == REPLY_CITATION_KIND
                 and row.get(HOST_TEXT_SHA_KEY) in sources and host_row_intact(row))
    return owned | ({handles} if handles is not None else set())


def over_target_cue(*, input_only: bool, compact_callable: bool, window_capped: bool = False) -> str:
    """Factual 1A meaning clause for crossing a mode's economic target (never coercive, never a gate).
    Leads with a call that actually folds; constant per state because the latch compares rendered text."""
    fold = ("compact_context(working_note=..., keep_last_n=N) folds finished stages into a note with exact addresses, "
            "keeping the newest N tool units raw (inspect=true lists units first); owner words, outward dialogue, new "
            "arrivals and kept tail stay whole")
    if not input_only:
        return fold if compact_callable else ""
    base = ("Low's 250K target is capped by this window; the host evicts nothing for it" if window_capped
            else "this mode's input target is economy, not a limit: the host evicts nothing for it")
    return f"{fold}. {base[0].upper()}{base[1:]}" if compact_callable else base


def delta_segment(parts: list, carried: Dict[str, str], delta_state: Dict[str, Any], key: str, value: str,
                  *, shown: Optional[str] = None, gloss: str = "", gloss_key: str = "") -> None:
    """5A unified delta rule: emit a fact only when it differs from the intact baseline still in view;
    an explanatory gloss rides the first row in this baseline where its fact is emitted (and restores if retired)."""
    gkey = f"gloss:{gloss_key or key}"
    missing_gloss = bool(gloss) and gkey not in carried
    if carried.get(key, "") != value or missing_gloss:
        text = value if shown is None else shown
        if missing_gloss:
            text = f"{text}{gloss}"
            delta_state[gkey] = "1"
        if text:
            parts.append(text)
        delta_state[key] = value


def with_gloss(carried: Optional[Dict[str, str]], delta_state: Optional[Dict[str, Any]],
               key: str, text: str, gloss: str) -> str:
    """Attach a producer's explanatory gloss once per intact baseline when this moving fact first appears."""
    if not text or not gloss:
        return text
    if carried is None or delta_state is None:
        return f"{text}{gloss}"
    gkey = f"gloss:{key}"
    if gkey in carried:
        return text
    delta_state[gkey] = "1"
    return f"{text}{gloss}"


PLANNED_REPLY_CAP_PREFIX = "planned reply cap "
FIT_RESERVE_PREFIX = "fit reserve "
_REPLY_FACT_PREFIXES = (PLANNED_REPLY_CAP_PREFIX, "reply reservation ")
_FIT_RESERVE_PREFIXES = (FIT_RESERVE_PREFIX, "reply floor ")
_FACTS_SEG_PREFIXES = (
    "round ", "mode ", "model ", "window evidence: ", "window ", "memory: ", "memory ", "Max room ",
    "my other conversations ", "target ", "target room ", "input ", *_REPLY_FACT_PREFIXES, "predicted free ",
    "free unknown", "over target ", "largest by kind ", "own notes ", "foldable tool turns ",
    "previous usable input cache ", "cache ",
    "last response ", "history changes ", "images in view ", "before this round's size pass", "own ", "cumulative ",
    "shared wallet: ", "shared wallet ", "hard tree cap ", "in-task cost ceiling ",
    "task tree spend ", "whole-work group spend ", "quota ", "Main room ", "cached catalog tariff ",
    "tariff ", "time sampled ", "elapsed ", "waited ", "observed tool results ", "self-authored focus",
    "own focus", "FINAL ANSWER", "nanny", "time and nanny", "Earlier ", "earlier ", "superseded ",
)
_QUOTABLE_FACTS_SEGMENTS = ("model ", "self-authored focus", "own focus")


def _split_facts_segments(body: str) -> list[str]:
    """Fallback splitter for legacy ``[CONTEXT_FACTS]`` headers lacking structured ``FACTS_DELTA_KEY``."""
    segs: list[str] = []
    for piece in body.split(" | "):
        if segs and segs[-1].startswith(_QUOTABLE_FACTS_SEGMENTS) and not piece.startswith(_FACTS_SEG_PREFIXES):
            segs[-1] = f"{segs[-1]} | {piece}"
        else:
            segs.append(piece)
    return segs


def facts_delta_baseline(messages: Any) -> Tuple[Dict[str, str], bool, str]:
    """Read the static baseline and over-target state from intact delivered ``[CONTEXT_FACTS]`` rows in view.

    Prefers structured ``FACTS_DELTA_KEY`` host metadata (immune to multiline citations and producer wording)
    with a fallback to header parsing for synthetic/legacy rows. Resets after any compaction capsule,
    host-state retirement, view renewal, physical cut, or pause/sleep resume notice so the next facts row
    re-emits the full static baseline and re-arms the 1A over-target cue.
    Returns ``(carried_static, over_target_active, over_target_cue_shown)``.
    """
    from ouroboros.context_compaction import _capsule_metadata

    carried: Dict[str, str] = {}
    over_active, cue_shown = False, ""
    for row in messages or ():
        if not isinstance(row, dict):
            continue
        kind = str(row.get(HOST_CONTEXT_KIND_KEY) or "")
        content = row.get("content")
        resumed = (row.get("role") == "user" and isinstance(content, str)
                   and content.startswith(("[SYSTEM NOTICE]\nThis task continued from its ",
                                           "[SYSTEM NOTICE]\nYou slept")))
        if (_capsule_metadata(row)[0] or resumed
                or kind in {"ouroboros_host_state_retired", "ouroboros_view_renewal", "context_physical_cut"}):
            carried.clear()
            over_active, cue_shown = False, ""
            continue
        if kind != "ouroboros_context_facts" or not host_row_intact(row):
            continue
        structured = row.get(FACTS_DELTA_KEY)
        if isinstance(structured, Mapping):
            for key, raw in structured.items():
                if key in {"over_target_active", "over_target_cue_shown"}:
                    continue
                carried[str(key)] = "" if raw is None else str(raw)
            if "over_target_active" in structured:
                over_active = bool(structured.get("over_target_active"))
                if not over_active:
                    cue_shown = ""
                elif structured.get("over_target_cue_shown"):
                    cue_shown = str(structured["over_target_cue_shown"])
            continue
        first, _, rest = str(content or "").partition("\n")
        if first.startswith("[CONTEXT_FACTS] "):
            for seg in _split_facts_segments(first[len("[CONTEXT_FACTS] "):]):
                if seg.startswith("mode "):
                    carried["mode"] = seg
                elif seg.startswith("model "):
                    carried["model"] = seg
                elif seg.startswith("window evidence: "):
                    carried["window_evidence"] = seg[len("window evidence: "):]
                elif seg.startswith("window "):
                    carried["window"] = seg
                elif seg.startswith(_REPLY_FACT_PREFIXES):
                    carried["reserve"] = seg
                elif seg.startswith("target ") and not seg.startswith("target room "):
                    carried["target"] = seg
                elif seg.startswith(("cached catalog tariff ", "tariff ")):
                    carried["tariff"] = seg
                elif seg.startswith("over target "):
                    over_active = True
                    open_idx = seg.find(" (")
                    if open_idx != -1 and seg.endswith(")"):
                        clause = seg[open_idx + 2:-1]
                        if not clause.startswith(_FIT_RESERVE_PREFIXES):
                            cue, _, suffix = clause.rpartition(") (")
                            cue_shown = cue if suffix.startswith(_FIT_RESERVE_PREFIXES) else clause
                elif seg.startswith("target room "):
                    over_active, cue_shown = False, ""
        if rest.startswith("Subagents: "):
            carried["subagents"] = rest.splitlines()[0]
    return carried, over_active, cue_shown

# Owner-selected Low's input-only economy target (2A, 2026-12-08; original Low 250K /
# Nano 85K choice 2026-09-29): bounds input directly as ``min(250K, W - R)`` when the
# route window W is known (else 250K), without charging the reply reserve against it.
# It is purely economic, never a provider limit or automatic host-eviction trigger (1A):
# over it, ordinary fresh tool outputs stay unblinded inside W and the facts row offers
# a factual non-coercive cue pointing to ``compact_context`` when callable.
OWNER_LOW_TARGET_TOKENS = 250_000

# Nano's owner-selected target sizes what the host adds to the request unasked (the
# memory view floor, the book form, the schema selection, unsolicited tool output, the
# one deficit-triggered reclaim). For the reply alone it stands in for an unknown
# window; a read the mind chose and the owner's task text answer to the known window
# only, never to this target (owner decisions 2026-10-11 1A, 2026-10-13 #1527 A).
# NANO_MIN_HEADROOM_TOKENS is the minimum the input fit leaves for the reply and the
# reply floor R of ``reply_allowance_tokens``; the reply itself follows the known
# window up to the caller's ceiling (owner decisions 2026-10-05: Q1=A reply follows
# the window, Q3=A slack W/8 on approximate counts).
OWNER_NANO_TARGET_TOKENS = 85_000
NANO_MIN_HEADROOM_TOKENS = 8_192

# The rooms an owned local Nano start holds before an optional reference excerpt may stay whole
# (BIBLE P1: a starting mind keeps room to remember and to work): memory up to NANO_MEMORY_RESERVE_TOKENS and work
# K(W). The memory and the work already inside the priced request count toward these rooms once; short of a room, the
# window holds the difference (``memory_floor.optional_excerpt_fits``).
NANO_MEMORY_RESERVE_TOKENS = 20_000
NANO_WORK_RESERVE_MIN_TOKENS = 15_000
# The window Main is promised to work in (owner, 29.11.2026; measured by scripts/nano_reference_capacity.py), and the least
# it starts in: the same without the memory and the work it keeps room for. Setup and Settings say both of a smaller one
# (web/modules/model_roles.js), and forbid nothing.
MAIN_WINDOW_PROMISED = 80_000
MAIN_WINDOW_STARTS = MAIN_WINDOW_PROMISED - NANO_MEMORY_RESERVE_TOKENS - NANO_WORK_RESERVE_MIN_TOKENS  # 45 000


def nano_work_reserve_tokens(window_tokens: Optional[int]) -> int:
    """K(W): the work a Nano window holds forward, three quarters of its two eighths and never under the minimum."""
    window = int(window_tokens or 0)
    return max(NANO_WORK_RESERVE_MIN_TOKENS, -(-3 * window // 16)) if window > 0 else 0

# Main's reply has two numbers (#4392). MAIN_REPLY_RESERVE_TOKENS is what Low and Max keep free for the reply when they
# size the input (the owner's full Low reserve of 2026-10-03) and the most a Main reply asks for without proof of more.
# MAIN_REPLY_CEILING_TOKENS is the most it asks for on a maximum metadata states: a reply grows past the reserve only
# on a route whose maximum output is stated and fresh, up to the owner's own maximum for that route where the owner
# stated it, and only into room its known total window leaves (``main_reply_ceiling``, ``reply_allowance_tokens``),
# so the input keeps today's room on every window. Reasoning that consumed 65,536 tokens left whole tasks without an
# answer (FrontierHarness, 28.11.2026); the ceiling is that benchmark's per-request maximum and keeps catalogue
# maxima of up to 943,718 from being reserved whole.
MAIN_REPLY_RESERVE_TOKENS = 65_536
MAIN_REPLY_CEILING_TOKENS = 131_072
NATIVE_REPLY_PROVIDERS = frozenset({"local", "claudexor"})  # their serving engines have separate reply contracts

# The owner's return-after-fold slack (L33 2=A): a recovery pass after a size refusal
# sheds the measured excess plus ceil(boundary / RECLAIM_LOW_WATER_DIVISOR), so the
# next round's ordinary growth does not meet the same wall at once
# (context_anchor._refusal_target, context_fit.reclaim_low_water_margin). Structural
# constant, not a setting: 8 (12.5 % of the boundary) is a disclosed design choice,
# not a measured optimum; change it here and only here
# (tests/test_context_budget_ssot.py pins it).
RECLAIM_LOW_WATER_DIVISOR = 8
# The room a size-refused round's retry must leave in its window for a long cached tail to be worth its price: one
# ordinary next round. An hour's write costs twice plain input and pays only if the next request still extends those
# bytes, while a view left at its ceiling is rewritten by the next refusal (``loop_messages.seal_refused_retry``).
# Structural, not a setting: half the reply reserve is a disclosed design choice, not a measured optimum.
REFUSED_RETRY_ROOM_TOKENS = 32_768
#: An unknown reclaim target: the step takes everything its category can give (the refusal passes).
WHOLE_CATEGORY = 2**31 - 1
# The owner's order (7A, 09.10.2026), sized step by step: superseded host rows, then bodies already shown, oldest
# first, for the measured excess only, then memory for the rest and slack (tellings, useful maps, then the remainder
# at a measured Max wall, BIBLE P1). Any books still held and unseen bodies yield after a further refusal,
# then memory's rest and a just-chosen body last (owner 2A, ``loop_model_call._apply_refusal_pass``). Where the refusal
# gave no number of its own, the first pass's floor stops at my tellings in the frame shown, the Map whole (owner 29.11.2026, #4321).
REFUSAL_PASSES = (("host_copies", "bodies", "floor"), ("books", "unseen_bodies"))
# With all of that spent only reads I chose are left: a further refusal of the provider opens these alone, the shown ones
# for the measured excess, and the one that just came once none of them yields (owner 2A, ``window_learning.past_estimate``).
READ_PASSES = (("bodies",), ("chosen_bodies",))
# After them a directly required handbook's excess on the refused view takes one yield per further refusal: optional
# maps, then the book's own map, then ARCHITECTURE's (owner 23.11.2026, 1), each offered on the view the provider or the
# final sender actually refused (``loop_round_limits.book_yield_due``), so a Max start the passes lowered reaches them.
BOOK_YIELD_PASSES = (("book_yield:1",), ("book_yield:2",), ("book_yield:3",))
# A physical unfit of a directly required handbook is its owner's or caller's to resolve; the host switches nothing.
# ``{}`` takes "; a Continue keeps it" exactly where that terminal's cause offers Continue (``owner_continue``).
REQUIRED_BOOK_CHOICES = ("The choices are a route with a larger window, the owner's Context mode, or a new task "
                         "without this requirement{}. The new task reads the chapters it needs at the addresses in its "
                         "body map.")
#: A round's size refusal on a known window that holds the view without the required handbook (``context_renewal``).
REQUIRED_BOOK_UNFIT_KEY = "_context_required_book_unfit"

def start_room_levels(role: str, *, direct_chat: bool = False) -> int:
    """Roots (an integrating task that is not a direct chat turn) leave two eighths for their work; a wake
    (consciousness or a Presence focus), a direct chat turn, another Presence turn and a helper leave one.

    A wake is one turn of the mind beside its whole memory, as a direct chat turn is; work it starts runs as
    its own root (owner decision 2026-10-29, question 3 = A). Decided from task facts, never the task type
    (``memory_view.start_room`` reads them).
    """
    return 2 if role == "integrator" and not direct_chat else 1


def context_mode_limits(mode: str, owner_mode: str, output_reserve_tokens: int, *,
                        working_reserve_tokens: Optional[int] = None) -> Tuple[Optional[int], int]:
    """``(owner target, reply reserve)`` of a rendered mode.

    A target binds only the mode the owner selected: task-local Low and a mode the
    window lowered keep the window alone. The reserve is the reply floor R of
    ``reply_allowance_tokens`` for the same ceiling (Nano's headroom, Low's and Max's
    ``MAIN_REPLY_RESERVE_TOKENS``, never above the caller's ceiling), so the memory
    floor, the mode selection and the send use one R.
    """
    target = {"low": OWNER_LOW_TARGET_TOKENS, "nano": OWNER_NANO_TARGET_TOKENS}.get(mode) if mode == owner_mode else None
    return target, max(_reply_floor(output_reserve_tokens, mode == "nano")[1], working_reserve_tokens or 0)


def _reply_floor(caller_max_tokens: int, nano: bool) -> Tuple[int, int]:
    """``(C, R)``: the caller's ceiling and the reply floor of the rendered mode."""
    ceiling = max(0, int(caller_max_tokens))
    return ceiling, min(NANO_MIN_HEADROOM_TOKENS if nano else MAIN_REPLY_RESERVE_TOKENS, ceiling)


COLD_START_TOKEN_DENSITY = 1.65  # conservative cold-estimate multiplier (code/Cyrillic) when sizing raised reply room


def reply_allowance_tokens(
    *, caller_max_tokens: int, nano: bool, owner_nano: bool, input_tokens: int,
    raw_input_tokens: Optional[int] = None, window_tokens: Optional[int] = None, exact: bool = False,
    window_record: Any = None, cold_estimate: bool = False,
) -> int:
    """The one reply allowance of a prepared Main candidate (the wire ``max_tokens``).

    ``C`` is the caller's ceiling, ``R`` the reply floor (``NANO_MIN_HEADROOM_TOKENS``
    in a rendered Nano, ``MAIN_REPLY_RESERVE_TOKENS`` in Low and Max, never above ``C``,
    so Low and Max get ``C`` up to that reserve). Under a known window ``W`` the reply
    gets what the window leaves after the input: an
    approximate count admits by the larger of the calibrated and the raw estimate
    (priced at ``COLD_START_TOKEN_DENSITY`` while still cold-estimated)
    and leaves a slack of ``W / RECLAIM_LOW_WATER_DIVISOR`` for estimate error; an
    exact count (the local server's tokenizer) needs no slack and may raise an
    over-cautious estimate. Without a window the owner's Nano target stands in for
    it. A known input-only limit leaves the entire reply ceiling; when both limits are
    known only the total sizes the reply. A Main ceiling above the reserve reaches this rule only with
    the facts ``main_reply_ceiling`` asks for. Continuous in the input, never below ``R``, never above ``C``: a ceiling
    below the floor (a local lane's 2,048 or quarter window) is never raised.
    """
    ceiling, floor = _reply_floor(caller_max_tokens, nano)
    if window_record is not None:
        if window_record.total is not None:
            window_tokens = window_record.total.tokens
        elif window_record.input is not None:
            return ceiling
    if window_tokens is not None and int(window_tokens) > 0:
        window = int(window_tokens)
        raw_floor = int(raw_input_tokens or input_tokens)
        if cold_estimate and not exact and not nano and ceiling > MAIN_REPLY_RESERVE_TOKENS:
            raw_floor = math.ceil(raw_floor * COLD_START_TOKEN_DENSITY)
        measured = int(input_tokens) if exact else max(int(input_tokens), raw_floor)
        slack = 0 if exact else math.ceil(window / RECLAIM_LOW_WATER_DIVISOR)
        return min(ceiling, max(floor, window - measured - slack))
    if owner_nano:
        return min(ceiling, max(floor, OWNER_NANO_TARGET_TOKENS - int(input_tokens)))
    return ceiling


def wire_frame_room(raw: int, complete: int, *, mode: str, preferred: str, reserve: int, window: int, record: Any,
                    admitted: bool, output_reserve: int, ratio: float) -> int:
    """What a wire frame leaves once its reply is priced (``reply_allowance_tokens``), for comparing frames: a walk's
    ``raw`` estimate prices the reply, the ``complete`` request is charged; an input-only limit does not pay for it."""
    reply = reply_allowance_tokens(caller_max_tokens=output_reserve, nano=mode == "nano", owner_nano=preferred == "nano",
                                   input_tokens=math.ceil(raw * ratio), raw_input_tokens=raw, window_tokens=window,
                                   window_record=record)
    room = record.input_room(reply, under_way=admitted) if record else None
    return (window - max(reserve, reply) if room is None else room) - math.ceil(complete * ratio)


def main_reply_ceiling(reserve: int, proven_maximum: int, total_known: bool, *, owner: bool = False) -> int:
    """The most a Main request asks for (#4392): its route's ``reserve`` (``MAIN_REPLY_RESERVE_TOKENS`` or less), or up
    to a proven route maximum (a fresh stated one: metadata or the owner's acknowledgement), above
    ``MAIN_REPLY_CEILING_TOKENS`` only where ``owner`` stated it for this route, and only inside a known total window,
    where ``reply_allowance_tokens`` follows the room the input left. A caller withholds the proof where its own facts
    say the reserve's room must stay as it was."""
    if int(proven_maximum or 0) > 0 and total_known:
        return max(int(reserve), int(proven_maximum) if owner else min(MAIN_REPLY_CEILING_TOKENS, int(proven_maximum)))
    return int(reserve)


def max_return_reply(reply: int, total: Optional[int], need: int) -> int:
    """The reply of a request carrying a Max I asked back (``loop_routes.take_max``): past ``MAIN_REPLY_CEILING_TOKENS``
    only as far as the known ``total`` leaves beside ``need`` (that request's input and the work's room), so a larger
    reply never costs the Max; what that ceiling gave stays."""
    return int(reply) if total is None else min(int(reply), max(MAIN_REPLY_CEILING_TOKENS, int(total) - int(need)))


def main_reply_may_grow(*, required_book_tokens: int, hinted_start: bool, measurement_basis: str = "",
                        nano: bool = False) -> bool:
    """Whether a Main request may use a proven ceiling above its reserve. A directly required handbook keeps the reply
    its candidate had without the book (Nano admission charges both); a fresh chat's hinted start keeps the reply its
    start scope was learned with (``context_window.first_contact_scope``); outside Nano, cold estimates are
    conservatively priced via ``COLD_START_TOKEN_DENSITY`` inside ``reply_allowance_tokens``."""
    return not required_book_tokens and not hinted_start and (not nano or measurement_basis != "cold_estimate")


def exact_reply_shortfall(*, caller_max_tokens: int, nano: bool, input_tokens: int, window_tokens: Optional[int]) -> bool:
    """An exactly counted input leaves less than the reply floor under a known window.

    The typed local overflow (``LocalContextTooLargeError``) before any send; an
    estimate never establishes it.
    """
    _ceiling, floor = _reply_floor(caller_max_tokens, nano)
    return window_tokens is not None and int(window_tokens) > 0 and int(window_tokens) - int(input_tokens) < floor


def target_bounds_start(
    target_tokens: Optional[int], window_tokens: Optional[int], output_reserve_tokens: Optional[int],
    *, margin_count: int = 1, boundary_tokens: Optional[int] = None, input_only: bool = False,
) -> bool:
    """Whether ``target_tokens`` strictly tightens the start bound compared to ``window_tokens``."""
    tgt = int(target_tokens) if target_tokens is not None and int(target_tokens) > 0 else None
    if tgt is None:
        return False
    win = int(window_tokens) if window_tokens is not None and int(window_tokens) > 0 else None
    if win is None:
        return True
    if not input_only:
        return tgt < win
    reserve = max(0, int(output_reserve_tokens or 0))
    phys_input = max(0, win - reserve)
    phys_margin = math.ceil((min(win, boundary_tokens) if boundary_tokens else win) / RECLAIM_LOW_WATER_DIVISOR) * margin_count
    tgt_margin = math.ceil((min(tgt, boundary_tokens) if boundary_tokens else tgt) / RECLAIM_LOW_WATER_DIVISOR) * margin_count
    return (tgt - tgt_margin) < (phys_input - phys_margin)


def request_context_budget(
    *, window_tokens: Optional[int], output_reserve_tokens: Optional[int], non_memory_tokens: int,
    target_tokens: Optional[int] = None, calibration_ratio: float = 1.0, margin_count: int = 1, boundary_tokens: Optional[int] = None,
    target_input_only: bool = False,
) -> Dict[str, Any]:
    """One measured frame: the memory allowance with and without the working margins.

    The boundary is the smaller known of an owner target and the route window;
    with neither known every allowance is ``None`` (unknown evidence never
    prohibits a route). When ``target_input_only`` is true (owner-selected Low),
    ``target_tokens`` bounds input directly (capped by the physical window's own
    start bound whenever the window is tighter) rather than charging the reply
    reserve against it. Input and returned allowances use estimator tokens;
    boundary, reserve, margin and free space use calibrated tokens. Unknown reply
    space gives an explicitly optimistic upper estimate, never a known zero or
    native-fit proof. A zero margin count measures a physical frame without a
    working reserve.
    """
    ratio = max(float(calibration_ratio or 1), 0.01)
    reserve = max(0, int(output_reserve_tokens or 0))
    measured = math.ceil(max(0, int(non_memory_tokens)) * ratio)
    win = int(window_tokens) if window_tokens is not None and int(window_tokens) > 0 else None
    tgt = int(target_tokens) if target_tokens is not None and int(target_tokens) > 0 else None
    if target_input_only and tgt is not None:
        if win is not None:
            phys_input = max(0, win - reserve)
            phys_margin = math.ceil((min(win, boundary_tokens) if boundary_tokens else win) / RECLAIM_LOW_WATER_DIVISOR) * margin_count
            tgt_margin = math.ceil((min(tgt, boundary_tokens) if boundary_tokens else tgt) / RECLAIM_LOW_WATER_DIVISOR) * margin_count
            effective_input = min(tgt, phys_input)
            if (tgt - tgt_margin) < (phys_input - phys_margin):
                boundary, margin, margined_input = min(tgt, win), tgt_margin, tgt - tgt_margin
            else:
                boundary, margin, margined_input = win, phys_margin, phys_input - phys_margin
        else:
            boundary, effective_input = tgt, tgt
            margin = math.ceil((min(tgt, boundary_tokens) if boundary_tokens else tgt) / RECLAIM_LOW_WATER_DIVISOR) * margin_count
            margined_input = tgt - margin
        free: Optional[int] = effective_input - measured
        target_deficit: Optional[int] = max(0, measured - effective_input)
    else:
        known = [v for v in (tgt, win) if v is not None]
        boundary = min(known) if known else None
        effective_input = boundary - reserve if boundary is not None else None
        margin = (math.ceil((min(boundary, boundary_tokens) if boundary_tokens else boundary) / RECLAIM_LOW_WATER_DIVISOR) * margin_count
                  if boundary is not None else 0)
        margined_input = (effective_input - margin) if effective_input is not None else None
        free = effective_input - measured if effective_input is not None else None
        target_deficit = max(0, measured + reserve - tgt) if tgt is not None else None

    def allowance(cap: Optional[int]) -> Optional[int]:
        return (max(0, math.floor(cap / ratio) - non_memory_tokens) if cap is not None else None)
    margined_cap = min(effective_input, margined_input) if (effective_input is not None and margined_input is not None) else margined_input
    return {"boundary_tokens": boundary, "target_tokens": target_tokens, "window_tokens": window_tokens,
            "output_reserve_tokens": output_reserve_tokens, "reserve_known": output_reserve_tokens is not None,
            "working_margin_tokens": margin, "non_memory_tokens": non_memory_tokens,
            "calibrated_input_tokens": measured, "calibration_ratio": ratio, "free_tokens": free,
            "with_margin_tokens": allowance(margined_cap), "without_margin_tokens": allowance(effective_input),
            "target_deficit_tokens": target_deficit,
            "capacity_deficit_tokens": (max(0, measured + reserve - win) if win is not None else None)}

# One vocabulary of refusals a smaller input cures, for every seam that must
# recognize them (Main provider-code precedence and the local transport): the
# context window, or one input string's length. A provider code or message shape
# added here reaches both seams at once; per-module copies drifted independently.
CONTEXT_OVERFLOW_CODES = frozenset({
    "context_length_exceeded",
    "context_window_exceeded",
    "model_context_window_exceeded",
    "prompt_too_long",
    "input_too_long",
    "string_above_max_length",
})
#: A refusal of one input string's length (OpenAI's 10 MiB text limit, 07.11.2026) teaches no token window.
INPUT_STRING_LENGTH_CODES = frozenset({"string_above_max_length"})
CONTEXT_OVERFLOW_MESSAGE_MARKERS = (
    "context_length_exceeded",
    "context length",
    "maximum context",
    "prompt is too long",
    "exceeds the context",
    "exceed context limit",
    "context window",
    "input is too long",
)
# OUTPUT/body-size limits take precedence over overflow markers: a message like
# "max_tokens 65536 exceeds maximum context length 32768" is an output-limit
# rejection, not a window overflow — shrinking the prompt cannot fix it.
OUTPUT_OR_BODY_SIZE_MARKERS = (
    "max_tokens",
    "maximum tokens",
    "output tokens",
    "maximum output",
    "request body too large",
    "body too large",
)


def output_or_body_size_message(text: Any) -> bool:
    """True for output/body limits, excluding the combined input+output window.

    A sentence that names ``max_tokens`` is about the window, not the output limit, when it counts the request's
    input under the window it names and no reply above it (Anthropic's «input length and max_tokens exceed context
    limit», vLLM's «'max_tokens' … is too large: R. … maximum context length is W tokens and your request has I input
    tokens»): shrinking the input makes the unchanged reply fit. A reply above the window it names is an output limit."""
    low = str(text or "").lower().replace("`", "")
    if "input length and max_tokens exceed context limit" in low:
        return False  # shrinking input can make the unchanged output reserve fit
    if not any(marker in low for marker in OUTPUT_OR_BODY_SIZE_MARKERS):
        return False
    from ouroboros.capability_evidence import _parse_ctx_requested

    (stated_input, stated_reply, _), limit = _parse_ctx_requested(low), _parse_ctx_limit_number(low, server_forms=False)
    return not (limit and 0 < stated_input < limit and stated_reply < limit)


# Limit phrases share their parser with recovery. Generic lengths require token
# units; header/character limits and bare numbers never establish a window.
_CTX_LIMIT_PATTERNS = tuple(re.compile(pattern, re.I) for pattern in (
    r"context (?:window|length)\s*(?:of|is)?\s*\(?\s*([0-9][0-9,]*)\s*tokens?\b",
    r"maximum allowed length\s*\(?\s*([0-9][0-9,]*)\s*tokens?\b",
    r"maximum (?:input |prompt )?(?:length|tokens?)\s*(?:is|of)?\s*([0-9][0-9,]*)\s*tokens?\b",
    r"tokens\s*>\s*([0-9][0-9,]*)\s*maximum",
    r"context limit:\s*[0-9][0-9,]*\s*\+\s*[0-9][0-9,]*\s*>\s*([0-9][0-9,]*)",
    r"maximum number of tokens allowed\s*\(?\s*([0-9][0-9,]*)",
))


def _ctx_limit_match(text: str):
    return next((match for pattern in _CTX_LIMIT_PATTERNS if (match := pattern.search(text))), None)


def _parse_ctx_limit_number(text: str, *, server_forms: bool = True) -> int:
    """Extract a stated context-token limit, or 0 when its units are unknown.

    The patterns above first, unchanged; then the server forms of ``size_refusal.FORMS`` (llama.cpp, vLLM's decoder,
    LM Studio), whose window counts only when it is stated in tokens."""
    if match := _ctx_limit_match(str(text or "")):
        return int(match.group(1).replace(",", ""))
    if not server_forms:
        return 0  # keep legacy classification separate from broader fact extraction
    from ouroboros.size_refusal import form_numbers

    found = form_numbers(text)
    return found.token_window if found is not None else 0


def context_overflow_message(text: Any) -> bool:
    """True when a provider error message matches the shared overflow markers.

    Applies the output-size precedence itself so every seam (Main classifier,
    local transport) classifies identically: a message that
    matches an output/body-size marker is NOT a context overflow. Callers check
    structured overflow codes first; a structured code still wins over this
    message-level verdict.
    """
    low = str(text or "").lower()
    if output_or_body_size_message(low):
        return False
    from ouroboros.size_refusal import kimi_size_wording

    return (any(marker in low for marker in CONTEXT_OVERFLOW_MESSAGE_MARKERS)
            or _parse_ctx_limit_number(low, server_forms=False) > 0 or kimi_size_wording(low))


LOCAL_CONTEXT_CODES = frozenset({"exceed_context_size_error", "ollama_context_length_exceeded"})  # native adapters
SIZE_REFUSAL_STATUSES = frozenset({400, 413, 422})
_PLAIN_INTEGER = re.compile(r"(?<![\w.,-])\d+(?![\w]|[.,]\d)")


def size_refusal(answer: Any, status: Optional[int], typed: Any = (), printed: str = "") -> Optional[Tuple[str, str, str, str]]:
    """How a refused request's answer (``_usage_response.provider_answer``) says a smaller input cures it:
    ``(basis, code, speaker, sentence)``, else None.

    The final status sets the family first: only a client refusal (400, 413, 422, or an answer that carries no
    status) is read for size; any other status is its own family whatever its words say. Inside the family the
    evidence counts from the current path first, then earlier upstream attempts when no current cause excludes it:
    a typed size code (``typed``, also among the failure's own ``typed`` values), the documented Z.ai 1261 pair on
    one current object (``paired_size_refusal``, #3858), then the frozen list, which is the phrase markers and the
    unit-guarded parser above, never extended (``frozen``; the unquoted ``printed`` fallback cannot repeat a
    validator's echoed input); HTTP 413 alone (``status_413``). The basis says
    what the answer may teach (``context_window.record_refusal``). A caller that types causes of another kind
    applies them first; Z.ai's 1214 parameter refusal citing an earlier response (``cited_size_refusal``) is none.
    """
    if status and status not in SIZE_REFUSAL_STATUSES:
        return None
    from ouroboros.size_refusal import cited_size_refusal, excludes_size, paired_size_refusal
    if cited_size_refusal(answer):
        return None
    # The added local code must not retype a wrapper's unrelated named refusal.
    generic = {"400", "badrequesterror", "invalid_request_error", "invalidrequesterror", "error"}
    local_codes = LOCAL_CONTEXT_CODES if all(code.lower() in CONTEXT_OVERFLOW_CODES | LOCAL_CONTEXT_CODES | generic
        for code in (*typed, *answer.own_codes())) else frozenset()
    stated = next(((who, text) for who, text, history in answer.said if not history and context_overflow_message(text)), None)
    for code in typed:
        if code.lower() in CONTEXT_OVERFLOW_CODES | local_codes:
            return "typed", code, *(stated or answer.innermost())
    if pair := paired_size_refusal(answer):
        return "typed", pair[2], pair[1], pair[3]
    for speaker, code, history in answer.codes:
        if not history and code.lower() in CONTEXT_OVERFLOW_CODES | local_codes:
            own = [text for who, text, earlier in answer.said if (who, earlier) == (speaker, False)]
            # Its sentence that states the size, else its last: a gateway's empty wrapper line is not the cause.
            return "typed", code, speaker, next((text for text in own if context_overflow_message(text)), own[-1] if own else "")
    for speaker, text, history in answer.said:
        if not history and context_overflow_message(text):
            return "frozen", "", speaker, text
    current = [dict(obj.value, message=obj.message) for obj in answer.objects if not obj.history]
    if not excludes_size(status, current):
        for speaker, code, history in answer.codes:
            if history and code.lower() in CONTEXT_OVERFLOW_CODES | local_codes:
                return "typed", code, speaker, ""
        for speaker, text, history in answer.said:
            if history and context_overflow_message(text):
                return "frozen", "", speaker, text
    if printed and not answer.validator_echo and context_overflow_message(printed):
        return "frozen", "", "", ""
    return ("status_413", "", *answer.innermost()) if status == 413 else None


def cited_declared_limit(said: Any, reply_allowance: int, *declarations: Any) -> Optional[Tuple[int, Any, str, str]]:
    """``(N, its declaration, speaker, sentence)`` for a plain decimal integer a sentence of the attempt cites that
    is above the reply allowance the refused request sent and EQUALS a token limit declared for the route.

    Each of ``declarations`` maps a declared limit to what it declares; they are read in order, a callable one
    only when a cited integer is still unmatched. Equality compares two statements of one party, so it needs no
    interval and no acceptance history; an output cap refuses only a reply larger than itself, so the allowance
    keeps it quiet without reading a word. Recognition only: the number states no unit and teaches no window."""
    cited = [(int(match.group()), speaker, text) for speaker, text, _history in said
             for match in _PLAIN_INTEGER.finditer(text) if int(match.group()) > reply_allowance]
    for declared in declarations if cited else ():
        declared = declared() if callable(declared) else declared
        for number, speaker, text in cited:
            if number in declared:
                return number, declared[number], speaker, text
    return None

MeasurementBasis = Literal["fresh_route_usage", "fresh_model_usage", "refused_input", "cold_estimate"]
ReclaimStatus = Literal[
    "applied", "no_eligible", "checkpoint_failed", "no_measurable_shrink", "binding_mismatch",
    "no_op", "fit_rejected", "source_unavailable", "selection_not_exposed", "authored_note_required",
]


@dataclass(frozen=True)
class ContextReclaimRequest:
    route_fp: str
    round_id: str
    transcript_sha256: str
    measurement_basis: MeasurementBasis
    measurement_density: float
    reclaim_goal_tokens: int
    allow_partial_shrink: bool = True
    working_note: Optional[str] = None
    expected_view_revision: str = ""
    keep_unit_ids: Optional[Tuple[str, ...]] = None
    restore_unit_refs: Tuple[Dict[str, Any], ...] = ()
    schema_names: Optional[Tuple[str, ...]] = None
    # Earlier notes (capsule units) the mind names to fold into its new note; every other note stays.
    replace_note_ids: Tuple[str, ...] = ()
    # Completed units explicitly selected by fold_last_n, unlike its optional surrounding prose.
    required_exposed_unit_ids: Tuple[str, ...] = ()


def authored_view_fields(pending: Mapping[str, Any]) -> Dict[str, Any]:
    """A queued ``compact_context`` request's authored-view fields, as both of its executors pass them
    (Main's ``loop_round_limits`` and the native review episode). A request queued before
    ``replace_note_ids`` existed, such as one restored after a pause, names no note to replace."""
    return {**{key: pending[key] for key in ("working_note", "expected_view_revision", "keep_unit_ids",
                                             "restore_unit_refs", "schema_names")},
            **{key: tuple(pending.get(key) or ()) for key in ("replace_note_ids", "required_exposed_unit_ids")}}


@dataclass(frozen=True)
class ContextReclaimReceipt:
    status: ReclaimStatus
    before_transcript_sha256: str
    after_transcript_sha256: str
    selection_fingerprint: str
    selected_unit_ids: Tuple[str, ...]
    reclaimed_tokens: int
    goal_reached: bool
    checkpoint_ref: Optional[Dict[str, Any]]
    capsule_refs: Tuple[Dict[str, Any], ...]
    observed_view_revision: str = ""
    view_revision: str = ""
    retained_unit_ids: Tuple[str, ...] = ()
    restored_unit_refs: Tuple[Dict[str, Any], ...] = ()
    source_refs: Tuple[Dict[str, Any], ...] = ()
    schema_names: Optional[Tuple[str, ...]] = None
    fit: Optional[Dict[str, Any]] = None
    # An applied fold's replaced notes: ``{"checkpoint_ref", "notes": [{unit_id, raw_sha256, first_line}]}``.
    replaced_notes: Optional[Dict[str, Any]] = None
    # Folded shown units whose prior reasoning carrier was not plainly replayed: ``{unit_id: replay_field}``.
    replay_fields: Optional[Dict[str, str]] = None


class SummarizerContextOverflow(RuntimeError):
    """A Light consolidation request its route cannot hold (``consolidator.py``)."""


class LocalContextTooLargeError(RuntimeError):
    """Raised when a local model cannot fit context without silent truncation.

    A pre-dispatch exact shortfall (``exact_reply_shortfall``) raises it with
    ``refused_candidate``: the JSON-safe facts of THE candidate it refused (model,
    provider, the allowance it would have sent, the canonical candidate identity
    and its physical context), which the one strict-shrink retry compares with
    instead of an earlier round's capture. The historical home ``llm_local``
    re-exports the name.
    """

    refused_candidate: Optional[Dict[str, Any]] = None


class _UnsafeVisual(ValueError):
    pass


@dataclass(frozen=True)
class _AtomicUnit:
    unit_id: str
    start: int
    end: int
    raw_sha256: str
    raw_size_bytes: int
    context_size_tokens: int
    source_text: str
    source_sha256: str
    predicted_reclaim_tokens: int
    generation: int
    lineage_hashes: Tuple[str, ...]
    source_refs: Tuple[Dict[str, Any], ...]


@dataclass(frozen=True)
class _Selection:
    units: Tuple[_AtomicUnit, ...]
    fingerprint: str
    predicted_reclaim_tokens: int


@dataclass(frozen=True)
class _Part:
    root_id: str
    source_id: str
    start_char: int
    end_char: int
    text: str
    sha256: str

# WARN threshold for a single oversized governance/knowledge context section.
LARGE_CONTEXT_SECTION_CHARS = 200_000

# --- Native image blocks (v6.26.0 multimodal chat) ---------------------------
# Char-equivalent for ONE image block in chars/4 token estimates (~1.1K tokens):
# vision models bill per tile, not per base64 char.
IMAGE_BLOCK_CHAR_EQUIVALENT = 4_400
# Initial image cap (`context.py`) and Low-mode batch-eviction floor / high-water (5 / 10).
# 3 -> 5 (v6.81.1, owner decision 2026-07-29): with tool-result images now
# auto-attached (screenshots arrive every observation round), 3 kept too little
# visual history for compare-two-screens reasoning; 5 costs at most ~2.2K extra
# estimated tokens per request and only when that many images are actually live.
MAX_LIVE_IMAGE_BLOCKS = 5
# Owner decision 2026-10-21: Low mode keeps batch eviction above 10 back to the 5-image floor.
LIVE_IMAGE_BLOCKS_HIGH_WATER = 10
# Owner decision 2026-12-18 (Fork 5A): Max mode raises live image retention to 25 high-water / 10 floor,
# isolated from Low (10/5), Nano (4/2), and `context.py`'s initial 5-image startup injection cap.
MAX_MODE_LIVE_IMAGE_BLOCKS = 10
MAX_MODE_LIVE_IMAGE_BLOCKS_HIGH_WATER = 25
# Owner 29.10: Nano uses the same batch shape, with a two-image floor.
NANO_LIVE_IMAGE_BLOCKS = 2
NANO_LIVE_IMAGE_BLOCKS_HIGH_WATER = 4

# --- Context-section soft budgets (warn-only log lines; no section is cut by them) ---
# The rendered scratchpad: tier-0, always whole. No count, size or age cap evicts or
# compresses its blocks; only a fold the mind accepts replaces them (#918).
SCRATCHPAD_SECTION_BUDGET_CHARS = 90_000
# Context-section soft budget for the mind's world map (warn-only; `update_world` notices above it).
WORLD_SECTION_BUDGET_CHARS = 16_000


def estimate_message_chars(messages: Any) -> int:
    """Message chars with image blocks at the provider-billing proxy.

    Serves the local-context compaction proxy (`llm.py`); the remote fit
    estimator and the density witness measure on `context_fit`'s
    `estimate_context_prompt_tokens` basis instead, which serializes message
    dicts recursively. Image base64 never counts as text here.
    """
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if str(block.get("type") or "") in ("image_url", "image"):
                    total += IMAGE_BLOCK_CHAR_EQUIVALENT
                    continue
                total += len(str(block.get("text", "")))
        else:
            total += len(str(content or ""))
        # Reasoning kept on canonical assistant turns is replayed verbatim on
        # the reasoning-echo lane (DeepSeek), so it is real wire prompt. A
        # mixed transcript sent to a non-echo lane still carries the key here
        # while the wire copy strips it — a conservative over-count, the safe
        # direction for a compaction trigger.
        total += len(str(msg.get("reasoning_content") or ""))
    return total
