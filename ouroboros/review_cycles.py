"""Shared review-cycle cap — SSOT for ``OUROBOROS_REVIEW_MAX_CYCLES``.

ONE owner-facing knob bounds how many PAID review cycles each review gate may
spend before it stops and discloses (owner decisions D9/D10/D19/D20/D26-D28).
The setting is a STRING — a positive integer ("1", "2", "5", …) or
``"unlimited"`` (aliases ``inf``/``∞``); anything else fails closed to the
shipped default with one loud log line. It is a string on purpose:
``config._coerce_setting_value`` casts by the default's type, so an ``int``
default would silently swallow ``"unlimited"``. ``review_max_cycles()`` returns
``Optional[int]`` — ``None`` means unlimited.

Per-gate meaning of the ONE number — on every gate it counts PAID cycles (and, on
the result gate, the free rewording reminders too); a
usable verdict on identical material is never re-reviewed for pay unless the
mind sends it with answers, while an explicit identical request after a settled
wave formed no verdict is a new paid wave (running or unknown work is collected,
never sent again):

* plan asks are OUTSIDE this cap (owner batch 2, Q3=A): the planning organ
  (``tools/plan_ask``) dispatches an ask whenever the mind asks, and only its
  budget gate and deadline bound it; nothing here counts plan asks. The system
  review (``/review``) is outside it as well: it leaves before any allowance is read;
* result review (``review_change(subject="result")``) — paid result waves per
  ROOT task, counted apart from the task's code-review waves (its own
  ``tool_name`` on the attempt rows), so code reviews never spend it; the same
  number bounds the free reminders asking the author to reword a reviewed answer
  (``tools/review_result._revised``, counted by its saved questions), while an
  unread outcome and newer owner words still reach the author regardless;
* code review — ``review_change`` over code and the commit gate, its named
  preflight look included, spend ONE allowance per WORK (owner 2A, 28.11): the
  whole tree shares it in every checkout, copy and repository it reviews (a work
  with many copies could otherwise buy round after round while no copy's counter
  is full), and a
  Continue successor inherits what the roots it continues spent, while a manual
  session, a follow-up task and every other independent task is a fresh root
  (``paid_review_pool``; ``code_review_allowance`` is the typed fact the mind is
  shown beside every code-review answer: ``review_change``'s new, reused, refused
  and collected (``review_reference``) code results, the commit gate's answers and
  its read-only readback, ``review_status`` about the current task, and the
  exhaustion event; the pinned checkout key only breaks it down). The paid fact is recorded on the
  attempt row AT DISPATCH and the count is derived from the attempt rows; the
  ceiling counts MONEY — every dispatched wave counts whatever its terminal,
  and only UNDISPATCHED attempts (free refusals/replays, preflight and
  assembly failures) stay outside the count, which is also the only sense in
  which "infra retries freely" applies to the ceiling. A rebuttal is
  content-hashed into the round's identity, so a new one buys a new paid wave
  within the ceiling. A commit whose allowance cannot cover both a new named
  look and its panel leaves the wave to the panel and records the look not
  performed. Exhaustion returns the outcome with a typed disclosure for
  explicit author continuation, without another paid dispatch;
* skill review (``skill_review`` → ``review_change(subject="skill")``) — paid skill waves per
  root task for a task-driven review (shared across every skill that task reviews; a
  follow-up starts fresh), counted apart from the task's code and result waves (its own
  ``tool_name`` on the attempt rows); the manual lane (the Skills page, a Hub install) has
  no task, so its ceiling is per CONTENT VERSION of the skill (owner Q23). A byte-identical
  skill under the same rules and panel reuses its settled verdict at $0 (the ledger's reuse
  key); exhaustion is the same typed event with ``surface="review_skill"``.

Values are read from ``os.environ`` (``config.apply_settings_to_env`` projects
saved settings there) falling back to ``SETTINGS_DEFAULTS`` — no second
mechanism. The deprecated alias ``OUROBOROS_ACCEPTANCE_MAX_IMPROVEMENT_PASSES`` does not bind
at runtime at all: a customized value is MIGRATED into this knob when settings load
(``config.load_settings``, the same rename-alias shape the retention keys use), so the
visible setting is always the authority. Residual, disclosed: a legacy value supplied
only through the environment is not migrated and no longer binds. No new state files: the pool is counted from the
existing attempt state (``paid_review_pool``, with ``note_paid_code_wave``'s canonical rows), and the only other
side effect is ``emit_review_cycles_exhausted``, the typed D27 escalation event on the existing
``log_event``/``events.jsonl`` rail.
"""

from __future__ import annotations

import logging
import pathlib
from typing import Any, Dict, Optional

from ouroboros.config import SETTINGS_DEFAULTS
# The ONE typed reason/event name for "the shared cap is spent under blocking
# enforcement" (owner D10/D27) — SSOT beside the other outcome reasons.
from ouroboros.outcomes import REASON_REVIEW_CYCLES_EXHAUSTED  # noqa: F401 — re-export
from ouroboros.utils import append_jsonl, emit_log_event, utc_now_iso
from ouroboros.config import runtime_setting
# The canonical "no cap" token (the UI's ∞ saves it), its aliases and the strict parser are the
# ONE optional-bound vocabulary in ``settings_scales``, shared with the task round/lifetime limits.
from ouroboros.settings_scales import UNLIMITED, parse_positive_or_unlimited

log = logging.getLogger(__name__)

REVIEW_MAX_CYCLES_KEY = "OUROBOROS_REVIEW_MAX_CYCLES"
_WARNED: set = set()


def parse_review_max_cycles(raw: Any) -> Optional[int]:
    """Strict parser: positive-integer text → int; an unlimited alias → None.

    Raises ``ValueError`` for anything else (empty, zero, negative, non-integer,
    unknown word) so callers decide between fail-closed default and 400."""
    return parse_positive_or_unlimited(raw)


def is_valid_review_max_cycles(raw: Any) -> bool:
    """SSOT predicate for the settings write boundary (mirrors
    ``config.is_valid_post_task_evolution_cadence``): True iff ``raw`` is a
    positive integer or an unlimited alias."""
    try:
        parse_review_max_cycles(raw)
    except (TypeError, ValueError):
        return False
    return True


def normalize_review_max_cycles(raw: Any) -> str:
    """Canonical persisted form of a VALID value: ``"unlimited"`` for every
    alias, else the integer text. Callers validate first (``is_valid_...``)."""
    parsed = parse_review_max_cycles(raw)
    return UNLIMITED if parsed is None else str(parsed)


def default_review_max_cycles() -> int:
    """The shipped default as an int (the default is bounded by construction)."""
    return int(str(SETTINGS_DEFAULTS[REVIEW_MAX_CYCLES_KEY]))


def review_max_cycles() -> Optional[int]:
    """The shared cap: ``None`` = unlimited, else a positive int.

    Env-or-default like every other getter; a malformed value fails CLOSED to
    the shipped default (bounded) and is reported once per process."""
    default_text = str(SETTINGS_DEFAULTS[REVIEW_MAX_CYCLES_KEY])
    raw = runtime_setting(REVIEW_MAX_CYCLES_KEY, "") or default_text
    try:
        return parse_review_max_cycles(raw)
    except (TypeError, ValueError):
        if f"invalid:{raw!r}" not in _WARNED:
            _WARNED.add(f"invalid:{raw!r}")
            log.warning(
                f"{REVIEW_MAX_CYCLES_KEY}={raw!r} is not a positive integer or "
                f"'unlimited'; using the shipped default {default_text} (bounded).",
            )
        return default_review_max_cycles()


def review_max_cycles_source() -> str:
    """Where the effective cap came from: ``owner_setting`` when the key is
    present in the environment (``config.apply_settings_to_env`` projects saved
    settings there, so an owner edit and an env override are the same fact),
    else ``shipped_default``. Provenance only — never a second parse."""
    return "owner_setting" if runtime_setting(REVIEW_MAX_CYCLES_KEY, "") else "shipped_default"


def emit_review_cycles_exhausted(
    event_queue: Any, drive_root: Any, *, surface: str, task_id: str,
    cycles_paid: int, cap: int, enforcement: str, allowance: Optional[Dict[str, Any]] = None, **extra: Any,
) -> None:
    """The typed escalation event (D27): the durable ``events.jsonl`` append ALWAYS
    lands (the live queue path persists only task_checkpoint rows), and a live
    queue additionally gets the UI push. No new ledger. A code pool's event carries
    the work's ``code_review_allowance`` fact (scope, breakdown, this checkout)."""
    row = {"type": REASON_REVIEW_CYCLES_EXHAUSTED, "surface": str(surface), "task_id": str(task_id or ""),
           "cycles_paid": int(cycles_paid), "cap": int(cap), "enforcement": str(enforcement or ""),
           **({"allowance": allowance} if allowance else {}), **extra}
    try:
        stamped = {"ts": utc_now_iso(), **row}
        if drive_root:
            append_jsonl(pathlib.Path(str(drive_root)) / "logs" / "events.jsonl", stamped)
        if event_queue is not None:
            emit_log_event(event_queue, stamped, log_label="review cycles")
        else:
            # A queue-less server-process caller (e.g. the HTTP skill-review
            # ctx) still owes the ONE live frame: the raw sink copy of the
            # append above is suppressed, so push the addressed sibling here.
            from supervisor.log_addressing import address_handler_push
            from supervisor.message_bus import try_get_bridge

            bridge = try_get_bridge()
            if bridge is not None:
                bridge.push_log(address_handler_push(
                    pathlib.Path(str(drive_root)) if drive_root else None, dict(stamped)
                ))
    except Exception:
        log.debug("review_cycles_exhausted emission failed for %s", task_id, exc_info=True)


CODE_REVIEW_TOOLS = frozenset({"review_change", "commit_reviewed", "vcs_commit_reviewed"})
# What a canonical paid-wave row keeps of its attempt row: whose pool it is and which wave it was.
_PAID_WAVE_FIELDS = ("root_task_id", "review_budget_repo_key", "repo_key", "tool_name", "task_id", "attempt",
                     "review_retry_key", "started_ts", "review_record_id")


def note_paid_code_wave(ctx: Any, drive: Any, *, repo_key: str, tool_name: str, task_id: str, attempt: int) -> None:
    """Keep a paid commit-gate wave countable after its drive is gone: called at the paid stamp, it copies the
    accounting facts of the stamped attempt row on a task's OWN drive into the canonical attempt state
    (``AdvisoryReviewState.paid_code_waves``). Idempotent; a wave bought on the canonical drive needs none.
    Accounting never stops the dispatch it counts: a failed write is logged, and the wave stays counted from its
    drive while that drive is retained."""
    try:
        from ouroboros.review_ledger import ledger_root
        from ouroboros.review_state import ReviewStateMutation, load_state, update_state
        from ouroboros.review_state_custody import SEAT_LAUNCH_LOCK_WAIT_SEC

        canonical = ledger_root(ctx)
        if pathlib.Path(drive).resolve(strict=False) == canonical:
            return
        row = load_state(pathlib.Path(drive)).latest_attempt_for(repo_key=repo_key, tool_name=tool_name, task_id=task_id,
                                                                 attempt=int(attempt or 0))
        if row is None or not row.paid:
            return
        wave = {name: getattr(row, name) for name in _PAID_WAVE_FIELDS}
        same = lambda other: all(other.get(name) == wave[name] for name in _PAID_WAVE_FIELDS  # noqa: E731
                                 if name != "review_record_id")

        def keep(state: Any) -> Any:  # one receipt per send; a later call names the record the send's row now names
            known = next((other for other in state.paid_code_waves if isinstance(other, dict) and same(other)), None)
            if known is None:
                state.paid_code_waves.append(wave)
            elif wave["review_record_id"] and known.get("review_record_id") != wave["review_record_id"]:
                known["review_record_id"] = wave["review_record_id"]
            else:
                return ReviewStateMutation(None, changed=False)
            return ReviewStateMutation(None, changed=True)

        update_state(canonical, keep, lock_timeout_sec=SEAT_LAUNCH_LOCK_WAIT_SEC)
    except Exception:
        log.warning("paid review wave of %s was not noted on the canonical root", task_id, exc_info=True)


def paid_review_pool(ctx: Any, root_task_id: str, tool: str) -> tuple[int, tuple[str, ...]]:
    """``(paid waves, the roots whose waves they are)`` of the pool a ``tool`` review spends from, derived from the
    existing attempt state (P7: no counter file). The pool counts MONEY: every attempt that physically dispatched a
    wave (``paid``, stamped at dispatch) counts whatever its terminal; free refusals, replays and assembly failures
    (``paid=False``) never do. Code review is the work's one pool (``_code_waves``); result and skill waves keep their
    own allowance per root and kind."""
    root = str(root_task_id or "")
    if not root:
        return 0, ()
    if tool in ("review_result", "review_skill"):  # a root's allowance, wherever the material lives
        from ouroboros.review_state import load_state
        from ouroboros.tools.review_change_custody import review_state_root

        return sum(1 for item in load_state(review_state_root(ctx)).filter_attempts(tool_name=tool)
                   if item.paid and item.root_task_id == root), (root,)
    waves, roots, _unread = _code_waves(ctx, root, tool)
    return len(waves), roots


def _code_waves(ctx: Any, root: str, tool: str) -> tuple[Dict[Any, Any], tuple[str, ...], list]:
    """Every distinct paid code-review wave of the work ``root`` heads, by wave identity → the row holding it, the
    work's roots (``continuation_admission.continuation_ancestry``: ``root`` first, then the episodes it continues)
    and the sources that could not be read, each ``{"source", "at"}``: an attempt state (torn, or not the shape its
    writer keeps), a retained drive's placement, a Continue hop. They count as holding no wave, as ever, and are
    named: never a silent 0.

    Code review is ONE pool per WORK (owner 2A, 28.11): ``review_change`` and the commit gate spend the same allowance
    in every checkout, copy and repository, the tree's children included (their rows carry the root's id), and a
    Continue successor inherits what the roots it continues spent; an independent task starts its own. No repository
    decides membership: a hand-made copy has no host identity to compute, and the owner's rule needs none. Waves are
    read from the canonical state (every ``review_change`` row, a canonical-drive commit row, and
    ``note_paid_code_wave``'s row for a commit wave bought on a task's own drive), then, for rows older than those
    notes, from the calling drive and the retained own drives of the work's roots. One wave is counted once: by its
    review record where its row names one, else by its identity tuple (checkout, tool, task, attempt) with its retry
    key and start, so a copy of a recorded wave is that wave while two real legacy waves in two checkouts stay two.
    A canonical note stands for its exact send only (identity tuple, retry key and start; its record where both name
    one): its drive's own row is not counted again, while another send under the same local number stays another."""
    from ouroboros.review_ledger import ledger_root
    from ouroboros.review_state import AdvisoryReviewState, CommitAttemptRecord, _load_state_unlocked
    from ouroboros.review_state_records import _attempt_identity_tuple
    from ouroboros.source_retention import retained_task_roots
    from ouroboros.tools.review_change_custody import review_state_root
    from supervisor.continuation_admission import continuation_ancestry

    unread: list = []

    def load(drive: pathlib.Path) -> Any:
        try:  # the shape check every locked writer applies: a state of another shape is unread, not empty
            return _load_state_unlocked(drive, strict_attempt_authority=True)
        except Exception as exc:
            log.warning("review attempt state of %s unreadable for the paid count: %s", drive, exc)
            unread.append({"source": "attempt_state", "at": str(drive)})
            return AdvisoryReviewState()

    canonical = pathlib.Path(review_state_root(ctx) if tool == "review_change" else ledger_root(ctx)).resolve(strict=False)
    lineage: list = []
    roots = continuation_ancestry(canonical, root, lineage)
    unread.extend({"source": "continue_lineage", "at": episode} for episode in lineage)
    states = {str(canonical): load(canonical)}
    hidden: list = []
    for drive in (pathlib.Path(ctx.drive_root),
                  *(d for member in roots for d in retained_task_roots(canonical, member, gaps=hidden))):
        key = str(drive.resolve(strict=False))
        if key not in states:
            states[key] = load(drive)
    unread.extend({"source": "retained_drive", "at": path} for path in hidden)
    def counted(item: Any) -> bool:
        return bool(item.paid) and item.root_task_id in roots and item.tool_name in CODE_REVIEW_TOOLS

    def send(item: Any) -> tuple:  # one physical send: its local identity, retry key and start
        return (*_attempt_identity_tuple(item), item.review_retry_key, item.started_ts)

    notes = {send(note): note for note in (CommitAttemptRecord(ts="", commit_message="", status="reviewed", paid=True,
                                                               **{name: wave[name] for name in _PAID_WAVE_FIELDS if name in wave})
                                           for wave in states[str(canonical)].paid_code_waves) if counted(note)}
    bound = {key: note.review_record_id for key, note in notes.items()}  # a note's send -> the record its row names
    waves: Dict[Any, Any] = {}
    for item in (item for state in states.values() for item in state.attempts if counted(item)):
        key = send(item)
        if key in bound and (not bound[key] or not item.review_record_id or bound[key] == item.review_record_id):
            bound[key] = bound[key] or item.review_record_id  # its drive's own row of the noted send, not another one
            continue
        waves.setdefault(("record", item.review_record_id) if item.review_record_id else key, item)
    for key, record in bound.items():  # a noted send counts once, under its record where a row names one
        waves.setdefault(("record", record) if record else key, notes[key])
    return waves, roots, unread


_READ_SETTING = object()  # ``code_review_allowance``'s cap: the effective setting, unless the caller decided on one
UNKNOWN_CHECKOUT = "unknown checkout"  # a row naming no repository: never resolved against the current directory


def code_review_allowance(ctx: Any, root_task_id: str, tool: str = "commit_reviewed", *, checkout: Any = None,
                          cap: Any = _READ_SETTING) -> Optional[Dict[str, Any]]:
    """The work's code-review allowance as one typed fact (owner 2A), shown to the mind with a code review's answer,
    by ``review_status`` and in the exhaustion facts: ``paid`` waves of the work against ``cap`` (an int, or
    ``"unlimited"``) and its ``cap_source``, ``remaining``, the ``continues`` episodes, ``by_root`` (each episode's
    tree) and ``by_checkout``, a provenance breakdown keyed by the row's pinned budget owner
    (``review_budget_repo_key``: a host copy under its source; a row older than the pin resolves its own repository's
    owner now). ``checkout`` is this checkout's exact repository (default ``ctx.repo_dir``) and ``checkout_paid`` the
    waves whose rows froze that very repository, so a managed copy's wave is never its source's. A row naming no
    repository (the legacy ``__legacy_current_repo__`` sentinel, or none) is ``UNKNOWN_CHECKOUT``, counted in
    ``checkout_unknown``. ``cap`` is the number a caller already decided on, else the effective
    ``review_max_cycles()``. ``None`` for another kind of review or an unknown root. A source that could not be read
    (``_code_waves``) makes the count incomplete: ``floor`` is set, ``unread`` names each source, ``paid`` and
    ``checkout_paid`` count only what was read (``remaining`` is then at most what it says), and a Continue hop that
    could not be read sets ``lineage: "unproven"``, never a fresh work's proved zero. Any other failure raises
    (``allowance_field`` turns it into an absent fact, the gate fails open)."""
    root = str(root_task_id or "")
    if tool not in CODE_REVIEW_TOOLS or not root:
        return None
    from ouroboros.review_state import make_repo_key
    from ouroboros.review_state_records import _LEGACY_CURRENT_REPO_KEY
    from ouroboros.tools.review_change_custody import paid_repo_key

    waves, roots, unread = _code_waves(ctx, root, tool)
    owners: Dict[str, str] = {}

    def frozen(key: Any) -> str:  # the repository a row froze; a legacy or relative one is not a path to resolve
        text = str(key or "")
        return text if text != _LEGACY_CURRENT_REPO_KEY and pathlib.Path(text).is_absolute() else UNKNOWN_CHECKOUT

    def owner(key: str) -> str:  # equal keys share one provenance read; an unreadable binding keeps the repository
        if key not in owners:
            try:
                owners[key] = key if key == UNKNOWN_CHECKOUT else paid_repo_key(ctx, key)
            except Exception:
                log.debug("review copy provenance of %s unresolved", key, exc_info=True)
                owners[key] = key
        return owners[key]

    path = ctx.repo_dir if checkout is None else checkout
    try:  # a recorded wave's repository may be gone: its frozen key is then its address as it stands
        here = (UNKNOWN_CHECKOUT if not path else make_repo_key(pathlib.Path(path)) if pathlib.Path(path).exists()
                else frozen(path))
    except Exception:
        here = UNKNOWN_CHECKOUT
    by_checkout: Dict[str, int] = {}
    by_root: Dict[str, int] = {}
    here_paid = unknown = 0
    for item in waves.values():
        repository = frozen(item.repo_key)
        key = item.review_budget_repo_key or owner(repository)
        by_checkout[key] = by_checkout.get(key, 0) + 1
        by_root[item.root_task_id] = by_root.get(item.root_task_id, 0) + 1
        here_paid += int(repository == here != UNKNOWN_CHECKOUT)
        unknown += int(repository == UNKNOWN_CHECKOUT)
    limit = review_max_cycles() if cap is _READ_SETTING else cap
    paid = len(waves)
    return {"scope": "work", "root_task_id": root, "continues": list(roots[1:]), "paid": paid,
            "cap": UNLIMITED if limit is None else int(limit), "cap_source": review_max_cycles_source(),
            "remaining": UNLIMITED if limit is None else max(int(limit) - paid, 0),
            "by_checkout": by_checkout, "by_root": {member: by_root[member] for member in roots if member in by_root},
            "checkout": here, "checkout_paid": here_paid, **({"checkout_unknown": unknown} if unknown else {}),
            **({"floor": True, "unread": unread} if unread else {}),
            **({"lineage": "unproven"} if any(gap["source"] == "continue_lineage" for gap in unread) else {})}


def allowance_field(ctx: Any, root_task_id: str, tool: str, *, checkout: Any = None) -> Dict[str, Any]:
    """``{"code_review_allowance": fact}`` beside a code review's answer or a status read; ``{}`` for another kind of
    review, and when the state cannot be read: an absent fact, never an invented zero, and accounting never fails
    the answer it accompanies."""
    try:
        fact = code_review_allowance(ctx, root_task_id, tool, checkout=checkout)
    except Exception:
        log.warning("the code-review allowance of %s could not be read", root_task_id, exc_info=True)
        return {}
    return {"code_review_allowance": fact} if fact else {}


def allowance_words(fact: Optional[Dict[str, Any]]) -> str:
    """The exhaustion's words for a code pool (owner 2A): the work-wide scope and whether this checkout had any of
    its waves, said as never only when every source was read and every counted row names its repository; ``""``
    without a fact. No path or breakdown: where the waves went is the fact's alone, so a refusal carries it once
    and no folder name can break the JSON after it."""
    if not fact:
        return ""
    unproven = fact.get("floor") or fact.get("checkout_unknown")
    here = ("" if fact["checkout_paid"] or fact["checkout"] == UNKNOWN_CHECKOUT else
            "; no paid code review of this checkout was found in the states that could be read" if unproven
            else "; this checkout had no paid code review in this work")
    return (": review_change and the commit gate, its named look included, share one allowance across every "
            f"checkout, copy and repository the work reviews{here}")
