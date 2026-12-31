"""A host notice: one phrase, its next step and its details (DESIGN principle 7 and "Chat authorship and System rows").

A producer of an owner-facing System row whose facts are raw (an exception, a code, a path, a worker slot, a commit)
writes the row's ``text`` as one phrase in owner words, what happened, with no pictograph and nothing raw, and stamps
one typed ``notice`` beside it in the row's ``progress_meta`` (``fields``):

* ``code`` — the notice's stable code;
* ``step`` — the owner's next step, a key of ``STEPS``: a control or a place in the interface (a host that has scheduled the
  retry itself says so instead); absent when there is none;
* ``details`` — the raw facts, behind Details for the owner and beside the phrase for the mind;
* ``instruction`` — one line the owner acts on, as written: the exact command a step sends him to (a Git command);
* ``template`` and ``values`` — constant English with optional ``{name}`` slots (``phrase``). Values stay literal,
  except for explicit ``terms`` naming slots whose values are closed English UI labels, with the text and optional
  scope or code of their selector independent of the stored English. ``parts`` can carry several
  such clauses in one row (for example, one save changes multiple settings);
* ``lines`` — instead, a projection of the stored Stop receipt: each line is a literal string, said as written in
  every language (a blank, the agent's own words), or a list of such clauses joined by one space. The row's ``text``
  is exactly their English (``lines_text``); a reader that cannot say every clause says that text, never a lookup
  of it whole.

The canonical dialogue keeps one-line notices; a Stop's separate receipt and pending send keep its lines so a prior
host replays the same canonical row. History and live delivery project the lines, not a localized identity. The window
can repaint it when translations arrive; Copy reads the displayed line. Older rows without a notice keep the prefix
table in ``web/modules/host_notice_text.js``. Telegram shows the ``instruction`` below ``notice_line`` without raw
details; a rollback's command goes only to the paired private full mirror (``telegram_outbox._notice_text``). The mind
reads the step and details beside the phrase (``mind_text``). This module owns shared steps, closed legacy outcomes
and synthetic history templates, seeded by the existing language-event catalog. A producer can offer
its explicit template or constant UI keys in the install's data root; a read never writes or wakes the generator.
"""

from __future__ import annotations

import logging
import pathlib
import re
import threading
from functools import cache
from typing import Any, Dict, Mapping, Optional, Tuple

log = logging.getLogger(__name__)

# The owner's next steps, one sentence each, said after the phrase. The translation generator fills them by code
# (``ui_translation`` catalog ``notice.step``); a step uses the displayed name of a control or destination. A row
# whose host has scheduled its own retry says ``retry_self``.
STEPS: Dict[str, str] = {
    "restart": "Restart Ouroboros to recover.",
    "send_after_restart": "Send it again after Restart.",
    "raise_total_budget": "Raise Total budget in Dashboard → Costs.",
    "raise_monthly_limit": "Raise the limit for each month in Dashboard → Costs.",
    "choose_reviewer": "Run /review with a row this install can pay: any enabled row in Settings → Agents, or the Main model.",
    "evolution_start": "/evolve start resumes it.",
    "press_again": "You can press it again.",
    "try_again": "You can try it again.",
    "review_again": "Start a fresh review of this skill before you enable it or grant it access.",
    "reply_to_revert": "Reply if you want it reverted.",
    "reopen_project": "A message from you in this room or a new task reopens it.",
    "inspect_task": "Open the task's details before you start another run.",
    "open_calls": ("Calls (beta) in Extensions › Skills shows the selected model's window and lets you choose another "
                   "voice engine."),
    "larger_window": ("Choose a model with a larger window and send the request again: in the app, the model button under "
                      "the message box sets it for this chat, and Settings › Models sets the default for chats that "
                      "follow Main."),
    "retry_main_window": ("If this chat follows Main and the model supports that size, set Context window in "
                          "Settings › Models › Main, then send the request again. If the model cannot support that size, "
                          "choose one with a larger window."),
    "retry_local_context": ("If the local model supports that size, set Context length in Settings › Models › Local model "
                            "and restart it, then send the request again. Otherwise, choose a model with a larger window."),
    "retry_ollama_window": ("If this chat follows Main and the model supports that size, set Context window in Settings › "
                            "Models › Main and send the request again; Ollama may reload the model and use more memory. "
                            "Otherwise, choose a model with a larger window."),
    "required_book": ("Start a new task without this requirement: it reads only the chapters it needs. Or choose a "
                      "route with a larger window, or change the Context mode."),
    "restore_kept_changes": ("Check that you still need the saved changes and resolve any clashes with your current files "
                             "before running the Git command that comes with this message."),
    "inspect_then_restore_kept_changes": ("The automatic restore was interrupted: check the current files first, then put "
                                          "your local changes back with the Git command that comes with this message."),
    "update_ouroboros": ("Update Ouroboros to a newer version in Dashboard → Updates; where it runs from a container "
                         "image, deploy a newer image."),
    "deploy_newer_ouroboros": "Ask the administrator of this deployment for a newer version of Ouroboros.",
    "upgrade_ouroboros_package": ("Stop Ouroboros and upgrade its package. If you used uv, run uv tool upgrade ouroboros in a "
                                  "terminal. Then start Ouroboros again."),
    "retry_self": "Ouroboros keeps trying by itself.",  # its next check is already set
    "restore_access": "Restore the existing access, for example by re-enabling the connection. Ouroboros keeps trying by itself.",
    "rebind_watch": "Ask Ouroboros to set up this subscription again with the connection or item you want to use.",
    "restore_saved_queue": ("With Ouroboros stopped, restore the task queue from a working backup and keep the current "
                            "file. Some work may not return."),
    "check_api_connection": ("Check this key's balance, permissions, or endpoint in Settings → Accounts and keys "
                             "(or your provider dashboard)."),
    "contact_org_admin_key": ("This key is managed by your organization; contact your administrator to check its "
                              "balance or permissions."),
    "sign_in_again": "Sign in again from this work's card in the app; the reply then continues by itself.",
    "sign_in_then_retry": "Sign in again from this work's card in the app, then press Try again there.",
    "try_on_card": "Once access is back, press Try again on this work's card in the app; other choices are there too.",
}
_MISSES: Dict[Tuple[str, str], Tuple[int, set[str]]] = {}
_MISSES_CAP = 2_000  # per dictionary revision; the generator's own queue is bounded too
_MISSES_LOCK = threading.Lock()
_COUNT = re.compile(r"(?:0|-?[1-9][0-9]{0,15})\Z")  # drives plural selection only; the wire value stays text
_SLOT_TOKEN = re.compile(r"\{\{|\}\}|\{([A-Za-z_][A-Za-z0-9_]*)\}|[{}]")  # twin in web/modules/host_notice_text.js
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)

# Promotion's outcome words are closed even though its evidence and selected outcome are dynamic. Keep the
# template-free wire shape so these machine repeats still coalesce.
PROMOTION_CLAIM_INVALID = "Evolution's promotion was refused: its reviewed campaign claim is no longer valid."
PROMOTION_FAILED = "Promotion to Stable failed."
PROMOTION_SUCCESS = {
    "local": "Development is promoted to Stable.",
    "pushed": "Development is promoted to Stable and pushed to origin.",
    "push_failed": "Development is promoted to Stable, but only here: its push to origin failed.",
}

# A cause boot retries by itself stays in startup status; history has only the owner-ended waits and their close.
SAVED_QUEUE_WORDS = {
    "damaged": ("At start, work was held: the saved task queue was damaged and Emergency Stop could not be confirmed, "
                "so the file was left unchanged.", "restore_saved_queue"),
    "ambiguous": ("At start, work was held: the saved task queue contained an unresolved reference, so the file was "
                  "left unchanged.", "restore_saved_queue"),
    "newer": ("At start, work was held: the saved task queue was written by a newer version of Ouroboros, so the file "
              "was left unchanged.", "update_ouroboros"),
    "set_aside": ("The saved task queue is damaged. An exact copy was kept. If startup continues, work listed only in "
                  "that file will not return.", ""),
    "read": ("The saved task queue can be read again.", ""),
}

VERSION_SWITCH_DOORS = {"ui_rollback": "Rollback", "vcs_rollback": "Agent rollback",
                        "boot_smoke_rollback": "Automatic rollback", "update_replace": "Update"}
VERSION_SWITCH_CAUSES = {"quiescence_unconfirmed": "the app could not confirm that all running work had stopped",
                         "target_unreadable": "the app could not read the selected version",
                         "missing_constitution": "the selected version has no nonempty BIBLE.md",
                         "reset_record_unreadable": "the app could not verify the local Reset record",
                         "second_failure": "the export failed twice and was abandoned",
                         "abandonment_resumed": "an interrupted export was abandoned and the current data restored"}
VERSION_SWITCH_NO_CAUSE = "the app stopped before changing versions"


def version_switch_copy(door: str, cause: str) -> str:
    return f"{door} did not happen{': ' + cause if cause else ''}. The app is running the current version."


_UPDATE_OUTCOME_LEADS = {
    "managed_update_rollback_recorded": "The last update will be rolled back as the app restarts",
    "managed_update_rolled_back": "The last update was rolled back",
    "managed_update_not_applied": "The last update was not applied",
    "managed_update_finalized": "The update is in place",
    "managed_update_unfinished": "The last update did not finish cleanly",
}
_UPDATE_STASH_TAILS = {"restored": ", and your local changes were put back.", "": ".", "not_needed": ".",
                       "preserved": "; Git kept your local changes aside, so they are not lost."}
_UPDATE_STASH_PENDING = "; your local changes have not been put back yet."


def managed_update_source(code: str, stash_status: str) -> str:
    return _UPDATE_OUTCOME_LEADS[code] + _UPDATE_STASH_TAILS.get(stash_status, _UPDATE_STASH_PENDING)


# The code must name the exact closed English: a historical notice code can also accompany raw diagnostics.
_LEGACY_FIXED_PHRASES = {
    # Of the total budget, then the same three of the monthly limit (``budget_spent`` picks by place).
    "budget_exhausted": ("The total budget is spent, so this turn did not start.",
                         "The total budget is spent, so this task stopped before its next paid call.",
                         "Background consciousness wake-up stopped when the total budget was spent; unseen observations were kept for the next wake.",
                         "The monthly limit is reached, so this turn did not start.",
                         "The monthly limit is reached, so this task stopped before its next paid call.",
                         "Background consciousness wake-up stopped when the monthly limit was reached; unseen observations were kept for the next wake."),
    "body_adoption_adopted": ("A change Ouroboros prepared for its own code is now running.",),
    "body_adoption_superseded": ("A change Ouroboros adopted for its own code was replaced by a later checkout.",),
    "body_adoption_not_applied": ("A change Ouroboros prepared for its own code was not applied; the running code is unchanged.",),
    "body_adoption_unconfirmed": ("A change Ouroboros prepared for its own code is not confirmed yet.",),
    "context_capacity": tuple(
        "The next request, with the development handbook this task requires, does not fit this model's window" + suffix
        + ". The transcript and any files written so far are saved. "
        + "If Continue is available, it starts a new episode of the saved work with this same requirement, and may still not fit."
        for suffix in ("", "; it was not sent")),
    "deep_self_review_unavailable": ("Deep self-review cannot run on this reviewer row.",
                                     "Deep self-review could not be queued for this reviewer row."),
    "deep_self_review_not_admitted": ("Deep self-review could not be queued.",),
    "deep_self_review_error": ("Deep self-review stopped on an unexpected error.",
                               "The deep self-review ended without a readable report.",
                               "The deep self-review ended without a report: its model answered with nothing."),
    "delivery_unconfirmed": ("A message for a task was not confirmed as sent; no copy could be saved.",
                             "A message for a task was not confirmed as sent; a copy is saved."),
    "evolution_admission_refused": ("Evolution is paused: its next cycle was not admitted.",),
    "evolution_cycle_abandoned": ("An evolution cycle was abandoned: no change was absorbed, and the next cycle can start.",),
    "evolution_cycle_absorbed": tuple(
        "After restart, the running version's history included the evolution commit; " + review for review in (
            "it is not on the recent list of commits that landed despite a failed review or check, or without a review verdict.",
            "it landed despite a failed review or check, or without a review verdict.",
            "the recent landing records could not be read to check its review outcome.")),
    "evolution_start_refused": ("Evolution stayed off: the runtime state could not be read, so no campaign was started.",),
    "evolution_start_unsaved": ("Evolution did not turn on: the runtime state could not be saved.",),
    "finalization_withdrawn": ("The stop request was withdrawn because its condition no longer applies; if the task "
                               "already read it, it may still wrap up.",),
    "promotion_claim_invalid": (PROMOTION_CLAIM_INVALID,),
    "promotion_failed": (PROMOTION_FAILED,),
    "promoted": tuple(PROMOTION_SUCCESS.values()),
    "realtime_restart_required": ("This call cannot resume here. Start a new call in the room.",),
    "restart_cancelled": ("The restart was cancelled.",),
    "rollback_done": ("Ouroboros rolled its code back at its own request, but its restart could not be requested.",
                      "Ouroboros rolled its code back at its own request, and it is restarting."),
    "rollback_recorded": ("Ouroboros recorded a rollback at its own request; the code switches at the next restart, which could not be requested.",
                          "Ouroboros recorded a rollback at its own request; the code switches as it restarts."),
    "rollback_refused": ("Ouroboros asked to roll its code back, and the rollback was refused.",),
    "startup_bootstrap": ("Startup could not prepare this code.",
                          "Startup kept the current files to protect local changes.",
                          "Startup fell back to the recovery point: the working branch did not pass its import test and keeps that code for repair."),
    "task_exception": ("This task stopped on an unexpected error.", "This turn stopped on an unexpected error."),
    "task_reaper_wedged": ("A timed-out worker did not stop after repeated kills; its task keeps running rather than race a "
                           "process that may still be alive, and its slot is held.",),
    "conversation_degraded_executor": ("No conversation carrier could start, so this turn continues inside the server process.",),
    "turn_not_accepted": ("This turn was not accepted.",),
    "worker_crash_retry_exhausted": ("The task failed because its worker process kept crashing.",),
    "worker_crash_budget_pausing": ("Worker process died with budget-continuation evidence. The checkpoint was "
                                    "incomplete, unreadable, or already consumed. Completed actions were not retried; "
                                    "no exact continuation is available for this attempt.",),
    "worker_crash_owner_wait": ("Worker process died after an owner-wait checkpoint. Completed actions were not "
                                "retried; Continue starts a new work from this one's notes, and the saved state "
                                "goes after the days set in Keep finished work for.",),
    "worker_checkout_drift": (
        "A worker's checkout, read after it started, is not a descendant of the commit recorded in state; work continues.",
        "The running checkout is not a descendant of the commit recorded in state, though the worker matches the server and continues working.",
        "A worker's checkout, read after it started, could not be compared with the commit recorded in state; work continues.",
        "The checkout commit recorded in state could not be compared with the running checkout, though the worker matches the server and continues working.",
    ),
    "worker_slot_parked": ("A worker never confirmed it was ready, so its slot is set aside.",),
    "version_switch_refused": tuple(version_switch_copy(door, cause)
                                    for door in (*VERSION_SWITCH_DOORS.values(), "Version switch")
                                    for cause in ("", VERSION_SWITCH_NO_CAUSE, *VERSION_SWITCH_CAUSES.values())),
    **{f"saved_queue_{code}": (text,) for code, (text, _step) in SAVED_QUEUE_WORDS.items()},
    **{code: tuple(dict.fromkeys(managed_update_source(code, status) for status in (*_UPDATE_STASH_TAILS, "pending")))
       for code in _UPDATE_OUTCOME_LEADS},
}


def fixed_source(code: str, variant: int = 0) -> str:
    """English for an explicitly closed producer outcome; never pass diagnostic data to this lookup."""
    return _LEGACY_FIXED_PHRASES[code][variant]


@cache
def _fixed_phrases() -> dict[str, tuple[str, ...]]:
    from ouroboros.task_finalization import SALVAGE_INCIDENT_CODES, SERVER_SALVAGE_SUFFIX, fixed_provider_notice_sources

    sources = {**_LEGACY_FIXED_PHRASES, **fixed_provider_notice_sources()}
    for code in SALVAGE_INCIDENT_CODES:
        sources[code] += tuple(line + SERVER_SALVAGE_SUFFIX for line in sources[code])
    return sources


def legacy_fixed_sources() -> frozenset[str]:
    """Exact English recoverable from older generated entries, including passive Resume readers."""
    from ouroboros.work_stop import fixed_resume_refusal_sources

    sources = frozenset(text for phrases in _fixed_phrases().values() for text in phrases)
    return sources | fixed_resume_refusal_sources()


# Synthetic history rows have no send to offer their templates or terms. Language events queue these same keys.
HISTORY_TEMPLATES = {
    "origin_unreadable": "The retained opening of Project work {task} could not be read (its stored copy is missing or damaged).",
    "origin_visibility": "The visibility of a retained project opening could not be verified.",
    "origins_omitted": ("{n} more archived Project start message(s) are not shown here; their full copies are kept: "
                        "ask in this Project for its retained openings."),
    **{f"skill_{phase}": "Skill {kind}: `{target}` — " + phase
       for phase in ("queued", "running", "completed", "failed", "cancelled", "stale")},
    **{f"skill_kind_{kind}": kind for kind in (
        "operation", "install", "update", "uninstall", "review", "deps", "grant", "enable", "disable", "delete", "connect_mcp",
    )},
}


def skill_lifecycle_kind_terms(kind: str) -> TermRefs | None:
    """Only known job kinds are UI vocabulary; the job facts and other values stay literal."""
    text = HISTORY_TEMPLATES.get(f"skill_kind_{kind}")
    return {"kind": {"text": text, "scope": '[data-system-type="skill_lifecycle"]'}} if text is not None else None


class _Slots(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


TermRefs = Mapping[str, Mapping[str, str]]
CONTEXT_MODE_NAMES = {"max": "Max", "low": "Low", "nano": "Nano"}
_CONTEXT_MODE_SCOPE = ".chat-context-strip"
_CONTEXT_MODE_OPTION = {label: f'[data-mode="{mode}"]' for mode, label in CONTEXT_MODE_NAMES.items()}


def context_mode_term(mode: str) -> dict[str, str] | None:
    """The closed mode labels shared with the Main and Project composer selector."""
    return {"text": CONTEXT_MODE_NAMES[mode], "scope": _CONTEXT_MODE_SCOPE} if mode in CONTEXT_MODE_NAMES else None


def notice(code: str, *, step: str = "", details: Any = "", instruction: Any = "", template: str = "",
           values: Optional[Mapping[str, Any]] = None, terms: TermRefs | None = None,
           parts: Optional[list[dict]] = None) -> Dict[str, Any]:
    """Build the stored notice. An unknown step is a producer defect."""
    if step and step not in STEPS:
        raise ValueError(f"unknown host notice step {step!r}")
    made: Dict[str, Any] = {"code": str(code)}
    if step:
        made["step"] = step
    if raw := str(details or "").strip():
        made["details"] = raw
    if line := " ".join(str(instruction or "").split()):
        made["instruction"] = line
    if parts:
        made["parts"] = [_part(part) for part in parts]
    elif template:
        made.update(_part({"template": template, "values": values, "terms": terms}))
    return made


def fields(code: str, **kwargs: Any) -> Dict[str, Any]:
    """``{"notice": notice(...)}``, merged into a row's ``progress_meta``."""
    return {"notice": notice(code, **kwargs)}


def phrase(code: str, template: str, *, step: str = "", details: Any = "", terms: TermRefs | None = None,
           **values: Any) -> Tuple[str, Dict[str, Any]]:
    """Return the row's English source text and its translatable template, with slots kept separate."""
    meta = fields(code, step=step, details=details, template=template, terms=terms, values=values)
    return _english_part(meta["notice"]), meta


def _part(source: Mapping[str, Any]) -> Dict[str, Any]:
    values = source.get("values")
    values = {str(k): str(v) for k, v in values.items()} if isinstance(values, Mapping) else {}
    terms = source.get("terms")
    result = {"template": str(source.get("template") or ""), "values": values}
    if isinstance(terms, Mapping):
        normalized = {slot: {k: ref[k] for k in ("text", "scope", "code") if isinstance(ref.get(k), str) and ref[k]}
                      for slot, ref in terms.items() if slot in values and isinstance(ref, Mapping)
                      and isinstance(ref.get("text"), str) and ref["text"]}
        if normalized:
            result["terms"] = normalized
    return result


def _english_part(part: Mapping[str, Any]) -> str:
    return str(part.get("template") or "").format_map(_Slots(part.get("values") or {}))


def clause(template: str, *, terms: TermRefs | None = None, **values: Any) -> Dict[str, Any]:
    """One clause of a notice line: constant English, its literal values and any closed terms. A clause without
    words (a mark, ``{lead}`` holding a sentence as written) is never looked up nor offered for translation."""
    return _part({"template": template, "values": values, "terms": terms})


def _lines(raw: Any) -> Optional[list]:
    """The notice's lines, normalized; ``None`` for any other shape (the row's stored English then stands)."""
    if not isinstance(raw, list) or not raw:
        return None
    lines: list = []
    for line in raw:
        if isinstance(line, str):
            lines.append(line)
        elif isinstance(line, list) and line and all(
                isinstance(part, Mapping) and isinstance(part.get("template"), str) and part["template"]
                and host_slot_fields(part["template"]) is not None for part in line):
            lines.append([_part(part) for part in line])
        else:
            return None
    return lines


def lines_text(lines: list) -> str:
    """The English of a notice's lines: one space between a line's clauses, a newline between lines."""
    return "\n".join(line if isinstance(line, str) else " ".join(_english_part(part) for part in line)
                     for line in lines)


def lines_fields(code: str, lines: list) -> Dict[str, Any]:
    """A lines-only notice beside its exact English; ``code`` names the producer in diagnostics only.

    Older readers ignore this projection without a code. Its typed lines belong to the producing
    receipt and outbox; the shared dialogue append stays identical on either side of Restore."""
    if (made := _lines(lines)) is None:
        log.warning("host notice %s: malformed lines dropped; the row's English stands", code)
        return {}
    return {"notice": {"lines": made}}


def _said_clause(part: Mapping[str, Any], localized) -> str | None:
    """A clause of a notice's lines in the reader's language. One without words (a mark, a slot holding a sentence or
    a raw code as written) is never looked up, so no imported entry can reword, repeat or prefix it: its values stand
    as written and only its closed terms are read."""
    if _WORD.search(_SLOT_TOKEN.sub("", part["template"])):
        return _localized_part(part, localized)
    terms = {key: localized(ref["text"], code=ref.get("code", ""), scope=ref.get("scope", ""))
             for key, ref in (part.get("terms") or {}).items()}
    return None if None in terms.values() else part["template"].format_map(_Slots({**part["values"], **terms}))


def _localized_lines(lines: list, localized) -> str | None:
    """Every clause in the reader's language and every literal line as written; ``None`` if any clause lacks words."""
    said = [line if isinstance(line, str) else [_said_clause(part, localized) for part in line] for line in lines]
    if any(not isinstance(line, str) and None in line for line in said):
        return None
    return "\n".join(line if isinstance(line, str) else " ".join(line) for line in said)


def composed(code: str, parts: list[dict], *, step: str = "") -> Tuple[str, Dict[str, Any]]:
    """Several independent clauses in one English row and one structured notice."""
    meta = fields(code, parts=parts, step=step)
    return " ".join(_english_part(part) for part in meta["notice"].get("parts", ())), meta


def record_origin_gap(gaps, gap_notices, kind: str, **values: Any) -> None:
    """Preserve the English facts read by the mind; the browser also gets the producer's template."""
    if gaps is not None or gap_notices is not None:
        text, fields = phrase("origin_omission", HISTORY_TEMPLATES[kind], **values)
        if gaps is not None:
            gaps.add(text)
        if gap_notices is not None:
            gap_notices[text] = fields


def limit_word() -> str:
    """What a sentence calls the limit all works share, so nobody is sent to raise a number that no longer decides."""
    from ouroboros.settings_setup_contract import budget_month

    return "monthly limit" if budget_month() else "total budget"


def limit_spent() -> str:
    """The same limit with nothing left of it."""
    from ouroboros.settings_setup_contract import budget_month

    return "monthly limit is reached" if budget_month() else "total budget is spent"


def budget_spent(stopped: int = 0) -> Dict[str, Any]:
    """What that limit refused once it was spent: ``text``, the ``record`` with the owner's step to raise it, and the notice
    whose detail is its setting's key. ``stopped``: 0 a turn that did not start, 1 a task before its next paid call, 2 a
    wake-up of the consciousness' own clock."""
    from ouroboros.settings_setup_contract import MONTHLY_BUDGET_KEY, limit_key

    month = (key := limit_key()) == MONTHLY_BUDGET_KEY
    step, text = "raise_monthly_limit" if month else "raise_total_budget", fixed_source("budget_exhausted", stopped + 3 * month)
    return {"text": text, "record": f"{text} {STEPS[step]}", **fields("budget_exhausted", step=step, details=f"setting: {key}")}


def notice_meta(meta: Optional[Mapping[str, Any]], code: str, **kwargs: Any) -> Dict[str, Any]:
    """A row's ``progress_meta`` with the notice merged in."""
    return {**(meta or {}), **fields(code, **kwargs)}


def with_notice(kwargs: Mapping[str, Any], code: str, **notice_kwargs: Any) -> Dict[str, Any]:
    """A send's keyword arguments (a correlation's ``progress_meta`` among them) with the notice merged in."""
    return {**kwargs, "progress_meta": notice_meta(kwargs.get("progress_meta"), code, **notice_kwargs)}


def carried(kwargs: Mapping[str, Any], said: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """A send's keyword arguments with a ready notice (``said``, a refusal's or a phrase's fields) merged into their
    ``progress_meta``; unchanged when there is none."""
    if not (said and isinstance(said.get("notice"), Mapping)):
        return dict(kwargs)
    return {**kwargs, "progress_meta": {**(kwargs.get("progress_meta") or {}), "notice": dict(said["notice"])}}


def notice_of(row: Mapping[str, Any]) -> Dict[str, Any]:
    """The row's typed notice, or ``{}`` for every row written without one."""
    notice = row.get("notice") if isinstance(row, Mapping) else None
    return dict(notice) if isinstance(notice, Mapping) and ("lines" in notice or str(notice.get("code") or "")) else {}


def stored(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Stored fields only; reader language and step fallback are projections."""
    notice = notice_of(row)
    if "lines" in notice:
        return {}  # older generations omit this projection when replaying the same canonical append
    kept: Dict[str, Any] = {key: str(notice[key]) for key in ("code", "step", "details", "instruction")
                            if notice.get(key)}
    parts = notice.get("parts")
    if isinstance(parts, list) and parts and all(isinstance(part, Mapping) and part.get("template") for part in parts):
        kept["parts"] = [_part(part) for part in parts]
    elif notice.get("template"):
        kept.update(_part(notice))
    return kept


def mind_text(row: Mapping[str, Any]) -> str:
    """What the mind reads beside a notice row's phrase: its step, instruction and details, in English
    (BIBLE P1: the raw text an older row carried in its words stays in view)."""
    notice = notice_of(row)
    step = STEPS.get(str(notice.get("step") or ""), "")
    return (
        (f"\n[Step: {step}]" if step else "")
        + (f"\n[Instruction: {notice['instruction']}]" if notice.get("instruction") else "")
        + (f"\n[Details: {notice['details']}]" if notice.get("details") else "")
    )


def notice_line(row: Mapping[str, Any], lang: Optional[str] = None, *, drive_root: Optional[pathlib.Path] = None,
                record_misses: bool = False) -> str:
    """Telegram's and Copy's one line of a host row in the install's language (``line_parts`` joined)."""
    return " ".join(part for part in line_parts(row, lang, drive_root=drive_root, record_misses=record_misses) if part)


def _authored(row: Mapping[str, Any]) -> bool:
    return (row.get("role") in ("assistant", "user") or (not row.get("role") and row.get("direction") in ("in", "out"))
            or row.get("narration") is True or bool(row.get("declared_author")) or row.get("provenance") == "agent_note"
            or (row.get("system_type") or row.get("type")) in SIGNED_HOST_TYPES)


def line_parts(row: Mapping[str, Any], lang: Optional[str] = None, *, drive_root: Optional[pathlib.Path] = None,
               record_misses: bool = False) -> Tuple[str, str]:
    """Render the phrase and step from one dictionary snapshot, or both from the English record.

    Only a send can offer keys. A typed step, explicit template or exact known legacy phrase can be queued.
    Authored, signed and diagnostic text offers nothing; details, instructions and non-term values are literal.
    """
    text = str(row.get("text") if row.get("text") is not None else row.get("content") or "")
    if _authored(row):
        return text, ""
    notice = notice_of(row)
    pause = (row.get("system_type") == "task_pause_notice" and row.get("role") == "system"
             and row.get("pause_reason") == "authority")
    if not (notice or pause):
        return text, ""
    lines = _lines(notice["lines"]) if "lines" in notice else None
    if "lines" in notice and (lines is None or lines_text(lines) != text):
        return text, ""  # not exactly these words: they stand as written, never looked up whole
    step = "" if lines else str(notice.get("step") or "")
    step_text = STEPS.get(step, "")
    parts = [] if lines else notice.get("parts") or ([notice] if notice.get("template") else [])
    english_text = " ".join(_english_part(part) for part in parts) if parts else text
    from ouroboros import i18n_memory as memory
    from ouroboros.ui_language import is_english, words_tag

    tag = words_tag(memory.current_language() if lang is None else lang)
    english = is_english(tag)
    root = memory._drive_root(drive_root)
    doc = tag and memory.cached_memory(root, tag) or {}
    if english and not doc.get("entries"):
        return english_text, step_text
    entries = doc.get("entries", {})
    missing = {}

    def localized(source: str, *, code: str = "", scope: str = "", n: int | None = None,
                  offer: bool = True) -> str | None:
        key = memory.CODE_PREFIX + code if code else memory.key_text(source)
        if scope and not code:  # a stable code selects the catalog; CSS scopes apply to text keys only
            option = _CONTEXT_MODE_OPTION.get(source) if scope == _CONTEXT_MODE_SCOPE else None
            for selector in ((option, scope) if option else (scope,)):
                entry = entries.get(key + memory.SCOPE_SEPARATOR + selector)
                if memory.translates(entry, source) and (scoped := memory.entry_text(entry, doc)) is not None:
                    return scoped or None
        entry = entries.get(key)
        if memory.translates(entry, source) and (value := memory.entry_text(entry, doc, n)):
            return value
        if english:
            return source
        if record_misses and offer:
            missing[key] = source
        return None

    trusted = record_misses and not parts and not lines and text in _fixed_phrases().get(notice.get("code"), ())
    said = ([_localized_lines(lines, localized)] if lines else [_localized_part(part, localized) for part in parts]
            if parts else [localized(text, offer=trusted) if text else ""])
    next_step = localized(step_text, code="notice.step." + step) if step_text else ""
    if missing:
        _offer_misses(missing, root, tag, int(doc.get("revision") or 0), host_template=True)
    if next_step is None or any(part is None for part in said):
        return english_text, step_text
    return " ".join(said), next_step


def host_slot_fields(template: str) -> set[str] | None:
    """Actual named replacements. Escapes are literal; stray braces and other field syntax are invalid."""
    fields = set()
    for token in _SLOT_TOKEN.finditer(template):
        if token[1]:
            fields.add(token[1])
        elif len(token[0]) == 1:
            return None
    return fields


def interpolation_compatible(source: str, value: str, *, host_template: bool = False) -> bool:
    fields = host_slot_fields(source)
    # Text-key imports need no producer stamp when the English exposes plain named slots.
    # Other dialects (e.g. Python format specs and literal chrome) keep their existing validation.
    return (not host_template and not fields) or (fields is not None and host_slot_fields(value) == fields)


def _localized_part(part, localized) -> str | None:
    """A clause of only slots and punctuation (``{setting}: {old} → {new}.``) has no word to translate: it is never
    offered to the generator and renders from its values as written, unless the memory already keeps its phrase;
    its named terms are still read."""
    template = part["template"]
    values = dict(part.get("values") or {})
    words = bool(_WORD.search(_SLOT_TOKEN.sub("", template)))
    translated = (localized(template, n=_plural(values)) if words
                  else localized(template, offer=False) or template)
    terms = {key: localized(ref["text"], code=ref.get("code", ""), scope=ref.get("scope", ""))
             for key, ref in (part.get("terms") or {}).items()}
    if translated is None or any(value is None for value in terms.values()):
        return None
    slots = host_slot_fields(translated)
    filled = {**values, **terms}
    if slots is None or slots != host_slot_fields(template) or not slots <= filled.keys():
        return None  # a stored or freshly received translation cannot drop a fact or invent a slot
    return translated.format_map(filled)


def _plural(values: Mapping[str, Any]) -> int | None:
    count = str(values.get("n", ""))
    n = int(count) if _COUNT.fullmatch(count) else None
    return n if n is not None and abs(n) <= 2**53 - 1 else None


def with_instruction(row: Mapping[str, Any], line: str) -> str:
    """The text a reader without Details (Telegram) sends for a host row: its one line, then the notice's typed
    ``instruction`` after one blank line, as written; the line alone for every other row (its details stay behind
    Details in the window)."""
    instruction = "" if _authored(row) else str(notice_of(row).get("instruction") or "").strip()
    return f"{line}\n\n{instruction}" if line and instruction else line


def phrase_only(row: dict) -> dict:
    """A delivery view without the typed notice (including its step, details and instruction)."""
    if not (notice := notice_of(row)):
        return row
    return {**{key: value for key, value in row.items() if key != "notice"},
            "text": str(notice.get("phrase") or row.get("text") or "")}


def view(row: Mapping[str, Any], *, drive_root: Optional[pathlib.Path] = None, record_misses: bool = False,
         lang: Optional[str] = None, stop_notices: Optional[Mapping[tuple, dict]] = None) -> Dict[str, Any]:
    """The notice a reader is sent with a row (its live frame, a history read): the stored fields plus ``line``, the
    assembled phrase and step in the install's language, and ``phrase``, that line's phrase alone (a reader that sets
    the step under the phrase). ``{}`` for a row without a notice. Only the send passes ``record_misses``; a read
    (history, search, an operation) neither writes nor wakes the generator."""
    if _authored(row):
        return {}
    raw = notice_of(row)
    if not raw and stop_notices:
        from ouroboros.owner_stop_receipt import saved_notice_key

        raw = stop_notices.get(saved_notice_key(row), {})
    if "lines" in raw:
        # The reader assembles the lines itself and gets no ``line``: an older window takes a notice's line for the
        # row's words and looks that text up whole, where an imported entry could replace the agent's own words.
        text = row.get("text") if row.get("text") is not None else row.get("content")
        lines = _lines(raw["lines"])
        if lines is None or lines_text(lines) != str(text or ""):
            return {}
        notice = {"lines": lines}
        if record_misses:
            try:
                line_parts({**row, "notice": notice}, lang, drive_root=drive_root, record_misses=True)
            except Exception:  # offering words never holds the row
                log.debug("host notice lines not offered", exc_info=True)
        return {"notice": notice}
    if not (notice := stored(row)):
        return {}
    try:
        parts = line_parts({**row, "notice": notice}, lang, drive_root=drive_root, record_misses=record_misses)
    except Exception:  # a translation fault never holds the row: the English it was written in stays its line
        log.debug("host notice line not assembled; the stored words stand", exc_info=True)
        text = row.get("text") if row.get("text") is not None else row.get("content")
        parts = str(text or ""), STEPS.get(str(notice.get("step") or ""), "")
    notice["line"], notice["phrase"] = " ".join(part for part in parts if part), parts[0]
    if step_text := STEPS.get(notice.get("step", "")):
        notice["step_text"] = step_text
    return {"notice": notice}


def step_catalog() -> Dict[str, str]:
    """The steps for the translation generator (``ui_translation._core_catalogs``)."""
    return dict(STEPS)


def _offer_misses(missing: dict[str, str], root: pathlib.Path, tag: str, revision: int, *, host_template: bool) -> None:
    """An offer fast-path lasts only for this installation's dictionary revision (Regenerate changes it).

    The generator's queue dedupes across processes and revisions. A refused offer is eligible again.
    """
    bucket = (str(root), tag)
    with _MISSES_LOCK:
        prior, seen = _MISSES.get(bucket, (-1, set()))
        if prior != revision or len(seen) >= _MISSES_CAP:
            seen = set()
            _MISSES[bucket] = revision, seen
        keys = [key for key in missing if key not in seen][:_MISSES_CAP - len(seen)]
        seen.update(keys)
    if not keys:
        return
    recorded = False
    try:
        from ouroboros import i18n_memory as memory
        from ouroboros.ui_translation import on_language_event

        result = memory.record_missing(root, tag, [{"key": key, "context": {"source": missing[key], "role": "host-text"}}
                                                    for key in keys], once=True, host_template=host_template)
        recorded = not result.get("dropped")
        if result["accepted"]:
            on_language_event("missing", root, tag)
    except TimeoutError:
        log.warning("Host notice translation queue busy for %s; %d offer(s) not recorded", tag, len(keys))
    except Exception:
        log.warning("Host notice translation offer failed for %s; %d offer(s) not recorded", tag, len(keys), exc_info=True)
    if not recorded:
        with _MISSES_LOCK:
            seen.difference_update(keys)


# --- standalone System rows & lossless machine-repeat coalescing ------------------------------

# Signed/authored System rows whose words belong to their author/signer and never coalesce.
SIGNED_HOST_TYPES = frozenset({"reminder", "safety_notice", "skill_notice", "project_notice", "agent_note_received"})


def project_notice_skill(row: Mapping[str, Any]) -> str:
    """Issuer from the Project notice writer's row stamp, never the displayed words."""
    return (str(row.get("source") or "").strip() if row.get("direction") == "system" and row.get("type") == "project_notice"
            and str(row.get("client_message_id") or "").startswith("project-notice:") else "")


def project_notice_receipt(skill: str) -> str:
    return f"Notice · {skill}"


def project_notice_words(row: Mapping[str, Any]) -> str:
    """The program's exact words. Only the earlier draft stored them after its receipt in ``text``."""
    if "agent_note_text" in row:
        body = row["agent_note_text"]
        return body if isinstance(body, str) else ""
    receipt, separator, words = str(row.get("text") or "").partition("\n")
    return words if separator and receipt == project_notice_receipt(project_notice_skill(row)) else ""


def project_notice_display(row: Mapping[str, Any]) -> str:
    """The ordinary signed System bubble (not the canonical text old readers see); empty for other rows."""
    if not (skill := project_notice_skill(row)):
        return ""
    receipt = project_notice_receipt(skill)
    return f"{receipt}\n{body}" if (body := project_notice_words(row)) else receipt


# System/host row types that already have a dedicated task, card, portal, quiz or transport carrier.
_NON_STANDALONE_HOST_TYPES = frozenset({
    "task_summary", "project_completion_summary", "project_started", "project_handoff",
    "project_question_pointer", "relay_entry", "routing_options", "origin_omission",
    "quiz_answer", "quiz_closed", "presence_delivery", "cancel_receipt", "custody_notice",
    "acceptance_late_settlement", "call_open",
})


# Standalone conversation System rows whose ``task_id`` names their subject (never a task card).
_SUBJECT_TASK_HOST_TYPES = frozenset({
    "terminal_incident", "task_not_started", "task_start_unconfirmed", "steer_not_delivered",
})


def standalone_host_row(row: Mapping[str, Any], author: Mapping[str, Any]) -> bool:
    """Whether a chat row is a standalone host System notice shown in the conversation feed.

    Shared SSOT across ``dialogue_provenance.row_class`` (room/other-room memory views) and
    ``consciousness_wake._row_kind`` so unknown future standalone host types default to visible
    without hardcoding a per-type allowlist.
    """
    if author.get("kind") != "host":
        return False
    kind = str(row.get("type") or row.get("system_type") or "")
    if kind in _NON_STANDALONE_HOST_TYPES or author.get("type") == "call_open" or author.get("via") == "secret_request":
        return False
    from ouroboros.subagent_messages import is_conversation_card_content

    if is_conversation_card_content(row, kind) or row.get("card_row") is True:
        return False
    task = str(row.get("root_task_id") or row.get("task_id") or "").strip()
    if task and kind not in _SUBJECT_TASK_HOST_TYPES:
        return False
    if "text_chars" in row:
        return bool(int(row.get("text_chars") or 0) or row.get("notice") or kind in _SUBJECT_TASK_HOST_TYPES)
    return bool(str(row.get("text") or row.get("content") or "").strip() or notice_of(row) or kind in _SUBJECT_TASK_HOST_TYPES)


def is_coalescible_machine_notice(row: Mapping[str, Any], author: Mapping[str, Any]) -> bool:
    """Strict eligibility for lossless repeat coalescing: pure machine host notices only.

    Human/owner/Ouroboros/child/agent rows, signed words (reminder/safety/skill), untyped
    legacy prose, and templated phrases carrying authored values are never coalesced.
    """
    if not standalone_host_row(row, author):
        return False
    kind = str(row.get("type") or row.get("system_type") or "")
    if kind in SIGNED_HOST_TYPES:
        return False
    notice = notice_of(row)
    if not notice or any(notice.get(key) for key in ("template", "values", "parts", "lines")):
        return False
    return True


def machine_notice_payload_key(row: Mapping[str, Any]) -> str:
    """Canonical SHA-256 over the full stored row minus occurrence ``ts`` (type, text, Details, instruction, etc.)."""
    import hashlib
    import json

    canonical = {str(k): v for k, v in row.items() if k != "ts"}
    raw = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8", errors="surrogatepass")).hexdigest()


def coalesce_room_host_items(
    pairs: list[tuple[str, Dict[str, Any]]],
    texts: Mapping[str, Dict[str, Any]],
) -> list[Dict[str, Any]]:
    """Collapse non-adjacent identical machine host notices within one open room, anchored at newest.

    Preserves all non-coalescible rows verbatim in place. For any group with N > 1 occurrences,
    only the newest occurrence is emitted (keeping its own ``pos``/``address``/``ts`` so read
    accounting credits only the shown representative). ``positions`` keeps the occurrences' ordinals and
    ``stored_bounds`` encloses them by physical coordinate for a reader, irrespective of the display order.
    """
    from ouroboros.memory_view_rows import row_mark

    groups: Dict[str, list[int]] = {}
    for idx, (row_sha, item) in enumerate(pairs):
        if item.get("kind") != "host" or item.get("again"):
            continue
        raw = texts.get(row_sha)
        if not isinstance(raw, Mapping) or not is_coalescible_machine_notice(raw, {"kind": "host"}):
            continue
        groups.setdefault(machine_notice_payload_key(raw), []).append(idx)

    skip: set[int] = set()
    anchor_meta: Dict[int, list[int]] = {}
    for indices in groups.values():
        if len(indices) > 1:
            skip.update(indices[:-1])
            anchor_meta[indices[-1]] = indices

    out: list[Dict[str, Any]] = []
    for idx, (_row_sha, item) in enumerate(pairs):
        if idx in skip:
            continue
        if idx in anchor_meta:
            members = [pairs[i][1] for i in anchor_meta[idx]]
            reordered = any("reader_rank" in member for member in members)

            def rank(member):
                return member.get("reader_rank", member["pos"])

            first, last = min(members, key=rank), max(members, key=rank)
            positions = tuple(member["pos"] for member in members)
            a, b = (first, last) if reordered else (members[0], members[-1])
            note = f"\n  [Repeated ×{len(members)}, {row_mark(a, b)}; interleaved rows remain in place]"
            item = {
                **item,
                "line": item["line"] + note,
                "first": first["address"],
                "first_ts": str(first.get("ts") or ""),
                "first_pos": min(positions),
                "last": last["address"],
                "last_ts": str(last.get("ts") or ""),
                "last_pos": max(positions),
                "stored_bounds": (first["address"], last["address"]),
                **({"stored_seqs": (first.get("seq"), last.get("seq"))} if "seq" in first or "seq" in last else {}),
                **({"stored_rank": [rank(first), rank(last)]} if reordered else {}),
                "positions": positions,
                "occurrences": len(members),
            }
        out.append(item)
    return out


def coalesce_wake_host_events(
    events: tuple[tuple[str, Optional[int], str], ...],
    host_rows: Mapping[int, Mapping[str, Any]],
) -> list[tuple[str, Optional[int], str]]:
    """Collapse identical machine ``host_notice`` occurrences in one wake's display, anchored at newest."""
    from ouroboros.chat_chain import format_address, row_address

    groups: Dict[Tuple[str, str], list[int]] = {}
    for idx, (kind, offset, _line) in enumerate(events):
        if kind != "host_notice" or offset is None:
            continue
        raw = host_rows.get(offset)
        if not isinstance(raw, Mapping) or not is_coalescible_machine_notice(raw, {"kind": "host"}):
            continue
        key = (str(raw.get("chat_id") or ""), machine_notice_payload_key(raw))
        groups.setdefault(key, []).append(idx)

    skip: set[int] = set()
    anchor_meta: Dict[int, list[int]] = {}
    for indices in groups.values():
        if len(indices) > 1:
            skip.update(indices[:-1])
            anchor_meta[indices[-1]] = indices

    out: list[tuple[str, Optional[int], str]] = []
    for idx, (kind, offset, line) in enumerate(events):
        if idx in skip:
            continue
        if idx in anchor_meta:
            first_row = host_rows[events[anchor_meta[idx][0]][1]]  # type: ignore[index]
            last_row = host_rows[events[anchor_meta[idx][-1]][1]]  # type: ignore[index]
            first_ts = str(first_row.get("ts") or "time not recorded")
            last_ts = str(last_row.get("ts") or "time not recorded")
            first_addr = format_address(row_address(first_row))
            last_addr = format_address(row_address(last_row))
            line = (
                f"{line}\n  [Repeated ×{len(anchor_meta[idx])} in this wake window, {first_ts} → {last_ts}; "
                f"first {first_addr} .. last {last_addr}]"
            )
        out.append((kind, offset, line))
    return out
