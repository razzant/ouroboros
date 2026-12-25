"""The translation generator: the LIGHT model fills the install's translation memory.

Nothing here decides what the interface says. The English source is authored in the
code; this module asks the light model slot for the same strings in the install's
language (``OUROBOROS_UI_LANGUAGE``) and writes the answers into the memory
(``ouroboros/i18n_memory.py``) as ``generated`` entries, below every owner pin and
every imported pack.

What gets translated, and when:

* **Catalog codes** — the host's closed code→sentence tables (task headline words, cause
  sentences, question status, routing refusal causes, a notice's next steps; Telegram's own lines register
  through ``register_catalog``). They are enumerable, so a language choice, a regenerate
  or a boot re-check queues every code the memory lacks and every generated code whose
  English changed (``source_hash``), and an owner pin is never touched.
* **Misses** — strings the browser overlay or a host seam could not translate
  (``POST /api/ui/i18n/missing``): rendered chrome keyed by its English, ``code:`` keys
  with their English in the context, ``fmt`` templates with their placeholders. They
  sit in the bounded pending queue and are translated in batches as they arrive, so a
  self-modification that adds a label is translated the first time the label renders.

How: one worker thread per process (single-flight, woken by the gateway hooks), one
accounted light-model call per batch of up to ``BATCH_KEYS`` keys with a stable prefix
(rules, the language profile and its lexicon, the plural categories) so the provider's
prompt cache carries the fixed part. Every answer is validated before it is written: a
value may use only the placeholders its source has, never markup, and a plural key
answers one form per CLDR category the browser recorded. An invalid or missing answer
goes back to the queue with its attempt count; a key whose answers failed ``MAX_ATTEMPTS``
batches is refused durably (the memory's ``refused`` ledger, cleared by Regenerate) and
logged — a transport bound, not a judgement. A transport, provider, budget or output-limit
failure requeues the batch WITHOUT counting an attempt: an outage must not turn into
permanent English. A batch cut by the output budget is a failed batch, never a partially
trusted one. Each applied batch broadcasts
``ui_i18n_updated`` so every client repaints from the new revision.

A Telegram panel asks for its own words (``request_words``): the same worker takes exactly
those keys from the same queue and writes them without that frame, so a press on the phone
wakes neither the other waiting rows nor an open window; an ordinary batch leaves them alone,
and what a person is shown as waiting counts them out (``i18n_memory.ordinary_row``).
The window reads them with its next dictionary; an ordinary run that ends with nothing new of
its own sends the one owed frame, unless a later revision's frame was handed on since. Every
writer in this process hands its frame on through ``announce`` (an ordinary batch, an Import, a
Regenerate, an owner pin relayed by the host or broadcast directly, and this catch-up). Under
the worker's one short lock, per data root and language, a revision a taken frame already told
of (that one or a later one, as a pin delayed in the host's queue may arrive) sends nothing and
settles nothing; a newer one is enqueued without blocking, and only a frame the server loop took
moves that mark and settles the quiet write it covers. The file's revision, which a refusal also
advances, never does. A memory file rewound by hand under a running process is not followed:
its lower revisions read as told until the process restarts.

A free-text language ("Quenya", "invent a language and translate everything into it")
becomes a language profile through ``resolve_language_request``: one light call answers
the tag (a real BCP-47 tag, or ``art-x-<slug>`` for an invented language), the label,
the direction, an instruction for the generator and — for a rare or invented language —
a lexicon every later batch reuses. Without a credentialed model the gateway says so
(``language_needs_model``) instead of guessing.

Cost: every call runs under ``UsageScope(category="ui_translation", non_task_operation=True)``
with the install's global budget, like the update letter; a budget refusal stops the
run and keeps the queue (attempts untouched).
"""

from __future__ import annotations

import json
import logging
import pathlib
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from ouroboros import i18n_cleanup, i18n_memory as memory
from ouroboros.ui_language import invented_language_tag, is_english, normalize_language_tag
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

SYSTEM_TASK_ID = "system:ui_translation"
USAGE_CATEGORY = "ui_translation"
# Output budget of ONE batch call (a hundred short strings with plural forms fit in a
# fraction of this; the stop marker, not the number, decides a cut).
UI_TRANSLATION_MAX_TOKENS = 16384
BATCH_KEYS = 100
MAX_ATTEMPTS = 3
_SLUG_RE = re.compile(r"[^a-z0-9]+")

CatalogTable = Callable[[], Dict[str, str]]
_EXTRA_CATALOGS: Dict[str, Tuple[CatalogTable, str]] = {}
# Ordinary rows taken from the queue for the batch at the model right now, per language: the
# gateway adds them to the pending count so the status never dips mid-batch.
_IN_FLIGHT: Dict[str, int] = {}


class LanguageResolveError(RuntimeError):
    """A free-text language could not become a profile; ``code`` and ``status`` are the gateway's."""

    def __init__(self, code: str, message: str, status: int = 502) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


# ---------------------------------------------------------------------------
# the catalog: code → English, from the tables that own the English
# ---------------------------------------------------------------------------


def register_catalog(prefix: str, table: CatalogTable, note: str) -> None:
    """A host table of ``key → English sentence`` translated by code ``code:<prefix>.<key>``
    (Telegram's lines register here from the skill; the core tables are built in). A table
    registered after boot — a skill enabled later, a self-modification — is queued for the
    chosen language at once, so its rows never wait for the next language event."""
    _EXTRA_CATALOGS[str(prefix)] = (table, str(note))
    root = _WORKER.drive_root
    tag = memory.current_language()
    if root is None or not tag or is_english(tag):
        return
    try:
        if enqueue_catalog(root, tag, prefixes=(str(prefix),)):
            _WORKER.schedule(root)
    except Exception:
        log.debug("ui translation: late catalog %s not queued", prefix, exc_info=True)


def _core_catalogs() -> Dict[str, Tuple[Dict[str, str], str]]:
    from ouroboros import project_dialogue as pd
    from ouroboros.consciousness_view import SWITCH_PREVIEW_COPY
    from ouroboros.host_notice import step_catalog

    return {
        # This message first appears *during* a dictionary repaint, when lookups are passive.
        "chat.find": ({"translations_changed": "Translations changed. Search again for current results.",
                       "retry": "Try again"},
                      "Find in chat: the old results refer to wording that has changed"),
        "consciousness.preview": (SWITCH_PREVIEW_COPY,
                                  "Consciousness switch consequences; names are supplied as written; n is a count"),
        "notice.step": (step_catalog(), "the next step said after a System notice: a control or a place in the interface"),
        "task.headline": ({**pd.OUTCOME_PHASE_HEADLINE, "quiet": pd.QUIET_RUN_HEADLINE},
                          "the one-word status headline of a task card (Working, Done, Failed…)"),
        # The historical translation key names a registry read failure, not a generic unknown delivery.
        "task.cause": ({**pd.TASK_CAUSE_PHRASES,
                        "terminal_delivery_unknown": pd.TERMINAL_DELIVERY_REGISTRY_UNREADABLE},
                       "one sentence under a finished task explaining why its answer was or was not signed off"),
        "task.delivery": ({"unconfirmed": pd.TASK_CAUSE_PHRASES["terminal_delivery_unknown"]},
                          "delivery of a final answer is unconfirmed, with no established cause"),
        "question.status": (pd.QUESTION_STATUS,
                            "the status line of a question Ouroboros asked its human"),
        "routing.refusal": (pd.ROUTING_REFUSAL_CAUSES,
                            "the clause after 'Not started:' / 'Not moved:' / 'Not answered:' under a message"),
    }


def catalog_entries() -> Dict[str, Dict[str, Any]]:
    """Host code tables plus text keys for passive notice producers that never offer misses."""
    from ouroboros.composer_cognition import MODEL_CHOICE_NOTICE_TEMPLATES
    from ouroboros.gateway.owner_settings import settings_notice_catalog
    from ouroboros.gateway.ws import WS_NOTICE_TEMPLATES
    from ouroboros.host_notice import HISTORY_TEMPLATES, legacy_fixed_sources
    from ouroboros.reply_wait import REPLY_WAIT_NOTICE_TEMPLATES
    from ouroboros.server_liveness import BOOT_NOTICE_TEMPLATES, HELD_WORDS

    out = {memory.key_text(text): {"text": text, "context": {"table": prefix, "role": "host-text", "note": note}}
           for prefix, templates, note in (
               ("notice.history", HISTORY_TEMPLATES.values(), "Archived project openings and retained skills"),
               ("notice.fixed", sorted(legacy_fixed_sources()), "Fixed System notices"),
               ("notice.ws", (*WS_NOTICE_TEMPLATES.values(), *MODEL_CHOICE_NOTICE_TEMPLATES.values()), "Chat connection and composer notices"),
               ("notice.boot", (*BOOT_NOTICE_TEMPLATES.values(), *HELD_WORDS.values()), "Startup and recovery notices"),
               ("notice.reply_wait", REPLY_WAIT_NOTICE_TEMPLATES.values(), "Telegram messages about a reply that waits for its model"),
               ("notice.reconnect", ("Restart complete",), "First chat connection after an update"),
           ) for text in templates}
    out.update({key: {"text": text, "context": {"table": "notice.settings", "role": "host-text", "note": note}}
                for key, (text, note) in settings_notice_catalog().items()})
    tables: Dict[str, Tuple[Any, str]] = {**_core_catalogs(), **_EXTRA_CATALOGS}
    for prefix, (table, note) in tables.items():
        rows = table() if callable(table) else table
        for key, text in dict(rows or {}).items():
            if not isinstance(text, str) or not text.strip():
                continue
            out[f"{memory.CODE_PREFIX}{prefix}.{key}"] = {"text": text, "context": {"table": prefix, "note": note}}
    return out


def catalog_source_hashes() -> Dict[str, str]:
    """The current English of every catalog code, hashed, for the memory's stale count."""
    return {key: memory.source_hash(item["text"]) for key, item in catalog_entries().items()}


def _catalog_offers(entries: dict, prefixes: Optional[Tuple[str, ...]] = None) -> dict[str, dict]:
    """Talk only about missing or stale catalog keys; owner pins and imports are already answered."""
    items: dict[str, dict] = {}
    for key, item in catalog_entries().items():
        if prefixes is not None and item["context"].get("table") not in prefixes:
            continue
        current = entries.get(key)
        if current is None:
            items[key] = {"key": key, "context": {"source": item["text"], **item["context"]}}
            continue
        if current.get("provenance") != "generated":
            continue
        if current.get("source_hash") and current["source_hash"] != memory.source_hash(item["text"]):
            items[key] = {"key": key, "context": {"source": item["text"], **item["context"], "stale": True}}
    return items


def enqueue_catalog(drive_root: pathlib.Path, tag: str, *, prefixes: Optional[Tuple[str, ...]] = None) -> int:
    """Queue changed or missing keys, optionally from only the named table(s) on late registration."""
    doc = memory.cached_memory(drive_root, tag) or {}
    items = _catalog_offers(doc.get("entries", {}), prefixes)
    return memory.record_missing(drive_root, tag, items.values())["accepted"] if items else 0


def requeue_regenerated(drive_root: pathlib.Path, tag: str, host_templates: list[dict]) -> int:
    """One off-loop offer after reset, retaining provenance and letting the current catalog own shared keys."""
    doc = memory.cached_memory(drive_root, tag) or {}
    entries = doc.get("entries", {})
    templates = {item["key"]: item for item in host_templates if item["key"] not in entries}
    items = {**templates, **_catalog_offers(entries)}
    if not items:
        return 0
    try:
        return memory.record_missing(drive_root, tag, items.values(), once=True,
                                     host_template_keys=frozenset(templates), wait_for_lock=True)["dropped"]
    except (OSError, TimeoutError):
        log.warning("generated translations reset; translation requests could not be requeued", exc_info=True)
        return len(items)


# ---------------------------------------------------------------------------
# the light model: route, prompt, call
# ---------------------------------------------------------------------------


def _light_route() -> Tuple[str, bool, bool]:
    """``(model, use_local, available)`` for the Light slot by its one rule (``route_choice.following_route``); a
    cloud route without a credential takes the first credentialed slot, and a local-only install uses local unless the
    Light it follows can serve there (a subscription needs no key), as consolidation follows it."""
    from ouroboros.provider_models import (local_only_review_route_env, model_has_credentials,
                                           resolve_credentialed_model)
    from ouroboros.route_choice import following_route

    model, use_local = following_route("light")
    if not use_local:
        served = model_has_credentials(model, use_local=False)
        model, use_local = resolve_credentialed_model(model), local_only_review_route_env() and not served
    return model, use_local, bool(model) and (use_local or model_has_credentials(model, use_local=False))


def _timeout_sec() -> float:
    from ouroboros.config import get_ui_translation_timeout_sec

    return get_ui_translation_timeout_sec()


def _usage_scope(drive_root: pathlib.Path):
    """No copy of the total budget: each reservation resolves the live limit (``usage_accounting._global_limit``)."""
    from ouroboros.usage_accounting import UsageScope

    return UsageScope(drive_root=drive_root, task_id=SYSTEM_TASK_ID, root_task_id=SYSTEM_TASK_ID,
                      category=USAGE_CATEGORY, source=USAGE_CATEGORY, non_task_operation=True)


def _finish_label(usage: Any, msg: Any) -> str:
    """One reply's finish label, read the way every caller reads it (``response_finish_reason``): the operation's own
    fact in the usage before the nested message's, so a message saying ``stop`` never outranks it."""
    from ouroboros._usage_response import response_finish_reason

    return str(response_finish_reason(usage, msg)[1] or "").strip().lower()


def _output_cut(stop: str) -> bool:
    """Whether a finish label says the reply reached its output limit (the vocabulary every finish reader shares)."""
    from ouroboros._usage_response import OUTPUT_LIMIT_FINISH_REASONS

    return stop in OUTPUT_LIMIT_FINISH_REASONS


def _call_light(drive_root: pathlib.Path, messages: List[Dict[str, Any]], *, client: Any = None,
                cache_affinity: str = "") -> Tuple[str, str]:
    """One accounted call; one deadline covers preparation, slot waiting and recovery.

    No ``response_format`` is requested: Claudexor refuses it and the local, Anthropic-native and GigaChat routes
    ignore it (``LLMClient.chat``), so both prompts ask for JSON and the answer is read from the reply's text.
    Returns ``(text, stop)``: the reply's visible text (``_visible_text``) and its finish label. A reply cut at its
    output limit has no text, however it parses: its ``stop`` tells the caller. Raises on transport failure, and on an
    operation that ended ``incomplete`` for any other reason (no final answer), so the batch can requeue.
    """
    from ouroboros import model_concurrency
    from ouroboros._usage_response import UnusableReplyError
    from ouroboros.llm import LLMClient
    from ouroboros.llm_observability import chat_observed
    from ouroboros.llm_openai_compatible import SERVICE_EFFORT
    from ouroboros.usage_accounting import usage_scope

    model, use_local, available = _light_route()
    if not available:
        raise LanguageResolveError("language_needs_model", "no credentialed model is configured for the light slot", 400)
    deadline_ts = time.time() + _timeout_sec()
    with model_concurrency.model_call_scope(model, use_local, deadline_ts=deadline_ts):
        remaining = deadline_ts - time.time()
        if remaining <= 0:
            raise TimeoutError("the translation ceiling was spent waiting for a model slot")
        with usage_scope(_usage_scope(drive_root)):
            try:
                msg, usage = chat_observed(
                    client or LLMClient(), drive_root=drive_root, task_id=SYSTEM_TASK_ID, call_type=USAGE_CATEGORY,
                    messages=messages, model=model, tools=None, model_role="light", reasoning_effort=SERVICE_EFFORT,
                    max_tokens=UI_TRANSLATION_MAX_TOKENS, use_local=use_local, timeout=remaining,
                    caller_deadline_ts=deadline_ts, cache_affinity=cache_affinity)
            except UnusableReplyError as refused:
                # The direct Responses lane refuses a tool-less reply cut at its output limit (``unfinished``) before it
                # returns one: the same cut, with its text left unread. No other refusal is a cut.
                stop = _finish_label(refused.usage, refused.reply_message)
                if refused.usability != "unfinished" or not _output_cut(stop):
                    raise
                return "", stop
    body_error = (usage or {}).get("provider_error")
    if isinstance(body_error, dict) and body_error:
        raise RuntimeError(f"provider body error (code={body_error.get('code')}): {body_error.get('message')}")
    # Claudexor marks an operation that ended incomplete in the usage (``_ModelInvocation.finish``): ``length`` for the
    # output limit, ``incomplete`` for any other reason. That marker stands whatever the nested message's own finish
    # says: the text of such an operation is no final answer.
    stop = _finish_label(usage, msg)
    if stop == "incomplete":
        raise UnusableReplyError("unfinished", msg, usage)
    return ("" if _output_cut(stop) else _visible_text((msg or {}).get("content"))), stop


# A part's ``type`` that makes it reply text. ``None`` and ``""`` are untyped, as a Gemini part is; any other value,
# a falsy one (``False``, ``0``, ``[]``, ``{}``) included, is malformed. A tuple, not a set: a type may be unhashable.
_TEXT_PART_TYPES = (None, "", "text", "output_text")


def _visible_text(content: Any) -> str:
    """A reply's text: its string, or the joined ``text`` of its plain parts (untyped like a Gemini part, ``text`` or
    ``output_text``). A part flagged ``thought`` or of any other or malformed type is never read, whatever fields it
    carries."""
    if isinstance(content, list):
        return "".join(
            part["text"] for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str) and part.get("thought") is not True
            and part.get("type") in _TEXT_PART_TYPES)
    return content if isinstance(content, str) else ""


def _json_object(content: str) -> Optional[Dict[str, Any]]:
    """The JSON object in a model answer: the whole text, or the outermost braces of a fenced or
    prefaced one. The only reader: no call asks for a structured-output mode (``_call_light``)."""
    text = str(content or "").strip()
    for candidate in (text, text[text.find("{"): text.rfind("}") + 1] if "{" in text and "}" in text else ""):
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _profile_prefix(doc: Optional[Dict[str, Any]], tag: str) -> str:
    profile = (doc or {}).get("profile") or {}
    label = str(profile.get("label") or tag)
    lines = [
        "You translate the interface of Ouroboros, a self-modifying AI agent, from English into "
        f"the language tagged `{tag}` ({label}).",
        "Rules: translate meaning, not words; keep the register of a calm, precise product; keep "
        "product names (Ouroboros, Claudexor, Telegram, GitHub) and code identifiers as they are; "
        "keep every placeholder exactly as written — `{n}`, `{name}` and numbered inline slots such "
        "as `<1>…</1>` (an empty `<1></1>` too) — and add none; with several numbers, `{n1}`, `{n2}`, "
        "word the text so that it reads right with any of them; never add markup; keep the length close to the English so "
        "the layout holds; a short label stays a short label; sentence-case where the English is.",
        "The strings come with their place in the interface (`context`): a button, a heading, a "
        "placeholder, a status word, a sentence under a task. Translate for that place.",
    ]
    categories = (doc or {}).get("plural_categories") or []
    if categories:
        lines.append("Plural forms: a string whose key is a template with `{n}` is answered as `forms`, one "
                     f"form per CLDR plural category of this language — exactly these: {', '.join(categories)}. "
                     "Every other string is answered as `text`.")
    else:
        lines.append("A string whose key is a template with `{n}` is answered as `forms` with the CLDR plural "
                     "categories this language uses (`other` always present); every other string as `text`.")
    direction = str(profile.get("direction") or "ltr")
    if direction == "rtl":
        lines.append("The language is written right to left; the layout mirrors, the text does not need markers.")
    instruction = str(profile.get("instruction") or "").strip()
    if instruction:
        lines.append("The owner's instruction for this language: " + instruction)
    lexicon = str(profile.get("lexicon") or "").strip()
    if lexicon:
        lines.append("Lexicon and rules of this language, which every translation must follow and reuse:\n" + lexicon)
    lines.append('Answer ONE JSON object: {"translations": [{"id": <id>, "text": "..."} or '
                 '{"id": <id>, "forms": {"<category>": "..."}}]}. Answer every id once; no commentary.')
    return "\n\n".join(lines)


def _batch_request(batch: List[Dict[str, Any]]) -> str:
    rows = [{"id": item["id"], "text": item["text"], "plural": item["plural"],
             "placeholders": sorted(_batch_placeholders(item)), "context": item["context"]}
            for item in batch]
    return "Translate these interface strings:\n" + json.dumps(rows, ensure_ascii=False, indent=1)


def _batch_placeholders(item: Dict[str, Any]) -> set:
    from ouroboros.host_notice import host_slot_fields

    text = item["text"]
    original = memory.placeholders(text)
    slots = host_slot_fields(text) if (item.get("queued") or {}).get("host_template") else None
    return original if slots is None else {"{" + slot + "}" for slot in slots} | {p for p in original if p.startswith("<")}


# ---------------------------------------------------------------------------
# validation and application of one batch
# ---------------------------------------------------------------------------


def _source_text(key: str, facts: Dict[str, Any], catalog: Dict[str, Dict[str, Any]]) -> str:
    """The English a queued key stands for: the host catalog's own text for a catalog code
    (never a client's possibly stale copy), the context's ``source`` for a browser-only code
    or a template, or — for rendered chrome — the key itself."""
    if key in catalog:
        return catalog[key]["text"]
    context = facts.get("context") if isinstance(facts.get("context"), dict) else {}
    source = memory.key_text(context.get("source"))  # as the browser keys it: whitespace collapsed
    if source:
        return source
    return "" if memory.is_code_key(key) else memory.split_scope(key)[0]


def _holds(current: Dict[str, Any], text: str, context: Dict[str, Any], *, panel: bool) -> bool:
    """Whether the memory's entry already answers a request for ``text``. Pins hold even over a queued stale report.
    A generated entry for a panel: unless it translates another English by its source or, written before text keys
    kept one, its hash (a batch out while the panel was drawn may have written an older one). Anyone else's: unless it
    translates another English by its source hash (a phone's batch may have written its own English under a window's
    template key) or its reader reported it stale, and that report still counts when the very English it names was
    written since without a window's frame."""
    if current.get("provenance") != "generated":
        return True
    if panel:
        return memory.translates(current, text)
    known_source = current.get("source_hash")
    if known_source and known_source != memory.source_hash(text):
        return False
    return not context.get("stale") or (
        bool(known_source) and memory.key_text(context.get("source")) == memory.key_text(text))


def _validate_answer(item: Dict[str, Any], answer: Dict[str, Any], categories: List[str]) -> Optional[Dict[str, Any]]:
    """``{"text"}`` or ``{"forms"}`` for a well-formed answer, else ``None``: the SAME placeholders
    as the source (specs included), no markup the source lacks, balanced inline slots, and for a
    plural key one form per recorded category."""
    from ouroboros.host_notice import interpolation_compatible

    allowed = memory.placeholders(item["text"])
    source_markup = memory.markup_tokens(item["text"])

    def _ok(value: Any) -> bool:
        if not isinstance(value, str) or not value.strip() or len(value) > memory.MAX_VALUE_CHARS:
            return False
        if memory.markup_tokens(value) - source_markup:  # no markup the source did not have
            return False
        return (memory.placeholders(value) == allowed and memory.inline_slots_balanced(value)
                and interpolation_compatible(item["text"], value,
                                             host_template=bool((item.get("queued") or {}).get("host_template"))))

    forms = answer.get("forms")
    if item["plural"]:
        if not isinstance(forms, dict) or not forms:
            return None
        cleaned = {str(k): v for k, v in forms.items() if _ok(v) and isinstance(k, str) and k and len(k) <= 16}
        if len(cleaned) != len(forms):
            return None
        if categories and set(cleaned) != set(categories):
            return None
        if not categories and "other" not in cleaned:
            return None
        return {"forms": cleaned}
    text = answer.get("text")
    if text is None and isinstance(forms, dict) and len(forms) == 1:
        text = next(iter(forms.values()))
    return {"text": text} if _ok(text) else None


def _broadcast(message: Dict[str, Any]) -> bool:
    """Whether a running server loop took the frame (``broadcast_ws_sync``); never whether a window read it."""
    try:
        from ouroboros.gateway.ws import broadcast_ws_sync

        return broadcast_ws_sync(message) is True
    except Exception:
        log.debug("ui translation broadcast skipped", exc_info=True)
        return False


def _refuse(drive_root: pathlib.Path, tag: str, keys: List[str], reason: str) -> None:
    """Remember keys that exhausted their attempts, so pages stop re-reporting them."""
    try:
        memory.update_memory(drive_root, tag, lambda doc: doc if memory.refuse_keys(doc, keys, reason=reason) else None, create=True)
    except Exception:
        log.debug("ui translation: refused keys not recorded", exc_info=True)


def translate_batch(drive_root: pathlib.Path, tag: str, *, client: Any = None, limit: int = BATCH_KEYS,
                    only: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Take one batch from the queue, translate it, write it. Returns the batch facts
    (``taken``, ``applied``, ``requeued``, ``dropped``, ``error``). Never raises. ``only`` takes those keys alone
    (``memory.take_pending``) and tells no window: the facts carry the ``revision`` written instead. A code whose
    host catalog says another English now is left to the ordinary run, which translates the catalog's."""
    facts: Dict[str, Any] = {"taken": 0, "applied": 0, "requeued": 0, "dropped": 0, "error": ""}
    catalog = None
    if only:
        catalog = catalog_entries()  # read once: the English a panel's words were admitted by is the English sent
        only = {key: context for key, context in only.items()
                if key not in catalog or memory.key_text(catalog[key]["text"]) == memory.key_text(context.get("source"))}
    taken = memory.take_pending(drive_root, tag, limit, only)
    facts["taken"] = len(taken)
    if not taken:
        return facts
    _IN_FLIGHT[tag] = sum(memory.ordinary_row(key, row) for key, row in taken)
    try:
        _translate_taken(drive_root, tag, taken, facts, client=client, only=only, catalog=catalog)
    finally:
        _IN_FLIGHT.pop(tag, None)
    if facts.get("named"):  # covered when the batch's own frame already told of its later revision
        revision, count = facts.pop("named")
        announce(drive_root, tag, revision, applied=count)
    return facts


def _name_sources(drive_root: pathlib.Path, tag: str, named: List[Tuple[str, str, Dict[str, Any]]],
                  facts: Dict[str, Any], *, panel: bool) -> None:
    """Write the English an older text-key entry's hash already proves (``memory.name_source``); nothing is asked of
    the model. A panel's write is quiet (its ``revision``); an ordinary one is told after the batch
    (``translate_batch``), so a batch that also buys words sends its one frame. A write that fails puts the taken rows
    back as they were."""
    changed = 0
    retry = []

    def _apply(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        nonlocal changed
        for key, text, row in named:
            if memory.name_source(current, key, text):
                changed += 1
                continue
            entry = current["entries"].get(key)
            if not entry or (entry.get("provenance") == "generated" and
                             ("source" not in entry or not memory.translates(entry, text))):
                retry.append((key, row))  # Import or Regenerate changed the row before we took the file lock.
        return current if changed else None

    try:
        written = memory.update_memory(drive_root, tag, _apply)
    except (memory.MemoryFormatError, TimeoutError, FileNotFoundError) as exc:
        facts["error"] = f"{type(exc).__name__}: {exc}"[:200]
        retry = [(key, row) for key, _text, row in named]
    else:
        if changed and panel:
            facts["revision"] = written["revision"]
        elif changed:
            facts["named"] = (written["revision"], changed)
    if retry:
        memory.requeue_pending(drive_root, tag, retry)
        facts["requeued"] += len(retry)
    if len(named) > len(retry):
        facts["satisfied"] = facts.get("satisfied", 0) + len(named) - len(retry)


def _translate_taken(drive_root: pathlib.Path, tag: str, taken: List[Tuple[str, Dict[str, Any]]],
                     facts: Dict[str, Any], *, client: Any = None,
                     only: Optional[Dict[str, Dict[str, Any]]] = None,
                     catalog: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    doc = memory.cached_memory(drive_root, tag)
    catalog = catalog_entries() if catalog is None else catalog
    entries = (doc or {}).get("entries", {})
    batch: List[Dict[str, Any]] = []
    back: List[Tuple[str, Dict[str, Any]]] = []
    refused: List[str] = []
    named: List[Tuple[str, str, Dict[str, Any]]] = []
    for index, (key, queued) in enumerate(taken):
        # A panel asks in its own words; the row it took goes back as it was when the batch fails.
        asked = queued if only is None else {"context": only[key]}
        text = _source_text(key, asked, catalog)
        if not text or only is not None and key in ((doc or {}).get("refused") or {}):
            facts["dropped"] += 1  # a code nobody can read the English of, or a panel's refused while it asked again
            continue
        current = entries.get(key)
        context = dict(asked["context"]) if isinstance(asked.get("context"), dict) else {}
        if current is not None and memory.name_source({"entries": {key: dict(current)}}, key, text):
            named.append((key, text, queued))  # its hash proves these words translate the template: name it
            continue
        if current is not None and _holds(current, text, context, panel=only is not None):
            facts["satisfied"] = facts.get("satisfied", 0) + 1  # already in the memory: nothing to buy
            continue
        context.pop("source", None)
        item = {"id": index, "key": key, "text": text, "context": context, "queued": queued}
        batch.append({**item, "plural": "{n}" in _batch_placeholders(item) if queued.get("host_template") else "{n}" in text})
    if named:
        _name_sources(drive_root, tag, named, facts, panel=only is not None)
    if not batch:
        return facts

    def _requeue(items: List[Dict[str, Any]], *, error: str, count: bool = True) -> None:
        """Back to the queue. ``count`` is for an answer the model gave that no rule accepted —
        the only failure a key can exhaust. A transport, provider, budget or output-limit
        failure is not the key's doing and costs it no attempt."""
        for item in items:
            queued = dict(item["queued"])
            if count:
                queued["attempts"] = int(queued.get("attempts") or 0) + 1
            queued["last_error"] = error[:200]
            if count and queued["attempts"] >= MAX_ATTEMPTS:
                facts["dropped"] += 1
                refused.append(item["key"])
                log.warning("ui translation: dropping %r after %d failed batches (%s)", item["key"], queued["attempts"], error[:120])
            else:
                back.append((item["key"], queued))
                facts["requeued"] += 1

    messages = [{"role": "system", "content": _profile_prefix(doc, tag)},
                {"role": "user", "content": _batch_request(batch)}]
    try:
        content, stop = _call_light(drive_root, messages, client=client, cache_affinity=f"{USAGE_CATEGORY}:{tag}")
    except LanguageResolveError as exc:
        memory.requeue_pending(drive_root, tag, [(item["key"], item["queued"]) for item in batch])
        facts["requeued"] += len(batch)
        facts["error"] = exc.code
        return facts
    except Exception as exc:  # noqa: BLE001 — a failed batch is requeued with its cause, attempts untouched
        error = f"{type(exc).__name__}: {exc}"
        _requeue(batch, error=error, count=False)
        memory.requeue_pending(drive_root, tag, back)
        facts["error"] = error[:200]
        return facts
    if _output_cut(stop):
        _requeue(batch, error=f"output budget hit ({stop})", count=False)
        memory.requeue_pending(drive_root, tag, back)
        facts["error"] = "output_truncated"
        return facts
    parsed = _json_object(content) or {}
    answers = parsed.get("translations")
    by_id: Dict[int, Dict[str, Any]] = {}
    if isinstance(answers, list):
        for answer in answers:
            if isinstance(answer, dict) and isinstance(answer.get("id"), int):
                by_id[answer["id"]] = answer
    elif isinstance(answers, dict):  # a model that keyed by id string
        for key, answer in answers.items():
            if str(key).isdigit() and isinstance(answer, dict):
                by_id[int(key)] = answer
    categories = list((doc or {}).get("plural_categories") or [])
    accepted: Dict[str, Dict[str, Any]] = {}
    rejected: List[Dict[str, Any]] = []
    for item in batch:
        value = _validate_answer(item, by_id.get(item["id"]) or {}, categories)
        if value is not None:
            try:  # the writer's own rule, per key: an answer it would refuse never poisons the batch
                memory.validate_candidate(item["key"], value, source=item["text"])
            except memory.MemoryFormatError as exc:
                log.info("ui translation: answer for %r refused by the memory rule: %s", item["key"], exc)
                value = None
        if value is None:
            rejected.append(item)
        else:
            accepted[item["key"]] = ({**value, "context": memory.HOST_TEMPLATE_CONTEXT}
                                     if item["queued"].get("host_template") else value)
    if rejected:
        _requeue(rejected, error="no valid answer in the batch")
        memory.requeue_pending(drive_root, tag, back)
    if refused and not accepted:
        _refuse(drive_root, tag, refused, "no valid answer after the attempt bound")
    if accepted:
        hashes = {key: memory.source_hash(item["text"]) for item in batch for key in [item["key"]] if key in accepted}
        # The English each code translated, and a text key's when it is not the key's own (a window's template)
        sources = {item["key"]: item["text"] for item in batch if item["key"] in accepted and (memory.is_code_key(
            item["key"]) or memory.key_text(item["text"]) != memory.key_text(memory.split_scope(item["key"])[0]))}
        model, _use_local, _available = _light_route()
        applied = {"count": 0}

        def _apply(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            applied["count"] = memory.apply_generated(current, accepted, model=model, source_hashes=hashes, sources=sources)
            if refused:
                memory.refuse_keys(current, refused, reason="no valid answer after the attempt bound")
            return current if applied["count"] or refused else None

        try:
            written = memory.update_memory(drive_root, tag, _apply, create=True)
        except (memory.MemoryFormatError, TimeoutError) as exc:
            facts["error"] = f"{type(exc).__name__}: {exc}"[:200]
            memory.requeue_pending(drive_root, tag, [(k, item["queued"]) for item in batch for k in [item["key"]] if k in accepted])
            return facts
        facts["applied"] = applied["count"]
        if applied["count"] and only is not None:
            facts["revision"] = written["revision"]
        elif applied["count"]:
            announce(drive_root, tag, written["revision"], applied=applied["count"])
    return facts


# ---------------------------------------------------------------------------
# the worker: single-flight, woken by the gateway hooks
# ---------------------------------------------------------------------------


class _Worker:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stop = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.drive_root: Optional[pathlib.Path] = None
        self.client_factory: Optional[Callable[[], Any]] = None
        self.status: Dict[str, Any] = {"state": "idle", "error": "", "updated_at": "", "applied": 0, "language": ""}
        self.batch_keys: Dict[str, int] = {}  # per language: the batch size the route's output bound allowed
        self.halt: Optional[threading.Event] = None  # the host's teardown event: no batch starts once it is set
        self.due = False  # an ordinary run over the whole queue was asked for
        self.asked: Dict[str, Dict[str, Dict[str, Any]]] = {}  # per language: the keys panels asked for, no others
        self.quiet: Dict[Tuple[str, str], int] = {}  # (root, language) → the revision no window was told of
        self.framed: Dict[Tuple[str, str], int] = {}  # (root, language) → the newest revision a taken frame told of

    def schedule(self, drive_root: pathlib.Path, tag: str = "", only: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        with self.lock:
            self.drive_root = pathlib.Path(drive_root)
            if only is None:
                self.due = True
            else:
                self.asked.setdefault(tag, {}).update(only)
            self.wake.set()
            if self.thread is None or not self.thread.is_alive():
                self.stop.clear()
                self.thread = threading.Thread(target=self._run, name="ui-translation", daemon=True)
                self.thread.start()

    def _set(self, state: str, error: str = "") -> None:
        self.status.update(state=state, error=error[:200], updated_at=utc_now_iso())

    def _stopping(self) -> bool:
        return self.stop.is_set() or (self.halt is not None and self.halt.is_set())

    def _run(self) -> None:
        while not self._stopping():
            if not self.wake.wait(timeout=0.5):
                with self.lock:
                    if not self.wake.is_set():
                        self.thread = None  # nothing more to do: the next hook starts a new thread
                        break
                continue
            with self.lock:
                self.wake.clear()
                root, due, asked = self.drive_root, self.due, self.asked
                self.due, self.asked = False, {}
            if root is not None:
                i18n_cleanup.run(root, lambda lang, revision: announce(root, lang, revision))
            tag = memory.current_language()
            if root is None or not tag or is_english(tag):
                self._set("idle")
                continue
            if asked.get(tag):
                self._drain(root, tag, asked[tag])
            if due:
                self._drain(root, tag)

    def _told(self, root: pathlib.Path, tag: str, only: Any) -> None:
        """An ordinary run ended well: a quiet write no taken frame covered since is told now, once. A window may have
        asked for those very words before, during or after it, and would otherwise wait for its next load. A press's
        own run tells nothing; a frame the loop did not take leaves the debt for the next ordinary run."""
        if only is not None:
            return
        key = _frame_key(root, tag)
        with self.lock:
            revision = self.quiet.get(key)
            if revision is not None and self._hand_on(key, tag, revision, 0, _broadcast) == "covered":
                del self.quiet[key]

    def _quiet(self, root: pathlib.Path, tag: str, revision: int) -> None:
        """A panel's write, owed a frame unless a taken frame already told of it or of a later revision."""
        key = _frame_key(root, tag)
        with self.lock:
            if revision > self.framed.get(key, 0):
                self.quiet[key] = max(self.quiet.get(key, 0), revision)

    def _hand_on(self, key: Tuple[str, str], tag: str, revision: int, applied: Optional[int],
                 send: Callable[[Dict[str, Any]], Any]) -> str:
        """Under ``self.lock``, the one place a frame is checked and enqueued: ``covered`` when a taken frame already
        told of this revision or a later one (no send; a newer quiet write stays owed), ``taken`` when the loop took
        it (the mark moves and the quiet write it covers is settled), else ``not_taken`` (nothing moves)."""
        if revision <= self.framed.get(key, 0):
            return "covered"
        frame = {"type": "ui_i18n_updated", "language": tag, "revision": revision,
                 **({} if applied is None else {"applied": applied})}
        if send(frame) is not True:
            return "not_taken"
        self.framed[key] = revision
        if self.quiet.get(key, revision + 1) <= revision:
            del self.quiet[key]
        return "taken"

    def _drain(self, root: pathlib.Path, tag: str, only: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        client = self.client_factory() if self.client_factory else None
        self.status["language"] = tag
        self._set("running")
        while not self._stopping() and memory.current_language() == tag:
            pending = memory.pending_count(root, tag)
            if not pending:
                self._set("idle")
                self._told(root, tag, only)
                return
            facts = translate_batch(root, tag, client=client, limit=self.batch_keys.get(tag, BATCH_KEYS), only=only)
            if facts.get("revision"):
                self._quiet(root, tag, facts["revision"])  # an ordinary batch's taken frame settles it in ``announce``
            self.status["applied"] = int(self.status.get("applied") or 0) + int(facts["applied"])
            if facts["error"] == "output_truncated" and int(facts["taken"]) > 1:
                # The answer did not fit this route's output bound: the queue is asked again in half
                # the batch, and the smaller size is kept for this language in this process.
                self.batch_keys[tag] = int(facts["taken"]) // 2
                continue
            if facts["error"] in ("language_needs_model",):
                self._set("no_model", facts["error"])
                return
            if facts["error"]:
                # A failed batch: the queue keeps it (with attempts); the next hook retries.
                self._set("failed", facts["error"])
                return
            if facts["taken"] == 0:
                self._set("idle")
                self._told(root, tag, only)
                return
        self._set("idle")


_WORKER = _Worker()


def generator_status() -> Dict[str, Any]:
    """``{state, error, updated_at, applied, language, in_flight}`` for the gateway: the worker's
    state in this process and the size of the batch out at the model for its language."""
    status = dict(_WORKER.status)
    status["in_flight"] = int(_IN_FLIGHT.get(str(status.get("language") or ""), 0))
    return status


def set_client_factory(factory: Optional[Callable[[], Any]]) -> None:
    """Test seam: the LLM client the worker uses (default: ``LLMClient()``)."""
    _WORKER.client_factory = factory


def on_language_event(event: str, drive_root: pathlib.Path, tag: str) -> None:
    """A chosen or imported language queues its catalog. Regenerate already queued it in its receipt's pass.
    Every event wakes the worker."""
    if not tag or is_english(tag):
        return
    if event in ("language_set", "imported"):
        try:
            enqueue_catalog(pathlib.Path(drive_root), tag)
        except Exception:
            log.warning("ui translation: catalog enqueue failed for %s", tag, exc_info=True)
    _WORKER.schedule(pathlib.Path(drive_root))


def _frame_key(drive_root: Any, tag: str) -> Tuple[str, str]:
    """One data root however it is spelled (a symlink, a relative path) and one language: resolved before any lock."""
    try:
        root = str(pathlib.Path(drive_root).resolve())
    except (OSError, RuntimeError, TypeError, ValueError):
        root = str(drive_root)
    return root, normalize_language_tag(str(tag or "").strip()) or str(tag or "").strip()


def announce(drive_root: pathlib.Path, tag: str, revision: int, *, applied: Optional[int] = None,
             send: Optional[Callable[[Dict[str, Any]], Any]] = None) -> str:
    """Hand ``ui_i18n_updated`` for ``revision`` on to open windows, as every writer in this process does (an ordinary
    batch with its ``applied``, an Import or a Regenerate, an owner pin), and name the outcome: ``taken``,
    ``covered`` (a taken frame already told of it or of a later revision: nothing is sent) or ``not_taken``. ``send``
    is the writer's own seam (the gateway's, the host bridge's), else ``broadcast_ws_sync``; only ``True`` counts.
    The check, the nonblocking enqueue and its mark land under one short lock, so no frame follows one it is older
    than and a panel's quiet write a taken frame covers is owed nothing more. A frame not taken settles nothing: the
    debt waits for the next ordinary run. Never a disk read inside the lock; never a claim that a window read."""
    key = _frame_key(drive_root, tag)
    with _WORKER.lock:
        return _WORKER._hand_on(key, tag, int(revision), applied, send or _broadcast)


def request_words(drive_root: pathlib.Path, tag: str, wanted: Dict[str, Dict[str, Any]]) -> None:
    """Ask for exactly these keys (key → its English ``source``, role and slot names) in one queue write. Nothing
    queued, nothing woken; the next drawing asks again."""
    if not wanted or is_english(tag):
        return
    items = [{"key": key, "context": context} for key, context in wanted.items()]
    if memory.record_missing(drive_root, tag, items, panel=True)["accepted"]:
        _WORKER.schedule(drive_root, tag, dict(wanted))


def start_background(drive_root: pathlib.Path, halt: Optional[threading.Event] = None) -> None:
    """Server boot (fail-soft, no model call): register the gateway hook, remember the data
    root so a table registered later can queue itself, and re-check the chosen language —
    catalog codes the memory lacks or whose English moved, misses left in the queue. ``halt``
    is the host's own teardown event (the server lifespan's): once set, the worker starts no
    further batch, so a shutdown or restart never buys one it cannot keep."""
    try:
        from ouroboros.gateway.ui_i18n import register_language_hook

        register_language_hook(on_language_event)
        _WORKER.drive_root = pathlib.Path(drive_root)
        _WORKER.halt = halt
        tag = memory.current_language()
        asks = tag and not is_english(tag) and (enqueue_catalog(pathlib.Path(drive_root), tag)
                                                or memory.pending_count(pathlib.Path(drive_root), tag))
        if asks or i18n_cleanup.waiting(pathlib.Path(drive_root)):  # an older dictionary, of another language too
            _WORKER.schedule(pathlib.Path(drive_root))
    except Exception:
        log.warning("ui translation: boot re-check failed", exc_info=True)


def stop_background(timeout: float = 2.0) -> None:
    """Stop the worker thread and wait for it (fail-soft): tests and an embedding host. The
    server lifespan does not wait — it hands ``start_background`` its teardown event."""
    try:
        _WORKER.stop.set()
        _WORKER.wake.set()
        thread = _WORKER.thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)
    except Exception:
        log.debug("ui translation: stop failed", exc_info=True)


# ---------------------------------------------------------------------------
# a free-text language → a profile
# ---------------------------------------------------------------------------

_RESOLVE_PROMPT = (
    "The owner of an Ouroboros install typed what interface language they want:\n\n{text}\n\n"
    "Answer ONE JSON object with these fields.\n"
    "- tag: the BCP-47 language tag. A real language gets its standard tag (ru, pt-BR, zh-Hant, "
    "ja); a constructed or fictional language with an ISO 639-3 code gets that code (qya for Quenya, "
    "tlh for Klingon, epo/eo for Esperanto); a language that must be invented gets `art-x-<slug>`, the "
    "slug lowercase letters and digits, at most 8 characters.\n"
    "- label: the language's own name (its endonym), or the name the owner gave it.\n"
    "- direction: `ltr` or `rtl`.\n"
    "- instruction: one paragraph for the translator — register, forms of address, anything the "
    "owner asked for (a dialect, a style, an era).\n"
    "- lexicon: empty for a well-known language. For a rare, fictional or invented language: the "
    "writing system, the phonology, the core grammar (word order, plurals, negation, questions) and "
    "a vocabulary of 150–300 interface words (settings, task, project, chat, model, review, start, stop, "
    "save, cancel, delete, error, done, waiting…) with their translations, so that every later "
    "translation batch is consistent with this one document. Plain text, under 20000 characters.\n"
    "No commentary outside the JSON."
)


def resolve_language_request(text: str, *, drive_root: Optional[pathlib.Path] = None,
                             client: Any = None) -> Dict[str, Any]:
    """``{"tag", "label", "direction", "instruction", "lexicon"}`` for a free-text language,
    or ``LanguageResolveError`` (``language_needs_model`` 400 without a credentialed light
    model; ``language_resolve_failed`` 502 when the model's answer is unusable)."""
    from ouroboros.config import DATA_DIR

    root = pathlib.Path(drive_root or DATA_DIR)
    request = str(text or "").strip()
    if not request:
        raise LanguageResolveError("language_not_a_tag", "the language is empty", 400)
    messages = [{"role": "user", "content": _RESOLVE_PROMPT.format(text=request[:2000])}]
    try:
        content, stop = _call_light(root, messages, client=client, cache_affinity=f"{USAGE_CATEGORY}:resolve")
    except LanguageResolveError:
        raise
    except Exception as exc:  # noqa: BLE001 — the gateway answers a typed 502
        raise LanguageResolveError("language_resolve_failed",
                                   f"the model could not be asked about this language ({type(exc).__name__})") from exc
    if _output_cut(stop):  # a reply cut at its output limit is no profile, however much of it parses
        raise LanguageResolveError("language_resolve_failed", "the model's answer was cut by the output budget")
    parsed = _json_object(content)
    if not parsed or not isinstance(parsed.get("label"), str) or not parsed["label"].strip():
        # No profile in the answer: the host does not invent a language the model did not name.
        raise LanguageResolveError("language_resolve_failed", "the model's answer was not a language profile")
    label = parsed["label"][:120].strip()
    tag = normalize_language_tag(parsed.get("tag"))
    if not tag:
        # The model named a language without a usable tag: an invented one, carried as private use.
        slug = _SLUG_RE.sub("-", label.lower()).strip("-")[:8].strip("-") or "lang"
        tag = invented_language_tag(slug)
    if is_english(tag):
        tag = "en"
    direction = "rtl" if str(parsed.get("direction") or "").strip().lower() == "rtl" else "ltr"
    lexicon = str(parsed.get("lexicon") or "")
    if len(lexicon) > memory.MAX_LEXICON_CHARS:
        lexicon = lexicon[: memory.MAX_LEXICON_CHARS]
    return {"tag": tag, "label": label or tag, "direction": direction,
            "instruction": str(parsed.get("instruction") or "")[:4000].strip(), "lexicon": lexicon}


__all__ = [
    "UI_TRANSLATION_MAX_TOKENS", "BATCH_KEYS", "MAX_ATTEMPTS", "LanguageResolveError",
    "register_catalog", "catalog_entries", "catalog_source_hashes", "enqueue_catalog",
    "translate_batch", "generator_status", "set_client_factory", "on_language_event",
    "announce", "request_words", "start_background", "stop_background", "resolve_language_request",
]
