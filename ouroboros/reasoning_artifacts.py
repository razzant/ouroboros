"""Bound Chat reasoning echoes and shape-first classification of reasoning artifacts on OpenRouter.

REASON-TO-CHANGE (why this is its own module and not part of ``llm.py``): it owns
MUTABLE EXTERNAL PROVIDER FACTS — which upstream families' opaque reasoning
artifacts survive a same-model cross-provider switch, and which blocks a changed
conversation prefix invalidates. Their records live here (indexed in DEVELOPMENT
"External facts: unknown is not no"), re-probed when a provider changes behavior;
they do not change when the LLM client changes. The switch facts have two consumers
in ``llm.py``: the proactive dispatch continuity pin and the reactive same-model reroute.

THE QUESTION: replaying an assistant turn that carries provider-private reasoning
back to a DIFFERENT endpoint of the SAME model either works or 400s. It 400s only
when the artifact is SEALED — cryptographically bound to the endpoint that minted
it (a signature, an encrypted blob, a redacted block) AND not vouched as portable
for its family. Readable text and summaries carry no binding at all: they replay
anywhere. Pinning them to one endpoint costs same-model failover for nothing
(issue #468: a 64-lane run died on one provider's 429s with 30 healthy sibling
endpoints, holding a plain ``reasoning.text``).

OPAQUENESS IS DECIDED BY TYPE, never by the mere presence of a ``data`` key: a
sidecar ``data`` on a readable type must not seal the transcript, or #468 returns
in a new costume.

FAIL-CLOSED on shapes that CLAIM content we cannot read (unknown
``reasoning_details`` type, a TRUTHY non-list ``reasoning_details``, a truthy
non-string signature or flat reasoning field): sealed for a non-roster family.
A FALSY-present carrier (explicit null / "" / {} / 0) is the common JSON idiom
for "no reasoning at all" and is not an artifact — sealing it would pin
zero-reasoning transcripts, the response_id bug class. The reactive 400
strip-and-retry in ``llm.py`` is the safety net either way.
"""
import contextvars
from typing import Any, Dict, Iterable, List, Optional

from ouroboros.kimi_code import is_kimi_profile, uses_kimi_reasoning_echo
from ouroboros.provider_models import BUILTIN_CONNECTION

# Keep the stored spelling: old Kimi checkpoints and their readers share this host-only field.
ECHO_OWNER_KEY = "_kimi_echo_owner"


def preserves_zai_thinking(target: dict) -> bool:
    """Direct Z.ai, any model on either plan: a reply's reasoning goes back unchanged and in order.

    https://docs.z.ai/guides/capabilities/thinking-mode (2026-12-22, docs; no live probe): past turns are kept by default
    from GLM-5.4 and on Coding Plan, not on earlier models' standard API. With tools, Z.ai separately asks for the
    current turn's whole reasoning. We leave ``clear_thinking`` unset. Recheck per plan: alteration can cause refusal.
    """
    return target.get("provider") == "zai"


def _bound_echo(target: dict) -> bool:
    return is_kimi_profile(target) or preserves_zai_thinking(target)


_ECHO_KEY_ONLY = "key-only"  # a host witness of the resolved key without a recorded connection revision


def _echo_owner(target: dict) -> list[str] | None:
    from ouroboros.context_window import bound_target_scope
    from ouroboros.llm_routing import target_connection_identity

    # A document generation moves on every save, but does not name the key. Legacy document or empty markers stay
    # private on replay. A new key-only stamp needs the digest of the resolved credential and a coherent route read.
    if not target.get("api_key") or str(target.get("connection_document") or "").startswith("unproven:"):
        return None
    provider, connection, endpoint, _ = target_connection_identity(target)
    model = str(target.get("resolved_model") or "")
    if preserves_zai_thinking(target):  # digest what is sent: ``zai::`` and ``zai@default::`` spell one connection
        connection, target = connection or BUILTIN_CONNECTION, {**target, "capability_route": {}}
    if connection and endpoint and model and (scope := bound_target_scope(target, model)):
        # A request-local mapping can prove its own exact binding but never inherits a saved account's revision.
        account = "request-local" if target.get("_explicit_settings") else target.get("dispatch_account") or _ECHO_KEY_ONLY
        return [provider, connection, endpoint, str(account), model, scope]
    return None


def _same_echo_owner(source: object, owner: list[str]) -> bool:
    if not isinstance(source, list) or len(source) != len(owner) or source[:3] != owner[:3] or source[4:] != owner[4:]:
        return False
    # An unchanged exact key can gain its first revision. Never bridge two established revisions, or replay a
    # revision-bound reply to a target that no longer proves that revision. Do not rewrite the retained message.
    return source[3] == owner[3] or (source[3] == _ECHO_KEY_ONLY and owner[3].startswith("api:"))


def stamp_reasoning_echo(message: dict, target: dict) -> dict:
    """Stamp only the physical reply, never a replayed or provider-supplied identity."""
    message.pop(ECHO_OWNER_KEY, None)
    if _bound_echo(target) and isinstance(message.get("reasoning_content"), str):
        # Even an unproven reply needs a private marker so another provider cannot treat its reasoning as ordinary.
        message[ECHO_OWNER_KEY] = _echo_owner(target) or []
    return message


def project_reasoning_echo(messages: list[dict], target: dict) -> list[dict]:
    """One send-copy check, independent of which path rebuilt the history."""
    bound = _bound_echo(target)
    needs_echo = uses_kimi_reasoning_echo(target)
    owner = _echo_owner(target) if bound else None
    result = []
    for row in messages:
        assistant = row.get("role") == "assistant"
        if ECHO_OWNER_KEY in row or (bound and ("reasoning_content" in row or (needs_echo and assistant))):
            row = dict(row)
            source = row.pop(ECHO_OWNER_KEY, None)
            if not (assistant and owner and _same_echo_owner(source, owner)
                    and isinstance(row.get("reasoning_content"), str)):
                if needs_echo and assistant:
                    row["reasoning_content"] = ""
                else:
                    row.pop("reasoning_content", None)
        result.append(row)
    return result


# Families whose SEALED artifact forms are vouched to survive a same-model
# cross-provider switch on OpenRouter (live replay probe 2026-06: Anthropic
# across Anthropic/Bedrock/Vertex/Azure, Gemini across Vertex/AI-Studio).
# The roster vouches EVERY non-plain form for its families — signed, encrypted,
# redacted, unknown — which is exactly the exemption these families held before
# the shape-first classifier, so their failover behavior is unchanged.
#
# ``openai/`` is DELIBERATELY ABSENT despite the 2026-06 probe: in the field
# (2026-07, gpt-5.6-sol over 3x OpenAI + 2x Azure endpoints) replayed encrypted
# items answered "The encrypted content for item rs_... could not be ..." with a
# 400 after 429-driven reroutes and killed whole benchmark waves. Field evidence
# beats the probe. Its readable artifacts stay portable like everyone else's; only
# its encrypted/signed ones pin.
#
# Do not extend this roster by model-name resemblance — only by a fresh
# cross-provider replay probe of the exact family.
SIGNED_PORTABLE = ("anthropic/", "google/gemini-")

_READABLE_DETAIL_TYPES = frozenset({"reasoning.text", "reasoning.summary"})


_NON_ECHO_REASONING_CONTENT_PROVIDERS = frozenset({
    "openrouter", "openai", "anthropic", "gemini", "cloudru", "aimlapi", "local",
})
_REASONING_CONTENT_BLOCK_TYPES = frozenset({"thinking", "reasoning", "redacted_thinking"})


def redundant_reasoning_text(message: Dict[str, Any]) -> bool:
    """Only the exact whole text of the ordered OpenRouter details has no independent content."""
    flat, details = message.get("reasoning"), message.get("reasoning_details")
    return (message.get("role") == "assistant" and isinstance(flat, str) and bool(flat)
            and isinstance(details, list) and bool(details)
            and all(isinstance(entry, dict) and entry.get("type") == "reasoning.text"
                    and isinstance(entry.get("text"), str) for entry in details)
            and "".join(entry["text"] for entry in details) == flat)


def project_wire_reasoning(message: Any, *, provider: str = "", api_surface: str = "",
                           keep_reasoning_details: Optional[bool] = None) -> Any:
    """Project one message to the reasoning fields that actually travel on ``provider``'s wire.

    Shared by the OpenRouter wire builder and the canonical context estimator so canonical ``P``
    never double-counts reasoning carriers the wire omits:
    - ``openrouter`` keeps ``reasoning_details``, strips ``reasoning_content`` and redundant flat ``reasoning``;
    - ``deepseek`` keeps ``reasoning_content``, strips ``reasoning`` and ``reasoning_details``;
    - native Ollama (``provider == "openai-compatible"`` with ``api_surface == "ollama/chat"``) replays flat
      ``reasoning`` as ``thinking`` and drops ``reasoning_content`` and ``reasoning_details``;
    - generic ``openai-compatible`` keeps ``reasoning_content``, strips ``reasoning`` and (unless
      ``keep_reasoning_details`` is true) ``reasoning_details``;
    - ``minimax`` keeps ``reasoning_content`` and ``reasoning_details``, strips redundant flat ``reasoning``;
    - ``zai`` estimates stamped Z.ai echoes conservatively: fit has no credentials; only dispatch verifies the owner;
    - non-echo providers (``openai``, ``anthropic``, ``gemini``, ``cloudru``, ``aimlapi``, ``local``) strip
      ``reasoning_content`` and redundant flat ``reasoning``.
    """
    if not isinstance(message, dict):
        return message
    prov = str(provider or "").strip().lower()
    if message.get("role") != "assistant":
        if prov == "openrouter" and "reasoning_content" in message:
            projected = dict(message)
            projected.pop("reasoning_content", None)
            return projected
        return message
    surface = str(api_surface or "").strip().lower()
    native_ollama = prov == "openai-compatible" and surface in {"ollama/chat", "ollama_native", "ollama"}
    drop_rc = (prov in _NON_ECHO_REASONING_CONTENT_PROVIDERS or native_ollama) and "reasoning_content" in message
    if prov == "zai":
        stamp = message.get(ECHO_OWNER_KEY)
        drop_rc = "reasoning_content" in message and not (isinstance(stamp, list) and stamp[:1] == [prov])
    if prov in {"deepseek", "zai"}:
        drop_flat = "reasoning" in message
        drop_details = "reasoning_details" in message
    elif native_ollama:
        drop_flat = False
        drop_details = "reasoning_details" in message
    elif prov == "openai-compatible":
        drop_flat = "reasoning" in message
        drop_details = (keep_reasoning_details is not True) and ("reasoning_details" in message)
    else:
        drop_flat = redundant_reasoning_text(message)
        drop_details = False
    if not (drop_rc or drop_flat or drop_details):
        return message
    projected = dict(message)
    if drop_rc:
        projected.pop("reasoning_content", None)
    if drop_flat:
        projected.pop("reasoning", None)
    if drop_details:
        projected.pop("reasoning_details", None)
    return projected


def reasoning_row_chars(row: Any, compact_json, *, raw_row: Any = None) -> int:
    """Compact JSON characters / UTF-8 proxy bytes contributed by reasoning carriers on one canonical row.

    Accounts for Chat reasoning fields, thinking/reasoning content blocks, native Anthropic and OpenAI
    Responses reasoning receipt sizes (without exposing opaque payloads), and local ``_display`` preambles.
    """
    if not isinstance(row, dict) or row.get("role") != "assistant":
        return 0
    total_r = 0
    has_key = any(key in row for key in ("reasoning", "reasoning_details", "reasoning_content"))
    content = row.get("content")
    has_block = isinstance(content, list) and any(
        isinstance(b, dict) and str(b.get("type") or "").strip().lower() in _REASONING_CONTENT_BLOCK_TYPES
        for b in content
    )
    if has_key or has_block:
        stripped = {k: v for k, v in row.items() if k not in ("reasoning", "reasoning_details", "reasoning_content")}
        if has_block and isinstance(content, list):
            stripped["content"] = [
                b for b in content
                if not (isinstance(b, dict) and str(b.get("type") or "").strip().lower() in _REASONING_CONTENT_BLOCK_TYPES)
            ]
        total_r += max(0, len(compact_json(row)) - len(compact_json(stripped)))
    src = raw_row if isinstance(raw_row, dict) else row
    from ouroboros.anthropic_native_custody import ANTHROPIC_NATIVE_RECEIPT_KEY, reasoning_receipt_bytes as anthropic_r_bytes
    if ANTHROPIC_NATIVE_RECEIPT_KEY in src:
        total_r += anthropic_r_bytes(src)
    from ouroboros.openai_responses_custody import RESPONSES_RECEIPT_KEY, reasoning_receipt_bytes as responses_r_bytes
    if RESPONSES_RECEIPT_KEY in src:
        total_r += responses_r_bytes(src)
    from ouroboros.llm_messages import DISPLAY_KEY
    display = src.get(DISPLAY_KEY)
    if isinstance(display, dict) and isinstance(row.get("content"), str) and isinstance(display.get("text"), str):
        extra = len(compact_json(row["content"])) - len(compact_json(display["text"]))
        if extra > 0:
            total_r += extra
    return total_r


def split_reasoning_parts(messages, units, weights, *, provider: str, first_user: int, system_origins,
                          producer_kind, block_label, compact_json, api_surface: str = ""):
    """Build ``(kind, name, rows, chars)`` parts with assistant reasoning split into its own ``reasoning`` kind."""
    r_chars = [reasoning_row_chars(project_wire_reasoning(m, provider=provider, api_surface=api_surface),
                                   compact_json, raw_row=m) for m in messages]
    covered = {i for unit in units for i in range(unit.start, unit.end + 1)}
    parts = []
    for unit in units:
        u_rows = range(unit.start, unit.end + 1)
        u_chars = sum(sum(weights[i]) for i in u_rows)
        u_r = min(u_chars, sum(r_chars[i] for i in u_rows))
        parts.append((producer_kind(messages, unit.start, first_user), unit.unit_id, u_rows, u_chars - u_r))
        if u_r > 0:
            parts.append(("reasoning", f"reasoning:{unit.unit_id}", tuple(i for i in u_rows if r_chars[i] > 0), u_r))
    for i, message in enumerate(messages):
        if i in covered:
            continue
        for index, chars in enumerate(weights[i]):
            kind = (block_label(system_origins if i == 0 else (), index) if message.get("role") == "system"
                    else producer_kind(messages, i, first_user))
            take_r = min(chars, r_chars[i]) if index == 0 else 0
            parts.append((kind, kind, (i,), chars - take_r))
            if take_r > 0:
                parts.append(("reasoning", "reasoning", (i,), take_r))
    return parts


def sealed_reasoning_is_portable(model: Any) -> bool:
    normalized = str(model or "").strip().lstrip("~").lower()
    return normalized.startswith(SIGNED_PORTABLE)


def _is_signed(value: Any) -> bool:
    """Falsy values (``None``, ``""``, whitespace) are how providers spell
    "unsigned" on a readable artifact. A truthy NON-STRING signature is a shape
    we do not recognize and seals (fail-closed), like every other malformed
    carrier here."""
    if isinstance(value, str):
        return bool(value.strip())
    return bool(value)


def _sealing_detail_label(details: Any) -> Optional[str]:
    if not isinstance(details, list):
        # TRUTHY non-list: an unreadable carrier that claims content — sealed.
        # FALSY non-list (explicit null / "" / {} / 0): the common JSON idiom for
        # "no reasoning at all" — not an artifact (sealing it would pin transcripts
        # with zero reasoning, the response_id bug class; parity with the presence
        # predicate's truthiness contract).
        return "reasoning_details_malformed" if details else None
    for entry in details:
        if not isinstance(entry, dict):
            return "unknown_type"
        dtype = str(entry.get("type") or "").strip().lower()
        if dtype == "reasoning.encrypted":
            return "encrypted"
        if dtype not in _READABLE_DETAIL_TYPES:
            return "unknown_type"
        if _is_signed(entry.get("signature")):
            # Any signed readable entry seals, summary included: a signature is an
            # endpoint binding wherever it rides (fail-closed, roast finding F6).
            return "signed_text"
    return None


def _sealing_block_label(content: Any) -> Optional[str]:
    if not isinstance(content, list):
        return None
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = str(block.get("type") or "").strip().lower()
        if btype == "redacted_thinking":
            return "redacted_thinking"
        if _is_signed(block.get("signature")):
            # Any signed block, not just a thinking one: a stray signature is the
            # endpoint binding wherever it rides (parity with the presence predicate).
            return "signed_block"
    return None


def sealed_reasoning_artifact(messages: Iterable[Any], model: Any) -> Optional[str]:
    """Label of the FIRST sealed reasoning artifact in ``messages``, else ``None``.

    The label is a bounded host-owned vocabulary (``encrypted``, ``signed_text``,
    ``signed_block``, ``redacted_thinking``, ``unknown_type``,
    ``reasoning_details_malformed``, ``reasoning_malformed``) safe to disclose in
    usage telemetry."""
    if sealed_reasoning_is_portable(model):
        # The roster vouches every form for its families: nothing here can seal.
        return None
    for msg in messages or ():
        if not isinstance(msg, dict):
            continue
        for flat_key in ("reasoning", "reasoning_content"):
            flat = msg.get(flat_key)
            if flat and not isinstance(flat, str):
                # A non-string truthy flat reasoning field is a shape we do not
                # recognize — fail-closed like the other malformed carriers.
                return "reasoning_malformed"
        label = _sealing_detail_label(msg.get("reasoning_details"))
        if label:
            return label
        label = _sealing_block_label(msg.get("content"))
        if label:
            return label
    return None


def transcript_has_sealed_reasoning(messages: Iterable[Any], model: Any) -> bool:
    """Whether replaying ``messages`` on ``model`` is endpoint-BOUND — i.e. at least
    one carried reasoning artifact is sealed. Flat ``reasoning``/``reasoning_content``
    strings and a bare ``response_id`` are never sealing (a readable string replays
    anywhere; an id is not an artifact at all)."""
    return sealed_reasoning_artifact(messages, model) is not None


def sealed_reasoning_pin_fact(messages: List[Any], model: Any) -> Optional[dict]:
    """The typed usage disclosure for a continuity pin, or ``None`` when the
    transcript is portable. Callers stamp it from the TERMINAL sent candidate."""
    label = sealed_reasoning_artifact(messages, model)
    return {"sealed": True, "artifact": label} if label else None


# Pin disclosure slot: a ContextVar isolates threads AND concurrent asyncio tasks.
# It lives beside the fact it carries, so the producer (llm_attempt, on send
# success) and the reader (llm_openai_compatible, on usage assembly) share it
# without either leaf importing the other.
_REASONING_PIN_CVAR: contextvars.ContextVar = contextvars.ContextVar(
    "ouroboros_reasoning_pin_note", default=None,
)


def pop_reasoning_pin_note() -> Optional[Dict[str, Any]]:
    """Take and clear this call's pin note, if the send staged one."""
    pending = _REASONING_PIN_CVAR.get()
    _REASONING_PIN_CVAR.set(None)
    return pending if isinstance(pending, dict) else None


# Omission slot: the recovery ladder (``llm_fallback``) got its answer from a send
# that no longer carried the transcript's replayed reasoning; the conversation owner
# (``send_clock.main_send_scope``) adopts the omission, so the next request extends
# what the model read: a provider may bind a thinking block to the prefix it was
# produced on and refuse every later request that restores the omitted blocks.
_REPLAY_OMITTED_CVAR: contextvars.ContextVar = contextvars.ContextVar(
    "ouroboros_reasoning_replay_omitted", default=False,
)


def note_replay_omission(omitted: bool) -> None:
    """Record whether the send whose generated answer came back dropped the replayed reasoning."""
    _REPLAY_OMITTED_CVAR.set(bool(omitted))


def note_zai_replay_omission(target: dict) -> None:
    """Keep the rejected echo's exact dispatch binding, never its credential or text."""
    _REPLAY_OMITTED_CVAR.set(_echo_owner(target) or False)


def omit_bound_reasoning_echo(messages: list[dict], owner: list[str]) -> list[dict]:
    """Retire this owner's echo in the working copy, leaving other producers' history intact."""
    return [{key: value for key, value in row.items() if key not in {ECHO_OWNER_KEY, "reasoning_content"}}
            if row.get("role") == "assistant" and "reasoning_content" in row
            and _same_echo_owner(row.get(ECHO_OWNER_KEY), owner) else row for row in messages]


def pop_replay_omission() -> bool | list[str]:
    """Take and clear this call's omission fact (True for legacy or a bound Chat echo owner)."""
    omitted = _REPLAY_OMITTED_CVAR.get()
    _REPLAY_OMITTED_CVAR.set(False)
    return omitted


# Anthropic binds signed reasoning to the system prompt, tools and messages it followed (Opus 5.5,
# Fable 5.1, Sonnet 5.5, Haiku 5.5): accounts created from 2026-08-31 answer a mismatch with 400,
# older ones log it unless opted in (migration guide, Breaking change 3,
# https://platform.claude.com/docs/en/models/fable-5-1/migration-guide#breaking-changes; direct
# Opus 5.5 probe 2026-10-21). By owner decision of 2026-10-21 a prefix change retires signed
# ``anthropic-*`` blocks on all routes and accounts (``transcript_prefix.retire_unbound_reasoning``).
# Re-probe the exact route and account before editing: excess trust causes 400s, excess
# retirement loses reasoning.
def _prefix_bound_detail(entry: Any) -> bool:
    return isinstance(entry, dict) and str(entry.get("format") or "").startswith("anthropic-")


def _prefix_bound_block(block: Any) -> bool:
    return isinstance(block, dict) and block.get("type") in {"thinking", "redacted_thinking"}


def prefix_bound_reasoning(message: Any) -> int:
    """Count conversation-bound blocks by shape, never by the selected model.

    Native custody and the neutral details are projections of the same blocks,
    counted once. Gemini, OpenAI, DeepSeek and nativeContinuation stay untouched.
    """
    from ouroboros.anthropic_native_custody import native_reasoning_blocks

    if not isinstance(message, dict) or message.get("role") != "assistant":
        return 0
    details, content = message.get("reasoning_details"), message.get("content")
    return max(native_reasoning_blocks(message),
               sum(_prefix_bound_detail(entry) for entry in details) if isinstance(details, list) else 0,
               sum(_prefix_bound_block(block) for block in content) if isinstance(content, list) else 0)


def retire_prefix_bound_reasoning(message: Dict[str, Any]) -> int:
    """Retire only bound reasoning in place; return the number of removed blocks."""
    from ouroboros.anthropic_native_custody import native_reasoning_blocks

    count = prefix_bound_reasoning(message)
    if not count:
        return 0
    native_reasoning_blocks(message, retire=True)
    details = message.get("reasoning_details")
    if isinstance(details, list) and any(_prefix_bound_detail(entry) for entry in details):
        kept = [entry for entry in details if not _prefix_bound_detail(entry)]
        if kept:
            message["reasoning_details"] = kept
        else:
            message.pop("reasoning_details", None)
            message.pop("reasoning", None)  # the flat projection of those details
    if isinstance(message.get("content"), list):
        message["content"] = [block for block in message["content"] if not _prefix_bound_block(block)]
    return count
