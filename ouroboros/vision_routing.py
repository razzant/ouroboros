"""One image projection policy and the route-scoped image-input evidence it reads.

A model name is not evidence. Whether a route accepts image input is a fact about
the exact resolved route (provider, endpoint, API surface, routing options and the
key or account that read it; only OpenRouter's public API catalog is shared by every key), recorded only from a
catalog Ouroboros already reads (OpenRouter and compatible task-start ``/models``;
saved picker discovery for compatible, Anthropic and DeepSeek) and valid for 24
hours from that response. No record means unknown: send pixels. Claudexor reads its
account's catalog (``provider_models.supports_vision``).

``prepare_messages_for_send`` decides what each send carries; transport builders
encode it (a lane that cannot carry bytes marks them as its own limit). For a Main
send the owner's image mode decides:

* Auto: pixels unless the route's own metadata says no; then a caption from the
  explicit vision slot or an automatic candidate that is not confirmed-no, else a
  marker naming that metadata and its date.
* Inline: pixels even when metadata says no; the provider's refusal is shown.
* Caption: a caption, never pixels.
* Off: a marker, and no hidden image work.

Our own lanes that cannot carry image bytes (local llama.cpp, GigaChat) are named
as ours in the marker. A VLM or caption call (``purpose`` "vlm"/"caption") names
its model explicitly and receives the pixels; it never captions, so a caption
cannot recurse into another caption.

A provider's refusal of a request that carried images is an observation about
that request (size, count, format and content filters look the same), never a
fact about the route, nor about each of several images. ``retry_refused_image_round``
gives a Main round one same-round retry without the images its route has not answered
with yet (``ANSWERED_IMAGES_KEY``), and the task remembers what the answered retry left
out (``REFUSED_IMAGES_KEY``) so that it is not resent to that route; a VLM or caption
refusal is remembered the same way, without a retry.
A refused request that also carried an attached video, audio or PDF original is first
retried without the originals no answer read. Beside one an answer did read, a completed
refusal earns the image retry as it does alone, and what it teaches speaks for such
requests only: the same image without an original goes to that route again.
Forced finalization and the prospective wrap-up candidate read that memory
through this projection but do not recover a first refusal themselves.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
import json
import logging
import pathlib
import threading
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

from ouroboros.config import get_image_input_mode, get_vision_caption_timeout_sec, resolve_effort
from ouroboros.context_assembly_trace import note_image_projection
from ouroboros.deadline_utils import owner_deadline_exhausted, transport_timeout_with_deadline
from ouroboros.model_slots import local_lane_label
from ouroboros.observability import new_call_id, persist_call
from ouroboros.provider_models import image_input_from_modalities, provider_for_model, supports_vision
from ouroboros.media_wire import TOOL_IMAGE_TYPE, is_inline_non_image, request_parts
from ouroboros.utils import emit_cognitive_operation_event, utc_now_iso
from ouroboros.vision_image_limits import prepare_caption_image, prepare_route_images, refusal_identity, sent_caption_identity
from ouroboros.config import runtime_setting

log = logging.getLogger(__name__)


_CAPTION_PROMPT = (
    "Describe this image in detail for a coding/research agent that may not see pixels. "
    "Be objective and include visible text, UI state, diagrams, layout, and salient details. "
    "Do not infer hidden facts."
)

# The capability_evidence.json namespace of route-scoped image-input records.
EVIDENCE_NAMESPACE = "image_input"
# A catalog's statement holds for 24 hours from its response; older is unknown.
_EVIDENCE_FRESH_SEC = 24 * 3600
# Our own lanes that cannot carry image bytes: llama.cpp is launched without a
# vision handler, and the GigaChat lane flattens message content to text.
_OWN_LANES_WITHOUT_IMAGES = {"local": "local llama.cpp", "gigachat": "GigaChat"}
_IMAGE_TYPES = frozenset({"image_url", "image", TOOL_IMAGE_TYPE})
_OFF_MARKER = "[image omitted: the image-input mode is Off]"
# A documented field present in a shape this parser does not read.
_MALFORMED = object()
_start_captions = ContextVar("local_start_captions", default=None)


@contextmanager
def retain_start_captions(memo):
    """Keep image preparation, including a failed caption, across unsent Nano form choices only."""
    token = _start_captions.set(memo)
    try:
        yield
    finally:
        _start_captions.reset(token)


def clear_start_captions():
    """A different attempt can buy a caption again; the task's ordinary success memo is untouched."""
    if (memo := _start_captions.get()) is not None:
        memo.clear()


def _vision_finalization_reserve() -> float:
    try:
        from ouroboros.config import get_finalization_grace_sec
        return float(get_finalization_grace_sec())
    except Exception:
        return 0.0


@dataclass
class VisionRoutingContext:
    model: str
    llm: Any
    accumulated_usage: Dict[str, Any]
    drive_root: pathlib.Path | None = None
    task_id: str = ""
    event_queue: Any = None
    use_local: Optional[bool] = None
    task_attempt: Any = None
    deadline_ts: Any = None
    model_role: str = "main"
    model_account_override: str | None = None
    cached_captions_only: bool = False


# --- Evidence: one parser, one route scope, one store ---------------------------

def _modalities(value: Any) -> Any:
    verdict = image_input_from_modalities(value)
    return _MALFORMED if verdict is None and value not in (None, []) else verdict


def _strict_flag(value: Any) -> Any:
    if value is None:
        return None
    return value if isinstance(value, bool) else _MALFORMED


def _supported_object(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict) and isinstance(value.get("supported"), bool):
        return value["supported"]
    return _MALFORMED


def image_input_from_row(row: Any) -> Optional[bool]:
    """Image input stated by one catalog row: True/False, or None when the row is unclear.

    Only a documented, unambiguous field counts: a complete input-modality list
    (``input_modalities`` or ``architecture.input_modalities``), a strict JSON bool in ``supports_vision``
    or ``capabilities.supports_vision``, or Anthropic's
    ``capabilities.image_input.supported``. A missing, null or empty field says
    nothing; any other shape, or fields that disagree, make the whole row unknown,
    so a catalog format this parser does not know can never become a "no".
    """
    if not isinstance(row, dict):
        return None
    architecture, capabilities = row.get("architecture"), row.get("capabilities")
    if any(part is not None and not isinstance(part, dict) for part in (architecture, capabilities)):
        return None
    architecture, capabilities = architecture or {}, capabilities or {}
    found = [
        _modalities(row.get("input_modalities")),
        _modalities(architecture.get("input_modalities")),
        _strict_flag(row.get("supports_vision")),
        _strict_flag(capabilities.get("supports_vision")),
        _supported_object(capabilities.get("image_input")),
    ]
    if any(value is _MALFORMED for value in found):
        return None
    verdicts = {value for value in found if value is not None}
    return verdicts.pop() if len(verdicts) == 1 else None


# The input kinds of an attached original (``tools/vision_media``) as a catalog's modality list names them.
_MEDIA_INPUTS = ("video", "audio", "file")


def media_input_from_row(row: Any) -> List[str] | Dict[str, bool] | None:
    """The video, audio and file inputs one catalog row states: a complete modality list's, or the one fact of
    Anthropic's ``capabilities.pdf_input.supported`` (``{"file": bool}``), else None (unknown).

    The same strictness as ``image_input_from_row``: two lists that disagree leave the row unknown."""
    if not isinstance(row, dict) or not isinstance(row.get("architecture") or {}, dict):
        return None
    stated = {tuple(sorted(kind for kind in _MEDIA_INPUTS if kind in {str(item).strip().lower() for item in value}))
              for value in (row.get("input_modalities"), (row.get("architecture") or {}).get("input_modalities"))
              if image_input_from_modalities(value) is not None}
    pdf = _supported_object(row["capabilities"].get("pdf_input")) if isinstance(row.get("capabilities"), dict) else None
    return list(stated.pop()) if len(stated) == 1 else {"file": pdf} if not stated and isinstance(pdf, bool) else None


def image_route_scope(target: Mapping[str, Any], *, catalog: bool = True) -> str:
    """Key of the image facts of one resolved route, or "" when its scope is unknown.

    Provider, endpoint (its path's case kept), API surface, routing options and identity: a carried
    subscription account, else a digest of the route's API key, never the key. OpenRouter's public API
    catalog is one statement for every key and connection that reads it (``is_public_openrouter_api``);
    another endpoint of that kind may answer each key differently, so there the key counts, as for any
    compatible endpoint. A refusal (``catalog=False``) keeps both. The model is a record member: one
    response observes every model of its endpoint.
    """
    provider = str(target.get("provider") or "").strip().lower()
    base = str(target.get("base_url") or "").strip()
    endpoint = urlsplit(base.rstrip("/"))
    if not provider or not endpoint.geturl():
        return ""
    from ouroboros.openrouter_attribution import is_public_openrouter_api

    shared = catalog and provider == "openrouter" and is_public_openrouter_api(base)
    key = "" if shared else str(target.get("api_key") or "")
    routing: Dict[str, Any] = {}
    if provider == "openrouter":
        from ouroboros.llm_routing import _resolve_or_provider

        routing = _resolve_or_provider(None if catalog else target.get("provider_routing"))
    scope = {  # urlsplit already folds the scheme's case; the host's is folded here
        "provider": provider, "surface": "messages" if provider == "anthropic" else "chat.completions",
        "endpoint": endpoint._replace(netloc=endpoint.netloc.lower()).geturl(), "routing": routing,
        "account": target.get("account_fingerprint") or (key and sha256(key.encode()).hexdigest()) or "",
    }
    return sha256(json.dumps(scope, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:24]


def record_catalog_image_input(provider: str, base_url: str, rows: Any, *, source: str, api_key: str = "") -> None:
    """Persist one catalog response's image-input statements for its route scope.

    Called by the readers Ouroboros already runs, right after the response arrives, with the key
    it sent: the record's time and scope are the catalog's observation. The newest response
    replaces the scope's record whole, so a model it no longer describes becomes unknown. Never
    raises; a failed or busy write keeps the previous record, in force until it expires.
    """
    try:
        key = image_route_scope({"provider": provider, "base_url": base_url, "api_key": api_key})
        if not key:
            return
        statements: Dict[str, bool] = {}
        inputs: Dict[str, List[str] | Dict[str, bool]] = {}
        for row in rows if isinstance(rows, list) else []:
            model = str(row.get("id") or row.get("name") or "") if isinstance(row, dict) else ""
            verdict = image_input_from_row(row)
            if model and verdict is not None:
                statements[model] = verdict
            kinds = media_input_from_row(row)
            if model and kinds is not None:
                inputs[model] = kinds
        from ouroboros import capability_evidence as evidence

        evidence._store_evidence(evidence.canonical_evidence_root(), EVIDENCE_NAMESPACE, key, {
            "source": source, "observed_at": utc_now_iso(), "models": statements, "media": inputs,
        })
    except Exception:
        log.debug("image-input evidence write failed", exc_info=True)


@dataclass(frozen=True)
class ImageInputEvidence:
    """One route's image-input fact: ``verdict`` True, False or None (unknown)."""

    verdict: Optional[bool] = None
    source: str = ""
    observed_at: str = ""


def catalog_states_media(provider: str, base_url: str) -> bool:
    """Whether a live read of this version stated the video, audio and file inputs of this catalog route, and its
    statement is fresh (``_EVIDENCE_FRESH_SEC``). False for no record, an expired one or one written before
    the ``media`` statements existed: such a record answers a media question "unknown" until a read replaces it."""
    try:
        from ouroboros import capability_evidence as evidence

        key = image_route_scope({"provider": provider, "base_url": base_url})
        record = ((evidence._read(evidence.canonical_evidence_root()).get(EVIDENCE_NAMESPACE) or {}).get(key)
                  if key else None)
        return bool(isinstance(record, dict) and "media" in record
                    and evidence._age_seconds(str(record.get("observed_at") or "")) <= _EVIDENCE_FRESH_SEC)
    except Exception:
        log.debug("media-input evidence unreadable; the catalog is observed again", exc_info=True)
        return False


def _fresh_route_record(model: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The fresh catalog record of the exact API route ``model`` resolves to, and that target; ``{}`` for either unknown."""
    name = str(model or "").strip()
    if not name or provider_for_model(name, use_local=False) == "claudexor":
        return {}, {}
    from ouroboros import capability_evidence as evidence
    from ouroboros.llm import LLMClient

    target = LLMClient()._resolve_remote_target(name)
    key = image_route_scope(target)
    record = ((evidence._read(evidence.canonical_evidence_root()).get(EVIDENCE_NAMESPACE) or {}).get(key)
              if key else None)
    if not isinstance(record, dict) or evidence._age_seconds(str(record.get("observed_at") or "")) > _EVIDENCE_FRESH_SEC:
        return {}, target
    return record, target


def _row_fact(rows: Any, model: str, target: Dict[str, Any]) -> Any:
    """What a route record's ``rows`` state for ``model``: the exact id first, then the id without a public OpenRouter
    sort shortcut (``:nitro``, ``:floor``), which names the same model and which the catalog never lists. Another
    suffix (``:free``) or a private gateway has only its exact row."""
    from ouroboros.llm_pricing import openrouter_endpoint_slug, openrouter_pool_sort

    rows, exact = rows or {}, str(target.get("resolved_model") or "")
    if exact in rows or not openrouter_pool_sort(model):
        return rows.get(exact)
    return rows.get(openrouter_endpoint_slug(model))


def route_media_input(model: str, kind: str) -> ImageInputEvidence:
    """Whether ``model``'s exact API route takes ``kind`` (video, audio or file) input: what its own fresh catalog
    states, else what an official API documents (``vision_image_limits.documented_media_input``), else unknown.
    Unlike an image, an unknown never sends the original into the conversation (``tools/vision_media``)."""
    from ouroboros.vision_image_limits import documented_media_input

    try:
        record, target = _fresh_route_record(model)
        stated = _row_fact(record.get("media"), model, target)
        verdict = kind in stated if isinstance(stated, list) else stated.get(kind) if isinstance(stated, dict) else None
        if not isinstance(verdict, bool):
            return ImageInputEvidence(*documented_media_input(target, kind))
        return ImageInputEvidence(verdict, str(record.get("source") or ""), str(record.get("observed_at") or ""))
    except Exception:
        log.debug("media-input evidence read failed; the route stays unknown", exc_info=True)
        return ImageInputEvidence()


def route_image_input(model: str) -> ImageInputEvidence:
    """The fresh catalog statement for the exact API route ``model`` resolves to, else unknown.

    The route resolves from current settings, as every send's ``LLMClient()`` does. Reads the
    shared store on every call and never fetches, so a worker or a cold VLM child sees what any
    process recorded under the canonical root. Claudexor routes answer from their account
    catalog instead; a local lane has no catalog and is not asked.
    """
    try:
        record, target = _fresh_route_record(model)
        verdict = _row_fact(record.get("models"), model, target)
        if not isinstance(verdict, bool):
            return ImageInputEvidence()
        return ImageInputEvidence(verdict, str(record.get("source") or ""), str(record.get("observed_at") or ""))
    except Exception:
        log.debug("image-input evidence read failed; the route stays unknown", exc_info=True)
        return ImageInputEvidence()


def own_lane_without_images(model: str, *, use_local: Optional[bool] = None) -> str:
    """Our own lane that cannot carry image bytes, named; "" when the transport carries them.

    Decided by the resolved lane (``use_local``, our own provider namespace), never
    by what a model is called: the limit is ours, not evidence about the model.
    """
    return _OWN_LANES_WITHOUT_IMAGES.get(provider_for_model(model, use_local=use_local), "")


def _metadata_says_no(model: str) -> str:
    fact = route_image_input(model)
    if fact.verdict is False and fact.source:
        return f"{fact.source}, observed {fact.observed_at[:10]} UTC, lists no image input for this model"
    if provider_for_model(model, use_local=False) == "claudexor":
        return "the Claudexor model catalog of this account lists no image input for this model"
    return "this route's model metadata lists no image input for this model"


def _image_input_verdict(model: str, **binding: Any) -> Optional[bool]:
    """``supports_vision`` where an unreadable fact is an unknown one.

    Waits and interruptions keep their owner (``propagate_model_error``); any
    other failure to read the route's evidence is not a "no".
    """
    try:
        return supports_vision(model, **binding)
    except Exception as error:
        from ouroboros.llm_claudexor import propagate_model_error

        propagate_model_error(error)
        log.debug("image-input evidence unreadable for %s; the route stays unknown", model, exc_info=True)
        return None


def candidate_routes(candidates: Iterable[Any], seen: set) -> List[Tuple[str, bool]]:
    """Each candidate's ``(model, use_local)``, order kept, first wins. A bare id's label is its lane."""
    routes = []
    for candidate in candidates:
        model, use_local = candidate if isinstance(candidate, tuple) else (candidate, None)
        text = str(model or "").strip()
        if use_local is None:
            text, use_local = text.removesuffix(" (local)"), text.endswith(" (local)")
        if text and (text, use_local) not in seen:
            seen.add((text, use_local))
            routes.append((text, use_local))
    return routes


def acting_candidate(ctx: Any) -> Tuple[str, Optional[bool]]:
    """The route a task acts on now, as an image candidate."""
    model = getattr(ctx, "active_model", "")
    return (model, getattr(ctx, "active_use_local", None)) if model else (
        getattr(ctx, "task_model_override", ""), getattr(ctx, "task_use_local_override", None))


def chain_candidates() -> List[Tuple[str, bool]]:
    """The fallback chain's models, each on the chain's one lane."""
    from ouroboros.config import parse_fallback_chain
    from ouroboros.route_choice import box_checked

    use_local = box_checked(runtime_setting("USE_LOCAL_FALLBACK", ""), typed=True)
    return [(model, use_local) for model in parse_fallback_chain()]


def choose_image_model(explicit: Iterable[Any], automatic: Iterable[Any], *,
                       refused: Optional[Callable[[str], str]] = None) -> Tuple[str, List[Tuple[str, str]]]:
    """Pick the model that receives an image for a VLM or caption call.

    A candidate is its ``(model, use_local)`` pair, or a bare id. Returns
    ``(model, passed_over)``: ``model`` is "" when nothing can take the
    image, and ``passed_over`` pairs each skipped candidate with why. An explicit
    model (an owner-switched vision route, ``vlm_query model=``, the vision slot)
    is called even when its metadata says no; only our own lane's limit, or its
    route having refused this very image earlier in the task (``refused`` names
    why), skips it. Automatic candidates take a confirmed yes first, then an
    unknown; a confirmed no and a route that refused this image are skipped.
    """
    passed_over: List[Tuple[str, str]] = []
    seen: set = set()
    for model, use_local in candidate_routes(explicit, seen):
        lane = own_lane_without_images(model, use_local=use_local)
        why = f"our {lane} transport lane cannot carry images" if lane else (refused(model) if refused else "")
        if not why:
            return model, passed_over
        passed_over.append((local_lane_label(model, use_local), why))
    unknown = ""
    for model, use_local in candidate_routes(automatic, seen):
        lane = own_lane_without_images(model, use_local=use_local)
        why = f"our {lane} transport lane cannot carry images" if lane else (refused(model) if refused else "")
        if why:
            passed_over.append((local_lane_label(model, use_local), why))
            continue
        verdict = _image_input_verdict(model, model_role="vision", use_local=False)
        if verdict is True:
            return model, passed_over
        if verdict is None:
            unknown = unknown or model
        else:
            passed_over.append((model, ""))
    return unknown, passed_over


def describe_passed_over(passed_over: Iterable[Tuple[str, str]]) -> str:
    """Why each candidate was passed over, with the metadata's source and date."""
    return "; ".join(f"{model} ({why or _metadata_says_no(model)})" for model, why in passed_over)


def resolve_vision_caption_model(ctx: Any, llm: Any, *, use_local: bool = False,
                                 refused: Optional[Callable[[str], str]] = None) -> str:
    """The model that captions an image for a route that will not receive it, or "".

    An owner-switched vision route and the explicit vision slot are used even when
    their metadata says no, unless their route refused this image earlier in the
    task (``refused``); automatic candidates prefer a confirmed yes, then an
    unknown, and skip a confirmed no, such a route and our own lanes. A local Main
    route captions only through an explicit vision slot, so it starts no hidden
    remote image work; nor does work its routing rules keep on this computer
    (``route_rules.here_only``), whatever route it acts on now: only the owner's
    switch on its own card, or a vision slot that runs here, captions for it.
    """
    from ouroboros.model_wait import current_model_wait
    from ouroboros.route_rules import here_only, keeps_local

    wait = current_model_wait()
    override = wait.overrides.get("vision") if wait is not None else None
    if override:
        return "" if override.get("use_local") else choose_image_model([(override["model"], False)], (), refused=refused)[0]
    from ouroboros.route_choice import following_route, model_role_slot_override

    explicit = model_role_slot_override({"model_role": "vision"})  # None: the slot is empty and follows Main
    tool_ctx = getattr(wait, "tool_context", None)
    held = here_only(tool_ctx)
    if held and explicit is not None and keeps_local(tool_ctx, *explicit):
        explicit = None  # the slot every work shares is no choice of this one's: its image stays here
    if (use_local or held) and explicit is None:
        return ""
    # Each candidate as it routes: one on our local lane is passed over by name.
    automatic = [] if held else [following_route("vision"), (getattr(ctx, "model", ""), getattr(ctx, "use_local", None)),
                                 acting_candidate(ctx), following_route("light"), *chain_candidates()]
    if not held:
        try:
            automatic.append(following_route("main", llm))
        except Exception:
            pass
    return choose_image_model([explicit or ""], automatic, refused=refused)[0]


# --- The projection policy ---------------------------------------------------

def _image_url_from_block(block: Dict[str, Any]) -> str:
    """The image a block carries as one URL, in any shape a send copy or wire payload uses.

    Chat (``image_url``), Responses (``input_image``) and Anthropic ``source``
    blocks; an Anthropic base64 source reads back as the data URL it was split from.
    """
    image_url = block.get(TOOL_IMAGE_TYPE if block.get("type") == TOOL_IMAGE_TYPE else "image_url")
    if isinstance(image_url, dict):
        return str(image_url.get("url") or "")
    if isinstance(image_url, str) and image_url:
        return image_url
    source = block.get("source")
    if isinstance(source, dict):
        if source.get("type") == "base64":
            return f"data:{source.get('media_type') or 'image/png'};base64,{source.get('data') or ''}"
        return str(source.get("url") or "")
    return str(block.get("url") or "")


def _is_image(block: Any) -> bool:
    return isinstance(block, dict) and str(block.get("type") or "") in _IMAGE_TYPES


def _has_image(messages: List[Dict[str, Any]]) -> bool:
    return any(
        isinstance(msg, dict) and isinstance(msg.get("content"), list) and any(map(_is_image, msg["content"]))
        for msg in messages
    )


def _rewrite(messages: List[Dict[str, Any]],
             project: Callable[[Dict[str, Any]], Optional[str | tuple[str, str]]]) -> List[Dict[str, Any]]:
    """Replace each image block for which ``project`` returns text; ``messages`` itself when none.

    The replacement keeps ``_source_path`` so a re-view hint survives; host
    metadata never reaches the wire (``_copy_messages_with_cache_policy``).
    """
    out: Optional[List[Dict[str, Any]]] = None
    for msg_index, msg in enumerate(messages):
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for block_index, block in enumerate(content):
            if not _is_image(block):
                continue
            replacement_value = project(block)
            if replacement_value is None:
                continue
            if out is None:
                out = copy.deepcopy(messages)
            text, form = replacement_value if isinstance(replacement_value, tuple) else (replacement_value, '')
            replacement: Dict[str, Any] = {"type": "text", "text": text}
            if block.get("_source_path"):
                replacement["_source_path"] = block["_source_path"]
            if form:
                note_image_projection(replacement, form)
                if block.get("type") == TOOL_IMAGE_TYPE:
                    from ouroboros.tools.vision_media import note_tool_image_projection

                    note_tool_image_projection(block, omitted=text, reason_code={
                        "caption": "caption", "refusal_marker": "media_refused", "preparation_failed": "unreadable",
                        "remote_media_unconfirmed": form}.get(form, "no_media_form"))
            out[msg_index]["content"][block_index] = replacement
    return messages if out is None else out


def _url_digest(url: str) -> str:
    """The image key shared by the caption memo and the refused set: sha256 of the image URL."""
    return sha256(str(url or "").encode("utf-8", errors="replace")).hexdigest() if url else ""


def _image_digest(block: Dict[str, Any]) -> str:
    return _url_digest(_image_url_from_block(block))


# --- Refused images: what a physical candidate carried, the refusal, the task's memory ---

# Task memory of refused images in ``accumulated_usage`` ({route key: {digest: facts}}),
# and the same shape alive only while the one same-round retry runs.
REFUSED_IMAGES_KEY, _PENDING_REFUSALS_KEY = "_vision_refused_images", "_vision_refused_pending"
# {route key: [digest]}: the images of a route's last answered Main request that carried any, so known to pass there.
ANSWERED_IMAGES_KEY = "_vision_answered_images"
# Route key suffix of what a request that also carried an original taught; a refusal there holds for such requests only.
_BESIDE_ORIGINAL = "|beside an original"
# A completed structural refusal: the classifier's typed kind at these HTTP statuses.
_REFUSAL_STATUSES = {"bad_request": frozenset({400, 422}), "provider_error": frozenset({404, 415})}
_PHYSICAL_IMAGE_TYPES = _IMAGE_TYPES | {"input_image"}
_CANDIDATE_IMAGES: Dict[str, Tuple[frozenset, bool]] = {}  # image digests, whether the same candidate carries originals
_CANDIDATE_IMAGES_LOCK = threading.Lock()
_CANDIDATE_IMAGES_KEPT, _REFUSAL_WORDS_MAX = 256, 500


def _payload_parts(payload):
    for field in ("messages", "input"):
        yield from request_parts(payload.get(field))


def payload_image_digests(payload):
    return frozenset(_url_digest(url) for part in _payload_parts(payload)
                     if str(part.get("type") or "") in _PHYSICAL_IMAGE_TYPES and (url := _image_url_from_block(part)))


def note_candidate_images(raw_sha256: Optional[str], payload: Any) -> None:
    """Record which images one final physical candidate carries and whether it also carries originals, by raw sha256.

    Called where the candidate is bound (``llm_attempt._attempt_request``): a pure
    function of the candidate's bytes, read back by its identity alone (a dispatch
    predicate's ``AttemptRequest``, a failed attempt's capture). Bounded; never raises.
    """
    key = str(raw_sha256 or "")
    try:
        with _CANDIDATE_IMAGES_LOCK:
            if key in _CANDIDATE_IMAGES:  # a re-sent candidate (a 5xx series) becomes the newest entry again
                _CANDIDATE_IMAGES[key] = _CANDIDATE_IMAGES.pop(key)
            if not key or key in _CANDIDATE_IMAGES or not isinstance(payload, Mapping):
                return
        found = (payload_image_digests(payload), any(map(is_inline_non_image, _payload_parts(payload))))
        with _CANDIDATE_IMAGES_LOCK:
            _CANDIDATE_IMAGES[key] = found
            while len(_CANDIDATE_IMAGES) > _CANDIDATE_IMAGES_KEPT:
                _CANDIDATE_IMAGES.pop(next(iter(_CANDIDATE_IMAGES)))
    except Exception:
        log.debug("candidate image digests unavailable", exc_info=True)


def _candidate_media(candidate: Any) -> Optional[Tuple[frozenset, bool]]:
    raw_sha256 = candidate if isinstance(candidate, str) else getattr(candidate, "candidate_raw_sha256", None)
    with _CANDIDATE_IMAGES_LOCK:
        return _CANDIDATE_IMAGES.get(str(raw_sha256 or ""))


def candidate_images(candidate: Any) -> Optional[frozenset]:
    """Images of an attempt or capture. A raw digest suffices on self-describing wires."""
    digests = getattr(candidate, "candidate_image_digests", None)
    if digests is not None:
        return frozenset(digests)
    facts = _candidate_media(candidate)
    return facts[0] if facts is not None else None


def image_route_key(model: str, role: str = "vision", pin: Optional[str] = None) -> str:
    """The vision route a refusal belongs to: the resolved route's own scope, model and account.

    Another model, provider, endpoint, routing option, API key or account is another route: a
    fallback never inherits a refusal (OpenRouter's public catalog scope included), and equal model
    strings with different accounts are different routes (``model_slots.route_binding``: ``role``'s
    account unless ``pin`` names one; Auto and API routes have none). Our local lane carries no image and is not asked.
    """
    name = str(model or "").strip()
    if not name:
        return ""
    try:
        from ouroboros.llm import LLMClient
        from ouroboros.model_slots import route_binding
        from ouroboros.model_wait import current_model_wait

        target, waiter = LLMClient()._resolve_remote_target(name), current_model_wait()
        chosen = (waiter.overrides.get(role) or {}) if waiter is not None and pin is None else {}
        if chosen.get("model", name) == name and chosen.get("model_account_override") is not None:
            pin = chosen["model_account_override"]  # the owner's live choice binds the role, as the send does
        account = route_binding(name, False, role, overrides=None if pin is None else {
            role: {"model_account_override": pin}})[2]
        scope = image_route_scope(target, catalog=False) or str(target.get("provider") or "")
    except Exception:  # an unreadable route (e.g. an unparseable endpoint) is keyed by its model alone
        return name
    return "|".join((scope, str(target.get("source") or ""), str(target.get("resolved_model") or name), account))


def _route_refusals(accumulated_usage: Any, model: str, role: str = "vision",
                    pin: Optional[str] = None, scope: str = "") -> Dict[str, Dict[str, Any]]:
    usage = accumulated_usage if isinstance(accumulated_usage, dict) else {}
    records = [record for record in (usage.get(REFUSED_IMAGES_KEY), usage.get(_PENDING_REFUSALS_KEY))
               if isinstance(record, dict) and record]
    route, merged = (image_route_key(model, role, pin) + scope if records else ""), {}
    for record in records:
        merged.update(record.get(route) or {})
    return merged


def refused_images(routing: VisionRoutingContext) -> Dict[str, Dict[str, Any]]:
    """Images kept from this route since a request with them was refused there: digest -> what is known of that refusal.

    Such an image takes its mode's text instead of pixels (Auto and Caption: a caption
    from a route that did not refuse it, else a marker; Inline: a marker)."""
    return _route_refusals(routing.accumulated_usage, routing.model, routing.model_role or "main",
                           routing.model_account_override)


def _refused_beside_original(routing: VisionRoutingContext, messages: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Images this route refused beside an original, for a request that carries one too or that refusal's own retry."""
    usage = routing.accumulated_usage if isinstance(routing.accumulated_usage, dict) else {}
    if usage.get(REFUSED_IMAGES_KEY) and not any(map(is_inline_non_image, request_parts(messages))):
        usage = {_PENDING_REFUSALS_KEY: usage.get(_PENDING_REFUSALS_KEY)}  # that retry's own, never the task's memory
    return _route_refusals(usage, routing.model, routing.model_role or "main", routing.model_account_override, _BESIDE_ORIGINAL)


def _refusal_answer(facts: Mapping[str, Any]) -> str:
    """The provider's own answer: status, code and its words verbatim (bounded)."""
    status, code = facts.get("status"), str(facts.get("code") or "").strip()
    head = ", ".join(part for part in (f"HTTP {status}" if status else "",
                                       f"code {code}" if code and code != str(status) else "") if part)
    message = " ".join(str(facts.get("message") or "").split())
    if len(message) > _REFUSAL_WORDS_MAX:
        message = message[:_REFUSAL_WORDS_MAX].rstrip() + "…"
    said = f': "{message}"' if message else ""
    return f"{head or 'no status'}{said}"


def _beside(facts: Mapping[str, Any]) -> str:
    return " beside an attached file" if facts.get("beside_original") else ""


def _images(facts: Mapping[str, Any]) -> str:
    return ("an image" if (count := facts.get("images") or 1) == 1 else f"{count} images") + _beside(facts)


def _unattributed_failure(facts: Mapping[str, Any]) -> str:
    """What the route did with a request, where that is not certainly about one image; "" for an image's own refusal."""
    if (facts.get("status") or 0) >= 500:
        return f"hit a server error on a request with {_images(facts)}, not known to be the cause"
    several = (facts.get("images") or 1) > 1 and facts.get("status") != 404  # a 404 takes no image at all
    return f"refused a request with {_images(facts)}" if several else ""


def refusal_words(facts: Mapping[str, Any]) -> str:
    said = f"this route refused this image{_beside(facts)} earlier in the task"
    if failure := _unattributed_failure(facts):
        new = {True: "; this one was new", False: "; none of them was new"}.get(facts.get("new"))
        said = f"earlier in the task this route {failure}{new + ' since its last answer' if new else ''}"
    return f"{said} ({_refusal_answer(facts)})"


def _refused_requests(facts: Mapping[str, Any]) -> str:
    return "requests that carry an attached file" if facts.get("beside_original") else "requests"


def refusal_check(accumulated_usage: Any, digests: Iterable[str], *,
                  alone: bool = False) -> Optional[Callable[[str], str]]:
    """Why a candidate model may not receive these images (its route refused one), or None. A question about one
    image ``alone`` is barred only by that image's own refusal."""
    found, usage = [digest for digest in digests if digest], accumulated_usage
    if not found or not isinstance(usage, dict) or not (usage.get(REFUSED_IMAGES_KEY) or usage.get(_PENDING_REFUSALS_KEY)):
        return None

    def refused_by(model: str) -> str:
        refusals = _route_refusals(usage, model)
        facts = next((refusals[digest] for digest in found if digest in refusals), None)
        return refusal_words(facts) if facts is not None and not (alone and _unattributed_failure(facts)) else ""

    return refused_by


def record_image_refusal(accumulated_usage: Any, model: str, digests: Iterable[str],
                         facts: Mapping[str, Any]) -> None:
    """Remember for the rest of the task that ``model``'s route refused a request with these images.

    Task memory only, never ``capability_evidence.json``: a refusal observes one request."""
    route, found = image_route_key(model), {digest for digest in digests if digest}
    if route and found and isinstance(accumulated_usage, dict):
        record = accumulated_usage.setdefault(REFUSED_IMAGES_KEY, {}).setdefault(route, {})
        record.update({digest: {"images": len(found), **facts} for digest in found})


def query_image_url(image: Mapping[str, Any]) -> str:
    """The URL ``LLMClient.vision_query`` sends for one image (a ``url``, or ``base64`` + ``mime``)."""
    if "url" in image or "base64" not in image:
        return str(image.get("url") or "")
    return f"data:{image.get('mime', 'image/png')};base64,{image['base64']}"


def query_image_digests(images: Iterable[Any]) -> List[str]:
    """The refused-set keys of a ``vision_query`` call's images: the URLs it sends."""
    return [_url_digest(query_image_url(image)) for image in images if isinstance(image, Mapping)]


def completed_image_refusal(error: BaseException) -> Optional[Dict[str, Any]]:
    """A VLM or caption call's completed 400/422 or 404/415 refusal with the provider's words, else None.

    The Main trigger's typed facts without its 5xx case: an image sub-call runs no
    same-request retry series that could be spent."""
    try:
        from ouroboros.loop_llm_call import classify_llm_exception
        from ouroboros.loop_transport import owner_provider_message

        capture = getattr(error, "physical_attempt_capture", None)
        status = getattr(capture, "provider_status_code", None)
        if (not isinstance(error, Exception) or not isinstance(status, int) or isinstance(status, bool)
                or status not in _REFUSAL_STATUSES.get(classify_llm_exception(error).kind, ())):
            return None
        return {"status": status, "code": str(getattr(capture, "provider_code", "") or ""),
                "message": owner_provider_message(error) or str(getattr(capture, "provider_error", "") or "")}
    except Exception:
        log.debug("image refusal facts unreadable", exc_info=True)
        return None


_INPUT_REFUSALS = ("input_requirements_unmet", "remote_media_unconfirmed", "unsupported_input")


def round_refusal(accumulated_usage: Mapping[str, Any], failed: Any, *, after_series: bool = False,
                  engine_status: Any = None) -> Optional[Dict[str, Any]]:
    """The facts of a completed refusal of a Main request, else None.

    From the failed attempt itself: its capture's HTTP status (``engine_status``: the one a
    Claudexor engine passed on from its provider, which no capture holds), and the kind the
    classifier stamped for it. A completed 400/422 (``bad_request``) or 404/415
    (``provider_error``), or a 5xx once the ordinary same-request retries used their
    whole attempt budget (not when a deadline or a refusal stopped them; ``after_series``:
    this single attempt followed such a spent series). Never auth, quota, rate limits,
    policy, overflow, a deadline or an unknown outcome (nor while the round holds an
    unresolved repeat); the ledger's money state is no outcome.
    """
    from ouroboros.loop_llm_call import RETRY_ATTEMPTS_SPENT_KEY, RETRY_WALL_EXHAUSTED_KEY, RESTORED_UNKNOWN_ROUND_KEY

    status, kind = getattr(failed, "provider_status_code", None), str(accumulated_usage.get("_last_llm_error_kind") or "")
    status = engine_status if status is None else status
    if (not isinstance(status, int) or isinstance(status, bool) or accumulated_usage.get("_pending_transport_outcome")
            or isinstance(accumulated_usage.get(RESTORED_UNKNOWN_ROUND_KEY), dict)):
        return None
    completed = status in _REFUSAL_STATUSES[kind] if kind in _REFUSAL_STATUSES else (
        kind == "provider_transient" and 500 <= status <= 599
        and accumulated_usage.get(RETRY_WALL_EXHAUSTED_KEY) is True
        and (after_series or accumulated_usage.get(RETRY_ATTEMPTS_SPENT_KEY) is True))
    return {"status": status, "kind": kind, "code": str(getattr(failed, "provider_code", "") or ""),
            "message": str(accumulated_usage.get("_last_llm_provider_message") or getattr(failed, "provider_error", "") or ""),
            } if completed else None


def model_input_refusal(accumulated_usage: Mapping[str, Any], failed: Any) -> Optional[Dict[str, Any]]:
    """The facts of this round's Main request that carried inline originals and was refused for them, proven before
    any provider read it (``provider_not_dispatched``; an unknown upload or create answer is no refusal), else None:
    this host's check at upload (``llm_claudexor_inputs.require_model_inputs``, its ``model_input`` reason), a server
    engine's media consent (which a frame or a page of the owner's file needs too), the engine's own
    ``inputRequirements`` or its source's ``unsupported_input`` (a file, or an older Claude Code). Its retry goes to the
    same route without the one it names (``refused_input``) or without them all, never to another model. The pictures
    are ``image_refusal``'s: one the source names (``refused_image``), or all when it names none (too many of them)."""
    failure, media = accumulated_usage.get("_last_llm_failure") or {}, _candidate_media(failed)
    source, picture = failure.get("provider_code") == "unsupported_input", str(failure.get("refused_image") or "")
    originals = media and (media[1] or picture in media[0] or source and media[0]) and (
        failure.get("model_input") or failure.get("provider_code") in _INPUT_REFUSALS)
    if not (failure.get("physical_attempt_id") == getattr(failed, "attempt_id", None)
            and failure.get("provider_not_dispatched") is True
            and (originals or failure.get("provider_code") == "remote_media_unconfirmed")):
        return None
    return {"status": None, "kind": str(accumulated_usage.get("_last_llm_error_kind") or ""), "model_input": True,
            "code": str(failure.get("model_input") or failure.get("provider_code") or ""),
            "refused_input": str(failure.get("refused_input") or ""),
            "refused_image": picture, "refused_images": frozenset({picture}) if picture else media[0] if (
                source and not failure.get("refused_input")) else frozenset(),
            "message": str(accumulated_usage.get("_last_llm_provider_message") or failure.get("error") or "")}


def image_refusal(accumulated_usage: Mapping[str, Any], failed: Any, *, after_series: bool = False) -> Optional[Dict[str, Any]]:
    """``round_refusal`` about pixels. An original an earlier answer read can still be in ``failed``: the same completed
    refusals count beside it, and ``beside_original`` marks what they teach as true only of such requests. Of an engine's
    own refusal (``model_input_refusal``) only the pictures it is about are refused, whatever stood beside them."""
    facts = round_refusal(accumulated_usage, failed, after_series=after_series)
    if not facts and (named := model_input_refusal(accumulated_usage, failed)) and named["refused_images"]:
        return {**named, "digests": named["refused_images"]}
    digests = candidate_images(failed) if facts else None
    if not digests:
        return None
    media = _candidate_media(failed)
    return {**facts, "digests": digests, **({"beside_original": True} if media and media[1] else {})}


def _credit_attached_picture(block: Dict[str, Any], original: str, previous: Any, receipt: Dict[str, Any]) -> None:
    """A picture's caption call is Vision's read of its file by the proof ``vlm_query`` asks for: its own settled attempt
    carried exactly these pixels, and a Claudexor reply named who took them. Resized: a sample; a frame or a page: a
    sample of the file it was cut from (``view_media.picture_source``)."""
    from ouroboros.attachment_access import observe_delivered
    from ouroboros.model_wait import current_model_wait
    from ouroboros.tools.view_media import picture_source
    from ouroboros.tools.vision import _accepted_by, _accepted_pixels, _picture_evidence

    tool_ctx = getattr(current_model_wait(), "tool_context", None)
    path, digest = block.get("_admitted_path") or block.get("_source_path"), block.get("_source_sha256")
    by = _accepted_by(receipt) if tool_ctx is not None and path and digest else ""
    if by and (pixels := _accepted_pixels(previous, receipt)):
        source, access = (cut, "sample") if (cut := picture_source(block)) else _picture_evidence(tool_ctx, {
            "url": original, "input_path": path, "source_sha256": digest,
            "_attachment_image": block.get("_attachment_image")}, pixels)
        observe_delivered(tool_ctx, source_path=source["source_path"], source_sha256=source["source_sha256"],
                          access=access, by=by, coverage=source.get("coverage"), reason_code=source.get("reason_code", ""))


def _caption_for_block(
    block: Dict[str, Any],
    *,
    ctx: Any,
    llm: Any,
    accumulated_usage: Dict[str, Any],
    drive_root: pathlib.Path | None = None,
    task_id: str = "",
    event_queue: Any = None,
) -> Tuple[str, str]:
    """Return (caption, failure). Each candidate's prepared-byte identity governs its
    refusal and memo lookup: a kept caption answers for equal pixels of another page or
    moment, as words, never as another delivery. Only the call's own proof of who accepted the
    pixels credits their file with a read. A cut with an unresolved send is not asked about again
    on the same route for the same local read. A returned error or empty caption can be retried."""
    from ouroboros.llm_helper_window import capture_vision_slot_options
    from ouroboros.route_choice import live_route_scope
    from ouroboros.tools.view_media import picture_source
    from ouroboros.tools.vision_media import _REP
    from ouroboros.usage_accounting import last_physical_attempt_capture

    memo = accumulated_usage.setdefault("_vision_caption_memo", {})

    with live_route_scope():
        model, url, url_digest, preparation_note, failure = prepare_caption_image(block, ctx, llm, accumulated_usage)
        caption_opts = capture_vision_slot_options(model) if model and url else {}
    key = f"{url_digest}|{model}|v1"  # Completed captions remain reusable after their generating account is unavailable.
    if memo.get(key):
        return str(memo[key]), ""
    failed_key = (f"cut_unresolved|{getattr(block.get(_REP), 'occurrence', '') or url_digest}|{model}"
                  if picture_source(block) else "")
    if earlier := memo.get(failed_key):
        return "", str(earlier)
    from ouroboros.loop_llm_call import TIMEOUT_REPEAT_KEY  # an owed timeout repeat (#1886) buys no caption
    if not model or not url:
        return "", failure
    if TIMEOUT_REPEAT_KEY in accumulated_usage:
        return "", failure or "no new caption is generated for a timeout repeat"
    if getattr(ctx, "cached_captions_only", False):
        return "", "no new caption is generated for this request; only cached captions can be used"
    call_id = new_call_id("vision_caption")
    task_attempt = getattr(ctx, "task_attempt", None)
    prompt_ref = {}

    def operation(phase: str, **facts: Any) -> None:
        emit_cognitive_operation_event(event_queue, task_id=task_id, operation_id=call_id, phase=phase,
                                       kind="vlm", task_attempt=task_attempt, **facts)

    operation("started")
    # Receipts are BOOKKEEPING and live OUTSIDE the caption-producing try: a
    # persist_call failure used to jump into the failure arm below, REPLACE the
    # paid caption with a failure label and memoize it for the task.
    if drive_root is not None:
        try:
            prompt_ref = persist_call(
                drive_root,
                task_id=task_id,
                call_id=f"{call_id}_request",
                call_type="vision_caption_request",
                payload={"prompt": _CAPTION_PROMPT, "model": model,
                         "image_url": url},
                manifest={"model": model},
            )
        except Exception:
            log.warning("vision caption request receipt failed", exc_info=True)
    original = block.get("_original_image_url") or _image_url_from_block(block)
    previous = getattr(last_physical_attempt_capture(), "attempt_id", None)
    asked = False
    try:
        reserve = _vision_finalization_reserve()
        deadline_ts = getattr(ctx, "deadline_ts", None)
        if owner_deadline_exhausted(deadline_ts=deadline_ts, reserve_sec=reserve):
            raise TimeoutError("owner deadline leaves no window for a vision caption")
        asked = True
        text, usage = llm.vision_query(
            _CAPTION_PROMPT,
            [{"url": url, "_original_image_url": original, "source_sha256": block.get("_source_sha256"),
              "input_path": block.get("_admitted_path") or block.get("_source_path")}],
            model=model,
            reasoning_effort=resolve_effort("task"),
            timeout=transport_timeout_with_deadline(
                get_vision_caption_timeout_sec(), deadline_ts=deadline_ts, reserve_sec=reserve),
            purpose="caption",
            **({"model_account_override": caption_pin}
               if (caption_pin := caption_opts.get("model_account_override")) is not None else {}),
            **({"follow_settings_slot": False}
               if caption_opts.get("follow_settings_slot") is False else {}),
            # The same window bounds the send after image preparation and the slot wait (#572).
            **({"caller_dispatch_deadline_ts": deadline_ts - reserve}
               if isinstance(deadline_ts, (int, float)) and not isinstance(deadline_ts, bool) else {}),
        )
        response_received_at = utc_now_iso()
    except Exception as exc:
        from ouroboros.llm_claudexor import propagate_model_error
        from ouroboros.transport_custody import lost_answer_on_chain

        why = f"{type(exc).__name__}: {exc}"
        if failed_key and asked and lost_answer_on_chain(exc):
            memo[failed_key] = why
        propagate_model_error(exc)
        operation("failed")
        model, refusal, digests = refusal_identity(exc, model, lambda _route: [url_digest])
        if refusal is not None:
            record_image_refusal(accumulated_usage, model, digests, {**refusal, "via": "caption", "model": model})
        return "", why
    model, key, preparation_note = sent_caption_identity(usage, model, key, preparation_note)
    try:
        from ouroboros.llm import add_usage

        add_usage(accumulated_usage, usage)
    except Exception:
        pass
    try:
        from ouroboros.pricing import emit_llm_usage_event

        cost = float(usage["cost"]) if isinstance(usage, dict) and usage.get("cost") is not None else None
        emit_llm_usage_event(event_queue, task_id, model, {**usage, "llm_call_id": call_id}, cost,
                             category="task", source="vision_caption", response_received_at=response_received_at)
    except Exception:
        pass
    caption = str(text or "").strip()
    if caption and preparation_note:
        caption = preparation_note + " " + caption
    if drive_root is not None:
        try:
            persist_call(
                drive_root,
                task_id=task_id,
                call_id=f"{call_id}_response",
                call_type="vision_caption_response",
                payload={"caption": caption, "usage": usage, "prompt_ref": prompt_ref},
                manifest={"model": model},
            )
        except Exception:
            log.warning("vision caption response receipt failed", exc_info=True)
    operation("finished", response_received_at=response_received_at)
    receipt = (usage if isinstance(usage, dict) else {}).get("_vision_query_receipt") or {}
    if key:  # exactly one picture was prepared (``sent_caption_identity``)
        _credit_attached_picture(block, original, previous, receipt)
    if not caption:
        return "", f"{model} returned an empty caption"
    if key:
        memo[key] = caption
    return caption, ""


def _caption_or_marker(block: Dict[str, Any], routing: VisionRoutingContext, reason: str,
                       refusal: Optional[Dict[str, Any]] = None) -> tuple:
    """A caption (or a truthful marker) in place of the image; ``refusal`` also names the route's refusal."""
    memo = _start_captions.get() if routing.use_local and refusal is None else None
    key = (id(block), routing.model, routing.model_role, routing.cached_captions_only)
    if memo is not None and key in memo:
        return memo[key][1]
    caption, failure = _caption_for_block(  # ``_caption`` is the label its message gives a picture, no description
        block,
        ctx=routing,
        llm=routing.llm,
        accumulated_usage=routing.accumulated_usage,
        drive_root=routing.drive_root,
        task_id=routing.task_id,
        event_queue=routing.event_queue,
    )
    if refusal is not None:
        refusal["projected"] = "caption" if caption else "marker"
        if caption:
            return f"[{reason}; a caption replaces it] [image caption: {caption}]", 'caption_after_refusal'
        if failure:
            return f"[image omitted: {reason}; its caption failed: {failure}]", 'caption_failed'
    if caption:
        result = f"[image caption: {caption}]", 'caption'
    elif failure:
        result = f"[image caption unavailable: {failure}]", 'caption_failed'
    else:
        result = f"[image omitted: {reason}; no caption route is available]", 'caption_unavailable'
    if memo is not None:
        memo[key] = (block, result)  # hold the source block's identity, not just its recyclable id
    return result


def _lane_marker(lane: str, block: Dict[str, Any]) -> str:
    from ouroboros.llm_messages import own_lane_image_marker

    return own_lane_image_marker(lane, str(block.get("_caption") or "").strip())


def _refused_marker(block: Dict[str, Any], refused: Mapping[str, Dict[str, Any]]) -> Optional[str]:
    """Inline: a refused image becomes a marker quoting the provider; no caption call is made."""
    facts = refused.get(_image_digest(block))
    if facts is None:
        return None
    facts["projected"] = "marker"
    return (f"[image omitted: {refusal_words(facts)}; Inline mode keeps this image out of this "
            f"route's {_refused_requests(facts)} for the rest of the task]")


def _refused_caption(block: Dict[str, Any], routing: VisionRoutingContext,
                     refused: Mapping[str, Dict[str, Any]]) -> Optional[tuple[str, str]]:
    facts = refused.get(_image_digest(block))
    return None if facts is None else _caption_or_marker(block, routing, refusal_words(facts), facts)


def _unshared_form(block: Dict[str, Any], routing: VisionRoutingContext, why: str, mode: str) -> Optional[tuple[str, str]]:
    """A frame or a page of the owner's file for a server engine without Media sharing (``why``): under Auto a caption
    from a route that may have it, else a marker. None for any other picture."""
    from ouroboros.tools.view_media import picture_source

    if not picture_source(block).get("owner_file"):
        return None
    text, form = _caption_or_marker(block, routing, why) if mode == "auto" else (f"[image omitted: {why}]", "")
    return (text, form) if form == "caption" else (
        text if why in text else f"{text} [{why}]", "remote_media_unconfirmed")


def _project(messages: List[Dict[str, Any]], routing: VisionRoutingContext, purpose: str) -> List[Dict[str, Any]]:
    lane = own_lane_without_images(routing.model, use_local=routing.use_local)
    # A VLM or caption call names its model explicitly: Inline semantics, never a caption.
    mode = get_image_input_mode() if purpose == "main" else "inline"
    if mode == "off":
        return _rewrite(messages, lambda _block: (_OFF_MARKER, 'images_off'))
    # A VLM or caption model was chosen past the routes that refused its image.
    refused = {**_refused_beside_original(routing, messages), **refused_images(routing)} if purpose == "main" and not lane else {}
    if lane and mode == "inline":
        return _rewrite(messages, lambda block: (_lane_marker(lane, block), 'transport_marker'))
    if not lane and mode in {"auto", "inline"}:
        def refused_form(block):
            if mode == "auto":
                return _refused_caption(block, routing, refused)
            return (text, 'refusal_marker') if (text := _refused_marker(block, refused)) is not None else None

        from ouroboros.tools.vision_media_recipient import media_consent_refusal

        if unshared := media_consent_refusal(routing.model, routing.model_role):
            messages = _rewrite(messages, lambda block: _unshared_form(block, routing, unshared, mode))
        if mode == "inline" or _image_input_verdict(
                routing.model, model_role=routing.model_role, use_local=routing.use_local,
                model_account_override=routing.model_account_override) is not False:
            if refused:
                messages = _rewrite(messages, refused_form)
            messages = prepare_route_images(messages, routing.model)
            return _rewrite(messages, refused_form) if refused else messages
        reason = _metadata_says_no(routing.model)
    elif lane:
        reason = f"our {lane} transport lane cannot carry images"
    else:
        reason = "Caption mode sends a caption instead of the image"
    return _rewrite(messages, lambda block: _caption_or_marker(block, routing, reason))


def withhold_images(messages: List[Dict[str, Any]], error: BaseException, *,
                    purpose: str = "main") -> List[Dict[str, Any]]:
    """The safe projection after the projection itself failed.

    Unknown evidence may send pixels; a failure to carry out the owner's mode may
    not, except where the mode sends pixels whatever the evidence (Inline, or an
    explicitly named VLM/caption model, whose own lane still marks its images).
    The marker discloses the failure.
    """
    mode = get_image_input_mode() if purpose == "main" else "inline"
    marker = (f"[image omitted: image preparation failed ({type(error).__name__}); "
              f"not sent under the {mode} image mode]")
    return _rewrite(messages, lambda block: (marker, 'preparation_failed')
                    if mode != "inline" or block.get("type") == TOOL_IMAGE_TYPE else None)


def priced_as_sent(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``messages`` as a send of them would carry their images where that projection asks no model and no route:
    the Off mode's marker, ``_project``'s one such branch. ``messages`` itself under every other mode, whose
    projection may caption (a model call) or prepare pixels, so a size check prices the canonical image there.

    For a host check sizing a request it has not built (``context_renewal``): the estimator prices an image block
    at the proxy of its pixels (``context_budget.IMAGE_BLOCK_CHAR_EQUIVALENT``), which no send under this mode
    carries, and a request is admitted on what it carries.
    """
    if not _has_image(messages) or get_image_input_mode() != "off":
        return messages
    return _rewrite(messages, lambda _block: _OFF_MARKER)  # the same words, with no projection note to keep


def prepare_messages_for_send(
    messages: List[Dict[str, Any]],
    *,
    routing: VisionRoutingContext,
    purpose: str = "main",
) -> List[Dict[str, Any]]:
    """Project image blocks for one send; the canonical transcript is never changed.

    Returns ``messages`` itself when every image goes as pixels. ``purpose`` is
    "main" (the owner's image mode applies), "vlm" or "caption" (an explicitly
    named model: pixels, never a caption, so a caption cannot recurse). A Main send
    first reads back each attached video, audio or PDF original when it is the route that
    original was attached for and takes it, as the conversation decided it before
    (``tools/vision_media.project_media_originals``).
    """
    if purpose == "main":
        from ouroboros.store import StoreBusy
        from ouroboros.tools.vision_media import project_media_originals

        try:
            messages = project_media_originals(messages, routing.model, routing.use_local, routing.accumulated_usage,
                                               role=routing.model_role, account=routing.model_account_override)
        except StoreBusy as error:  # a control read failed before dispatch; never continue without the files
            from ouroboros.llm_attempt import _PhysicalSendNotStarted

            raise _PhysicalSendNotStarted("owner_launch_authority_unavailable") from error
    if not _has_image(messages):
        return messages
    try:
        return _project(messages, routing, purpose)
    except Exception as error:
        from ouroboros.llm_claudexor import propagate_model_error
        from ouroboros.tools.vision_media import MediaRecipientChanged

        if isinstance(error, MediaRecipientChanged):
            raise
        propagate_model_error(error)
        log.warning("image projection failed; images withheld per the image mode", exc_info=True)
        return withhold_images(messages, error, purpose=purpose)


def withhold_media_for_fit(usage: Dict[str, Any], refused: Any) -> str:
    """The size recovery's first step when the refused Main copy's inline originals explain its excess
    (``tools/vision_media.withhold_for_fit``): its name, else ""."""
    from ouroboros.tools.vision_media import MEDIA_FIT_STEP, withhold_for_fit

    return MEDIA_FIT_STEP if withhold_for_fit(usage, refused) else ""


# --- The same-round retry after a Main refusal: without its unread originals, then without its images ---

# The round's error stamps a retry that never left the host gives back unchanged.
_ROUND_ERROR_KEYS = ("_last_llm_error", "_last_llm_error_kind", "_last_llm_retry_same_request", "_last_llm_status_code",
                     "_last_llm_provider_code", "_last_llm_provider_message", "_last_llm_provider_fields", "_last_llm_provider_answer",
                     "_last_llm_provider_message_cut", "_last_llm_resource_refusal", "_last_llm_reset_at",
                     "_last_llm_attempt_custody", "_last_llm_failure", "execution_status", "reason_code")


def _round_capture(ctx: Any, failed: Any) -> bool:
    """Whether ``failed`` is this round's Main send, not a caption or helper call made in it."""
    context = getattr(failed, "physical_context", None)
    if context is not None:
        execution_id = str(ctx.accumulated_usage.get("execution_id") or "")
        return bool(execution_id) and context.round_id == f"{execution_id}:round:{ctx.round_idx}"
    try:
        from ouroboros.llm import LLMClient

        target = LLMClient()._resolve_remote_target(str(ctx.active_model or ""))
    except Exception:
        return False
    return str(getattr(failed, "model", "") or "") == str(target.get("usage_model") or target.get("resolved_model") or "")


def _round_image_binding(ctx: Any) -> Optional[Tuple[str, str, Optional[str]]]:
    """This round's own role and account as its next send takes them (``image_route_key``'s arguments), or None once that
    role's saved account belongs to another source or engine than this route: no retry can be this round's own."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import task_model_binding
    from ouroboros.model_wait import current_model_wait

    slot, waiter = ctx.tools._ctx, current_model_wait()
    try:
        return (ctx.active_model, *task_model_binding({"model_role": getattr(ctx, "model_role", ""),
            "task_metadata": getattr(slot, "task_metadata", {})},
            context_fit_plan=getattr(ctx, "context_fit_plan", None) or getattr(slot, "context_fit_plan", None),
            overrides=waiter.overrides if waiter else None, send_route=(ctx.active_model, ctx.active_use_local)))
    except ConnectionUnavailable:
        return None


def _without_refused_images(failed: Any, refused: frozenset) -> Callable[[Any], bool]:
    """Admit only the retry this refusal earned: no refused image in the physical candidate, the same
    model, route and account, round, and at most its reply allowance (a wait onto another route is not it)."""
    def predicate(request: Any) -> bool:
        sent = candidate_images(request)
        context, failed_context = request.physical_context, failed.physical_context
        same_round = (context is None and failed_context is None) or (
            context is not None and failed_context is not None
            and context.route_fp == failed_context.route_fp and context.round_id == failed_context.round_id)
        return bool(sent is not None and not sent & refused and same_round
                    and request.provider == failed.provider and request.model == failed.model
                    and request.max_completion_tokens <= failed.max_completion_tokens)  # the failed allowance caps it

    return predicate


def _disclose_refusal_retry(ctx: Any, facts: Mapping[str, Any], mode: str, outcome: str,
                            pending: Optional[Mapping[str, Mapping[str, Any]]], retry: Optional[Dict[str, Any]],
                            files: int = 0) -> None:
    """One typed row and one line for a retry that replaced images (``pending``; the last one ``files`` too) or, without
    them, attached ``files``."""
    from ouroboros import loop

    if pending is None:
        sign, replaced, counts = "📎", ["note"], {"refused_files": files}
        said, some, place = "refused a request with an attached file", "", "its place, and that file stays"
    else:
        sign, replaced = "🖼", sorted({str(item.get("projected") or "") for item in pending.values()} - {""})
        counts = {"request_images": facts["images"], "left_out_images": len(pending), "new_since_last_answer": facts["new"],
                  **({"refused_files": files} if files else {})}
        said = _unattributed_failure(facts) or f"refused a request with {_images(facts)}"
        new = {True: " (new since its last answer)", False: " (none new since its last answer)"}.get(facts["new"], "")
        some = "" if facts["images"] == 1 else f"{len(pending)} of them{new}"
        place = f"place of {some}, left" if some else "its place, and that image stays"
    loop._emit_checkpoint_event(ctx.event_queue, ctx.task_id, ctx.drive_logs, {
        "checkpoint_kind": "media_refusal_retry" if pending is None else "image_refusal_retry",
        "round": ctx.round_idx, "model": facts.get("model"),
        "image_mode": mode, "error_kind": facts.get("kind"), "status_code": facts.get("status"),
        "provider_code": facts.get("code"), "provider_message": str(facts.get("message") or "")[:_REFUSAL_WORDS_MAX],
        **counts, "outcome": outcome, "replaced_by": replaced, **({"retry_error": retry} if retry else {}),
    })
    emit = getattr(ctx, "emit_progress", None)
    if callable(emit) and outcome != "not_sent":
        head = f"{sign} {facts.get('model')} {said} ({_refusal_answer(facts)})"
        emit(f"{head}; this round was retried with {'a caption' if 'caption' in replaced else 'a note'} in {place} "
             f"out of this route's {_refused_requests(facts)} for the rest of the task." if outcome == "answered" else
             f"{head}; the retry without {some or 'it'} failed too ({(retry or {}).get('error_kind') or 'an error'}).")


def _note_answered_images(ctx: Any, capture: Any) -> None:
    """Note an answered Main request's images as passing on its route. An answer beside an original shows it for such
    requests and for the images alone, but replaces what is known of those only when it adds an image."""
    if not (seen := candidate_images(capture)) or not _round_capture(ctx, capture) or not (binding := _round_image_binding(ctx)):
        return
    route, media = image_route_key(*binding), _candidate_media(capture)
    known = ctx.accumulated_usage.setdefault(ANSWERED_IMAGES_KEY, {})
    if media and media[1]:
        known[route + _BESIDE_ORIGINAL] = sorted(seen)
        if seen <= set(known.get(route) or ()):
            return
    known[route] = sorted(seen)


def settle_round_images(ctx: Any, msg: Any, capture: Any) -> Optional[Tuple[Any, Any]]:
    """After a round's own send, with its capture: an answered request's images are noted as passing on its route; an
    unanswered one may earn the same-round retry, whose result this returns (``retry_refused_image_round``)."""
    if msg is None:
        return retry_refused_image_round(ctx, capture)
    _note_answered_images(ctx, capture)
    return None


def _dispatch_refusal_retry(ctx: Any, failed: Any, refused: frozenset) -> Tuple[Any, Any, str, Optional[Dict[str, Any]]]:
    """Re-measure the refused round's fit and dispatch the one semantic attempt ``_without_refused_images`` admits
    (request-wire recovery may still add physical attempts): ``(message, cost, outcome, retry facts)``, the outcome
    "answered", "failed" or "not_sent"."""
    from ouroboros import loop
    from ouroboros.loop_llm_call import REFUSED_CANDIDATE_KEY, RETRY_ATTEMPTS_SPENT_KEY, RETRY_WALL_EXHAUSTED_KEY
    from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed

    usage, keys = ctx.accumulated_usage, (*_ROUND_ERROR_KEYS, RETRY_WALL_EXHAUSTED_KEY, RETRY_ATTEMPTS_SPENT_KEY)
    first = {key: usage[key] for key in keys if key in usage}  # the first error, before the retry overwrites it
    try:
        fit = loop._measure_round_main_fit(ctx, automatic_pass_used=False)
        msg, cost = loop._dispatch_round_model(
            ctx, fit, attempt_cap=1, candidate_predicate=_without_refused_images(failed, refused),
            max_tokens=int(getattr(failed, "max_completion_tokens", 0) or 0) or None)
    except PhysicalAttemptPreconditionFailed:
        # A refused image was still there, or a wait moved the round to another route:
        # nothing left the host, so the first error stands as it was.
        for key in keys:
            usage.pop(key, None)
        usage.update(first)
        return None, None, "not_sent", None
    if msg is not None:
        return msg, cost, "answered", None
    if usage.get(REFUSED_CANDIDATE_KEY):
        # Main admission refused this candidate before sending. Keep its size
        # facts for the common recovery path, without claiming an executed retry.
        return None, None, "not_sent", {"error_kind": "context_overflow", "cause": "pre_send_admission"}
    capture = loop.last_physical_attempt_capture()
    own = capture is not None and getattr(capture, "attempt_id", None) != getattr(failed, "attempt_id", None)
    return None, cost, "failed", {
        "error_kind": str(usage.get("_last_llm_error_kind") or ""),
        "status_code": getattr(capture, "provider_status_code", None) if own else None,
        "provider_message": str(usage.get("_last_llm_provider_message") or "")[:_REFUSAL_WORDS_MAX]}


def _withhold_named(usage: dict, model: str, facts: Mapping[str, Any], *, every: bool = False) -> list:
    """Leave out the original this refusal names; when it names none here, or for ``every``, all it is about: a provider's
    speaks of those no earlier answer read. The file at fault keeps its own reason (``input_refusal_reason``)."""
    from ouroboros.tools.vision_media import input_refusal_reason, withhold_refused

    engine, named = bool(facts.get("model_input")), str(facts.get("refused_input") or "")
    who = f"the Claudexor engine of {model} did not take" if engine else f"the provider of {model} refused"
    why = f"{who} the request that carried it ({_refusal_answer(facts)})"
    said = input_refusal_reason(facts["code"]) if engine else "media_refused"
    left = withhold_refused(usage, why, carried=True, reason_code=said, sha256=named) if named else []
    if every or not left:
        left += withhold_refused(usage, why, carried=engine, reason_code="media_refused" if left else said)
    return left


def _retry_without_originals(ctx: Any, failed: Any, refusal: Mapping[str, Any],
                             held: "list | None" = None) -> Optional[Tuple[Any, Any, str, list]]:
    """The refused request once more, images as they were, without the attached originals no earlier answer read
    (``tools/vision_media.withhold_refused``): ``(message, cost, outcome, held for an image retry)``, or None when it carried none. An answer
    keeps them out for the rest of the task; any other end gives them back. A refusal of the inline originals
    themselves (``model_input_refusal``) leaves out the one it names, and when that request is refused too, by the
    engine or its provider (``held``: the first), or none is named, every one, an answered one's too."""
    from ouroboros import loop
    from ouroboros.tools.vision_media import release_withheld

    usage, again, outcome = ctx.accumulated_usage, None, ""
    next_images = False
    facts, named = {**refusal, "via": "main", "model": str(ctx.active_model or "")}, refusal.get("refused_input")
    left = _withhold_named(usage, facts["model"], facts, every=held is not None)
    if not left and facts["code"] != "remote_media_unconfirmed":  # the next projection leaves those pictures out itself
        return None
    held = [*(held or ()), *left]
    try:
        msg, cost, outcome, retry = _dispatch_refusal_retry(ctx, failed, frozenset())
        other = loop.last_physical_attempt_capture()
        if outcome == "failed" and named and len(held) == len(left) and _round_capture(ctx, other):
            again = model_input_refusal(usage, other) or round_refusal(
                usage, other, engine_status=usage.get("_last_llm_status_code"))
            if again and again.get("refused_images"):
                next_images, again = True, None
    finally:
        if outcome != "answered" and not (again or next_images):
            release_withheld(usage, held)
    _disclose_refusal_retry(ctx, facts, get_image_input_mode(), outcome, None, retry, files=len(held))
    if again:
        if last := _retry_without_originals(ctx, other, again, held):
            return last[0], float(cost or 0.0) + float(last[1] or 0.0), last[2], last[3]
        release_withheld(usage, held)
    return msg, cost, outcome, held if next_images else []


def _images_to_leave_out(usage: Mapping[str, Any], route: str, scope: str, status: Optional[int],
                         images: frozenset) -> Tuple[frozenset, Optional[bool]]:
    """The refused request's images not known to pass on this route, and whether one of them is new (None: nothing is
    known there). All of them instead: when each is known, when a 404 speaks for the route (no endpoint of it takes
    such a request any more), after a server error, which speaks of no image, and when a number of images it never
    answered since may be the reason, not the newest one, which the mind has just opened to see."""
    known = () if status == 404 or (status or 0) >= 500 else (usage.get(ANSWERED_IMAGES_KEY) or {}).get(route + scope) or ()
    refused = usage.get(REFUSED_IMAGES_KEY) or {}
    if known and any(item.get("new") and (item["status"] or 0) < 500 and len(known) < item["images"]
                     for key in {route, route + scope} for item in (refused.get(key) or {}).values()):
        known = ()  # an earlier refusal here had more images than this route has answered with since
    new = images.difference(known)
    return new or images, bool(new) if known else None


def retry_refused_image_round(ctx: Any, failed: Any) -> Optional[Tuple[Any, Any]]:
    """The same-round retry after the route refused a Main request that carried images or attached originals.

    ``ctx`` is the round's call context, ``failed`` the capture taken right after its
    dispatch. None when that is no such refusal (``round_refusal``) or the retry could
    not leave the host: the round then recovers exactly as before. Otherwise the retry's
    ``(message, cost)``. Originals no earlier answer read are left out first, in every
    image mode (``_retry_without_originals``), unless the engine named a picture. What is refused after that speaks about its
    images (``image_refusal``), and the image retry keeps any files the engine already named out. When it refuses that one too, before
    any provider read it, the round goes a last time without any file or picture.

    Images: Auto and Inline only, Caption and Off never send pixels. Left out are those not
    known to pass on this route, or all of them (``_images_to_leave_out``). What is left out
    is task memory, ephemeral while the retry runs: the projection replaces only it (Auto: a
    caption from a route that did not refuse it, else a marker; Inline: a marker) and quotes
    the provider. Success keeps the memory under the route's key (its own for images refused
    beside an original): the same model goes on, without a fallback route, a cooldown or any
    ``capability_evidence.json`` write. Failure keeps both errors and learns nothing; images
    refused again are only no longer known to pass.
    """
    usage = ctx.accumulated_usage
    refusal = model_input_refusal(usage, failed) or round_refusal(
        usage, failed, engine_status=usage.get("_last_llm_status_code"))
    if refusal is None or not _round_capture(ctx, failed) or _round_image_binding(ctx) is None:
        return None  # no such refusal, or not the account used by this round: its original refusal stands
    from ouroboros import loop
    from ouroboros.tools.vision_media import release_withheld

    spent, mode = None, get_image_input_mode()
    held_originals = []
    if without := None if refusal.get("refused_image") else _retry_without_originals(ctx, failed, refusal):
        msg, spent, outcome, held_originals = without
        again = loop.last_physical_attempt_capture()
        if outcome == "answered":
            _note_answered_images(ctx, again)  # it went with every image, only without the file
        if outcome != "failed" or getattr(again, "attempt_id", None) == failed.attempt_id or not _round_capture(ctx, again):
            return None if outcome == "not_sent" else (msg, spent)
        failed = again
    refusal = image_refusal(usage, failed, after_series=bool(without) and refusal["kind"] == "provider_transient"
                            ) if mode in ("auto", "inline") else None
    binding = _round_image_binding(ctx) if refusal is not None else None  # anew: a wait in the retry above can move the account
    if binding is None:
        release_withheld(usage, held_originals)
        return (None, spent) if without else None
    route, images = image_route_key(*binding), refusal.pop("digests")
    refusal.pop("refused_images", None)  # used to select digests, not part of the saved refusal facts
    scope = _BESIDE_ORIGINAL if refusal.get("beside_original") else ""
    left_out, new = _images_to_leave_out(usage, route, scope, refusal["status"], images)
    held, outcome = None, "failed"
    while outcome == "failed" and refusal is not None:
        facts = {**refusal, "via": "main", "model": str(ctx.active_model or ""), "images": len(images), "new": new}
        usage[_PENDING_REFUSALS_KEY], msg = {route + scope: {digest: dict(facts) for digest in left_out}}, None
        retry_more = False
        try:
            msg, cost, outcome, retry = _dispatch_refusal_retry(ctx, failed, left_out)
            refusal = model_input_refusal(usage, loop.last_physical_attempt_capture()) if held is None and outcome == "failed" else None
            retry_more = refusal is not None
        finally:
            pending = (usage.pop(_PENDING_REFUSALS_KEY, None) or {}).get(route + scope) or {}
            if held_originals and outcome != "answered" and not retry_more:
                release_withheld(usage, held_originals)
            if msg is None:
                release_withheld(usage, held or [])
        _disclose_refusal_retry(ctx, facts, mode, outcome, pending, retry, files=len(held or ()))
        spent = cost if spent is None else float(spent) + float(cost or 0.0)
        if outcome == "failed" and refusal:  # its engine refuses the inputs one by one: once more without any of them
            images = left_out = candidate_images(failed)
            new, held = None, _withhold_named(usage, facts["model"], refusal, every=True)
            refusal.pop("refused_images", None)
    if msg is not None:
        usage.setdefault(REFUSED_IMAGES_KEY, {}).setdefault(route + scope, {}).update(pending)
    elif outcome == "failed" and retry["status_code"] and (
            refused := image_refusal(usage, loop.last_physical_attempt_capture())):
        answered = usage.get(ANSWERED_IMAGES_KEY) or {}  # it refused images it had answered with: no longer known to pass
        answered.pop(route + _BESIDE_ORIGINAL, None)
        if not (scope and refused.get("beside_original")):  # two refusals beside an original say nothing of them alone
            answered.pop(route, None)
    return None if outcome == "not_sent" and held is None and not without else (msg, spent)
