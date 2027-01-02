"""The original bytes of one video, audio or PDF file for one ``vlm_query`` call (owner, 2026-12-10).

A ``file_path`` whose first bytes prove a video or audio file (``chat_uploads.detect_media``) or a PDF (``%PDF-``)
is sent unconverted as one Chat content part: ``video_url`` with a data URL, ``input_audio`` with base64 and its
format, or ``file`` with a PDF data URL. That part is the one canonical form: a wire with forms of its own maps it
(``openai_responses``, ``llm_anthropic``), and which wire takes which kind and format has one owner
(``vision_image_limits.wire_carries``). It rides the separate call an image takes (``LLMClient.vision_query`` in the
tracked child), never this conversation's own transcript, so no later round re-sends it and no history, fold or
checkpoint holds it. Anything else stays on the image path.

The route is the owner's choice, never walked to: the Vision route chosen during a wait, else the Vision model in
Settings if the work's local-only rules allow it. A name must match that choice; a wire without a form for the file names
its formats and refuses. The typed reply says which bytes went
where, so a conversation that never received the file does not answer as if it had seen it.

An ordinary web Send records its chosen attachment recipient on the accepted message, before a worker stages it.
Its transcript holds a path and digest, not bytes. Only a send to that exact route, with evidence that its model takes
the kind (``vision_routing.route_media_input``) and a wire with a form for it, can carry the original. Unknown
recipients or changed routes keep the text and file reference; opening, resuming or draining a turn cannot grant new
permission. Readable originals share one send budget, retaining carried bytes within the owner input's tool rounds.
After an outward answer and a new addressed input, the previous originals keep their references and delivery facts.
The logical Main request record keeps the reference in place of inline bytes (``media_record_view``).
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
from dataclasses import dataclass
from typing import Any, Tuple

from ouroboros.chat_uploads import ORIGINAL_SCAN_BYTES, original_media
from ouroboros.tools.vision_media_recipient import (
    media_consent_refusal, media_route_key, target_wire_without_media, wire_without_media,
)
from ouroboros.media_wire import (
    AUDIO_FORMATS, MEDIA_PART_TYPES, TOOL_IMAGE_TYPE as _TOOL_IMAGE_TYPE, TOOL_WIRE_PART_KEY, carries_original,
    is_bound_media as _is_bound_media, media_part, media_token_proxy, part_media, request_parts,
)

# The host's budget for one inline original (its base64 adds a third), not a provider's limit: a longer
# recording is cut to the fragment the question needs, and then that fragment, not the attachment, is sent.
MEDIA_MAX_BYTES = 20 * 1024 * 1024
_WHAT = {"video": "video", "audio": "audio", "file": "PDF document"}


# The host-only key of a transcript's reference to an attached original (stripped from every wire copy).
MEDIA_REF_KEY = "_media_original"
# The task metadata's record of the route an attachment's owner input was admitted on.
ADMITTED_ROUTE_KEY = "_attachment_route"
_WIRE_RECIPIENT = "_media_send_recipient"
_ANY_RECIPIENT = "any"  # a picture's, in place of a destination: it goes with whichever send carries it
# ``accumulated_usage``: the last Main copy's representation of each attached original (``_occurrence``), what
# answered requests carried, and what a refusal withheld; the conversation's stable decisions.
_PROJECTED_KEY, _SEEN_KEY, _WITHHELD_KEY = "_media_projection", "_media_seen", "_media_withheld"
_OWNER_INPUT_KEY = "_media_answer_input"
MEDIA_FIT_STEP = "media_withheld"  # Main's size recovery step that withholds them (``loop_model_call``)
# The resolved target of a send that holds a ``vlm_query`` original: host-only, never on the wire.
REQUIRED_TARGET_KEY = "_media_original_required"
# The resolved target of a send that carries an original's bytes inline: host-only, read by its transport, which then
# builds a client that refuses redirects or sends nothing (``llm_routing._remote_http_client``).
INLINE_ORIGINAL_TARGET_KEY = "_media_original_inline"
# A prepared part and its Main projection share a host-only representation through normalization. The resolved
# target carries it alongside the wire copy, which contains neither the representation nor the recipient key.
_REP, _REPS_TARGET_KEY = "_media_rep", "_media_reps"
# Host-only too: the rows of an original an answered request read that this send noted only at dispatch, for its
# physical attempt (``llm_attempt._attempt_request``), and what a native route retired unsent gives back.
DEPARTED_TARGET_KEY, _OMITTED_KEY = "_media_departed_rows", "_media_omitted"
# A ``vlm_query`` original is pinned to the route the owner chose for that one call: another destination raises
# before dispatch instead of being replaced by a note, since that call has nothing else to send.
_WIRE_REQUIRED = "_media_send_required"
_HOST_PART_KEYS = (_WIRE_RECIPIENT, _WIRE_REQUIRED, _REP)


class _MediaRepresentation(dict):
    """One prepared attachment's disposition, shared by copies of that send, not by other preparations."""

    engine_proof: tuple | None = None  # transient metadata, never a key in logical or physical records
    occurrence: str = ""
    sha256: str = ""  # of its file, which the engine's refusal of one block is matched to
    account: str = ""  # the pinned account's fingerprint its answer read it on (``_SEEN_KEY``), then this send's own
    source_occurrence: str = ""  # original Send's identity, shared by its non-picture reads and cuts

    def __deepcopy__(self, memo):
        return self


@dataclass(frozen=True)
class MediaOriginal:
    """One admitted original and the content part that carries it."""

    path: pathlib.Path
    mime: str
    kind: str  # video | audio | file (a PDF)
    size: int
    sha256: str
    part: dict

    def prompt(self, question: str) -> str:
        return (f"{question}\n\nIf the attached {_WHAT[self.kind]} did not reach you, or you cannot perceive what "
                "this asks about, say so plainly instead of answering from the question alone.")

    def reply(self, text: str, model: str, basis: str) -> str:
        """``model``: the one the dispatch receipt names; "" when no receipt came back, which names none."""
        where = f"to {model}, {basis}" if model else "on the chosen Vision route; no receipt names the model that took it"
        return (f"[vlm_query sent the original {self.mime} file {self.path.name} ({self.size} bytes, sha256 "
                f"{self.sha256}) unchanged {where}. This conversation received only the reply below, "
                f"not the file.]\n\n{text or '(no response from the model)'}")


def media_kind(head: bytes, name: str) -> Tuple[str, str]:
    """``(mime, kind)`` of a video, audio or PDF original a request can carry, by its first bytes (``head`` up to
    ``chat_uploads.ORIGINAL_SCAN_BYTES``, where a WebM's tracks are read); ``("", "")`` otherwise."""
    mime, kind, container = original_media(head, name)
    return ("", "") if container or not kind else (mime, kind)


def load_media_original(ctx: Any, file_path: str, route: Any = None) -> Tuple["MediaOriginal | None", str]:
    """``(original, "")`` for an admitted video, audio or PDF file, ``(None, refusal)`` for one this host does not
    send, ``(None, "")`` for anything else: the image path reads and judges that one itself, refusals included.
    ``route(kind, mime)`` names why no chosen route takes it ("" when one does), asked before the bytes are read."""
    from ouroboros.tools.media import _resolve_local_file
    from ouroboros.tools.vision import _refuse

    fp, _refusal = _resolve_local_file(ctx, file_path, max_bytes=sys.maxsize)
    if fp is None:
        return None, ""
    try:
        with fp.open("rb") as handle:
            mime, kind = media_kind(handle.read(ORIGINAL_SCAN_BYTES), fp.name)
            if not kind:
                return None, ""
            raw, too_large = b"", fp.stat().st_size > MEDIA_MAX_BYTES
            if not too_large and not (kind == "audio" and mime not in AUDIO_FORMATS):
                if route is not None and (why := route(kind, mime)):
                    return None, no_media_route(ctx, kind, why)
                handle.seek(0)
                raw = handle.read(MEDIA_MAX_BYTES + 1)
                too_large = len(raw) > MEDIA_MAX_BYTES
    except OSError as exc:
        return None, _refuse(ctx, f"⚠️ Failed to read {fp.name}: {exc}")
    if too_large:
        return None, _refuse(ctx, (
            f"⚠️ VLM_MEDIA_TOO_LARGE: nothing was sent. {fp.name} is over {MEDIA_MAX_BYTES} bytes, the most of an "
            f"original one request carries (this host's budget, not a provider's). {_cut_advice(kind)} and ask about "
            "that file: its bytes, not the whole attachment's, are then what is sent."), code="VLM_ERROR")
    if kind == "audio" and mime not in AUDIO_FORMATS:
        return None, _refuse(ctx, f"⚠️ VLM_ERROR: no audio input format is known for {mime}.", code="VLM_ERROR")
    return MediaOriginal(fp, mime, kind, len(raw), hashlib.sha256(raw).hexdigest(),
                         media_part(raw, mime, kind, fp.name)), ""


# The local cut a question can still read when no request carries the original: ``view_media`` gives it to this model.
_LOCAL_CUT = {"video": "extract_video_frames cuts its frames, sound (WAV) or a short clip",
              "file": "extract_pdf_text cuts the pages it needs (pictures or a smaller PDF)"}


def _cut_advice(kind: str) -> str:
    """How to make the smaller file a question needs: pages of a document, an excerpt of a recording."""
    if kind == "file":
        return ("Write the pages the question needs to a smaller PDF (a page range, e.g. pypdf through run_command, "
                "into artifact_store)")
    return f"Cut the excerpt of the {_WHAT[kind]} the question needs (ffmpeg through run_command, into artifact_store)"


def media_route(ctx: Any, requested_model: str = "", *, kind: str = "", mime: str = "") -> Tuple[str, str, str]:
    """``(model, basis, refusal)``: the analyzer the owner chose and how, else ``refusal`` naming why none.

    The owner's Vision choice on this work's wait card takes precedence. Otherwise the shared slot is subject to
    ``route_rules.keeps_local``. A named model must match the choice; there is no fallback. Reject a wire without
    a form for the kind and MIME, or a server engine without Vision media consent, before reading the full bytes.
    Claudexor proves the remaining input constraints before upload (``bind_projected_originals``)."""
    from ouroboros.model_wait import current_model_wait
    from ouroboros.route_choice import model_role_slot_override
    from ouroboros.route_rules import keeps_local
    from ouroboros.vision_image_limits import own_lane_without_media
    from ouroboros.vision_routing import local_lane_label

    wait = current_model_wait()
    override = wait.overrides.get("vision") if wait is not None else None
    requested = str(requested_model or "").strip()
    if override:
        candidate = (str(override.get("model") or ""), bool(override.get("use_local")))
        basis = "the vision route the owner chose while this call waited"
    else:
        candidate, basis = model_role_slot_override({"model_role": "vision"}), "the Vision model chosen in Settings"
    model, use_local = candidate or ("", False)
    if not (model := model.strip()):
        return "", "", "no Vision model is chosen in Settings"
    if requested and requested != model:
        return "", "", f"{requested} is named for this call, but the owner chose {model} ({basis})"
    if not override and keeps_local(ctx, model, use_local):
        return "", "", "this work's routing rules keep it on this computer"
    if lane := own_lane_without_media(model, use_local):
        return "", "", (f"{local_lane_label(model, use_local)}, {basis}, runs on our {lane} lane, which does not "
                        "carry a video, audio or PDF original")
    if not use_local and (wire := target_wire_without_media(model, kind, mime, read=True)):
        return "", "", (f"{model}, {basis}, goes out on the {wire} wire, and Ouroboros's adapter for "
                        f"it has no form for this original{_takes(wire)}")
    if not use_local and (why := media_consent_refusal(model, "vision")):
        return "", "", f"{model}, {basis}: {why}"
    return model, basis, ""


def _takes(wire: str) -> str:
    """What ``wire`` does take, as the tail of a refusal: a recording re-encoded to one of these formats can go."""
    from ouroboros.vision_image_limits import wire_formats

    return f" (it takes {formats})" if (formats := wire_formats(wire)) else ""


def no_media_route(ctx: Any, original: Any, why: str) -> str:
    from ouroboros.tools.vision import _refuse

    return _refuse(ctx, (
        f"⚠️ VLM_NO_MEDIA_ROUTE: nothing was sent: {why}. Ask the owner to choose a Vision model that accepts this "
        f"{_WHAT[getattr(original, 'kind', original)]} and is allowed for this work. "
        "Locally, frames, a transcript or a text layer can still be read (extract_video_frames, "
        "extract_pdf_text)."), code="VLM_ERROR")


# --- The conversation's own Send ------------------------------------------------------------------------------------

# A reference's ``unsent``: why no request carries that original. Its text passes as attached
# (``project_media_originals``); its path, route, size and digest still name it to a local excerpt of it.
UNSENT_OVER_BUDGET, UNSENT_CONTAINER = "over_budget", "unsupported_container"


def attachment_reference(path: pathlib.Path, label: str, recorded_sha256: str = "",
                         admitted: Any = None, recorded_size: Any = None) -> "dict | None":
    """The transcript block for a staged attachment whose first bytes prove a video, audio or PDF original, else
    None. It holds the path, size and digest under ``MEDIA_REF_KEY``, never the bytes. A digest the staging measured
    for this size is taken as is (no second full read); dispatch verifies the bytes against it (``_read_original``).
    One no request carries (over the budget, or an AVI or Matroska container) keeps its text and a reference marked
    ``unsent`` only with a digest known without reading a giant again: the staging's for this size, or one read
    within the budget. Without one it is the text alone: nothing then names it to a local excerpt."""
    with path.open("rb") as handle:
        mime, kind, container = original_media(handle.read(ORIGINAL_SCAN_BYTES), path.name)
        if not kind:
            return None
        unsent = UNSENT_CONTAINER if container else ""
        size = path.stat().st_size
        unsent = unsent or (UNSENT_OVER_BUDGET if size > MEDIA_MAX_BYTES else "")
        if recorded_sha256 and recorded_size == size:
            sha256 = recorded_sha256
        elif size <= MEDIA_MAX_BYTES:
            handle.seek(0)
            sha256 = hashlib.sha256(handle.read(MEDIA_MAX_BYTES + 1)).hexdigest()
        else:
            sha256 = ""
    if recorded_sha256 and sha256 and recorded_sha256 != sha256:
        raise ValueError("staged original no longer matches its captured identity")
    ref = {"path": str(path), "name": label, "mime": mime, "kind": kind, "size": size, "sha256": sha256,
           "route": admitted, **({"unsent": unsent} if unsent else {})}
    if not unsent:
        return {"type": "text", "text": f"[{_WHAT[kind]}: {label}; {mime}, {size} bytes, sha256 {sha256}; original: {path}]",
                MEDIA_REF_KEY: ref}
    why = (f"Over the {MEDIA_MAX_BYTES} bytes of originals one request carries, so no request carries it whole."
           if unsent == UNSENT_OVER_BUDGET else f"No request carries a {mime} original, so none carries this one.")
    text = (f"[{_WHAT[kind]}: {label}; {mime}, {size} bytes; original: {path}] {why} {_LOCAL_CUT.get(kind) or _cut_advice(kind)}"
            "; view_media gives the cut to this model where its route takes it. vlm_query treats frames and pages "
            "rendered as images like photos; for video, audio or PDF it uses the owner's chosen Vision model.")
    return {"type": "text", "text": text, **({MEDIA_REF_KEY: ref} if sha256 else {})}


def _read_original(ref: dict) -> bytes:
    with pathlib.Path(str(ref["path"])).open("rb") as handle:
        raw = handle.read(MEDIA_MAX_BYTES + 1)
    if len(raw) != ref.get("size") or hashlib.sha256(raw).hexdigest() != ref.get("sha256"):
        raise ValueError("the original changed since it was attached")
    return raw


def note_tool_image_projection(part: dict, *, image_digest: str = "", omitted: str = "",
                               reason_code: str = "no_media_form") -> None:
    """Update the send-local record for a routed tool picture; keep its file/cut provenance. Text in its place decides
    nothing for later sends (``_form``), as for any attached picture."""
    rep = part.get(_REP)
    if not isinstance(rep, _MediaRepresentation):
        return
    if omitted:
        _as_note(rep, omitted, True, reason_code=reason_code)
        rep.pop("image_digest", None)
        rep["aside"] = True
    else:
        rep.update(image_digest=image_digest, tokens=media_token_proxy(part))
        if form := part.get("_image_form"):
            rep["image_form"] = form


def _withheld_reason(ref: dict, model: str, role: str = "main") -> str:
    """Why this route does not take this original, or "" when its evidence says the model does. A Claudexor engine's
    own declarations are read at dispatch (``bind_projected_originals``); here only its media consent."""
    from ouroboros.provider_models import provider_for_model
    from ouroboros.vision_routing import route_media_input

    kind = str(ref.get("kind") or "")
    if provider_for_model(model, use_local=False) == "claudexor":
        return media_consent_refusal(model, role)
    fact = route_media_input(model, kind)
    if fact.verdict is True:
        return ""
    if fact.verdict is False:
        return f"{fact.source}, observed {fact.observed_at[:10]} UTC, lists no {kind} input for {model}"
    return f"no fresh model catalog of this route says {model} accepts {kind} input" + (
        f"; {fact.source}" if fact.source else "")


def quoted_content(entry: dict, payload: dict, drive_root: Any, task_id: str, *, attachment_facts=None) -> Any:
    """A relayed row's content for ``task_id``: only the addressed work's own Reply (``work_reply``) carries its
    original's recipient (``addressed_media_route``); a copy any other reader hears has none."""
    from ouroboros.context import build_incoming_user_content

    route = entry.get(ADMITTED_ROUTE_KEY) if entry.get("work_reply") else None
    if isinstance(route, dict) and route.get("task_id") == task_id:
        payload = {**payload, ADMITTED_ROUTE_KEY: route}
    return build_incoming_user_content(payload, drive_root, task_id, attachment_facts=attachment_facts)


def _references(messages: list) -> list:
    return [(mi, bi) for mi, row in enumerate(messages) if isinstance(row, dict)
            and isinstance(row.get("content"), list) for bi, block in enumerate(row["content"])
            if isinstance(block, dict) and isinstance(block.get(MEDIA_REF_KEY), dict)]


def _off_route(pin: dict, model: str, send_key) -> str:
    """Why this send is not the route ``pin`` names, or "" when it is; ``send_key`` reads this send's key."""
    if not pin.get("key"):
        return pin.get("none") or "no route was confirmed for it when it was attached, and an original goes to no other"
    if send_key() == pin["key"]:
        return ""
    return (f"the route selected when this omission was decided was {model}, "
            f"not the route it was attached for ({pin.get('model')}); a fallback, a switch, a later Settings "
            "choice or another connection gets it only when the owner attaches it there")


def _occurrence(ref: dict) -> str:
    """One attachment, not its bytes: the same file attached again (staged anew, or for another recipient) is
    decided afresh."""
    parts = [ref.get("sha256"), ref.get("path"), ref.get("route")]
    return hashlib.sha256(json.dumps(parts, sort_keys=True,
                                     default=str).encode()).hexdigest()[:32]


def _part_occurrence(ref: dict, row: dict) -> str:
    """The attachment's own occurrence, or an explicit read's (``tool_source``): the call that made it, by its host
    invocation since a provider may reuse its call ids. A fresh read inherits no omission and no answer, neither the
    attachment's nor another read's."""
    occ = _occurrence(ref)
    if source := ref.get("tool_source"):
        from ouroboros.tool_result_record import result_invocation_id

        call = result_invocation_id(row) or row.get("tool_call_id")
        return hashlib.sha256(json.dumps([occ, call, source], sort_keys=True,
                                         default=str).encode()).hexdigest()[:32]
    return occ


def _owner_input(messages: list) -> str:
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY, OWNER_INPUT_STAMP_KEY, OWNER_WORDS_KIND

    for row in reversed(messages):
        if not isinstance(row, dict) or row.get("role") != "user":
            continue
        stamp = row.get(OWNER_INPUT_STAMP_KEY)
        if isinstance(stamp, list) and len(stamp) == 2:
            if stamp[1] is True:
                return str(stamp[0])
        elif row.get(HOST_CONTEXT_KIND_KEY) == OWNER_WORDS_KIND and (digest := row.get(HOST_TEXT_SHA_KEY)):
            return str(digest)
    return ""


def mark_media_answered(usage: dict, *, occurrences=None) -> None:
    """Called after an outward owner answer, not for ordinary tool-round replies or failed delivery."""
    owner_input = usage.get(_OWNER_INPUT_KEY, "")
    for occ, item in (usage.get(_SEEN_KEY) or {}).items():
        if ("bytes" in item or "source" in item) and (occurrences is None or occ in occurrences):
            item.setdefault("answered_input", owner_input)


def _note_fact(why: str, reason_code: str) -> dict:
    return {"note": why, "reason_code": reason_code}


def _held_fact(value: Any) -> dict:
    # Existing checkpoints retain prose. Do not turn an old note into a newly eligible file.
    return value if isinstance(value, dict) else _note_fact(str(value), "media_refused") if value else {}


def input_refusal_reason(code: str) -> str:
    """The record's reason for an engine refusal's ``reason``; "" (no typed refusal) is a preparation failure."""
    return {"": "preparation_failed", "engine_undeclared": "no_media_form", "source_undeclared": "no_media_form",
            "role_unsupported": "no_media_form", "model_unproven": "preparation_failed",
            "encoding_invalid": "encoding_unsupported", "limit_exceeded": "request_too_large",
            "account_unwitnessed": "recipient_changed", "account_changed": "recipient_changed",
            "engine_changed": "recipient_changed", "remote_media_unconfirmed": "remote_media_unconfirmed"}.get(code, "media_refused")


def _inline_selection(model: str, role: str, account: Any) -> tuple:
    """One read-only observation for selection and binding; the uploader rechecks the final account and limits."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.llm_claudexor import observe_inline_inputs
    from ouroboros.llm_claudexor_inputs import choose_inline_reference, input_route

    route = input_route(model, model_role=role, model_account_override=account)
    try:
        observed = observe_inline_inputs(route, role=role)
    except ClaudexorUnavailable as error:
        return None, None, _note_fact(
            getattr(error, "detail", "") or f"the Claudexor engine of {model} could not say what it takes ({error.code})",
            input_refusal_reason(getattr(error, "reason", "")))
    return (route, observed), choose_inline_reference(route, observed), {}


def _projection_refusal(ref, model, lane, role, send_key, prior, owner_input) -> dict:
    if owner_input and "answered_input" in prior and prior["answered_input"] != owner_input:
        return _note_fact("its earlier owner question was answered", "earlier_delivery")
    if ref["kind"] == "image":
        return {}  # as any attached picture: the image mode, evidence and refusals decide (``vision_routing``)
    pin = ref["route"] if isinstance(ref.get("route"), dict) else {}
    why = _off_route(pin, model, send_key)
    changed = why and pin.get("key")
    if not (lane or changed) and (wire := target_wire_without_media(model, ref["kind"], ref["mime"])):
        return _note_fact(_no_form(wire), "no_media_form")
    if why:
        return _note_fact(why, "recipient_changed" if changed else "no_media_form" if lane else "recipient_missing")
    if prior.get("bytes") != send_key() and (why := _withheld_reason(ref, model, role)):
        return _note_fact(why, "remote_media_unconfirmed" if send_key().startswith("claudexor|") else "no_media_form")
    return {}


def _omission(why: str, carried: bool, historical: bool = False) -> str:
    if carried:
        return ("[this original was carried in an earlier request of this conversation, so replies above may "
                f"have read it; this request no longer carries it: {why}.]")
    past = " Earlier delivery is not established." if historical else ""
    return f"[original omitted from this request: {why}.{past}]"


def project_media_originals(messages: list, model: str, use_local: Any = None, usage: "dict | None" = None, *,
                            role: str = "main", account: Any = None) -> list:
    """One send copy's attached originals: the bytes for the accepted route when it takes them, else a note.
    The canonical transcript never changes. ``usage`` keeps room for previously carried originals in the current
    owner exchange, then a note across the next addressed input (``mark_media_answered``). An answered omission
    stays a note, an "aside" one apart (``_form``). Claudexor eligibility is read before bytes, then re-proven before
    upload. ``role``/``account``: the send's (its account policy keys a Claudexor recipient, ``media_route_key``)."""
    from ouroboros.llm_attempt import require_physical_dispatch_window
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.store import StoreBusy
    from ouroboros.tools.view_media import expand_tool_media, source_account
    from ouroboros.transport_custody import ProviderNotDispatched

    messages = expand_tool_media(messages)
    positions = _references(messages)
    if not positions:
        usage is not None and usage.pop(_PROJECTED_KEY, None)
        return messages
    from ouroboros.vision_image_limits import own_lane_without_media
    lane, room, replaced, keys = own_lane_without_media(model, use_local), MEDIA_MAX_BYTES, {}, []
    seen, withheld = ((usage or {}).get(_SEEN_KEY) or {}), ((usage or {}).get(_WITHHELD_KEY) or {})
    source_accounts = {item["source_occurrence"]: item["account"] for item in seen.values()
                       if item.get("source_occurrence") and item.get("account")}
    projected, engine, kept = {}, None, False
    owner_input = _owner_input(messages)
    last_answer = max((i for i, row in enumerate(messages) if isinstance(row, dict) and row.get("role") == "assistant"), default=-1)

    def send_key() -> str:  # read once, only for a reference pinned to a route; our own lane's name is nobody's key
        keys or keys.append(lane or media_route_key(model, role=role, account=account))
        return keys[0]

    occurrences = {}
    for mi, bi in positions:
        row = messages[mi]
        occurrences.setdefault(_part_occurrence(row["content"][bi][MEDIA_REF_KEY], row), (mi, bi))
    # Keep carried originals first, then newer rows. The latest attachment wins a tie in the
    # owner's input; a tool result instead follows the caller's requested order of paths.
    def priority(item):
        occ, (mi, bi) = item
        return "bytes" not in (seen.get(occ) or {}), -mi, bi if messages[mi].get("role") == "tool" else -bi

    order = sorted(occurrences.items(), key=priority)
    for occ, (mi, bi) in order:
        row = messages[mi]
        block = row["content"][bi]
        ref, base = block[MEDIA_REF_KEY], {key: value for key, value in block.items() if key != MEDIA_REF_KEY}
        prior = seen.get(occ) or {}
        was = bool(prior.get("bytes") or prior.get("carried"))
        historical = bool(prior.get("historical") or mi < last_answer and not prior)
        rep = projected[occ] = _MediaRepresentation(row=mi, kind=ref["kind"], carried=was, historical=historical)
        rep.occurrence, rep.sha256, rep.account = occ, ref["sha256"], str(prior.get("account") or "")
        if source := ref.get("tool_source"):
            rep["tool_source"] = source
        if ref["kind"] != "image" and str((ref.get("route") or {}).get("key") or "").startswith("claudexor|"):
            rep.source_occurrence, account_read = source_account(ref, seen, source_accounts)
            rep.account = rep.account or account_read
        if ref.get("unsent"):  # no request carries it (``attachment_reference``): its text as attached, no read
            reason = "over_request_limit" if ref["unsent"] == UNSENT_OVER_BUDGET else "no_media_form"
            rep.update(_note_fact(base["text"], reason), historical=False)
            replaced[(mi, bi)] = [base]
            continue
        try:  # an unreadable route state withholds the original, never the send or its images
            note = (_held_fact(withheld.get(occ)) or (prior if prior.get("note") else {})
                    or _projection_refusal(ref, model, lane, role, send_key, prior, owner_input))
        except Exception as exc:
            note = _note_fact(f"its route could not be read ({type(exc).__name__})", "preparation_failed")
        inline = not note and ref["kind"] != "image" and send_key().startswith("claudexor|")
        if inline:
            try:
                if engine is None:
                    engine = _inline_selection(model, role, account)
                proof, check, note = engine
                if check is not None and (refusal := check(row["role"], ref["kind"], ref["mime"], ref["size"]))[0]:
                    note = _note_fact(refusal[1], input_refusal_reason(refusal[0]))
            except (ModelWaitInterrupted, ProviderNotDispatched, StoreBusy):  # the send ends, never without its file
                raise
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                note = _note_fact(f"its input declaration could not be read ({type(exc).__name__})", "preparation_failed")
                engine = None, None, note
        if not note and int(ref.get("size") or 0) > room:
            note = _note_fact(f"{'originals this conversation already carries and ' if kept else ''}newer originals already "
                              f"fill the {MEDIA_MAX_BYTES} bytes one request carries", "over_request_limit")
        if not note:
            require_physical_dispatch_window()  # outside the file-error handler: a control ends the whole send
            try:
                raw = _read_original(ref)
                part = media_part(raw, ref["mime"], ref["kind"], str(ref.get("name") or "attachment"))
            except (OSError, ValueError) as exc:
                note = _note_fact(f"its original could not be read as attached ({exc})", "unreadable")
        if note:
            rep.update(_note_fact(note["note"], note.get("reason_code", "")))
            local = f" Locally, {_LOCAL_CUT[ref['kind']]} for view_media." if ref.get("kind") in _LOCAL_CUT else ""
            advice = (" Review which media this request carries before answering." if source else
                      f"{local} vlm_query file_path={ref['path']} asks the Vision model the owner chose, "
                      "if allowed for this work, and names it in its reply; only the owner can choose where it goes.")
            replaced[(mi, bi)] = [{**base, "text": (
                f"{block.get('text', '')} {_omission(rep['note'], was, historical)} Answer about it only from what "
                f"{'this conversation has read' if was or prior.get('source') else 'this request carries'}." + advice)}]
            continue
        room, kept = room - len(raw), kept or was
        if inline:
            check(row["role"], ref["kind"], ref["mime"], len(raw), reserve=True)
            rep.engine_proof = proof
        part[_WIRE_RECIPIENT] = _ANY_RECIPIENT if ref["kind"] == "image" else send_key()
        part[_REP] = rep
        if ref["kind"] == "image":  # the keys of any attached picture: whose bytes these are and how they were prepared
            part.update(_admitted_path=ref["path"], _source_sha256=ref["sha256"],
                        _attachment_image=part.get("_image_form") or "original")
        rep.update(bytes=part[_WIRE_RECIPIENT], tokens=media_token_proxy(part))
        note = part.pop("_image_note", "")
        replaced[(mi, bi)] = [base, *([{"type": "text", "text": note}] if note else []), part]
    out = list(messages)
    for mi in {mi for mi, _bi in positions}:
        content = []
        for bi, block in enumerate(messages[mi]["content"]):
            if (mi, bi) in replaced:
                content.extend(replaced[(mi, bi)])
            elif isinstance(block, dict) and MEDIA_REF_KEY in block:
                content.append({key: value for key, value in block.items() if key != MEDIA_REF_KEY})
            else:
                content.append(block)
        out[mi] = {**messages[mi], "content": content}
    require_physical_dispatch_window()  # also before publishing the last original's projection for this send
    if usage is not None:  # what this copy carries, for its answer (``settle_media_seen``) or its size refusal
        usage[_PROJECTED_KEY] = {"model": model, "parts": projected, "owner_input": owner_input}
    return out


def withhold_for_fit(usage: dict, refused: Any) -> bool:
    """A Main request refused for size whose inline originals explain the overflow: withhold them (newest unread
    first, as many as the excess needs) from this conversation's later requests, so the same question goes with a
    note naming why instead of the turn stopping before dispatch. ``refused``: the pre-send refusal's facts
    (``llm_attempt.main_context_fit_refusal``), or None for a provider's size refusal, which names no excess. False
    when the copy carried no original, or the excess is larger than all their estimated allowance."""
    projection = usage.get(_PROJECTED_KEY) or {}
    withheld = usage.get(_WITHHELD_KEY) or {}
    parts = [(occ, rep) for occ, rep in (projection.get("parts") or {}).items() if "bytes" in rep and occ not in withheld]
    if not parts:
        return False
    facts = refused if isinstance(refused, dict) else {}
    free = facts.get("free_tokens")
    excess = -int(free) if isinstance(free, (int, float)) and free < 0 else None
    density = float((facts.get("physical_context") or {}).get("measurement_density") or 1.0)
    if excess is not None and excess > sum(int(rep.get("tokens") or 0) for _sha, rep in parts) * density:
        return False  # the request would not fit without them either: the ordinary passes own it
    model, owed, out = str(projection.get("model") or "the model"), excess, usage.setdefault(_WITHHELD_KEY, {})
    for occ, rep in sorted(parts, key=lambda item: bool(item[1].get("carried"))):
        if owed is not None and owed <= 0:
            break
        share = math.ceil(int(rep.get("tokens") or 0) * density)
        out[occ] = _note_fact(f"with it the request would exceed the context window of {model} by about {excess:,} tokens "
                              f"(its estimated share is about {share:,})" if excess is not None else
                              f"the provider of {model} refused the request that carried it as too large",
                              "request_too_large")
        owed = None if owed is None else owed - share
    return True


def withhold_refused(usage: dict, why: str, *, carried: bool = False, reason_code: str = "media_refused",
                     sha256: str = "") -> list:
    """After a completed refusal of a Main request (``vision_routing.retry_refused_image_round``): the inline originals
    it carried that no earlier answer read (``carried``: those too; ``sha256``: the file of these bytes alone) leave
    this conversation's later requests, each noted with ``why``. Returns which; ``release_withheld`` gives them back
    when the round was not answered without them. A picture's refusal is ``vision_routing``'s."""
    held = usage.get(_WITHHELD_KEY) or {}
    refused = [occ for occ, rep in ((usage.get(_PROJECTED_KEY) or {}).get("parts") or {}).items()
               if "bytes" in rep and occ not in held and rep.get("kind") != "image" and (carried or not rep.get("carried"))
               and sha256 in ("", getattr(rep, "sha256", ""))]
    if refused:
        usage[_WITHHELD_KEY] = {**held, **dict.fromkeys(refused, _note_fact(why, reason_code))}
    return refused


def release_withheld(usage: dict, occurrences: list) -> None:
    held = {occ: why for occ, why in (usage.pop(_WITHHELD_KEY, None) or {}).items() if occ not in occurrences}
    if held:
        usage[_WITHHELD_KEY] = held


def quarantine_unknown_tool_media(usage: dict) -> None:
    """Do not include the file again when a send that may have carried it lost its outcome."""
    parts = (usage.get(_PROJECTED_KEY) or {}).get("parts") or {}
    for occurrence, part in parts.items():
        if "bytes" in part and part.get("tool_source"):
            seen = usage.setdefault(_SEEN_KEY, {})
            prior = seen.get(occurrence) or {}
            seen[occurrence] = {**prior, **_note_fact("the previous send's delivery is unknown, so the tool file is not sent again", ""),
                                "carried": bool(prior.get("bytes") or prior.get("carried"))}


def _form(item: dict) -> str:
    """How a projected or settled original went: as "bytes"; as a "note", which decides; or "aside", text in a picture's
    place that decides nothing (``vision_routing``)."""
    return "aside" if item.get("aside") else "bytes" if item.get("bytes") else "note"


def settle_media_seen(usage: dict, slot: Any, messages: list) -> None:
    """At an answered Main request: what it carried for each original becomes the conversation's decision. One that an
    earlier answer read in another form (``_form``) is a real change of sent history: its row is declared changed
    (``transcript_prefix.declare_row_changed``), so the break is counted and measured, no append. A cut that Vision
    described keeps its ``source`` and no bytes: its answer retires it, and no copy claims that Main received it."""
    projection = usage.pop(_PROJECTED_KEY, None) if isinstance(usage, dict) else None
    if not isinstance(projection, dict):
        return
    usage[_OWNER_INPUT_KEY] = projection.get("owner_input", "")
    seen, rows = usage.setdefault(_SEEN_KEY, {}), None
    for occ, rep in (projection.get("parts") or {}).items():
        prior, described = seen.get(occ) or {}, rep.get("reason_code") == "caption"  # a cut's words from Vision
        if prior and (_form(prior) == "note" or _form(prior) == _form(rep) and ("source" in prior or not described)):
            continue  # decided: bytes stay bytes, a note stays a note
        if prior and _form(prior) != _form(rep):
            from ouroboros.transcript_prefix import declare_row_changed
            from ouroboros.tools.view_media import expand_tool_media

            if rows is None:
                expanded = expand_tool_media(messages)
                rows = {_part_occurrence(expanded[mi]["content"][bi][MEDIA_REF_KEY], expanded[mi]): mi
                        for mi, bi in reversed(_references(expanded))}
            if occ in rows:
                declare_row_changed(slot, messages, rows[occ], "media_original")
        kept = {key: value for key, value in prior.items() if key != "aside"}
        seen[occ] = {**kept, "aside": True} if rep.get("aside") else {
            **kept, "bytes": rep["bytes"], **({"account": rep.account} if getattr(rep, "account", "") else {})} if "bytes" in rep else {
            **_note_fact(rep["note"], rep.get("reason_code", "")),
            **{key: kept[key] for key in ("source", "account", "source_occurrence") if key in kept},
            **{key: True for key in ("carried", "historical") if rep.get(key)}}
        if "bytes" in rep and getattr(rep, "source_occurrence", "") and getattr(rep, "account", ""):
            seen[occ]["source_occurrence"] = rep.source_occurrence
        if ("bytes" in rep or described) and (source := rep.get("tool_source")):  # the file's answer retires its reads
            seen[occ]["source"] = {key: source.get(key) for key in ("source_path", "source_sha256")}


def restore_media_seen(usage: dict, saved: dict) -> None:
    """A verified checkpoint with a new work ID keeps answered attachment facts, not spend or a planned send."""
    if seen := saved.get(_SEEN_KEY):
        usage[_SEEN_KEY] = dict(seen)
    if _OWNER_INPUT_KEY in saved:
        usage[_OWNER_INPUT_KEY] = saved[_OWNER_INPUT_KEY]


def changed_media_rows(usage: Any) -> list:
    """Rows of the prepared Main copy whose original goes in another form (``_form``) than the last answered request
    gave it: the physical attempt's prefix departs there (``transcript_prefix.refresh_attempt_prefix``)."""
    projection = usage.get(_PROJECTED_KEY) if isinstance(usage, dict) else None
    seen = (usage.get(_SEEN_KEY) or {}) if isinstance(usage, dict) else {}
    return sorted({int(rep["row"]) for occ, rep in ((projection or {}).get("parts") or {}).items()
                   if (was := seen.get(occ)) and _form(was) not in ("note", _form(rep)) and isinstance(rep.get("row"), int)})


def pin_required_original(part: dict, model: str, key: "str | None" = None, account: Any = None) -> "dict | None":
    """``part`` bound for one ``vlm_query`` call to ``key``, the destination chosen with its route before the file was
    read (else ``model``'s current one for Vision under ``account``), or None without a proven one."""
    key = media_route_key(model, role="vision", account=account) if key is None else key
    return {**part, _WIRE_RECIPIENT: key, _WIRE_REQUIRED: True} if key else None


def repin_required_originals(parts: list, model: str, account: Any = None) -> list:
    """A ``vlm_query`` call's pinned originals bound to the route (and account policy) the owner chose for it during
    a wait."""
    out = [part if not part.get(_WIRE_REQUIRED) else pin_required_original(part, model, None, account) for part in parts]
    if any(part is None for part in out):
        raise MediaRecipientChanged(f"VLM_NO_MEDIA_ROUTE: {model}: its connection could not be confirmed; nothing was sent")
    return out


class MediaRecipientChanged(ValueError):
    """A ``vlm_query`` original's chosen destination is not the one this dispatch resolved; nothing was sent."""


def _no_form(wire: str) -> str:
    return f"Ouroboros's adapter for the {wire} wire has no form for it{_takes(wire)}"


def _refuse_no_form(model: str, wire: str) -> None:
    raise MediaRecipientChanged(f"VLM_NO_MEDIA_ROUTE: nothing was sent: {model} goes out on the {wire} wire, and "
                                f"Ouroboros's adapter for it has no form for this original{_takes(wire)}")


def refuse_uncarried_originals(parts: list, model: str) -> None:
    """A separate call (``LLMClient.vision_query``) on a wire without a form for one of its originals sends nothing,
    whether or not the caller pinned it: a serializer would drop the part and the answer would pass for one about it."""
    for part in parts:
        if wire := target_wire_without_media(model, *part_media(part)):
            _refuse_no_form(model, wire)


def bind_projected_originals(messages: list, model: str, target: dict, record: bool = True, *, role: str = "main",
                             account: Any = None, extra: "dict | None" = None) -> list:
    """At dispatch compare projected originals to the target this invocation actually resolved: its destination and
    the wire it sends on, and for a Claudexor engine what it declares (``_engine_refusals``). A Main copy's original
    that this send does not take becomes a note, and the copy's record (``_REP``, ``settle_media_seen``) says so,
    unless ``record`` is off (a price estimate dispatches nothing and reads no engine); a ``vlm_query`` original
    refuses the whole send before a byte leaves. ``role`` and ``account`` are the send's; ``extra`` receives what
    its target carries for the transport (``bind_for_target``)."""
    from ouroboros.qwencloud import qwencloud_audio

    key = unbound = None
    for i, row in enumerate(messages):
        parts = row.get("content")
        if not isinstance(parts, list) or not any(isinstance(p, dict) and _WIRE_RECIPIENT in p for p in parts):
            continue
        if key is None:
            key, unbound = media_route_key(model, target, role=role, account=account), _unbound_transport(target)
            refused = _engine_refusals(messages, model, target, key, role, account, extra, read=record)
            messages = list(messages)
        bound = []
        for part in parts:
            if not isinstance(part, dict) or _WIRE_RECIPIENT not in part:
                bound.append(part)
                continue
            kind, mime = part_media(part)
            wire = "" if kind == "image" else wire_without_media(target, kind, mime)
            moved, held_to = kind != "image" and part[_WIRE_RECIPIENT] != key, "" if kind == "image" else unbound
            if part.get(_WIRE_REQUIRED) and wire:
                _refuse_no_form(model, wire)
            reason, detail = refused.get(id(part), ("", ""))
            if part.get(_WIRE_REQUIRED) and (why := held_to or detail):
                raise MediaRecipientChanged(f"VLM_NO_MEDIA_ROUTE: nothing was sent: {why}")
            if part.get(_WIRE_REQUIRED) and moved:
                raise MediaRecipientChanged(
                    f"VLM_MEDIA_RECIPIENT_CHANGED: nothing was sent: the connection of {model} (endpoint, key or "
                    "account) is not the one the original was chosen for; only the owner's new choice sends it there")
            if wire or held_to or moved or reason:
                if moved or held_to:
                    reason, why = "recipient_changed", held_to or "its connection changed after this request was prepared"
                elif wire:
                    reason, why = "no_media_form", _no_form(wire)
                else:
                    why = detail
                bound.append(_as_note(part.get(_REP), why, record, reason_code=reason))
            else:
                rep = part.get(_REP)
                if record and isinstance(rep, _MediaRepresentation) and "note" in rep:
                    rep.pop("note")  # a new binding of the same prepared copy can restore a prior unsent omission
                    rep.pop("reason_code", None)
                    rep.update(bytes=part[_WIRE_RECIPIENT], tokens=media_token_proxy(part))
                sent = {k: v for k, v in part.items() if k not in _HOST_PART_KEYS}
                if sent.get("type") == _TOOL_IMAGE_TYPE:
                    sent = {"type": "image_url", "image_url": sent[_TOOL_IMAGE_TYPE]}
                if rep and rep.get("tool_source"):
                    sent[TOOL_WIRE_PART_KEY] = True  # needed only by the selected wire projection
                bound.append(qwencloud_audio(target, sent, mime) if kind == "audio" else sent)
        messages[i] = {**row, "content": bound}
    return messages


def _engine_refusals(messages: list, model: str, target: Any, key: str, role: str, account: Any,
                     extra: "dict | None", *, read: bool) -> dict:
    """``{id(part): (reason_code, detail)}`` for each original bound to ``key`` that its Claudexor engine does not take:
    a server engine's media consent first (``remote_recipients.media_refusal``), then one proof of them all
    (``llm_claudexor_inputs.prove_inline_parts``), a class's places going first to what an answered request read,
    then to the newest; a price estimate (``read`` off) has its projection's proof alone. ``extra`` receives the binding
    (``INPUT_BINDING_KEY``). An engine whose declarations cannot be read now (an older one declares none) takes none of
    them: a Main copy's become notes and the send's text and images go the same route, a ``vlm_query`` one refuses; a
    later send proves anew. A picture is none of these: it goes by the image wire."""
    if not isinstance(target, dict) or target.get("provider") != "claudexor" or not key:
        return {}
    found = [(mi, str(row.get("role") or ""), part) for mi, row in enumerate(messages) if isinstance(row, dict)
             and isinstance(row.get("content"), list) for part in row["content"]
             if isinstance(part, dict) and part.get(_WIRE_RECIPIENT) == key]
    if not found:
        return {}
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.llm_claudexor import observe_inline_inputs
    from ouroboros.llm_claudexor_inputs import INPUT_BINDING_KEY, input_route, prove_inline_parts
    from ouroboros.model_wait import current_model_wait
    from ouroboros.remote_recipients import media_refusal

    if why := media_refusal(target, role, waiter=current_model_wait()):
        return {id(part): ("remote_media_unconfirmed", why) for _mi, _role, part in found}
    order = sorted(found, key=lambda item: (not (item[2].get(_REP) or {}).get("carried"), -item[0]))
    held = target.get(INPUT_BINDING_KEY)  # a repair rebuilt this copy (``bind_rebuilt``): whom its first was proven for
    try:
        binding, reasons = prove_inline_parts(input_route(model, model_role=role, model_account_override=account), [
            (row_role, {k: v for k, v in part.items() if k not in _HOST_PART_KEYS}) for _mi, row_role, part in order],
            proofs=[getattr(part.get(_REP), "engine_proof", None) for _mi, _role, part in order], held=held,
            observe=(lambda route: observe_inline_inputs(route, role=role)) if read else None, typed=True,
            accounts=[getattr(part.get(_REP), "account", "") for _mi, _role, part in order])
    except ClaudexorUnavailable as error:  # a ``ModelInputRefused`` too: unknown is no denial, yet nothing goes on it
        why = getattr(error, "detail", "") or f"the Claudexor engine of {model} could not say now what it takes ({error.code})"
        return {id(part): (input_refusal_reason(getattr(error, "reason", "")), why)
                for _mi, _role, part in order}
    if binding is not None and extra is not None:
        extra[INPUT_BINDING_KEY] = binding
        for rep in (part.get(_REP) for _mi, _role, part in order if binding.route.account):
            if rep is not None:
                rep.account = rep.account or binding.fingerprint
    return {id(part): (input_refusal_reason(code), why) for (_mi, _role, part), (code, why) in zip(order, reasons) if why}


_UNHELD = ("this installation's OpenAI SDK cannot build a client that refuses redirects, so the original could not be "
           "held to the address it was attached for")
# The route's own redirect setting before an original bound it (``bind_for_target``): its text-only send keeps it.
_PRIOR_REDIRECTS_KEY = "_media_prior_follow_redirects"


def _unbound_transport(target: Any) -> str:
    """Why a resolved target's OpenAI SDK send cannot hold an original to the address and account it was attached for,
    or "" when it can or the route sends by another client: its client would follow a redirect
    (``net_transport.redirect_free_sdk_client``), or this process's environment adds to its requests what may name
    another account (``net_transport.sdk_environment_identity``; never stripped, so the text reaches the route as
    configured). The text still goes on the route's ordinary client; a client that still cannot be built is found
    where it is built (``llm_routing._remote_http_client``, ``release_unheld_originals``)."""
    if not isinstance(target, dict) or not target or target.get("provider") in {"claudexor", "anthropic", "gigachat"}:
        return ""
    from ouroboros.net_transport import redirect_free_sdk_client, sdk_environment_identity

    if not redirect_free_sdk_client():
        return _UNHELD
    added = sdk_environment_identity(target)
    return (f"this process's environment adds {', '.join(added)} to the OpenAI SDK's requests, so the account they "
            "reach is not proven to be the one it was attached for" if added else "")


def _as_note(rep: "_MediaRepresentation | None", why: str, record: bool, *, reason_code: str = "no_media_form") -> dict:
    if record and rep is not None:
        rep.pop("bytes", None)
        rep.pop("tokens", None)
        rep.update(_note_fact(why, reason_code))
    return {"type": "text", "text": _omission(why, bool(rep and rep.get("carried")),
                                              bool(rep and rep.get("historical")))}


def bind_for_target(messages: list, model: str, target: dict, record: bool = True, *, role: str = "main",
                    account: Any = None) -> Tuple[list, dict]:
    """``bind_projected_originals`` and the resolved target it goes to: one that carries an original follows no
    redirect, and one carrying a ``vlm_query`` original says so in a host-only key (``REQUIRED_TARGET_KEY``), so a
    wire identified only later (``omit_unmapped_originals``) refuses instead of answering without it; a Claudexor one
    also carries its engine's binding. Any Claudexor send carries the recipient it is keyed to (``RECIPIENT_TARGET_KEY``),
    which only a reply naming it confirms (``llm_claudexor_inputs.accepted_recipient``). A price estimate (``record``
    off) binds alike and records nothing, so its later notes read the history the send's notes read. ``role``/``account``:
    the send's."""
    required = any(isinstance(p, dict) and p.get(_WIRE_REQUIRED) for row in messages if isinstance(row, dict)
                   and isinstance(row.get("content"), list) for p in row["content"])
    if target.get("provider") == "claudexor":
        from ouroboros.llm_claudexor_inputs import input_route

        # Resolve the saved policy once. A blank override means Auto, never another Settings read.
        account = input_route(model, model_role=role, model_account_override=account).account
    extra: dict = {}
    bound = bind_projected_originals(messages, model, target, record, role=role, account=account, extra=extra)
    reps = [(before.get(_REP), after) for old, new in zip(messages, bound)
            if isinstance(old, dict) and isinstance(old.get("content"), list)
            for before, after in zip(old["content"], new["content"]) if isinstance(before, dict) and isinstance(after, dict)]
    if extra or carries_original(bound):
        carried = [rep for rep, part in reps if _is_bound_media(part)]
        target = {**target, "follow_redirects": False, INLINE_ORIGINAL_TARGET_KEY: True, _REPS_TARGET_KEY: carried,
                  _PRIOR_REDIRECTS_KEY: target.get("follow_redirects"), **({REQUIRED_TARGET_KEY: True} if required else {}),
                  **extra}
    if departed := _departed(rep for rep, part in reps if part.get("type") == "text"):
        target = {**target, DEPARTED_TARGET_KEY: departed}
    if target.get("provider") == "claudexor" and (key := media_route_key(model, target, role=role, account=account)):
        from ouroboros.llm_claudexor_inputs import PROTECTED_PICTURES_KEY, RECIPIENT_TARGET_KEY

        target = {**target, RECIPIENT_TARGET_KEY: {"model": model, "key": key, "account": account}}
        if target.get("connection") and _owner_cut(messages):
            target[PROTECTED_PICTURES_KEY] = True
    return bound, target


def _owner_cut(messages: list) -> bool:
    """Whether a send copy shows a frame or a page of the owner's file (``view_media.picture_source``)."""
    from ouroboros.tools.view_media import picture_source

    return any(isinstance(part, dict) and part.get("_source_sha256") and part.get("type") != "text"
               and picture_source(part).get("owner_file") for part in request_parts(messages))


def _departed(reps) -> list:
    """Rows read as originals by an earlier answer and noted at dispatch in this candidate."""
    return sorted({int(rep["row"]) for rep in reps if rep is not None and "note" in rep
                   and rep.get("carried") and isinstance(rep.get("row"), int)})


def omit_unmapped_originals(messages: list, lane: str, target: "dict | None" = None, *, record: bool = True,
                            why: str = "", reason_code: str = "no_media_form") -> list:
    """A send copy whose inline originals the wire chosen only at dispatch (a native Ollama route identified by
    this send's own read) has no form for: each becomes a note, text and pictures stay as they are, and the Main
    copy's record says so. A ``vlm_query`` original (``bind_for_target``) refuses before anything is sent: that call
    has nothing else to ask, and its answer must not pass for one about the file. Its price estimate passes the same
    bound ``target`` with ``record`` off: the same notes, nothing recorded. ``why`` names another dispatch-time cause."""
    def leaves(part: Any) -> bool:
        return _is_bound_media(part) and part.get("type") != "image_url"

    if not any(isinstance(row, dict) and isinstance(row.get("content"), list) and any(map(leaves, row["content"]))
               for row in messages):
        return messages
    why = why or _no_form(lane)  # one wording, whether binding knew the wire or this dispatch found it
    if (target or {}).get(REQUIRED_TARGET_KEY):
        raise MediaRecipientChanged(f"VLM_NO_MEDIA_ROUTE: nothing was sent: {why}, as this send found only at "
                                    "dispatch; the original was not processed")
    reps, kept = iter((target or {}).get(_REPS_TARGET_KEY) or ()), []

    def carried(part: Any) -> Any:
        rep = next(reps, None) if _is_bound_media(part) else None  # one for each bound part, whether it leaves or not
        if not leaves(part):
            return part
        if record and rep is not None:
            kept.append((rep, dict(rep)))
        return _as_note(rep, why, record, reason_code=reason_code)

    out = [{**row, "content": [carried(p) for p in row["content"]]} if isinstance(row, dict)
           and isinstance(row.get("content"), list) else row for row in messages]
    if kept:
        target[_OMITTED_KEY] = (kept, target.get(DEPARTED_TARGET_KEY))
        if departed := sorted({*(target.get(DEPARTED_TARGET_KEY) or ()), *_departed(rep for rep, _was in kept)}):
            target[DEPARTED_TARGET_KEY] = departed
    return out


def release_unheld_originals(messages: list, target: dict) -> Tuple[list, dict]:
    """A send whose client that refuses redirects could not be built where it is built (``llm_routing.OriginalNotHeld``,
    before anything was sent): each inline original becomes a note naming why and the route's ordinary target sends the
    rest, as one send; a ``vlm_query`` original refuses instead (``omit_unmapped_originals``)."""
    messages = omit_unmapped_originals(messages, "", target, why=_UNHELD, reason_code="recipient_changed")
    return messages, unbound_target(target)


def unbound_target(target: dict, *also: str) -> dict:
    """``target`` as it was before ``bind_for_target`` held an original to it, its own redirect setting back. ``also``:
    further host keys its caller binds anew (``llm_claudexor_inputs.bind_rebuilt``)."""
    held = (INLINE_ORIGINAL_TARGET_KEY, _REPS_TARGET_KEY, _OMITTED_KEY, _PRIOR_REDIRECTS_KEY, "follow_redirects", *also)
    prior = target.get(_PRIOR_REDIRECTS_KEY, target.get("follow_redirects"))
    plain = {key: value for key, value in target.items() if key not in held}
    return plain if prior is None else {**plain, "follow_redirects": prior}


def restore_unsent_notes(target: Any) -> None:
    """A native route retired before it sent (``OllamaProgramChanged``): the ``/v1`` send that serves the request
    instead carries the originals ``omit_unmapped_originals`` noted, so their records and departure return as were."""
    kept, departed = target.pop(_OMITTED_KEY, (None, None)) if isinstance(target, dict) else (None, None)
    for record, rep in kept or ():
        record.clear()
        record.update(rep)
    if kept is not None and departed:
        target[DEPARTED_TARGET_KEY] = departed
    elif kept is not None:
        target.pop(DEPARTED_TARGET_KEY, None)


def media_record_view(value: Any) -> Any:
    """``value`` (a request's messages) with each inline original replaced by its size: the logical request record
    keeps the reference text (path and digest) beside that marker."""
    if isinstance(value, list):
        return [media_record_view(item) for item in value]
    if not isinstance(value, dict):
        return value
    kind = value.get("type")
    if kind in MEDIA_PART_TYPES and isinstance(value.get(kind), dict) and media_token_proxy(value):
        inner = value[kind]
        data = str(inner.get("data") or inner.get("url") or inner.get("file_data") or "")
        omitted = f"[original omitted from this record: {len(data.split(';base64,', 1)[-1])} base64 characters]"
        return {**{k: v for k, v in value.items() if k not in _HOST_PART_KEYS},
                kind: {**inner, **{key: omitted for key in ("data", "url", "file_data") if key in inner}}}
    if isinstance(value.get("content"), list):
        return {**value, "content": media_record_view(value["content"])}
    return value
