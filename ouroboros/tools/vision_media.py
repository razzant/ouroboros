"""The original bytes of one video, audio or PDF file for one ``vlm_query`` call (owner, 2026-12-10).

A ``file_path`` whose first bytes prove a video or audio file (``chat_uploads.detect_media``) or a PDF (``%PDF-``)
is sent unconverted as one OpenAI-compatible Chat content part: ``video_url`` with a data URL, ``input_audio``
with base64 and its format, or ``file`` with a PDF data URL. It rides the separate call an image takes
(``LLMClient.vision_query`` in the tracked child), never this conversation's own transcript, so no later round
re-sends it and no history, fold or checkpoint holds it. Anything else stays on the image path.

The route is the owner's choice, never walked to (no silent move of model or payer): the Vision route chosen during
a wait, else the Vision model chosen in Settings, subject to this work's local-only rules. A model the conversation
names must match the chosen route. Without an allowed choice nothing is sent. A wire without this part refuses. Whether
the chosen model accepts the part is that route's own answer, returned typed. The reply says which bytes went
where, so a conversation that never received the file does not answer as if it had seen it.

An ordinary web Send records its chosen attachment recipient on the accepted message, before a worker stages it.
Its transcript holds a path and digest, not bytes. Only a send to that exact route, with fresh catalog support and a
compatible lane, can carry the original. Unknown recipients or changed routes keep the text and file reference;
opening, resuming or draining a turn cannot grant new permission. Originals share one send budget, newest first.
The logical Main request record keeps the reference in place of inline bytes (``media_record_view``).
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import pathlib
import sys
from dataclasses import dataclass
from typing import Any, Tuple

# The host's budget for one inline original (its base64 adds a third), not a provider's limit: a longer
# recording is cut to the fragment the question needs, and then that fragment, not the attachment, is sent.
MEDIA_MAX_BYTES = 20 * 1024 * 1024
_HEAD_BYTES = 64
# ``input_audio.format`` by the MIME we detect, and the video label the gateway documents for QuickTime
# (OpenRouter multimodal audio and video guides, read 2026-12-10).
_AUDIO_FORMATS = {"audio/wav": "wav", "audio/mpeg": "mp3", "audio/ogg": "ogg", "audio/flac": "flac",
                  "audio/aac": "aac", "audio/mp4": "m4a"}
_VIDEO_LABELS = {"video/quicktime": "video/mov"}
_WHAT = {"video": "video", "audio": "audio", "file": "PDF document"}
# The host-only key of a transcript's reference to an attached original (stripped from every wire copy).
MEDIA_REF_KEY = "_media_original"
# The task metadata's record of the route an attachment's owner input was admitted on.
ADMITTED_ROUTE_KEY = "_attachment_route"
_WIRE_RECIPIENT = "_media_send_recipient"
# ``accumulated_usage``: the last Main copy's representation of each attached original (``_occurrence``), what
# answered requests carried, and what a size refusal withheld; the conversation's stable decisions.
_PROJECTED_KEY, _SEEN_KEY, _WITHHELD_KEY = "_media_projection", "_media_seen", "_media_withheld"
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
# The fit estimate's allowance per KiB of an original (``context_measurement._bounded_prompt_rows``): a proxy of the
# request window, which is measured in tokens, from the size of the bytes carried inline. It is neither a tariff nor
# an upper bound on cost: what a provider charges for video, speech or pages follows its own units.
_TOKENS_PER_KIB = {"video_url": 16, "input_audio": 16, "file": 32}


class _MediaRepresentation(dict):
    """One prepared attachment's disposition, shared by copies of that send, not by other preparations."""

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
    """``(mime, kind)`` of a video, audio or PDF original by its first bytes; ``("", "")`` otherwise."""
    from ouroboros.chat_uploads import detect_media

    if bytes(head).startswith(b"%PDF-"):
        return "application/pdf", "file"
    mime, kind = detect_media(head, name)
    return (mime, kind) if kind in {"video", "audio"} else ("", "")


def media_part(raw: bytes, mime: str, kind: str, name: str) -> dict:
    """The Chat content part that carries ``raw`` unchanged."""
    data = base64.b64encode(raw).decode("ascii")
    if kind == "video":
        return {"type": "video_url", "video_url": {"url": f"data:{_VIDEO_LABELS.get(mime, mime)};base64,{data}"}}
    if kind == "audio":
        return {"type": "input_audio", "input_audio": {"data": data, "format": _AUDIO_FORMATS[mime]}}
    return {"type": "file", "file": {"filename": name, "file_data": f"data:{mime};base64,{data}"}}


def load_media_original(ctx: Any, file_path: str, route: Any = None) -> Tuple["MediaOriginal | None", str]:
    """``(original, "")`` for an admitted video, audio or PDF file, ``(None, refusal)`` for one this host does not
    send, ``(None, "")`` for anything else: the image path reads and judges that one itself, refusals included.
    ``route(kind)`` names why no chosen route takes it ("" when one does), asked before the bytes are read."""
    from ouroboros.tools.media import _resolve_local_file
    from ouroboros.tools.vision import _refuse

    fp, _refusal = _resolve_local_file(ctx, file_path, max_bytes=sys.maxsize)
    if fp is None:
        return None, ""
    try:
        with fp.open("rb") as handle:
            mime, kind = media_kind(handle.read(_HEAD_BYTES), fp.name)
            if not kind:
                return None, ""
            raw, too_large = b"", fp.stat().st_size > MEDIA_MAX_BYTES
            if not too_large and not (kind == "audio" and mime not in _AUDIO_FORMATS):
                if route is not None and (why := route(kind)):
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
    if kind == "audio" and mime not in _AUDIO_FORMATS:
        return None, _refuse(ctx, f"⚠️ VLM_ERROR: no audio input format is known for {mime}.", code="VLM_ERROR")
    return MediaOriginal(fp, mime, kind, len(raw), hashlib.sha256(raw).hexdigest(),
                         media_part(raw, mime, kind, fp.name)), ""


def _cut_advice(kind: str) -> str:
    """How to make the smaller file a question needs: pages of a document, an excerpt of a recording."""
    if kind == "file":
        return ("Write the pages the question needs to a smaller PDF (a page range, e.g. pypdf through run_command, "
                "into artifact_store)")
    return f"Cut the excerpt of the {_WHAT[kind]} the question needs (ffmpeg through run_command, into artifact_store)"


def media_route(ctx: Any, requested_model: str = "") -> Tuple[str, str, str]:
    """``(model, basis, refusal)``: the analyzer the owner chose and how, else ``refusal`` naming why none.

    The owner's Vision choice on this work's wait card takes precedence. Otherwise the shared Vision slot is
    subject to ``route_rules.keeps_local``, as for images. A ``model`` the conversation names must match the
    selected route; there is no fallback. Check before probing its wire or reading the original's full bytes."""
    from ouroboros.model_wait import current_model_wait
    from ouroboros.route_choice import model_role_slot_override
    from ouroboros.route_rules import keeps_local
    from ouroboros.vision_image_limits import own_lane_without_media
    from ouroboros.vision_routing import candidate_routes, local_lane_label

    wait = current_model_wait()
    override = wait.overrides.get("vision") if wait is not None else None
    requested = str(requested_model or "").strip()
    if override:
        candidate = (str(override.get("model") or ""), bool(override.get("use_local")))
        basis = "the vision route the owner chose while this call waited"
    else:
        candidate, basis = model_role_slot_override({"model_role": "vision"}), "the Vision model chosen in Settings"
    if not candidate or not candidate[0]:
        return "", "", "no Vision model is chosen in Settings"
    if requested and requested != candidate[0]:
        return "", "", f"{requested} is named for this call, but the owner chose {candidate[0]} ({basis})"
    for model, use_local in candidate_routes([candidate], set()):
        if not override and keeps_local(ctx, model, use_local):
            return "", "", "this work's routing rules keep it on this computer"
        lane = own_lane_without_media(model, use_local)
        if not lane and (wire := "" if use_local else _target_wire(model, read=True)):
            return "", "", f"{model}, {basis}, goes out on the {wire} wire, which has no form for this original"
        if not lane:
            return model, basis, ""
        return "", "", (f"{local_lane_label(model, use_local)}, {basis}, runs on our {lane} lane, which does not "
                        "carry a video, audio or PDF original")
    return "", "", "no Vision model is chosen in Settings"


def wire_without_media(target: Any, *, read: bool = False) -> str:
    """The wire a resolved target actually sends on, named, when it has no form for a video, audio or document part
    (OpenAI Responses, native Ollama chat); "" when it carries the Chat part as given. The provider's name does not
    decide it. ``read``: a private compatible address not yet identified is read once (``llm_ollama.is_ollama``),
    as its first send would read it; otherwise only what is already known decides."""
    if not isinstance(target, dict) or not target:
        return ""
    from ouroboros.llm_ollama_policy import saved_native_ollama
    from ouroboros.openai_responses import responses_route

    if responses_route(target):
        return "OpenAI Responses"
    if saved_native_ollama(target):
        return "native Ollama chat"
    if read:
        from ouroboros.llm_ollama import is_ollama

        if is_ollama(dict(target)):  # its own read records what it found; this target's state stays as resolved
            return "native Ollama chat"
    return ""


def _target_wire(model: str, *, read: bool = False) -> str:
    from ouroboros.llm_routing import resolve_target

    try:
        return wire_without_media(resolve_target(model), read=read)
    except Exception:  # unresolved: its destination key is unconfirmed too, so no original goes (``media_route_key``)
        return ""


def no_media_route(ctx: Any, original: Any, why: str) -> str:
    from ouroboros.tools.vision import _refuse

    return _refuse(ctx, (
        f"⚠️ VLM_NO_MEDIA_ROUTE: nothing was sent: {why}. Ask the owner to choose a Vision model that accepts this "
        f"{_WHAT[getattr(original, 'kind', original)]} and is allowed for this work. "
        "Locally, frames, a transcript or a text layer can still be read (extract_video_frames, "
        "extract_pdf_text)."), code="VLM_ERROR")


# --- The conversation's own Send ------------------------------------------------------------------------------------

def attachment_reference(path: pathlib.Path, label: str, recorded_sha256: str = "",
                         admitted: Any = None, recorded_size: Any = None) -> "dict | None":
    """The transcript block for a staged attachment whose first bytes prove a video, audio or PDF original, else
    None. It holds the path, size and digest under ``MEDIA_REF_KEY``, never the bytes. A digest the staging measured
    for this size is taken as is (no second full read); dispatch verifies the bytes against it (``_read_original``)."""
    with path.open("rb") as handle:
        mime, kind = media_kind(handle.read(_HEAD_BYTES), path.name)
        if not kind:
            return None
        size = path.stat().st_size
        if size > MEDIA_MAX_BYTES:
            return {"type": "text", "text": (
                f"[{_WHAT[kind]}: {label}; {mime}, {size} bytes; original: {path}] Over the {MEDIA_MAX_BYTES} bytes "
                f"of originals one request carries, so no request carries it whole. {_cut_advice(kind)} and ask "
                "vlm_query about that file.")}
        if recorded_sha256 and recorded_size == size:
            sha256 = recorded_sha256
        else:
            handle.seek(0)
            sha256 = hashlib.sha256(handle.read(MEDIA_MAX_BYTES + 1)).hexdigest()
    if recorded_sha256 and recorded_sha256 != sha256:
        raise ValueError("staged original no longer matches its captured identity")
    return {"type": "text", "text": f"[{_WHAT[kind]}: {label}; {mime}, {size} bytes, sha256 {sha256}; original: {path}]",
            MEDIA_REF_KEY: {"path": str(path), "name": label, "mime": mime, "kind": kind, "size": size, "sha256": sha256,
                            "route": admitted}}


def _read_original(ref: dict) -> bytes:
    with pathlib.Path(str(ref["path"])).open("rb") as handle:
        raw = handle.read(MEDIA_MAX_BYTES + 1)
    if len(raw) != ref.get("size") or hashlib.sha256(raw).hexdigest() != ref.get("sha256"):
        raise ValueError("the original changed since it was attached")
    return raw


def _withheld_reason(ref: dict, model: str, lane: str) -> str:
    """Why this route does not take this original, or "" when its catalog lists the input."""
    from ouroboros.vision_routing import route_media_input

    kind = str(ref.get("kind") or "")
    if lane:
        return f"our {lane} lane does not carry a {_WHAT.get(kind, kind)} original"
    fact = route_media_input(model, kind)
    if fact.verdict is True:
        return ""
    if fact.verdict is False:
        return f"{fact.source}, observed {fact.observed_at[:10]} UTC, lists no {kind} input for {model}"
    return f"no fresh model catalog of this route says {model} accepts {kind} input"


def chosen_media_route(choice: dict, *, read) -> "dict | None":
    """Resolve the owner input's room choice once, using the acceptance's settings snapshot."""
    from ouroboros.route_choice import following_route
    from ouroboros.vision_image_limits import own_lane_without_media

    if choice.get("kind") == "main":
        model, local = following_route("main", read=read)
    elif choice.get("kind") == "model":
        model, local = choice["model"], choice["use_local"]
    else:
        return None
    if lane := own_lane_without_media(model, local):
        return {"none": f"our {lane} lane does not carry an original"}
    if wire := "" if local else _target_wire(model):
        return {"none": f"{model} goes out on the {wire} wire, which has no form for an original"}
    return {"model": model, "key": key} if (key := media_route_key(model)) else None


def media_recipient_witness(pin: Any) -> str:
    """An opaque word for a confirmed recipient (``chosen_media_route``'s model and destination key): the page shows
    it beside the model and returns it at Send; neither an address nor a key can be read back from it."""
    if not isinstance(pin, dict) or not pin.get("key"):
        return ""
    said = json.dumps(["media-recipient", str(pin.get("model") or ""), str(pin["key"])], separators=(",", ":"))
    return hashlib.sha256(said.encode("utf-8")).hexdigest()[:24]


def recipient_witnesses(routes: Any) -> dict:
    """``{"<model>|<0|1>": witness}`` for the routes a page may show, each read in one settings snapshot
    (``route_choice.live_route_scope``); a route with no confirmed recipient has no entry."""
    from ouroboros.route_choice import live_route_scope

    out = {}
    with live_route_scope():
        for route in routes:
            if not isinstance(route, dict) or not route.get("model"):
                continue
            label = f"{route['model']}|{int(bool(route.get('use_local')))}"
            if label in out:
                continue
            try:
                pin = chosen_media_route({"kind": "model", "model": str(route["model"]),
                                          "use_local": bool(route.get("use_local"))}, read=None)
            except Exception:
                pin = None
            if witness := media_recipient_witness(pin):
                out[label] = witness
    return out


def media_uploads(refs: Any) -> bool:
    """Whether accepted upload refs hold a video, audio or PDF original (their bytes' kind, ``detect_media``)."""
    return any(isinstance(ref, dict) and ref.get("upload") and (ref.get("kind") in ("video", "audio")
               or ref.get("mime") == "application/pdf") for ref in (refs if isinstance(refs, list) else []))


def addressed_media_route(task: dict, task_id: str, refs: Any, *, root: Any) -> "dict | None":
    """An addressed Reply's original goes to the work's recorded primary, for that physical work alone.

    Read its current task document once, only for an original. A queue carrier is not a routing decision; a ruled
    lead also needs the recipient approval it was chosen with. The document and settings are read off the mail lock.
    An unconfirmed original still has a reference (and the Reply still has its words)."""
    if not media_uploads(refs):
        return None
    from ouroboros import route_choice, route_rules, routing_policy, task_store
    from ouroboros.usage_admission import task_route
    from ouroboros.usage_origin import payer_root

    unconfirmed = {"task_id": task_id, "none": "the addressed work's route could not be confirmed when it was sent"}
    try:
        row = task_store.read_document(payer_root(task, root), task_id) or {}
        held = row.get("metadata") or {}
        metadata = {**(task.get("metadata") or {}), **held}
        result = row.get(route_rules.RESULT_KEY) or {}
        intent = route_rules.intent(metadata)
        status, steered = result.get("status"), route_rules.owner_act(row)
        if not steered and (row.get(route_rules.HALT_KEY) or (
                intent is not None and (status not in route_rules.STATUSES or not result.get("model")))):
            return {**unconfirmed, "none": "the addressed work had no settled routing recipient when it was sent"}
        lead = route_choice.lead_snapshot(metadata.get(route_choice.LEAD_KEY))
        selected = status in ("selected", "default")
        ruled = lead is not None and lead["source"] == route_rules.SOURCE
        with route_choice.live_route_scope() as read:
            if ruled or (selected and not steered and (lead or {}).get("source") != "mind"):  # my own choice left the ruled one
                approval = held.get(route_rules.APPROVAL_KEY)
                if (not approval or not ruled or not selected or lead["model"] != result.get("model")
                        or lead != route_choice.lead_snapshot(held.get(route_choice.LEAD_KEY))
                        or routing_policy.lead_approval(lead) != approval):
                    return unconfirmed
            model, local, _tier, _web = task_route({**task, "metadata": metadata})
            if not steered and not local and (row.get(route_rules.LOCAL_KEY) is True or (intent or {}).get("local_only")):
                return {**unconfirmed, "none": "the addressed work's routing rules keep it on this computer"}
            pin = chosen_media_route({"kind": "model", "model": model, "use_local": local}, read=read)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError):
        return unconfirmed
    return {**pin, "task_id": task_id} if pin else unconfirmed


def quoted_content(entry: dict, payload: dict, drive_root: Any, task_id: str) -> Any:
    """A relayed row's content for ``task_id``: only the addressed work's own Reply (``work_reply``) carries its
    original's recipient (``addressed_media_route``); a copy any other reader hears has none."""
    from ouroboros.context import build_incoming_user_content

    route = entry.get(ADMITTED_ROUTE_KEY) if entry.get("work_reply") else None
    if isinstance(route, dict) and route.get("task_id") == task_id:
        payload = {**payload, ADMITTED_ROUTE_KEY: route}
    return build_incoming_user_content(payload, drive_root, task_id)


def media_route_key(model: str, target: Any = None) -> str:
    """A concrete API destination or no key; unlike an image refusal cannot fall back to a model name. The account is
    the one its client sends as (``credential_refusal.target_account``): a direct OpenAI key under another organization
    or project is another recipient."""
    from ouroboros.credential_refusal import target_account
    from ouroboros.llm_routing import resolve_target
    from ouroboros.vision_routing import image_route_scope

    try:
        target = resolve_target(model) if target is None else target
        scope = image_route_scope(target, catalog=False)
        # A key, or an endpoint configured without one (its no-auth setting, ``llm_routing._kind_target``).
        if scope and (target.get("api_key") or target.get("keyless")) and not str(target.get("connection_document", "")).startswith("unproven:"):
            identity = (target_account(target), target.get("base_url"), target.get("default_headers") or {})
            account = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:24]
            return "|".join((scope, account, str(target.get("connection") or ""), str(target.get("dispatch_account") or ""),
                             str(target.get("resolved_model") or model)))
    except (OSError, ValueError, RuntimeError):
        pass
    return ""


def _references(messages: list) -> list:
    return [(mi, bi) for mi, row in enumerate(messages) if isinstance(row, dict)
            and isinstance(row.get("content"), list) for bi, block in enumerate(row["content"])
            if isinstance(block, dict) and isinstance(block.get(MEDIA_REF_KEY), dict)]


def _off_route(pin: Any, model: str, use_local: Any, send_key) -> str:
    """Why this send is not the route ``pin`` names, or "" when it is; ``send_key`` reads this send's key."""
    if not isinstance(pin, dict) or not pin.get("key"):
        why = pin.get("none") if isinstance(pin, dict) else ""
        return why or "no route was confirmed for it when it was attached, and an original goes to no other"
    if not use_local and send_key() == pin["key"]:
        return ""
    return (f"the route selected when this omission was decided was {model}, "
            f"not the route it was attached for ({pin.get('model')}); a fallback, a switch, a later Settings "
            "choice or another connection gets it only when the owner attaches it there")


def _occurrence(ref: dict) -> str:
    """One attachment, not its bytes: the same file attached again (staged anew, or for another recipient) is
    decided afresh."""
    return hashlib.sha256(json.dumps([ref.get("sha256"), ref.get("path"), ref.get("route")], sort_keys=True,
                                     default=str).encode()).hexdigest()[:32]


def _omission(why: str, carried: bool, historical: bool = False) -> str:
    if carried:
        return ("[this original was carried in an earlier request of this conversation, so replies above may "
                f"have read it; this request no longer carries it: {why}.]")
    past = " Earlier delivery is not established." if historical else ""
    return f"[original omitted from this request: {why}.{past}]"


def project_media_originals(messages: list, model: str, use_local: Any = None, usage: "dict | None" = None) -> list:
    """One send copy's attached originals: the bytes for the accepted route when it takes them, else a note.
    The canonical transcript never changes. ``usage`` (Main's ``accumulated_usage``) keeps the conversation's
    decisions stable: an original an answered request carried keeps its place in the budget and needs no fresh
    catalog again; one an answered request carried as a note, or a size refusal withheld, never comes back as bytes
    (``settle_media_seen``, ``withhold_for_fit``). Without it each copy decides afresh."""
    positions = _references(messages)
    if not positions:
        usage is not None and usage.pop(_PROJECTED_KEY, None)
        return messages
    from ouroboros.vision_image_limits import own_lane_without_media
    lane, room, replaced, keys = own_lane_without_media(model, use_local), MEDIA_MAX_BYTES, {}, []
    wire = "" if lane or use_local else _target_wire(model)
    seen, withheld = ((usage or {}).get(_SEEN_KEY) or {}), ((usage or {}).get(_WITHHELD_KEY) or {})
    projected, kept = {}, False
    last_answer = max((i for i, row in enumerate(messages) if isinstance(row, dict) and row.get("role") == "assistant"), default=-1)

    def send_key() -> str:  # read once, only for a reference pinned to a route
        keys or keys.append(media_route_key(model))
        return keys[0]

    def carried(ref: dict) -> bool:
        return "bytes" in (seen.get(_occurrence(ref)) or {})

    # Originals an answered request already carried keep their room; then the newest first.
    order = sorted(reversed(positions), key=lambda at: not carried(messages[at[0]]["content"][at[1]][MEDIA_REF_KEY]))
    for mi, bi in order:
        block = messages[mi]["content"][bi]
        ref, base = block[MEDIA_REF_KEY], {key: value for key, value in block.items() if key != MEDIA_REF_KEY}
        occ = _occurrence(ref)
        prior, again = seen.get(occ) or {}, projected.get(occ)  # ``again``: the same attachment twice in this copy
        was = bool(prior.get("bytes") or prior.get("carried"))
        historical = bool(prior.get("historical") or mi < last_answer and not prior)
        try:  # an unreadable route state withholds the original, never the send or its images
            why = (withheld.get(occ) or prior.get("note") or (again or {}).get("note")
                   or _off_route(ref.get("route"), model, use_local, send_key)
                   or (f"this request goes out on the {wire} wire, which has no form for it" if wire else "")
                   or ("" if not lane and prior.get("bytes") and prior["bytes"] == send_key()  # decided, same route
                       else _withheld_reason(ref, model, lane)))
        except Exception as exc:
            why = f"its route could not be read ({type(exc).__name__})"
        if not why and int(ref.get("size") or 0) > room:
            why = (f"{'originals this conversation already carries and ' if kept else ''}newer originals already "
                   f"fill the {MEDIA_MAX_BYTES} bytes one request carries")
        if not why:
            try:
                raw = _read_original(ref)
            except (OSError, ValueError) as exc:
                why = f"its original could not be read as attached ({exc})"
        if why:
            again or projected.__setitem__(occ, {"note": why, "carried": was, "historical": historical, "row": mi})
            replaced[(mi, bi)] = [{**base, "text": (
                f"{block.get('text', '')} {_omission(why, was, historical)} Answer about it only from what "
                f"{'this conversation has read' if was else 'this request carries'}. vlm_query file_path={ref['path']} "
                "asks the Vision model the owner chose, if allowed for this work, and names it in its reply; "
                "otherwise only the owner can choose where it goes.")}]
            continue
        room, kept = room - len(raw), kept or bool(prior)
        part = media_part(raw, ref["mime"], ref["kind"], str(ref.get("name") or "attachment"))
        part[_WIRE_RECIPIENT] = send_key()
        part[_REP] = again or projected.setdefault(occ, _MediaRepresentation(
            bytes=send_key(), tokens=media_token_proxy(part), carried=was, row=mi, historical=historical))
        replaced[(mi, bi)] = [base, part]
    if usage is not None:  # what this copy carries, for its answer (``settle_media_seen``) or its size refusal
        usage[_PROJECTED_KEY] = {"model": model, "parts": projected}
    out = list(messages)
    for mi in {mi for mi, _bi in positions}:
        content = []
        for bi, block in enumerate(messages[mi]["content"]):
            content.extend(replaced.get((mi, bi), [block]))
        out[mi] = {**messages[mi], "content": content}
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
        out[occ] = (f"with it the request would exceed the context window of {model} by about {excess:,} tokens "
                    f"(its estimated share is about {share:,})" if excess is not None else
                    f"the provider of {model} refused the request that carried it as too large")
        owed = None if owed is None else owed - share
    return True


def settle_media_seen(usage: dict, slot: Any, messages: list) -> None:
    """At an answered Main request: what it carried for each original becomes the conversation's decision. An
    original an earlier answer read as bytes that this one carried as a note is a real change of sent history: the
    observer's record of its row is declared changed (``transcript_prefix.declare_row_changed``), so the break is
    counted, named and measured instead of passing as an append."""
    projection = usage.pop(_PROJECTED_KEY, None) if isinstance(usage, dict) else None
    if not isinstance(projection, dict):
        return
    seen = usage.setdefault(_SEEN_KEY, {})
    for occ, rep in (projection.get("parts") or {}).items():
        prior = seen.get(occ) or {}
        if prior and not (prior.get("bytes") and "note" in rep):
            continue  # decided: bytes stay bytes, a note stays a note
        if prior.get("bytes"):
            from ouroboros.transcript_prefix import declare_row_changed

            row = next((mi for mi, bi in _references(messages)
                        if _occurrence(messages[mi]["content"][bi][MEDIA_REF_KEY]) == occ), None)
            if row is not None:
                declare_row_changed(slot, messages, row, "media_original")
        seen[occ] = {"bytes": rep["bytes"]} if "bytes" in rep else {"note": rep["note"], **{
            key: True for key in ("carried", "historical") if rep.get(key)}}


def restore_media_seen(usage: dict, saved: dict) -> None:
    """A verified checkpoint with a new work ID keeps answered attachment facts, not spend or a planned send."""
    if seen := saved.get(_SEEN_KEY):
        usage[_SEEN_KEY] = dict(seen)


def changed_media_rows(usage: Any) -> list:
    """Rows of the prepared Main copy whose original an answered request carried as bytes and this copy carries as a
    note: the physical attempt's prefix departs there (``transcript_prefix.refresh_attempt_prefix``)."""
    projection = usage.get(_PROJECTED_KEY) if isinstance(usage, dict) else None
    seen = (usage.get(_SEEN_KEY) or {}) if isinstance(usage, dict) else {}
    return sorted({int(rep["row"]) for occ, rep in ((projection or {}).get("parts") or {}).items()
                   if "note" in rep and "bytes" in (seen.get(occ) or {}) and isinstance(rep.get("row"), int)})


def pin_required_original(part: dict, model: str, key: "str | None" = None) -> "dict | None":
    """``part`` bound for one ``vlm_query`` call to ``key``, the destination chosen with its route before the file was
    read (else ``model``'s current one), or None without a proven one."""
    key = media_route_key(model) if key is None else key
    return {**part, _WIRE_RECIPIENT: key, _WIRE_REQUIRED: True} if key else None


def repin_required_originals(parts: list, model: str) -> list:
    """A ``vlm_query`` call's pinned originals bound to the route the owner chose for it during a wait."""
    out = [part if not part.get(_WIRE_REQUIRED) else pin_required_original(part, model) for part in parts]
    if any(part is None for part in out):
        raise ValueError(f"VLM_NO_MEDIA_ROUTE: {model}: its connection could not be confirmed; nothing was sent")
    return out


class MediaRecipientChanged(ValueError):
    """A ``vlm_query`` original's chosen destination is not the one this dispatch resolved; nothing was sent."""


def _no_form(lane: str) -> str:
    return f"the {lane} wire has no form for it"


def bind_projected_originals(messages: list, model: str, target: dict, record: bool = True) -> list:
    """At dispatch compare projected originals to the target this invocation actually resolved: its destination and
    the wire it sends on. A Main copy's original that this send does not take becomes a note, and the copy's record
    (``_REP``, ``settle_media_seen``) says so, unless ``record`` is off (a price estimate dispatches nothing); a
    ``vlm_query`` original refuses the whole send before a byte leaves."""
    key = lane = unbound = None
    for i, row in enumerate(messages):
        parts = row.get("content")
        if not isinstance(parts, list) or not any(isinstance(p, dict) and _WIRE_RECIPIENT in p for p in parts):
            continue
        if key is None:
            key, lane = media_route_key(model, target), wire_without_media(target)
            unbound = "" if lane else _unbound_transport(target)
            messages = list(messages)
        if lane and any(isinstance(p, dict) and p.get(_WIRE_REQUIRED) for p in parts):
            raise MediaRecipientChanged(f"VLM_NO_MEDIA_ROUTE: nothing was sent: {model} goes out on the {lane} wire, "
                                        "which has no form for a video, audio or PDF original")
        if unbound and any(isinstance(p, dict) and p.get(_WIRE_REQUIRED) for p in parts):
            raise MediaRecipientChanged(f"VLM_NO_MEDIA_ROUTE: nothing was sent: {unbound}")
        if any(isinstance(p, dict) and p.get(_WIRE_REQUIRED) and p.get(_WIRE_RECIPIENT) != key for p in parts):
            raise MediaRecipientChanged(
                f"VLM_MEDIA_RECIPIENT_CHANGED: nothing was sent: the connection of {model} (endpoint, key or "
                "account) is not the one the original was chosen for; only the owner's new choice sends it there")
        why = _no_form(lane) if lane else unbound or (
            "its connection changed after this request was prepared")
        bound = []
        for part in parts:
            if not isinstance(part, dict) or _WIRE_RECIPIENT not in part:
                bound.append(part)
            elif lane or unbound or part[_WIRE_RECIPIENT] != key:
                bound.append(_as_note(part.get(_REP), why, record))
            else:
                rep = part.get(_REP)
                if record and isinstance(rep, _MediaRepresentation) and "note" in rep:
                    rep.pop("note")  # a new binding of the same prepared copy can restore a prior unsent omission
                    rep.update(bytes=key, tokens=media_token_proxy(part))
                bound.append({k: v for k, v in part.items() if k not in _HOST_PART_KEYS})
        messages[i] = {**row, "content": bound}
    return messages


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


def _as_note(rep: "_MediaRepresentation | None", why: str, record: bool) -> dict:
    if record and rep is not None:
        rep.pop("bytes", None)
        rep.pop("tokens", None)
        rep["note"] = why
    return {"type": "text", "text": _omission(why, bool(rep and rep.get("carried")),
                                              bool(rep and rep.get("historical")))}


def bind_for_target(messages: list, model: str, target: dict, record: bool = True) -> Tuple[list, dict]:
    """``bind_projected_originals`` and the resolved target it goes to: one that carries an original follows no
    redirect, and one carrying a ``vlm_query`` original says so in a host-only key (``REQUIRED_TARGET_KEY``), so a
    wire identified only later (``omit_unmapped_originals``) refuses instead of answering without it. A price estimate
    (``record`` off) binds alike and records nothing, so its later notes read the history the send's notes read."""
    required = any(isinstance(p, dict) and p.get(_WIRE_REQUIRED) for row in messages if isinstance(row, dict)
                   and isinstance(row.get("content"), list) for p in row["content"])
    bound = bind_projected_originals(messages, model, target, record)
    reps = [(before.get(_REP), after) for old, new in zip(messages, bound)
            if isinstance(old, dict) and isinstance(old.get("content"), list)
            for before, after in zip(old["content"], new["content"]) if isinstance(before, dict) and isinstance(after, dict)]
    if carries_original(bound):
        carried = [rep for rep, part in reps if part.get("type") in _TOKENS_PER_KIB]
        target = {**target, "follow_redirects": False, INLINE_ORIGINAL_TARGET_KEY: True, _REPS_TARGET_KEY: carried,
                  _PRIOR_REDIRECTS_KEY: target.get("follow_redirects"), **({REQUIRED_TARGET_KEY: True} if required else {})}
    if departed := _departed(rep for rep, part in reps if part.get("type") == "text"):
        target = {**target, DEPARTED_TARGET_KEY: departed}
    return bound, target


def _departed(reps) -> list:
    """Rows read as originals by an earlier answer and noted at dispatch in this candidate."""
    return sorted({int(rep["row"]) for rep in reps if rep is not None and "note" in rep
                   and rep.get("carried") and isinstance(rep.get("row"), int)})


def omit_unmapped_originals(messages: list, lane: str, target: "dict | None" = None, *, record: bool = True,
                            why: str = "") -> list:
    """A send copy whose inline originals the wire chosen only at dispatch (a native Ollama route identified by
    this send's own read) has no form for: each becomes a note, text and images as they are, and the Main copy's
    record says so. A ``vlm_query`` original (``bind_for_target``) refuses before anything is sent: that call has
    nothing else to ask, and its answer must not pass for one about the file. Its price estimate passes the same
    bound ``target`` with ``record`` off: the same notes, nothing recorded. ``why`` names another dispatch-time cause."""
    if not any(isinstance(row, dict) and isinstance(row.get("content"), list)
               and any(isinstance(p, dict) and p.get("type") in _TOKENS_PER_KIB for p in row["content"])
               for row in messages):
        return messages
    why = why or _no_form(lane)  # one wording, whether binding knew the wire or this dispatch found it
    if (target or {}).get(REQUIRED_TARGET_KEY):
        raise MediaRecipientChanged(f"VLM_NO_MEDIA_ROUTE: nothing was sent: {why}, as this send found only at "
                                    "dispatch; the original was not processed")
    reps = (target or {}).get(_REPS_TARGET_KEY) or ()
    kept = {id(rep): (rep, dict(rep)) for rep in reps if record and rep is not None}
    notes = iter([_as_note(rep, why, record) for rep in reps])
    if kept:
        target[_OMITTED_KEY] = (list(kept.values()), target.get(DEPARTED_TARGET_KEY))
        if departed := sorted({*(target.get(DEPARTED_TARGET_KEY) or ()), *_departed(reps)}):
            target[DEPARTED_TARGET_KEY] = departed
    plain = _as_note(None, why, False)
    return [{**row, "content": [next(notes, plain) if isinstance(p, dict) and p.get("type") in _TOKENS_PER_KIB else p
                                for p in row["content"]]} if isinstance(row, dict)
            and isinstance(row.get("content"), list) else row for row in messages]


def release_unheld_originals(messages: list, target: dict) -> Tuple[list, dict]:
    """A send whose client that refuses redirects could not be built where it is built (``llm_routing.OriginalNotHeld``,
    before anything was sent): each inline original becomes a note naming why and the route's ordinary target sends the
    rest, as one send; a ``vlm_query`` original refuses instead (``omit_unmapped_originals``)."""
    messages = omit_unmapped_originals(messages, "", target, why=_UNHELD)
    plain = {key: value for key, value in target.items()
             if key not in (INLINE_ORIGINAL_TARGET_KEY, _REPS_TARGET_KEY, _OMITTED_KEY, _PRIOR_REDIRECTS_KEY)}
    if target.get(_PRIOR_REDIRECTS_KEY) is None:
        plain.pop("follow_redirects", None)
    else:
        plain["follow_redirects"] = target[_PRIOR_REDIRECTS_KEY]
    return messages, plain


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


def carries_original(messages: list) -> bool:
    """Whether a send copy holds an original's bytes inline: its transport then follows no redirect."""
    return any(isinstance(part, dict) and media_token_proxy(part) for row in messages if isinstance(row, dict)
               and isinstance(row.get("content"), list) for part in row["content"])


def media_token_proxy(part: dict) -> int:
    """The estimator's token allowance for one original's content part, from the size of the bytes it carries
    inline (a proxy of the window, not a tariff or a bound on cost); 0 for a part that carries none (a URL or
    file id stays priced as its JSON)."""
    kind = part.get("type")
    if not isinstance(kind, str) or kind not in _TOKENS_PER_KIB or not isinstance(inner := part.get(kind), dict):
        return 0
    data = str(inner.get("data") or inner.get("url") or inner.get("file_data") or "")
    if part.get("type") != "input_audio" and ";base64," not in data:
        return 0
    size = len(data.split(";base64,", 1)[-1]) * 3 // 4
    return -(-size // 1024) * _TOKENS_PER_KIB.get(str(part.get("type")), 32)


def media_record_view(value: Any) -> Any:
    """``value`` (a request's messages) with each inline original replaced by its size: the logical request record
    keeps the reference text (path and digest) beside that marker."""
    if isinstance(value, list):
        return [media_record_view(item) for item in value]
    if not isinstance(value, dict):
        return value
    kind = value.get("type")
    if kind in _TOKENS_PER_KIB and isinstance(value.get(kind), dict) and media_token_proxy(value):
        inner = value[kind]
        data = str(inner.get("data") or inner.get("url") or inner.get("file_data") or "")
        omitted = f"[original omitted from this record: {len(data.split(';base64,', 1)[-1])} base64 characters]"
        return {**{k: v for k, v in value.items() if k not in _HOST_PART_KEYS},
                kind: {**inner, **{key: omitted for key in ("data", "url", "file_data") if key in inner}}}
    if isinstance(value.get("content"), list):
        return {**value, "content": media_record_view(value["content"])}
    return value
