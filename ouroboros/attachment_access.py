"""What the answering model actually received of each file the owner attached (DESIGN "Chat attachments").

An answer's ``progress_meta.attachment_access`` holds one row per file of the owner messages it answers, in their
order (``ouroboros/attachment_access_rows.py`` defines the row and its words): ``n`` its place in its message (``m``
the message's place, when there are several), ``access`` how its content reached a model and ``by`` that model's
public model name when known; ``other`` marks a recipient that is not the model that answered, ``later`` an original
an earlier request carried and the latest one that observed it did not (``why``).

Only typed events count, never text:

- the assembly decision of each staged file (``assembled_files``, registered by ``note_files``);
- each answered Main request (``loop._record_transcript_prefix``): before ``settle_media_seen``,
  ``note_answered_request`` reads the pixels its physical candidate carried (``vision_routing.candidate_images``),
  what its send copies put in an image's place (``note_image_projection``), its own converted copy
  (``converted_image_input``), and its media projection including ``tool_source``; after ``record_context_view``,
  ``note_exposed_exchanges`` keeps the tool exchanges its accepted exposure proved whole (``exposed_units``, as
  ``held_note_relay.credit_sent`` reads them), each result by its host invocation. The answer a request wrote keeps
  its record (``file_receipt``) when a later one names it by digest; a forced wrap-up answers outside that observer
  and has its own (``observe_forced_answer``);
- producers' settled observations: ``observe_delivered``, or a successful call's ``meta["attachment_delivered"]``
  with the same fields, matched by exact staged path. A digest checks bytes, not which occurrence was read.

Each declared file is an occurrence of its own, told by its message and number. Pixels or a staged copy that several
share settle none of them, and a Claudexor reply that proved no recipient settles no picture or original: "unknown".
A file's latest observed event decides. Its delivered pieces are added up whole here (a replayed output counts once),
then ``stored`` names what a record keeps and counts the rest.
Rows hold no paths, digests, route keys or raw notes. The continuation saves answered facts in usage and pending files
and separate observations in the context; a successor inherits them as evidence, never a planned send or a grant.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import re
import secrets
from collections import Counter
from pathlib import PurePath
from typing import Any, Dict, Iterable, List, Mapping, Optional

from ouroboros.attachment_access_rows import (
    ACCESS,
    DELIVERED,
    FIELD,
    KINDS,
    model_label,
    part_of,
    shown_name,
    stored,
)

log = logging.getLogger(__name__)

KEY = "_attachment_access"
_MAX_DIGESTS, _MAX_GOT = 8, 4
_CODE = re.compile(r"[a-z][a-z0-9_]{0,39}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_IMAGE_TYPES = frozenset({"image_url", "image"})
# Assembly decisions (``context_assembly_trace.AttachmentSelection``) that leave a file as its path, by reason.
_DECIDED = {"image_count_limit": "image_count_limit", "image_byte_limit": "image_byte_limit",
            "image_preparation_failed": "preparation_failed", "missing_source": "unreadable",
            "invalid_source": "unreadable", "unreadable_source": "unreadable",
            "source_identity_changed": "unreadable"}
_UNSENT = {"over_budget": "over_request_limit", "unsupported_container": "no_media_form"}
_PREPARED_IMAGES = {"recovered": "image_recovered", "prepared": "image_prepared"}
_UNKNOWN = {"access": "unknown"}


def _kind(entry: Mapping[str, Any], ref: Optional[Mapping[str, Any]]) -> str:
    mime = str((ref or {}).get("mime") or entry.get("mime") or "")
    if mime == "application/pdf":
        return "pdf"  # the transport's kind for an inline PDF is "file"
    if ref and ref.get("kind") in KINDS:
        return str(ref["kind"])
    if entry.get("is_image"):
        return "image"
    return "video" if mime.startswith("video/") else "audio" if mime.startswith("audio/") else "file"


def _real(path: Any) -> str:
    """One spelling of a local path, so a producer's path and a staged one compare exactly."""
    try:
        return os.path.normcase(os.path.realpath(str(path))) if path else ""
    except (OSError, ValueError):
        return ""


def assembled_files(task: Mapping[str, Any], entries: Iterable[Any], blocks: List[Any], facts: Mapping[str, Any],
                    artifact_dir: Any = None, *, decisions: Optional[Mapping[int, str]] = None) -> List[Dict[str, Any]]:
    """Per staged file of one owner message, what its assembly produced (``context._build_attachment_image_blocks``).
    The staged path joins a file to its image or media block. Equal files of a message share that path: the pixels are
    of those whose own decision placed them, the original of the first, whose block alone a request fills."""
    contract = task.get("task_contract") if isinstance(task.get("task_contract"), Mapping) else {}
    if "inherited_attachment_paths" in contract:
        return []  # a delegated task's inherited files are its parent's, not an owner message's
    from ouroboros.artifacts import render_attachment_lines
    from ouroboros.tools.vision_media import MEDIA_REF_KEY, _occurrence
    from ouroboros.vision_routing import _image_digest

    decided = decisions if decisions is not None else {
        int(item.get("number") or 0): str(item.get("decision") or "")
        for item in facts.get("attachment_items") or () if isinstance(item, Mapping)}
    images: Dict[str, List[str]] = {}
    media: Dict[str, tuple] = {}
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if block.get("_source_path") and block.get("type") in _IMAGE_TYPES:
            images.setdefault(_real(block["_source_path"]), []).append(_image_digest(block))
        elif isinstance(ref := block.get(MEDIA_REF_KEY), dict):
            media[_real(ref.get("path"))] = (ref, _occurrence(ref))
    files = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping) or entry.get("status", "staged") != "staged":
            continue  # a file the upload refused is already named under the owner's own words
        relpath = str(entry.get("relpath") or "").strip()
        if not (staged := PurePath(relpath).name):
            continue
        path = _real(os.path.join(str(artifact_dir), relpath)) if artifact_dir else ""
        ref, occ = media.get(path, (None, ""))
        decision, size = decided.get(index + 1, ""), entry.get("size")
        fact = {"n": index + 1, "name": shown_name(entry.get("label")) or staged, "kind": _kind(entry, ref),
                "staged": staged, "path": path, "path_line": render_attachment_lines([entry]),
                "decision": decision, "sha256": str(entry.get("sha256") or ""),
                "size": size if type(size) is int and size >= 0 else 0}
        if path in images and decision in ("", "prepared_pixels"):
            fact["digests"] = images[path][:_MAX_DIGESTS]
        if occ and all(held.get("occ") != occ for held in files):
            fact["occ"] = occ
        if ref and (why := _UNSENT.get(ref.get("unsent"))):
            fact["unsent"] = why
        files.append(fact)
    return files


def _declaration(fact: Mapping[str, Any]) -> str:
    """Which file of which message a fact declares: the staged path, that message and the number there."""
    return f"{fact.get('path')}#{fact.get('source') or fact.get('message')}#{fact.get('n')}"


def _address(fact: Mapping[str, Any]) -> str:
    """The key of one declared file, its declaration. A fact an older checkpoint kept without one stays under its
    path, as that checkpoint's receipts do."""
    return str(fact.get("address") or fact["path"])


def note_files(slot: Any, facts: Any, source: str = "") -> None:
    """Register one owner message's files where its contribution is noted (``attachment_manifest``); ``source``
    names that message (its row address). Equal files that share a staged copy stay apart; only the same file of the
    same addressed message, noted again, adds none."""
    files = facts.get("_files") if isinstance(facts, Mapping) else None
    if slot is None or not files:
        return
    held = getattr(slot, "_attachment_files", None)
    if not isinstance(held, dict):
        held = slot._attachment_files = {}
    message = source = str(source or "") or f"message:{secrets.token_hex(6)}"
    known = {_declaration(fact) for fact in held.values()}
    new = [{**fact, "source": source} for fact in files if isinstance(fact, dict) and fact.get("path")]
    new = [fact for fact in new if _declaration(fact) not in known]
    numbers = {fact.get("n") for fact in held.values() if fact.get("message") == message}
    if any(fact.get("n") in numbers for fact in new):
        message = f"{message}#{secrets.token_hex(4)}"  # two messages under one address still number apart
    for fact in new:
        address = _declaration(fact)
        held[address] = {**fact, "address": address, "message": message}


def note_owner_message(slot: Any, row: Any, form: str, facts: Any = None, *, source: str = "",
                       owner_words: bool = True) -> None:
    """Note what one delivered owner message brought: its words, and its files both as the row's contribution and
    for its answer's access rows (``note_files``)."""
    from ouroboros.context_assembly_trace import note_contribution

    if owner_words:
        note_contribution(slot, row, "owner_input", form=form, source=source)
    if facts:
        note_contribution(slot, row, "attachment_manifest", observation=facts, source=source)
        note_files(slot, facts, source)


def _record(state: dict, address: str, *, got: str = "", lost: Optional[str] = None) -> None:
    """One answered request's event for a file: its original carried to ``got``, or ``lost`` (a reason code, "" for
    none known) where it did not go; the latest event decides, the earlier recipients stay known."""
    seen = state.setdefault("seen", {}).setdefault(address, {})
    state["current"].append(address)
    if lost is None:
        models = seen.setdefault("got", [])
        if got in models:
            models.remove(got)
        models.append(got)  # the latest recipient last
        del models[:-_MAX_GOT]
        seen["last"] = "got"
    else:
        seen.update(lost=lost, last="lost")


def _public_model(value: Any) -> str:
    """The model part of a route (``provider_models.parse_model_route``): no connection, engine or source name."""
    text = str(value or "").strip()
    try:
        from ouroboros.provider_models import parse_model_route

        text = parse_model_route(text).model or text
    except Exception:
        text = text.rpartition("::")[2]
    return model_label(text.rpartition("=")[2])  # ``source=model`` of a Claudexor route


def _recipient(capture: Any, call: Mapping[str, Any]) -> Optional[str]:
    """Whom the answering attempt reached, by ``call``, that attempt's own record: the recipient a Claudexor reply
    proved, "" where it proved none (the answer stands, what it saw is unknown). ``None`` on every other route, whose
    accepted request is itself the proof."""
    if (getattr(capture, "provider", "") or call.get("physical_provider") or call.get("provider")) != "claudexor":
        return None
    receipt = call.get("media_recipient")
    return str(receipt.get("key") or "") if isinstance(receipt, Mapping) else ""


def note_answered_request(slot: Any, messages: Any, usage: Any, *, capture: Any = ...) -> None:
    """At an answered Main request, before ``settle_media_seen`` consumes its media projection: which registered
    images its physical candidate carried, what its send copies put in the place of the others, which media it
    carried as bytes or as a note. ``capture``: that attempt, the round's own unless passed; ``None`` proves
    nothing. Never raises."""
    if slot is None or not isinstance(usage, dict) or not isinstance(messages, list):
        return
    try:
        pending = getattr(slot, "_attachment_files", None) or {}
        state = usage.get(KEY)
        if not isinstance(state, dict):
            if not pending:
                return
            state = usage[KEY] = {}
        files = state["files"] = _declared(state.get("files"), pending)
        slot._attachment_files = {}
        if not files:
            return
        capture = getattr(slot, "_usable_main_capture", None) if capture is ... else capture
        call = usage.get("_last_llm_call_meta") or {}
        attempt = getattr(capture, "attempt_id", None)
        matched_call = call if attempt and call.get("physical_attempt_id") == attempt else {}
        recipient, reported = _recipient(capture, matched_call), matched_call.get("reported_model")
        state["by"] = by = _public_model(reported or getattr(capture, "model", ""))
        state["tools"], state["receipts"], state["sent"], state["current"] = {}, {}, {}, []
        state["path"] = proof = _paths_on_wire(slot, capture, messages, files)
        _note_images(slot, messages, state, files, capture, recipient, by, proof)
        _note_media(usage, state, files, capture, recipient, by)
        for address, seen in state.get("seen", {}).items():
            if address not in state["current"] and seen.get("last") in {"got", "lost"}:
                seen["last"] = "unknown"  # no receipt for this occurrence in the request that answered
    except Exception:
        log.debug("attachment access: answered request not observed", exc_info=True)


def _paths_on_wire(slot: Any, capture: Any, messages: list, files: dict) -> list[str]:
    """Credit a path only if its exact host-rendered input block is in this response's sealed send.

    Merely registering the file, or matching a different row with the same name, does not survive trimming.
    A wire that cannot prove the text leaves it unknown. Paths and source atom values stay private.
    """
    ref, attempt = getattr(capture, "candidate_manifest_ref", None), getattr(capture, "attempt_id", None)
    if not ref or not attempt:
        return []
    from pathlib import Path

    from ouroboros.context_compaction import WIRE_TEXT_TYPES, _source_atoms
    from ouroboros.model_send_seal import EXPOSURE_ATOMS_BASIS
    from ouroboros.observability import read_call_manifest_ref
    from ouroboros.tools.vision_media import MEDIA_REF_KEY

    atoms = {}
    for root in dict.fromkeys(getattr(slot, name, None) for name in ("budget_drive_root", "drive_root")):
        if root is None:
            continue
        try:
            record = read_call_manifest_ref(Path(root), ref, task_id=slot.task_id,
                                            call_types=("physical_llm_candidate",))
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            continue
        if (record.get("model_send_seal") or {}).get("attempt_id") == attempt \
                and record.get("exposure_atoms_basis") == EXPOSURE_ATOMS_BASIS:
            atoms = record.get("exposure_atoms") or {}
            break
    if not atoms:
        return []
    counts: Counter = Counter()
    matched: Dict[str, str] = {}
    path_lines: dict[str, str] = {}
    for address, fact in files.items():
        if line := fact.get("path_line"):
            path_lines[line] = "" if line in path_lines else address  # a shared spelling cannot witness either file
    for row in messages:
        if not isinstance(row, Mapping) or row.get("role") != "user":
            continue
        content = row.get("content")
        for block in content if isinstance(content, list) else ({"type": "text", "text": content},):
            if not isinstance(block, Mapping) or block.get("type") not in WIRE_TEXT_TYPES:
                continue
            text = block.get("text")
            if not isinstance(text, str) or not text:
                continue
            atom, = _source_atoms([{"role": "user", "content": text}])
            counts[atom] += 1
            if "status=staged, ordinal=" in text:
                matched.update((address, atom) for line in text.splitlines() if (address := path_lines.get(line)))
            ref = block.get(MEDIA_REF_KEY)
            path = ref.get("path") if isinstance(ref, Mapping) else block.get("_source_path")
            if len(named := _match({"path": _real(path)}, files)) == 1:  # a shared copy's path names no one file
                matched[named[0]] = atom
    return [address for address, atom in matched.items() if counts[atom] == 1 and atoms.get(atom) == 1]


def _new_forms(slot: Any) -> Dict[str, str]:
    """What the send copies noted since the previous answered request put in an image's place
    (``context_assembly_trace.note_image_projection``), by the exact source path.
    Projection may have tried a form before the adopted dispatch, so this supplies only a reason."""
    notes = getattr(slot, "_context_image_projections", None) or {}
    seen = getattr(slot, "_attachment_projections_seen", None) or {}
    forms = {}
    for key, held in list(notes.items()):
        block, form = held if isinstance(held, tuple) and len(held) == 2 else (None, "")
        if seen.get(key) is not block and isinstance(block, dict) and form and (path := _real(block.get("_source_path"))):
            forms[path] = str(form)
    slot._attachment_projections_seen = {key: held[0] for key, held in notes.items() if isinstance(held, tuple)}
    return forms


def _image_form(block: dict, fact: Mapping[str, Any]) -> str:
    if form := block.get("_attachment_image"):
        return str(form)
    source_sha = str(fact.get("sha256") or "")
    if not _SHA256.fullmatch(source_sha):
        return "original"  # old records without a captured checksum retain their existing image evidence
    from base64 import b64decode
    from hashlib import sha256
    from ouroboros.vision_routing import _image_url_from_block

    # An unstamped restored block may itself be a conversion. Use its kept bytes, not its path or a second read.
    before, marker, data = _image_url_from_block(block).partition(";base64,")
    if not before.startswith("data:") or not marker:
        return ""
    try:
        return "original" if sha256(b64decode(data, validate=True)).hexdigest() == source_sha else ""
    except ValueError:
        return ""


def _pictured(block: Mapping[str, Any], files: Mapping[str, Any]) -> List[str]:
    """The declared files a picture part may show, "" where it is none of them. ``_source_path`` of a viewed file is its
    retained copy, for the next view; ``_admitted_path`` is the file, any one declared there. A part the assembly placed
    is of a file whose pixels it placed (``digests``)."""
    viewed = block.get("_admitted_path")
    named = _match({"path": _real(viewed or block.get("_source_path")), "sha256": block.get("_source_sha256")}, files)
    placed = [] if viewed else [address for address in named if files[address].get("digests")]
    return placed or named or [""]


def _note_images(slot: Any, messages: list, state: dict, files: dict, capture: Any, recipient: Optional[str], by: str,
                 proof: list) -> None:
    from ouroboros.context_assembly_trace import converted_image_input
    from ouroboros.tools.view_media import picture_source
    from ouroboros.vision_routing import _image_digest, candidate_images

    forms = _new_forms(slot)  # its snapshot moves at every answered request
    carried = candidate_images(capture)
    if carried is None:
        return
    pixels: Dict[str, list] = {}
    prepared = converted_image_input(getattr(capture, "physical_context", None))
    blocks = prepared or (block for row in messages if isinstance(row, dict) and isinstance(row.get("content"), list)
                          for block in row["content"] if isinstance(block, dict) and block.get("type") in _IMAGE_TYPES)
    for block in blocks:
        if (digest := _image_digest(block)) in carried:
            pixels.setdefault(digest, []).append(block)
    shown: set[str] = set()
    for blocks in pixels.values():
        named = dict.fromkeys(address for block in blocks for address in _pictured(block, files))
        held = [address for address in named if address and files[address].get("kind") == "image"]
        shown.update(held)
        # One digest of two occurrences cannot establish which reached this request; a reply that proved no recipient,
        # whom it reached.
        sole = held and len(named) == 1 and recipient != ""
        formed = {_image_form(block, files[held[0]]) for block in blocks} if sole else set()
        if "original" in formed:
            _record(state, held[0], got=by)
        elif why := next((_PREPARED_IMAGES[form] for form in ("recovered", "prepared") if form in formed), ""):
            _give(state["sent"], held, {"by": by, "access": "sample", "why": why})
        else:
            _give(state["sent"], held, _UNKNOWN)
        for block in blocks:  # a frame or a page is a part of the file it was cut from
            if cut := picture_source(block):
                obs = _observation({**cut, "by": by}, other=False)
                if why := _PREPARED_IMAGES.get(block.get("_attachment_image")):
                    obs["why"] = why
                _credit(state["sent"], obs, files, proven=recipient != "")
    for path, form in forms.items():
        for address in _pictured({"_source_path": path}, files):
            if (address in proof and address not in shown and files[address].get("kind") == "image"
                    and carried.isdisjoint(files[address].get("digests", ()))):
                _record(state, address, lost=form)  # no block with its pixels survived


def _note_media(usage: dict, state: dict, files: dict, capture: Any, recipient: Optional[str], by: str) -> None:
    projection = usage.get("_media_projection")  # ``vision_media.project_media_originals``: this request's copy
    parts = projection.get("parts") if isinstance(projection, Mapping) else None
    if not getattr(capture, "attempt_id", None) or not isinstance(parts, Mapping):
        return
    from ouroboros.tools.vision_media import MEDIA_MAX_BYTES
    from ouroboros.vision_routing import candidate_images

    pixels = candidate_images(capture) or frozenset()
    owners = Counter(fact.get("occ") for fact in files.values())

    def proven(rep: Mapping[str, Any], known: Any = None) -> bool:
        key = rep.get("bytes")
        digest = rep.get("image_digest")
        known = known or (recipient != "" if rep.get("kind") == "image" else recipient in (None, key))
        return bool(key and known and (not digest or digest in pixels))

    withheld = usage.get("_media_withheld") or {}
    for address, fact in files.items():
        if not isinstance(rep := parts.get(fact.get("occ") or ""), Mapping):
            continue
        if "bytes" in rep:
            if proven(rep) and owners[fact["occ"]] == 1:  # one original two messages declare: whose it was is unknown
                _record(state, address, got=by)
        elif rep.get("carried") or not rep.get("historical"):  # a restored history's note settles nothing
            code = rep.get("reason_code")
            if code == "earlier_delivery":
                continue  # only this record's settled earlier observations prove earlier delivery
            if fact.get("unsent"):
                continue  # assembly knows the reason, not whether the path was on this request
            reason = str(withheld.get(fact["occ"]) or "")  # compatibility with an older projected note
            _record(state, address, lost=(
                code if isinstance(code, str) and _CODE.fullmatch(code) else
                "request_too_large" if reason.startswith("with it the request would exceed the context window") else
                "media_refused" if reason else
                "over_request_limit" if int(fact.get("size") or 0) > MEDIA_MAX_BYTES else ""))
    sent = state.setdefault("sent", {})
    for rep in parts.values():  # only proven delivered tool media credit their original source; else it is unknown
        source = rep.get("tool_source") if isinstance(rep, Mapping) and proven(rep, recipient == "") else None
        if isinstance(source, Mapping) and str(source.get("access") or "") in DELIVERED:
            obs = _observation({**source, "by": by}, other=False)
            if why := _PREPARED_IMAGES.get(rep.get("image_form")):
                obs.update(access="sample", why=why)
            if obs["access"] == "read" and not obs.get("part"):
                obs["whole"] = True  # an explicit view_media of the original, not a local cut
            _credit(sent, obs, files, proven=recipient != "")


def _mentions(value: Any, files: Mapping[str, Any]) -> List[str]:
    """Only an argument with this file's full or staged path suggests an unconfirmed read. Never positive proof."""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return [address for address, fact in files.items()
            if (path := fact["path"]) in text or json.dumps(path)[1:-1] in text
            or re.search(r"(?<![\w./\\-])" + re.escape(f"attachments/{PurePath(path).name}") + r"(?![\w./\\-])", text)]


def _result_keys(row: Mapping[str, Any]) -> tuple[tuple, Any]:
    """The call an exposed result answers: its host invocation, since a provider may reuse its call ids, and that id
    for a call saved without one; then the whole receipt its record keeps of a cut one. A row changed since, or of a
    call that never ran, answers none."""
    from ouroboros.tool_result_record import read_tool_result_record, result_invocation_id

    record = read_tool_result_record(row)
    if record["state"] != "recorded" and record.get("reason") not in ("record_missing", "invocation_unrecorded"):
        return (), None
    return (result_invocation_id(row), str(row.get("tool_call_id") or "")), record.get("attachment_delivered")


def note_exposed_exchanges(slot: Any, usage: Any, *, observation: Any = None) -> None:
    """After ``record_context_view``: the tool exchanges this request's accepted exposure carried whole, each result
    under the call it answers (``_result_keys``). Without a proven exposure nothing moves. ``observation``: a forced
    request's own, which no view records. Never raises."""
    try:
        state = usage.get(KEY) if isinstance(usage, dict) else None
        files = state.get("files") if isinstance(state, dict) else None
        observation = getattr(slot, "_last_context_observation", None) if observation is None else observation
        if not files or not isinstance(observation, Mapping) or not (
                observation.get("physical_source_status") == "observed_projection"
                or observation.get("exposure_basis") == "live_delivered_rows"):
            return
        observed = observation.get("messages")
        if not isinstance(observed, list):
            return
        from ouroboros.context_compaction import _unit_from_slice

        exposed = {(ref.get("unit_id"), ref.get("raw_sha256")) for ref in observation.get("exposed_units") or ()
                   if isinstance(ref, Mapping)}
        repeated = Counter(str(row.get("tool_call_id") or "") for row in observed
                           if isinstance(row, dict) and row.get("role") == "tool")
        tools, by = state.setdefault("tools", {}), str(state.get("by") or "")
        index = 0
        while index < len(observed):
            row = observed[index]
            calls = row.get("tool_calls") if isinstance(row, dict) and row.get("role") == "assistant" else None
            end = index
            while calls and end + 1 < len(observed) and isinstance(observed[end + 1], dict) \
                    and observed[end + 1].get("role") == "tool":
                end += 1
            unit = _unit_from_slice(observed, index, end, trace_refs_by_tool_call_id={}) if end > index else None
            if unit is not None and (unit.unit_id, unit.raw_sha256) in exposed:
                for result in observed[index + 1:end + 1]:
                    keys, receipt = _result_keys(result)
                    keys = [key for key in keys if key and repeated[key] < 2]  # an id two rows share names neither
                    tools.update((key, by) for key in keys)
                    if keys and receipt:
                        state.setdefault("receipts", {})[keys[0]] = receipt
            index = end + 1
    except Exception:
        log.debug("attachment access: exchanges not observed", exc_info=True)


def observe_forced_answer(slot: Any, messages: Any, usage: Any, capture: Any) -> None:
    """A forced wrap-up's answered request, outside ``loop._record_transcript_prefix``: what that very request
    (``capture``) carried, held on ``slot`` beside the last round's record; then its media settle as a round's do.
    The keyed answers it writes read this record (``owner_delivery.work_reply_attachment_meta``); its final takes it
    only for its own words (``answer_by_forced``): an earlier answer that goes out keeps its own."""
    try:
        state, pending = usage.get(KEY) or {}, getattr(slot, "_attachment_files", None)
        if pending or state.get("files"):
            from ouroboros.model_send_seal import read_context_observation_exposure

            own = {**usage, KEY: {key: copy.deepcopy(value) for key, value in state.items()
                                  if key not in ("tools", "receipts", "sent", "current", "path")}}  # one request's
            note_answered_request(slot, messages, own, capture=capture)
            slot._attachment_files = pending  # an earlier answer may still be the one that goes out
            slot._forced_attachment_access = own[KEY]
            ref = getattr(capture, "candidate_manifest_ref", None)
            if ref and (proof := read_context_observation_exposure(slot, messages, ref)):
                note_exposed_exchanges(slot, own, observation={
                    "messages": messages, "exposed_units": proof[1], "physical_source_status": "observed_projection"})
    except Exception:
        log.debug("attachment access: forced answer not observed", exc_info=True)
    from ouroboros.tools.vision_media import settle_media_seen

    settle_media_seen(usage, slot, messages)


def answer_by_forced(slot: Any, usage: dict, answer: Any) -> None:
    """The forced reply's own words are the ``answer``: its request's record replaces the last round's, and it is the
    one that answer keeps."""
    if isinstance(own := getattr(slot, "_forced_attachment_access", None), dict):
        usage[KEY] = own
    if answer is not None:
        answer.file_receipt = file_receipt(slot)


def observe_delivered(ctx: Any, *, source_path: str = "", source_sha256: str = "", access: str, by: str,
                      coverage: Any = None, reason_code: str = "") -> None:
    """A producer's settled physical input of one owner attachment, kept in memory on the tool context. Call it
    only where an accepted request carried the artifact, or a separate accepted read (Vision) returned. ``by``:
    ``"main"`` (the model of the accepted Main request) or the recipient's label; ``coverage``:
    ``{"pages": "3,5-6", "of": 20}``, ``{"from_sec": 0, "to_sec": 4.5, "frames": 12, "sound": True}`` or
    ``{"percent": 40}``; ``reason_code``: a snake_case reason. Matched at the answer by exact staged path."""
    try:
        if ctx is None or access not in ACCESS:
            return
        held = getattr(ctx, "_attachment_observed", None)
        if not isinstance(held, list):
            held = ctx._attachment_observed = []
        main = str(by or "").strip().lower() == "main"
        recipient = getattr(getattr(ctx, "_usable_main_capture", None), "model", "") if main else by
        recipient = _public_model(recipient)
        held.append(_observation({"source_path": source_path, "source_sha256": source_sha256, "access": access,
                                  "by": recipient, "coverage": coverage, "reason_code": reason_code},
                                 other=not main))
    except Exception:
        log.debug("attachment access: observation dropped", exc_info=True)


def _observation(raw: Mapping[str, Any], *, other: bool) -> Dict[str, Any]:
    obs: Dict[str, Any] = {"path": _real(raw.get("source_path")), "sha256": str(raw.get("source_sha256") or ""),
                           "access": str(raw.get("access") or "")}
    if by := _public_model(raw.get("by")):
        obs["by"] = by
    if other and obs["access"] in DELIVERED:
        obs["other"] = True  # another model's accepted read; its failure claims nothing for the one that answered
    if part := part_of(coverage := raw.get("coverage")):
        if output := coverage.get("output"):  # a still no time tells from another (``view_media.cut_source``)
            part["outputs"] = [str(output)]
        obs["part"] = part
    if isinstance(code := raw.get("reason_code"), str) and _CODE.fullmatch(code):
        obs["why"] = code
    return obs


def _match(obs: Mapping[str, Any], files: Mapping[str, Any]) -> List[str]:
    """The files declared at the observed staged path, several where they share that copy; a digest only checks
    integrity. An unaddressed copy claims nothing."""
    sha, path = obs.get("sha256"), str(obs.get("path") or "")
    return [address for address, fact in files.items() if path and fact.get("path") == path
            and (not sha or not fact.get("sha256") or fact["sha256"] == sha)]


def _give(held: Dict[str, List[dict]], addresses: Iterable[str], item: Mapping[str, Any]) -> None:
    for address in addresses:
        if item not in (items := held.setdefault(address, [])):
            items.append(dict(item))


def _credit(held: Dict[str, List[dict]], obs: Mapping[str, Any], files: Mapping[str, Any], *,
            proven: bool = True) -> List[str]:
    """Give a path's observation to the one file declared there. Unproven, or where several declared files share that
    copy, it leaves each of them unknown. Returns the files it names."""
    named = _match(obs, files)
    _give(held, named, obs if proven and len(named) == 1 else _UNKNOWN)
    return named


def answered_occurrences(usage: Mapping[str, Any], facts: Iterable[Mapping[str, Any]]) -> set:
    """The originals an answer to these files retires (``vision_media.mark_media_answered``): each file's own and
    every carried read of that staged file or of a cut from it (its ``source``), one copy for all who declare it. A
    read no answered request carried is not among them."""
    facts = list(facts)
    files = {fact["path"]: fact for fact in facts if fact.get("path")}
    return {fact["occ"] for fact in facts if fact.get("occ")} | {
        occ for occ, item in (usage.get("_media_seen") or {}).items() if (source := item.get("source"))
        and _match({"path": _real(source.get("source_path")), "sha256": source.get("source_sha256")}, files)}


def _tool_evidence(llm_trace: Any, files: Mapping[str, Any], state: Mapping[str, Any]) -> Dict[str, List[dict]]:
    """What successful tool calls settle, by file. A read whose exchange no accepted exposure proved whole, a
    receipt of the answering request no exposure proved, and any other call naming the file: ``unknown``. A call is
    its host invocation (``_result_keys``); one saved without it, a provider id no other call used."""
    found: Dict[str, List[dict]] = {}
    reads: Dict[tuple, List[Mapping[str, Any]]] = {}
    carried = state.get("tools") or {}
    calls = llm_trace.get("tool_calls") if isinstance(llm_trace, Mapping) else None
    calls = [call for call in calls if isinstance(call, Mapping)] if isinstance(calls, list) else []
    uses = Counter(str(call.get("tool_call_id") or "") for call in calls)
    for call in calls:
        if call.get("is_error"):
            continue
        touched = set(_mentions(call.get("args"), files))
        meta = call.get("tool_result_meta") if isinstance(call.get("tool_result_meta"), Mapping) else {}
        call_id = str(call.get("tool_call_id") or "")
        key = str(call.get("invocation_id") or (call_id if uses[call_id] == 1 else ""))
        proven, by = key in carried, str(carried.get(key) or "")
        view = meta.get("read_view") if isinstance(meta.get("read_view"), Mapping) else None
        proven = proven and not call.get("result_partial")
        if view and (named := _match({"path": _real(view.get("target"))}, files)):
            # ``source_revision``: the raw bytes of the same open as the view's text; a changed file proves nothing
            same = _match({"path": _real(view.get("target")), "sha256": view.get("source_revision")}, files)
            if proven and len(named) == len(same) == 1:
                reads.setdefault((*named, by), []).append(view)
            else:
                _give(found, named, _UNKNOWN)
            touched.difference_update(named)
        receipts = (state.get("receipts") or {}).get(key) or meta.get("attachment_delivered")  # whole, or published
        for raw in receipts if isinstance(receipts, list) else [receipts] if isinstance(receipts, Mapping) else ():
            if not isinstance(raw, Mapping):
                continue
            other = raw.get("other") is True or str(raw.get("by") or "").strip().lower() not in ("", "main")
            obs = _observation({**raw, **({} if other else {"by": by})}, other=other)
            if obs["access"] in ACCESS:
                touched.difference_update(_credit(found, obs, files, proven=other or proven))
        _give(found, touched, _UNKNOWN)
    for (address, by), views in reads.items():
        found.setdefault(address, []).extend(_read(views, by))
    return found


def _read(views: Iterable[Mapping[str, Any]], by: str) -> List[Dict[str, Any]]:
    """What proven read_file windows of one file add up to, for each text they showed: ``complete_sha256`` is that
    normalized text's own digest, never the staged bytes'. Only a nonempty span inside the text counts, so an empty
    file or a window past the end confirms nothing."""
    read: Dict[str, Any] = {"access": "read", **({"by": by} if by else {})}
    texts: Dict[tuple, list] = {}
    for view in views:
        start, end, whole = (view.get(key) for key in ("source_start_char", "source_end_char", "complete_chars"))
        digest = view.get("complete_sha256")
        if (all(type(value) is int for value in (start, end, whole)) and 0 <= start < end <= whole
                and isinstance(digest, str) and _SHA256.fullmatch(digest)):
            texts.setdefault((digest, whole), []).append((start, end))
    found = []
    for (_digest, whole), spans in texts.items():
        seen = sum(end - start for start, end in _union(spans))
        found.append({**read, "whole": True} if seen >= whole else
                     {**read, "part": {"percent": max(1, min(99, round(100 * seen / whole)))}})
    return found or [{"access": "unknown"}]


def _fallback(fact: Mapping[str, Any], path_seen: bool) -> Dict[str, Any]:
    """A known assembly limit can explain a gap, but cannot itself attest that the path reached the wire."""
    access = "path" if path_seen else "unknown"
    if why := fact.get("unsent") or _DECIDED.get(str(fact.get("decision") or "")):
        return {"access": access, "why": why}
    if fact.get("digests") or fact.get("occ") or fact.get("decision") == "prepared_pixels":
        return {"access": "unknown"}
    if fact.get("kind") in ("video", "audio", "pdf") and fact.get("decision") == "media_original":
        from ouroboros.tools.vision_media import MEDIA_MAX_BYTES

        return {"access": access, **({"why": "over_request_limit"} if int(fact.get("size") or 0) > MEDIA_MAX_BYTES
                                     else {})}
    return {"access": access}


def _rank(item: Mapping[str, Any]) -> int:
    """What a model received for this answer comes first: the answering one's, whole before part, then another's. Only
    then what an earlier request or attempt (``past``) received, the answering model's first; then the rest."""
    access = str(item.get("access"))
    if access in DELIVERED:
        if item.get("later") or item.get("past"):
            return 5 if item.get("other") else 4
        return (2 if item.get("other") else 0) + (access != "original" and not item.get("whole"))
    if access == "unknown" and item.get("why") == "earlier_delivery":
        return 7 if item.get("part") else 6  # proven earlier views tell more than an unconfirmed read or unopened path
    return {"path": 8, "omitted": 9}.get(access, 10)


def _union(spans: Iterable[tuple]) -> List[List[int]]:
    """What half-open intervals cover together, touching ones joined; an empty one covers nothing."""
    joined: List[List[int]] = []
    for start, end in sorted(spans):
        if start >= end:
            continue
        if joined and start <= joined[-1][1]:
            joined[-1][1] = max(joined[-1][1], end)
        else:
            joined.append([start, end])
    return joined


def _joins(item: Mapping[str, Any]) -> bool:
    """A delivered cut, or the text of named pages: parts of one file that add up."""
    return item.get("access") == "sample" or (
        item.get("access") == "read" and not item.get("whole") and bool((item.get("part") or {}).get("pages")))


def _combined_parts(parts: Iterable[Mapping[str, Any]]) -> dict:
    """Multiple delivered pieces are not a continuous interval. Combine page ranges, stills by their exact times and
    stills without one by their outputs; show each distinct clip or sound span separately, with its own available
    tracks. Nothing is cut here."""
    pieces: list[dict] = []
    pages: Dict[int, list] = {}
    times: set = set()
    outputs: set = set()
    for item in parts:
        for part in item.get("pieces", (item,)):
            if part.get("pages") and not part.get("more"):  # a shortened list cannot be joined: it stays apart
                bounds = (group.partition("-") for group in part["pages"].split(","))
                pages.setdefault(part.get("of", 0), []).extend(
                    (int(first), int(last or first) + 1) for first, _, last in bounds)
            elif (part.get("times_sec") or part.get("outputs")) and not part.get("sound") and "from_sec" not in part:
                times.update(part.get("times_sec", ()))
                outputs.update(part.get("outputs", ()))
            elif part and part not in pieces:
                pieces.append(dict(part))
    for total, spans in pages.items():
        if groups := [str(first) if end == first + 1 else f"{first}-{end - 1}" for first, end in _union(spans)]:
            pieces.append({"pages": ",".join(groups), **({"of": total} if total else {})})
    if times:
        pieces.append({"frames": len(times), "times_sec": sorted(times)})
    if outputs:
        pieces.append({"frames": len(outputs), "outputs": sorted(outputs)})
    return {"pieces": pieces} if len(pieces) > 1 else (pieces[0] if pieces else {})


def _carried(seen: Mapping[str, Any], last: str) -> Optional[Dict[str, Any]]:
    """What the answered requests that observed a file's own original say, the latest deciding."""
    got = [str(model) for model in seen.get("got") or ()]
    if seen.get("last") == "got" and got:
        return {"access": "original", **({"by": got[-1]} if got[-1] else {})}
    if seen.get("last") == "unknown" and got:
        return {"access": "unknown", "why": "earlier_delivery", **({"by": got[-1]} if got[-1] else {})}
    if seen.get("last") != "lost":
        return None
    why = {"why": str(seen["lost"])} if seen.get("lost") else {}
    if last and last in got:
        return {"access": "original", "by": last, "later": True, **why}
    if got and got[-1]:
        return {"access": "original", "by": got[-1], "other": True, "later": True, **why}
    if got:  # an earlier accepted response carried it to a model this record does not name
        return {"access": "original", "later": True, **why}
    return {"access": "omitted", **why}


def _file_row(fact: Mapping[str, Any], state: Mapping[str, Any], evidence: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    address, found, last = _address(fact), [dict(item) for item in evidence], str(state.get("by") or "")
    found.extend(dict(item) for item in ((state.get("sent") or {}).get(address) or ()))
    for item in found:  # a model that received it but did not answer is another model than the one that did
        if item.get("access") in DELIVERED and item.get("by") and last and item["by"] != last:
            item["other"] = True
    if own := _carried((state.get("seen") or {}).get(address) or {}, last):
        found.append(own)
    if not found:
        found.append(_fallback(fact, address in (state.get("path") or ())))
    best = min(found, key=_rank)
    if _joins(best):
        same = [item for item in found if _joins(item) and item.get("by") == best.get("by")
                and bool(item.get("other")) == bool(best.get("other"))]
        best = {**best, "part": _combined_parts(item.get("part") or {} for item in same)}
        if any(item["access"] == "sample" for item in same):
            best["access"] = "sample"  # some of its pages as pictures, beside the text of others
    row = {"n": int(fact["n"]), "name": str(fact["name"]), "kind": str(fact["kind"]), "access": str(best["access"])}
    for key in ("whole", "by", "other", "later", "part", "why"):
        if best.get(key) not in (None, "", False, {}):
            row[key] = best[key]
    if (limit := _limit(row.get("why"))) is not None:
        row["limit"] = limit
    return row


def _limit(why: Any) -> Optional[int]:
    """The number a reason's phrase names, read from its owner."""
    if why == "image_count_limit":
        from ouroboros.context_budget import MAX_LIVE_IMAGE_BLOCKS

        return int(MAX_LIVE_IMAGE_BLOCKS)
    if why == "over_request_limit":
        from ouroboros.tools.vision_media import MEDIA_MAX_BYTES

        return MEDIA_MAX_BYTES // (1024 * 1024)
    return 8 if why == "image_byte_limit" else None  # ``context._build_attachment_image_blocks``' fixed 8 MiB


def _files_by_address(value: Any) -> dict:
    """Read older checkpoints keyed by path or staged name too; their path is still the occurrence witness."""
    return {_address(fact): fact for fact in value.values() if isinstance(fact, Mapping) and fact.get("path")} \
        if isinstance(value, Mapping) else {}


def _declared(answered: Any, pending: Any) -> dict:
    """The files answered requests knew, an older checkpoint's under the paths its receipts name, then those noted
    since, each under its own declaration. Another message or number at a known path is another file."""
    files = _files_by_address(answered)
    known = {_declaration(fact) for fact in files.values()}
    return {**files, **{address: {**fact, "address": address} for fact in _files_by_address(pending).values()
                        if (address := _declaration(fact)) not in known}}


def earlier_usage(saved: Mapping[str, Any], trace: Any) -> dict:
    """A verified successor keeps its predecessor's file and read evidence, dated by the execution boundary.

    Keep neither the previous attempt's path exposure nor its pending projection. Separate settled reads remain
    separate observations; only the restored transcript/send machinery can establish any new delivery.
    """
    from ouroboros.tools.vision_media import restore_media_seen

    usage: dict = {}
    restore_media_seen(usage, saved)
    if not isinstance(state := saved.get(KEY), Mapping):
        return usage
    files = _files_by_address(state.get("files"))
    earlier = dict(state.get("earlier") or {})
    evidence = _tool_evidence(trace, files, state)
    for address, fact in files.items():
        row = _file_row(fact, state, evidence.get(address, ()))
        if row["access"] in DELIVERED:
            result = {key: row[key] for key in ("access", "by", "whole", "other", "part", "why") if key in row}
            if not row.get("other") or row.get("later"):
                result = {key: result[key] for key in ("by", "part") if key in result}
                result.update(access="unknown", why="earlier_delivery")
            earlier[address] = result
    usage[KEY] = {"files": files, "earlier": earlier, "reported_sources": list(state.get("reported_sources") or ()),
                  "seen": {address: {"got": list(seen["got"]), "last": "unknown"}
                           for address, seen in (state.get("seen") or {}).items() if seen.get("got")}}
    return usage


def _received(state: Mapping[str, Any], llm_trace: Any, files: Mapping[str, Any], observed: Any) -> Dict[str, dict]:
    """Each file's row as one request's record settles it, by address. Nothing is cut here."""
    found = _tool_evidence(llm_trace, files, state)
    for obs in observed or ():
        if isinstance(obs, Mapping):
            _credit(found, obs, files)
    for address, past in (state.get("earlier") or {}).items():
        found.setdefault(address, []).append({**past, "past": True})
    return {address: _file_row(fact, state, found.get(address, ())) for address, fact in files.items()}


def file_receipt(slot: Any) -> Optional[Dict[str, dict]]:
    """What the request whose words are kept now carried of each file it knew, by address. The answer holds it
    (``DeliveryCandidate.file_receipt``; a held response and a refused draft hold theirs), so a final that names those
    words by digest later says what their writer received. ``None``: this run keeps no record to read."""
    usage = getattr(slot, "_accumulated_usage", None)
    if not isinstance(usage, dict):
        return None
    try:
        state = usage.get(KEY) or {}
        files = _files_by_address(state.get("files"))
        return _received(state, getattr(slot, "_execution_trace", None), files,
                         getattr(slot, "_attachment_observed", None)) if files else {}
    except Exception:
        log.debug("attachment access: the answer's record unavailable", exc_info=True)
        return None


CURRENT_FILE_EVIDENCE = object()


def access_rows(usage: Any, llm_trace: Any, ctx: Any, *, source_matches=None,
                receipt=CURRENT_FILE_EVIDENCE) -> List[Dict[str, Any]]:
    usage = usage if isinstance(usage, Mapping) else {}
    state = usage.get(KEY) if isinstance(usage.get(KEY), Mapping) else {}
    known = _declared(state.get("files"), getattr(ctx, "_attachment_files", None))
    files = {address: fact for address, fact in known.items() if source_matches is None
             or source_matches(str(fact.get("source") or fact.get("message") or ""))}
    if not files:
        return []
    if receipt is CURRENT_FILE_EVIDENCE:  # settled among all known files: another message may declare the same copy
        receipt = _received(state, llm_trace, known, getattr(ctx, "_attachment_observed", None))
    elif receipt is None:  # the selected answer's own receipt is unknown, regardless of later reads
        receipt = {}
    messages = dict.fromkeys(str(fact.get("message") or "") for fact in files.values())
    numbers = {message: n for n, message in enumerate(messages, 1)}
    names = Counter(fact.get("name") for fact in files.values())
    rows = []
    for address, fact in files.items():
        row = dict(receipt.get(address) or _file_row(fact, {}, ()))  # a file that came after these words: unknown
        if len(numbers) > 1:
            row["m"] = numbers[str(fact.get("message") or "")]
        if names[fact.get("name")] > 1:
            row["same_name"] = True
        rows.append(row)
    return rows


def answer_meta(task: Any, usage: Any, llm_trace: Any, ctx: Any, *, source_matches=None,
                receipt=CURRENT_FILE_EVIDENCE) -> dict:
    """The answer's non-consuming ``attachment_access`` snapshot, optionally for exact addressed owner sources and from
    the record that answer keeps (``file_receipt``). Presence turns have none; never raises."""
    try:
        from ouroboros.dialogue_provenance import is_presence_task

        if isinstance(task, Mapping) and is_presence_task(task):
            return {}
        rows = stored(access_rows(usage, llm_trace, ctx, source_matches=source_matches, receipt=receipt))
    except Exception:
        log.debug("attachment access: answer rows unavailable", exc_info=True)
        return {}
    return {FIELD: rows} if rows else {}
