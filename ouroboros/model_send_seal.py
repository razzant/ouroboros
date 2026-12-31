"""The runtime invariant ``model-visible ⟺ logged`` for ``model_send``.

The invariant binds exactly one object — the physical candidate payload at the
last host-controlled pre-transport seam (``llm_attempt._candidate_before_dispatch``)
— per the design note ``docs/MODEL_SEND_OBSERVABILITY.md``:

- **Forward** (``sent ⟹ logged``): every physical attempt persists a sealed
  durable record of its exact send copy before dispatch (the ``model_send_seal``
  block of the existing physical-candidate manifest). Explicit audit compares
  its digest to the attempt and reads back CAS bytes. A supplied original
  candidate also permits the exclusion-aware byte comparison
  (:func:`verify_sealed_candidate`); dispatch does no disk read-back.
- **Reverse** (``logged ⟹ accounted``, ``model_send`` records ONLY): a bounded
  fail-soft reconciliation sweep (:func:`reconcile_model_send_seals`) joins every
  seal to exactly one accounting attempt and every seam-dispatched attempt back
  to its seal. Orphans on either side become typed facts, never a repair.
- Everything else leaves the byte domain only through the CLOSED exclusion enum
  below; an undisclosed transformation is by definition a violation. Delegated
  and opaque-SDK lanes never hold the final wire bytes, so they carry the
  disclosed :data:`MODEL_SEND_SEAL_UNOBSERVED` limit instead of a fake seal.

Reuse-first: the seal reuses the existing ``canonical_json_v1`` digests
(``llm_attempt``), the existing CAS/redaction pipeline
(``observability.persist_call``) and the existing attempt ledger — no parallel
serializer, plane, or scheduler is minted here.
"""

from __future__ import annotations

import contextlib
import hashlib
import heapq
import json
import logging
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from ouroboros import call_cards

log = logging.getLogger(__name__)


SEAL_VERSION = 1

# Serializer identity (design note §3.1/§5.4): the ONLY equality basis. Any
# serializer change is a NEW basis string; a reader never re-interprets bytes
# under a different basis.
CANONICAL_BASIS = "canonical_json_v1"

# Closed exclusion enum (design note §4). Anything not named here is IN the
# byte domain by construction.
EXCLUSION_SECRET_REDACTION = "secret_redaction"
EXCLUSION_PROVIDER_NATIVE_CUSTODY = "provider_native_custody"
EXCLUSION_TRANSPORT_ENVELOPE = "transport_envelope"
EXCLUSION_PROVIDER_SIDE_TRANSFORM = "provider_side_transform"
EXCLUSION_CLASSES = frozenset({
    EXCLUSION_SECRET_REDACTION,
    EXCLUSION_PROVIDER_NATIVE_CUSTODY,
    EXCLUSION_TRANSPORT_ENVELOPE,
    EXCLUSION_PROVIDER_SIDE_TRANSFORM,
})

# Lane-level disclosed limit for delegated/harness model calls (agent_session
# executor lanes): the host never holds the final wire bytes there, so their
# accounting rows carry this marker instead of a fabricated seal (same honesty
# pattern as the scope brief's ``read_provenance_expected`` fact).
MODEL_SEND_SEAL_UNOBSERVED = "unobserved"

VIOLATION_EVENT_TYPE = "model_send_invariant_violation"
# One record shape for all failure surfaces (design note §3.4).
VIOLATION_KINDS = (
    "content_divergence", "reconstruction_divergence", "orphan_seal", "unlogged_attempt",
)


def build_model_send_seal(
    *,
    attempt_id: str,
    candidate: Dict[str, Any],
    projected: Any,
    candidate_facts: Dict[str, Any],
    redaction: Any,
    custody_projected: Optional[bool] = None,
) -> Dict[str, Any]:
    """The ``model_send_seal`` block for one physical-candidate manifest.

    ``projected`` is the physical custody projection persist already computed;
    ``redaction`` is the :class:`redaction.RedactionResult` of the CAS write
    (built by ``persist_call`` — the seal discloses the exact redaction
    instances that fired, it never re-runs them). ``custody_projected`` lets the
    caller pass the ``projected != candidate`` fact it already computed for its
    own disclosure flag instead of paying a second tree compare.
    """
    exclusions: List[Dict[str, Any]] = [
        {"class": EXCLUSION_SECRET_REDACTION, "path": str(record.path)}
        for record in getattr(redaction, "records", [])
    ]
    if custody_projected is None:
        custody_projected = projected != candidate
    if custody_projected:
        exclusions.extend(_custody_exclusion_rows(candidate, projected, "$"))
    # Class-level rows (design note §4): the transport adds envelope fields below
    # the seam on every lane, and provider-side transforms are never
    # host-observable — the seam is the LAST host-controlled point, not the last
    # point.
    exclusions.append({"class": EXCLUSION_TRANSPORT_ENVELOPE})
    exclusions.append({"class": EXCLUSION_PROVIDER_SIDE_TRANSFORM})
    return {
        "seal_version": SEAL_VERSION,
        "canonical_basis": str(
            candidate_facts.get("candidate_measurement_kind") or CANONICAL_BASIS
        ),
        "pre_redaction_sha256": str(candidate_facts.get("candidate_raw_sha256") or ""),
        "size_bytes": int(candidate_facts.get("candidate_raw_size_bytes") or 0),
        "attempt_id": str(attempt_id),
        "exclusions": exclusions,
    }


PHYSICAL_EXPOSURE_VERSION = 5  # receipt-bearing prose requires the same ordered visible proof as an exchange

# V2 declares the row basis at preparation. V1 was also written for native
# sends; its atoms alone cannot identify the prepared representation.
EXPOSURE_ATOMS_BASIS = "source_atoms_v2_pre_redaction"
_LEGACY_EXPOSURE_ATOMS_BASIS = "source_atoms_v1_pre_redaction"


def _exposure_atoms_manifest(candidate: Dict[str, Any], *, picture_spans=None) -> Dict[str, Any]:
    """Hash/count identities of the prepared wire rows; empty when the candidate has none. ``picture_spans``: where
    the sender's join put a picture row's parts, each counted by its own range (``llm_local``, #6598)."""
    from ouroboros.context_compaction import UNENCODABLE_SOURCE_ATOM, _source_atoms, physical_message_rows

    messages = physical_message_rows(candidate)
    if not messages:
        return {}

    try:
        atoms = _source_atoms([m for m in messages if isinstance(m, dict)], picture_spans=picture_spans)
    except Exception:  # exposure evidence is additive: never fail the send record over it
        log.debug("exposure atoms unavailable for the prepared candidate", exc_info=True)
        return {}
    atoms = {str(key): int(count) for key, count in atoms.items() if key != UNENCODABLE_SOURCE_ATOM}
    if not atoms:
        return {}
    return {"exposure_atoms": atoms, "exposure_atoms_basis": EXPOSURE_ATOMS_BASIS}


def counted_wire_exposure(candidate, *, responses_spans=None, picture_spans=None):
    """The seal's facts of one counted wire: its atoms and, in its own form, its ordered exchanges."""
    from ouroboros.context_source_view import _ORDERED_TOOL_KEY, exchange_form, ordered_wire_exchanges

    facts = {"exposure_atoms_basis": EXPOSURE_ATOMS_BASIS,
             **_exposure_atoms_manifest(candidate, picture_spans=picture_spans)}
    if facts.get("exposure_atoms"):
        facts[_ORDERED_TOOL_KEY] = {"form": exchange_form(candidate),
                                    "counts": ordered_wire_exchanges(candidate, responses_spans=responses_spans)}
    return facts


def _take_ordered_group(units, ordered, native_known):
    """Each indistinguishable source consumes its own span, or the whole group stays raw. The flat copy of a reply that
    showed more is claimed, so no identical source borrows it, and proves nothing."""
    from collections import Counter

    taken, matched = Counter(), []
    for unit, keys, whole, replay in sorted(units, key=lambda member: member[0] is None):  # an active twin takes last
        key, exact = next(((key, exact) for key, exact in keys if ordered.get(key, 0) > taken[key]), (None, False))
        if key is None:
            return ()
        taken[key] += 1
        if unit is not None and (exact or whole):
            ref = {"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256}
            if replay is not None and not exact:
                ref["replay_field"] = "omitted" if native_known else "unknown"
            matched.append((unit.start, ref))
    ordered.subtract(taken)
    return matched


def prove_shown_units(messages: list, atoms, carriers: dict, *, ordered=None, native_known=True) -> tuple:
    """Match complete shown units. A real send proves every assistant unit by ``ordered``, its whole turns in its own
    form (``counted_wire_exposure``), so no row borrows another's words; host rows, and every row of the live reader,
    which has no order, count their parts. An active native exchange is no unit, yet its copy may be the one sent: as a
    member it claims a copy beside its identical units, and is never proven."""
    from collections import Counter

    from ouroboros.anthropic_native_custody import native_tool_unit_active
    from ouroboros.context_compaction import UNENCODABLE_SOURCE_ATOM, _source_atoms, context_units
    from ouroboros.context_renewal import _protocol_spans
    from ouroboros.context_source_view import exchange_digest, native_exposure, ordered_source_exchanges
    from ouroboros.llm_messages import DISPLAY_KEY, shown_content

    remaining: Counter = Counter({str(key): int(count) for key, count in dict(atoms).items()})
    groups: Dict[tuple, list] = {}
    spans = Counter((ordered or {}).get("counts") or {})

    def member(unit, rows, fields):
        first = rows[0]
        whole, _, replay = native_exposure(first)
        require_order = ordered is not None and first.get("role") == "assistant"
        source, counted_fields, keys = rows, fields, []
        if require_order:
            keys = ordered_source_exchanges(rows, form=ordered.get("form"), native=replay)
            if DISPLAY_KEY in first:
                _source_atoms([first], canonical=True, fields=fields)
                source, counted_fields = [{**first, "content": shown_content(first)}, *rows[1:]], Counter()
        unit_atoms = _source_atoms(source, canonical=True, fields=counted_fields)
        return (require_order, tuple(sorted(unit_atoms.items()))), (unit, keys, whole, replay)

    units = context_units(messages, scope="dialogue")
    covered = {index for unit in units for index in range(unit.start, unit.end + 1)}
    for unit in units:
        group, entry = member(unit, messages[unit.start:unit.end + 1], carriers.setdefault(unit.unit_id, Counter()))
        groups.setdefault(group, []).append(entry)
    active = {}
    for start, end in _protocol_spans(messages).items():
        if start in covered or end == start:
            continue
        try:
            # The episode, not adjacency, binds its result IDs. Intervening dialogue or an image remains its own row;
            # the protected exchange can only reserve a competing copy, never prove itself or that intervening row.
            rows = [messages[start], *(r for r in messages[start + 1:end + 1] if r.get("role") == "tool")]
            if exchange_digest(rows, canonical=True) is not None and native_tool_unit_active(messages, start, end):
                group, entry = member(None, rows, Counter())
                active.setdefault(group, []).append(entry)
        except (AttributeError, KeyError, RecursionError, TypeError, ValueError):
            continue  # a span no reader can encode is no twin of an encodable unit
    for group, entries in active.items():
        if group not in groups:  # only an identical unit can borrow its copy
            continue
        claimed = {key for _, keys, _, _ in groups[group] for key, _ in keys}
        # On an ordered lane only a span with a competing key can take a unit's copy.
        groups[group].extend(entry for entry in entries if not group[0] or claimed & {key for key, _ in entry[1]})
    demand, owners = Counter(), Counter()
    for members in groups.values():
        claims = Counter(key for _, keys, _, _ in members for key in {k for k, _ in keys})
        demand.update(claims)
        owners.update(claims.keys())
    for key in spans.keys() & demand.keys():
        if owners[key] > 1 and spans[key] < demand[key]:
            del spans[key]  # competition across groups; each group checks its own multiplicity atomically
    exposed = []
    for (require_order, shown), units in groups.items():
        if any(key == UNENCODABLE_SOURCE_ATOM for key, _ in shown):
            continue
        if require_order:
            exposed.extend(_take_ordered_group(units, spans, native_known))
            continue
        copies = min((remaining[key] // count for key, count in shown), default=0)
        remaining.subtract({key: count * min(copies, len(units)) for key, count in shown})
        if copies >= len(units):
            exposed.extend((unit.start, {"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256})
                           for unit, _, whole, _ in units if unit is not None and whole)
    return tuple(ref for _, ref in sorted(exposed, key=lambda entry: entry[0]))


def replay_field_exposure(messages: list, atoms, *, known: bool = True, ordered=None, native_known=True) -> tuple:
    """Units this send proved, each naming a prior turn's route-only part it did not plainly replay.

    Such a part never proves or withholds a unit; a shown unit's one ``replay_field`` is ``omitted`` (a part
    absent from this send), ``unbound`` (an identical part of another assistant row, a unit or not, leaves the sent
    copy bound to no one row) or ``unknown`` (this record did not count such parts in the current representation).
    Values stay hashes; no reasoning text is read back."""
    from collections import Counter

    from ouroboros.context_compaction import UNENCODABLE_SOURCE_ATOM, _source_atoms

    carriers: Dict[str, Counter] = {}
    exposed = prove_shown_units(messages, atoms, carriers, ordered=ordered, native_known=native_known)
    total: Counter = Counter()
    for row in messages:
        if isinstance(row, dict) and row.get("role") == "assistant":
            _source_atoms([row], canonical=True, fields=total)

    def state(fields):
        if not known or UNENCODABLE_SOURCE_ATOM in fields:
            return "unknown"
        sent = [int(atoms.get(key, 0)) for key in fields]
        if any(0 < count < total[key] for key, count in zip(fields, sent)):
            return "unbound"
        return "omitted" if 0 in sent else None

    return tuple({**ref, "replay_field": field} if (fields := carriers[ref["unit_id"]]) and (field := state(fields))
                 else ref for ref in exposed)


def _manifest_context_exposure(drive_root, manifest, *, task_id: str, messages: list):
    """Prove complete units from this attempt's identities or its own retained projection."""
    from ouroboros.context_compaction import _source_atoms, physical_message_rows
    from ouroboros.context_source_view import _ORDERED_TOOL_KEY, exchange_form, ordered_wire_exchanges
    from ouroboros.llm_anthropic import (ANTHROPIC_EXPOSURE_BASIS, anthropic_exposed_units,
                                        anthropic_wire_exposure, anthropic_wire_shape)
    from ouroboros.observability import read_blob_ref

    basis = manifest.get("exposure_atoms_basis")
    if basis == ANTHROPIC_EXPOSURE_BASIS:
        blocks = manifest.get("exposure_anthropic_blocks")
        return basis, anthropic_exposed_units(messages, blocks) if isinstance(blocks, list) else ()
    if basis not in (None, EXPOSURE_ATOMS_BASIS, _LEGACY_EXPOSURE_ATOMS_BASIS):
        return None
    atoms, ordered = manifest.get("exposure_atoms"), manifest.get(_ORDERED_TOOL_KEY)
    if basis == EXPOSURE_ATOMS_BASIS and isinstance(atoms, dict) and atoms and isinstance(ordered, dict):
        return basis, replay_field_exposure(messages, atoms, ordered=ordered)

    payload_ref = manifest.get("redacted_projection_ref")
    if not payload_ref and manifest.get("full_payload_redacted") is not False:
        payload_ref = manifest.get("full_payload_ref")
    if not payload_ref:
        return (basis, replay_field_exposure(messages, atoms, ordered={})) if isinstance(atoms, dict) and atoms else None
    payload = read_blob_ref(drive_root, payload_ref, task_id=task_id)
    physical = physical_message_rows(payload)
    if physical is None:
        return None
    rules = (manifest.get("redaction") or {}).get("rules", ())
    exclusions = (manifest.get("model_send_seal") or {}).get("exclusions", ())
    paths = tuple(row["path"] for row in (*rules, *exclusions) if isinstance(row.get("path"), str))
    if anthropic_wire_shape(payload):
        blocks = anthropic_wire_exposure(physical, excluded_paths=paths)
        return "redacted_projection", anthropic_exposed_units(messages, blocks or ())
    carrier = "messages" if "messages" in payload else "input"
    has_atoms = isinstance(atoms, dict) and bool(atoms)
    optional_atoms = atoms if has_atoms else _source_atoms(physical)
    # Retained projections compare only unmasked complete rows. Do not join around a masked result.
    pattern = re.compile(r"^(?:\$\.)?" + carrier + r"\[(\d+)\](?=\.|\[|$)")
    hidden = {int(hit[1]) for path in paths if (hit := pattern.match(path))}
    unavailable = any(path in {"$", carrier, "$." + carrier} for path in paths)
    ordered = {"form": exchange_form(payload), "counts": {} if unavailable else ordered_wire_exchanges(
        {carrier: [None if i in hidden else row for i, row in enumerate(physical)]})}
    return (basis or "prepared_atoms" if has_atoms else "redacted_projection"), replay_field_exposure(
        messages, optional_atoms, known=basis == EXPOSURE_ATOMS_BASIS, ordered=ordered, native_known=carrier != "input")


def read_context_exposure(drive_root, ref, *, task_id: str, messages: list):
    from ouroboros.observability import read_call_manifest_ref

    manifest = read_call_manifest_ref(drive_root, ref, task_id=task_id, call_types=("physical_llm_candidate",))
    return _manifest_context_exposure(drive_root, manifest, task_id=task_id, messages=messages)


def read_context_observation_exposure(ctx, messages, ref, *, source_task_id=None, answered_attempt_id=None):
    """Read this observation's manifest within its existing context roots.

    Only the frozen working-recovery consumer may supply a different task ID.
    The manifest reader still verifies its identity and exact bytes. A fresh usable answer
    may also confirm a child handoff from that manifest's prepared atoms; a restore may not.
    """
    from ouroboros.observability import read_call_manifest_ref

    task_id = ctx.task_id if source_task_id is None else source_task_id
    roots = (getattr(ctx, "budget_drive_root", None), getattr(ctx, "drive_root", None))
    for root in dict.fromkeys(pathlib.Path(root) for root in roots if root is not None):
        try:
            manifest = read_call_manifest_ref(root, ref, task_id=task_id, call_types=("physical_llm_candidate",))
            atoms = manifest.get("exposure_atoms")
            if (source_task_id is None and answered_attempt_id and isinstance(atoms, dict) and atoms
                    and (manifest.get("model_send_seal") or {}).get("attempt_id") == answered_attempt_id):
                from ouroboros.child_result_handoff import observe_answered_request

                observe_answered_request(ctx, atoms, attempt_id=answered_attempt_id)
            if (proof := _manifest_context_exposure(root, manifest, task_id=task_id, messages=messages)) is not None:
                carriers = [b["carrier_sha256"] for b in manifest.get("assembly_source_map") or () if isinstance(b, dict)
                            and b.get("status") == "located" and isinstance(b.get("carrier_sha256"), str)]
                return (*proof, carriers)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            log.debug("Physical context source unavailable", exc_info=True)
    return None


def _matched_governance_file(source: Any, path: str, content: str, carrier: str, start: int,
                             contribution: str, boundary: str) -> Dict[str, Any]:
    if not isinstance(source, (tuple, list)) or len(source) != 4 or source[0] != path:
        return {}
    _, digest, chars, text_sha = source
    if type(chars) is not int or not 0 < chars <= len(content) - start:
        return {}
    end = start + chars
    if ((end < len(content) and not content.startswith(boundary, end))
            or hashlib.sha256(content[start:end].encode("utf-8")).hexdigest() != text_sha):
        return {}
    return {"source_path": path, "source_sha256": digest, "contribution": contribution, "text_sha256": text_sha,
            "normalized_chars": chars, "prepared_text": {"path": carrier, "start_char": start, "end_char": end}}


def _file_trace(candidate: Dict[str, Any], source: Any, bible: Any = None) -> Dict[str, Any]:
    """Verify the captured governance witnesses in the leading prepared system text, before redaction.

    Scope is deliberately narrow. Unsupported layouts and changed content stay unbound; nothing is inferred from
    a heading alone or from today's files. Positions are Unicode characters in prepared text, not JSON offsets.
    """
    messages = candidate.get("messages")
    if not isinstance(messages, list) or not messages:
        return {}
    leading = messages[0]
    if not isinstance(leading, dict) or leading.get("role") != "system":
        return {}
    content = leading.get("content")
    carrier = "$.messages[0].content"
    if isinstance(content, list) and content and isinstance(content[0], dict) and content[0].get("type") == "text":
        content = content[0].get("text")
        carrier += "[0].text"
    if not isinstance(content, str):
        return {}
    separator = "\n\n## BIBLE.md\n\n"
    system = _matched_governance_file(source, "prompts/SYSTEM.md", content, carrier, 0,
                                     "leading_system_prefix", separator)
    if not system:
        return {}
    constitution_start = system["normalized_chars"]
    constitution = (_matched_governance_file(bible, "BIBLE.md", content, carrier, constitution_start + len(separator),
                                             "core_constitution", "\n\n")
                    if content.startswith(separator, constitution_start) else {})
    return {"file_trace": [system, *([constitution] if constitution else [])]}


def persist_physical_candidate(
    drive_root: pathlib.Path,
    *,
    task_id: str,
    attempt_id: str,
    candidate: Dict[str, Any],
    candidate_facts: Dict[str, Any],
) -> Dict[str, Any]:
    """Persist one inspectable post-transform candidate under its attempt id.

    ``candidate_facts`` describe the pre-redaction canonical object. The normal
    ``persist_call`` refs describe the redacted-by-default CAS blob; the two
    digest domains are deliberately labelled rather than equated. Its optional
    governance file witnesses (the capture's prompt and constitution versions) are consumed here, never
    stored: the manifest keeps the verified ``file_trace`` alone.

    The manifest carries the ``model_send_seal`` block (additive key under
    the existing SCHEMA_VERSION object; readers ignore unknown keys), and the
    returned ``manifest_ref`` is stamped ``model_send_seal_version`` so the
    accounting row it lands on names its attempt as seam-sealed — the join key
    the reverse reconciliation sweep enforces. ``observability.py`` keeps the
    compatibility export so existing callers use this same implementation.

    Exposure identities describe the prepared candidate before redaction. An adapter's
    optional ``exposure_facts`` declares an alternate basis; the default is counted rows.
    These facts travel in the manifest only, not in the payload or accounting.
    """
    from ouroboros.anthropic_native_custody import physical_custody_projection
    from ouroboros.observability import persist_call
    from ouroboros.chronicle_lead import delivered_lead_rule
    from ouroboros.context_assembly_trace import prepared_inventory, verified_contributions, verified_layout

    facts = dict(candidate_facts)
    exposure = facts.pop("exposure_facts", None)
    picture_spans = facts.get("picture_spans")  # where the local join put a picture row's parts; the atoms prove each by its range
    if exposure is None:
        exposure = counted_wire_exposure(candidate, picture_spans=picture_spans)
    elif "exposure_anthropic_blocks" in exposure:
        # Child handoff still consumes prepared content atoms, not native fold evidence.
        exposure = {**_exposure_atoms_manifest(candidate, picture_spans=picture_spans), **exposure}
    witness = facts.pop("file_witness", None)  # only what ``_file_trace`` proves of it reaches the manifest
    bible = facts.pop("bible_witness", None)
    assembly_witnesses = facts.pop('assembly_witnesses', ())
    contribution_input = facts.pop('contribution_input', None)
    notice = facts.get('local_notice')  # the local projection's insertion fact; the manifest keeps it for readers
    spans = facts.get('system_spans')  # each block's range in a system message sent as one string; kept the same way
    parts = facts.get('system_parts')  # the sent blocks that hold each system block; kept the same way
    try:
        layout = verified_layout(candidate, assembly_witnesses, notice=notice, spans=spans, parts=parts)
    except Exception:  # only these optional, effect-free projections are guarded
        log.debug('Context assembly observations could not be bound', exc_info=True)
        layout = []
    contributions = None
    if contribution_input is not None:
        try:
            contributions = verified_contributions(candidate, contribution_input, notice=notice,
                                                   joined=facts.get('joined_turns'))  # rows a strict copy made
        except Exception:
            log.debug('Context contribution observations could not be bound', exc_info=True)
            contributions = {'status': 'unavailable'}
    file_trace = _file_trace(candidate, witness, bible)
    try:
        inventory = prepared_inventory(candidate, layout, (contributions or {}).get('entries', ()),
                                       verified_ranges=file_trace.get('file_trace', ()))
    except Exception:
        log.debug('Prepared request inventory unavailable', exc_info=True)
        inventory = {'status': 'unavailable'}
    lead_rule = delivered_lead_rule(candidate, layout, contribution_input[6] if contribution_input else ())
    projected = physical_custody_projection(candidate)
    custody_projected = projected != candidate
    persisted = persist_call(
        drive_root,
        task_id=task_id,
        call_id=attempt_id,
        call_type="physical_llm_candidate",
        payload=projected,
        keep_raw=False,
        manifest={
            "candidate_manifest_kind": "physical_llm_candidate",
            "chronicle_lead_rule": lead_rule,
            "candidate_raw_digest_basis": "canonical_json_v1_pre_redaction",
            "redacted_projection_digest_basis": "observability_json_v1_post_default_redaction_cas",
            "anthropic_native_custody_projected": custody_projected,
            **exposure,
            **facts,
            **file_trace,
            **({'assembly_source_map': layout} if layout else {}),
            **({'prepared_inventory': inventory} if inventory else {}),
            **({'late_contributions': contributions} if contributions is not None else {}),
        },
        finalize_manifest=lambda redacted: {
            "model_send_seal": build_model_send_seal(
                attempt_id=attempt_id,
                candidate=candidate,
                projected=projected,
                candidate_facts=facts,
                redaction=redacted,
                custody_projected=custody_projected,
            ),
        },
    )
    persisted["manifest_ref"] = {
        **persisted["manifest_ref"], "model_send_seal_version": SEAL_VERSION,
        "chronicle_lead_rule": lead_rule,
    }
    return persisted


def _custody_exclusion_rows(
    original: Any, projected: Any, path: str,
) -> List[Dict[str, Any]]:
    """Per-instance ``provider_native_custody`` rows from a structural diff.

    The custody projector (``anthropic_native_custody``) stays the SSOT of what
    leaves the byte domain; this walk only NAMES where it acted, so the two can
    never disagree about the set of excluded sites.
    """
    rows: List[Dict[str, Any]] = []
    if original == projected:
        return rows
    if isinstance(original, dict) and isinstance(projected, dict):
        for key, value in original.items():
            child_path = f"{path}.{key}"
            if key not in projected:
                # A dropped private custody key (replay receipt / consumed list).
                row = {"class": EXCLUSION_PROVIDER_NATIVE_CUSTODY, "path": child_path}
                digest = value.get("content_sha256") if isinstance(value, dict) else None
                if digest:
                    row["opaque_sha256"] = str(digest)
                rows.append(row)
            else:
                rows.extend(_custody_exclusion_rows(value, projected[key], child_path))
        return rows
    if (
        isinstance(original, (list, tuple))
        and isinstance(projected, list)
        and len(original) == len(projected)
    ):
        for idx, (item, twin) in enumerate(zip(original, projected)):
            rows.extend(_custody_exclusion_rows(item, twin, f"{path}[{idx}]"))
        return rows
    # A replaced node: the projection substituted opaque provider content with
    # digest metadata; disclose each digest it minted, or the site alone.
    digests: List[str] = []
    if isinstance(projected, dict):
        from ouroboros.anthropic_native_custody import ANTHROPIC_OPAQUE_PROJECTION_KEY

        for item in projected.get(ANTHROPIC_OPAQUE_PROJECTION_KEY) or []:
            if isinstance(item, dict) and item.get("sha256"):
                digests.append(str(item["sha256"]))
    if digests:
        rows.extend(
            {"class": EXCLUSION_PROVIDER_NATIVE_CUSTODY, "path": path, "opaque_sha256": digest}
            for digest in digests
        )
    else:
        rows.append({"class": EXCLUSION_PROVIDER_NATIVE_CUSTODY, "path": path})
    return rows


def _reconstruct_blob_bytes(candidate: Dict[str, Any]) -> bytes:
    """Apply the SAME exclusion map the persist pipeline applies and serialize
    on the CAS basis (design note §3.2: redaction and custody projection are not
    invertible, so the comparable domain is ``project(W, exclusions)``).

    This composition mirrors ``persist_physical_candidate`` → ``persist_call``
    exactly; the normal-call equality pin in the test suite is the drift
    detector between the two.
    """
    from ouroboros.anthropic_native_custody import (
        observability_custody_projection,
        physical_custody_projection,
    )
    from ouroboros.observability import _json_bytes, redact_projection

    return _json_bytes(
        redact_projection(
            observability_custody_projection(physical_custody_projection(candidate))
        ).value
    )


def _read_blob_bytes(manifest: Any) -> Tuple[Optional[bytes], bool]:
    """(raw CAS bytes, cas_digest_intact) read back from the durable record. ``EvidenceUnavailable``
    propagates: bytes that cannot be located now are left to a later pass, never judged unreadable."""
    from ouroboros.evidence_packs import EvidenceUnavailable, blob_bytes, read_loose_gzip

    ref = manifest.get("full_payload_ref") if isinstance(manifest, dict) else None
    path = pathlib.Path(str((ref or {}).get("path") or ""))
    raw = None
    with contextlib.suppress(Exception):
        raw = read_loose_gzip(path)
    if raw is not None and hashlib.sha256(raw).hexdigest() == str((ref or {}).get("sha256") or ""):
        return raw, True
    try:  # a missing or damaged loose blob: the pack of the root the ref names
        return blob_bytes(path.parents[2], ref, task_id=str(manifest.get("task_id") or "") or None), True
    except EvidenceUnavailable:
        raise
    except Exception:
        return raw, False


def _first_divergent_offset(left: bytes, right: bytes) -> int:
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def violation_fact_path(
    drive_root: pathlib.Path | str, task_id: str, attempt_id: str,
) -> pathlib.Path:
    """The durable twin's beside-the-seal location (survives log rotation with
    its subject). Sanitization mirrors ``observability.write_call_manifest``."""
    from ouroboros.observability import _observability_root

    safe_task = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(task_id or "unknown")).strip("_") or "unknown"
    safe_attempt = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(attempt_id or "unknown")).strip("_") or "unknown"
    return (
        _observability_root(pathlib.Path(drive_root))
        / "calls" / safe_task / f"{safe_attempt}.model_send_violation.json"
    )


def record_model_send_violation(
    drive_root: pathlib.Path | str, fact: Dict[str, Any],
) -> bool:
    """Write one typed violation fact durably: beside the seal AND appended to
    ``events.jsonl`` (design note §3.4). The beside-file is a write-once latch,
    so a repeated sweep can never flood the events plane with the same fact.
    Digests and offsets only — no secret bytes ever enter the fact.
    """
    from ouroboros.utils import append_jsonl, atomic_write_json, utc_now_iso

    path = violation_fact_path(
        drive_root, str(fact.get("task_id") or ""), str(fact.get("attempt_id") or ""),
    )
    if path.exists():
        return False
    payload = {"ts": utc_now_iso(), **fact}
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, payload, trailing_newline=True)
    append_jsonl(pathlib.Path(drive_root) / "logs" / "events.jsonl", payload)
    return True


def verify_sealed_candidate(
    drive_root: pathlib.Path | str,
    *,
    task_id: str,
    attempt_id: str,
    candidate: Optional[Dict[str, Any]],
    manifest_ref: Any,
    raw_sha256: str,
    raw_size_bytes: int,
    record: Any = None,
) -> Optional[Dict[str, Any]]:
    """Explicit forward audit; never called from the send path.

    Reads the durable sealed record FROM DISK; with an original candidate applies the same
    exclusion map to the wire-bound candidate, and compares byte-for-byte —
    so a bug between "what we persisted" and "what we believe we persisted" is
    caught, not assumed away. ``raw_sha256``/``raw_size_bytes`` are the fresh
    seam digests the caller already computed for its identity re-check: the raw
    candidate is deliberately NOT serialized a second time here; the one added
    projection+serialization is the note's budgeted cost.

    Returns the typed violation fact (already durably recorded) on mismatch,
    else ``None``. Without an original candidate, compare attempt digest and CAS
    integrity only: excluded secret/native bytes cannot be reconstructed. Never raises: this invariant is
    observability — the in-memory identity refusal above the call keeps being
    the only blocking authority. The one exception is ``EvidenceUnavailable``: a record whose
    bytes cannot be located now is judged by a later pass, so its caller names this one unknown.
    """
    from ouroboros.evidence_packs import EvidenceUnavailable

    try:
        observed = {
            "basis": CANONICAL_BASIS,
            "sha256": str(raw_sha256 or ""),
            "size": int(raw_size_bytes or 0),
        }
        expected = {"basis": "", "sha256": "", "size": 0}
        kind = ""
        divergence_class = ""
        first_offset: Optional[int] = None
        try:
            manifest = json.loads(call_cards.read(str((manifest_ref or {}).get("path") or "")))
        except EvidenceUnavailable:
            raise
        except Exception:
            manifest = None
        seal = manifest.get("model_send_seal") if isinstance(manifest, dict) else None
        if not isinstance(seal, dict):
            kind, divergence_class = "reconstruction_divergence", "seal_unreadable"
        else:
            expected = {
                "basis": str(seal.get("canonical_basis") or ""),
                "sha256": str(seal.get("pre_redaction_sha256") or ""),
                "size": int(seal.get("size_bytes") or 0),
            }
            undisclosed = [
                row for row in (seal.get("exclusions") or [])
                if str((row or {}).get("class") if isinstance(row, dict) else "") not in EXCLUSION_CLASSES
            ]
            if expected["basis"] != CANONICAL_BASIS:
                # §5.4: never re-interpret bytes under a different basis.
                kind, divergence_class = "reconstruction_divergence", "serializer_basis"
            elif undisclosed:
                # Closed enum: an exclusion class outside §4 is undisclosed by
                # definition, whatever its row says.
                kind, divergence_class = "reconstruction_divergence", "undisclosed_exclusion"
            elif (
                expected["sha256"] != observed["sha256"]
                or expected["size"] != observed["size"]
            ):
                # The durable claim and the caller's digest, taken before the
                # send, disagree about the raw candidate itself (§5.5).
                kind, divergence_class = "content_divergence", "sdk_mutation"
            else:
                blob_bytes, cas_intact = _read_blob_bytes(manifest)
                if blob_bytes is None:
                    kind, divergence_class = "reconstruction_divergence", "record_unreadable"
                else:
                    reconstructed = _reconstruct_blob_bytes(candidate) if candidate is not None else blob_bytes
                    if reconstructed != blob_bytes or not cas_intact:
                        first_offset = _first_divergent_offset(reconstructed, blob_bytes)
                        # CAS-intact blob differing from a fresh projection of a
                        # digest-matching candidate means the exclusion map
                        # itself moved between persist and dispatch (§5.1
                        # redaction divergence); a broken CAS digest is plain
                        # record corruption.
                        kind = "reconstruction_divergence"
                        divergence_class = "redaction" if cas_intact else "record_corrupt"
        if not kind:
            return None
        fact: Dict[str, Any] = {
            "type": VIOLATION_EVENT_TYPE,
            "kind": kind,
            "attempt_id": str(attempt_id),
            "task_id": str(task_id or ""),
            "expected": expected,
            "observed": observed,
            "divergence_class": divergence_class,
        }
        if first_offset is not None:
            fact["first_divergent_offset"] = int(first_offset)
        (record(fact) if record is not None else record_model_send_violation(drive_root, fact))
        return fact
    except EvidenceUnavailable:
        raise
    except Exception:
        # Fail-soft by contract: the observability invariant must never take
        # down the call it observes; the failure is still visible here.
        log.warning("model_send invariant verification failed soft", exc_info=True)
        return None


def _seal_manifest_paths(drive_root: pathlib.Path, limit: int) -> List[pathlib.Path]:
    from ouroboros.observability import _observability_root

    # Read-only glob below the existing calls plane (no new path construction:
    # the persistence inventory pins the writer-path population).
    found: List[Tuple[int, pathlib.Path]] = []
    for folder in _observability_root(drive_root).glob("calls/*/"):
        try:
            with call_cards.CallFolder(folder) as cards:
                found += [(at, folder / name) for name, at in cards.names().items()
                          if not name.endswith(".model_send_violation.json")]
        except NotADirectoryError:
            continue  # Python 3.10 names files too
        except (OSError, ValueError):  # cannot be listed now: as a manifest that does not read it makes the pass unknown
            found.append((sys.maxsize, folder))
    return [path for _, path in heapq.nlargest(max(0, int(limit)), found)]


def reconcile_model_send_seals(
    drive_root: pathlib.Path | str,
    *,
    max_manifests: int = 2000,
    max_facts: int = 50,
) -> Dict[str, Any]:
    """Reverse direction of the invariant (design note §3.3, ``model_send`` only).

    Bounded reconciliation in the explicit lifecycle audit: every
    ``model_send`` seal must join exactly one accounting attempt (any terminal
    state, including refused-before-dispatch), and every attempt DISPATCHED
    THROUGH THE SEALING SEAM (its ``candidate_manifest_ref`` carries
    ``model_send_seal_version``) must still resolve to its durable seal. An
    orphan on either side is a typed durable fact — the sweep deletes no seals
    and fabricates no attempts. "No attempt row" is asked of the usage store
    UNION the retained journal evidence (the imported journal and the old
    compaction archive: an attempt folded before the store existed is absent
    from the store by design). Fail-soft: an unreadable store is UNKNOWN
    accounting state and skips every conclusion, and so is retained evidence
    that cannot be read. This is the explicit audit's history read (the whole
    store via ``read_usage_records``), never an ordinary path. Manifests promoted from a
    child drive (``promoted_call_manifest``) are excluded — their attempt rows
    legitimately live in the child's ledger, not this one.
    """
    report: Dict[str, Any] = {
        "status": "completed", "manifests_checked": 0,
        "seals": 0, "sealed_attempts": 0,
        "orphan_seals": 0, "unlogged_attempts": 0,
        "facts_written": 0, "truncated": False,
    }
    try:
        root = pathlib.Path(drive_root)
        from ouroboros.usage_accounting import read_usage_records

        # Reservation precedes seal persistence. Select this pass's manifests
        # before its live snapshot so a newly created seal cannot be mistaken
        # for an orphan merely because its reservation arrived after the read.
        manifest_paths = _seal_manifest_paths(root, max_manifests)
        finals = {str(row["attempt_id"]): row for row in read_usage_records(root)}
    except Exception:
        log.debug("model_send reconciliation skipped: ledger state unknown", exc_info=True)
        report["status"] = "unknown"
        return report

    def _write(fact: Dict[str, Any]) -> None:
        if report["facts_written"] >= max_facts:
            report["truncated"] = True
            return
        try:
            if record_model_send_violation(root, fact):
                report["facts_written"] += 1
        except Exception:
            log.debug("model_send reconciliation fact write failed", exc_info=True)
            report["status"] = "unknown"

    try:
        _reconcile_seal_directions(root, finals, _write, report, manifest_paths)
    except Exception:
        log.debug("model_send reconciliation failed soft", exc_info=True)
        report["status"] = "unknown"
    return report


def _reconcile_seal_directions(
    root: pathlib.Path,
    finals: Dict[str, Dict[str, Any]],
    _write: Any,
    report: Dict[str, Any],
    manifest_paths: List[pathlib.Path],
) -> None:
    from ouroboros.evidence_packs import EvidenceUnavailable

    live_ids = set(finals)
    seals: List[Tuple[Dict[str, Any], Dict[str, Any], str]] = []
    for manifest_path in manifest_paths:
        report["manifests_checked"] = report.get("manifests_checked", 0) + 1
        try:
            manifest = json.loads(call_cards.read(manifest_path))
        except Exception:
            report["status"] = "unknown"
            continue
        if not isinstance(manifest, dict) or manifest.get("promoted_call_manifest"):
            continue
        seal = manifest.get("model_send_seal")
        if not isinstance(seal, dict):
            continue
        report["seals"] += 1
        aid = str(seal.get("attempt_id") or manifest.get("call_id") or "")
        attempt = finals.get(aid, {})
        if attempt.get("candidate_raw_sha256"):
            try:
                fact = verify_sealed_candidate(root, task_id=str(manifest.get("task_id") or ""),
                    attempt_id=aid, candidate=None, manifest_ref={"path": str(manifest_path)},
                    raw_sha256=attempt["candidate_raw_sha256"],
                    raw_size_bytes=int(attempt.get("candidate_raw_size_bytes") or 0), record=_write)
            except EvidenceUnavailable:  # its bytes cannot be located now: unknown, never a verdict
                report["status"], fact = "unknown", None
            if fact:
                report["forward_divergences"] = report.get("forward_divergences", 0) + 1
        seals.append((manifest, seal, str(seal.get("attempt_id") or manifest.get("call_id") or "")))
    # One retained-evidence scan per pass, for the ids the store does not hold.
    retained = _retained_attempt_ids(root, {attempt_id for _m, _s, attempt_id in seals
                                            if attempt_id and attempt_id not in live_ids})
    if retained is None:  # UNKNOWN skips reverse accusations; never a failed read as absence
        report["status"] = "unknown"
    for manifest, seal, attempt_id in seals:
        if attempt_id and retained is not None and attempt_id not in live_ids and attempt_id not in retained:
            report["orphan_seals"] += 1
            _write({
                "type": VIOLATION_EVENT_TYPE,
                "kind": "orphan_seal",
                "attempt_id": attempt_id,
                "task_id": str(manifest.get("task_id") or ""),
                "expected": {
                    "basis": str(seal.get("canonical_basis") or ""),
                    "sha256": str(seal.get("pre_redaction_sha256") or ""),
                    "size": int(seal.get("size_bytes") or 0),
                },
                "observed": {"basis": "", "sha256": "", "size": 0},
                "divergence_class": "missing_attempt_row",
            })

    for attempt_id, row in finals.items():
        ref = row.get("candidate_manifest_ref")
        if not isinstance(ref, dict) or not ref.get("model_send_seal_version"):
            continue
        if str(row.get("state") or "") not in {"dispatched", "settled", "unresolved"}:
            continue
        report["sealed_attempts"] += 1
        seal = None
        try:
            from ouroboros.observability import read_call_manifest_ref
            manifest = read_call_manifest_ref(root, ref, task_id=str(row.get("task_id") or ""))
            if isinstance(manifest, dict):
                seal = manifest.get("model_send_seal")
        except EvidenceUnavailable:  # the seal's version cannot be located now: unknown, never unlogged
            report["status"] = "unknown"
            continue
        except Exception:
            seal = None
        if not isinstance(seal, dict):
            report["unlogged_attempts"] += 1
            _write({
                "type": VIOLATION_EVENT_TYPE,
                "kind": "unlogged_attempt",
                "attempt_id": str(attempt_id),
                "task_id": str(row.get("task_id") or ""),
                "expected": {
                    "basis": str(row.get("candidate_measurement_kind") or ""),
                    "sha256": str(row.get("candidate_raw_sha256") or ""),
                    "size": int(row.get("candidate_raw_size_bytes") or 0),
                },
                "observed": {"basis": "", "sha256": "", "size": 0},
                "divergence_class": "missing_seal_record",
            })


def _retained_attempt_ids(root: pathlib.Path, wanted: set) -> Optional[set]:
    """The ids of ``wanted`` that retained money evidence holds: the retired
    journal files (``state/usage_attempts.jsonl*``: the imported journal) and
    the old compaction archive segments (``archive/usage_ledger/``), newest
    first, stopping once every id is found. A plain id scan for the explicit
    audit: no chain verification, no hashes. ``None`` when a retained file
    cannot be read (unknown, never absence)."""
    if not wanted:
        return set()

    def newest_first(paths):
        def mtime(path):
            try:
                return path.stat().st_mtime
            except OSError:
                return 0.0
        return sorted((path for path in paths if path.is_file()), key=mtime, reverse=True)

    import lzma

    files = newest_first((root / "state").glob("usage_attempts.jsonl*"))
    archive = root / "archive" / "usage_ledger"
    if archive.is_dir():  # segments stay readable once packed to ``.jsonl.xz``; their size sidecars are not journals
        files += newest_first(path for path in archive.iterdir() if path.suffix != ".json")
    needles = {attempt_id.encode("utf-8"): attempt_id for attempt_id in wanted}
    found: set = set()
    try:
        for path in files:
            opener = lzma.open if path.suffix == ".xz" else open
            with opener(path, "rb") as handle:
                for line in handle:
                    if not any(needle in line for needle in needles):
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    attempt_id = str(row.get("attempt_id") or "") if isinstance(row, dict) else ""
                    if attempt_id in wanted:
                        found.add(attempt_id)
                        if len(found) == len(wanted):
                            return found
    except (OSError, EOFError, lzma.LZMAError):  # damaged or truncated: unknown, never absence
        log.debug("model_send reconciliation: retained evidence unreadable", exc_info=True)
        return None
    return found
