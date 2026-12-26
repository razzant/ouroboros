"""Staged output for delegated runs, and the durable receipt that it was READ.

Terminal payloads too large for the tool budget are retained whole in the staging
task's canonical source store (#1573), beyond drive cleanup and the engine's own GC.
The inline payload then carries bounded ``*_preview`` heads of the bulk fields while
the file carries the full bytes. D7's acknowledgement records which authorized reader
received every character of which content: it binds the reader, the content sha256 and
delivered coverage of every character to EOF. ``tools.delegate`` re-exports this
delivery surface. A successful terminal's earlier assistant output, read once through
the engine's opt-in beside the unchanged final answer, resolves here too
(``resolve_terminal_primary``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ouroboros import delegate_custody as custody
from ouroboros.delegate_custody import RunCustody as _RunCustody
from ouroboros.tools.registry import ToolContext
from ouroboros.utils import truncate_review_artifact

log = logging.getLogger(__name__)

# Where a SECONDARY per-run artifact (a spilled question set) is staged under the
# task's own drive, and where terminal payloads were staged before #1573 (legacy rows).
_ARTIFACT_SUBDIR = "delegated_runs"
# #1573: the terminal payload is retained ONCE in the staging task's own source store on
# the CANONICAL drive and read back through ``artifact_store`` by its absolute path: the
# existing lineage read admits that store for the staging task on its own or a forked
# drive, for its children and for a direct Continue. No new root, category or grant.
_STAGED_SOURCE_ROOT = "artifact_store"
_STAGED_SOURCE_CATEGORY = "tool_results"
_STAGED_SOURCE_PREFIX = "delegated-run-"

# Room inside a self-bounding delivery budget for the JSON scaffold and the
# delivery block itself — shared by every producer that measures itself against
# `tool_result_limit` (the terminal payload, the waiting_on_user payload).
_PAYLOAD_ENVELOPE_HEADROOM = 2_000


def _safe_run_filename(run_id: str) -> str:
    """A filesystem-safe name for a daemon-supplied run id (never trusted verbatim)."""
    cleaned = "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(run_id or "")).strip(".")[:80]
    return cleaned or hashlib.sha256(str(run_id or "").encode("utf-8", "replace")).hexdigest()[:16]


def _stage_full_output(ctx: ToolContext, run_id: str, text: str,
                       suffix: str = "") -> Optional[Dict[str, Any]]:
    """Write the WHOLE terminal detail where its reader can reach it, and describe it.

    The terminal payload (no ``suffix``) is retained by ``_retain_terminal_output``.
    Host-owned by construction either way: the artifact is reachable through the
    ordinary ``read_file`` contract (which already carries a stable ``start_line``
    cursor) instead of a parallel artifact system.

    ``suffix`` distinguishes a SECONDARY per-run artifact (e.g. ``.interactions``
    for a spilled question set), still written to the task's own drive (every
    nanny profile reads ``task_drive``): it is deliberately outside the
    consumed-receipt contract — its receipt is the sha256/size pair returned here.
    """
    from ouroboros.tool_access import resource_root_path

    # The bytes DECLARED here and the bytes WRITTEN must be one object: the sha256 below
    # becomes the artifact's identity (`custody.output_sha`), and the read receipt measures
    # the file with `read_bytes`. A text write translates "\n" to os.linesep, so on Windows
    # the declared hash described a file that never existed on disk and the D7
    # acknowledgement could never be recorded for any staged output.
    staged_bytes = text.encode("utf-8", "replace")
    if not suffix:
        return _retain_terminal_output(ctx, run_id, text, staged_bytes)
    tmp = None
    try:
        base = resource_root_path(ctx, "task_drive") / _ARTIFACT_SUBDIR
        base.mkdir(parents=True, exist_ok=True)
        target = base / f"{_safe_run_filename(run_id)}{suffix}.json"
        # UNIQUE tmp per write (F15): two concurrent stagings of the same target
        # (worker restart racing its predecessor, two waits over one run) must
        # not interleave bytes through a shared scratch name — each writes its
        # own and the atomic rename decides.
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_bytes(staged_bytes)
        tmp.replace(target)
    except Exception:
        log.warning("Failed to stage delegated run output for %s", run_id, exc_info=True)
        return None
    finally:
        # R2-9a: a failed write must not leave its unique scratch file behind;
        # after a successful replace the name is already gone (missing_ok).
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return {
        "root": "task_drive",
        "path": f"{_ARTIFACT_SUBDIR}/{target.name}",
        "abs_path": str(target),
        "chars": len(text),
        "lines": text.count("\n") + 1,
        "bytes": len(staged_bytes),
        "sha256": hashlib.sha256(staged_bytes).hexdigest(),
    }


def _retain_terminal_output(ctx: ToolContext, run_id: str, text: str,
                            staged_bytes: bytes) -> Optional[Dict[str, Any]]:
    """Retain the terminal payload once in the STAGING task's canonical source store.

    The staging task is the reader whose context staged it (a confirmed retry
    successor stages an old run into its own store), named on the returned
    ``source`` beside the standard ``task_source`` ref. Write-once and
    digest-named, so a re-wait of identical bytes rewrites nothing, and neither
    the execution drive's cleanup nor the engine's GC reaches it. The read
    address is the absolute canonical path under ``artifact_store``.
    """
    from ouroboros.artifacts import task_id_for_artifacts

    return retain_terminal_bytes(custody.custody_root(ctx), task_id_for_artifacts(ctx), run_id, text, staged_bytes)


def retain_terminal_bytes(drive: Any, task_id: str, run_id: str, text: str,
                          staged_bytes: bytes) -> Optional[Dict[str, Any]]:
    """Canonical retention without a reader or any consumption/acceptance claim."""
    from ouroboros.artifacts import store_actor_source_bytes

    try:
        ref = store_actor_source_bytes(
            drive, task_id, category=_STAGED_SOURCE_CATEGORY,
            source_id=f"{_STAGED_SOURCE_PREFIX}{_safe_run_filename(run_id)}",
            data=staged_bytes, extension="json")
        source = {**{key: ref[key] for key in ("kind", "root", "path", "size", "sha256")},
                  "task_id": task_id}
        target = staged_source_path(drive, source)
    except Exception:
        log.warning("Failed to retain delegated run output for %s", run_id, exc_info=True)
        return None
    return {
        "root": _STAGED_SOURCE_ROOT,
        "path": str(target),
        "abs_path": str(target),
        "source": source,
        "chars": len(text),
        "lines": text.count("\n") + 1,
        "bytes": len(staged_bytes),
        "sha256": source["sha256"],
    }


def staged_source_path(drive_root: Any, source: Dict[str, Any]) -> pathlib.Path:
    """The canonical file one recorded ``output_source`` names (raises when malformed)."""
    from ouroboros.artifacts import task_artifact_dir_path

    rel = pathlib.PurePosixPath(str(source.get("path") or ""))
    if rel.is_absolute() or not rel.parts or rel.parts[0] != "source_handles" or ".." in rel.parts:
        raise ValueError("staged output source has an invalid path")
    return task_artifact_dir_path(drive_root, str(source.get("task_id") or "")).joinpath(*rel.parts)


def staged_output_address(drive_root: Any, entry: _RunCustody) -> Dict[str, str]:
    """``read_file`` root/path of a run's CURRENT staged output ({} when none).

    A legacy row names its path relative to the staging task's own drive, as before."""
    if not entry.output_artifact:
        return {}
    if not entry.output_source:
        return {"root": "task_drive", "path": entry.output_artifact}
    try:
        return {"root": _STAGED_SOURCE_ROOT, "path": str(staged_source_path(drive_root, entry.output_source))}
    except ValueError:
        return {}


def _rootless_read(direct: Dict[str, Any]) -> Dict[str, Any]:
    """A named ``artifact_store`` is the READER's own, which refuses an absolute address outside
    its lineage. Rootless, dispatch selects whichever root this reader may use that physically
    holds the same file (``tool_resolution._root_containing_absolute_path``): no new authority."""
    args = direct.get("arguments")
    if not (isinstance(args, dict) and args.get("root") == _STAGED_SOURCE_ROOT
            and pathlib.Path(str(args.get("path") or "")).is_absolute()):
        return direct
    return {**direct, "arguments": {key: value for key, value in args.items() if key != "root"}}


def project_output_readers(row: Dict[str, Any], publisher_task_id: str = "", *, readers: bool = True) -> Dict[str, Any]:
    """Prefer the receipt-bound reader, without changing retained receipt bytes.

    ``task_id`` on a source is its staging store, NOT its physical publisher.
    The enclosing task/hop supplies the publisher; Wrap up rows also record it
    as ``owner_task_id``. A legacy source_read is usable when neither is known.
    Direct staging reads remain available to the owner for D7 acknowledgement
    and open for any other actor whose read roots hold the file (``_rootless_read``).
    No source is opened and no read grant or consumption receipt is created.
    A run folder no observation names reads as ``unbound_run_dir`` (``bound_folder``);
    ``readers=False`` applies only that and keeps every stored reader (``public_task_result``).
    """
    projected = dict(row)
    seen = row.get("terminal_observation")

    def source(ref: Any) -> Any:
        if not isinstance(ref, dict):
            return ref
        ref = bound_folder(ref)
        if not readers:
            return ref
        old = ref.get("source_read")
        args = old.get("arguments") if isinstance(old, dict) else None
        publisher = str(publisher_task_id or row.get("owner_task_id") or "")
        if (not publisher and isinstance(args, dict) and old.get("tool") == "get_task_result"
                and args.get("delegated_output_sha256") == ref.get("sha256")):
            publisher = str(args.get("task_id") or "")
        digest = str(ref.get("sha256") or "")
        if not publisher or len(digest) != 64 or digest.strip("0123456789abcdef"):
            return dict(ref)
        reader = {"tool": "get_task_result", "arguments": {
            "task_id": publisher, "delegated_output_sha256": digest}}
        direct = ref.get("direct_read") or ref.get("read")
        return {**ref, "read": reader, "source_read": reader,
                **({"direct_read": _rootless_read(direct)} if isinstance(direct, dict)
                   and direct.get("tool") == "read_file" else {})}

    for key in ("staged_output", "terminal_observation"):
        if key in row:
            projected[key] = source(row[key])
    for key in ("other_staged_outputs", "other_terminal_observations"):
        if isinstance(row.get(key), list):
            projected[key] = [source(ref) for ref in row[key]]
    if isinstance(row.get("engine_locator"), dict):
        projected["engine_locator"] = bound_folder(
            row["engine_locator"], "terminal_sha", seen.get("sha256") if isinstance(seen, dict) else None)
    return projected


def project_task_output_readers(data: Dict[str, Any], *, readers: bool = True) -> Dict[str, Any]:
    """Read projection for current, predecessor and Wrap up receipt locators (``readers``: ``project_output_readers``)."""
    def rows(value: Any, publisher: str) -> Any:
        return ([project_output_readers(row, publisher, readers=readers) if isinstance(row, dict) else row
                 for row in value] if isinstance(value, list) else value)

    def audit(value: Any, publisher: str) -> Any:
        if not isinstance(value, dict):
            return value
        out = dict(value)
        if "terminal_runs" in out:
            out["terminal_runs"] = rows(out["terminal_runs"], publisher)
        receipt = out.get("owner_stop_children")
        if isinstance(receipt, dict):
            receipt = dict(receipt)
            # Mixed predecessor runs carry their own owner_task_id; never use
            # the Wrap up root (or a source's staging id) for all of them.
            if "runs" in receipt:
                receipt["runs"] = rows(receipt["runs"], "")
            if isinstance(receipt.get("children"), list):
                receipt["children"] = [{**child, "custody": audit(child["custody"], str(child.get("task_id") or ""))}
                    if isinstance(child, dict) and isinstance(child.get("custody"), dict) else child
                    for child in receipt["children"]]
            out["owner_stop_children"] = receipt
        return out

    out = dict(data)
    if "delegate_terminal_reconciliation" in out:
        out["delegate_terminal_reconciliation"] = audit(
            out["delegate_terminal_reconciliation"], str(data.get("task_id") or data.get("id") or ""))
    if isinstance(data.get("retry_lineage"), list):
        out["retry_lineage"] = [{**hop, "terminal_runs": rows(hop["terminal_runs"], str(hop.get("task_id") or ""))}
            if isinstance(hop, dict) and "terminal_runs" in hop else hop for hop in data["retry_lineage"]]
    return out


def engine_locator(detail: Any) -> Dict[str, Any]:
    """The engine's OWN locators for a run's work, recorded on its SETTLED row.

    ``run_dir`` and the primary output's kind/path/bytes/truncated — never its
    text. Engine-owned: the engine may reclaim them, and they grant no read
    authority. Absent facts stay absent; nothing here is inferred or guessed.
    """
    detail = detail if isinstance(detail, dict) else {}
    locator: Dict[str, Any] = {}
    run_dir = custody.summary_of(detail).get("runDir")
    if isinstance(run_dir, str) and run_dir.strip():
        locator["run_dir"] = run_dir
    primary = detail.get("primaryOutput")
    if isinstance(primary, dict):
        facts: Dict[str, Any] = {key: primary[key] for key in ("kind", "path")
                                 if isinstance(primary.get(key), str) and primary[key]}
        if isinstance(primary.get("bytes"), int) and not isinstance(primary.get("bytes"), bool):
            facts["bytes"] = primary["bytes"]
        if isinstance(primary.get("truncated"), bool):
            facts["truncated"] = primary["truncated"]
        if facts:
            locator["primary_output"] = facts
    return locator


def observation_folder(entry, sha: Any) -> str:
    """The local folder of the run's remote facts mirrored for the terminal observation ``sha``: the one the attempt
    holds (``fact_snapshot``), else the one the retained answer of that very observation keeps (``output_run_dir``,
    pinned by its own rows apart from the attempt a later observation replaces); bound by the SHA, never by the
    run's name or a path that looks alike; "" while neither is known."""
    snapshot = entry.collection_attempt.get("fact_snapshot")
    folder = (snapshot.get("run_dir") if sha and isinstance(snapshot, dict)
              and snapshot.get("terminal_sha") == sha else "")
    if not (isinstance(folder, str) and folder) and sha and sha == getattr(entry, "output_terminal_sha", ""):
        folder = getattr(entry, "output_run_dir", "")
    return folder if isinstance(folder, str) else ""


# A folder a receipt printed on a ref without naming the observation it was mirrored for is evidence, never an address.
_UNBOUND = "unbound_run_dir"
_FOLDER_KEYS = ("run_dir", "run_dir_for", _UNBOUND)


def bound_folder(ref: Any, marker: str = "run_dir_for", observed: Any = None) -> Any:
    """``ref`` whose ``run_dir`` stays its address only where ``ref[marker]`` names the observation the folder was
    mirrored for: an answer's ``run_dir_for`` equal to its own ``terminal_sha`` (the default), an engine locator's
    ``terminal_sha`` equal to ``observed``, its row's terminal observation, when that is known. Any other folder on the
    remote fact shelf (``on_fact_shelf``) proves no observation's and becomes ``unbound_run_dir``; a folder off it (a
    local run's own, or a path from elsewhere, proven by nothing here) stays as recorded."""
    folder = ref.get("run_dir") if isinstance(ref, Mapping) else None
    if not (isinstance(folder, str) and folder):
        return ref
    observed = observed or ref.get("terminal_sha")
    if observed and ref.get(marker) == observed:
        return ref
    from ouroboros.remote_fact_mirror import on_fact_shelf

    if not on_fact_shelf(folder):
        return ref
    return {**{key: value for key, value in ref.items() if key != "run_dir"}, _UNBOUND: folder}


def _folder_of(*refs: Mapping[str, Any]) -> Dict[str, Any]:
    """Folder facts of the first of ``refs`` holding an address (``run_dir``), else of the first holding evidence."""
    for keys in (("run_dir", "run_dir_for"), (_UNBOUND,)):
        for ref in refs:
            if ref.get(keys[0]):
                return {key: ref[key] for key in keys if key in ref}
    return {}


def _folderless(ref: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in ref.items() if key not in _FOLDER_KEYS}

def recorded_engine_locator(entry) -> Optional[Dict[str, Any]]:
    """Settlement facts plus the exact terminal observation's later, complete local fact mirror, if any, named by that
    observation (``terminal_sha``) as an answer's address is, so a merge tells it from one an older receipt printed
    unbound (``kept_run_folder``). A remote run's settlement row names no observation, so a folder it holds is shown
    for none (``observation_folder`` binds one)."""
    sha = entry.terminal_source.get("sha256")
    folder, locator = observation_folder(entry, sha), entry.engine_locator
    if locator and (getattr(entry, "engine_ref", None) or {}).get("kind") == "remote":
        locator = {key: value for key, value in locator.items() if key != "run_dir"}
    return {**(locator or {}), "run_dir": folder, "terminal_sha": sha} if folder else locator


def answer_address(entry) -> Dict[str, Any]:
    """What a receipt's ``staged_output`` adds for the retained answer's own address: the terminal observation it
    materializes (``terminal_sha``) and that observation's local folder (``run_dir``, named by it in ``run_dir_for``:
    ``bound_folder``), which the ref keeps wherever it goes next (``published_answers``). An answer with no such
    folder names its observation only when it is not the current one."""
    sha, current = entry.output_terminal_sha, entry.terminal_source.get("sha256")
    folder = observation_folder(entry, sha)
    if not folder and not (sha and current and sha != current):
        return {}
    return {"terminal_sha": sha, **({"run_dir": folder, "run_dir_for": sha} if folder else {})}


def same_observation(row: Dict[str, Any], old: Dict[str, Any]) -> bool:
    """Whether two receipts of one run may share engine locators: False only when both name a terminal observation
    and those differ (a receipt naming none is not another observation)."""
    seen, shown = row.get("terminal_observation"), old.get("terminal_observation")
    return not (isinstance(seen, dict) and isinstance(shown, dict) and seen.get("sha256") != shown.get("sha256"))


def carried_locators(row: Dict[str, Any], old: Dict[str, Any], keys: tuple) -> Dict[str, Any]:
    """``row`` plus each of ``keys`` its stored receipt ``old`` published and it lacks (an audit without one is older
    than the row that has it, never proof of removal), the engine's locator only beside the same observation
    (``same_observation``): an audit of a newer one that names no locator never takes an earlier one's folder."""
    keep = same_observation(row, old)
    return {**row, **{key: old[key] for key in keys
                      if key in old and key not in row and (keep or key != "engine_locator")}}


def _proven_folder(locator: Any, sha: Any, own: Any) -> str:
    """The folder a stored engine ``locator`` proves for terminal observation ``sha``, "" while unproven: the one it
    names by that observation (``recorded_engine_locator``), else, naming none, the run's one engine folder that the
    audit's own locator ``own`` publishes alike (a local run's). An older receipt printed a remote run's settlement
    folder beside whichever observation stood, naming none: it proves no observation's."""
    folder = locator.get("run_dir") if isinstance(locator, dict) else None
    if not (sha and isinstance(folder, str) and folder):
        return ""
    if "terminal_sha" in locator:
        return folder if locator["terminal_sha"] == sha else ""
    return folder if isinstance(own, dict) and "terminal_sha" not in own and own.get("run_dir") == folder else ""


def kept_run_folder(row: Dict[str, Any], old: Dict[str, Any]) -> Dict[str, Any]:
    """``row``, one run's receipt after an audit's merge, with the folder its stored receipt ``old`` published when the
    audit names none: it read custody before the local copy of the run's remote facts was recorded
    (``recorded_engine_locator``). Only a folder named by the same terminal observation: another's never takes the
    path, nor one an older receipt printed beside it unnamed (a local run's own folder is fixed at settlement).
    An answer kept from an earlier observation (``answer_address``) keeps the folder ``old`` published for that
    very answer, on it or proven beside the observation it names (``_proven_folder``), as its own ``run_dir`` named
    by it (``run_dir_for``): bound by digests, never by name. A snapshot ``old`` printed unnamed proves neither
    (``bound_folder``)."""
    seen, shown = row.get("terminal_observation"), old.get("terminal_observation")
    locator, kept = row.get("engine_locator"), bound_folder(
        old.get("engine_locator"), "terminal_sha", shown.get("sha256") if isinstance(shown, dict) else None)
    if (all(isinstance(part, dict) for part in (locator, kept, seen, shown)) and kept.get("run_dir")
            and not locator.get("run_dir") and seen.get("sha256") and seen.get("sha256") == shown.get("sha256")
            and kept.get("terminal_sha") == seen["sha256"]):
        row = {**row, "engine_locator": {**locator, "run_dir": kept["run_dir"], "terminal_sha": seen["sha256"]}}
    answer, before = row.get("staged_output"), bound_folder(old.get("staged_output"))
    if not (isinstance(answer, dict) and answer.get("terminal_sha") and not answer.get("run_dir")
            and isinstance(before, dict) and before.get("sha256") == answer.get("sha256")):
        return row
    observed = answer["terminal_sha"]
    folder = (before.get("run_dir") if before.get("terminal_sha") == observed else None) or (
        _proven_folder(kept, observed, locator) if isinstance(shown, dict)
        and shown.get("sha256") == observed else None)
    if not (isinstance(folder, str) and folder):
        return row
    return {**row, "staged_output": {**_folderless(answer), "run_dir": folder, "run_dir_for": observed}}


def published_answers(refs: List[Mapping[str, Any]], row: Mapping[str, Any]) -> tuple:
    """``(own, others)`` of one run's receipt merge: ``row``'s own answer and every other answer ``refs`` holds (the
    stored receipt's published refs first, ``row``'s own last), each with the address it was published with
    (``answer_address``): one entry per digest and observation, a folder carried only within one, a ref naming no
    observation kept only where no other names its digest; a folder is an address only where proven, else evidence
    (``bound_folder``). An own answer an audit read before its folder was recorded takes the address (or evidence)
    published for its digest beside ``row``'s own observation: paired by digests, never by path."""
    keyed: Dict[tuple, Dict[str, Any]] = {}
    for ref in refs:
        ref = bound_folder(ref)
        key = (ref["sha256"], str(ref.get("terminal_sha") or ""))
        keyed[key] = {**_folderless(ref), **_folder_of(ref, keyed.get(key, {}))}
    own, seen = row.get("staged_output"), row.get("terminal_observation")
    if isinstance(own, Mapping) and own.get("sha256"):
        own = keyed.pop((own["sha256"], str(own.get("terminal_sha") or "")), own)
        known = keyed.get((own["sha256"], str(seen.get("sha256") or "")), {}) if isinstance(seen, Mapping) else {}
        if not own.get("terminal_sha") and _folder_of(known):
            keyed.pop((own["sha256"], known["terminal_sha"]))
            own = {**_folderless(own), "terminal_sha": known["terminal_sha"], **_folder_of(known)}
    named = {own.get("sha256") if isinstance(own, Mapping) else None, *(sha for sha, observed in keyed if observed)}
    return own, [ref for (sha, observed), ref in sorted(keyed.items()) if observed or sha not in named]


# Proven-coverage ledger for staged artifacts: merged, sorted character intervals
# actually SERVED to the reader, keyed by path, content hash and successor identity. A re-wait
# re-stages the identical payload and must not void an honest reader's partial proof,
# while changed content honestly resets it. The DURABLE fact is the acknowledgement row
# itself; a restarted worker re-proves staged-output coverage by re-reading. An actor's
# exact wake and hold sources ride its continuation (``read_coverage``): the ranges they
# count were delivered into the very transcript that continuation saves.
_READ_COVERAGE: Dict[str, List[List[int]]] = {}
_READ_COVERAGE_MAX_KEYS = 128


def _carried(task_id: str) -> tuple:
    return (f"wake:{task_id}|", f"held:{task_id}|")


def read_coverage(task_id: str) -> Dict[str, List[List[int]]]:
    """This actor's delivered ranges of its exact wake and hold sources, for its continuation."""
    return {key: [list(span) for span in spans] for key, spans in _READ_COVERAGE.items()
            if key.startswith(_carried(str(task_id)))}


def restore_read_coverage(task_id: str, saved: Any) -> None:
    """Merge a restored continuation's delivered ranges into this process's ledger (its own keys only)."""
    for key, spans in (saved.items() if isinstance(saved, dict) else ()):
        if isinstance(key, str) and key.startswith(_carried(str(task_id))) and isinstance(spans, list):
            for span in spans:
                if isinstance(span, list) and len(span) == 2 and all(type(n) is int for n in span) and 0 <= span[0]:
                    _covered_whole(key, span[0], span[1], span[1] + 1)


def record_output_consumed(drive_root: Any, custody: _RunCustody, *,
                           artifact: str, byte_length: int, sha256: str,
                           chars: int, lines: int, reader_task_id: str = "") -> bool:
    """Record the D7 acknowledgement for one fully read staged artifact."""

    if not custody.output_complete:
        return False
    if custody.output_sha and str(sha256 or "") != custody.output_sha:
        return False
    reader = str(reader_task_id or custody.task_id)
    if output_consumed_by_reader(custody, reader):
        return True
    from ouroboros import delegate_custody as custody_module

    landed = custody_module.emit(drive_root, custody_module.OUTPUT_CONSUMED, {
        "run_id": custody.run_id,
        "task_id": custody.task_id,
        "reader_task_id": reader,
        "artifact": str(artifact or ""),
        "bytes": int(byte_length),
        "sha256": str(sha256 or ""),
        "chars": int(chars),
        "lines": int(lines),
    })
    if landed:
        custody.output_consumed = True
        custody.output_reader_receipts = tuple(
            pair for pair in custody.output_reader_receipts if pair[0] != reader
        ) + ((reader, str(sha256 or "")),)
    return landed


def output_consumed_by_reader(entry: _RunCustody, reader_task_id: str) -> bool:
    """A predecessor's receipt never proves delivery to its retry successor."""
    receipts = dict(entry.output_reader_receipts)
    reader = str(reader_task_id or "")
    if reader in receipts:
        return bool(entry.output_complete and receipts[reader] == entry.output_sha)
    # Compatibility for pre-receipt in-process entries; replay attributes old
    # OUTPUT_CONSUMED rows to their immutable starter explicitly.
    return bool(not receipts and reader == entry.task_id and entry.output_consumed)


def output_disposition(custody: _RunCustody) -> Dict[str, Any]:
    """Return the staged-output facts carried by terminal custody rows."""

    if not custody.output_artifact:
        return {}
    return {
        "staged_output": custody.output_artifact,
        **({"staged_output_source": dict(custody.output_source)} if custody.output_source else {}),
        "staged_output_complete": custody.output_complete,
        "staged_output_consumed": custody.output_consumed,
    }


def _covered_whole(key: str, start: int, end: int, total: int) -> bool:
    """Merge one DELIVERED char range [start, end) into the ledger; True when
    [0, total) is covered.

    CONTINUOUS coverage of what was actually DELIVERED, not a reached cursor and not
    source-file line ranges: a head plus a tail with a skipped middle must never read
    as "read to EOF", and neither may a window the delivery layer cut — the model
    received the prefix the truncator kept, nothing more. Ranges may arrive in any
    order; only an unbroken union over every character is full reading.
    """
    if total <= 0:
        return True
    if key not in _READ_COVERAGE and len(_READ_COVERAGE) >= _READ_COVERAGE_MAX_KEYS:
        _READ_COVERAGE.pop(next(iter(_READ_COVERAGE)))
    intervals = _READ_COVERAGE.setdefault(key, [])
    if start < end:
        intervals.append([start, end])
        intervals.sort()
        merged: List[List[int]] = []
        for lo, hi in intervals:
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        _READ_COVERAGE[key] = merged
        intervals = merged
    return bool(intervals) and intervals[0][0] <= 0 and intervals[0][1] >= total


_DEFERRED_READ_DELIVERY: ContextVar[bool] = ContextVar("staged_read_delivery_deferred", default=False)


@contextmanager
def staged_read_delivery_scope():
    """Defer receipts only inside this executor invocation's pending projection."""
    token = _DEFERRED_READ_DELIVERY.set(True)
    try:
        yield
    finally:
        _DEFERRED_READ_DELIVERY.reset(token)


def acknowledge_staged_output_read(ctx: ToolContext, read_view: Dict[str, Any], rendered: str) -> None:
    """A direct reader delivers this exact window; a scoped executor credits later."""
    if not _DEFERRED_READ_DELIVERY.get():
        _acknowledge_staged_output(ctx, read_view, rendered, {"result": rendered})


def _delivered_source_ranges(read_view: Dict[str, Any], original: str,
                             projected: Dict[str, Any], content: str,
                             shown_ranges: Optional[List[List[int]]] = None) -> Optional[List[List[int]]]:
    """Intersect the host's delivered result ranges with this reader's file body.

    The body is read_file's numbered display: the renderer's own decoder maps
    result offsets to source characters, after its rows proved equal to the
    exact source window, so display numbers and a hidden middle credit nothing.
    """
    from ouroboros.tool_result_delivery import RESULT_VIEW_BASIS, reader_text
    from ouroboros.tools.core_file_tools import delivered_source_prefix, display_intervals_to_source

    original = reader_text(original)
    if (read_view.get("range_basis") != RESULT_VIEW_BASIS
            or read_view.get("source_masked") is not False
            or read_view.get("complete_chars") != len(content)
            or read_view.get("complete_sha256") != hashlib.sha256(content.encode("utf-8")).hexdigest()):
        return None
    start, end = read_view.get("source_start_char"), read_view.get("source_end_char")
    body_start, body_chars = read_view.get("body_start"), read_view.get("body_chars")
    if (not all(isinstance(n, int) for n in (start, end, body_start, body_chars))
            or not 0 <= start <= end <= len(content) or body_start < 0
            or body_chars != end - start
            or delivered_source_prefix(read_view, original, len(original)) != content[start:end]):
        return None
    if shown_ranges is not None:
        shown = shown_ranges
    elif projected.get("result_partial"):
        view = projected.get("result_source_view")
        if (not isinstance(view, dict) or view.get("range_basis") != RESULT_VIEW_BASIS
                or view.get("complete_chars") != len(original)
                or view.get("complete_sha256") != hashlib.sha256(original.encode("utf-8")).hexdigest()
                or not isinstance(view.get("shown_ranges"), list)):
            return None
        shown = view["shown_ranges"]
    elif reader_text(projected.get("result")) == original:
        shown = [[0, len(original)]]
    else:
        return None
    for span in shown:
        if (not isinstance(span, (list, tuple)) or len(span) != 2
                or not all(isinstance(n, int) for n in span)
                or not 0 <= span[0] <= span[1] <= len(original)):
            return None
    ranges = display_intervals_to_source(read_view, original, [(lo, hi) for lo, hi in shown])
    return None if ranges is None else [[lo, hi] for lo, hi in ranges]


def _opened_source(read_view: Any, sources: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any], pathlib.Path]]:
    """``(key, ref, target)`` of the one of ``sources`` whose exact bytes and address the file a read opened carries,
    else None. A comparison in memory: that the file lies where that source does is ``_source_bytes``'s to prove."""
    named = [(key, ref) for key, ref in sources.items() if (
        isinstance(read_view, dict) and isinstance(ref, dict) and ref.get("sha256")
        and ref["sha256"] == read_view.get("source_revision"))]
    if not named:
        return None
    target = pathlib.Path(str(read_view.get("target") or "")).resolve(strict=False)
    return next(((key, ref, target) for key, ref in named if target.as_posix().endswith(f"/{ref.get('path')}")), None)


def _source_bytes(ctx: Any, ref: Dict[str, Any], target: Optional[pathlib.Path]) -> bytes:
    """One exact retained source's verified bytes: on the drive this task runs on, or where
    ``read_retained_task_source`` proves a source of its own: the canonical store (a slept wait's result), its
    earlier execution drive, the attempt it retries. ``target``, the file a read opened, must be that very file: an
    equal copy elsewhere or another task's file raises ``FileNotFoundError``, as a source that is gone does."""
    from ouroboros.artifacts import read_actor_source_bytes, task_id_for_artifacts
    from ouroboros.source_retention import read_retained_task_source

    def opened(_store: pathlib.Path, placed: pathlib.Path) -> None:
        if target is not None and placed != target:
            raise FileNotFoundError(f"the read opened {target}, not {placed}")

    owner = task_id_for_artifacts(ctx)
    try:
        return read_actor_source_bytes(pathlib.Path(ctx.drive_root), owner, ref, retained=False, admit_target=opened)
    except FileNotFoundError:
        return read_retained_task_source(custody.custody_root(ctx), owner, ref, admit_target=opened)


def reads_awaited_source(ctx: Any, read_view: Any) -> bool:
    """Whether a read opened an exact source that a shortened hold view or a wake still waits to be read whole, so
    what is delivered of it may be credited before any send. The credit's own proof decides, whatever root opened
    the file (``credit_exact_source``): an equal copy elsewhere is no such source, and a proof that fails for any
    other cause leaves the read one. Unrelated tool results never walk the source maps."""
    try:
        if not isinstance(read_view, dict) or not read_view.get("source_revision") or not read_view.get("target"):
            return False
        found = _opened_source(read_view, {**(getattr(ctx, "_held_dependency_sources", None) or {}),
                                           **(getattr(ctx, "_wake_sources", None) or {})})
        if found is None:
            return False
        _source_bytes(ctx, *found[1:])
    except FileNotFoundError:
        return False
    except Exception:
        log.debug("A read of %s may have opened an awaited source; it counts as one", ctx.task_id, exc_info=True)
    return True


def credit_exact_source(ctx: Any, row: Dict[str, Any], view: Dict[str, Any], sources: Dict[str, Any],
                        ledger: str, key: Optional[str] = None) -> Optional[Tuple[str, Dict[str, Any], str]]:
    """``(key, ref, content)`` once what was delivered of one exact retained source covers all of it, else None.

    ``sources`` maps ``path|sha256`` to the refs one consumer waits to see whole (a shortened hold view's in
    ``model_sleep``, a shortened or spilled wake's in ``delegate_supervision``); that consumer keeps the
    consequence and its map. ``key`` names the source a delivered view just added: a shortened ``view``'s own head
    and tail count, a summary that is no window of it counts nothing new. Otherwise ``row`` is a ``read_file``
    whose ``read_view`` opened that very file at its exact bytes (``_opened_source``, ``_source_bytes``), credited
    by its actually delivered ranges, a window the delivery cut included. The same bytes under another name,
    another task's file or a skipped middle credit nothing. Coverage merges in this process's reading ledger under
    ``ledger`` and rides the actor's continuation (``read_coverage``). Crediting never breaks delivery."""
    from ouroboros.tool_result_delivery import RESULT_VIEW_BASIS, reader_text

    read_view = None if key else ((row.get("result_meta") or {}).get("tool_result_meta") or {}).get("read_view")
    try:
        named = (key, sources.get(key), None) if key else _opened_source(read_view, sources)
        if named is None or not isinstance(named[1], dict):
            return None  # the same bytes under another name are not this source
        key, ref, target = named
        content = reader_text(_source_bytes(ctx, ref, target).decode("utf-8"))
        if read_view is not None:
            ranges = _delivered_source_ranges(read_view, str(row.get("result") or ""), view, content)
        elif not view.get("result_partial"):
            ranges = []  # a summary, or the same source named again: only what was delivered of it before
        else:  # the shortened view itself: its head and tail address this same text
            shown = view.get("result_source_view") or {}
            ranges = shown.get("shown_ranges") if (
                shown.get("range_basis") == RESULT_VIEW_BASIS and shown.get("complete_chars") == len(content)
                and shown.get("complete_sha256") == hashlib.sha256(content.encode("utf-8")).hexdigest()) else None
            if not isinstance(ranges, list) or not all(
                    isinstance(span, list) and len(span) == 2 and all(type(n) is int for n in span)
                    and 0 <= span[0] <= span[1] <= len(content) for span in ranges):
                return None
        identity = f"{ledger}:{ctx.task_id}|{key}"
        spans = _READ_COVERAGE.get(identity) or []
        complete = not content or bool(spans) and spans[0][0] <= 0 and spans[0][1] >= len(content)
        for start, end in ranges or ():
            complete = _covered_whole(identity, start, end, len(content))
    except Exception:
        log.warning("Exact source %s of %s not credited; what it holds stays unshown", key, ctx.task_id, exc_info=True)
        return None
    return (key, ref, content) if complete else None


def acknowledge_staged_output_delivery(ctx: ToolContext, exec_result: Dict[str, Any],
                                       projected: Dict[str, Any], *,
                                       shown_ranges: Optional[List[List[int]]] = None) -> None:
    """Credit exactly the source ranges in this invocation's final Main projection.

    read_view comes from the reader's invocation-local ToolResult, never the
    shared last_read_view slot. An outer reader with its own projection may pass
    its known shown_ranges explicitly. Coordinates are Unicode characters after universal
    newline decoding; the durable receipt still names the original staged BYTES.
    Unknown/mismatched views credit nothing and never block the read. Whole reads
    have no fixed cap; a head+tail projection credits both pieces, never its gap.
    """
    from ouroboros.tools.tool_result import ToolResult

    typed = exec_result.get("tool_result")
    read_view = typed.meta.get("read_view") if isinstance(typed, ToolResult) else None
    if not read_view:
        _acknowledge_inline_terminal(ctx, projected)
    _acknowledge_staged_output(ctx, read_view, exec_result.get("result", ""), projected, shown_ranges)


def inline_terminal_payload(text: str) -> Optional[Dict[str, Any]]:
    """An inline answer subject to early credit. Only the acknowledger checks custody and the retained bytes."""
    if not text or not text.lstrip().startswith("{"):
        return None
    try:
        payload = json.loads(text)
    except (ValueError, RecursionError):
        return None
    delivery = payload.get("output_delivery")
    if (payload.get("status") == "terminal" and isinstance(delivery, dict)
            and delivery.get("complete") and not delivery.get("inline_is_preview")):
        return payload
    return None


def _acknowledge_inline_terminal(ctx: ToolContext, projected: Dict[str, Any]) -> None:
    """Credit body-retained bytes only in a complete actual tool-result view."""
    if projected.get("result_partial"):
        return
    try:
        payload = inline_terminal_payload(projected.get("result") or "")
        if payload is None:
            return
        delivery = payload["output_delivery"]
        from ouroboros.delegate_custody_current import run
        from ouroboros.artifacts import read_actor_source_bytes
        from ouroboros.delegate_shared import retry_result_status

        root, reader = custody.custody_root(ctx), str(getattr(ctx, "task_id", "") or "")
        entry = run(root, str(payload.get("run_id") or ""))
        if entry is None or not entry.output_complete or not entry.output_source or output_consumed_by_reader(entry, reader):
            return
        if reader != entry.task_id and retry_result_status(ctx, root, entry.run_id)[0] != custody.OWNED:
            return
        ref = entry.output_source
        delivered_sha = delivery.get("retained_sha256") or (delivery.get("artifact") or {}).get("sha256")
        if delivered_sha != entry.output_sha:
            return
        raw = read_actor_source_bytes(root, str(ref.get("task_id") or entry.task_id), ref)
        full = json.loads(raw)
        if any(payload.get(key) != value for key, value in full.items()):
            return
        text = raw.decode("utf-8")
        record_output_consumed(root, entry, artifact=entry.output_artifact, byte_length=len(raw),
            sha256=entry.output_sha, chars=len(text), lines=text.count("\n") + 1, reader_task_id=reader)
    except Exception:
        log.debug("Inline delegated output acknowledgement unavailable", exc_info=True)
        return  # A partial/malformed/unavailable projection never earns an EOF receipt.


def _staged_source_candidate(resolved: pathlib.Path) -> bool:
    """Read-free qualifier: only a delegated-run source-store file name can be one."""
    return (resolved.suffix == ".json" and resolved.name.startswith(_STAGED_SOURCE_PREFIX)
            and resolved.parent.name == _STAGED_SOURCE_CATEGORY
            and resolved.parent.parent.name == "source_handles")


def _staged_name(run_id: str, sha256: str = "") -> str:
    """The file a run's output is staged in, by its writers' own rules: with ``sha256`` in the source store, else on
    the task's own drive (before #1573)."""
    from ouroboros.artifacts import actor_source_reference

    safe = _safe_run_filename(run_id)
    return f"{safe}.json" if not sha256 else actor_source_reference(
        category=_STAGED_SOURCE_CATEGORY, source_id=f"{_STAGED_SOURCE_PREFIX}{safe}", data=b"", extension="json",
        measured={"sha256": sha256, "size": 0})["path"].rpartition("/")[2]


def _runs_named(drive: Any, name: str, sha256: str = ""):
    """The durable rows of the runs whose output is staged under ``name``, one at a time: a mind reads one answer, not
    the facts of every run there ever was. An ordinary id stands in the source store's name as it is; any other is
    found by the writers' rule over the ids alone, in their order."""
    from ouroboros import store
    from ouroboros.delegate_custody_current import run

    spelled = name.removeprefix(_STAGED_SOURCE_PREFIX).removesuffix(f"-{sha256}.json") if sha256 else ""
    if spelled and (row := run(drive, spelled)) is not None:
        yield row
    with store.open_store(drive, write=False) as txn:  # the key's own index: no fact of a run is read
        ids = [record["run_id"] for record in txn.conn.execute("SELECT run_id FROM custody_runs ORDER BY run_id")]
    for run_id in ids:
        if run_id != spelled and _staged_name(run_id, sha256) == name and (row := run(drive, run_id)) is not None:
            yield row


def _names_staged_source(drive: Any, entry: _RunCustody, resolved: pathlib.Path) -> bool:
    if not entry.output_source:
        return False
    try:
        return staged_source_path(drive, entry.output_source).resolve(strict=False) == resolved
    except ValueError:
        return False


def _acknowledge_staged_output(ctx: ToolContext, read_view: Any, original: str,
                              projected: Dict[str, Any],
                              shown_ranges: Optional[List[List[int]]] = None) -> None:
    """The ONE D7 credit: actual delivered ranges of the exact staged source.

    A legacy staging is the reader's own ``task_drive`` ``delegated_runs/<run>.json``;
    a retained one (#1573) must be EXACTLY the canonical file its custody row
    recorded (staging task plus source path), read through ``artifact_store`` or
    ``runtime_data`` — a name, category or equal text is no evidence, and the name
    test runs before any read or custody replay so unrelated reads cost nothing.
    Only the run's starter or its confirmed retry successor earns a receipt.
    """
    try:
        from ouroboros.tool_access import resource_root_path

        if not isinstance(read_view, dict):
            return
        opened_root = read_view.get("opened_root")
        path = pathlib.Path(read_view["target"])
        resolved = path.resolve(strict=False)
        legacy = opened_root == "task_drive"
        if legacy:
            artifact_dir = (resource_root_path(ctx, "task_drive") / _ARTIFACT_SUBDIR).resolve(strict=False)
            if resolved.parent != artifact_dir:
                return
        elif opened_root not in {"artifact_store", "runtime_data"} or not _staged_source_candidate(resolved):
            return
        raw = path.read_bytes()
        source_sha = hashlib.sha256(raw).hexdigest()
        if read_view.get("source_revision") != source_sha:
            return  # A replacement is not the source this invocation opened.
        content = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        ranges = _delivered_source_ranges(read_view, original, projected, content, shown_ranges)
        if ranges is None or (not ranges and content):
            return
        task_id = str(getattr(ctx, "task_id", "") or "")
        drive = custody.custody_root(ctx)

        def _is(entry: _RunCustody) -> bool:
            if legacy:
                return not entry.output_source and _staged_name(entry.run_id) == path.name
            return _names_staged_source(drive, entry, resolved)

        def _match(candidates: Any) -> Optional[_RunCustody]:
            return next((c for c in candidates if _is(c)), None)

        # Memo first; a restarted worker (empty or unrelated memo) falls through to the
        # durable rows, the same authority every other custody question consults.
        entry = _match(list(custody._CUSTODY.values())) or _match(
            _runs_named(drive, path.name) if legacy else _runs_named(drive, resolved.name, source_sha))
        if entry is None:
            return
        successor = entry.task_id != task_id
        if successor:
            from ouroboros.delegate_shared import retry_result_status

            status, entry, predecessor = retry_result_status(ctx, drive, entry.run_id)
            if status != custody.OWNED or entry is None or not predecessor or not _is(entry):
                return
        identity = f"{resolved}|{source_sha}"
        if successor:
            identity += f"|reader:{task_id}"
        complete = not content
        for start, end in ranges:
            complete = _covered_whole(identity, start, end, len(content))
        if not complete or output_consumed_by_reader(entry, task_id):
            return
        custody.record_output_consumed(
            drive, entry, artifact=entry.output_artifact if entry.output_source else f"{_ARTIFACT_SUBDIR}/{path.name}",
            byte_length=len(raw), sha256=source_sha, chars=len(content),
            lines=len(content.splitlines(keepends=True)), reader_task_id=task_id,
        )
    except Exception:
        log.warning("coverage acknowledgement for a staged delegated output failed", exc_info=True)


def published_output_ref(result: Any, sha256: str) -> tuple:
    """``(row, ref)`` of the one ``staged_output``, ``terminal_observation`` or ``other_*`` ref that
    ``result``'s own ``delegate_terminal_reconciliation.terminal_runs`` publishes under exactly this
    digest, else ``(None, None)``. The ref names its ACTUAL staging task; the caller reads it there."""
    audit = result.get("delegate_terminal_reconciliation") if isinstance(result, dict) else None
    rows = audit.get("terminal_runs") if isinstance(audit, dict) else None
    return next(((row, ref) for row in (rows if isinstance(rows, list) else []) if isinstance(row, dict)
                 for others in [row.get("other_staged_outputs")]
                 for observations in [row.get("other_terminal_observations")]
                 for ref in (row.get("staged_output"), row.get("terminal_observation"),
                             *(others if isinstance(others, list) else ()),
                             *(observations if isinstance(observations, list) else ()))
                 if isinstance(ref, dict) and str(ref.get("sha256") or "") == sha256), (None, None))


def delegated_output_source_projection(drive_root: Any, result: Any, sha256: Any,
                                       start_char: Any = None, end_char: Any = None) -> Dict[str, Any]:
    """Read one retained full delegated output that ``result`` itself publishes (#1573).

    Only a ref ``published_output_ref`` finds in this task result's own receipts qualifies,
    selected by its exact sha256: no digest search, filesystem scan or engine call. The bytes come from the
    ACTUAL staging task's store on the canonical root, verified against the published
    size and hash, so a reader on any drive gets the same exact source. Discovery, never
    consumption: this read is not the D7 acknowledgement and records nothing.
    """
    from ouroboros.artifacts import read_actor_source_bytes, text_source_range_projection

    unavailable: Dict[str, Any] = {"schema": 1, "kind": "delegated_run_output", "status": "unavailable"}
    wanted = str(sha256 or "").strip().lower()
    if len(wanted) != 64 or wanted.strip("0123456789abcdef"):
        return {**unavailable, "reason": "source_ref_invalid"}
    row, staged = published_output_ref(result, wanted)
    if row is None:
        return {**unavailable, "reason": "source_not_published", "requested_sha256": wanted}
    facts = {"run_id": str(row.get("run_id") or ""), "staging_task_id": str(staged.get("task_id") or ""),
             "sha256": wanted, "source_complete": staged.get("complete") is True}
    if staged.get("content_kind") == "terminal_observation":
        facts["content_kind"] = "terminal_observation"  # exact read-back, not proof of full engine output
    ref = {key: staged.get(key) for key in ("kind", "root", "path", "size", "sha256")}
    try:
        raw = read_actor_source_bytes(drive_root, facts["staging_task_id"], ref)
        projection, reason = text_source_range_projection(
            raw.decode("utf-8"), unavailable["kind"], start_char, end_char)
    except ValueError as exc:
        reason = "source_identity_mismatch" if "verification" in str(exc) else "source_ref_invalid"
        return {**unavailable, **facts, "reason": reason}
    except (OSError, RuntimeError):
        return {**unavailable, **facts, "reason": "source_unavailable"}
    # A retained ENGINE PREVIEW stays an explicit gap: the bytes are exact, the result is not whole.
    status = "available" if facts["source_complete"] else "incomplete"
    return {**(projection or unavailable), "status": status, **facts, **({"reason": reason} if reason else {})}


# -- bounded delivery of a structured payload (moved with the size-gate split;
# `tools.delegate` re-exports these names) ------------------------------------

_PREVIEW_STEPS = (6_000, 3_000, 1_200, 400, 0)
_BULK_FIELDS = ("final_summary", "primary_output")
_STRUCTURED_FIELDS = ("outcome_banner", "outcome_facts", "output_conformance", "failure")


def _preview_payload(full: Dict[str, Any], text: str, artifact: Optional[Dict[str, Any]],
                     budget: int, consumed: bool = False, full_ok: bool = True,
                     full_note: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Shrink the inline view until it FITS, and say so in typed fields.

    The bulk fields are renamed to ``*_preview`` rather than silently shortened: a
    consumer reading ``primary_output`` gets nothing instead of a cut string it would
    mistake for the whole answer.

    ``consumed`` is the DURABLE fact (the D7 acknowledgement row exists), never an
    assumption: on first delivery it is False, and a re-wait on the same terminal run
    reports True only after the artifact really was read whole. ``full_ok`` is whether
    the staged content is the VERIFIED full result; ``full_note`` is the typed
    disclosure of how the engine's bounded primary-output preview was (or was not)
    resolved to the full artifact.
    """
    delivery: Dict[str, Any] = {
        "complete": False,
        "consumed": bool(consumed),
        "inline_is_preview": True,
        "total_chars": len(text),
        "artifact": artifact,
        "read_next": ({"tool": "read_file", "root": artifact["root"], "path": artifact["path"],
                       "start_line": 1, "max_lines": 2000} if artifact else None),
        "note": (
            (("PARTIAL inline, but the staged artifact has already been read whole — the "
              "durable acknowledgement exists, so this result counts as obtained."
              if consumed else
              "PARTIAL. The inline fields are a bounded preview; the whole terminal payload "
              "is the artifact above. Read it in chunks with read_file(root=..., path=..., "
              "start_line=N, max_lines=M) — start_line is a stable cursor over an immutable "
              "file — until your reads have covered EVERY character, contiguously. Delivery "
              "is char-bounded: a window longer than the tool-result budget is cut at "
              "delivery, and the cut remainder only counts as read once you advance WITHIN "
              "it via start_char. A review or research result is NOT consumed, and must not "
              "be reported as its verdict, until the whole artifact has been read.")
             if full_ok else
             (str(full_note.get("note") or "") if isinstance(full_note, dict)
              and full_note.get("status") == "content_withheld" else
              "PARTIAL and INCOMPLETE AT THE SOURCE: the engine reported its primary output "
              "as a bounded preview and the full artifact could not be matched to the size "
              "or the preview the run itself reported (see primary_output_full; the engine "
              "publishes no content hash for it, so that match is the whole of the check). "
              "Treat this result as incomplete evidence, not as "
              "the verdict; it can never be acknowledged as fully read."))
            if artifact else
            "PARTIAL and UNRECOVERABLE INLINE: the full payload could not be retained. "
            "Treat this result as incomplete evidence, not as the verdict."
        ),
    }
    if full_note is not None:
        delivery["primary_output_full"] = full_note
    payload: Dict[str, Any] = {}
    for preview_chars in _PREVIEW_STEPS:
        payload = {key: value for key, value in full.items() if key not in _BULK_FIELDS}
        for field in _BULK_FIELDS:
            raw = full.get(field)
            if raw is None:
                continue
            body = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
            payload[f"{field}_preview"] = body[:preview_chars]
        for field in _STRUCTURED_FIELDS:
            value = payload.get(field)
            if value is not None and len(json.dumps(value, ensure_ascii=False)) > preview_chars:
                payload[field] = {"omitted": "see output_delivery.artifact"}
        payload["output_delivery"] = delivery
        # Same threshold as the complete branch: the headroom covers the JSON scaffold
        # and the settlement block the caller appends afterwards.
        if len(json.dumps(payload, ensure_ascii=False, indent=2)) <= budget - _PAYLOAD_ENVELOPE_HEADROOM:
            return payload
    return payload


# Tolerance for the preview-prefix consistency check below: the engine redacts the
# preview over a bounded prefix window with a 1 KiB overlap, so a secret spanning the
# preview boundary may redact differently in the full serve than in the preview tail.
_PREVIEW_PREFIX_SLACK = 2_048
_EARLIER_PATH = "final/earlier-assistant-output.md"
_EARLIER_FIELDS = ("earlierAssistantOutput", "earlierAssistantOutputUnavailable")  # the engine's own wire fields
_EARLIER_READ = "earlierAssistantOutputRead"  # this host's disclosure of its own read that failed


def _terminal_answer_stamp(detail: dict) -> Optional[tuple]:
    from ouroboros.delegate_custody_usage import run_names, summary_of

    summary = summary_of(detail)
    if summary.get("state") != "succeeded" or summary.get("contentWithheld"):
        return None
    attempts = detail.get("attemptExecution")
    if attempts is not None and (not isinstance(attempts, list) or any(not isinstance(row, dict) for row in attempts)):
        return None
    ids = tuple(row.get("attemptId") for row in attempts or [])
    finished, seq = summary.get("finishedAt"), detail.get("lastSeq")
    if (any(i is not None and not isinstance(i, str) for i in ids)
            or (seq is not None and (type(seq) is not int or seq < 0))
            or (finished is not None and not isinstance(finished, str))):
        return None
    if not (seq or any(i and i.strip() for i in ids) or (finished or "").strip()):
        return None
    return run_names(detail), finished, seq, ids


def _without_earlier_output(primary: dict) -> dict:
    return {key: value for key, value in primary.items() if key not in (*_EARLIER_FIELDS, _EARLIER_READ)}


def terminal_answer_identity(detail: dict, run_id: str) -> str:
    """Bind the original terminal revision and primary metadata without keeping its preview twice."""
    from ouroboros.delegate_custody_usage import summary_of
    from ouroboros.utils import sha256_text

    stamp, primary = _terminal_answer_stamp(detail), detail.get("primaryOutput")
    text = primary.get("text") if isinstance(primary, dict) else None
    if not stamp or run_id not in stamp[0] or not isinstance(text, str) or not text.strip():
        return ""
    return sha256_text(json.dumps((sorted(stamp[0]), *stamp[1:], summary_of(detail).get("outputConformance"),
                                   _without_earlier_output(primary)), sort_keys=True, ensure_ascii=True))


def kept_terminal_identity(root: Any, run_id: str, stamp: Any) -> str:
    """The succeeded terminal a review's saved final was read from: its own ``stamp`` or, where it was saved before
    finals were stamped, that of the run's own observation this host retained, read once by its address and under the
    run's name. "" where neither is usable (never kept, damaged): only the final's exact bytes can prove it then. An
    observation that exists but does not read now raises, so the read it would settle stays owed."""
    from ouroboros.delegate_custody_current import run
    from ouroboros.review_seat_outcome import read_gap, retained_terminal_detail

    if stamp or not ((entry := run(root, run_id)) and entry.terminal_source):
        return str(stamp or "")
    try:
        detail = retained_terminal_detail(root, entry.task_id, run_id, "succeeded", entry.terminal_source, require_name=True)
    except (OSError, ValueError) as exc:
        if read_gap(exc):
            raise
        return ""
    return terminal_answer_identity(detail, run_id) if detail else ""


def earlier_read_retry(primary: Any) -> str:
    """The retry class of this host's own failed read of the earlier assistant output: ``transient`` while a later
    read may still deliver it (or the engine's own answer about it), ``changed_input`` when none can; "" otherwise."""
    note = primary.get(_EARLIER_READ) if isinstance(primary, dict) else None
    return str(note.get("retry") or "") if isinstance(note, dict) else ""


def resolve_terminal_primary(gateway: Any, run_id: str, detail: dict, *, timeout_sec: Optional[float] = None,
                             expected_store: str = "", halt: Any = lambda: None) -> tuple:
    """The terminal's final answer (B) resolved by its own check, with the earlier assistant output (A) read once beside
    it: ``(primary_output, full_ok, disclosure)`` of ``_resolve_full_primary_output`` for B, A's fields added.

    A is attested only by the opt-in read of THIS terminal (``_earlier_addon``); a bare observation's own earlier fields
    are never trusted and never sent on. B keeps the size-or-preview-prefix check of an engine that announces no opt-in
    (or none yet known); an engine that announces it states the contract of both files, so its B is read with strict
    UTF-8 and its preview as a prefix (``check="prefix"``). ``timeout_sec`` bounds the catalog and the opt-in read like
    the caller's own observation. ``halt`` is asked after each read of A: what it raises leaves the rest, B too, unread."""
    observed = detail.get("primaryOutput")
    if not isinstance(observed, dict):
        return _resolve_full_primary_output(gateway, run_id, observed)
    observed = _without_earlier_output(observed)
    addon, announced = _earlier_addon(gateway, run_id, detail, observed, timeout_sec=timeout_sec,
                                      expected_store=expected_store, halt=halt)
    halt()
    primary, ok, disclosure = _resolve_full_primary_output(gateway, run_id, observed, expected_store=expected_store,
                                                           check="prefix" if announced else "size_or_prefix")
    return ({**primary, **addon} if addon else primary), ok, disclosure


def refresh_terminal_primary(gateway: Any, run_id: str, detail: dict, retained: Any, *,
                             timeout_sec: Optional[float] = None, disclosure: Optional[dict] = None) -> tuple:
    """A retained resolution retried for what it still owes, and only that: B while it is a preview, and A while a read
    of ours failed for now (``earlier_read_retry``: a refusal, a timeout, or no transport at all), bound again to the
    original observation ``detail``. B keeps the check its first read negotiated: an engine that announced the opt-in
    (named in the kept ``disclosure`` even where it reported no earlier turn, or proven by an engine field kept)
    states its final's contract. A read of A that fails for now again keeps what was kept, so a retry that brings
    nothing changes no byte."""
    if not isinstance(retained, dict):
        return _resolve_full_primary_output(gateway, run_id, retained)
    kept = {key: retained[key] for key in (*_EARLIER_FIELDS, _EARLIER_READ) if key in retained}
    announced = any(key in retained for key in _EARLIER_FIELDS) or (disclosure or {}).get("check") == "prefix"
    observed = detail.get("primaryOutput")
    if earlier_read_retry(retained) == "transient" and isinstance(observed, dict):
        fresh, read = _earlier_addon(gateway, run_id, detail, _without_earlier_output(observed),
                                     timeout_sec=timeout_sec)
        announced = announced or read
        if earlier_read_retry(fresh) != "transient":  # settled: A's text, a lasting gap, or no A on this engine
            kept = fresh
    primary, ok, disclosure = _resolve_full_primary_output(gateway, run_id, _without_earlier_output(retained),
                                                           check="prefix" if announced else "size_or_prefix")
    return ({**primary, **kept} if kept else primary), ok, disclosure


def earlier_output_read(gateway: Any, run_id: str, detail: dict, *, timeout_sec: Optional[float] = None,
                        expected_store: str = "", owed: bool = False, halt: Any = lambda: None) -> dict:
    """Only A's fields, read through the opt-in for the observation ``detail`` (a reader that already holds B whole).
    ``halt`` is asked after each read."""
    observed = detail.get("primaryOutput")
    if owed and (not terminal_answer_identity(detail, run_id) or gateway is not None and
                 (not callable(getattr(gateway, "operations", None)) or
                  not callable(getattr(gateway, "get_run_with_earlier_output", None)))):
        return {_EARLIER_READ: {"stage": "detail", "retry": "transient", "reason": "terminal_not_readable"}}
    if not isinstance(observed, dict):
        return {}
    earlier = _earlier_addon(gateway, run_id, detail, _without_earlier_output(observed),
                            timeout_sec=timeout_sec, expected_store=expected_store, halt=halt)[0]
    halt()
    if owed and earlier.get(_EARLIER_FIELDS[1]) == "terminal_identity_mismatch":
        earlier[_EARLIER_READ] = {"stage": "detail", "retry": "transient"}
    return earlier


def _earlier_read_failure(stage: str, exc: Exception, *, expected_store: str = "") -> Dict[str, Any]:
    from ouroboros.delegate_capture_attempt import failure_retry
    from ouroboros.delegate_custody import answering_store_id

    # A run-detail 404 can come from a replaced store even after a good handshake. An
    # artifact gap within the attested observation remains a different/no-content fact.
    unproved = (stage == "detail" and getattr(exc, "status_code", 0) == 404
                and (not expected_store or answering_store_id(exc) != expected_store))
    return {"stage": stage, "retry": "transient" if unproved else failure_retry(exc),
            "reason": truncate_review_artifact(f"{getattr(exc, 'code', type(exc).__name__)}: {exc}", 300)}


def _earlier_addon(gateway: Any, run_id: str, detail: dict, observed: dict, *, timeout_sec: Optional[float] = None,
                   expected_store: str = "", halt: Any = lambda: None) -> Tuple[Dict[str, Any], bool]:
    """``(A's fields, whether this engine announces the opt-in)`` for a successful terminal with an answer; ``({},
    False)`` where no earlier answer applies to the observation or the transport has no opt-in.

    The catalog decides support (``earlier_output_supported``): an engine that does not announce the parameter has no
    A. Support no read could establish (no transport yet, a catalog that cannot be read) is unknown: only the failed
    read is disclosed, owed to a later read where it may heal, never a gap. The opt-in answer must carry this
    observation's stamp and the same B, else ``terminal_identity_mismatch``."""
    from inspect import getattr_static

    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.gateways.claudexor_observation import earlier_output_supported

    stamp = _terminal_answer_stamp(detail)
    if (stamp is None or run_id not in stamp[0] or not isinstance(observed.get("text"), str)
            or not observed["text"].strip()):
        return {}, False
    if gateway is None:
        return {_EARLIER_READ: {"stage": "transport", "retry": "transient", "reason": "no_transport"}}, False
    if (getattr_static(gateway, "get_run_with_earlier_output", None) is None
            or getattr_static(gateway, "operations", None) is None):
        return {}, False  # a transport without the opt-in, such as a linked Ouroboros
    try:
        if not earlier_output_supported(gateway.operations(timeout_sec=timeout_sec)):
            return {}, False
    except ClaudexorUnavailable as exc:
        return {_EARLIER_READ: _earlier_read_failure("catalog", exc)}, False
    halt()
    try:
        extra = gateway.get_run_with_earlier_output(run_id, timeout_sec=timeout_sec)
    except ClaudexorUnavailable as exc:
        expected = _store_for_404(exc, gateway, expected_store)
        return {_EARLIER_FIELDS[1]: "terminal_read_unavailable",
                _EARLIER_READ: _earlier_read_failure("detail", exc, expected_store=expected)}, True
    halt()
    updated = extra.get("primaryOutput") if isinstance(extra, dict) else None
    if (not isinstance(updated, dict) or _terminal_answer_stamp(extra) != stamp
            or observed != {key: value for key, value in updated.items() if key not in _EARLIER_FIELDS}):
        return {_EARLIER_FIELDS[1]: "terminal_identity_mismatch"}, True
    return _earlier_output_fields(gateway, run_id, updated, timeout_sec=timeout_sec, expected_store=expected_store), True


def _earlier_output_fields(gateway: Any, run_id: str, primary: dict, *, timeout_sec: Optional[float] = None,
                           expected_store: str = "") -> dict:
    """The opt-in answer's A, checked against the engine's own report of it: ``bytes`` is the file's whole size and
    the engine masks neither the inline text nor the served artifact (claudexor control-api ``primary-output.ts``,
    ``artifact-read.ts``), so an untruncated text matches it byte for byte and a preview's artifact is read exactly
    (``check="exact"``). The engine's own reason for a missing A is kept in its words."""
    field, unavailable = _EARLIER_FIELDS
    if not any(key in primary for key in _EARLIER_FIELDS):
        return {}  # this answer has no earlier turn
    earlier, reason = primary.get(field), primary.get(unavailable)
    if field not in primary:
        return {unavailable: reason.strip() if isinstance(reason, str) and reason.strip() else "malformed_earlier_output"}
    if (unavailable in primary or not isinstance(earlier, dict) or earlier.get("path") != _EARLIER_PATH
            or not isinstance(earlier.get("text"), str) or not earlier["text"].strip()
            or type(earlier.get("truncated")) is not bool
            or type(earlier.get("bytes")) is not int or earlier["bytes"] <= 0):
        return {unavailable: "malformed_earlier_output"}
    if not earlier["truncated"]:
        try:
            exact = len(earlier["text"].encode("utf-8")) == earlier["bytes"]
        except UnicodeEncodeError:
            exact = False
        if not exact:
            return {unavailable: "malformed_earlier_output"}
    earlier = {key: earlier[key] for key in ("path", "text", "bytes", "truncated")}
    complete, ok, disclosure = _resolve_full_primary_output(gateway, run_id, earlier, check="exact",
                                                          timeout_sec=timeout_sec, expected_store=expected_store)
    return {field: complete} if ok else {unavailable: "artifact_unavailable", _EARLIER_READ: {"stage": "artifact", **disclosure}}


def _store_for_404(exc, gateway, expected_store):
    from ouroboros.delegate_custody import answering_store_id

    return (expected_store or getattr(gateway, "store_identity", "")) if (
        getattr(exc, "status_code", 0) == 404 and answering_store_id(exc)) else ""


def _resolve_full_primary_output(gateway: Any, run_id: str, primary: Any, *, check: str = "size_or_prefix",
                                 timeout_sec: Optional[float] = None, expected_store: str = ""
                                 ) -> Tuple[Any, bool, Optional[Dict[str, Any]]]:
    """Resolve the engine's bounded primary-output preview to the verified FULL text.

    ``primaryOutput.text`` on the run detail is a 256 KiB PREVIEW (control-api
    ``PRIMARY_OUTPUT_PREVIEW_BYTES``), with ``bytes`` (on-disk size) and ``truncated``
    beside it. A truncated preview must NEVER be staged, delivered or acknowledged as
    the result: the full file is fetched from ``GET /v2/runs/:id/artifacts/<path>`` and
    verified against what the run reported before it may wear the plain name.

    The engine reports NO content hash for the primary output, so verification is what
    the contract actually offers: the served size equal to the reported ``bytes``
    (exact), or — because the artifact route serves text through ``redactSecrets``,
    which can legally change the length — the fetched text carrying the preview as its
    prefix (up to a bounded slack at the preview boundary, where the engine's own
    redaction overlap can differ). Anything less keeps the preview, marked incomplete,
    with a typed disclosure — never a partial result wearing a full one's name.

    ``check`` names the contract the report is read under. ``size_or_prefix`` is the
    one above, for an engine that announces no earlier-output opt-in (or none known yet).
    An engine that announces it describes both files of the pair (claudexor control-api
    ``primary-output.ts``, ``artifact-read.ts``: ``bytes`` is the whole file's size and
    nothing is masked), so ``prefix`` (its final) decodes strict UTF-8, begins with the
    preview (the slack only at a long preview's boundary) and must be longer than it: a
    served repeat of the truncated preview is no whole file, a length that masking changed
    still passes. ``exact`` (the earlier output, whose preview is only 16 KiB, so a prefix
    alone would be a guess) needs strict UTF-8, ``bytes`` exactly and the whole preview.
    A stricter check is named in the disclosure (``check``), which the output keeps, so a
    later retry of the same file reads it under the same contract. ``timeout_sec``, when
    given, bounds the artifact read like its caller's own; otherwise the client default.

    Returns ``(primary_output, full_ok, disclosure)``; ``disclosure`` is None when the
    engine never reported a truncation.
    """
    if not isinstance(primary, dict) or primary.get("truncated") is not True:
        return primary, True, None
    path = str(primary.get("path") or "")
    reported_bytes = primary.get("bytes")
    preview_text = primary.get("text") if isinstance(primary.get("text"), str) else ""
    disclosure: Dict[str, Any] = {"requested": True, "fetched": False, "verified": "",
                                  "path": path, "reported_bytes": reported_bytes,
                                  **({"check": check} if check != "size_or_prefix" else {})}
    if not path or gateway is None:
        disclosure["reason"] = "no_artifact_path" if not path else "no_transport"
        disclosure["retry"] = "changed_input" if not path else "transient"
        return primary, False, disclosure
    try:
        raw = gateway.get_run_artifact(run_id, path, **({"timeout_sec": timeout_sec} if timeout_sec is not None else {}))
    except Exception as exc:
        from ouroboros.delegate_capture_attempt import failure_retry
        from ouroboros.delegate_custody import answering_store_id

        expected = _store_for_404(exc, gateway, expected_store)
        replaced = expected and answering_store_id(exc) != expected
        disclosure["retry"] = "transient" if replaced else failure_retry(exc)
        disclosure["reason"] = truncate_review_artifact(f"{getattr(exc, 'code', type(exc).__name__)}: {exc}", 300)
        return primary, False, disclosure
    disclosure["fetched"] = True
    disclosure["fetched_bytes"] = len(raw)
    try:
        full_text = raw.decode("utf-8", errors="replace" if check == "size_or_prefix" else "strict")
    except UnicodeDecodeError:
        return primary, False, {**disclosure, "reason": "invalid_utf8", "retry": "changed_input"}
    prefix = preview_text[:max(0, len(preview_text) - _PREVIEW_PREFIX_SLACK)]
    sized = isinstance(reported_bytes, int) and not isinstance(reported_bytes, bool) and len(raw) == reported_bytes
    if check == "exact":
        whole = sized and bool(preview_text) and full_text.startswith(preview_text)
    elif check == "prefix":
        whole = bool(preview_text) and full_text.startswith(prefix or preview_text) and len(full_text) > len(preview_text)
    else:
        whole = sized or (bool(prefix) and full_text.startswith(prefix) and len(full_text) >= len(preview_text))
    if not whole:
        if check == "size_or_prefix":
            return primary, False, {**disclosure, "reason": "verification_failed_size_and_prefix"}
        return primary, False, {**disclosure, "reason": "verification_failed_size_or_prefix", "retry": "changed_input"}
    disclosure["verified"] = "size" if sized else "preview_prefix"
    resolved = {**primary, "text": full_text, "truncated": False,
                "full_fetched": True, "verified_by": disclosure["verified"]}
    return resolved, True, disclosure
