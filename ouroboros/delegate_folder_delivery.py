"""A folder copy's apply and discard through the engine's journaled delivery, and custody's record of both.

Applying a copy (``integrate_directory_result``): the engine journals each apply and discard under
its Idempotency-Key and answers that key again with its first outcome. A lost reply, an engine that
could not record the run's state, or an answer whose record could not be saved keeps an apply's intent
open: only its recorded request under its key settles it, or an acknowledged reject has the engine
discard what it still holds, keeping whatever that apply wrote. A confirmed refusal is recorded with its
receipt, what it wrote, what it may have left half made and the folders it may have made; it alone spends
its key. A partial delivery records every change its selection covered, those found in place included.
A later explicit apply sends only changes no earlier apply delivered, whatever the target now holds, and
holds back for comparison a half-made change and what lies under it, a folder an apply may have made, a
change whose writing would make again a folder an apply delivered or may have made that is missing now
(the engine makes every missing folder above what it writes), a change below a file or link of the original
whose own change is not sent with it (the engine checks a request on a copy of the original), and a folder
entry above any of these (``apply_plan``). After a recorded apply, a refusal that wrote nothing included, it also
holds back a change below a link of the original and the folder entries above it, as the engine reads no path
through a link; a first apply sends its selection as given. What a refused apply found
in place only the engine's delivery record names, read as the engine wrote it
(``engine_delivered``). Older hosts named neither what a refusal wrote nor what a partial delivery found in
place, nor kept an open intent's request: such a copy sends no apply (``older_apply``) unless each partial
delivery's key proves its request (``older_covered``); its files stay readable and reject stays available.
If the engine answers a discard that nothing of the run is left (``_nothing_held``) and the run detail
shows this exact manifest wholly applied (``delivered_before``), reject closes the copy as applied; a
discard the journal answered for good is asked again under a new key, any other under the same key.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from ouroboros import delegate_custody as custody


def _ancestors(path):
    """The folder prefixes above PATH as the engine's selector rule reads them: ``a`` and ``a/b`` for ``a/b/c``."""
    parts = path.split("/")
    return ("/".join(parts[:end]) for end in range(1, len(parts)))


def _selects(path, chosen):
    """The engine's selector rule over the set CHOSEN: ``None`` selects everything, a selector its exact path and,
    as a folder prefix, everything under it."""
    return chosen is None or path in chosen or any(prefix in chosen for prefix in _ancestors(path))


def _chosen(paths):
    return None if paths is None else set(paths)


_COMPARED = {"file": ("sha256", "sizeBytes", "mode"), "directory": ("mode",), "symlink": ("target",)}


def _changed(row):
    """A recorded change as the engine's ``sameWorkspaceFile`` reads one: an unknown preimage always differs."""
    before, after = row.get("before"), row.get("after")
    if before == "unknown":
        return True
    if not isinstance(before, dict) or not isinstance(after, dict):
        return before != after  # a creation or a removal; no file on either side is no change
    names = _COMPARED.get(before.get("kind"))
    return before.get("kind") != after.get("kind") or names is None or any(before.get(n) != after.get(n) for n in names)


def _selection(paths):
    """A selection as an open intent records it: a repeat of it in another order is the same selection."""
    return None if paths is None else sorted(set(paths))


def _listed(paths, shown=20):
    """PATHS in prose, the first SHOWN of them and how many more."""
    paths = list(paths)
    return ", ".join(paths[:shown]) + (f" and {len(paths) - shown} more" if len(paths) > shown else "")


def _deliverable(entries, request):
    """The rows of the changes REQUEST lets the engine write (``deliverableWorkspaceChanges``): each recorded change
    its selectors select whose preimage is known; one whose preimage is unknown stays the engine's custody fact."""
    chosen = _chosen(request.get("paths"))
    return [row for row in entries if _changed(row) and row.get("before") != "unknown" and _selects(row["path"], chosen)]


def _touched(entries, request):
    """The paths REQUEST lets the engine change: each deliverable change it selects and, above one it writes, every
    folder, which the engine makes when it is missing then (``ensureTargetParents``), whatever the manifest said
    stood there. An unchanged entry beside them is never written, so its rights are not asked."""
    rights = set()
    for row in _deliverable(entries, request):
        rights.add(row["path"])
        if row.get("after") is not None:
            rights.update(_ancestors(row["path"]))
    return sorted(rights)


def _replaces(row):
    """Whether the engine removes ROW's original before its new state exists: a folder and a file or symlink trading
    places (``applyWorkspaceFiles``)."""
    before, after = row.get("before"), row.get("after")
    return (isinstance(before, dict) and isinstance(after, dict)
            and (before.get("kind") == "directory") != (after.get("kind") == "directory"))


def _stopped_at(receipt):
    """Where a refused delivery says it stopped: only a stop for want of room names its path (``refusal.paths``)."""
    refusal = receipt.get("refusal") if isinstance(receipt.get("refusal"), dict) else {}
    paths = refusal.get("paths") if refusal.get("code") == "space_insufficient" else None
    return [path for path in paths if isinstance(path, str)] if isinstance(paths, list) and paths else []


def unfinished_paths(receipt, entries, request):
    """``(uncertain, made)``: what a refused apply of REQUEST may have left by its RECEIPT, beyond what it wrote.

    Nothing when it changed nothing (``treeMutated`` false: it stopped before any write). Otherwise the change it was
    writing when it stopped (a stop for want of room names it; with no stop named, any unwritten change of REQUEST
    may be it) may have changed the target before failing: an exchange of a folder and a file removes its original
    first (``_replaces``: UNCERTAIN), a new folder may stand without its mode, and every folder above it may have
    been made (``ensureTargetParents``): MADE. A file's bytes are staged and renamed over their path, never half
    written."""
    if receipt.get("treeMutated") is not True:
        return [], []
    written, stopped = set(_written(receipt)), _stopped_at(receipt)
    rows = {row["path"]: row for row in _deliverable(entries, request) if row["path"] not in written}
    named = stopped if stopped and set(stopped) <= set(rows) else list(rows)
    made = {prefix for path in named for prefix in _ancestors(path)}
    made.update(path for path in named if rows[path].get("before") is None
                and (rows[path].get("after") or {}).get("kind") == "directory")
    return sorted(path for path in named if _replaces(rows[path])), sorted(made)


_KEPT = {"unfinished": "an earlier apply may have left it changed but incomplete",
         "under": "it lies under such a path",
         "made": "a new folder an earlier apply may have made: its own entry is never sent again",
         "gone": "a folder above it that an earlier apply delivered or may have made is missing now, and sending it "
                 "would make that folder again",
         "link": "a folder above it replaced a link: the engine reads no path through a link, and its check on a copy "
                 "of the original still holds that link, so sending it, with that folder or without, would refuse the "
                 "whole apply",
         "folder": "a folder entry the engine applies with everything under it, delivered or held-back files included",
         "baseline": "a folder above it replaced a file or link and is not sent with it: the engine checks each apply "
                     "on a copy of the original, where that file or link still stands, so sending it would refuse the "
                     "whole apply"}
COMPARE = ("Compare with the run's files (manifest_read; each file_outputs row with side \"after\" holds the run's bytes "
           "for its source_path) and write what you keep with your ordinary file tools.")


def kept_text(kept):
    """KEPT (path to its ``_KEPT`` reason) in words: what an apply holds back from the engine, and why."""
    return "Kept for comparison, never sent: " + "; ".join(
        f"{_listed([path for path, why in kept.items() if why == reason])} ({text})"
        for reason, text in _KEPT.items() if reason in kept.values()) + ". " + COMPARE


def _present(target, path, seen):
    """Whether PATH stands in the target folder now as a folder, every folder above it too: its own metadata through
    the work domain's reader, which follows no link (``work_domain.kind``); an unreadable one is not there."""
    from ouroboros import work_domain

    if path not in seen:
        parent = path.rpartition("/")[0]
        try:
            seen[path] = (not parent or _present(target, parent, seen)) and work_domain.kind(target / path) == "dir"
        except OSError:
            seen[path] = False
    return seen[path]


def apply_plan(entry, entries, paths, delivered=frozenset(), present=lambda path: False):
    """``(request, kept, refusal, standing)`` of a folder-copy apply of PATHS, selectors read as the engine reads them.

    A selector covering no recorded change is refused before any intent. Until an apply of this copy delivered
    something or may have changed the target unreported, the request carries the selection as given: a first apply's
    always; after refusals recorded with nothing written, any but one covering a change below a link of the original,
    which the engine refuses whole every time. After that it
    names only the selected changes still owed, never one an earlier apply delivered (``RunCustody.patch_applied_paths``
    and DELIVERED, what the engine's own record or a proven older request adds), whatever the target holds now. KEPT
    names, with its reason, each owed change held back: one an apply may have left unfinished (``unfinished_paths``)
    and every change under it; a new folder it may have made; a change whose writing would make again a folder an
    earlier apply delivered or may have made, missing now (PRESENT reads the target folder as it stands: the engine
    makes every missing folder above what it writes); a change below a link of the original, its own change sent or
    not: the engine reads no path through a link (``workspaceFilePath``), and its check copy still holds it; a folder
    entry above a delivered or kept path, which the engine applies with everything under it, so a link's own entry
    stays too; and a change below a file or link of the original whose own change is not sent with it: the engine
    checks a request on a copy of the original (``finalVerifyFiles``), cannot make that change there and would refuse
    every change beside it. The rest is sent; when nothing is left, nothing is sent.
    STANDING names the folders the request needs still there when it is sent (``integrate_directory_result`` checks
    them again before resending an open intent)."""
    chosen = _chosen(paths)
    changes = [row["path"] for row in entries if _changed(row) and _selects(row["path"], chosen)]
    covered = {*changes, *(prefix for path in changes for prefix in _ancestors(path))}
    if unmatched := [selector for selector in paths or () if selector not in covered]:
        return None, {}, ("⚠️ TOOL_ARG_ERROR (integrate_delegated_patch): paths names no recorded change: "
                          f"{', '.join(unmatched)}."), []
    delivered = {*entry.patch_applied_paths, *delivered}
    unfinished, made = (set(entry.patch_delivery.get(name) or ()) for name in ("uncertain", "made"))
    request = {"target": {"kind": "original_project"}, "mode": "apply"}
    rows, kept = {row["path"]: row for row in entries}, {}
    links = {path for path, row in rows.items()  # a link of the original: the engine reads no path through it
             if isinstance(row.get("before"), dict) and row["before"].get("kind") == "symlink"}
    linked = entry.patch_apply_refusals and any(links.intersection(_ancestors(path)) for path in changes)
    if not (delivered or unfinished or made or linked):
        return ({**request, "paths": list(paths)} if paths is not None else request), {}, "", []
    anchors = {*made, *delivered, *(prefix for path in delivered | unfinished | made for prefix in _ancestors(path))}
    for path in (path for path in changes if path not in delivered):
        prefixes = list(_ancestors(path))  # a made folder's own creation would make it again; any write, its parents
        if why := ("unfinished" if path in unfinished else "under" if unfinished.intersection(prefixes) else
                   "made" if path in made and rows[path].get("before") is None else
                   "gone" if rows[path].get("after") is not None and any(
                       prefix in anchors and not present(prefix) for prefix in prefixes) else
                   "link" if links.intersection(prefixes) else ""):
            kept[path] = why
    above = {prefix for path in delivered | set(kept) for prefix in _ancestors(path)}
    kept.update((path, "folder") for path in changes if path in above and path not in delivered and path not in kept)
    sent = {path for path in changes if path not in delivered and path not in kept}
    originals = {path for path, row in rows.items()  # a file or link in the original, as the engine's check copy holds
                 if isinstance(row.get("before"), dict) and row["before"].get("kind") != "directory"}
    kept.update((path, "baseline") for path in sent if rows[path].get("before") != "unknown"
                and any(prefix in originals and prefix not in sent for prefix in _ancestors(path)))
    request["paths"] = [path for path in changes if path not in delivered and path not in kept]
    if request["paths"]:
        return request, kept, "", sorted({prefix for path in request["paths"] if rows[path].get("after") is not None
                                          for prefix in _ancestors(path) if prefix in anchors})
    problem = (kept_text(kept) + " Nothing was sent; reject discards what remains without touching the target folder."
               if kept else "earlier applies already delivered every selected change; nothing was sent.")
    return request, kept, f"⚠️ TOOL_ARG_ERROR (integrate_delegated_patch): {problem}", []


def apply_attempt_key(entry, manifest_sha, request):
    """The Idempotency-Key a folder-copy apply of REQUEST sends: the body's digest and its attempt.

    The engine journals an apply under its key and answers that key again with its first outcome, a refusal
    included. Only a refusal recorded with its key spends it: after N of them the attempt is ``:N``, so a lost
    reply or a host stop before sending is resent under the same key, and a request after a recorded refusal
    is a new one. Every key this host mints names its attempt; an older host's names none (``older_apply``)."""
    return f"{_request_digest(entry, manifest_sha, request)}:{entry.patch_apply_refusals}"


def _request_digest(entry, manifest_sha, request):
    """The digest an apply key carries of its exact REQUEST (an older host's key is this digest alone)."""
    return sha256(json.dumps([entry.run_id, manifest_sha, request], sort_keys=True).encode()).hexdigest()


def older_covered(entry, manifest_sha, entries):
    """What older hosts' partial deliveries of this copy covered, or ``None`` when one's request is not proven.

    Such a delivery names only what it wrote. Its intent's key is the digest of its exact request, so a request whose
    digest matches is proven: the whole result, or exactly the files it wrote (as listed or sorted). An applied
    delivery covered every deliverable change it selected, those it found already in place included; for any other
    request what it found in place, and so what it delivered, is not known."""
    covered = set()
    for older in entry.patch_delivery.get("older") or ():
        for paths in (None, older["written"], sorted(older["written"])):
            request = {"target": {"kind": "original_project"}, "mode": "apply", **({} if paths is None else {"paths": paths})}
            if paths != [] and _request_digest(entry, manifest_sha, request) == older["key"]:
                covered.update(row["path"] for row in _deliverable(entries, request))
                break
        else:
            return None
    return covered


def older_apply(entry):
    """Why no apply of this folder copy may be sent, else "": an older Ouroboros applied it and kept no record of
    every file that delivered (``RunCustody.patch_apply_unknown``), or the open intent is one it recorded (its key
    names no attempt, and no request is kept beside it), whose request may never have reached the engine, so
    sending that key again could start it now. Either apply may have delivered a file that was changed or put back
    since, and another would write over it; only reading the copy and reject remain."""
    if entry.patch_apply_pending and (":" not in entry.patch_apply_key or not entry.patch_delivery.get("request")):
        return "that apply has no known outcome: its request may never have reached the engine"
    return ("its records do not name every file those applies delivered, written or found already in place"
            if entry.patch_apply_unknown else "")


def older_apply_refusal(entry, why, projection):
    """The answer to an apply ``older_apply`` stops: nothing is sent, and the copy's files are named for reading."""
    reject = "reject with acknowledge_ambiguous=true" if entry.patch_apply_pending else "reject"
    return (f"⚠️ INTEGRATE_DELEGATED_APPLY_AMBIGUOUS: an older Ouroboros started applying run {entry.run_id}'s copy "
            f"into {entry.target_root} before this update, and {why}. Another apply could write over a file that "
            "apply wrote and that was changed or put back since, so this copy sends no apply, acknowledged or not. "
            "Compare its files with the target instead: read manifest_read and its file artifacts (each file_outputs "
            "row with side \"after\" holds the run's bytes for its source_path) and write what you keep with your "
            f"ordinary file tools. {reject} discards what the engine still holds and removes or restores no file in "
            "the target. Nothing was sent now.\n" + json.dumps(projection, ensure_ascii=False, indent=2))


def pending_apply_refusal(entry):
    """The answer to anything but an acknowledged call while a folder-copy apply's outcome is unknown."""
    selection = entry.patch_delivery.get("selection")
    named = "the whole result" if selection is None else "paths " + _listed(selection)
    resend = ("An older Ouroboros recorded it, so it is not sent again: an acknowledged apply returns this "
              "copy's files to compare instead. " if older_apply(entry) else
              f"Call again with its exact selection ({named}) and acknowledge_ambiguous=true: the engine answers "
              "its recorded key from its journal, or applies it once if it never arrived. ")
    return (f"⚠️ INTEGRATE_DELEGATED_APPLY_AMBIGUOUS: an earlier apply of run {entry.run_id}'s copy into "
            f"{entry.target_root} has no known outcome; the engine may have written any of its selection. " + resend
            + "Or reject with acknowledge_ambiguous=true: the engine discards what it still holds, and nothing that "
            "apply wrote is removed or restored. Nothing was changed now.")


def unconfirmed_apply_text(entry, exc):
    """The answer to a folder-copy decision the engine never confirmed (an error or a lost reply)."""
    still = (" Its apply stays open under its key: an acknowledged call with the same paths selection asks the "
             "engine again, and an acknowledged reject discards what it still holds instead." if entry.patch_apply_pending else "")
    return (f"⚠️ INTEGRATE_DELEGATED_APPLY_UNCONFIRMED: {type(exc).__name__}: {exc}. "
            f"Retain this run; no replacement was started.{still}")


def _state_unrecorded(exc):
    """The engine's answer that it journaled this apply's receipt but could not record the run's state (HTTP 500
    ``delivery_state_unavailable``, ``files-apply-route.ts``): its context states that delivery's own facts, its
    path list bounded, and the same key answers the journaled receipt once the state is recorded."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    problem = getattr(exc, "problem", None)
    return (isinstance(exc, ClaudexorUnavailable) and exc.status_code == 500 and exc.code == "delivery_state_unavailable"
            and isinstance(problem, dict) and isinstance(problem.get("context"), dict))


def _written(receipt):
    """The paths an engine receipt says its delivery wrote (``appliedPaths``)."""
    paths = receipt.get("appliedPaths")
    return [path for path in paths if isinstance(path, str)] if isinstance(paths, list) else []


def fold_apply_row(entry, kind, row):
    """Custody's reduction of an apply intent and its answers, for replay and the live entry alike.

    PATCH_APPLY_STARTED opens the intent under its key, keeping a folder copy's exact request, selection and the
    folders that request needs standing (``patch_delivery``): only that request settles it. PATCH_APPLY_RESOLVED ends it; a refusal recorded with the
    intent's key spends that key. What an engine answer delivered accumulates: ``applied_paths`` it wrote and
    ``delivered_paths``, every change a delivered selection covered, those it found in place included. So does what a
    refusal may have left unfinished (``uncertain_paths``) or made (``made_paths``); a refusal that wrote part of its
    selection names no change it found in place, which only the engine's record then tells (``unread``). An older
    host's refusal names none of it, so what its applies delivered stays unknown (``RunCustody.patch_apply_unknown``);
    its partial delivery names only its writes, kept with its intent's key (``older``) until that key proves the
    request (``older_covered``). PATCH_DISCARD_REFUSED spends the discard key of its attempt, once."""
    facts = entry.patch_delivery
    if kind == custody.PATCH_DISCARD_REFUSED:
        attempt = int(facts.get("discards") or 0)
        if row.get("discard_attempt") == attempt and row.get("final", True):
            entry.patch_delivery = {**facts, "discards": attempt + 1}
        return
    if kind == custody.PATCH_APPLY_STARTED:
        entry.patch_apply_pending = True
        entry.patch_apply_key = str(row.get("apply_idempotency_key") or "")
        entry.patch_apply_by = str(row.get("applied_by_task_id") or "")
        intent = ({"request": row["apply_request"], "selection": row.get("apply_selection"),
                   **({"standing": row["apply_standing"]} if row.get("apply_standing") else {})}
                  if isinstance(row.get("apply_request"), dict) else {})
        entry.patch_delivery = {**{name: value for name, value in facts.items()
                                   if name not in ("request", "selection", "standing")}, **intent}
        return
    receipt = row["engine_receipt"] if isinstance(row.get("engine_receipt"), dict) else {}
    written = next((found for found in (row.get("applied_paths"), receipt.get("appliedPaths"))
                    if isinstance(found, list)), None)
    delivered = row.get("delivered_paths") if isinstance(row.get("delivered_paths"), list) else None
    key, reason = row.get("apply_idempotency_key"), row.get("reason")
    if reason == "engine_refused" and key and key == entry.patch_apply_key:
        entry.patch_apply_refusals += 1
    older = reason == "engine_partial_delivery" and delivered is None
    if reason == "engine_refused" and written is None:
        entry.patch_apply_unknown = True
    entry.patch_apply_pending = False
    entry.patch_applied_paths = sorted({*entry.patch_applied_paths, *map(str, written or []), *map(str, delivered or [])})
    lists = {name: [path for path in row.get(f"{field}_paths") or () if isinstance(path, str)]
             for name, field in (("uncertain", "uncertain"), ("made", "made"))}
    unread = reason == "engine_refused" and bool(written)
    if any(lists.values()) or unread or older:
        entry.patch_delivery = {**facts, **{name: sorted({*(facts.get(name) or ()), *paths}) for name, paths in lists.items()},
                                **({"unread": True} if unread else {}),
                                **({"older": [*(facts.get("older") or ()), {"key": entry.patch_apply_key,
                                                                            "written": list(map(str, written or []))}]}
                                   if older else {})}


def refused_apply_text(entry, written, receipt, recorded, doubts=((), ()), kept=None):
    """The answer to a confirmed engine refusal: what it wrote stays, what it may have left unfinished or made is held
    back (DOUBTS, ``unfinished_paths``), and only a recorded refusal opens a new attempt."""
    uncertain, made = doubts
    stay = (f"Before it stopped it wrote {len(written)} of the selected paths into {entry.target_root} "
            "(engine_receipt.appliedPaths); they stay there. " if written else "")
    half = (("The engine named no stop, so any unwritten change of this apply may be where it stopped. "
             if receipt.get("treeMutated") is True and not _stopped_at(receipt) else "")
            + (f"It may have left {_listed(uncertain)} changed but incomplete: such a change, every change under it and "
               "a folder entry above it are never sent again. " if uncertain else "")
            + (f"It may have made {_listed(made)}: a new folder of these is never sent again, and a change under one only "
               "while that folder stands. " if made else "") + (COMPARE + " " if uncertain or made else ""))
    step = ("Remove the cause the receipt names, then apply again: that new attempt sends only the changes no "
            "earlier apply delivered" + (", first reading from the engine's delivery record which selected files this "
            "one found already in place" if written else "") + "; reject discards what remains. " if recorded else
            "Its record could not be saved, so this apply stays open under its original key: repeat the same "
            "selection with acknowledge_ambiguous=true, which gets this refusal again and records it. ")
    return ("⚠️ INTEGRATE_DELEGATED_APPLY_REFUSED: the engine refused this apply and keeps the rest of the result. "
            + stay + half + step + (kept_text(kept) + " " if kept else "")
            + json.dumps({"run_id": entry.run_id, "engine_receipt": receipt}, ensure_ascii=False))


def _effect(entry, receipt, *, resent):
    """This call's typed file effect, the meta ``reviewable_effect_projection`` reads: only an engine receipt's own
    writes are evidence (``appliedPaths``, or ``treeMutated`` for a folder made or replaced before a path was
    completed); a receipt naming neither changed nothing, and no answer at all claims nothing. A RESENT key's
    receipt names its keyed attempt's writes, made on this send or on an earlier one whose reply was lost: they
    stand as that attempt's (``files_attempted``), never as a fresh write of this call (``files_changed`` null)."""
    written = _written(receipt)
    if not written and receipt.get("treeMutated") is not True:
        return {"target_files_changed": False}
    from ouroboros.tools.subagent_integration_delegated import _typed_transfer

    return _typed_transfer({"target_root": str(entry.target_root), "files_changed": len(written), "unindexed": []},
                           settled=not resent)


def _answer(ctx, text, effect, *, done):
    """TEXT published with EFFECT, this call's typed file effect; a decision not DONE stays an integration refusal."""
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    return _publish_tool_result(ctx, ToolResult("ok" if done else "blocked", "OK" if done else "INTEGRATION_BLOCKED",
                                                text, effect))


# The released discard route's own refusal when it holds neither a pending files result nor a kept source
# copy of the run (``run-discard.ts``), thrown without a typed code.
NOTHING_HELD = ("Only an unapplied copied files result or a kept stopped run can be discarded; "
                "direct effects remain in place")


def _nothing_held(exc):
    """Whether a discard's error is the engine's definite answer that it held nothing of this run to discard:
    HTTP 409 carrying ``NOTHING_HELD`` exactly, not marked retryable. The engine throws it untyped, so its wire
    code is a generic fallback (``invalid_request``, or ``delivery_failed`` when the same key replays it) that
    other failures share; its exact message is the one field that tells it apart. A lost reply, a 5xx, another
    409 (a kept source copy whose release failed, an interrupted or running delivery) or an answer without
    ``accepted`` is no such answer."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    problem = getattr(exc, "problem", None)
    return (isinstance(exc, ClaudexorUnavailable) and exc.status_code == 409 and str(exc) == NOTHING_HELD
            and not (isinstance(problem, dict) and problem.get("retryable") is True))


# What proves a discard key answered for good (``run-apply-routes.ts``, ``delivery-command.ts``): a failed command's
# replay (``delivery_failed``, at its stored status, 500 when it had none) or one interrupted by a restart; or a
# completed command's own result, a documented ``ControlRunDecisionResponse`` (its ``accepted`` and ``status``).
_FINAL = ("delivery_failed", "delivery_interrupted")
_DECIDED = ("applied", "requeued", "rejected", "unsupported", "discarded", "taken")


def _discard(gateway, drive, entry, base):
    """``(receipt, refusal)`` of the engine's discard of what it still holds for apply.

    The engine journals a decision under its Idempotency-Key and answers that key again with its first outcome, so
    the key names its attempt: BASE, then ``BASE:N`` after N answers proven final and recorded
    (``PATCH_DISCARD_REFUSED``). Only ``_FINAL`` codes and a documented decision result prove it. Any other answer
    leaves the next reject on the same key, never a second discard: a lost reply, a bare status, a command in progress
    or with an unsaved receipt, an unparsed 200, and an engine code of its own (EACCES, say), which 6.6.0 answers alike
    whether its command failed, is replayed or was refused before its journal took it, and no public route reads that
    command's outcome. The engine's definite answer that it held nothing (``_nothing_held``) is marked ``nothing_held``."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    attempt = int(entry.patch_delivery.get("discards") or 0)
    key = f"{base}:{attempt}" if attempt else base
    try:
        receipt = gateway.decide_run(entry.run_id, {"action": "discard"}, idempotency_key=key) or {}
        final = isinstance(receipt.get("accepted"), bool) and receipt.get("status") in _DECIDED
    except ClaudexorUnavailable as exc:
        receipt = {"error": f"{type(exc).__name__}: {exc}", **({"nothing_held": True} if _nothing_held(exc) else {})}
        final = exc.code in _FINAL
    except OSError as exc:
        receipt, final = {"error": f"{type(exc).__name__}: {exc}"}, False
    if receipt.get("accepted") is True and receipt.get("status") == "discarded":
        return receipt, ""
    recorded = final and custody._record(drive, entry, custody.PATCH_DISCARD_REFUSED, discard_attempt=attempt,
                                         final=True, engine_answer=receipt)
    step = ("That answer is final for its key: another reject sends a fresh discard. " if recorded else
            "That answer is final for its key, but its record could not be saved: another reject asks again under the "
            "same key, whose answer the engine repeats, and records it. " if final else
            "Another reject asks again under the same key, so the engine answers this request and never discards twice. ")
    return receipt, ("⚠️ INTEGRATE_DELEGATED_DISCARD_UNCONFIRMED: engine disposition was not confirmed; all results "
                     "remain retained. " + step + json.dumps({**receipt, "idempotency_key": key}, ensure_ascii=False))


def _rejected_note(entry):
    """What a reject leaves in the copy's target: it removes or restores nothing an earlier apply delivered or may have
    left unfinished."""
    delivered, unfinished = entry.patch_applied_paths, entry.patch_delivery.get("uncertain") or []
    unknown = entry.patch_apply_pending or entry.patch_apply_unknown or bool(entry.patch_delivery.get("older"))
    if not delivered and not unfinished and not unknown:
        return "Original effects are unchanged."
    return ((f"Reject removes or restores no file earlier applies delivered: {_listed(delivered)}. " if delivered else "")
            + (f"An earlier apply may have left {_listed(unfinished)} changed but incomplete; reject restores nothing "
               "there either. " if unfinished else "")
            + ("An earlier apply's outcome is not recorded: reject undoes nothing it wrote either. " if unknown else "")
            + "The engine discarded only what it still held for apply.")


def _engine_detail(gateway, entry, manifest):
    """The run's published summary (``GET /v2/runs/:id``) when its detail is this run's and its immutable work product
    names this copy's captured manifest, else ``None``. The delivery record beside that product is the same run's and,
    the product never changing, of that manifest."""
    from ouroboros.delegate_directory import _files_manifest_ref

    try:
        detail = gateway.get_run(entry.run_id)
        summary, product = detail["summary"], detail["workProduct"]
        found, digest = summary["runId"], _files_manifest_ref(product, require_source=False)[1]
    except Exception:  # noqa: BLE001 - a detail that cannot be read or lacks a field is no record
        return None
    if found != entry.run_id or product.get("kind") != "files" or digest != manifest.get("engine_manifest_sha256"):
        return None
    return summary


DELIVERY_STATE = "final/delivery_state.yaml"  # the run's mutable delivery record (the engine's ``RunDeliveryState``)
# The plain scalars the engine's serializer types (``yaml`` 2.9.1, the YAML 1.2 core schema), in its order. Any other
# name it writes plain (``ON``, ``1_000``, ``1:20``, ``2026-11-29``) is a string there, as its own reader reads it back.
_CORE_SCALARS = (("null", r"~|[Nn]ull|NULL|"), ("bool", r"[Tt]rue|TRUE|[Ff]alse|FALSE"),
                 ("int", r"0o[0-7]+|[-+]?[0-9]+|0x[0-9a-fA-F]+"),
                 ("float", r"[-+]?\.(?:inf|Inf|INF)|\.nan|\.NaN|\.NAN"
                           r"|[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)[eE][-+]?[0-9]+|[-+]?(?:\.[0-9]+|[0-9]+\.[0-9]*)"))
# NEL, LS and PS: PyYAML's YAML 1.1 reader breaks a line at each, as at CR and LF. In the engine's YAML 1.2 each is one
# character of the text, which its serializer writes literally (NEL inside double quotes, LS and PS plain too): read as
# a break, NEL folds into a space or a newline and the white beside each is dropped, so one name would read as another.
_YAML11_BREAKS = "\x85\u2028\u2029"
# A \u or \U0000 escape of a private-use character (U+E000..U+F8FF), from which ``_engine_yaml`` picks stand-ins.
_PRIVATE_ESCAPE = r"\\(?:u|U0000)([Ee][0-9A-Fa-f]{3}|[Ff][0-8][0-9A-Fa-f]{2})"


def _engine_yaml(text):
    """TEXT typed as the engine types what it wrote (``_CORE_SCALARS``), never by ``yaml.safe_load``'s YAML 1.1 rules,
    which make booleans, dates and numbers of such names or fail on ``<<`` and ``=``. White space inside a line is a
    space or a tab, as in the engine's YAML 1.2: a name it writes plain keeps its inner tab, which PyYAML's own scanner
    refuses in any plain scalar. Only a line feed or a carriage return breaks a line there: while PyYAML reads, each
    ``_YAML11_BREAKS`` character stands as a private-use one the text neither holds nor spells as an escape, and every
    string read gets it back, so a name holding one is that name, never a neighbour it would fold into."""
    import re
    import yaml

    class Core(yaml.SafeLoader):
        yaml_implicit_resolvers = {}

        def scan_plain_spaces(self, indent, start_mark):
            length = 0
            while self.peek(length) in " \t":
                length += 1
            white = self.prefix(length)
            self.forward(length)
            folded = super().scan_plain_spaces(indent, start_mark)  # a line break folds, dropping the white before it
            return [white] if white and folded == [] else folded

    for tag, pattern in _CORE_SCALARS:
        Core.add_implicit_resolver(f"tag:yaml.org,2002:{tag}", re.compile(f"^(?:{pattern})$"), None)
    text = text.decode("utf-8") if isinstance(text, bytes) else text  # the engine writes its record in UTF-8
    odd = [char for char in _YAML11_BREAKS if char in text]
    if not odd:
        return yaml.load(text, Loader=Core)
    used = set(text) | {chr(int(code, 16)) for code in re.findall(_PRIVATE_ESCAPE, text)}
    free = [char for char in map(chr, range(0xE000, 0xF900)) if char not in used][:len(odd)]
    if len(free) < len(odd):
        raise ValueError("no private-use character is free to stand for a line separator the engine wrote")
    back = str.maketrans(dict(zip(free, odd)))

    def restored(value):
        if isinstance(value, str):
            return value.translate(back)
        if isinstance(value, list):
            return [restored(item) for item in value]
        if isinstance(value, dict):
            return {restored(key): restored(item) for key, item in value.items()}
        return value

    return restored(yaml.load(text.translate(str.maketrans(dict(zip(odd, free)))), Loader=Core))


def engine_delivered(gateway, entry, manifest, entries):
    """The recorded changes the engine's own delivery record says applies of this copy delivered, else ``None``.

    That record accumulates each delivery's coverage of the manifest (``RunDeliveryState.appliedPaths``): what it wrote
    and what it found already holding the run's result, which no answer on the wire names. It is read through the
    run-artifact route once the run detail binds it to this run and manifest (``_engine_detail``) and read as the
    engine wrote it (``_engine_yaml``). A record that cannot be read or parsed (the route serves at most 4 MiB of
    text, masking secret-shaped text), names a path that is no deliverable change of this manifest or leaves out one
    this copy's answers named delivered, is none."""
    if _engine_detail(gateway, entry, manifest) is None:
        return None
    try:
        record = _engine_yaml(gateway.get_run_artifact(entry.run_id, DELIVERY_STATE))
    except Exception:  # noqa: BLE001 - an unread or unparsable record is no record
        return None
    paths = record.get("appliedPaths") if isinstance(record, dict) else None
    deliverable = {row["path"] for row in _deliverable(entries, {})}
    # Whole or none: every name a deliverable change of exactly this manifest (the route masks secret-shaped text,
    # so a name it rewrote is no name of it) and every change this copy's own answers named delivered among them.
    if (not isinstance(paths, list) or not all(isinstance(path, str) and path in deliverable for path in paths)
            or not set(entry.patch_applied_paths) <= set(paths)):
        return None
    return frozenset(paths)


def unread_refusal(entry):
    """The answer to an apply that would rest on the engine's delivery record while that record cannot be read."""
    return (f"⚠️ INTEGRATE_DELEGATED_DELIVERY_UNREAD: a refused apply of run {entry.run_id}'s copy wrote part of its "
            "selection, and which of its other selected files it found already holding the run's result only the "
            f"engine's delivery record of that run names ({DELIVERY_STATE}), which could not be read now. Another "
            "apply could write over such a file after it was changed or put back, so nothing was sent. Apply again "
            "once the engine serves that record; reject discards what remains and removes or restores no file in the "
            "target.")


def delivered_before(gateway, entry, manifest):
    """The engine's own record that earlier applies delivered this copy's whole captured manifest, else ``None``.

    Read fresh from the published run detail bound to this run and manifest (``_engine_detail``): its
    ``summary.result.applyState`` is applied, which the engine records for a files result only once every
    deliverable change of that manifest is applied. A refused discard, the capture's saved snapshot, another run or
    manifest, an unreadable detail or a narrower delivery is no such record. It sends nothing and reads no target file."""
    state = (((_engine_detail(gateway, entry, manifest) or {}).get("result")) or {}).get("applyState")
    if state not in {"applied", "applied_review_blocked"}:
        return None
    return {"source": "engine_run_detail", "apply_state": state, "manifest_sha256": manifest["engine_manifest_sha256"]}


DELIVERED_BEFORE = ("The engine answered that it held nothing of this run left to discard, and its run detail shows "
                    "the whole captured file manifest applied by an earlier apply. No apply was sent, and nothing was "
                    "discarded or written now; no file in the target is removed or restored. The host record of this "
                    "copy is closed as applied.")


def integrate_directory_result(ctx, entry, decision, reason, gateway, *, acknowledge_ambiguous=False,
                               paths=None, orphan=False, admission_check=None, prepared=None):
    """Use engine CAS/disposition, retaining unknown effects under the same host intent.

    An unknown apply outcome is reconciled only under its recorded request and key, or discarded by an
    acknowledged reject, which keeps whatever it wrote; a confirmed refusal is recorded with its receipt, its
    writes and what it may have left unfinished, and a later explicit apply is a new attempt for what remains
    (``apply_plan``, ``apply_attempt_key``). A copy an older host applied without such records sends no apply
    (``older_apply``). When the engine answers a reject that it holds nothing of the copy left to discard, only
    its record of the whole delivery closes it (``_nothing_held``, ``delivered_before``).
    Each answer publishes this call's typed file effect (``_effect``). A run that worked in a declared remote
    workspace is answered as its collection projects it (``worked_in_place_block``, refused as a Git run's explicit
    disposition refuses it): its work is on that host, so no local file is captured, read, applied or discarded."""
    from ouroboros.delegate_directory import capture_directory_result, worked_in_place_block

    drive = custody.custody_root(ctx)
    if (remote := worked_in_place_block(drive, entry, gateway)) is not None:
        from ouroboros.tools.subagent_integration_delegated import _capture_failed_refusal

        return _capture_failed_refusal(entry.run_id, str(remote.get("status") or ""), str(remote.get("note") or ""),
                                       "After fixing that cause, call again." if remote.get("retry") == "transient"
                                       else "")
    prepared = not entry.patch_captured if prepared is None else prepared
    try:
        manifest = capture_directory_result(drive, entry, gateway)
        original = None
        if decision == "apply" and manifest.get("engine_manifest") and manifest["strategy"] != "direct":
            cap_dir = custody.delegated_capture_dir(drive, entry.task_id, entry.run_id)
            original = json.loads((cap_dir / manifest["engine_manifest"]["name"]).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return (f"⚠️ INTEGRATE_MANIFEST_UNREADABLE: {type(exc).__name__}: {exc}. "
                "No request was submitted by this call; retained work and any earlier apply intent remain unresolved.")
    if decision == "apply":
        from ouroboros.delegate_shared import orphan_apply_target_ok
        from ouroboros.tool_access_roots import RoomFolderUnavailable

        try:
            active = Path(ctx.active_repo_dir()).resolve()
        except RoomFolderUnavailable as exc:
            return f"⚠️ INTEGRATE_TARGET_ERROR: {exc}. No apply was submitted; the captured result is retained."
        target = Path(entry.target_root).resolve()
        if not (orphan_apply_target_ok(target, active) if orphan else active == target):
            return "⚠️ INTEGRATE_DELEGATED_TARGET_MISMATCH: the run belongs to another folder."
    if paths is not None and (not isinstance(paths, list) or not paths or any(not isinstance(path, str) or not path for path in paths)):
        return "⚠️ TOOL_ARG_ERROR (integrate_delegated_patch): paths must be a nonempty list of captured file paths."
    if admission_check and (refusal := admission_check()):
        return refusal
    from ouroboros.tools.subagent_integration_delegated import prepared_capture_inspection
    from ouroboros.delegate_collection import capture_projection

    copies = not manifest.get("no_changes") and manifest.get("work_product") != "absent" and manifest["strategy"] != "direct"
    if inspection := prepared_capture_inspection(entry.run_id, decision, copies,
                                                 lambda: capture_projection(drive, entry, reader_task_id=ctx.task_id),
                                                 prepared=prepared):
        return inspection
    receipt, effect, note = {}, {"target_files_changed": False}, "Original effects are unchanged."
    absent = manifest.get("work_product") == "absent" and not manifest.get("no_changes")
    if absent and decision == "apply":
        # An unsuccessful run's missing work product is not "no changes": nothing is applied
        # and the engine copy is kept; Reject is the disposition that releases it.
        return ("⚠️ INTEGRATE_DELEGATED_NOTHING_CAPTURED: " + manifest["note"]
                + " Nothing was applied and the engine copy is kept; reject the run to release it.")
    if manifest.get("no_changes") or absent:
        # Nothing to apply or undo; an envelope copy is still discarded so the engine releases it.
        if manifest["strategy"] != "direct":
            receipt, refusal = _discard(gateway, drive, entry, sha256(f"discard:{entry.run_id}:no_changes".encode()).hexdigest())
            if refusal:
                return refusal
        disposition = "applied" if decision == "apply" else "rejected"
    elif decision == "reject":
        if manifest["strategy"] == "direct":
            return "⚠️ INTEGRATE_DIRECTORY_ALREADY_APPLIED: direct effects remain in the folder; rejecting a report cannot undo them."
        if entry.patch_apply_pending and not acknowledge_ambiguous:  # an unknown outcome is discarded only deliberately
            return pending_apply_refusal(entry)
        note = _rejected_note(entry)  # before the disposition closes an open intent
        key = sha256(f"discard:{entry.run_id}:{manifest['engine_manifest_sha256']}".encode()).hexdigest()
        receipt, refusal = _discard(gateway, drive, entry, key)
        disposition = "rejected"
        if refusal:
            # Only both engine facts close it, as a whole delivery whose reply or receipt was lost, an open intent of
            # this host's or an older one's: the engine's definite answer that it held nothing left to discard and its
            # record of this manifest wholly applied. Any other refusal, a lost reply or 5xx included, keeps the copy.
            if not (receipt.get("nothing_held") is True and (delivered := delivered_before(gateway, entry, manifest))):
                return refusal
            receipt, disposition, note = {**delivered, "discard": receipt}, "applied", DELIVERED_BEFORE
    elif manifest["strategy"] == "direct":
        if manifest.get("apply_state") not in {"applied", "applied_review_blocked"}:
            return "⚠️ INTEGRATE_DIRECTORY_UNCONFIRMED: the engine has not confirmed direct effects; inspect its retained result."
        receipt, effect = {"source": "engine_work_product", "apply_state": manifest["apply_state"]}, {}
        disposition = "applied"
    else:
        from ouroboros.workspace_copies import copy_apply_refusal, target_write_refusal

        if entry.patch_apply_pending and not acknowledge_ambiguous:
            return pending_apply_refusal(entry)
        older = older_covered(entry, manifest["engine_manifest_sha256"], original["entries"])
        if why := older_apply(entry) or ("" if older is not None else "an older apply's record names only what it "
                                         "wrote, never what it found already in place, and its key proves no request"):
            return older_apply_refusal(entry, why, capture_projection(drive, entry, reader_task_id=ctx.task_id))
        replaying_intent, kept, seen, standing = entry.patch_apply_pending, {}, {}, []
        if replaying_intent:  # only its recorded request settles it, under its own key, whatever the copy reads now
            if _selection(paths) != entry.patch_delivery.get("selection"):
                return ("⚠️ INTEGRATE_DELEGATED_APPLY_AMBIGUOUS: retry the original path selection; its apply request "
                        "still has an unknown outcome.")
            request, key = entry.patch_delivery["request"], entry.patch_apply_key
            # Its request may never have reached the engine: sent now, it would make again a folder it needed standing.
            if gone := [path for path in entry.patch_delivery.get("standing") or () if not _present(target, path, seen)]:
                return (f"⚠️ INTEGRATE_DELEGATED_APPLY_AMBIGUOUS: the open apply of run {entry.run_id}'s copy was not "
                        f"sent again: it would make again {_listed(gone)}, which an earlier apply delivered or may have "
                        "made and which is missing now. Its request and key stay as they were: once that folder stands "
                        "again, repeat the same selection with acknowledge_ambiguous=true; or reject with "
                        "acknowledge_ambiguous=true, which removes or restores nothing. " + COMPARE)
        else:
            engine = frozenset()
            if entry.patch_delivery.get("unread"):  # what a refused apply found in place: the engine's record alone
                if (engine := engine_delivered(gateway, entry, manifest, original["entries"])) is None:
                    return unread_refusal(entry)
            request, kept, refusal, standing = apply_plan(entry, original["entries"], paths, engine | older,
                                                          lambda path: _present(target, path, seen))
            if refusal:
                return refusal
            key = apply_attempt_key(entry, manifest["engine_manifest_sha256"], request)
        # Write rights are checked on every path the request lets the engine change, a new parent folder included.
        touched = _touched(original["entries"], request)
        if write_refusal := copy_apply_refusal(ctx, target, touched):
            return target_write_refusal(target, write_refusal)
        if not custody.record_patch_apply_started(drive, entry, target_root=entry.target_root, apply_idempotency_key=key,
                                                  apply_request=request, apply_selection=_selection(paths),
                                                  apply_standing=(entry.patch_delivery.get("standing") or []
                                                                  if replaying_intent else standing)):
            return "⚠️ INTEGRATE_INTENT_UNWRITTEN: the apply intent could not be saved; nothing was submitted."
        refusal = admission_check() if admission_check else ""
        if not refusal and (write_refusal := copy_apply_refusal(ctx, target, touched)):
            refusal = target_write_refusal(target, write_refusal)
        if refusal:
            if not replaying_intent:
                custody.record_patch_apply_resolved(drive, entry, reason="authority_changed")
            return refusal
        try:
            receipt = gateway.apply_run(entry.run_id, request, idempotency_key=key)
        except Exception as exc:
            if not _state_unrecorded(exc):
                raise
            # The journaled delivery's own facts stand as its attempt's effect; its intent stays open for that key.
            context = exc.problem["context"]
            return _answer(ctx, unconfirmed_apply_text(entry, exc) + " " + json.dumps(
                {"run_id": entry.run_id, "engine_code": exc.code, "engine_context": context}, ensure_ascii=False),
                _effect(entry, context, resent=True), done=False)
        effect = _effect(entry, receipt, resent=replaying_intent)
        if receipt.get("refused") is True:
            # The engine's known answer, journaled under this key: the record keeps it with what it wrote and what
            # it may have left unfinished.
            written, doubts = _written(receipt), unfinished_paths(receipt, original["entries"], request)
            recorded = custody.record_patch_apply_resolved(drive, entry, reason="engine_refused", engine_receipt=receipt,
                                                           apply_idempotency_key=key, applied_paths=written,
                                                           uncertain_paths=doubts[0], made_paths=doubts[1])
            entry.patch_apply_pending = not recorded  # unrecorded, only the original key and request reconcile it
            return _answer(ctx, refused_apply_text(entry, written, receipt, recorded, doubts, kept), effect, done=False)
        if receipt.get("applied") is not True:  # no known outcome: the intent stays pending for its own key
            return "⚠️ INTEGRATE_DELEGATED_APPLY_UNCONFIRMED: " + json.dumps(receipt, ensure_ascii=False)
        disposition = "applied"
        try:
            summary = gateway.get_run(entry.run_id).get("summary") or {}
        except Exception as exc:  # noqa: BLE001 - the receipt's writes stand; whether all is applied is unknown
            return _answer(ctx, unconfirmed_apply_text(entry, exc) + " " + json.dumps(
                {"run_id": entry.run_id, "engine_receipt": receipt}, ensure_ascii=False), effect, done=False)
        state = (summary.get("result") or {}).get("applyState")
        if state not in {"applied", "applied_review_blocked"}:
            # A delivered selection covers every change it selected, those it found already in place included.
            covered = [row["path"] for row in _deliverable(original["entries"], request)]
            if not custody.record_patch_apply_resolved(drive, entry, reason="engine_partial_delivery", engine_receipt=receipt,
                                                       applied_paths=_written(receipt), delivered_paths=covered):
                entry.patch_apply_pending = True  # unrecorded, only the original key and request reconcile it
                return _answer(ctx, "⚠️ INTEGRATE_DISPOSITION_UNWRITTEN: the engine applied the selected results, but the "
                               "record of this partial delivery could not be saved, so this apply stays open under its "
                               "original key: repeat the same selection with acknowledge_ambiguous=true, which gets this "
                               "answer again and records it. " + json.dumps(
                                   {"run_id": entry.run_id, "engine_receipt": receipt}, ensure_ascii=False), effect,
                               done=False)
            return _answer(ctx, json.dumps({"status": "partially_applied", "run_id": entry.run_id, "engine_receipt": receipt,
                                            "note": "Selected results are applied; remaining results are retained for "
                                            "explicit apply or reject." + (" " + kept_text(kept) if kept else "")},
                                           ensure_ascii=False), effect, done=True)
    from ouroboros.tools.patch_verdict import write_patch_verdict
    write_patch_verdict(ctx, f"run_{entry.run_id}", outcome=disposition, reason=reason, files=[],
                        manifest=manifest, applied=disposition == "applied", conflicts=[], protected=[],
                        target=entry.target_root)
    if not custody.record_patch_disposed(drive, entry, disposition=disposition,
                                         reason=reason, engine_receipt=receipt,
                                         disposed_by_task_id=str(getattr(ctx, "task_id", "") or "")):
        return _answer(ctx, "⚠️ INTEGRATE_DISPOSITION_UNWRITTEN: the engine completed the operation but its host "
                       "receipt could not be saved.", effect, done=False)
    return _answer(ctx, json.dumps({"status": disposition, "run_id": entry.run_id, "target": entry.target_root,
                                    "engine_receipt": receipt,
                                    "note": manifest["note"] if manifest.get("no_changes") else
                                    note if disposition == "rejected" or note == DELIVERED_BEFORE else
                                    "Results are already in the target folder; this disposition does not commit or "
                                    "publish."}, ensure_ascii=False), effect, done=True)
