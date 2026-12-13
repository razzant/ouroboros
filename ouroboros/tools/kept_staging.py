"""Staged entries a ``commit_reviewed`` call replaces, kept through an unconfirmed return or landing (#5180).

``git_plumbing._stage_own`` keeps, before its first index write (the release sync's own add included), each staged
entry it may replace that HEAD does not hold: a commit holding only that entry under this task's ref for that path and
blob (PERSISTENCE ``carried_staging``). The ref leaves when returned to the index or superseded by a verified commit.
Otherwise it is named with how to recover it, and never replayed by itself.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, Dict, Optional, Tuple

from ouroboros import work_domain
from ouroboros.tools import patch_staging
from ouroboros.utils import path_for_prose

log = logging.getLogger(__name__)

KEPT_STAGING_REFS = "refs/ouroboros/kept-staging"


def checkout_slot(ctx: Any) -> Tuple[str, str]:
    """This task's slot for this checkout: (digest of its repository key, the key), ("", "") for a context naming
    no valid task or checkout (nothing durable is shared between contexts then)."""
    import pathlib

    from ouroboros.review_state import make_repo_key
    from ouroboros.task_results import validate_task_id

    try:
        validate_task_id(getattr(ctx, "task_id", None))
        key = make_repo_key(pathlib.Path(ctx.repo_dir))
    except Exception:
        return "", ""
    return hashlib.sha256(key.encode("utf-8", "surrogateescape")).hexdigest()[:16], key


def prefix(ctx: Any) -> str:
    """This task's kept-staging refs in this checkout, "" when the context has no slot."""
    digest = checkout_slot(ctx)[0]
    return f"{KEPT_STAGING_REFS}/{hashlib.sha256(ctx.task_id.encode('ascii')).hexdigest()}/{digest}/" if digest else ""


def name(refs: str, path: str, record) -> str:
    """The ref under REFS keeping RECORD, PATH's earlier index entry (a file, link or submodule commit; None: a staged
    deletion, ``-deleted``), named by the whole entry (mode, object, stage and flags), so two entries of one blob never
    share a ref; "" for an unmerged or intent-to-add entry, which this does not keep."""
    rows = [row.split() for row in record or () if not row.startswith("+")]
    if refs and not record:
        kind = "deleted"
    elif not refs or len(rows) != 1 or "+intent-to-add" in record or rows[0][2] != "0" or rows[0][0] not in (
            "100644", "100755", "120000", "160000"):
        return ""
    else:
        kind = hashlib.sha256("\0".join(record).encode("ascii")).hexdigest()[:24]
    return f"{refs}{hashlib.sha256(path.encode('utf-8', 'surrogateescape')).hexdigest()[:16]}-{kind}"


def hint(ref: str) -> str:
    stage = ("`git --literal-pathspecs rm --cached -- <path>` stages the deletion again (`git show " + ref + "` names the path)"
             if ref.endswith("-deleted") else f"`git ls-tree -r -z {ref} | git update-index -z --index-info` stages it again")
    return f"{stage}, `git update-ref -d {ref}` drops it"


def keep(ctx: Any, top, originals: Dict[str, tuple]) -> frozenset:
    """Before a call's first index write, make Git keep each of ORIGINALS (path -> its staged entry, one HEAD does not
    hold): a commit holding only that entry, built in a private index in the checkout's own work domain, its message
    naming path, entry and flags (no time or HEAD: one entry, one commit); one ``update-ref`` transaction sets the refs, which ``git gc`` keeps until ``release``
    or someone drops them. Returns the refs; raises when Git keeps none: nothing was synced or staged yet."""
    from ouroboros.git_observation import host_git_env

    refs = prefix(ctx)
    wanted = {p: (ref, r) for p, r in originals.items() if (ref := name(refs, p, r))}
    if not wanted:
        return frozenset()
    env = host_git_env({**os.environ, "GIT_AUTHOR_NAME": "Ouroboros", "GIT_AUTHOR_EMAIL": "ouroboros@localhost",
                        "GIT_COMMITTER_NAME": "Ouroboros", "GIT_COMMITTER_EMAIL": "ouroboros@localhost",
                        "GIT_AUTHOR_DATE": "@0 +0000", "GIT_COMMITTER_DATE": "@0 +0000"})  # one commit per entry

    def git(*args: str, data: bytes = b"", **extra: str) -> str:
        proc = work_domain.run(["git", "-c", "core.precomposeunicode=false", *args], cwd=str(top), input=data,
                               capture_output=True, env={**env, **extra})
        if proc.returncode:
            raise RuntimeError(patch_staging._git_failure(proc))
        return proc.stdout.decode("ascii").strip()

    lines, folder = [], None
    try:
        folder = work_domain.private_dir(top, "ouroboros-kept-")  # a work path's own domain, never a service /tmp
        for n, (p, (ref, record)) in enumerate(sorted(wanted.items())):
            index = {"GIT_INDEX_FILE": str(folder / f"index{n}")}  # a deletion's: no entry, the empty tree
            for entry in [row for row in record or () if not row.startswith("+")]:  # a gitlink needs no object here
                git("update-index", "-z", "--index-info", data=f"{entry}\t{p}\0".encode("utf-8", "surrogateescape"),
                    **index)
            facts = json.dumps({"path": p, "entry": list(record or ()), "task_id": str(ctx.task_id)})  # one per entry
            message = (f"The entry staged for {path_for_prose(p)} before commit_reviewed replaced it\n\n"
                       f"{hint(ref)}.\n\n{facts}\n")
            lines.append(f"update {ref} {git('commit-tree', git('write-tree', **index), data=message.encode())}\n")
        git("update-ref", "--stdin", data="".join(lines).encode("ascii"))
    except Exception as exc:
        raise RuntimeError(f"Git could not keep the staged entries of {', '.join(map(path_for_prose, sorted(wanted)))} "
                           f"before this call replaced them ({exc}); nothing was synced or staged, so retry the call."
                           ) from exc
    finally:
        if folder is not None:
            work_domain.discard(folder)
    return frozenset(ref for ref, _record in wanted.values())


def release(top, refs) -> str:
    """Drop REFS that are restored or superseded; return an error without changing the Git outcome."""
    if not refs:
        return ""
    try:
        from ouroboros.git_observation import host_git_env

        proc = work_domain.run(["git", "update-ref", "--stdin"], cwd=str(top), capture_output=True, env=host_git_env(),
                               input="".join(f"delete {ref}\n" for ref in sorted(refs)).encode("ascii"))
        failure = patch_staging._git_failure(proc) if proc.returncode else ""
    except Exception as exc:
        failure = str(exc)
    if failure:
        log.warning("kept staging refs %s stay: %s", sorted(refs), failure)
    return failure


def landing_tail(ctx: Any, head: str, fingerprint: str) -> Optional[Any]:
    """A closed wave not returned by collection is superseded only by landing that exact staged subject."""
    tail, source = getattr(ctx, "_own_staging_tail", None), getattr(ctx, "_author_commit_source", None)
    return tail if (tail and source and tail.head == head and tail.record_id == source.review_record_id
                    and fingerprint and source.pre_review_fingerprint == fingerprint) else None


def superseded_refs(ctx: Any, *records) -> set:
    """Refs for earlier entries of the staging records the caller proved its commit replaces."""
    refs = prefix(ctx)
    return {name(refs, p, before) for record in records if record for p, (before, _, _) in record.entries.items()}


def listed(ctx: Any, top) -> Dict[str, dict]:
    """This task's kept refs in this checkout: name -> the facts its message records ({} for none; raises when Git
    cannot list them). A ref whose message names no facts maps to {}."""
    from ouroboros.git_observation import host_git_env

    if not (refs := prefix(ctx)):
        return {}
    proc = work_domain.run(["git", "for-each-ref", "--format=%(refname)%00%(contents)%00", refs], cwd=str(top),
                           capture_output=True, env=host_git_env())
    if proc.returncode:
        raise RuntimeError(patch_staging._git_failure(proc))
    fields, found = proc.stdout.decode("utf-8", "surrogateescape").split("\0"), {}
    for ref, text in zip(fields[0::2], fields[1::2]):
        try:
            found[ref.strip()] = json.loads(text.strip().splitlines()[-1])
        except (ValueError, IndexError):
            found[ref.strip()] = {}
    return {ref: facts for ref, facts in found.items() if ref}


def note(ctx: Any, top, entries: Dict[str, tuple]) -> str:
    """Where Git keeps each of ENTRIES (path -> the earlier entry an undo did not return) and how to stage it again;
    "" for those HEAD alone holds, or when Git cannot list the refs."""
    try:
        kept, refs = listed(ctx, top), prefix(ctx)
    except Exception:
        return ""
    return "; ".join(f"the entry staged before for {path_for_prose(p)} is kept in Git as {ref}: {hint(ref)}"
                     for p, r in sorted(entries.items()) if (ref := name(refs, p, r)) in kept)


def unresolved(ctx: Any, top, head: str, tail: Optional[Any]) -> Dict[str, str]:
    """A worker's first look at this task's kept refs in this checkout: those the index holds again are dropped; one
    TAIL (the drive's carried record, passed only when its wave still gives the right to return it) returns by itself
    — same HEAD, its entry the ref's and the index still what that wave left — is left to it; the rest are named: an
    earlier call stopped after replacing them. Keep warnings keyed by ref so a verified landing can retire only
    the warnings it resolved."""
    kept = listed(ctx, top)
    if not kept:
        return {}
    paths = {str(facts.get("path")) for facts in kept.values() if facts.get("path")}
    now = patch_staging.index_entries(top, sorted(paths)) if paths else {}

    def owed(facts: dict) -> bool:  # the carried record's own right to return this exact entry
        rows = tail.entries.get(str(facts.get("path"))) if tail is not None and tail.head == head else None
        return bool(rows) and list(rows[0] or ()) == list(facts.get("entry") or ()) and now.get(facts["path"]) == rows[1]

    back = {ref for ref, facts in kept.items() if facts.get("path") and list(now.get(str(facts["path"])) or ()) == list(
        facts.get("entry") or ())}
    release(top, back)
    left = sorted((str(facts.get("path") or "an unnamed path"), ref) for ref, facts in kept.items()
                  if ref not in back and not (facts and owed(facts)))
    return {ref: (f"an earlier call of this task replaced the entry staged for {path_for_prose(p)} and did not "
                  f"return it; Git keeps it as {ref}: {hint(ref)}") for p, ref in left}
