"""What the file writers share once their targets are admitted: landing the bytes, the typed
receipt, the words after an edit; and the uncommitted repository write itself.

``write_file``, ``edit_text``, ``edit_batch`` and ``apply_patch`` all land through ``land_bytes``.
The ``ouroboros/tools/git.py`` facade re-exports the repository write, whose Git helpers are read
through the call-time handle ``_git()`` so the facade binding stays the one tests monkeypatch.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import pathlib
import stat
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ouroboros.tools.registry import ToolContext
from ouroboros.tool_access import ResolvedResourceBinding, binding_targets_system_repo
from ouroboros.tools.tool_result import publish_no_effect
from ouroboros.utils import atomic_write_json, utc_now_iso, write_text_atomic


def _git():
    """The parent module, read at call time.

    The parent owns the rebindable module state and the members tests
    monkeypatch there; reading them through the module at each call keeps
    one binding, where a from-import would freeze the value this leaf saw
    at import time.
    """
    from ouroboros.tools import git

    return git


_CONTENT_OMITTED_PREFIX = "<<CONTENT_OMITTED"


def _holds_exactly(target: pathlib.Path, content: str) -> bool:
    """The regular file already holds exactly the bytes ``write_text`` would leave (UTF-8, byte-exact). A symlink
    (the atomic write would replace it), a link on a work path's way, or anything unreadable is not, so the ordinary
    write decides. A work file is compared through the confined intake, never a service open of its pathname."""
    from ouroboros import work_domain

    data = content.encode("utf-8")
    try:
        if work_domain.is_work(target):
            info = work_domain.lstat(target)
            return (stat.S_ISREG(info.st_mode) and info.st_size == len(data)
                    and work_domain.read_bytes(target, limit=len(data) + 1) == data)
        return (not target.is_symlink() and target.is_file() and target.stat().st_size == len(data)
                and target.read_bytes() == data)
    except (OSError, ValueError):
        return False


def _unchanged_result(ctx: ToolContext, paths: List[str], base: pathlib.Path) -> str:
    """A write whose every target already held its exact bytes changed nothing: the producer says so as the typed
    ``completed_no_effect`` outcome, which no effect reader counts as production (owner, 8 Nov 2026)."""
    from ouroboros.tools.tool_result import TOOL_CODE_SPECS, ToolResult, _publish_tool_result

    return _publish_tool_result(ctx, ToolResult(
        status=TOOL_CODE_SPECS["OK"].status, code="OK", meta={"operation_outcome": "completed_no_effect"},
        text=f"✅ Unchanged: {', '.join(paths)} already held exactly this content; nothing was written.\n"
             f"Resolved root: {base}"))


_RECEIPT_BYTES = 7168  # the receipt's share of the 8192 encoded bytes a typed result's producer meta may hold
_PATH_LIST_BYTES = 4096  # one path list's share of it


def _bounded_paths(key: str, paths: List[str], budget: int) -> tuple:
    """``({key: kept, key_omitted?: n}, bytes used)``: the paths that fit ``budget`` as the typed result encodes them."""
    kept: List[str] = []
    size = 2
    for rel in paths:
        encoded_size = len(json.dumps(rel, ensure_ascii=True)) + 1
        if size + encoded_size > budget:
            break
        kept.append(rel)
        size += encoded_size
    return {key: kept, **({f"{key}_omitted": len(paths) - len(kept)} if len(kept) < len(paths) else {})}, size


def _with_path_facts(ctx: ToolContext, tool_name: str, text: str, base: pathlib.Path,
                     changed: List[str], unchanged: List[str] = (), created: List[str] = (),
                     logical_root: str = "", versions: Optional[Dict[str, str]] = None, registered: bool = False) -> str:
    """The editor's typed receipt of what its call did to its targets: ``changed_paths``, the files it wrote or deleted
    exactly as its binding resolved them at write time, and ``unchanged_paths``, those it found already holding their
    exact bytes, both relative to ``resolved_root`` (the binding's resolved base). A writer that knows more says it:
    ``logical_root``, the root it wrote through; ``changed_paths_created``, the indexes of kept changed names where no
    entry stood before the write; ``changed_versions``, aligned with the kept names, a cheap witness of the version it
    left (``version_witness`` on the shelf, ``"deleted"`` on explicit delete, or the already-measured digest of the copy
    automatic capture retained across workspace and ``user_files``; "" where none was recorded). A reader takes production from this
    receipt, never from the call's arguments resolved again later: a link retargeted since the write would name a
    file the call never touched (Astra, 10 Nov 2026). ``registered`` says that the call put a file among the task's
    results (``artifact_registered``), whatever its text shows. Beyond the typed-result byte budget a list says it is
    incomplete; an omitted path is never inferred. The text keeps its own classification."""
    if not changed and not unchanged:
        return text
    from ouroboros.tools.tool_result import LegacyTextResultAdapter, _publish_tool_result, _replace_tool_result

    def publish(meta: Dict[str, object]) -> str:
        return _publish_tool_result(ctx, _replace_tool_result(LegacyTextResultAdapter.from_text(tool_name, text), meta_updates={
            **meta, **({"artifact_registered": True} if registered else {})}))

    root = str(base)
    budget = _RECEIPT_BYTES - len(json.dumps(root, ensure_ascii=True)) - 128  # keys and counts
    budget -= len(json.dumps(logical_root, ensure_ascii=True)) + 64 if logical_root else 0  # its own and the facts' keys
    if budget <= 0:  # no room even to name the base: no receipt, so its reader names the gap
        return publish({}) if registered else text
    changed_meta, used = _bounded_paths("changed_paths", list(changed), min(_PATH_LIST_BYTES, budget))
    unchanged_meta, more = _bounded_paths("unchanged_paths", list(unchanged), min(_PATH_LIST_BYTES, budget - used)) \
        if unchanged else ({}, 0)
    left, kept = max(0, budget - used - more), changed_meta["changed_paths"]
    facts: Dict[str, object] = {"logical_root": logical_root} if logical_root else {}
    new = set(created)
    if made := [index for index, rel in enumerate(kept) if rel in new]:
        left = max(0, left - 32)  # "changed_paths_created" key overhead
        while made and len(json.dumps(made)) > left:  # a cut fact is no creation: its reader names a gap
            made.pop()
        if made:
            facts["changed_paths_created"], left = made, max(0, left - len(json.dumps(made)))
    if versions is not None and kept:
        vbudget = max(0, left - 48)  # "changed_versions" + optional omitted-count key overhead
        facts.update(_bounded_paths("changed_versions", [versions.get(rel, "") for rel in kept], vbudget)[0])
    return publish({"resolved_root": root, **changed_meta, **unchanged_meta, **facts})


def version_witness(content: Optional[str] = None, target: Optional[pathlib.Path] = None,
                    *, stat_info: Optional[os.stat_result] = None) -> str:
    """A witness of the version a write left, from what its writer already holds: the exact 64-hex SHA-256 digest
    of the full UTF-8 text it wrote (``sha256:<hex64>``), else, for an append whose whole file it never held, the
    written regular file's identity and modification metadata (``stat:<dev>:<ino>:<size>:<mtime_ns>``); "" when
    neither is reliably known."""
    if content is not None:
        return "sha256:" + hashlib.sha256(content.encode("utf-8")).hexdigest()
    info = stat_info
    if info is None and target is not None:
        try:
            info = os.lstat(target)
        except OSError:
            return ""
    if info is None or not stat.S_ISREG(info.st_mode) or (info.st_dev == 0 and info.st_ino == 0):
        return ""
    return f"stat:{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}"


def land_bytes(ctx: ToolContext, target: pathlib.Path, content: str, *, append: bool = False) -> Optional[os.stat_result]:
    """Write one admitted file for any writer.

    A work-domain path is written AS THE WORK DOMAIN (``work_domain.write_text``): the pinned container resolves and
    opens it and makes its parent folder, so an employee's ancestor swap reaches only the work domain and never a
    service root the mapping does not carry. Any other path has its folder made and takes an exact atomic overwrite,
    or an append, which is intentionally not atomized. An append answers the written regular file's stat when it is
    observable (from the open handle on POSIX, else after close on Windows, where NTFS finalizes mtime on close).
    What it left whole is this work's own version, never a person's (``previous_versions``)."""
    from ouroboros import work_domain
    from ouroboros.previous_versions import remember_landed

    if not append:
        if work_domain.is_work(target):
            work_domain.write_text(target, content)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            write_text_atomic(target, content)
        remember_landed(ctx, target, content)
        return None
    remember_landed(ctx, target, None)
    if work_domain.is_work(target):
        work_domain.write_text(target, content, append=True)
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="") as fh:
        fh.write(content)
        fh.flush()
        info = os.fstat(fh.fileno()) if os.name != "nt" else None
    if info is not None:
        return info
    try:
        return os.lstat(target)
    except OSError:
        return None


def landed_despite(target: pathlib.Path, before: Optional[str]) -> Optional[bool]:
    """Whether a write that raised had already changed ``target`` from the text it held (``None``: no such file);
    None when its present state cannot be read back."""
    from ouroboros import work_domain

    try:
        return work_domain.read_text(target) != before
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return None


def shown_target(binding: ResolvedResourceBinding) -> str:
    """The address a result gives a file, one that a read takes back: ``root:path``, a skill reached by path under
    another root by its place in ``runtime_data``, a file outside its root by its absolute path."""
    root, base = ("runtime_data", binding.state_drive_root) if binding.skill_name and binding.root != "skill_payload" \
        else (binding.root, binding.base_path)
    target = binding.target_path
    return f"{root}:{target.relative_to(base).as_posix()}" if target.is_relative_to(base) else str(target)


def resolved_root_line(bindings: Sequence[ResolvedResourceBinding], base: pathlib.Path) -> List[str]:
    """Where the paths of a result start, with a skill's source; nothing when a file lies outside that folder."""
    if not all(item.target_path.is_relative_to(base) for item in bindings):
        return []
    source = f" (source={bindings[0].source})" if bindings[0].skill_name else ""
    return [f"Resolved root: {base}{source}"]


def register_user_file(ctx: ToolContext, target: pathlib.Path, rel: str, facts: Dict[str, Any]) -> str:
    """The task store's copy of a landed ``user_files`` write: its result line, with the retained version among the
    receipt's ``facts``. Raises when the copy could not be registered; the write itself stands."""
    from ouroboros.artifacts import copy_file_to_task_artifacts

    record = copy_file_to_task_artifacts(ctx, target, kind="user_file")
    if not record:
        raise OSError("user file recovery copy was not registered")
    facts["registered"] = True
    if record.get("sha256"):
        facts.setdefault("versions", {})[rel] = f"sha256:{record['sha256']}"
    return f"ARTIFACT_OUTPUTS: registered user file -> artifact_store:{record['name']}"


def record_self_authored_skill(ctx: ToolContext, binding: ResolvedResourceBinding, tool: str) -> None:
    """A new external skill whose root manifest a file tool wrote is this work's own, not a marketplace payload."""
    from ouroboros.skill_loader import SELF_AUTHORED_MARKER_FILENAME, compute_content_hash

    try:
        initial_hash = compute_content_hash(binding.base_path)
    except Exception:
        initial_hash = ""
    record = {
        "schema_version": 1,
        "origin": "self_authored",
        "created_at": utc_now_iso(),
        "chat_id": int(getattr(ctx, "current_chat_id", 0) or 0),
        "task_id": str(getattr(ctx, "task_id", "") or ""),
        "created_by_tool": tool,
        "initial_content_hash": initial_hash,
    }
    state = pathlib.Path(binding.state_drive_root) / "state" / "skills" / binding.skill_name / "self_authored.json"
    state.parent.mkdir(parents=True, exist_ok=True)
    for marker in (binding.base_path / SELF_AUTHORED_MARKER_FILENAME, state):
        atomic_write_json(marker, record, trailing_newline=True)


class NonRepoWriteReceipt:
    """Shared landing, version witness, ``user_files`` capture and typed receipt publication for non-repo writes
    (``artifact_store``, ``task_drive``, ``user_files``; #4314)."""

    def __init__(self, ctx: ToolContext, normalized: str, binding_items: Tuple[ResolvedResourceBinding, ...]) -> None:
        self.ctx = ctx
        self.normalized = normalized
        self.receipted = normalized in {"artifact_store", "task_drive", "user_files"}
        self.shelf = normalized == "artifact_store"
        logicals = [item.logical_base_path for item in binding_items if item.logical_base_path is not None]
        chosen = next((cand for cand in (*logicals, *(item.base_path for item in binding_items))
                       if all(item.target_path.is_relative_to(cand) for item in binding_items)), None)
        self.base = chosen if chosen is not None else binding_items[0].base_path
        self.landed: List[Tuple[str, bool, str]] = []
        self.unchanged: List[str] = []
        self._captured: Dict[str, str] = {}
        self.registered = False

    def _entry_key(self, target: pathlib.Path) -> Optional[str]:
        """Receipt spelling for one resolved target: relative to ``self.base`` when inside it, else the concrete
        resolved path for mixed valid ``user_files`` bindings so no written target is ever dropped."""
        if not self.receipted:
            return None
        if target.is_relative_to(self.base):
            return target.relative_to(self.base).as_posix()
        return str(target) if self.normalized == "user_files" else None

    @staticmethod
    def _stamp(target: pathlib.Path) -> object:
        try:
            info = os.lstat(target)
            return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns
        except FileNotFoundError:
            return None
        except OSError:
            return False  # unobservable: proves neither absence nor a change

    def land(self, target: pathlib.Path, body: str, *, append: bool = False) -> bool:
        """Write one target; False when the shelf already held these exact bytes (nothing is written). A write that
        fails after changing its target records that target without a version beside its error."""
        rel = self._entry_key(target)
        if rel is None:
            land_bytes(self.ctx, target, body, append=append)
            return True
        if self.shelf and ((body == "" and target.is_file() and not target.is_symlink()) if append
                           else _holds_exactly(target, body)):
            self.unchanged.append(rel)
            return False
        before = self._stamp(target)
        try:
            stat_info = land_bytes(self.ctx, target, body, append=append)
        except BaseException:
            after = self._stamp(target) if self.receipted else False
            if False not in (before, after) and after is not None and after != before:
                self.landed.append((rel, self.shelf and before is None, ""))
            raise
        witness = (version_witness(target=target, stat_info=stat_info) if append else version_witness(body)) \
            if self.shelf else ""
        self.landed.append((rel, self.shelf and before is None, witness))
        return True

    def capture_user_file(self, target: pathlib.Path, rel_path: str, ok_text: str) -> Tuple[str, bool]:
        """Register a landed ``user_files`` write in the task store; returns ``(result_text, ok)``."""
        key, facts = self._entry_key(target), {}
        self._captured.pop(key, None)
        try:
            line = register_user_file(self.ctx, target, key, facts)
        except Exception as exc:
            return (f"⚠️ ARTIFACT_OUTPUT_ERROR: {rel_path} WAS written but its user artifact registration failed: {exc}",
                    False)
        self._captured.update(facts.get("versions") or {})
        self.registered = True
        return f"{ok_text}\n{line}", True

    def publish(self, text: str, *, failed: bool = False) -> str:
        """Attach typed path/root/version facts to TEXT (or typed no-op when every target was unchanged)."""
        if not (self.landed or self.unchanged):
            return text
        if not self.landed and not failed:
            return _unchanged_result(self.ctx, [f"{self.normalized}:{rel}" for rel in self.unchanged], self.base)
        if self.unchanged:
            text += "\nUnchanged, not rewritten (already held exactly this content): " + ", ".join(self.unchanged)
        versions = ({rel: version for rel, _new, version in self.landed} if self.shelf
                    else (dict(self._captured) if self.normalized == "user_files" and self._captured else None))
        return _with_path_facts(
            self.ctx, "write_file", text, self.base,
            [rel for rel, _new, _version in self.landed], self.unchanged,
            created=[rel for rel, new, _version in self.landed if new],
            logical_root=self.normalized,
            versions=versions,
            registered=self.registered,
        )


def _check_data_shrink_guard(target: pathlib.Path, new_content: str, force: bool = False, *,
                             recovery: str = "", shown: str = "") -> Optional[str]:
    """Block a likely accidental truncation unless force=True. A target that does not exist passes (a fresh create is
    any size). ``recovery`` replaces the full-write next step; exact editors pass ``edit_ops.EXACT_EDIT_SHRINK_RECOVERY``.
    Never raises."""
    from ouroboros.config import get_runtime_mode
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

    if force or mode_has_unrestricted_agency(get_runtime_mode()):
        return None
    from ouroboros import work_domain  # a work file's previous bytes: the confined intake

    try:
        if not work_domain.exists(target):
            return None
        old_len, new_len = len(work_domain.read_text(target)), len(new_content)
    except Exception:
        return None
    if old_len <= 0 or new_len >= old_len * 0.7:
        return None
    return (f"⚠️ WRITE_BLOCKED: new content for '{shown or target.name}' is {round(new_len / old_len * 100)}% of original "
            f"({old_len} -> {new_len} chars). This looks like accidental truncation. "
            + (recovery or "Use edit_text for surgical edits, or pass force=true to confirm an intentional rewrite."))


def _check_shrink_guard(binding: ResolvedResourceBinding, new_content: str, force: bool = False, *,
                        recovery: str = "") -> Optional[str]:
    """The shrink guard of the repository lanes: it speaks only for a file Git tracks there."""
    relative = _git()._binding_repo_rel(binding)
    refusal = _check_data_shrink_guard(binding.target_path, new_content, force, recovery=recovery, shown=relative)
    if refusal is None:
        return None
    from ouroboros import work_domain  # its Git runs as the work domain

    try:
        tracked = work_domain.run(["git", "--literal-pathspecs", "ls-files", "--error-unmatch", "--",
                                   _git().safe_relpath(relative)], cwd=str(binding.base_path), capture_output=True, text=True)
    except Exception:
        return None
    return refusal if tracked.returncode == 0 else None


def _repo_write(ctx: ToolContext, items: List[Dict[str, str]], binding_items: Tuple[ResolvedResourceBinding, ...],
                *, mode: str = "overwrite", force: bool = False, display_root: str = "active_workspace") -> str:
    """Write admitted file(s) to a repository working directory without committing.

    ``mode="append"`` appends instead of overwriting (#447 D2: write_file declares
    the parameter for every root — dropping it here turned a chunked large-file
    write into an overwrite that destroyed every prior chunk while reporting
    success). An append chunk is not a full file, so the full-file syntax guard,
    the shrink guard, and the overwrite diff do not apply to it."""
    for e in items:
        if e["content"].strip().startswith(_git()._CONTENT_OMITTED_PREFIX):
            return (
                f"⚠️ WRITE_ERROR: content for '{e['path']}' looks like a compaction marker. "
                "Re-read the file and provide the actual content."
            )

    # Pre-write syntax guard for known formats (from edit_sketch's verification
    # rails, editbench v2): a full-file overwrite that doesn't even parse is
    # never intentional — block BEFORE any write, force bypasses (deliberately
    # invalid fixtures). Runs before the write loop so the batch stays atomic.
    # P3: the force bypass is never silent — a forced write of invalid content
    # still discloses what the guard found in the success message.
    syntax_bypass_notes: List[str] = []
    if mode != "append":  # an append chunk is not a full file — the guard would block every chunk
        for e, binding in zip(items, binding_items):
            rel_path = _git()._binding_repo_rel(binding)
            syntax_err = _syntax_check(rel_path, e["content"])
            if not syntax_err:
                continue
            if force:
                syntax_bypass_notes.append(f"{rel_path}: {syntax_err}")
                continue
            return publish_no_effect(ctx, (
                f"⚠️ WRITE_BLOCKED_SYNTAX: {syntax_err} for '{e['path']}'. "
                "Nothing was written. Fix the content, or pass force=true for an "
                "intentionally invalid file."
            ), tool_name="write_file")

    from ouroboros.previous_versions import keep

    # An append leaves the former bytes where they are: the beginning of the file.
    previous, refused = keep(ctx, [(binding, e["content"]) for e, binding in zip(items, binding_items)]
                             if mode != "append" else ())
    if refused:
        return publish_no_effect(ctx, f"⚠️ WRITE_BLOCKED: {refused}.", tool_name="write_file")
    written = []
    written_paths: List[str] = []
    unchanged: List[str] = []  # already held exactly this content: not rewritten, not captured as a new result
    overwrite_diffs: List[str] = []
    capture_notes: List[str] = []
    from ouroboros.workspace_file_outputs import capture_known_workspace_outputs

    root_fact = binding_items[0].root if binding_items[0].root != "active_workspace" else ""
    # The version each automatic capture of a workspace write retained, said by the capture itself (#4314).
    captured: Optional[Dict[str, str]] = None if root_fact else {}

    def receipt(text: str) -> str:
        return _with_path_facts(ctx, "write_file", text, binding_items[0].base_path, written_paths, unchanged,
                                logical_root=root_fact, versions=captured or None)

    for e, binding in zip(items, binding_items):
        rel_path = _git()._binding_repo_rel(binding)
        # Append can only grow a file, so the truncation shrink-guard does not apply.
        shrink_warning = None if mode == "append" else _git()._check_shrink_guard(
            binding, e["content"], force=force,
        )
        if shrink_warning:
            if written:
                _git()._invalidate_advisory(
                    ctx,
                    changed_paths=written_paths,
                    mutation_root=binding_items[0].base_path,
                    source_tool="write_file",
                )
            return receipt("\n".join([
                shrink_warning, *([f"Successfully written: {', '.join(written)}"] if written else []), *capture_notes]))
        try:
            target = binding.target_path
            if mode == "append":
                land_bytes(ctx, target, e["content"], append=True)
                written.append(f"{display_root}:{rel_path} (+{len(e['content'])} chars appended)")
                written_paths.append(rel_path)
                note = capture_known_workspace_outputs(
                    ctx, binding.base_path, [rel_path], source_tool="write_file", include_preamble=not capture_notes,
                    versions=captured,
                )
                if note:
                    capture_notes.append(note)
                continue
            if _holds_exactly(target, e["content"]):
                unchanged.append(rel_path)
                continue
            old_content: Optional[str] = None
            from ouroboros import work_domain  # the previous bytes of a work file: confined intake

            if work_domain.exists(target):
                try:
                    old_content = work_domain.read_text(target)
                except Exception:
                    old_content = None
            land_bytes(ctx, target, e["content"])
            capture_notes += [previous[target]] if target in previous else []
            written.append(f"{display_root}:{rel_path} ({len(e['content'])} chars)")
            written_paths.append(rel_path)
            note = capture_known_workspace_outputs(
                ctx, binding.base_path, [rel_path], source_tool="write_file", include_preamble=not capture_notes,
                versions=captured,
            )
            if note:
                capture_notes.append(note)
            if old_content is not None and old_content != e["content"]:
                overwrite_diffs.append(_unified_diff(rel_path, old_content, e["content"], cap=120))
        except Exception as exc:
            if written:
                _git()._invalidate_advisory(
                    ctx,
                    changed_paths=written_paths,
                    mutation_root=binding_items[0].base_path,
                    source_tool="write_file",
                )
            already = ", ".join(written) if written else "(none)"
            return receipt(
                f"⚠️ FILE_WRITE_ERROR on '{e['path']}': {exc}\n"
                f"Successfully written before error: {already}"
                + ("\n" + "\n".join(capture_notes) if capture_notes else "")
            )

    if unchanged and not written:
        return _unchanged_result(ctx, [f"{display_root}:{rel}" for rel in unchanged], binding_items[0].base_path)
    _git()._invalidate_advisory(
        ctx,
        changed_paths=written_paths,
        mutation_root=binding_items[0].base_path,
        source_tool="write_file",
    )
    summary = ", ".join(written)
    system_target = _git()._binding_targets_system_repo(ctx, binding_items[0])
    if capture_notes:
        result = f"✅ Written {len(written)} file(s): {summary}\n" + "\n".join(capture_notes)
    elif ctx.is_workspace_mode() and not system_target:
        result = (
            f"✅ Written {len(written)} file(s): {summary}\n"
            "Files are on disk in the active workspace. " + workspace_edit_note(ctx)
        )
    elif not system_target:
        result = (
            f"✅ Written {len(written)} file(s): {summary}\n"
            "Files are on disk in the active workspace."
        )
    else:
        result = (
            f"✅ Written {len(written)} file(s): {summary}\n"
            "Files are on disk but NOT committed. Run commit_reviewed when ready."
        )
    if unchanged:
        result += "\nUnchanged, not rewritten (already held exactly this content): " + ", ".join(
            f"{display_root}:{rel}" for rel in unchanged)
    result += f"\nResolved root: {binding_items[0].base_path}"
    if syntax_bypass_notes:
        result += (
            "\n⚠️ SYNTAX_GUARD_BYPASSED (force=true): "
            + "; ".join(syntax_bypass_notes)
        )
    if overwrite_diffs:
        result += (
            "\nDiff vs the previous version (verify it matches your intent):\n"
            + "\n".join(overwrite_diffs)
        )
    for note in _system_repo_notes(binding_items[0].base_path, written_paths) if system_target else []:
        result += f"\n{note}"
    return receipt(result)


def _repo_edit_binding(binding: ResolvedResourceBinding) -> bool:
    """Git recovery applies to repo lanes, never a payload reached by a repo alias."""
    return binding.root in {"active_workspace", "system_repo"} and binding.source in {
        "active_workspace", "system_repo", "project_room"
    }


def workspace_edit_note(ctx: ToolContext) -> str:
    """Explain capture without inventing broader Git authority."""
    from ouroboros.contracts.task_constraint import normalize_task_constraint

    constraint = normalize_task_constraint(getattr(ctx, "task_constraint", None))
    if constraint is not None and constraint.surface == "self_worktree":
        return "Do not commit this self-worktree; return the captured patch for parent integration."
    return "The headless runner captures a workspace patch; it is not proof of Git commit or publication."


def _finish_mutation(ctx: ToolContext, changed_paths: List[str], source_tool: str,
                     binding: ResolvedResourceBinding, facts: Dict[str, Any]) -> str:
    """The words after an edit follow the place its binding resolved; a repository's advisory snapshot goes stale.

    An installed skill's payload asks for its review. A repository lane says what is not committed, which protected
    surface or seed it touched, and what the workspace capture retained; into the receipt's ``facts`` go the
    ``versions`` an ``active_workspace`` write's own capture kept (#4314), never another root's in that folder. Any
    other place (a user file, scratch, the result shelf, runtime data) is told nothing about Git."""
    lines: List[str] = []
    if _repo_edit_binding(binding):
        _git()._invalidate_advisory(ctx, changed_paths=changed_paths, mutation_root=binding.base_path, source_tool=source_tool)
    if binding.skill_name:
        lines.append("Run skill_review for this skill before enabling or declaring it ready.")
    elif _repo_edit_binding(binding) and binding_targets_system_repo(ctx, binding):
        lines.append("Files are on disk but NOT committed. Run commit_reviewed when ready.")
        lines += _system_repo_notes(binding.base_path, changed_paths)
    elif _repo_edit_binding(binding):
        from ouroboros.workspace_file_outputs import capture_known_workspace_outputs

        captured: Dict[str, str] = {}
        note = capture_known_workspace_outputs(
            ctx, binding.base_path, changed_paths, source_tool=source_tool, versions=captured)
        if captured and binding.root == "active_workspace":
            facts["versions"] = {**(facts.get("versions") or {}), **captured}
        lines.append(note or "Files are on disk but NOT committed."
                     + (f" {workspace_edit_note(ctx)}" if ctx.is_workspace_mode() else ""))
    return "\n".join([*lines, *resolved_root_line([binding], binding.base_path)])


def _system_repo_notes(base: pathlib.Path, changed_paths: List[str]) -> List[str]:
    """What a landed change of Ouroboros's own source says beside the write: a seed is not the installed copy, the size
    it grew by, and the protected surface it touched. The mode ALLOWS a protected write; this notice is what keeps it
    visible (ARCHITECTURE "Safety and runtime mode", SYSTEM.md "Safety-critical files")."""
    from ouroboros.review import diff_pulse

    notes = []
    if any(pathlib.PurePosixPath(rel).parts[:1] == ("skills",) for rel in changed_paths):
        notes.append("ℹ️ Native seed boundary: system_repo/skills changed; the installed "
                     "data/skills/native copy remains unchanged until launcher reseed.")
    if pulse := diff_pulse(base, changed_paths):
        notes.append(pulse)
    protected = _git().protected_paths_in(changed_paths)
    if protected and _git().mode_allows_protected_write(_git()._current_runtime_mode()):
        notes.append("\n" + _git().core_patch_notice(protected))
    return notes


def shelf_facts(binding: ResolvedResourceBinding, contents: Dict[str, str],
                created: List[str] = (), deleted: List[str] = ()) -> Dict[str, Any]:
    """Receipt extras of an edit (#4314): ``logical_root`` on non-workspace roots, created targets and exact
    content versions on the result shelf (``artifact_store``), and ``"deleted"`` for an explicit deletion on any root."""
    versions = {rel: "deleted" for rel in deleted}
    if binding.root == "artifact_store":
        versions = {**{rel: version_witness(text) for rel, text in contents.items()}, **versions}
    return {**({"logical_root": binding.root} if binding.root != "active_workspace" else {}),
            **({"created": list(created)} if binding.root == "artifact_store" else {}),
            **({"versions": versions} if versions else {})}


def _partial_write_failure(
    ctx: ToolContext,
    changed_paths: List[str],
    source_tool: str,
    tag: str,
    detail: str,
    binding: ResolvedResourceBinding,
    *,
    pending: List[str] = (),
    recovery: List[str] = (),
    facts: Dict[str, Any] | None = None,
    unread: bool = False,
) -> str:
    """Report an I/O failure that landed AFTER some files were already written (``facts``: ``shelf_facts``).

    Validation is atomic — nothing is written until every file and hunk resolves
    — but the write phase itself is a sequence of per-file writes, so a disk
    error mid-sequence leaves the earlier files applied. Those files are real
    worktree mutations, so the advisory snapshot must go stale here exactly as it
    would on success; otherwise `commit_reviewed` would accept them against a
    pre-review taken before they existed. The residual is disclosed, not hidden:
    changed and not-attempted files are named, and a caller is never told to
    repeat edits that already landed. With nothing landed it is an I/O failure
    all the same, never a refusal of the call. ``unread``: the failed file itself
    could not be read back, so nobody claims that it stayed as it was.
    """
    skipped = f"\nNot attempted: {', '.join(pending)}." if pending else ""
    copies = ("\nRecovery copies:\n" + "\n".join(recovery)) if recovery else ""

    if changed_paths:
        if binding.skill_name:
            from ouroboros.contracts.task_constraint import normalize_task_constraint
            from ouroboros.skill_repair_admission import advance_repair_expected_hash

            constraint = normalize_task_constraint(getattr(ctx, "task_constraint", None))
            if constraint and constraint.has_selected_skill:
                advance_repair_expected_hash(binding.state_drive_root, constraint, task_id=ctx.task_id)
        meta_facts = dict(facts or {})
        footer = _finish_mutation(ctx, changed_paths, source_tool, binding, meta_facts)
        # NOT the tools' own *_ERROR prefix: those read as validation refusals
        # (a counted/context miss) and are classified as policy denials. This is a
        # genuine partial mutation from an I/O fault and must stay an execution
        # failure, so it carries its own prefix and lands in the generic `error`.
        if binding.root != "active_workspace":
            meta_facts.setdefault("logical_root", binding.root)
        return _with_path_facts(ctx, source_tool, (
            f"⚠️ EDIT_OPS_PARTIAL_WRITE_FAILED ({tag}): {detail}\n"
            f"PARTIALLY APPLIED — these files WERE written: {', '.join(changed_paths)}.{skipped}\n"
            "Do not repeat this call: read the written files and continue from their current content."
            f"{copies}\n" + footer
        ), binding.base_path, changed_paths, (), **meta_facts)
    return (f"⚠️ EDIT_OPS_WRITE_FAILED ({tag}): {detail}\n"
            f"{'No other file was written' if unread else 'Nothing was written'}.{skipped}{copies}")


def _syntax_check(rel: str, content: str) -> str:
    """Cheap validity check for known formats. Returns error text or ''."""
    try:
        if rel.endswith(".py"):
            compile(content, rel, "exec")
        elif rel.endswith(".json"):
            json.loads(content)
    except SyntaxError as e:
        return f"content has a Python syntax error at line {e.lineno}: {e.msg}"
    except ValueError as e:
        # compile() raises a bare ValueError for content Python cannot even scan
        # (a NUL byte, for one). Report it against the format actually checked —
        # "not valid JSON" for a .py file sends the fix in the wrong direction.
        kind = "Python source" if rel.endswith(".py") else "JSON"
        return f"content is not valid {kind}: {e}"
    except Exception:
        return ""
    return ""


def _unified_diff(rel: str, before: str, after: str, cap: int = 400) -> str:
    diff_lines = list(
        difflib.unified_diff(
            before.splitlines(), after.splitlines(),
            fromfile=f"a/{rel}", tofile=f"b/{rel}", lineterm="",
        )
    )
    # splitlines() drops the final terminator, so adding or removing the trailing
    # newline is invisible to the line diff. This rail exists to let the agent
    # VERIFY an overwrite; reporting "no textual changes" for a file whose bytes
    # did change is the one thing it must never do.
    trailing_note = ""
    if before.endswith("\n") != after.endswith("\n"):
        trailing_note = (
            "\\ No newline at end of file (the previous version had one)"
            if before.endswith("\n")
            else "\\ Newline added at end of file"
        )
    if not diff_lines:
        return trailing_note or "(no textual changes)"
    clipped = diff_lines[:cap]
    if len(diff_lines) > cap:
        clipped.append(f"... diff truncated ({len(diff_lines) - cap} more lines)")
    if trailing_note:
        clipped.append(trailing_note)
    return "\n".join(clipped)
