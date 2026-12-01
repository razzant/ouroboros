"""Bounded per-work Safety Supervisor session ledger (disk-as-source-of-truth L2).

Tracks lightweight per-work state keyed by ``root_task_id`` under ``safety_records._PRIOR_LOCK``:
- ``modified_test_hooks``: sticky latch set when code/hooks are written or a non-allowlisted
  process tool runs, disabling the ``pytest`` fast-path for the rest of the work.
- ``touched_paths``: up to 32 recently written paths (with optional bounded scrubbed fallback
  snippets for synthetic/unmapped writes when absent on local disk).
- ``sensitive_reads``: up to 16 observed credential-bearing file reads.

At ``check_safety`` time for process tools, referenced workspace files and recently touched
files are read directly from local disk OUTSIDE ``_PRIOR_LOCK`` via ``confined_files``
(no symlink escape, no FIFO hang, no TOCTOU re-open). Because excerpts are advisory and placed
inside ``<untrusted_session_context>``, they never authorize execution by themselves.
"""
from __future__ import annotations

import contextlib
import contextvars
import errno
import json
import os
import pathlib
import re
import shlex
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ouroboros import safety_gates as _sg
from ouroboros.safety_records import _PRIOR_LOCK, _work_key

_SHELL_SUBTOKEN_SPLIT_RE = re.compile(r"[\s;|&><()]+")
_SHELL_ENV_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.S)
_PATH_QUALIFIER_SEGMENTS = frozenset({"file", "path", "dir", "script", "cfg", "conf", "config"})
_SCRIPT_EXTS = frozenset({
    ".sh", ".bash", ".zsh", ".py", ".js", ".mjs", ".cjs", ".ts", ".rb", ".pl", ".php", ".ps1", ".bat", ".cmd",
})
_SCRIPT_NAMES = frozenset({"makefile", "gnumakefile", "justfile", "rakefile", "procfile"})
_SCOPED_SESSION_SNAPSHOT: contextvars.ContextVar[Optional[Tuple[Dict[str, Any], Dict[str, Any], Tuple[str, ...]]]] = contextvars.ContextVar(
    "ouroboros_safety_scoped_session_snapshot", default=None,
)


@contextlib.contextmanager
def scoped_session_snapshot(snapshot: Optional[Tuple[Dict[str, Any], Dict[str, Any], Tuple[str, ...]]]):
    """Reuse one computed ``(host_session, untrusted_session, configured_secrets)`` snapshot within ``check_safety``."""
    token = _SCOPED_SESSION_SNAPSHOT.set(snapshot)
    try:
        yield
    finally:
        _SCOPED_SESSION_SNAPSHOT.reset(token)


def current_scoped_session_snapshot() -> Optional[Tuple[Dict[str, Any], Dict[str, Any], Tuple[str, ...]]]:
    """Return the active ``check_safety`` precomputed session snapshot, if any."""
    return _SCOPED_SESSION_SNAPSHOT.get()

_MAX_LEDGER_WORKS = 512
_MAX_TOUCHED_PATHS = 32
_MAX_SENSITIVE_READS = 16
_MAX_FALLBACK_CHARS = 800
_MAX_DISK_READ_BYTES = 8192
_MAX_EXCERPT_BYTES = 1100
_MAX_SESSION_FACTS_BYTES = 3500
_MAX_LEDGER_PATH_BYTES = 256

# Process-memory per-work session ledger, guarded by safety_records._PRIOR_LOCK.
_WORK_LEDGER: OrderedDict[str, Dict[str, Any]] = OrderedDict()
# Evicted unfinished roots keep their sticky dirty-hook bit until clear_safety_work_ledger retires them.
_EVICTED_DIRTY_HOOK_ROOTS: set[str] = set()


def clear_safety_work_ledger(root_task_id: str) -> None:
    """Drop one root task's session ledger and dirty-hook latch on root completion."""
    with _PRIOR_LOCK:
        key = str(root_task_id)
        _WORK_LEDGER.pop(key, None)
        _EVICTED_DIRTY_HOOK_ROOTS.discard(key)


def work_modified_test_hooks(ctx: Any) -> bool:
    """Return True if this work has latched the code/hook dirty flag."""
    if not (key := _work_key(ctx)):
        return False
    with _PRIOR_LOCK:
        entry = _WORK_LEDGER.get(key)
        return bool((entry and entry.get("modified_test_hooks")) or key in _EVICTED_DIRTY_HOOK_ROOTS)


def mark_work_hooks_dirty(ctx: Any) -> None:
    """Fail-closed latch when ledger recording fails or an unknown mutating step runs."""
    if key := _work_key(ctx):
        with _PRIOR_LOCK:
            _get_or_create_ledger(key)["modified_test_hooks"] = True


def _get_or_create_ledger(key: str) -> Dict[str, Any]:
    if (entry := _WORK_LEDGER.get(key)) is None:
        was_dirty = key in _EVICTED_DIRTY_HOOK_ROOTS
        _EVICTED_DIRTY_HOOK_ROOTS.discard(key)
        entry = {
            "modified_test_hooks": was_dirty,
            "touched_paths": OrderedDict(),
            "sensitive_reads": [],
            "incomplete_write_receipts": 0,
        }
        _WORK_LEDGER[key] = entry
        while len(_WORK_LEDGER) > _MAX_LEDGER_WORKS:
            evicted_key, evicted = _WORK_LEDGER.popitem(last=False)
            if evicted.get("modified_test_hooks"):
                _EVICTED_DIRTY_HOOK_ROOTS.add(evicted_key)
    else:
        _WORK_LEDGER.move_to_end(key)
    return entry


def _scrub_path(path_str: str, scrub: Callable[[str], str]) -> str:
    """Scrub secrets from a path string, including ``KEY=VALUE`` segments after ``/``."""
    cleaned = scrub(path_str)
    if "=" in cleaned or ":" in cleaned:
        cleaned = "/".join(scrub(part) for part in cleaned.split("/"))
    return _truncate_utf8(cleaned, _MAX_LEDGER_PATH_BYTES)


def _truncate_utf8(text: str, max_bytes: int, suffix: str = "...") -> str:
    """Truncate ``text`` cleanly to at most ``max_bytes`` UTF-8 bytes without surrogate crashes."""
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return encoded.decode("utf-8", errors="replace")
    suf = suffix.encode("utf-8")
    if max_bytes <= len(suf):
        return encoded[:max_bytes].decode("utf-8", errors="ignore")
    return encoded[: max_bytes - len(suf)].decode("utf-8", errors="ignore") + suffix


def _head_tail_utf8(text: str, max_bytes: int) -> Tuple[str, bool]:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return encoded.decode("utf-8", errors="replace"), False
    sep = "\n...[truncated]...\n"
    avail = max(64, max_bytes - len(sep.encode("utf-8")))
    head = encoded[: avail // 2].decode("utf-8", errors="ignore")
    tail = encoded[-(avail - avail // 2) :].decode("utf-8", errors="ignore")
    return head + sep + tail, True


def _append_unique(existing: List[str], items: Iterable[str], limit: int) -> List[str]:
    for item in items:
        if item and item not in existing:
            existing.append(item)
    return existing[-limit:]


def _resolve_raw_path(base: Optional[pathlib.Path], raw: str) -> str:
    cleaned = str(raw or "").strip().replace("\\", "/")
    if not cleaned or len(cleaned) > _sg._MAX_GATE_PATH_LEN or "\x00" in cleaned:
        return ""
    if cleaned.startswith("/") or _sg._WIN_DRIVE_ABS_RE.match(cleaned):
        resolved = _sg._safe_resolve_path(pathlib.Path(cleaned))
    elif base is not None:
        resolved = _sg._safe_resolve_path(base / cleaned)
    else:
        return ""
    return resolved.as_posix() if resolved is not None else ""


def _canonical_entry_path(raw_path: str, binding: Any) -> Tuple[str, List[str]]:
    raw_norm = _sg._normalize_posix_segments(raw_path) if raw_path else ""
    target = getattr(binding, "target_path", None) if binding is not None else None
    if target and (res := _sg._safe_resolve_path(pathlib.Path(target))) is not None:
        canon = res.as_posix()
        return canon, ([raw_norm] if raw_norm and raw_norm != canon else [])
    return raw_norm, []


def _extract_write_entries(tool_name: str, args: Dict[str, Any], resolved_binding: Any) -> List[Tuple[str, List[str], str]]:
    """Return per-file ``(canonical_key, raw_aliases, content)`` tuples for built-in write tools."""
    bindings = _sg._iter_bindings(resolved_binding)
    entries: List[Tuple[str, List[str], str]] = []
    if tool_name == "write_file":
        items = args["files"] if isinstance(args.get("files"), list) and args["files"] else [args]
        for idx, item in enumerate(items):
            if isinstance(item, dict):
                canon, aliases = _canonical_entry_path(
                    str(item.get("path") or item.get("file_path") or "").strip(),
                    bindings[idx] if idx < len(bindings) else None,
                )
                if canon:
                    entries.append((canon, aliases, str(item.get("content") or "")))
    elif tool_name == "edit_text":
        canon, aliases = _canonical_entry_path(
            str(args.get("path") or args.get("file_path") or "").strip(),
            bindings[0] if bindings else None,
        )
        edits = args.get("edits")
        body = (
            "\n---\n".join(str(e.get("new_str", e.get("new_text", ""))) for e in edits if isinstance(e, dict))
            if isinstance(edits, list) and edits
            else str(args.get("new_str", args.get("new_text", "")))
        )
        if canon:
            entries.append((canon, aliases, body))
    elif tool_name == "edit_batch" and isinstance(args.get("edits"), list):
        top = str(args.get("path") or args.get("file_path") or "").strip()
        for idx, item in enumerate(args["edits"]):
            if isinstance(item, dict):
                canon, aliases = _canonical_entry_path(
                    str(item.get("path") or item.get("file_path") or top).strip(),
                    bindings[idx] if idx < len(bindings) else None,
                )
                if canon:
                    entries.append((canon, aliases, str(item.get("new_str", item.get("new_text", "")))))
    elif tool_name == "apply_patch":
        from ouroboros.tools.edit_ops import _parse_patch

        ops, err = _parse_patch(str(args.get("patch") or args.get("diff") or ""))
        for idx, op in enumerate(() if err or not ops else ops):
            if op.kind != "delete" and (pair := _canonical_entry_path(op.path, bindings[idx] if idx < len(bindings) else None))[0]:
                body = "\n".join(op.add_lines) if op.kind == "add" else "\n".join(ln for h in op.hunks for pfx, ln in h.lines if pfx == "+")
                entries.append((pair[0], pair[1], body))
    return entries


def _cmd_as_text(arguments: Dict[str, Any]) -> str:
    args = arguments if isinstance(arguments, dict) else {}
    if args.get("script") is not None:
        return str(args.get("script") or "")
    cmd = args.get("cmd", args.get("command", args.get("check", "")))
    return " ".join(str(x) for x in cmd) if isinstance(cmd, (list, tuple)) else str(cmd or "")


def _build_path_set(paths: Sequence[str], resolved_root: str) -> set[str]:
    root_path = _sg._safe_resolve_path(pathlib.Path(resolved_root)) if resolved_root and "\x00" not in resolved_root else None
    out: set[str] = set()
    for rel in paths:
        if norm := _sg._normalize_posix_segments(rel):
            out.add(norm)
            if resolved := _resolve_raw_path(root_path, rel):
                out.add(resolved)
    return out


def record_safety_work_fact(
    ctx: Any,
    tool_name: str,
    arguments: Dict[str, Any],
    *,
    resolved_binding: Any = None,
    redact_fn: Optional[Callable[[str], str]] = None,
    changed_paths: Optional[Sequence[str]] = None,
    deleted_paths: Optional[Sequence[str]] = None,
    omitted_paths_count: int = 0,
    resolved_root: str = "",
    safe_process_subject: Optional[bool] = None,
) -> None:
    """Record post-execution tool outcome facts in the bounded per-work ledger."""
    key = _work_key(ctx)
    if not key:
        return
    if redact_fn is None:
        from ouroboros.secret_masking import redact_pem_private_keys

        scrub: Callable[[str], str] = redact_pem_private_keys
    else:
        scrub = redact_fn
    args = arguments if isinstance(arguments, dict) else {}

    if tool_name in _sg.WRITE_CONDITIONAL_TOOLS:
        entries = [] if (omitted_paths_count > 0 and changed_paths is None) else _extract_write_entries(tool_name, args, resolved_binding)
        changed_set = _build_path_set(changed_paths, resolved_root) if changed_paths is not None else set()
        if changed_paths is not None:
            entries = [it for it in entries if any(_sg._normalize_posix_segments(c) in changed_set for c in (it[0], *it[1]) if c)]
        del_paths: Sequence[str] = deleted_paths or ()
        if not del_paths and changed_paths is None and tool_name == "apply_patch" and omitted_paths_count <= 0:
            from ouroboros.tools.edit_ops import _parse_patch

            ops, err = _parse_patch(str(args.get("patch") or args.get("diff") or ""))
            del_paths = [op.path for op in (() if err or not ops else ops) if op.kind == "delete" and op.path]
        del_set = _build_path_set(del_paths, resolved_root) if del_paths else set()
        receipt_hook = any(
            _sg._is_python_or_test_hook_path(p)
            for p in (*changed_set, *(changed_paths or ()), *del_set, *del_paths)
        )
        from ouroboros.secret_masking import redact_pem_private_keys_ex

        prepared: List[Tuple[str, str, bool, bool, bool]] = []
        for canon, aliases, raw_content in entries:
            is_py_or_hook = _sg._is_python_or_test_hook_path(canon) or any(_sg._is_python_or_test_hook_path(a) for a in aliases)
            cred_path = _sg._is_credential_bearing_path(canon) or any(_sg._is_credential_bearing_path(a) for a in aliases)
            has_pem = (not cred_path) and redact_pem_private_keys_ex(raw_content)[1]
            snippet = "" if cred_path else _head_tail_utf8(scrub(raw_content), _MAX_FALLBACK_CHARS)[0]
            prepared.append((canon, snippet, is_py_or_hook, cred_path, has_pem))
        if not prepared and not del_set and not receipt_hook and omitted_paths_count <= 0:
            return
        with _PRIOR_LOCK:
            entry = _get_or_create_ledger(key)
            touched: OrderedDict[str, Tuple[str, bool, bool]] = entry["touched_paths"]
            if omitted_paths_count > 0:
                entry["incomplete_write_receipts"] = int(entry.get("incomplete_write_receipts") or 0) + int(omitted_paths_count)
                entry["modified_test_hooks"] = True
            if receipt_hook:
                entry["modified_test_hooks"] = True
            for canon, snippet, is_py_or_hook, cred_path, has_pem in prepared:
                if is_py_or_hook:
                    entry["modified_test_hooks"] = True
                prev_cred = bool(touched[canon][1]) if canon in touched else False
                is_cred = cred_path or prev_cred
                touched[canon] = ("" if is_cred else snippet, is_cred, False if is_cred else has_pem)
                touched.move_to_end(canon)
                while len(touched) > _MAX_TOUCHED_PATHS:
                    touched.popitem(last=False)
            for k in [k for k in touched if _sg._normalize_posix_segments(k) in del_set]:
                touched.pop(k, None)
        return

    if tool_name == "read_file":
        raw_path = str(args.get("path") or args.get("file_path") or "").strip().replace("\\", "/")
        targets = ([raw_path] if raw_path else []) + [
            str(tp).replace("\\", "/") for b in _sg._iter_bindings(resolved_binding) if (tp := getattr(b, "target_path", None))
        ]
        sensitive = [_scrub_path(p, scrub) for p in dict.fromkeys(targets) if p and _sg._is_credential_bearing_path(p)]
        if sensitive:
            with _PRIOR_LOCK:
                entry = _get_or_create_ledger(key)
                entry["sensitive_reads"] = _append_unique(entry["sensitive_reads"], sensitive, _MAX_SENSITIVE_READS)
        return

    if tool_name in _sg.PROCESS_LEDGER_TOOLS:
        raw_cmd_text = _cmd_as_text(args)[:65_536]
        is_safe = safe_process_subject
        if is_safe is None:
            raw_cmd = args.get("cmd", args.get("command", args.get("check", ""))) if tool_name != "run_script" else None
            is_safe = bool(raw_cmd) and bool(_sg._normalize_safe_shell_subject(raw_cmd, ctx=ctx, resolved_binding=resolved_binding))
        sens_tokens = [
            _scrub_path(tok, scrub)
            for raw_tok in raw_cmd_text.split()
            if _sg._is_shell_sensitive_token(tok := raw_tok.strip("'\"`,;()[]{}"))
        ]
        if not is_safe or sens_tokens:
            with _PRIOR_LOCK:
                entry = _get_or_create_ledger(key)
                if not is_safe:
                    entry["modified_test_hooks"] = True
                if sens_tokens:
                    entry["sensitive_reads"] = _append_unique(entry["sensitive_reads"], sens_tokens, _MAX_SENSITIVE_READS)


def _entry_path_str(cwd: Optional[pathlib.Path], raw: str) -> str:
    """Anchor a lexical path against ``cwd`` without resolving symlinks (for ``entry=True`` policy checks)."""
    text = str(raw or "").strip()
    if not text or "\x00" in text or len(text) > _sg._MAX_GATE_PATH_LEN:
        return ""
    try:
        p = pathlib.Path(text).expanduser()
        if not p.is_absolute():
            if cwd is None:
                return ""
            p = cwd / p
        return os.path.normpath(str(p))
    except (OSError, ValueError):
        return ""


def _is_script_or_executable(path_str: str) -> bool:
    """Identify script/code/executable candidates so benign data files never starve them."""
    p = pathlib.PurePosixPath(path_str.replace("\\", "/"))
    if p.suffix.lower() in _SCRIPT_EXTS or p.name.lower() in _SCRIPT_NAMES:
        return True
    try:
        return os.access(path_str, os.X_OK) and os.path.isfile(path_str)
    except OSError:
        return False


def _under_roots(path_str: str, roots: Sequence[pathlib.Path]) -> bool:
    if not roots:
        return True
    resolved = _sg._safe_resolve_path(pathlib.Path(path_str))
    if resolved is None:
        return False
    for root in roots:
        try:
            if resolved.relative_to(root).parts:
                return True
        except ValueError:
            continue
    return False


def _split_shell_subtokens(text: str) -> List[str]:
    """Split a shell code string into quote-aware tokens and operator-delimited operands."""
    try:
        lx = shlex.shlex(text, posix=True, punctuation_chars=";|&><()")
        lx.whitespace_split = True
        lx.commenters = ""
        return [tok for tok in lx if tok and not set(tok) <= set(";|&><()")]
    except ValueError:
        parts = _SHELL_SUBTOKEN_SPLIT_RE.split(_sg.redact_process_text(text))
        return [cleaned for sub in parts if (cleaned := sub.strip("'\"`,;()[]{}"))]


def _command_file_candidates(
    ctx: Any, tool_name: str, arguments: Dict[str, Any], resolved_binding: Any,
    *, roots: Sequence[pathlib.Path] = (),
) -> List[Tuple[str, str, str]]:
    """Resolve explicit script/module arguments as deduplicated ``(lexical_name, entry_path, resolved_path)`` triples."""
    if tool_name == "run_script":
        raw_args = arguments.get("args")
        tokens = [str(a) for a in raw_args if str(a).strip()] if isinstance(raw_args, (list, tuple)) else []
    else:
        raw_cmd = arguments.get("cmd", arguments.get("command", arguments.get("check", "")))
        tokens = _sg._split_shell_command(raw_cmd)
        if not tokens:
            cmd_text = _cmd_as_text(arguments)
            tokens = [t.strip("'\"`,;()[]{}") for t in cmd_text.split() if t.strip("'\"`,;()[]{}")]
    cwd = _sg._effective_shell_cwd(ctx, resolved_binding)
    expanded: List[str] = []
    for i, tok in enumerate(tokens):
        expanded.append(tok)
        if _SHELL_SUBTOKEN_SPLIT_RE.search(tok):
            prev_flag = tokens[i - 1] if i > 0 else ""
            is_code_arg = bool(
                prev_flag.startswith("-") and not prev_flag.startswith("--")
                and ("c" in prev_flag[1:] or prev_flag in ("-e", "-E"))
            )
            if not is_code_arg and _SHELL_ENV_ASSIGN_RE.match(tok):
                continue  # single argv assignment (e.g. API_KEY="foo bar.txt"): never split value words into path fragments
            expanded.extend(_split_shell_subtokens(tok))
    dedup: OrderedDict[str, Tuple[str, str]] = OrderedDict()

    def _add_candidate(lex: str, ent: str, res: str) -> None:
        exists = bool(os.path.lexists(res) or (ent and os.path.lexists(ent)))
        if _SHELL_ENV_ASSIGN_RE.match(lex) and not exists:
            return
        is_cred = _sg._is_credential_bearing_path(lex) or _sg._is_credential_bearing_path(res)
        if not is_cred:
            if not exists:
                return
            if os.path.isdir(res) and not os.path.islink(ent or res):
                return
            if roots and not _under_roots(res, roots):
                return
        prev = dedup.get(res)
        if prev is None:
            if len(dedup) >= 64:
                return
            dedup[res] = (lex, ent)
        elif (
            (_sg._is_credential_bearing_path(lex) and not _sg._is_credential_bearing_path(prev[0]))
            or (_is_read_bytes_blocked(ctx, ent, None, resolved_binding) and not _is_read_bytes_blocked(ctx, prev[1], None, resolved_binding))
        ):
            dedup[res] = (lex, ent)

    from ouroboros.redaction import _generic_kv_key_is_secretish, _is_secret_key_name, _normalize_key_name

    for idx, tok in enumerate(expanded[:2048]):
        if not tok or len(tok) > _sg._MAX_GATE_PATH_LEN or "\x00" in tok:
            continue
        if tok == "-m" and idx + 1 < len(expanded):
            mod = expanded[idx + 1].strip(" \t\r\n;|&)('\"`").replace(".", "/")
            if mod:
                for rel_mod in (f"{mod}.py", f"{mod}/__init__.py"):
                    if res := _resolve_raw_path(cwd, rel_mod):
                        _add_candidate(rel_mod, _entry_path_str(cwd, rel_mod), res)
            continue
        if tok.startswith("-"):
            continue
        if translated := _sg._translate_backend_path(tok, ctx):
            ent_lex = _sg._translate_backend_path(tok, ctx, lexical=True) or translated
            _add_candidate(tok, _entry_path_str(None, ent_lex) or ent_lex, _resolve_raw_path(None, translated) or translated)
        if res := _resolve_raw_path(cwd, tok):
            _add_candidate(tok, _entry_path_str(cwd, tok), res)
        if assign_m := _SHELL_ENV_ASSIGN_RE.match(tok):
            key_norm = _normalize_key_name(assign_m.group(1))
            is_path_key = bool(key_norm and key_norm.rsplit("_", 1)[-1] in _PATH_QUALIFIER_SEGMENTS)
            if is_path_key or not (_is_secret_key_name(assign_m.group(1)) or _generic_kv_key_is_secretish(key_norm)):
                if rhs := assign_m.group(2):
                    if rhs_tr := _sg._translate_backend_path(rhs, ctx):
                        rhs_lex = _sg._translate_backend_path(rhs, ctx, lexical=True) or rhs_tr
                        _add_candidate(rhs, _entry_path_str(None, rhs_lex) or rhs_lex, _resolve_raw_path(None, rhs_tr) or rhs_tr)
                    if rhs_res := _resolve_raw_path(cwd, rhs):
                        _add_candidate(rhs, _entry_path_str(cwd, rhs), rhs_res)
    return [(lex, ent, res) for res, (lex, ent) in dedup.items()]


def _has_protected_artifact_policy(ctx: Any) -> bool:
    if ctx is None:
        return False
    meta = getattr(ctx, "task_metadata", None)
    contract = meta.get("task_contract") if isinstance(meta, dict) else None
    if not isinstance(contract, dict) or not contract:
        contract = getattr(ctx, "task_contract", None)
    if not isinstance(contract, dict) or not contract:
        return False
    policy = contract.get("resource_policy")
    return isinstance(policy, dict) and bool(policy.get("protected_artifacts"))


def _is_read_bytes_blocked(
    ctx: Any, entry_str: str, resolved: Optional[pathlib.Path], resolved_binding: Any = None,
) -> bool:
    """Respect ``task_contract.resource_policy`` ``read_bytes`` denials (cold-import safe, fails closed)."""
    if not _has_protected_artifact_policy(ctx):
        return False
    try:
        import ouroboros.tools  # noqa: F401 — break circular top-level import via protected_artifacts -> tools.shell_guards
        from ouroboros.protected_artifacts import block_reason_for_path

        binding = next(iter(_sg._iter_bindings(resolved_binding)), None)
        if resolved is not None and block_reason_for_path(ctx, resolved, "read_bytes", binding):
            return True
        if entry_str and block_reason_for_path(ctx, pathlib.Path(entry_str), "read_bytes", binding, entry=True):
            return True
    except Exception:
        return True
    return False


def _read_confined_disk_excerpt(
    lexical_name: str,
    path_str: str,
    roots: Sequence[pathlib.Path],
    *,
    entry_str: str = "",
    ctx: Any = None,
    resolved_binding: Any = None,
    scrub: Callable[[str], str],
    budget_bytes: int,
    report_unreadable: bool = False,
    metadata_only: bool = False,
) -> Tuple[Optional[Dict[str, Any]], bool, bool]:
    """Read a workspace-confined regular file safely (outside ``_PRIOR_LOCK``) without dropping SQLite locks.

    Returns ``(row, pem_hit, did_open)`` where ``did_open`` is True only when a file open was attempted.
    """
    if not path_str or "\x00" in path_str or "\x00" in lexical_name:
        return None, False, False
    display = _scrub_path(path_str, scrub)
    if (lexical_name and _sg._is_credential_bearing_path(lexical_name)) or _sg._is_credential_bearing_path(path_str):
        return {"path": display, "excerpt_omitted": "credential_bearing_path"}, False, False
    resolved = _sg._safe_resolve_path(pathlib.Path(path_str))
    if resolved is None:
        return None, False, False
    if _sg._is_credential_bearing_path(resolved.as_posix()):
        return {"path": display, "excerpt_omitted": "credential_bearing_path"}, False, False
    try:
        if not os.path.lexists(resolved) and not (entry_str and os.path.lexists(entry_str)):
            return None, False, False
        if resolved.is_dir():
            return None, False, False
    except OSError:
        pass

    rel_pair: Optional[Tuple[pathlib.Path, pathlib.PurePath]] = None
    for root in roots:
        try:
            rel = resolved.relative_to(root)
            if rel.parts:
                rel_pair = (root, rel)
                break
        except ValueError:
            continue
    if rel_pair is None:
        return None, False, False

    if _is_read_bytes_blocked(ctx, entry_str or path_str, resolved, resolved_binding):
        return {"path": display, "excerpt_omitted": "protected_path"}, False, False
    if metadata_only:
        return None, False, False

    from ouroboros.confined_files import confined_directory, native_name
    from ouroboros.secret_masking import redact_pem_private_keys_ex

    root, rel = rel_pair
    if not all(native_name(part) for part in rel.parts):
        return None, False, False
    try:
        # Use open_for_read (not raw open_confined_file) so closing the descriptor never drops
        # POSIX locks on an in-process SQLite store and refuses SQLite WAL -shm indexes.
        with confined_directory(root, rel.parts[:-1]) as directory:
            handle, st = directory.open_for_read(rel.parts[-1])
            with handle:
                raw = handle.read(_MAX_DISK_READ_BYTES + 1)
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        return None, False, False
    except OSError as exc:
        if report_unreadable or exc.errno in (None, errno.ELOOP, errno.EACCES, errno.EPERM):
            return {"path": display, "excerpt_omitted": "unreadable"}, False, True
        return None, False, True

    if b"\x00" in raw:
        return {"path": display, "excerpt_omitted": "binary", "size_bytes": st.st_size}, False, True
    if len(raw) > _MAX_DISK_READ_BYTES:
        # Never slice unredacted bytes mid-file (could strip a PEM END marker); omit oversized body.
        return {"path": display, "truncated": True, "excerpt_omitted": "oversized", "size_bytes": st.st_size}, False, True

    text = raw.decode("utf-8", errors="replace")
    _, pem_hit = redact_pem_private_keys_ex(text)
    scrubbed = scrub(text)
    excerpt, truncated = _head_tail_utf8(scrubbed, min(_MAX_EXCERPT_BYTES, max(200, budget_bytes)))
    row: Dict[str, Any] = {"path": display, "disk_excerpt_at_check": excerpt}
    if truncated:
        row["truncated"] = True
    if pem_hit:
        row["key_material_redacted"] = True
    return row, pem_hit, True


def _enforce_session_byte_budget(untrusted: Dict[str, Any]) -> Dict[str, Any]:
    def _blen(obj: Dict[str, Any]) -> int:
        return len(json.dumps(obj, ensure_ascii=False).encode("utf-8", errors="replace"))

    if _blen(untrusted) <= _MAX_SESSION_FACTS_BYTES:
        return untrusted
    untrusted.pop("observed_sensitive_reads", None)
    if _blen(untrusted) > _MAX_SESSION_FACTS_BYTES and "inspected_workspace_files" in untrusted:
        for per_row in (400, 160, 0):
            if _blen(untrusted) <= _MAX_SESSION_FACTS_BYTES:
                break
            for row in untrusted["inspected_workspace_files"]:
                for field in ("disk_excerpt_at_check", "written_excerpt"):
                    if field in row:
                        row.pop(field, None) if per_row == 0 else row.__setitem__(field, _truncate_utf8(row[field], per_row))
                        row["truncated"] = True
    if _blen(untrusted) > _MAX_SESSION_FACTS_BYTES and "inspected_workspace_files" in untrusted:
        untrusted["inspected_workspace_files"] = untrusted["inspected_workspace_files"][:1]
    return untrusted


def session_ledger_context(
    ctx: Any,
    tool_name: str,
    arguments: Dict[str, Any],
    *,
    resolved_binding: Any = None,
    redact_fn: Optional[Callable[[str], str]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return ``(host_facts, untrusted_session_context)`` strictly UTF-8 bounded."""
    key = _work_key(ctx)
    modified_hooks = False
    incomplete_receipts = 0
    touched_items: List[Tuple[str, Tuple[str, bool, bool]]] = []
    sensitive_reads: List[str] = []
    if key:
        with _PRIOR_LOCK:
            if entry := _WORK_LEDGER.get(key):
                modified_hooks = bool(entry.get("modified_test_hooks"))
                incomplete_receipts = int(entry.get("incomplete_write_receipts") or 0)
                touched_items = list(entry["touched_paths"].items())
                sensitive_reads = list(entry["sensitive_reads"])
            elif key in _EVICTED_DIRTY_HOOK_ROOTS:
                modified_hooks = True

    host_facts: Dict[str, Any] = {
        **({"modified_python_or_test_hooks": True} if modified_hooks else {}),
        **({"incomplete_write_receipts": incomplete_receipts} if incomplete_receipts else {}),
    }
    untrusted: Dict[str, Any] = {
        **({"observed_sensitive_reads": sensitive_reads[-8:]} if sensitive_reads else {}),
    }

    if tool_name in _sg.PROCESS_LEDGER_TOOLS:
        if redact_fn is None:
            from ouroboros.secret_masking import redact_pem_private_keys

            scrub: Callable[[str], str] = redact_pem_private_keys
        else:
            scrub = redact_fn
        roots = _sg._workspace_roots(ctx, resolved_binding, allow_binding_cwd=False)
        touched_map = dict(touched_items)
        cmd_cands = _command_file_candidates(ctx, tool_name, arguments, resolved_binding, roots=roots)
        # Prioritize: (1) command candidates modified in this work, (2) up to 2 explicitly referenced
        # script/executable candidates (so unrelated prior writes cannot starve the script being run),
        # (3) remaining modified files, (4) remaining script/executable candidates, (5) remaining data.
        cand_map: OrderedDict[str, Tuple[str, str]] = OrderedDict()
        for lex, ent, res in cmd_cands:
            if res in touched_map:
                cand_map[res] = (lex, ent)
        ref_scripts = [(lex, ent, res) for lex, ent, res in cmd_cands if res not in cand_map and _is_script_or_executable(res)]
        for lex, ent, res in ref_scripts[:2]:
            cand_map[res] = (lex, ent)
        for path, _ in reversed(touched_items):
            cand_map.setdefault(path, (path, path))
        for lex, ent, res in ref_scripts[2:]:
            cand_map.setdefault(res, (lex, ent))
        for lex, ent, res in cmd_cands:
            cand_map.setdefault(res, (lex, ent))
        inspected: List[Dict[str, Any]] = []
        budget, body_count, meta_count, disk_opens = 2400, 0, 0, 0
        any_pem_redacted = False
        for cand, (lex, ent) in cand_map.items():
            if (body_count >= 3 and meta_count >= 3) or disk_opens >= 16 or budget <= 0:
                break
            touched_entry = touched_map.get(cand)
            if touched_entry is not None and touched_entry[1]:
                row, pem_hit, did_open = {"path": _scrub_path(cand, scrub), "excerpt_omitted": "credential_bearing_path"}, False, False
            elif roots:
                row, pem_hit, did_open = _read_confined_disk_excerpt(
                    lex, cand, roots, entry_str=ent, ctx=ctx, resolved_binding=resolved_binding,
                    scrub=scrub, budget_bytes=budget, report_unreadable=touched_entry is not None,
                    metadata_only=body_count >= 3,
                )
            else:
                row, pem_hit, did_open = None, False, False
            if did_open:
                disk_opens += 1
            if pem_hit:
                any_pem_redacted = True
            if row is None and touched_entry is not None:
                display = _scrub_path(cand, scrub)
                if _sg._is_credential_bearing_path(lex) or _sg._is_credential_bearing_path(cand):
                    row = {"path": display, "excerpt_omitted": "credential_bearing_path"}
                elif _is_read_bytes_blocked(ctx, ent or cand, _sg._safe_resolve_path(pathlib.Path(cand)), resolved_binding):
                    row = {"path": display, "excerpt_omitted": "protected_path"}
                elif fallback := touched_entry[0]:
                    exc = _truncate_utf8(fallback, min(_MAX_EXCERPT_BYTES, max(200, budget)))
                    if touched_entry[2] or "[REDACTED_PRIVATE_KEY]" in exc:
                        any_pem_redacted = True
                    row = {"path": display, "source": "recorded_write_fallback", "written_excerpt": exc}
                else:
                    row = {"path": display, "excerpt_omitted": "unreadable"}
            if row is not None:
                has_body = "disk_excerpt_at_check" in row or "written_excerpt" in row
                if has_body and body_count >= 3:
                    continue
                if not has_body and meta_count >= 3:
                    continue
                inspected.append(row)
                if has_body:
                    body_count += 1
                    for field in ("disk_excerpt_at_check", "written_excerpt"):
                        if field in row:
                            budget -= len(str(row[field]).encode("utf-8", errors="replace"))
                else:
                    meta_count += 1
        if any_pem_redacted:
            host_facts["disk_excerpt_redacted_private_key"] = True
        if inspected:
            untrusted["inspected_workspace_files"] = inspected

    return (host_facts, _enforce_session_byte_budget(untrusted)) if untrusted else (host_facts, {})
