"""Deterministic code inventory v5 for digest/review context and read-only queries.
Persisted JSON holds local structural facts, never source buffers; no embeddings, LSP or SQLite.
Cross-file import candidates and occurrences join against current source at query time;
a cached name match is never a semantic binding.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import json
import os
import pathlib
import re
import subprocess
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List

from ouroboros import work_domain
from ouroboros.code_import_candidates import import_specs, is_import_node, literal_branches
from ouroboros.utils import atomic_write_json, utc_now_iso

CODE_INTELLIGENCE_SCHEMA_VERSION = 5

SKIP_DIRS = frozenset({
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".venv", "venv", "env", "node_modules", "dist", "build",
    ".tox", ".eggs", "python-standalone", "assets",
})
SEARCH_SKIP_GLOBS = frozenset({
    "*.pyc", "*.pyo", "*.so", "*.dylib", "*.dll", "*.exe",
    "*.bin", "*.o", "*.a", "*.tar", "*.gz", "*.zip",
    "*.png", "*.jpg", "*.jpeg", "*.gif", "*.ico", "*.webp",
    "*.woff", "*.woff2", "*.ttf", "*.eot",
    "*.min.js", "*.min.css", "*.map",
    "*.db", "*.sqlite", "*.sqlite3", *(f"*.{db}-{part}" for db in ("db", "sqlite", "sqlite3") for part in ("journal", "wal", "shm")),
    "*.lock",
})
_SKIP_DIRS = set(SKIP_DIRS)
_JS_IMPORT_RE = re.compile(r"""(?m)^\s*(?:import\s+.*?\s+from\s+|export\s+.*?\s+from\s+|import\s*\(|require\s*\()\s*['"]([^'"]+)['"]""")
_ROUTE_RE = re.compile(r"""(?i)(?:route|path)\s*[:=]\s*['"]([^'"]+)['"]|@\w+\.route\(['"]([^'"]+)['"]""")
_SENSITIVE_NAME_RE = re.compile(r"(?i)(token|secret|credential|private[_-]?key|api[_-]?key|password|passwd)")
_SENSITIVE_EXTENSIONS = {".json", ".env", ".key", ".pem", ".p12", ".pfx", ".crt", ".cer"}
_MAX_INDEX_FILE_BYTES = 2_000_000
_MAX_ENUMERATION_PATHS = 20_000
_MAX_ENUMERATION_SECONDS = 45.0
NAME_MISSES = ("name_absent", "name_not_declared")  # Read for one outline name that they cannot give: no facts, no limit.
# Bound optional imports separately from source/files; overflow requests a source parse, never a truncated answer.
_MAX_LOCAL_IMPORT_FACTS = 2000
_MAX_LOCAL_IMPORT_CHARS = 128_000


@dataclass
class SymbolFact:
    name: str
    kind: str
    line_start: int
    line_end: int
    signature: str = ""


@dataclass
class CallSiteFact:
    name: str
    line: int
    enclosing: str = ""


@dataclass
class ImportFact:
    specifier: str
    line: int
    column: int
    slot: str
    enclosing: str = ""


class _ImportFacts:
    """One bounded file-local projection; no snippets or joined target paths."""

    def __init__(self):
        self.rows: list[ImportFact] = []
        self.complete = True
        self.chars = 0

    def add(self, specifier: str, line: int, column: int, slot: str, enclosing: str):
        if not self.complete:
            return
        self.chars += len(specifier) + len(slot) + len(enclosing)
        if len(self.rows) >= _MAX_LOCAL_IMPORT_FACTS or self.chars > _MAX_LOCAL_IMPORT_CHARS:
            self.complete = False
            self.rows.clear()
            return
        self.rows.append(ImportFact(specifier, line, column, slot, enclosing))


@dataclass
class FileFact:
    path: str
    sha256: str
    size: int
    language: str
    token_estimate: int
    disposition: str = "indexed"
    syntax_error: str = ""
    symbols: List[SymbolFact] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    routes: List[str] = field(default_factory=list)
    call_sites: List[CallSiteFact] = field(default_factory=list)
    exports: List[str] = field(default_factory=list)
    import_facts: List[ImportFact] = field(default_factory=list)
    import_facts_complete: bool = False
    import_facts_method: str = ""


@dataclass
class CodeInventory:
    schema_version: int
    repo_root: str
    git_head: str
    created_at: str = field(compare=False)  # Build time is not inventory content.
    files: List[FileFact]
    coverage: Dict[str, int]
    nested_roots: List[str] = field(default_factory=list)
    enumeration_limits: List[str] = field(default_factory=list)
    name: str = ""  # The one outline name its files were read for; NAME_MISSES say nothing about another.

    def to_json(self) -> Dict[str, object]:
        """Plain JSON values; facts are flat, so copying their fields replaces a recursive ``asdict``."""
        return {**vars(self), "files": [{**vars(file), **{key: [vars(fact).copy() for fact in getattr(file, key)]
                for key in ("symbols", "call_sites", "import_facts")}} for file in self.files]}


def inventory_cache_path(repo_root: pathlib.Path, drive_root: pathlib.Path) -> pathlib.Path:
    root = work_domain.settle(repo_root)
    repo_key = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:16]
    return pathlib.Path(drive_root) / "state" / "code_intel" / repo_key / "inventory.json"


def prune_stale_code_intel_roots(
    drive_root: pathlib.Path,
    retention_days: "int | None" = None,
    *,
    now: "float | None" = None,
) -> Dict[str, Any]:
    """Age-prune workspace roots whose inventory went stale (CPL4-C14).

    The root-dir key is a one-way path hash, so liveness cannot be probed — the ``inventory.json``
    mtime, its last rewrite, is the signal. Pure derived cache: a pruned root costs one full re-index,
    never data. Fail-soft per entry; a root whose inventory is missing ages by the directory's own mtime.
    """
    import shutil

    from ouroboros.retention import age_cutoff, get_gc_retention_days, keep_until

    retention_days = get_gc_retention_days() if retention_days is None else retention_days
    cutoff = age_cutoff(retention_days, now)
    report: Dict[str, Any] = {"removed": [], "kept": 0, "errors": []}
    cache_root = pathlib.Path(drive_root) / "state" / "code_intel"
    try:
        entries = sorted(p for p in cache_root.iterdir() if p.is_dir())
    except OSError:
        return report
    for entry in entries:
        probe = entry / "inventory.json"
        try:
            mtime = (probe if probe.exists() else entry).stat().st_mtime
        except OSError:
            report["kept"] += 1
            continue
        if mtime >= cutoff:
            keep_until(report, mtime, retention_days)
            report["kept"] += 1
            continue
        try:
            shutil.rmtree(entry)
            report["removed"].append(entry.name)
        except OSError:
            report["errors"].append({"entry": entry.name, "error": "remove_failed"})
    return report


def _symbol_from_json(raw: Any) -> SymbolFact:
    data = raw if isinstance(raw, dict) else {}
    return SymbolFact(
        name=str(data.get("name") or ""),
        kind=str(data.get("kind") or ""),
        line_start=int(data.get("line_start") or 0),
        line_end=int(data.get("line_end") or data.get("line_start") or 0),
        signature=str(data.get("signature") or ""),
    )


def _call_from_json(raw: Any) -> CallSiteFact:
    data = raw if isinstance(raw, dict) else {}
    return CallSiteFact(
        name=str(data.get("name") or ""),
        line=int(data.get("line") or 0),
        enclosing=str(data.get("enclosing") or ""),
    )


def _file_from_json(raw: Any) -> FileFact | None:
    if not isinstance(raw, dict):
        return None
    required = ("path", "sha256", "size", "language", "token_estimate",
                "import_facts", "import_facts_complete", "import_facts_method")
    if any(key not in raw for key in required):
        return None
    try:
        return FileFact(
            path=str(raw.get("path") or ""),
            sha256=str(raw.get("sha256") or ""),
            size=int(raw.get("size") or 0),
            language=str(raw.get("language") or ""),
            token_estimate=int(raw.get("token_estimate") or 0),
            disposition=str(raw.get("disposition") or "indexed"),
            syntax_error=str(raw.get("syntax_error") or ""),
            symbols=[item for item in (_symbol_from_json(s) for s in raw.get("symbols") or []) if item.name],
            imports=sorted({str(item) for item in (raw.get("imports") or []) if str(item)}),
            routes=sorted({str(item) for item in (raw.get("routes") or []) if str(item)}),
            call_sites=[item for item in (_call_from_json(s) for s in raw.get("call_sites") or []) if item.name],
            exports=sorted({str(item) for item in (raw.get("exports") or []) if str(item)}),
            import_facts=[ImportFact(**item) for item in raw.get("import_facts", [])],
            import_facts_complete=raw.get("import_facts_complete") is True,
            import_facts_method=str(raw.get("import_facts_method") or ""),
        )
    except Exception:
        return None


def load_cached_inventory(repo_root: pathlib.Path, drive_root: pathlib.Path) -> CodeInventory | None:
    """Load current local facts; old caches may contain stale cross-file joins."""
    path = inventory_cache_path(repo_root, drive_root)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(raw, dict) or raw.get("schema_version") != CODE_INTELLIGENCE_SCHEMA_VERSION:
        return None
    files = [_file_from_json(item) for item in raw.get("files") or []]
    if any(fact is None for fact in files):
        return None
    return CodeInventory(
        schema_version=CODE_INTELLIGENCE_SCHEMA_VERSION,
        repo_root=str(raw.get("repo_root") or work_domain.settle(repo_root)),
        git_head=str(raw.get("git_head") or ""), created_at=str(raw.get("created_at") or ""),
        files=files, coverage=dict(Counter(file.disposition for file in files)),
        nested_roots=list(raw.get("nested_roots") or []),
        enumeration_limits=list(raw.get("enumeration_limits") or []),
    )


def _git_head(repo_root: pathlib.Path) -> str:
    try:
        proc = work_domain.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except work_domain.WorkDomainUnsettled:
        raise
    except Exception:
        return ""


def _enumerate_files(
    repo_root: pathlib.Path,
    *,
    scope: str = "",
    path_allowed: Callable[[pathlib.Path], bool] | None = None,
) -> tuple[List[pathlib.Path], List[str], List[str]]:
    """Enumerate Git-visible files, expanding embedded repositories on demand.

    Nested roots supply their own ignores, with visibility checked before entry and no directory-link traversal.
    Filesystem fallback discloses its missing ignores and a folder it cannot list. Bounds count visited entries/time,
    not matches; scope selects the initial root so unrelated entries spend no budget.
    """
    root = work_domain.settle(repo_root)
    selected = root / pathlib.PurePosixPath(str(scope or "").replace("\\", "/"))
    try:
        selected_parts = selected.relative_to(root).parts
    except ValueError:
        raise ValueError("scope must stay within the inventory root") from None
    if ".." in selected_parts:
        raise ValueError("scope must stay within the inventory root")
    paths: set[pathlib.Path] = set()
    nested: set[str] = set()
    limits: set[str] = set()
    pending: list[tuple[pathlib.Path, str]] = []
    seen: set[pathlib.Path] = set()
    visited = 0
    deadline = time.monotonic() + _MAX_ENUMERATION_SECONDS

    def budget() -> bool:
        if visited >= _MAX_ENUMERATION_PATHS:
            limits.add(f"enumeration_entry_limit:{_MAX_ENUMERATION_PATHS}")
            return False
        if time.monotonic() >= deadline:
            limits.add(f"enumeration_time_limit:{_MAX_ENUMERATION_SECONDS:g}s")
            return False
        return True

    def permitted(path: pathlib.Path) -> bool:
        try:
            rel = path.relative_to(root)
        except ValueError:
            return False
        if ".." in rel.parts or any(part in _SKIP_DIRS for part in rel.parts):
            return False
        return path_allowed is None or path_allowed(path)

    def visible(path: pathlib.Path) -> bool:
        nonlocal visited
        visited += 1
        allowed = permitted(path)
        if not allowed:
            limits.add("enumeration_entries_not_admitted")  # one anonymous fact: this view skipped an entry it visited
        return allowed

    def add(path: pathlib.Path) -> None:
        if not visible(path):
            return
        if (work_domain.kind(path) == "link"):
            # File symlinks are classified by _file_fact before any source read.
            # In particular, no traversal may escape through a directory link.
            if work_domain.is_dir(path):
                limits.add("directory_symlinks_not_followed")
            else:
                paths.add(path)
        elif work_domain.is_dir(path):
            pending.append((path, ""))
        else:
            paths.add(path)

    if selected != root:
        if not permitted(selected):
            return [], [], ["enumeration_entries_not_admitted"]  # a refused scope is not an empty one
        # Check each directory before inspecting its Git marker. A scoped walk
        # inside a nested repo still reports that repo, even without visiting
        # the ancestor in its listing. Never enter through a directory symlink.
        directory = root
        for part in selected_parts:
            directory /= part
            if not permitted(directory):
                return [], [], ["enumeration_entries_not_admitted"]
            if (work_domain.kind(directory) == "link") and (directory != selected or work_domain.is_dir(directory)):
                return [], [], ["directory_symlinks_not_followed"]
            if work_domain.is_dir(directory) and work_domain.exists(directory / ".git"):
                nested.add(directory.relative_to(root).as_posix())
    if work_domain.is_dir(selected):
        pending.append((selected, ""))
    elif work_domain.is_file(selected) or work_domain.kind(selected) == "link":
        pending.append((selected.parent, selected.name))
    else:
        return [], sorted(nested), []

    while pending and budget():
        directory, filename = pending.pop()
        if directory in seen:
            continue
        seen.add(directory)
        if directory != root and work_domain.exists(directory / ".git"):
            nested.add(directory.relative_to(root).as_posix())
        try:
            command = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
            if filename:
                command.extend(["--", ":(literal)" + filename])
            proc = work_domain.run(
                command,
                cwd=str(directory), capture_output=True,
                timeout=max(0.01, min(10.0, deadline - time.monotonic())),
            )
        except work_domain.WorkDomainUnsettled:
            raise
        except (OSError, subprocess.TimeoutExpired):
            proc = None
        if proc is not None and proc.returncode == 0:
            for part in sorted(set(proc.stdout.split(b"\0"))):
                if not part:
                    continue
                if not budget():
                    break
                add(directory / os.fsdecode(part.rstrip(b"/")))
            continue
        limits.add("filesystem_fallback_without_git_ignores")
        if filename:
            add(directory / filename)
            continue
        # os.walk does not follow directory symlinks. Prune before descending,
        # including caller-invisible roots and nested repos with their own rules.
        walk = work_domain.walk if work_domain.is_work(directory) else os.walk
        for dirpath, dirnames, filenames in walk(directory, onerror=lambda _e: limits.add("directory_read_error")):
            if not budget():
                break
            current = pathlib.Path(dirpath)
            descend = []
            for name in sorted(dirnames):
                if not budget():
                    break
                child = current / name
                if not visible(child):
                    continue
                if work_domain.kind(child) == "link":
                    limits.add("directory_symlinks_not_followed")
                elif work_domain.exists(child / ".git"):
                    pending.append((child, ""))
                else:
                    descend.append(name)
            dirnames[:] = descend
            for name in sorted(filenames):
                if not budget():
                    break
                add(current / name)
    return sorted(paths), sorted(nested), sorted(limits)


def _language(path: pathlib.Path) -> str:
    suffix = path.suffix.lower()
    return {
        ".py": "python",
        ".js": "javascript",
        ".jsx": "javascript",
        ".mjs": "javascript",
        ".cjs": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".mts": "typescript",
        ".cts": "typescript",
        ".go": "go",
        ".md": "markdown",
        ".json": "json",
        ".toml": "toml",
        ".yaml": "yaml",
        ".yml": "yaml",
    }.get(suffix, suffix.lstrip(".") or "text")


def _signature(node: ast.AST) -> str:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = [arg.arg for arg in node.args.args]
        return f"{node.name}({', '.join(args)})"
    if isinstance(node, ast.ClassDef):
        return f"class {node.name}"
    return ""


def _resolve_relative_import(rel_path: pathlib.PurePosixPath, module: str, level: int) -> str:
    if level <= 0:
        return module
    package_parts = list(rel_path.parent.parts)
    keep = max(0, len(package_parts) - level + 1)
    parts = package_parts[:keep]
    if module:
        parts.extend(str(module).split("."))
    return ".".join(part for part in parts if part)


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _python_facts(text: str, rel_path: pathlib.PurePosixPath, *,
                  import_facts: _ImportFacts | None = None) -> tuple[List[SymbolFact], List[str], str, List[CallSiteFact]]:
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return [], [], f"{exc.msg} at line {exc.lineno}", []
    symbols: List[SymbolFact] = []
    imports: List[str] = []
    calls: List[CallSiteFact] = []
    stack: list[tuple[ast.AST, tuple[str, ...]]] = [(tree, ())]
    while stack:
        node, enclosing = stack.pop()
        child_enclosing = enclosing
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.append(SymbolFact(
                name=node.name,
                kind="class" if isinstance(node, ast.ClassDef) else ("async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"),
                line_start=int(getattr(node, "lineno", 0) or 0),
                line_end=int(getattr(node, "end_lineno", getattr(node, "lineno", 0)) or 0),
                signature=_signature(node),
            ))
            child_enclosing = (*enclosing, node.name)
        elif isinstance(node, ast.Assign):
            if all(isinstance(target, ast.Name) and target.id.isupper() for target in node.targets):
                for target in node.targets:
                    symbols.append(SymbolFact(target.id, "constant", int(getattr(node, "lineno", 0) or 0), int(getattr(node, "lineno", 0) or 0)))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id.isupper():
            symbols.append(SymbolFact(node.target.id, "constant", int(getattr(node, "lineno", 0) or 0), int(getattr(node, "lineno", 0) or 0)))
        elif isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level and not node.module:
                imports.extend(
                    _resolve_relative_import(rel_path, alias.name, int(node.level or 0))
                    for alias in node.names
                    if alias.name and alias.name != "*"
                )
            elif node.module or node.level:
                imports.append(_resolve_relative_import(rel_path, node.module or "", int(node.level or 0)))
        elif isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name:
                calls.append(CallSiteFact(name, int(getattr(node, "lineno", 0) or 0), enclosing[-1] if enclosing else ""))
        if import_facts is not None and isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Import):
                specs = {alias.name for alias in node.names}
            else:
                base = "." * node.level + (node.module or "")
                specs = {base} if base else set()
                specs.update(base + ("" if base.endswith(".") else ".") + alias.name
                             for alias in node.names if base and alias.name != "*")
            for spec in sorted(specs):
                import_facts.add(spec, node.lineno, node.col_offset + 1,
                                 "ast." + type(node).__name__, " / ".join(enclosing[-2:]))
        stack.extend((child, child_enclosing) for child in reversed(list(ast.iter_child_nodes(node))))
    symbols = sorted(symbols, key=lambda item: (item.line_start, item.name))
    calls = sorted(calls, key=lambda item: (item.line, item.enclosing, item.name))
    return symbols, sorted(set(imports)), "", calls


def extract_js_imports(text: str) -> list[str]:
    """Return deterministic JS/TS import specifiers from source text."""
    return sorted(set(_JS_IMPORT_RE.findall(text)))


def extract_routes(text: str) -> list[str]:
    """Return deterministic route/path-like literals from source text."""
    return sorted({match[0] or match[1] for match in _ROUTE_RE.findall(text) if match[0] or match[1]})


# --- Generic polyglot structural extraction (tree-sitter) ----------------------
# ONE META path for every language without a bespoke extractor (Go/Rust/Java/Ruby/
# C/C++/C#/PHP/Kotlin/Swift/Scala/Lua/Bash + JS/TS) — no per-language regex. The
# Python path stays on the stdlib `ast` (the canonical, richer Python parser:
# signatures, relative-import resolution, constant/async kinds). When the grammar
# or the tree-sitter library is unavailable the caller surfaces a VISIBLE
# `structural_unavailable:<lang>` disposition — never a silent regex/AST guess.
_TS_LANGUAGES = {
    # _language() output -> tree-sitter-language-pack grammar name
    "go": "go", "rs": "rust", "rust": "rust", "java": "java", "rb": "ruby",
    "ruby": "ruby", "c": "c", "h": "c", "cpp": "cpp", "cc": "cpp", "cxx": "cpp",
    "hpp": "cpp", "cs": "csharp", "php": "php", "kt": "kotlin", "kts": "kotlin",
    "swift": "swift", "scala": "scala", "lua": "lua", "sh": "bash", "bash": "bash",
    "javascript": "javascript", "typescript": "typescript",
}
_TS_DEF_KINDS = {
    "function_declaration": "function", "function_item": "function", "function_definition": "function",
    "method_declaration": "method", "method_definition": "method", "method_spec": "method",
    "constructor_declaration": "constructor", "singleton_method": "method",
    "class_declaration": "class", "class_definition": "class",
    "struct_item": "struct", "struct_specifier": "struct", "union_specifier": "union",
    "interface_declaration": "interface", "enum_declaration": "enum", "enum_item": "enum",
    "trait_item": "trait", "impl_item": "impl", "protocol_declaration": "protocol",
    "type_declaration": "type", "type_alias_declaration": "type", "type_spec": "type",
    "module": "module", "namespace_declaration": "namespace", "object_declaration": "object",
    "const_item": "constant", "macro_definition": "macro",
}
_TS_NAME_TYPES = ("identifier", "type_identifier", "field_identifier", "property_identifier",
                  "constant", "scoped_identifier", "name", "word")
_TS_CALL_TYPES = {"call", "call_expression", "method_invocation", "function_call_expression",
                  "invocation_expression", "macro_invocation"}
_TS_IMPORT_TYPES = {"import_declaration", "import_spec", "import_statement", "use_declaration",
                    "using_directive", "preproc_include", "package_clause"}


@functools.lru_cache(maxsize=32)
def _ts_parser(grammar: str):
    """Cached tree-sitter parser for a grammar; None when the lib/grammar is absent."""
    try:
        from tree_sitter_language_pack import get_parser
        return get_parser(grammar)  # type: ignore[arg-type]
    except Exception:
        return None


def _ts_node_name(node: Any) -> str:
    named = node.child_by_field_name("name")
    if named is not None and named.text:
        return named.text.decode("utf-8", "replace")
    for child in node.children:
        if child.type in _TS_NAME_TYPES and child.text:
            return child.text.decode("utf-8", "replace")
    return ""


def _ts_callee_leaf(node: Any) -> Any:
    """Terminal identifier of a syntactic callee, never its receiver. Past member/name fields only a sole unlabelled
    operand (parentheses, `x!`) or a final name after labelled qualifiers (PHP ``\\A\\foo``) continues; ``getters[key]`` names none."""
    target = next((t for t in map(node.child_by_field_name, ("function", "name", "method")) if t is not None), None)
    while target is not None:
        if target.child_count == 0:
            return target if target.type in _TS_NAME_TYPES else None
        child = next((c for c in map(target.child_by_field_name, ("attribute", "property", "field", "name", "function")) if c is not None), None)
        if child is None:  # type arguments are no operand, so C# Target<int>() still names Target
            ops = [(target.field_name_for_child(i), c) for i, c in enumerate(target.children) if c.is_named and c.type != "type_argument_list"]
            if ops and ops[-1][0] is None and None not in [label for label, _ in ops[:-1]] and (len(ops) == 1 or ops[-1][1].type in _TS_NAME_TYPES):
                child = ops[-1][1]
        target = child
    return None


def _treesitter_facts(text: str, lang: str, *, raw: bytes | None = None,
                      import_facts: _ImportFacts | None = None, name: str = ""):
    """Structural facts via tree-sitter, also used for partial Python imports: (symbols, imports, syntax_error,
    calls), or None without a parser. With ``name`` only the branches holding it are walked: the symbols of
    that name are all there, the other facts are not."""
    grammar = "python" if lang == "python" else _TS_LANGUAGES.get(lang)
    parser = _ts_parser(grammar) if grammar else None
    if parser is None:
        return None
    raw = raw if raw is not None else text.encode("utf-8", "replace")
    try:
        tree = parser.parse(raw)
    except Exception:
        return None
    branches = literal_branches(raw, name)
    symbols: List[SymbolFact] = []
    calls: List[CallSiteFact] = []
    imports: List[str] = []
    root = tree.root_node
    # Iterative DFS carrying the enclosing definition name (for call attribution).
    stack: list[tuple[Any, str, tuple[str, ...]]] = [(root, "", ())]
    while stack:
        node, enclosing, ancestors = stack.pop()
        child_enclosing = enclosing
        child_ancestors = ancestors
        ntype = node.type
        if import_facts is not None and is_import_node(node, lang):
            for spec in import_specs(node, lang):
                import_facts.add(spec, node.start_point[0] + 1, node.start_point[1] + 1,
                                 ntype, " / ".join(ancestors[-2:]))
        if ntype in _TS_DEF_KINDS:
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                child_ancestors = (*ancestors, name_node.text.decode("utf-8", "replace"))
        declaration_kind = _TS_DEF_KINDS.get(ntype)
        if ntype == "variable_declarator" and node.parent is not None:
            parent = node.parent
            name_node = node.child_by_field_name("name")
            if (parent.type in {"lexical_declaration", "variable_declaration"}
                    and name_node is not None and name_node.type == "identifier"):
                declaration_kind = "constant" if any(c.type == "const" for c in parent.children) else "variable"
        if declaration_kind:
            name = _ts_node_name(node)
            if name:
                sig = (node.text.decode("utf-8", "replace").splitlines() or [""])[0].strip()[:200] if node.text else ""
                symbols.append(SymbolFact(name, declaration_kind, node.start_point[0] + 1, node.end_point[0] + 1, sig))
                child_enclosing = name
        elif ntype in _TS_CALL_TYPES:
            callee = _ts_callee_leaf(node)
            if callee is not None and callee.text:
                calls.append(CallSiteFact(callee.text.decode("utf-8", "replace"), node.start_point[0] + 1, enclosing))
        elif ntype in _TS_IMPORT_TYPES and node.text:
            spec = (node.text.decode("utf-8", "replace").splitlines() or [""])[0].strip()[:200]
            if spec:
                imports.append(spec)
        stack.extend((child, child_enclosing, child_ancestors) for child in branches(node))
    syntax_error = "syntax error" if root.has_error else ""
    symbols.sort(key=lambda s: (s.line_start, s.name))
    calls.sort(key=lambda c: (c.line, c.enclosing, c.name))
    return symbols, sorted(set(imports)), syntax_error, calls


def _path_fact(repo_root: pathlib.Path, path: pathlib.Path) -> FileFact:
    """Admission known before any source read (containment, name, size); ``not_parsed`` when admitted."""
    try:
        rel = path.relative_to(repo_root).as_posix()
    except ValueError:
        try:
            rel = work_domain.settle(path).relative_to(repo_root).as_posix()
        except ValueError:
            return FileFact(str(path), "", 0, _language(path), 0, disposition="path_escape")
    try:
        if not (target := work_domain.settle(path)).is_relative_to(repo_root):  # an escape, or an unsettled root
            target.relative_to(work_domain.settle(repo_root))
    except (OSError, ValueError):
        return FileFact(rel, "", 0, _language(path), 0, disposition="path_escape")
    if _is_sensitive_inventory_path(rel):
        return FileFact(rel, "", 0, _language(path), 0, disposition="sensitive")
    try:
        stat_size = (work_domain.lstat(path) if work_domain.is_work(path) else path.stat()).st_size
    except OSError as exc:
        return FileFact(rel, "", 0, _language(path), 0, disposition=f"read_error:{exc}")
    disposition = "oversized" if stat_size > _MAX_INDEX_FILE_BYTES else "not_parsed"
    return FileFact(rel, "", stat_size, _language(path), 0, disposition=disposition)


def _file_fact(repo_root: pathlib.Path, path: pathlib.Path, *,
               raw: bytes | None = None, digest: str = "", name: str = "") -> FileFact:
    admitted = _path_fact(repo_root, path)
    if admitted.disposition != "not_parsed":
        return admitted
    rel = admitted.path
    if raw is None:
        try:
            raw = work_domain.read_bytes(path, limit=_MAX_INDEX_FILE_BYTES + 1)
        except work_domain.WorkDomainUnsettled:
            raise
        except OSError as exc:
            return FileFact(rel, "", 0, admitted.language, 0, disposition=f"read_error:{exc}")
    if len(raw) > _MAX_INDEX_FILE_BYTES:
        return FileFact(rel, "", len(raw), admitted.language, 0, disposition="oversized")
    digest = digest or hashlib.sha256(raw).hexdigest()
    token_est = max(1, len(raw) // 4)
    if b"\0" in raw[:4096]:
        return FileFact(rel, digest, len(raw), admitted.language, token_est, disposition="binary")
    text = raw.decode("utf-8", errors="replace")
    local_imports = _ImportFacts()
    if admitted.language == "python":
        symbols, imports, syntax_error, calls = _python_facts(text, pathlib.PurePosixPath(rel), import_facts=local_imports)
        import_method = "python ast"
        if syntax_error or text.encode("utf-8") != raw:
            # Preserve partial-tree import syntax in invalid Python as well.
            local_imports = _ImportFacts()
            parsed = _treesitter_facts(text, admitted.language, raw=raw, import_facts=local_imports)
            local_imports.complete &= parsed is not None
            import_method = "tree-sitter/python" if parsed is not None else ""
        return FileFact(
            rel, digest, len(raw), admitted.language, token_est,
            syntax_error=syntax_error,
            symbols=symbols,
            imports=imports,
            call_sites=calls,
            import_facts=local_imports.rows,
            import_facts_complete=local_imports.complete,
            import_facts_method=import_method,
        )
    if admitted.language in _TS_LANGUAGES:
        ts = _treesitter_facts(text, admitted.language, raw=raw, import_facts=local_imports, name=name)
        if ts is not None:
            symbols, ts_imports, syntax_error, calls = ts
            # JS/TS keep their dedicated import + route extraction (route detection
            # is framework-shaped, not a tags concern); symbols/calls now come from
            # tree-sitter instead of the old per-line regex.
            if admitted.language in {"javascript", "typescript"}:
                imports = extract_js_imports(text)
                routes = extract_routes(text)[:50]
            else:
                imports = ts_imports
                routes = []
            return FileFact(
                rel, digest, len(raw), admitted.language, token_est,
                syntax_error=syntax_error, symbols=symbols, imports=imports,
                routes=routes, call_sites=calls,
                import_facts=local_imports.rows,
                import_facts_complete=local_imports.complete and not name,
                import_facts_method=f"tree-sitter/{_TS_LANGUAGES[admitted.language]}",
            )
    # A known code language without grammar/tree-sitter, or an unknown suffix: no outline parser
    # ran, so surface a VISIBLE structural-unavailable disposition, never an indexed empty
    # outline or a silent guess. The text still participates in occurrence evidence.
    return FileFact(rel, digest, len(raw), admitted.language, token_est, disposition=f"structural_unavailable:{admitted.language}")


def _name_miss(name: str, raw: bytes, language: str) -> str:
    """The ``NAME_MISSES`` disposition of bytes due an outline parse that cannot give symbol ``name``, else "".
    Tree-sitter names are their slices. Python AST names, NFKC identifiers between ASCII delimiters, stay whole
    in the text's NFKC, where all but constants follow ``def`` or ``class``. Other files keep their parse."""
    if b"\0" in raw[:4096] or (language != "python" and language not in _TS_LANGUAGES):
        return ""
    text = raw.decode("utf-8", "replace")
    if text.encode("utf-8") != raw:
        return ""
    spelled = unicodedata.normalize("NFKC", text) if language == "python" else text
    if name not in text and name not in spelled:
        return "name_not_declared" if b"\0" in raw else "name_absent"  # A late NUL is for an occurrence scan to report.
    lead = r"(?<!\w)" if name.isupper() else r"(?:def|class)\W+"
    return "" if language != "python" or re.search(lead + re.escape(name) + r"(?!\w)", spelled) else "name_not_declared"


def _is_sensitive_inventory_path(rel_path: str) -> bool:
    rel = str(rel_path or "").replace("\\", "/")
    name = pathlib.PurePosixPath(rel).name
    lower = name.lower()
    if lower == ".env" or lower.startswith(".env."):
        return True
    suffix = pathlib.PurePosixPath(rel).suffix.lower()
    return suffix in _SENSITIVE_EXTENSIONS and bool(_SENSITIVE_NAME_RE.search(name))


def _is_excluded_inventory_path(path: pathlib.Path, excluded_paths: list[pathlib.Path]) -> bool:
    try:
        resolved = work_domain.settle(path) if excluded_paths else path
    except Exception:
        return False
    return any(resolved.is_relative_to(excluded) for excluded in excluded_paths)


def build_code_inventory(
    repo_root: pathlib.Path,
    *,
    scope: str = "",
    drive_root: pathlib.Path | None = None,
    persist: bool = True,
    exclude_paths: Iterable[pathlib.Path] | None = None,
    path_allowed: Callable[[pathlib.Path], bool] | None = None,
    parse: bool = True,
    name: str = "",
) -> CodeInventory:
    """Current inventory facts; ``parse=False`` lists admitted paths only, never cached. ``name`` parses only
    files whose current bytes can give that outline name (``_name_miss`` marks the others), likewise uncached."""
    root = work_domain.settle(repo_root)
    deadline = time.monotonic() + _MAX_ENUMERATION_SECONDS
    excluded_paths = [work_domain.settle(pathlib.Path(path).expanduser()) for path in (exclude_paths or [])]
    narrow = filtered = bool(name or pathlib.PurePosixPath(str(scope or "").replace("\\", "/")).parts)

    def visible(path: pathlib.Path) -> bool:
        nonlocal filtered
        allowed = not _is_excluded_inventory_path(path, excluded_paths) and (path_allowed is None or path_allowed(path))
        filtered |= not allowed
        return allowed

    paths, nested_roots, enumeration_limits = _enumerate_files(root, scope=scope, path_allowed=visible)
    mapped = drive_root is not None and parse
    cached = load_cached_inventory(root, drive_root) if mapped and not narrow else None
    cached_by_path = {file.path: file for file in (cached.files if cached else [])}
    # A narrow view outlines anew until that could have paid for loading the map: 32 of its bytes for each byte outlined.
    spare, store = 0, inventory_cache_path(root, drive_root) if mapped and narrow else None
    with contextlib.suppress(OSError):  # the map is optional: collected or unreadable by now, it is no map
        spare = store.stat().st_size if store else 0
    cut = any("limit" in note for note in enumeration_limits)
    walked = {path.relative_to(root).as_posix() for path in paths}
    files = []
    for path in paths:
        if time.monotonic() >= deadline:
            enumeration_limits.append(f"inventory_time_limit:{_MAX_ENUMERATION_SECONDS:g}s")
            break
        if not work_domain.is_file(path) and not (work_domain.kind(path) == "link"):
            continue
        admitted = _path_fact(root, path)
        if not parse or admitted.disposition != "not_parsed":
            files.append(admitted)
            continue
        raw, digest = None, ""  # this pass's bytes and hash feed the parser, which checks containment again before facts
        try:
            raw = work_domain.read_bytes(path, limit=_MAX_INDEX_FILE_BYTES + 1)
        except work_domain.WorkDomainUnsettled:
            raise
        except OSError:  # the parser reads once more: this view admits the path again first, or omits it as the walk does
            if not visible(path):
                enumeration_limits.append("enumeration_entries_not_admitted")
                continue
        outlined = admitted.language == "python" or admitted.language in _TS_LANGUAGES
        if raw is not None and len(raw) <= _MAX_INDEX_FILE_BYTES:
            if name and (miss := _name_miss(name, raw, admitted.language)):
                files.append(replace(admitted, disposition=miss))
                continue
            digest = hashlib.sha256(raw).hexdigest()
            if outlined and spare > 0 and (spare := spare - 32 * len(raw)) <= 0:
                cached_by_path = {file.path: file for file in getattr(load_cached_inventory(root, drive_root), "files", ())}
        known = cached_by_path.get(admitted.path)
        if not (known is not None and digest and known.sha256 == digest and known.language == admitted.language
                and (known.disposition == "indexed") == outlined):
            known = _file_fact(root, path, raw=raw, digest=digest, name=name)
        files.append(known)
    inventory = CodeInventory(
        schema_version=CODE_INTELLIGENCE_SCHEMA_VERSION, repo_root=str(root), git_head=_git_head(root),
        created_at=utc_now_iso(), files=files, coverage=dict(Counter(file.disposition for file in files)),
        nested_roots=nested_roots, enumeration_limits=enumeration_limits, name=name,
    )
    stored, seen = inventory, {file.path for file in files}
    if cached is not None and any("limit" in note for note in enumeration_limits):
        # Facts of unvisited files stay in the map only: each reuse rechecks path and hash, a complete rewrite drops deletions.
        tail = [f for f in cached.files if f.path not in seen and (cut or f.path in walked)]
        kept = sorted([*files, *tail], key=lambda f: f.path)
        stored = replace(inventory, files=kept, coverage=dict(Counter(f.disposition for f in kept)))
    # An older map is slower, never wrong, and rewriting it costs more than outlining 1% of the source again: it stays
    # until that share of the outlined bytes is new or gone. When it or this pass was cut by time, any new outline is
    # stored at once, or later passes would spend their time on it again. A caller-scoped view must not replace it.
    short = any("inventory_time_limit" in note for some in (cached or stored, stored) for note in some.enumeration_limits)
    old, new, both = (sum(file.size for file in some if file.disposition == "indexed") for some in (
        cached_by_path.values(), stored.files, [file for file in stored.files if file is cached_by_path.get(file.path)]))
    worn = short and new > both or (max(old, new) - both) * 100 >= max(old, new)
    if persist and mapped and not filtered and worn and stored != cached:
        atomic_write_json(inventory_cache_path(root, pathlib.Path(drive_root)), stored.to_json(), trailing_newline=True)
        from ouroboros.maintenance_retirement import artifact_changed
        artifact_changed(drive_root)
    return inventory


def _in_scope(path: str, scope: str) -> bool:
    scope = str(scope or "").strip().replace("\\", "/").rstrip("/")
    if scope.startswith("./"):
        scope = scope[2:]
    return scope in {"", "."} or path == scope or path.startswith(scope + "/")


def render_digest_entry(file: FileFact) -> str:
    """Render one bounded overview entry, including unavailable-file status."""
    parts = [f"== {file.path} ({file.size} bytes, {file.language}) =="]
    if file.disposition != "indexed":
        parts.append(f"  Status: {file.disposition}")
    if file.syntax_error:
        parts.append(f"  Syntax: {file.syntax_error}")
    for label, items, limit in (
        ("Symbols", [symbol.name for symbol in file.symbols], 20),
        ("Imports", file.imports, 12),
        ("Routes", file.routes, 12),
        ("Calls", [call.name for call in file.call_sites], 12),
    ):
        if items:
            value = ", ".join(items[:limit])
            if len(items) > limit:
                value += f", ... ({len(items)} total)"
            parts.append(f"  {label}: {value}")
    return "\n".join(parts)


def digest_rollups(inventory: CodeInventory, scope: str = "") -> Dict[str, Any]:
    """Scope totals independent of the selected page; no completeness claim."""
    files = [file for file in inventory.files if _in_scope(file.path, scope)]
    languages: Dict[str, int] = {}
    dispositions: Dict[str, int] = {}
    for file in files:
        languages[file.language] = languages.get(file.language, 0) + 1
        dispositions[file.disposition] = dispositions.get(file.disposition, 0) + 1
    indexed = [file for file in files if file.disposition == "indexed"]
    return {
        "files": len(files), "indexed": len(indexed),
        "symbols": sum(len(file.symbols) for file in indexed),
        "line_est": sum(max(1, file.token_estimate // 20) for file in indexed),
        "languages": dict(sorted(languages.items())),
        "dispositions": dict(sorted(dispositions.items())),
    }


def render_codebase_digest(inventory: CodeInventory) -> str:
    """Compatibility whole-inventory renderer; query_code pages entries itself."""
    totals = digest_rollups(inventory)
    return (
        f"Codebase Digest ({totals['files']} files, ~{totals['line_est']} line-est, "
        f"{totals['symbols']} symbols, head={inventory.git_head[:12] or 'unknown'})\n"
        + "\n\n".join(render_digest_entry(file) for file in inventory.files)
    )


def symbol_definitions(inventory: CodeInventory, name: str = "", *, path: str = "", kind: str = "any") -> list[tuple[FileFact, SymbolFact]]:
    matches: list[tuple[FileFact, SymbolFact]] = []
    for file in inventory.files:
        if file.disposition != "indexed":
            continue
        if not _in_scope(file.path, path):
            continue
        for symbol in file.symbols:
            if name and symbol.name != name:
                continue
            if kind and kind != "any" and symbol.kind != kind:
                continue
            matches.append((file, symbol))
    return sorted(matches, key=lambda item: (item[0].path, item[1].line_start, item[1].name))


def relevant_files(inventory: CodeInventory, query: str, *, path: str = "", limit: int | None = 40) -> list[tuple[FileFact, float, str]]:
    tokens = {
        token.casefold()
        for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", str(query or ""))
    }
    scored: list[tuple[FileFact, float, str]] = []
    for file in inventory.files:
        if not _in_scope(file.path, path):
            continue
        if file.disposition != "indexed" and not file.disposition.startswith("structural_unavailable:"):
            continue
        reasons: list[str] = []
        score = 0.0
        path_text = file.path.casefold()
        path_hits = sorted(token for token in tokens if token in path_text)
        if path_hits:
            score += 2.0 * len(path_hits)
            reasons.append("path:" + ",".join(path_hits[:3]))
        symbol_hits = sorted({sym.name for sym in file.symbols if sym.name.casefold() in tokens})
        if symbol_hits:
            score += 5.0 * len(symbol_hits)
            reasons.append("symbols:" + ",".join(symbol_hits[:3]))
        import_hits = sorted({imp for imp in file.imports if any(token in imp.casefold() for token in tokens)})
        if import_hits:
            score += 1.5 * len(import_hits)
            reasons.append("imports")
        route_hits = sorted({route for route in file.routes if any(token in route.casefold() for token in tokens)})
        if route_hits:
            score += 3.0 * len(route_hits)
            reasons.append("routes")
        if file.path.startswith("tests/") and path_hits:
            score += 1.0
            reasons.append("test")
        if score > 0:
            scored.append((file, score, "; ".join(reasons)))
    scored.sort(key=lambda item: (-item[1], item[0].path))
    return scored if limit is None else scored[: max(1, int(limit or 40))]
