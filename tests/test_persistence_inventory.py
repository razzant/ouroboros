"""CPL-4 verify pair: every factual data/-path writer has a row in docs/PERSISTENCE.md.

The scanner AST-walks every runtime module (``ouroboros/``, ``supervisor/``,
``server.py``, ``launcher.py``) and collects every data-relative path it
constructs: ``/``-join chains rooted at a data-root expression, chains whose
leading literal is a known top-level data entity, ``pathlib.Path("literal")``
chain bases, ``drive_path("literal")`` calls, and source-handle stores with
literal or constant category, source id and extension arguments.

A segment is resolved to the name the SOURCE STATES — a module or imported
string constant, a literal ``Path`` chain, the literal text of an f-string, a
prefix a runtime helper returns, a variable or loop target inside one function
— and only then, having run out of facts, collapses to ``*``. That order is
the point: a durable file whose name sits in a module constant used to
normalize to ``*`` and vanish from the forward check, which is how twelve live
entities held no inventory row while this test passed.

Contract (count-anchored both ways):

- every scanned path the scan can NAME must be covered by a backticked path
  pattern in the first column of a PERSISTENCE.md inventory row;
- a family wildcard proves nothing about a name: an unresolved scan segment is
  certified only by a row segment that spells its own wildcard, never by a
  literal row (``state/*`` is not evidence about ``state/state.json``). The
  complete set of still-unresolvable spellings is audited in
  ``UNRESOLVED_SPELLINGS`` and asserted by equality;
- every inventory row must still name something the scan sees (no stale rows).
  This direction uses a STRICTER matcher than the forward one: a scan path
  shorter than the row does not certify it, because the population also holds
  bare top-level tokens (``state``, ``logs``, ``archive`` …) that would keep
  any invented exact row alive — that is what made the check vacuous. The
  complete set of rows admitted without a scanned writer is
  ``STALE_ROW_EXEMPTIONS``, each with its audited reason, asserted by equality;
- the total number of distinct scanned paths is pinned — adding a NEW
  data-relative path fails here until PERSISTENCE.md gets its row and the pin
  moves.
"""

from __future__ import annotations

import ast
import fnmatch
import functools
import pathlib
import re

import pytest

from tests._persistence_source_kinds import STORE, debt_findings, file_kinds, match_rows, source_scan, store_rows

REPO = pathlib.Path(__file__).resolve().parent.parent
DOC = REPO / "docs" / "PERSISTENCE.md"

# --- scanner ---------------------------------------------------------------

DATA_ROOT_MARKERS = (
    "DATA_DIR", "data_dir", "data_root", "drive_root", "canonical_data_root",
    "state_drive_root", "budget_drive_root", "state_dir",
)
DATA_REL_CALL_NAMES = frozenset({"drive_path"})
PATH_CTORS = frozenset({"Path", "PurePath", "PurePosixPath", "PureWindowsPath"})
DIR_LISTING_CALLS = frozenset({"iterdir", "glob", "rglob"})
# ``unindexed(parent, "leaf"[, recorded])`` (ouroboros/unindexed.py) names a NEW generated copy ``parent/leaf.noindex``.
UNINDEXED_CALL, UNINDEXED_SUFFIX = "unindexed", ".noindex"
TOP_LEVEL = frozenset({
    "state", "logs", "memory", "skills", "task_results", "observability",
    "locks", "archive", "settings.json", "uploads", "services", "artifacts",
    "task_drives", "tmp_scripts", "playwright-browsers", "cache", "tmp",
    "projects", "task_trees",
})

# Chains whose sub-root the AST cannot reach even through constants, returned
# prefixes and directory listings — the callee takes the parent directory as a
# PARAMETER, so only a call-site audit says where it lives. Each alias names
# the canonical data-relative location, audited against every caller. Keep
# this table SHORT: a growing list means writers are drifting away from
# recognizable root expressions, and an alias is a human promise, not a fact
# the scan re-derives.
SUBROOT_ALIASES = {
    # _run_go_skill's only caller passes skill_state_dir(drive_root, loaded.name).
    # These are per-skill caches, not directories at the canonical data root.
    "go": "state/skills/*/go",
    "go-cache": "state/skills/*/go-cache",
    # mint_skill_token(state_dir=...): all three call sites (extension_process_
    # runner.py:291, extension_plugin_api.py:870/959 via PluginAPI._state_dir)
    # pass a skill_state_dir(drive_root, name).
    "auth_token.json": "state/skills/*/auth_token.json",
    # PluginAPI.skill_job_dir builds on the same _state_dir: every
    # _PluginAPIConfig in extension_loader.py is constructed with
    # skill_state_dir[_path](drive_root, skill.name).
    "jobs/*": "state/skills/*/jobs/*",
    "jobs/*/*": "state/skills/*/jobs/*/*",
    # sweep_uninstalled_skill_state (skill_uninstall_state.py:65) writes
    # `state_dir / UNINSTALL_TOMBSTONE_FILENAME` for each entry of its own
    # `drive_root / "state" / "skills"` listing, and write_uninstall_tombstone
    # (:39) spells the SAME file as `skill_state_dir(drive_root, name) /
    # UNINSTALL_TOMBSTONE_FILENAME` — which the scan already resolves to the
    # aliased path, so the two spellings collapse onto one entity.
    "uninstalled.json": "state/skills/*/uninstalled.json",
    # _stage_extension_import_tree (extension_import_staging.py) builds the content-addressed
    # `state_dir / "__extension_imports" / identity` tree (`skill/`, `complete.json`, `owners/<pid>`)
    # and extension_cache_lock spells `state_dir / f".extension-{purpose}.lock"`; every caller
    # passes `state_dir = skill_state_dir(drive_root, skill.name)` (extension_loader.py, the
    # catalog cache in extension_process_runner.py, the sweep's own skill_state_dir binding).
    "__extension_imports/*": "state/skills/*/__extension_imports/*",
    "__extension_imports/*/complete.json": "state/skills/*/__extension_imports/*/complete.json",
    "__extension_imports/*/owners": "state/skills/*/__extension_imports/*/owners",
    "__extension_imports/*/owners/*": "state/skills/*/__extension_imports/*/owners/*",
    "__extension_imports/*/skill": "state/skills/*/__extension_imports/*/skill",
    "__extension_imports/*/skill/*": "state/skills/*/__extension_imports/*/skill/*",
    ".extension-*.lock": "state/skills/*/.extension-*.lock",
    # The import lock is beside skill_state_dir, so deleting that skill's state
    # cannot make a concurrent acquirer lock another inode.
    ".*-extension-imports.lock": "state/skills/.*-extension-imports.lock",
}

# The same human promise for a parameter whose NAME is the audited root, read
# BEFORE the chain is built (so the plane is named right instead of being
# mis-rooted and relocated afterwards). Keep it as short as the table above.
PARAM_SUBROOTS = {
    # sanitize_task_for_event(task, drive_logs, ...) — utils.py:1160 writes
    # `drive_logs / "tasks" / f"task_{id}.txt"`. Every `drive_logs` in the tree
    # is `env.drive_path("logs")` (agent.py:442/795, agent_startup_checks.py:860)
    # or `ctx.drive_logs`/`drive_root / "logs"` (commit_gate.py:907) threaded
    # down unchanged; nothing else binds the name.
    "drive_logs": "logs",
}


def _call_name(node: ast.Call) -> str:
    fn = node.func
    return fn.attr if isinstance(fn, ast.Attribute) else (
        fn.id if isinstance(fn, ast.Name) else "")


def _literal_segment(node: ast.expr) -> str | None:
    """A path segment the source states literally: ``"x"`` or an f-string.

    An f-string keeps its literal text and collapses each interpolation to
    ``*`` (``f"{pid}-{uuid}.json"`` -> ``*-*.json``): the constant part is a
    fact about the file NAME, and losing it was how whole families read as a
    bare ``*``.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        text = "".join(
            part.value if isinstance(part, ast.Constant) and isinstance(part.value, str)
            else "*"
            for part in node.values
        )
        return re.sub(r"[*]+", "*", text)
    return None


def _literal_path_chain(node: ast.expr) -> str | None:
    """``Path("task_results") / "artifacts"`` -> ``task_results/artifacts``.

    ``None`` when any segment is not literal — a partially literal constant is
    not a name the inventory can be held to.
    """
    parts, cur = [], node
    while isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Div):
        seg = _literal_segment(cur.right)
        if seg is None:
            return None
        parts.append(seg)
        cur = cur.left
    if isinstance(cur, ast.Call) and _call_name(cur) in PATH_CTORS and cur.args:
        seg = _literal_segment(cur.args[0])
        if seg is None:
            return None
        parts.append(seg)
    elif isinstance(cur, ast.Constant) and isinstance(cur.value, str):
        parts.append(cur.value)
    else:
        return None
    parts.reverse()
    return _normalize(parts) or None


def _module_constants(tree: ast.AST, *, exact_strings: bool = False) -> dict[str, str]:
    """``NAME`` -> its literal string/path value, when the file binds it once.

    A name the file rebinds (or binds to something non-literal) resolves to
    nothing: an ambiguous constant must not become a claimed file name.
    ``exact_strings`` limits source-store arguments to module string literals,
    excluding path expressions, partially known f-strings and function locals.
    """
    seen: dict[str, set] = {}
    for node in _own_nodes(
            tree, skip_classes=isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef))):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value = node.value
        literal = None
        if exact_strings:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                literal = value.value
        elif value is not None:
            literal = _literal_segment(value)
            if literal is None:
                literal = _literal_path_chain(value)
        for target in targets:
            if isinstance(target, ast.Name):
                seen.setdefault(target.id, set()).add(literal)
    return {
        name: next(iter(values))
        for name, values in seen.items()
        if len(values) == 1 and next(iter(values)) is not None
    }


def _own_nodes(scope: ast.AST, *, skip_classes: bool = False) -> list[ast.AST]:
    """Own nodes without nested functions; constants also exclude nested classes.

    Return statements of a nested helper describe that helper, not its parent;
    attributing them to the parent made both prefixes ambiguous and dropped.
    """
    out: list[ast.AST] = []

    def walk(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if skip_classes and isinstance(child, ast.ClassDef):
                continue
            out.append(child)
            walk(child)

    walk(scope)
    return out


def _scanned_files(root: pathlib.Path) -> list[pathlib.Path]:
    return sorted(
        p
        for p in list(root.glob("ouroboros/**/*.py"))
        + list(root.glob("supervisor/**/*.py"))
        + [root / "server.py", root / "launcher.py"]
        if "__pycache__" not in p.parts
    )


def _root_is_data(node: ast.expr) -> bool:
    for sub in ast.walk(node):
        name = None
        if isinstance(sub, ast.Name):
            name = sub.id
        elif isinstance(sub, ast.Attribute):
            name = sub.attr
        if name and any(marker in name for marker in DATA_ROOT_MARKERS):
            return True
    return False


def _normalize(parts) -> str:
    out = []
    for part in parts:
        if part == "*":
            out.append("*")
            continue
        for seg in str(part).split("/"):
            seg = seg.strip()
            if seg:
                out.append(seg)
    return "/".join(out)


def _is_named(rel: str) -> bool:
    """A path that names something — not an empty or all-wildcard chain."""
    return bool(rel) and bool(rel.replace("*", "").replace("/", "").strip())


class _PathResolver:
    """Resolves the data-relative paths one source tree constructs.

    Three resolution planes, each a fact the source states:

    * **constants** — a segment spelled as a module constant (own file first,
      then the repo-wide map, which covers imported names and ``mod.NAME``);
    * **returned prefixes** — a function whose returns all resolve to one
      data-relative path lends that prefix to its callers, file-local first
      then repo-wide-if-unambiguous (fixed point, so ``skill_state_dir`` ->
      ``skill_state_dir_path`` chains resolve);
    * **local flow** — inside one function, a variable assigned a resolved
      path, and a loop variable bound to ``<resolved>.iterdir()/.glob()``;
    * **parents** — ``.parent`` of any path the planes above already named is
      that path minus its leaf, so ``<helper>().parent / "file.json"`` lands in
      the helper's own directory instead of reading as an unrooted leaf.

    Anything still unresolved stays ``*`` — a family, never a name.
    """

    def __init__(self, root: pathlib.Path) -> None:
        self.trees: dict[pathlib.Path, ast.AST] = {}
        self.consts: dict[pathlib.Path, dict[str, str]] = {}
        self.source_consts: dict[pathlib.Path, dict[str, str]] = {}
        repo_wide: dict[str, set] = {}
        for path in _scanned_files(root):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (OSError, SyntaxError):
                continue
            self.trees[path] = tree
            self.consts[path] = _module_constants(tree)
            self.source_consts[path] = _module_constants(tree, exact_strings=True)
            for name, value in self.consts[path].items():
                repo_wide.setdefault(name, set()).add(value)
        self.repo_consts = {
            name: next(iter(values))
            for name, values in repo_wide.items()
            if len(values) == 1
        }
        self.source_modules = {
            ".".join(path.relative_to(root).with_suffix("").parts): values
            for path, values in self.source_consts.items()
        }
        self.functions = {
            path: [n for n in ast.walk(tree)
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for path, tree in self.trees.items()
        }
        # Function -> the functions around it, outermost first. A class body is
        # no scope for its methods' names; a function around the class is.
        self.enclosing: dict[int, tuple] = {}
        pending = [(tree, ()) for tree in self.trees.values()]
        while pending:
            node, around = pending.pop()
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.enclosing[id(child)] = around
                    pending.append((child, around + (child,)))
                else:
                    pending.append((child, around))
        self.prefixes: dict[str, str] = {}
        self.file_prefixes: dict[pathlib.Path, dict[str, str]] = {}
        # The file whose scopes are being resolved right now: name/attribute
        # prefixes are file-local facts (see ``_base_prefix``).
        self.current: pathlib.Path | None = None
        # Scope -> its own nodes. Keyed by identity and owned by THIS resolver,
        # so it dies with the parsed trees it describes; the prefix fixed point
        # would otherwise re-walk every scope once per round.
        self._nodes: dict[int, list] = {}
        # Constants depend only on these fixed trees, not on the prefix round.
        self._scoped: dict[int, dict[str, str]] = {}
        self._resolve_prefixes()

    def own_nodes(self, scope: ast.AST) -> list[ast.AST]:
        cached = self._nodes.get(id(scope))
        if cached is None:
            cached = _own_nodes(scope)
            self._nodes[id(scope)] = cached
        return cached

    # -- segments and chains ------------------------------------------------

    def _segment(self, node: ast.expr, consts: dict[str, str]) -> str:
        literal = _literal_segment(node)
        if literal is not None:
            return literal
        if isinstance(node, ast.Name):
            value = consts.get(node.id) or self.repo_consts.get(node.id)
            if value:
                return value
        if isinstance(node, ast.Attribute):
            value = self.repo_consts.get(node.attr)
            if value:
                return value
        return "*"

    def _chain(self, node: ast.expr, consts: dict[str, str]):
        parts, cur = [], node
        while isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Div):
            parts.append(self._segment(cur.right, consts))
            cur = cur.left
        if isinstance(cur, ast.Call) and _call_name(cur) in PATH_CTORS and cur.args:
            literal = _literal_segment(cur.args[0])
            if literal is not None:
                parts.append(literal)
        parts.reverse()
        return cur, parts

    def _base_prefix(self, base: ast.expr, consts: dict[str, str],
                     local: dict[str, str]) -> str | None:
        """The data-relative prefix a chain base already stands for.

        A CALL takes the current file's function of that name first, then a
        repo-wide name that resolves to ONE path. A bare name or attribute
        takes ONLY the current file: ``self._state_dir`` is instance state
        whose name may collide with an unrelated module's helper (it does —
        ``workspace_executor._state_dir`` — and resolving it repo-wide claimed
        the wrong plane for the per-skill jobs dir).

        ``.parent`` is the one attribute read as an operation rather than a
        name: the parent of a path this resolver already named is itself a
        named plane (``state/reviewer_slot_last_execution.json`` -> ``state``),
        which is how ``<helper>().parent / "file.json"`` writers become
        visible. A single-segment path has no named parent — that is the data
        root — so it yields nothing rather than an empty prefix.
        """
        own = self.file_prefixes.get(self.current, {})
        if isinstance(base, ast.Attribute) and base.attr == "parent":
            inner, ok = self.resolve(base.value, consts, local)
            if ok and _is_named(inner) and "/" in inner:
                return inner.rsplit("/", 1)[0]
            return None
        if isinstance(base, ast.Call):
            name = _call_name(base)
            return own.get(name) or self.prefixes.get(name)
        if isinstance(base, ast.Name):
            return (local.get(base.id) or own.get(base.id)
                    or PARAM_SUBROOTS.get(base.id))
        if isinstance(base, ast.Attribute):
            return own.get(base.attr)
        return None

    def resolve(self, node: ast.expr, consts: dict[str, str],
                local: dict[str, str]) -> tuple[str, bool]:
        """``(data-relative path, is-data-relative)`` for a path expression."""
        if isinstance(node, ast.Call) and _call_name(node) == UNINDEXED_CALL and len(node.args) >= 2:
            inner, ok = self.resolve(node.args[0], consts, local)
            leaf = _literal_segment(node.args[1])
            return (f"{inner}/{leaf}{UNINDEXED_SUFFIX}", True) if ok and leaf and _is_named(inner) else ("", False)
        if isinstance(node, ast.Name):
            known = local.get(node.id)
            return (known, True) if known else ("", False)
        base, parts = self._chain(node, consts)
        rel = _normalize(parts)
        prefix = self._base_prefix(base, consts, local)
        if prefix:
            return (f"{prefix}/{rel}" if rel else prefix), True
        if _root_is_data(base):
            return rel, True
        if rel and rel.split("/")[0] in TOP_LEVEL:
            return rel, True
        return rel, False

    # -- scopes -------------------------------------------------------------

    def _locals(self, scope: ast.AST, consts: dict[str, str],
                nodes: list[ast.AST]) -> dict[str, str]:
        local: dict[str, str] = {}
        if self.current.name == "image_preparation.py" and getattr(scope, "name", "") == "retain_original":
            # Both callers (context.build_user_content and tools.vision's loader)
            # pass their data owner's uploads/views. Bind only this parameter,
            # never a generic directory name in other writers.
            local["directory"] = "uploads/views"
        created_dirs = {node.func.value.id for node in nodes
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "mkdir" and isinstance(node.func.value, ast.Name)}
        for node in nodes:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                    and isinstance(node.targets[0], ast.Name):
                value = node.value
                if (node.targets[0].id in created_dirs and isinstance(value, ast.Call)
                        and isinstance(value.func, ast.Attribute) and value.func.attr == "resolve"
                        and isinstance(value.func.value, ast.BinOp) and isinstance(value.func.value.op, ast.Div)
                        and self._segment(value.func.value.right, consts) in TOP_LEVEL):
                    # A constructor creates this resolved directory. Its declared
                    # store prefix survives canonicalization; an arbitrary locator
                    # reader's resolve() is not a declaration of another store.
                    value = value.func.value
                rel, ok = self.resolve(value, consts, local)
                if ok and _is_named(rel):
                    local[node.targets[0].id] = rel
            elif isinstance(node, ast.For) and isinstance(node.target, ast.Name) \
                    and isinstance(node.iter, ast.Call) \
                    and _call_name(node.iter) in DIR_LISTING_CALLS \
                    and isinstance(node.iter.func, ast.Attribute):
                rel, ok = self.resolve(node.iter.func.value, consts, local)
                if not (ok and _is_named(rel)):
                    continue
                leaf = "*"
                if node.iter.args:
                    literal = _literal_segment(node.iter.args[0])
                    if literal:
                        leaf = literal
                local[node.target.id] = f"{rel}/{leaf}"
        return local

    def _bound_names(self, scope: ast.AST) -> set[str]:
        """Parameters and stored names of a function and of every function around it.

        Python reads a free name of a nested function from the nearest enclosing
        function that binds it, never from the module, so neither a file constant
        nor a repository one may stand in for such a name. Conservative: no value
        flows in from outside, and a ``global`` declaration stays unknown too.
        """
        names: set[str] = set()
        for fn in self.enclosing.get(id(scope), ()) + (scope,):
            names.update(node.arg for node in ast.walk(fn.args) if isinstance(node, ast.arg))
            names.update(node.id for node in self.own_nodes(fn)
                         if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
        return names

    def _scope_constants(self, path: pathlib.Path, scope: ast.AST):
        cached = self._scoped.get(id(scope))
        if cached is not None:
            return cached
        consts = dict(self.consts[path])
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # A truthy unknown masks the repository fallback as well as file constants.
            # Only the function's own single literal is known; an enclosing one is not read.
            consts.update(dict.fromkeys(self._bound_names(scope), "*"))
            consts.update(_module_constants(scope))
        self._scoped[id(scope)] = consts
        return consts

    def _scopes(self, path: pathlib.Path):
        consts = self.consts[path]
        for fn in self.functions[path]:
            nodes = self.own_nodes(fn)
            scoped = self._scope_constants(path, fn)
            yield fn, scoped, nodes, self._locals(fn, scoped, nodes)
        module_nodes = self.own_nodes(self.trees[path])
        yield (self.trees[path], consts, module_nodes,
               self._locals(self.trees[path], consts, module_nodes))

    def _resolve_prefixes(self) -> None:
        """Fixed point over ``<function> -> <data-relative prefix>``.

        Two maps, because a name can be honest locally and ambiguous globally:
        the file map answers for a function DEFINED in the calling file (both
        ``managed_runtime_root``s resolve, each to its own runtime root), the
        repo map only for a name that resolves to ONE path tree-wide (that is
        what makes an imported ``skill_state_dir`` usable everywhere).
        """
        for _round in range(6):
            per_file: dict[pathlib.Path, dict[str, set]] = {}
            for path in self.trees:
                self.current = path
                found: dict[str, set] = {}
                for fn in self.functions[path]:
                    consts = self._scope_constants(path, fn)
                    nodes = self.own_nodes(fn)
                    local = self._locals(fn, consts, nodes)
                    for node in nodes:
                        if not isinstance(node, ast.Return) or node.value is None:
                            continue
                        value = node.value
                        if (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                                and value.func.attr == "resolve" and isinstance(value.func.value, ast.BinOp)
                                and isinstance(value.func.value.op, ast.Div)
                                and self._segment(value.func.value.right, consts) in TOP_LEVEL):
                            # A pure helper may RETURN the canonical store root;
                            # its callers own mkdir. This does not promote local
                            # locator readers' resolve() calls to store declarations.
                            value = value.func.value
                        rel, ok = self.resolve(value, consts, local)
                        if ok and _is_named(rel):
                            found.setdefault(fn.name, set()).add(rel)
                per_file[path] = found
            repo_wide: dict[str, set] = {}
            for found in per_file.values():
                for name, rels in found.items():
                    repo_wide.setdefault(name, set()).update(rels)
            settled = {
                name: next(iter(rels))
                for name, rels in repo_wide.items() if len(rels) == 1
            }
            file_settled = {
                path: {
                    name: next(iter(rels))
                    for name, rels in found.items() if len(rels) == 1
                }
                for path, found in per_file.items()
            }
            if settled == self.prefixes and file_settled == self.file_prefixes:
                return
            self.prefixes = settled
            self.file_prefixes = file_settled

    # -- the scan -----------------------------------------------------------

    def _source_handle_path(self, node: ast.Call, scope: ast.AST) -> str | None:
        """Name literal source-store calls by the artifact writer's contract.

        Unlike a path f-string, a dynamic source id passes through sanitation
        and truncation before becoming a filename. Only exact strings can be
        resolved here; a guessed wildcard must not stand in for those bytes.
        """
        shadowed = (self._bound_names(scope)
                    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)) else set())
        own_bindings = {node.id for node in self.own_nodes(self.trees[self.current])
                        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
        imports = {}
        for item in self.own_nodes(self.trees[self.current]) + self.own_nodes(scope):
            if isinstance(item, ast.ImportFrom) and item.level == 0:
                for alias in item.names:
                    imports.setdefault(alias.asname or alias.name, set()).add((item.module, alias.name))

        def exact_string(value: ast.expr) -> str | None:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                return value.value
            if isinstance(value, ast.Name) and value.id not in shadowed:
                if value.id in self.source_consts[self.current]:
                    return self.source_consts[self.current][value.id]
                if value.id not in own_bindings and len(imports.get(value.id, ())) == 1:
                    module, name = next(iter(imports[value.id]))
                    return self.source_modules.get(module, {}).get(name)
            return None

        args = {arg.arg: exact_string(arg.value) for arg in node.keywords}
        category, source_id, extension = (args.get(key) for key in
                                          ("category", "source_id", "extension"))
        if category is None or source_id is None or extension is None:
            return None
        # artifacts.store_actor_source_bytes owns this layout and sanitation.
        category = category.strip()
        if category not in {"context_checkpoints", "tool_results", "delegated_activity"}:
            return None
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", source_id or "source").strip("._")
        safe_id = safe_id[:160] or "source"
        safe_extension = re.sub(r"[^A-Za-z0-9]+", "", extension or "bin")[:12] or "bin"
        return (f"task_results/artifacts/*/source_handles/{category}/"
                f"{safe_id}-*.{safe_extension}")

    def paths(self) -> set[str]:
        found: set[str] = set()
        for path in self.trees:
            self.current = path
            for scope, consts, nodes, local in self._scopes(path):
                consumed: set[int] = set()
                for node in nodes:
                    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                        if id(node) in consumed:
                            continue
                        cur = node
                        while isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Div):
                            if isinstance(cur.left, ast.BinOp):
                                consumed.add(id(cur.left))
                            cur = cur.left
                        rel, ok = self.resolve(node, consts, local)
                        if ok and _is_named(rel):
                            found.add(SUBROOT_ALIASES.get(rel, rel))
                    elif isinstance(node, ast.Call) \
                            and _call_name(node) in DATA_REL_CALL_NAMES and node.args:
                        literal = _literal_segment(node.args[0])
                        if literal:
                            rel = _normalize([literal])
                            if rel:
                                found.add(SUBROOT_ALIASES.get(rel, rel))
                    elif isinstance(node, ast.Call) and _call_name(node) == UNINDEXED_CALL:
                        rel, ok = self.resolve(node, consts, local)
                        if ok and _is_named(rel):
                            found.add(SUBROOT_ALIASES.get(rel, rel))
                    elif isinstance(node, ast.Call) and _call_name(node) == "store_continuation_source" and len(node.args) >= 3:
                        name = node.args[2]
                        if isinstance(name, ast.BinOp) and isinstance(name.op, ast.Add) and isinstance(name.left, ast.Constant):
                            found.add(f"task_results/artifacts/*/source_handles/context_checkpoints/{name.left.value}*-*.json")
                    elif isinstance(node, ast.Call) and _call_name(node) == "store_actor_source_bytes":
                        rel = self._source_handle_path(node, scope)
                        if rel:
                            found.add(rel)
        return found


@functools.lru_cache(maxsize=4)
def scan_data_paths(root: pathlib.Path = REPO) -> frozenset[str]:
    paths = set(_PathResolver(root).paths())
    # The linked-knowledge owner derives the project shelf from a validated
    # project id, then appends its history beside that shelf.  Keep these
    # canonical dynamic siblings visible to the inventory audit even though
    # the AST resolver cannot expand the address object's validated prefix.
    # rebuild_knowledge_index writes shelf / INDEX_FILE for either shelf;
    # context's shared reader no longer spells the project index path itself.
    if (root / "ouroboros" / "knowledge.py").exists():
        paths.update({
            "projects/*/knowledge/*.md",
            "projects/*/knowledge/index-full.md",
            "projects/*/knowledge_history.jsonl",
        })
    return frozenset(paths)


# The pinned scan-population size. Moving it is deliberate: a new distinct
# data-relative path requires a PERSISTENCE.md row AND this bump in one diff.
# 124 -> 271: the stage-2 fix wave taught the scanner to resolve what the
# source states — module/imported string constants, literal ``Path`` chains,
# f-string names, returned prefixes of runtime helpers and one-scope local
# flow — instead of collapsing every non-literal segment to ``*``. The old
# population was not 124 entities but 124 SPELLINGS, most of them family
# wildcards that hid exact durable files behind them (12 of those files had no
# inventory row and the forward check could not see them).
# 271 -> 281: ``<helper>().parent`` became a named root (see ``_base_prefix``),
# which surfaced ``state/reviewer_slot_api_fallback.json`` — a live durable
# disclosure record that had no inventory row — plus nine already-documented
# spellings under ``state/cx/`` and ``projects/*``.
# 281 -> 284: giving the no-stale-rows direction a matcher that actually bites
# left three rows unbacked; two were real writers the scan simply could not
# see, and resolving them (module-scope local flow for the stdlib rotating
# handlers, ``PARAM_SUBROOTS`` for the oversized-task-text sink) added
# ``logs/server.log``, ``logs/launcher.log`` and ``logs/tasks/*``.
# 284 -> 283: aliasing the parameter-rooted ``uninstalled.json`` onto
# ``state/skills/*/uninstalled.json`` merged it with the spelling the scan
# already resolved; the three ``__extension_imports`` spellings moved plane
# without changing count.
# 283 -> 285: absorbing upstream added two durable planes — the skill-review
# root-task projection with its gaps ledger (``state/skill_review_root_tasks*``)
# and the per-project retirement locks (``state/delegate_project_retirements/``)
# — while the retired acceptance api-fallback record left the population.
# 290 -> 291: the supervisor's off-lock projection of live direct-chat roots
# (``state/direct_roots.json``, ``supervisor/direct_roots.py``) is the one new
# durable plane of the structural-health train; it has its own row in section 2.
# 291 -> 290: the Background Consciousness redesign retired the observation inbox
# and its startup fold; the archive segments ``archive/consciousness_observations_<ts>``
# left the population and the one-time ``archive/consciousness_observations.jsonl``
# move target (``ouroboros/consciousness.py``) took their place.
# 290 -> 291: the retained focus source (``task_results/artifacts/*/source_handles/
# context_checkpoints``, ``ouroboros/task_finalization.py``'s digest glob) is the
# one new durable plane of cross-focus awareness; it has its own row in section 2.
# 291 -> 292: the streamed bytes blob's temp name under observability/blobs (the existing
# ``observability/{calls,blobs,salvaged}/**`` row covers it).
# 292 -> 293: the Presence previous-turn pointer (``state/presence_turn_gate/last-<sha256>.json``),
# one rebuildable projection per conversation written by presence_runner at the end of an executed
# turn; it has its own row in section 2.
# 293 -> 295: the disposable test-environment caches (``cache/pip``, ``cache/uv``; test root only).
# 295 -> 294: TZ-3 removed the destructive memory journal rewrite and its
# ``.compact.tmp`` sibling path; PERSISTENCE.md keeps the journals, now
# read-only observed and never age-digested.
# 294 -> 296 (upstream 7.5.0): the merged extra-CA bundle is content-addressed under
# ``state/extra-ca-bundle/`` (the directory and its ``*.pem`` members, so a changed
# owner PEM rotates every cache); one section-2 row covers both.
# 296 -> 297 (Presence resilience): Presence recovery inspects the retained quarantine
# members (``task_results/quarantine/*``) before deciding whether an event ever started.
# 297 -> 296 (TZ-3 PR-1): the ``knowledge_journal.jsonl`` size-telemetry writer is
# removed (its only reader was this inventory); ``knowledge_history.jsonl`` keeps the
# complete captures, now host-stamped.
# 296 -> 300 (TZ-1 child-drive custody): ``task_results/<id>.custody.lock`` (the per-task
# custody lock) and the settlement's ``state/custody_staging`` / ``state/custody_trash``
# entries; one PERSISTENCE.md row covers all three.
# 300 -> 303: state-initialization witness plus named review source and review_inputs.
# 303 -> 305: immutable retention names exact text-CAS manifest versions and the
# existing blob copy destination; both stay under the documented observability store.
# 308 -> 312 (memory chronicle store): ``memory/chronicle`` with its append-only
# ``records.jsonl``, the disposable ``index.sqlite3`` and the ``.publication.lock``; one
# section-6 row each (the directory is answered by the deeper rows).
# 312 -> 313 (memory legacy import): ``memory/.consolidation.lock``, the legacy
# writer's flock that the one-time chronicle import also takes, now spelled from the data
# root; its own section-6 row.
# 313 -> 312 (memory view): the request no longer reads ``memory/dialogue_summary.md``
# (the retired flat summary is a chronicle legacy record, imported with the blocks; its row merged
# into theirs).
# 312 -> 311 (memory writers): the removed memory pressure upkeep was the only code
# spelling ``memory/knowledge/overview.md``; the mind still writes the note through the knowledge
# shelf, whose section-6 row covers it.
# 311 -> 312 (memory writers): ``memory/chronicle/.fallback.lock``, the fallback memory
# writer's no-wait lock between two roots' drafts; its own section-6 row (its refusal receipts live in the
# journal's scan state, the ``records.jsonl`` row).
# 312 -> 314 (target merge 8d612997c): the two paths the target added on its own
# 308 -> 310 step land beside the memory change's four.
# 314 -> 315 (C4 restart/exit): ``state/owned_processes.json``, the installation's ownership set the
# exit stop reads instead of walking data/state; its own section-2 row.
# 315 -> 318 (C3 current obligations): state/obligations/*.json, its shared
# state/obligations.lock, and state/migrations.json; section-2 rows own all three.
# 318 -> 320 (owned-stop review fix): ``state/owned_processes.pending`` and its lock-free
# ``*.*.json`` registrations written when the custody lock is held; one section-2 row.
# 320 -> 321 (obligations rebuild): ``state/obligations/rebuild.owed``, left by a transition whose
# set write failed so the next start rebuilds the sets; it joins the obligations section-2 row.
# 321 -> 322 (#1536 reentry): ``task_results/artifacts/*/source_handles/
# context_checkpoints/presence-reentry-*.json``, retained by presence_continuation
# through store_actor_source_bytes and resolved by its digest reader; its own section-7 row.
# 322 -> 337 (#1536 source-store call facts): literal/constant arguments expose
# presence-transport-queue plus these existing context checkpoints: acceptance,
# acceptance-artifact-inventory, acceptance-operation, acceptance-packet,
# acceptance_historical, attachments, completion, historical-acceptance-intent,
# historical_owner_request, plan-spec, task_input, terminal-delivery and view;
# tool_results also gains acceptance_tool_trajectory. Existing section-7 rows
# cover these immutable sources; no stale-row or unresolved-path exemption.
# Own-body candidates add two existing-owner state paths alongside the retained source store.
# 339 -> 345 (review ledger): ``state/review_ledger`` with its per-wave ``<record_id>.json``
# records, the hot ``index.jsonl`` and its rotated ``index.<stamp>[_n].jsonl`` segments
# (``ouroboros/review_ledger.py``; one section-4 row), plus ``locks/review_ledger.lock``,
# which the existing ``locks/**`` sidecar row covers.
# 345 -> 347 (2026-10-07): the isolated review checkout of a frozen review subject,
# ``state/review_checkouts/<token>`` and its ``repo`` worktree
# (``ouroboros/tools/review_subject.py`` ``isolated_checkout``; one section-4 row).
# 347 -> 346 (2026-10-08): the scope-delivery migration disclosure
# ``state/scope_delivery_migration.json`` is gone with the scope role — the one
# brief has two parts and no separate scope wave to migrate (its PERSISTENCE.md row
# was removed with the writer).
# 346 -> 348 (review pool, PR-3): the review-lane -> review-pool migration receipt
# ``state/review_migrations/<ts>-slots-to-pool.json`` and its directory
# (``ouroboros/review_pool_receipts.py`` ``persist_receipts``, written by the process that
# saves the migrated document — FIX6b moved it there from the supervisor boot; one section-2 row).
# 348 -> 349 (#1610): first/latest usable author inputs retained by
# ``context_input_selection._historical_anchor`` in
# ``task_results/artifacts/*/source_handles/context_checkpoints/historical-author-input-*.json``
# (one section-7 row; evidence, not current task authority).
# 349 -> 351: review_history_view retains the selected authored capsule and the
# transfer-only checkpoint as review-history-view / review-transfer files in the
# existing context_checkpoints CAS (two section-7 rows; retention is unchanged).
# 351 -> 353 (#1563 saved work): the rolling per-attempt working checkpoint,
# ``task_results/artifacts/<task>/source_handles/working`` and its ``*.json`` file
# (``ouroboros/working_checkpoint.py``; one row beside the source-handle rows).
# 353 -> 354 (storage on SQLite, S0): the dormant current-facts store ``state/current.sqlite``
# (``ouroboros/store.py``; one section-3 row covers it with its siblings and locks).
# 354 -> 356 (storage on SQLite, S0): the store's name-tier lock ``state/current.lock``
# (``ouroboros/store_import.py``; the same section-3 row) and the reconciliation's copy of a row
# whose file an older body deleted, ``task_results/quarantine/<id>.deleted-<UTC>.json`` (the
# quarantine row).
# 356 -> 359 (storage on SQLite, S0): the dormant authority switch's intent, receipt and
# progress files ``state/switch_intent.json``, ``state/switch_receipt.json``,
# ``state/switch_progress.json`` (``ouroboros/store_switch.py``; three section-2 rows).
# 359 -> 360 (storage on SQLite, S1): the queue liveness stamp ``state/queue.alive`` published after the
# structural queue files (``supervisor/queue_snapshot.py``; the queue-snapshot row).
# 360 -> 358 (storage on SQLite, S3): the obligation sets' lock ``state/obligations.lock`` and rebuild
# mark ``state/obligations/rebuild.owed`` are gone (flag columns of ``state/current.sqlite``); the
# result bodies ``task_results/*.json`` are the importer's and exporter's alone, so the scan now names
# the launch lock and the quarantine files specifically (same rows).
# 358 -> 356 (storage on SQLite, S3 custody rows): the settled-terminal refresh cursor
# ``state/delegate_terminal_refresh_cursor.json`` (the closing receipts in ``delegated_runs`` rows
# replace the chain offset) and the ``logs/containment_faults.jsonl`` projection (the fault lives on
# the run's ``custody_runs`` row) are gone.
# 356 -> 359 (storage on SQLite, S5): the evidence-pack directory, its per-task packs
# and sidecars and the index cache ``observability/packs``, ``observability/packs/*``,
# ``observability/packs/index.sqlite`` (``ouroboros/evidence_packs.py``; one section-2 row).
# 359 -> 360 (S5 FIX): the settlement census now names the existing state/obligations
# directory itself, in addition to its already documented members; no new durable plane.
# INT1: the integrated scan was actually 362 (the inherited 360 pin was stale).
# Store-backed packing removes state/obligations, state/obligations/* and
# state/obligations/rebuild.owed. The remaining 359 are S3's 356 plus the three
# documented evidence-pack paths above; no new durable plane or exemption.
# 353 -> 364 (Sprint 4 review pool): per-operation reviewer checking
# areas/markers/evidence generations, retained frozen folder views and staging
# names (review_checking.py), plus investigation named evidence
# (tools/subagent_integration_delegated.py). The two section-4 checking rows and
# section-7 delegated evidence row in PERSISTENCE.md cover the measured additions.
# merge of the storage PR (353 -> 359, above) and Sprint 4 (353 -> 364): 353 + 6 + 11.
# 370 -> 371 (FIXB): observability/packs/.publications, the disposable per-pass
# reference journal documented in the existing evidence-pack row.
# 371 -> 372: the fixed DATA server-lifetime admission lock (state/server.lock).
# 373 -> 374: review_checking quarantines an invalid cached reader view under
# state/review_checkouts/views/.discarded-*.* before removing it (PERSISTENCE views row).
# 374 -> 372: the automatic reflection writer's two literal history paths left with it
# (memory/knowledge/patterns_history.jsonl, retained as history; memory/knowledge_history.jsonl,
# still written by knowledge.write_knowledge_note through its address, which the scan cannot see).
# 372 -> 373: the generation's startup verification stamp (state/startup_verification.json).
# 373 -> 378 (#1772, work scopes): the installation scope marker ``state/installation_scope.json``,
# the per-task scope records ``state/task_scopes`` + ``state/task_scopes/*.json``, the unfinished
# Panic sweep ``state/panic_sweep_pending.json`` (``ouroboros/process_scope.py``; two section-2
# rows and one section-4 row) and the engine's own index ``claudexor/daemon/run-scopes.json``,
# read at Panic and covered by the existing ``claudexor/**`` row.
# 378 -> 377: the retired plan engine's operative-spec source (context_checkpoints/plan-spec-*.json);
# earlier records keep theirs, nothing writes one any more.
# 377 -> 378 (test health): adoption reads the receipt directory ``state/preflight_receipts``
# (``ouroboros/preflight_qualification.py``; the existing receipts row).
# 378 -> 379 (review copies' lifetime): the prune walks ``state/review_checkouts`` itself
# (``ouroboros/review_checking_prune.py``; the existing seats and views rows).
# 379 -> 380: test_evidence stores full gate sources/results below source_handles/test-evidence.
# 380 -> 387 (the startup-architecture change): the boot receipts ``state/git_bootstrap.json`` and
# ``state/native_seed.json``, the content-addressed extension import trees and their locks
# (``__extension_imports/*``, ``.extension-*.lock``), ``state/dialog.sqlite`` and its name-tier lock
# ``state/dialog.lock`` (``ouroboros/dialogue_store.py``; one section-3 row that also names the cutover
# and import-job locks).
# 386 -> 401 (skill sources): the git transport's caches under ``state/skill_sources`` (repository
# and pointer clones, their locks, meta and snapshots, probe/merge scratch), the starter marker
# ``state/skill_starter.json`` and the per-bucket install staging ``skills/*/.staging/*-*``.
# 401 -> 402 (source views): ``state/skill_sources/repos/*/views/*`` holds per-path
# snapshots; ``catalog.json`` now has either the repository root or a view as its parent.
# 402 -> 404 (update retention): ``state/skills/*/update_backup.json`` and the
# now-derived existing rollback location ``skills/*/.rollback/*.*``.
# 387 -> 412: both changes together (the skill-source paths above on the startup-architecture
# count; ``state/native_seed.json`` is now written by ``ouroboros/skill_builtin.py``).
# 412 -> 413 (computer use on by default): the one-time offer reads the earlier launcher's
# ``skills/native/.post-bootstrap-seed-*`` markers so a default the owner removed stays removed.
# 413 -> 414: the saved storage count ``state/storage_measurement.json`` (``ouroboros/storage.py``;
# the last two finished counts the Dashboard gauge and the mind's storage fact read) has its own row
# in section 2.
# 414 -> 402 (the review fold): the task-acceptance machine left, and with it twelve spellings only
# its writers named — the source ids ``acceptance``, ``acceptance-artifact-inventory``,
# ``acceptance-operation``, ``acceptance-packet``, ``acceptance_historical``,
# ``historical-acceptance-intent``, ``historical_owner_request`` and ``review-artifact`` under
# ``context_checkpoints`` and ``acceptance_tool_trajectory`` under ``tool_results``
# (``acceptance_history.py``, ``acceptance_retrieving.py``, and the acceptance-only writers of
# ``review_projection.py``, ``review_operation.py``, ``review_evidence_sections.py``,
# ``review_source_closure.py`` and ``artifacts.py``), the request-source snapshot root
# ``source_handles/review_inputs`` (``review_source_closure.retain_review_request_sources``), and
# ``observability/blobs`` with its ``.stream.*`` temp name (``write_blob_stream``, the acceptance diff's
# private retention, deleted with its module ``repo_diff_capture``).
# Every row stays: stored acceptance sources are still served (section 7), old review-input snapshots
# are still read, and the tool-results plane keeps live writers; the last two rows are exempted from
# the no-stale-rows direction below, each with its reason.
# 402 -> 406 (plugin-first, living cards): the card store ``state/cards``, its per-card
# ``state/cards/<card_id>.json`` records and content-addressed ``state/cards/apps/<sha256>.html``
# app bytes (one section-4 row), and the Keep-on-Widgets pins ``state/pinned_cards.json`` (its
# own section-2 row; ``ouroboros/card_store.py`` writes all four).
# 407 -> 408: ``state/panic_source.json`` is diagnostic latest-source evidence
# (section 2); causal observations also use the existing ``logs/events.jsonl``.
# 408 -> 407 (managed Node/npm): promotion adds immutable .g-* siblings rather than
# displacing into node/.old-*; metadata reads use _node_roots instead of spelling
# node/*-*/managed-node.json. Retained generations and legacy roots share section 4's cx row.
# 407 -> 408: the upstream local evolution export adds task_results/artifacts/*/evolution-*.json.
# 408 -> 409: ``state/body_adoption/installation_stop.py``, the stdlib Panic reader captured beside
# the switch helper (body adoption row).
# 409 -> 414: the place seam (one path the inherited pin missed) plus focus, the gate directory and its
# author-census member family, documented in section 2.
# 414 -> 417 (live calls):
# Live calls retain conversation-wire.jsonl and the sibling extension-imports lock.
# The unused realtime-wire and realtime-prepared probe writers are retired by the host lane.
# The host's exact-route tariff cache adds state/pricing/litellm.json.
# PERSISTENCE names its overwrite lifetime; reconcile markers already exist on base.


# 414 -> 415: ``state/sent_history_changes.json``, the running code's record of sent-history changes
# (``ouroboros/transcript_prefix.py``, its own section-2 row).
# The skill-review fold (tool-reuse-20261020) removed the root-task projection (+ its gaps file), the
# accepted-rebuttals file and the dispatch markers, and added the frozen payload view under
# ``state/review_checkouts/views/`` (one section-2 row each in PERSISTENCE.md): 415 -> 410.
# #2151's pure observability helper hid two named paths and introduced three false
# data-root spellings. Resolving its return restores the audited 410-path population.
# 410 -> 411: #2177 retains a parked pre-start task's inline image as
# ``source_handles/context_checkpoints/inline-image-*.image`` (``budget_pause``; its section-7 row).
# 411 -> 413: the published MCP catalogs (``state/mcp/catalogs`` and its ``server-*.json`` envelopes,
# ``ouroboros/mcp_catalog.py``, their section-4 row).
# 413 -> 416: the shared download cache ``package-downloads`` and its per-manager
# ``package-downloads/*`` (named by ``workspace_preflight``, written by package managers),
# and a candidate run's named-evidence ``.../delegated_runs/*/evidence/summary.json`` reread.
# 416 -> 417 (this branch): retained bootstrap identity ``state/delegate_bootstrap/*.json`` and per-target
# payload mutation locks ``state/delegate_payload_mutations/*.lock``; the retired global claim spelling is gone.
# 417 -> 418: the desktop window's Interface size ``state/desktop_page_zoom.json`` (``launcher_page_zoom.py``,
# its section-2 row).
# 418 -> 421: immutable delegated evidence generations and their unpublished staging.
# 421 -> 420: ``logs/task_reflections.jsonl`` lost its last named writer with ``ouroboros/reflection.py``
# (the retired automatic reflection's routed store); its row stays, exempted below with its reason.
# 420 -> 419: ``memory/knowledge/patterns.md`` lost its fixed-path readers (the resident context section,
# the deep-review whitelist and the project-fork seed): it is an ordinary note read through knowledge tools.
# 419 -> 425: ``state/shutdown_entry.json``, a generation's boot claim and first shutdown door cause; one
# record file per private copy ``state/private_copies/*.json`` with its legacy-import receipt and lock
# (the records row), and the seat homes the owner's Storage -> Free lists
# (``review_checking_prune.finished_seat_homes``, the seats row).
# 425 -> 426: ``state/openrouter_models.json``, the OpenRouter catalogue every process adopts.
# 426 -> 429 (live calls): live wire evidence, the extension import lock and the live tariff cache.
# 429 -> 430: ``state/delegate_document_imports/*.lock``, one selected document's import decision.
# 430 -> 431: ``observability/calls/*/*``, the target's per-call evidence (408d9a84d), counted on merge.
# 427 -> 429: ``observability/calls/*/*``, scanned on the target before this pin moved, and
# ``state/claudexor_route_health.json``, the engine's newest per-route failure shares (its section-2 row).
# 429 -> 430: adds ``state/update_material.json`` and ``state/update_letter.lock``;
# the scan no longer yields the legacy ``state/usage_attempts.lock`` spelling.
# 430 -> 431: checkout-specific preflight heads, registered in the review-ledger row.
# 433 target paths plus the three call wire/import-lock/tariff paths.
# Two existing disposable families are now named by their owner-keep readers:
# task_drives/*/session_scratch_owners and task_trees/*.
# 438 -> 439: ``memory/owner_mailbox/*.intake.json``, a carrier-run author's durable intake fact
# (``conversation_lease.open_author_intake``; its section-6 row).
# 439 -> 440: ``logs/store_sites.jsonl``, every store site of a busy minute beside its ``supervisor_load`` row.
# 440 -> 446 (#2586): ``state/session_scratch`` and its ``*/*.json`` notes of open session scratch, and the
# copy of a finished task's scratch record assembled in ``state/custody_staging/*/`` (three spellings) and
# renamed whole into ``state/custody_trash/*``.
# 446 -> 447 (#2566): the read-only census opens the existing ``authors-census.lock`` by its literal
# name (it may not create it through the gate's helper); the ``presence_turn_gate/*.lock`` row covers it.
# 447 -> 448 (#2539): a child's raw ``source_handles/test-evidence`` staged per pass in
# ``state/custody_staging/*-*/*`` before its create-only placement (the custody staging row).
# 448 -> 447: a source probe reads ``hub.json`` in the folder it was asked for inside its scratch clone, so the
# fixed ``state/skill_sources/.scratch/*-*/repo/hub.json`` spelling is gone; the ``.scratch/<label>-<id>`` row
# still covers that clone (base-vs-tree scan diff: that one path).
# 447 -> 448 (#2593): ``task_results/artifacts/*/source_handles/delegated_readonly_inputs/*``, a selection's
# retained bytes (its own PERSISTENCE row).
# 448 -> 450: ``artifacts.stream_actor_source`` streams a retained source into its
# ``source_handles/*`` category folder through a ``*.stream`` temporary (the task artifacts row).
# 450 -> 452: request views stored once (W10) spell the view's skeleton placement
# ``observability/blobs/<sha>.json.shared.gz`` and its canonical loose address beside
# the family's ``*.*.gz``; both sit under the observability row.
# The 450 -> 452 request-view paths above were already present in the integrated tree when
# the test-duration pin below was authored, so the combined count is 453.
# 452 -> 453 (test diet): the install's test durations table ``state/test-durations.json``
# (``ouroboros/test_evidence.py`` names it, the evidence plugin of the gate's sessions writes it);
# its own section-2 row.
# 453 -> 454 (#2841): ``state/body_adoption/arm-deferred.json`` (a deferred exit arm), ``handoff.json`` now spelled
# by the detached-HEAD repair guard and ``locks/git-bootstrap.lock`` (the ``locks/**`` row) join; ``switch.py`` and
# ``installation_stop.py`` leave the scan, now copied into a staging sibling (all on the body adoption row).
# 454 -> 455 (supervisor-recovery, owner 2A): the Fault boot's admitted recovery turn and the generation
# that admitted it, ``state/core_loss_recovery.json`` (``ouroboros/server_process.py``); its own row.
# 455 -> 457 (#2896): a remote MCP server's sign-in record ``state/mcp/oauth/server-*.json`` and the ``.lock``
# its holder keeps while it writes (``ouroboros/mcp_oauth.py``); their own row.
# 457 -> 458 (safety retro, self-echo): the bounded record of words this install sent through an identity
# that is also a confirmed owner account, ``state/own_sends.json`` (``ouroboros/own_sends.py``); its own row.
# 458 -> 456 (#2946): #2921 builds the directory artifact names in ``_pair_names``
# (``ouroboros/artifact_directories.py``), so the scan no longer sees ``task_results/artifacts/*/*.*.manifest.json``
# and ``task_results/artifacts/*/*.*.zip``; both are still written, under their artifacts row.
# 456 -> 457 (owner A, 07.11): the open Low episode of memory-lowered starts, ``state/low_start_episode.json``
# (``ouroboros/context_view_facts.py``); its own row.
# 457 -> 459 (pool-capacity WP5b): the body's dated record of each held run for a parent's wait_task,
# ``state/delegate_observation/<run_id>.json`` and its directory (``ouroboros/delegate_feed.py``); its own row.
# Result-review retained material/restored source views and published kept-service declarations
# share the existing inventory; the combined AST census below pins their union.
# Audited census after function-local isolation, including the pool's two
# delegate_observation paths. The -5/+3 spelling correction retires no writers.
# 464 -> 465 (#3127): ``observability._blob_directory`` returns the CAS directory it prepares once
# per publication, so the scan names ``observability/blobs`` itself (the observability row). The
# directory always existed as each blob's parent; no writer spelling was added or removed.
# 465 -> 466: the vendor program observation adds one named singleton,
# ``state/harness_programs.json`` (``ouroboros/harness_program_facts.py``); its own row.
# 466 -> 467: the legacy private-copy registry's bytes, kept by its startup import as
# ``archive/subagent_worktrees_<sha256>.json`` (``subagent_worktrees.import_legacy_registry``; the records row).
# 467 -> 466: retiring ``generate_evolution_stats`` removes its local export,
# ``task_results/artifacts/*/evolution-*.json``, and that export's sentinel below.
# 466 -> 468: the measurement fold a held store refused is a mark any process sees,
# ``state/subagent_metrics.owed``, and the job's captured ``state/subagent_metrics.taken``
# (``ouroboros/subagent_metrics.py``); their own row.
# 468 -> 470: the accepted wake transition chain, ``state/consciousness_transitions`` and its
# ``<sha256>.json`` links (``ouroboros/consciousness_transitions.py``); its own row.
# 470 -> 471 (T07 part 3): ``projects/*/workpad_history.jsonl``, the workpad's history beside its page
# (``project_facts.project_workpad_history_path``, written by ``memory_texts``); its own row beside the project rows.
# 471 -> 472 (W1): the wake reader names the existing memory/knowledge_history.jsonl directly;
# its inventory row already covers it. No new stored path.
# 472 -> 473: the words a place change removes or replaces, ``state/place_words_history.jsonl``
# (``ouroboros/place_words_history.py``, kept before ``state/places.json`` is written); its own row beside it.
# 473 -> 474: an explicit context inspection retains its ordinary-memory map,
# ``task_results/artifacts/*/source_handles/context_checkpoints/ordinary-memory-*.json``
# (``ouroboros/tools/compact_context.py``, ``_ordinary_memory``); its own row beside the other context checkpoints.
# The owner-wait and exact-pause writers name their checkpoint prefix at the shared serializer.
# 476 -> 478: the retirer of saved states writes ``source_handles/retired_copies.jsonl`` (its own row) and its
# scheduling looks at ``source_handles/working`` (``ouroboros/maintenance_retirement.py``).
# 478 -> 479: the evidence index's damage mark ``observability/packs/.index.sqlite.damaged``, left by a read
# that met the live index unusable or damaged and removed by its rebuild (``ouroboros/evidence_packs.py``,
# ``DAMAGED_MARK``); the existing evidence-pack row names it.
# 479 -> 480: the capture reader also names the existing task artifact workspace.patch.
# 480 -> 479: an immutable artifact copy's name is built by ``immutable_artifact_name`` (``ouroboros/artifacts.py``), no
# longer by an f-string at its writer, so the scan loses the family spelling ``task_results/artifacts/*/*-*``; the writer
# and its ``task_results/artifacts/<id>/**`` row are unchanged.
# 479 -> 480: a closed service's exact private copy, ``observability/service_logs/<sha256>.log``
# (``tools/services._preserve_service_log``); its own row. The local filename owner in ``launch_custody``
# now spells one host and one executor family (plain and launch-bound stems share the same suffixes).
# 480 -> 481: staged session scratch records its source task in handoff.json.
# 481 -> 485: a saved task file the owner releases is moved to a numbered slot under ``released/`` in the task's
# custody staging folder and then in its custody trash folder (``payload_release_state._slot``, #3981); both folders
# already have their row (``state/custody_staging/<id>-<token>/``, ``state/custody_trash/<id>-<token>/``).
# 485 -> 487: the MCP call record ``state/mcp/calls/server-*.json`` and its directory (``ouroboros/mcp_catalog.py``,
# ``record_call`` and the configuration-event remover ``prune_catalogs``); its own row beside the catalogs row.
# 487 -> 488: what Main was last told of broken capabilities, ``state/capability_breakage_main.json``
# (``ouroboros/capability_breakage.py`` ``_keep_main``), so Main's next turn hears a repair.
# 488 -> 490: the subscription census and its refresh request (``ouroboros/subscription_census.py``), each with
# its row.
# 490 -> 491: #4148 adds ``state/skill_grant_receipts.json`` (``skill_grant_follow.py``).
# 491 -> 496: #4196 adds ``state/sign_in``, its ``clients.json``, ``grants`` and
# ``grants/*/*/*.json``, plus ``state/skills/*/sign_in_withdrawn.json``
# (``service_sign_in.py``). PERSISTENCE.md already covers both file families.
# 496 -> 498: call bindings in ``state/extension_late_results/*.json`` and saved API revisions
# in ``state/connection_revisions.json`` (both documented in PERSISTENCE.md).
# 498 -> 504: links to my other Ouroboros (``ouroboros/peer_links.py``): ``state/peer_links.json``, ``state/peer_links``
# and, per link, ``state/peer_links/*/token.json``, answer receipts ``state/peer_links/*/replies/*.json``, standalone
# message receipts ``state/peer_links/*/messages/*.json`` (``_message_receipt_path``) and revocation cleanup's
# ``state/peer_links/*/*`` (``_drop_link_files`` over ``replies`` and ``messages``); two rows.
# 504 -> 506: the replies a link is still owed, ``state/peer_links/*/owed`` and ``state/peer_links/*/owed/*.json``
# (``record_owed``, read back at a start by ``owed_refs``), in the same per-link row.
# 506 -> 508: my messages to a link still unsettled, ``state/peer_links/*/sent`` and ``state/peer_links/*/sent/*.json``
# (``record_sending`` before a send's POST, read back at a start by ``sending_records``), in the same per-link row.
# 508 -> 509: where a skill's sign-in was offered in a conversation, ``state/sign_in/offers.json``
# (``ouroboros/sign_in_offers.py``: ``note`` and ``announce``), its own row.
# 509 -> 513: POSIX letters door dir ``state/peer`` and its ``/tmp/ouroboros-peer-*/*`` fallback (``peer_channel``),
# plus offline channel queue ``state/peer_links/*/queued`` and ``state/peer_links/*/queued/*.json`` (``peer_channel_queue``).
# 513 -> 530: the server-engine writers add remote engine, permission, held-file and workspace-return spellings.
# The mirror spells its run folder and both shelves (final/live) through the tunnel's saved relative root.
# The parameterized workspace capture no longer spells ``delegated_runs/*/*-*`` here: ``_fetch_manifest_files``
# still writes before-<n> and after-<n> under the existing inventory row.
# 530 -> 531: ``archive/*.json``, the legacy bindings file the boot import archived by its digest
# (``store_bindings._archive``, the ``archive/**`` row).
# 531 -> 532: the published review price hint ``state/review_price_table.*.json`` (``review_price``), its own row.
# 532 -> 533: a Reset's built-in landing stamps its staged copy, ``skills/*/.staging/*-*/.seed-origin``
# (``skill_source_install._land_release``), under the existing ``skills/<bucket>/.staging/<name>-<id>`` row.
# 533 -> 534: name the routing journal's compaction hint at its writer
# (``chat_annotations._COMPACTION_NAME``, ``logs/chat_annotations.compaction.json``), its own row.
# 534 -> 535: a brief retains its applied account excerpt beside the private selection.
# 535 -> 536: bounded per-route serving preferences ``state/serving_preferences.json`` (``serving_preferences``).
# 536 -> 538: the packer's two existing name locks, now spelled where their holder is observed for a retry witness:
# ``state/packs_index.lock`` (``evidence_packs``) and a retained child's ``state/packs_sweep.lock``
# (``evidence_packer``); both already stand in the evidence-pack row.
# 538 -> 540: ``state/evidence_enrollments/<hash>.json`` and its folder, a read's index enrollment the held parent
# store refused, recorded and removed by the packing lane (``evidence_packer.drain_enrollments``; evidence-pack row).
# 540 -> 541: the immutable review-menu capture (``context_review_menu._SOURCE_ID``), documented in its own
# persistence row.
# 541 -> 542: pending answers to a particular child Resume, owned by the requesting task drive.
# 542 -> 543: a skill review tool job's receipt ``state/review_ledger/skill_jobs/*`` (``skill_review_history``), its own row.
# 543 -> 544: the already-written CR-faithful ``plan-evidence-exact-*.txt`` view now has its inventory row (#4606).
# 544 -> 545: a Windows channel descriptor ``state/peer/l-*.json`` (``peer_win_endpoint.write_descriptor``), in the
# ``state/peer/`` row.
# 545 -> 544: the bare ``state/peer_links`` was the Files predicate's spelling of that folder (``is_secret_file``), no
# writer; peer state folders are now named by ``peer_link_store._PEER_FOLDERS``. Its writers' paths stay scanned.
# 544 -> 545: the TLS letters door's owner-only identity ``state/peer_tls/door.pem`` (``peer_tls.ensure_identity``).
# 545 -> 548: Windows hosting's ``state/win_hosting.json`` (``win_hosting.save_state``) and its elevated step's
# ``state/win_hosting_stage`` with ``state/win_hosting_stage/*`` (``win_hosting_setup._elevate``).
EXPECTED_SCAN_PATHS = 548

# Scanned paths that must always be present — guards the scanner itself
# against a silent regression that would shrink coverage while keeping counts
# plausible. The constant-named files are the stage-2 sentinels: each one was
# invisible to the scan while non-literal segments collapsed to ``*``.
SENTINELS = frozenset({
    "state/peer",
    "tmp/ouroboros-peer-*/*",
    "state/peer_links/*/queued",
    "state/peer_links/*/queued/*.json",
    "state/remote_engines/_facts/*/*",
    "state/remote_engines/_facts/*/*/final",
    "state/remote_engines/_facts/*/*/live",
    "settings.json",
    "state/state.json",
    "state/sign_in/clients.json",
    "state/sign_in/grants/*/*/*.json",
    "state/queue_snapshot.json",
    "state/process_ledger.jsonl",
    "state/consciousness_observations.jsonl",
    "state/skills/*/review_history.jsonl",
    "logs/events.jsonl",
    "logs/chat.jsonl",
    "memory/identity.md",
    "task_results/artifacts/*",
    "task_results/artifacts/*/source_handles/context_checkpoints/presence-reentry-*.json",
    "task_results/artifacts/*/source_handles/context_checkpoints/presence-transport-queue-*.json",
    "task_results/artifacts/*/source_handles/context_checkpoints/ordinary-memory-*.json",
    "task_results/artifacts/*/source_handles/context_checkpoints/review-menu-*.json",
    "task_trees/*/blackboard.jsonl",
    "uploads",
    # stage-2: names that live in constants, helper returns or f-strings
    "state/claudexor_rotation_provisioning.json",
    "state/harness_programs.json",
    "state/extension_generation.json",
    "state/post_task_evolution_counter.json",
    "state/post_task_evolution_request.json",
    "state/presence_bindings.json",
    "state/request_wire_compatibility.json",
    "state/subagent_last_delegation.json",
    "state/review_continuations/*.json",
    "state/skills/*/repair_admission.json",
    "state/skills/*/auth_token.json",
    "logs/chat_annotations.jsonl",
    "logs/chat_annotations.compaction.json",
    "archive/*.json",
})

# The COMPLETE audited set of paths the scan cannot name, and why. A family
# wildcard proves nothing about any exact file (see ``_seg_match``), so these
# are not "covered" — they are disclosed, one entry per unresolvable spelling,
# and this set is asserted by EQUALITY: a new unresolvable spelling fails here
# until it is either made resolvable (name the segment in a constant) or
# audited in. Every entry below is a parameterized reader/writer over planes
# that DO carry inventory rows.
UNRESOLVED_SPELLINGS = frozenset({
    # `state`/`logs` reached with the file name as a parameter or loop value:
    # delegate_recovery.py (the two stop flags), usage_ledger.py (ledger /
    # quarantine / lock names), gateway/logs.py + memory.py + supervisor/
    # state.py (bounded log tail, rotation helper). ``state/*`` left this set
    # when the per-target payload mutation lock gave the bare ``state`` token
    # a documented resolvable writer.
    "logs/*",
    # skill payload roots resolved from a validated relpath (bucket + name):
    # config.py, contracts/skill_payload_policy.py, skill_payload_binding.py,
    # tools/core.py — the `skills/<source>/<name>/**` row owns them. (`skills/*`
    # itself is named by that row's per-bucket install staging spelling.)
    "skills/*/*",
})

# --- doc parsing -----------------------------------------------------------

_BACKTICK_RE = re.compile(r"`([^`]+)`")
_PLACEHOLDER_RE = re.compile(r"<[^>/]+>")
_BRACES_RE = re.compile(r"\{([^{}]+)\}")


def _expand_braces(token: str) -> list[str]:
    match = _BRACES_RE.search(token)
    if not match:
        return [token]
    head, tail = token[: match.start()], token[match.end():]
    out: list[str] = []
    for option in match.group(1).split(","):
        out.extend(_expand_braces(head + option.strip() + tail))
    return out


def _pattern_tokens(cell: str) -> list[str]:
    tokens: list[str] = []
    for raw in _BACKTICK_RE.findall(cell):
        for piece in raw.split():
            piece = _PLACEHOLDER_RE.sub("*", piece).strip().rstrip("/")
            if not piece or piece in {"+", "("}:
                continue
            tokens.extend(_expand_braces(piece))
    return tokens


def doc_rows(text: str) -> list[list[str]]:
    """Every inventory-table row as its list of first-cell path patterns."""
    rows: list[list[str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("| `"):
            continue
        first_cell = stripped.strip("|").split("|", 1)[0]
        tokens = _pattern_tokens(first_cell)
        if tokens:
            rows.append(tokens)
    return rows


# --- matching --------------------------------------------------------------


def _seg_match(scan_seg: str, pat_seg: str) -> bool:
    """One segment against one row pattern segment.

    A scan segment carrying a wildcard is a FAMILY the scan could not name
    ("some file in state/"), so only a row segment that spells its own
    wildcard may certify it. Letting a literal row absorb it made both
    directions vacuous: ``state/*`` "proved" ``state/state.json`` documented
    and, backwards, kept every exact row alive with no writer behind it.
    """
    if "*" in scan_seg:
        return "*" in pat_seg and (
            fnmatch.fnmatchcase(pat_seg, scan_seg)
            or fnmatch.fnmatchcase(scan_seg, pat_seg)
        )
    return pat_seg == "*" or fnmatch.fnmatchcase(scan_seg, pat_seg)


def _match(scan: list[str], pat: list[str], scan_prefix_ok: bool = True) -> bool:
    """Segment match with multi-segment ``**`` and directional prefix rules.

    A pattern that runs out first always matches: a directory row covers its
    children. A SCAN path that runs out first is directional. Forward
    (``scan_prefix_ok=True``, "is this scanned path documented?") accepts it —
    ``state`` is answered by the deeper rows under ``state/``. Backward
    (``scan_prefix_ok=False``, "does anything still write this row?") refuses
    it: the population contains bare top-level tokens, so accepting a shorter
    scan path let ``state`` keep ANY invented ``state/<name>.json`` row alive
    and the no-stale-rows direction proved nothing. A trailing ``**`` still
    matches zero segments, so ``state/skills/**`` needs depth 2, not 3.
    """
    if not pat:
        return True  # pattern is a prefix: a directory row covers children
    if pat[0] == "**":
        return any(_match(scan[i:], pat[1:], scan_prefix_ok)
                   for i in range(len(scan) + 1))
    if not scan:
        return scan_prefix_ok  # scan path is a prefix: named by a deeper row
    return _seg_match(scan[0], pat[0]) and _match(scan[1:], pat[1:], scan_prefix_ok)


def _covers(scan_path: str, pattern: str, scan_prefix_ok: bool = True) -> bool:
    scan_segs = scan_path.split("/")
    pat_segs = pattern.split("/")
    if _match(scan_segs, pat_segs, scan_prefix_ok):
        return True
    # Bare filename tokens (contain a dot, single segment) also cover a path
    # by basename — the row names the file inside its family directory. Only a
    # NAMED leaf may be matched this way: a wildcard leaf would be certified by
    # any dotted token (``*.lock`` used to answer for every unresolved path).
    if len(pat_segs) == 1 and "." in pat_segs[0] and "*" not in scan_segs[-1]:
        return _seg_match(scan_segs[-1], pat_segs[0])
    return False


# --- tests -----------------------------------------------------------------


def test_scan_is_populated_and_pinned():
    paths = scan_data_paths()
    assert "uploads/views/*_*" in paths, "the shared original-retention writer must remain scanned"
    missing_sentinels = sorted(SENTINELS - paths)
    assert not missing_sentinels, (
        f"scanner regressed — sentinel paths vanished: {missing_sentinels}"
    )
    assert len(paths) == EXPECTED_SCAN_PATHS, (
        f"distinct data-relative paths changed: {len(paths)} != {EXPECTED_SCAN_PATHS}. "
        "A new/removed writer path must land together with its PERSISTENCE.md "
        f"row and this pin. Full set:\n" + "\n".join(sorted(paths))
    )


def test_skill_cache_paths_keep_their_actual_state_owner():
    paths = scan_data_paths()
    assert {"state/skills/*/go", "state/skills/*/go-cache", "state/skills/*/dependency_cache"} <= paths
    assert "go" not in paths and "go-cache" not in paths


def test_every_scanned_path_has_an_inventory_row():
    """Every path the scan can NAME has a row; the rest is audited, not assumed."""
    text = DOC.read_text(encoding="utf-8")
    patterns = [token for row in doc_rows(text) for token in row]
    assert patterns, "PERSISTENCE.md inventory tables not found"
    uncovered = {
        path for path in scan_data_paths()
        if not any(_covers(path, pattern) for pattern in patterns)
    }
    undocumented = sorted(uncovered - UNRESOLVED_SPELLINGS)
    assert not undocumented, (
        "data/-relative paths written by the runtime but absent from "
        f"docs/PERSISTENCE.md: {undocumented}"
    )
    resolved = sorted(UNRESOLVED_SPELLINGS - uncovered)
    assert not resolved, (
        "these spellings are no longer unresolvable-and-uncovered — drop them "
        f"from UNRESOLVED_SPELLINGS: {resolved}"
    )


# Rows the backward check must NOT demand a scanned writer for, each with its
# audited reason: the old plane has no current writer, or its maintenance
# resolves the name only at runtime. Asserted by equality below, so an entry that acquires a
# scanned writer (or a row that quietly loses one) surfaces.
STALE_ROW_EXEMPTIONS = frozenset({
    # PERSISTENCE.md documents this plane as an orphan of a removed feature:
    # "none in this tree ... nothing reads or recreates it". Confirmed by grep —
    # the string `project_source_locks` appears in no .py file.
    "state/project_source_locks",
    # The retired compactor's archive: "none since the usage store" — kept as
    # evidence, read only by the explicit history audit (model_send_seal).
    "archive/usage_ledger/segment_*.jsonl",
    # The retired task acceptance's request-source snapshots: the row states no
    # live writer (``review_source_closure.retain_review_request_sources`` left
    # with the acceptance machine); old snapshots are still read
    # (``review_source_closure._owned_attachment_path`` during child-ref promotion,
    # ``delegate_registration_policy.minted_root``).
    "task_results/artifacts/*/source_handles/review_inputs",
    # The retired plan-review engine's author snapshots: no writer left (f468e560), while
    # ``tools/plan_author_history.py`` still reads earlier author lineage (the same row).
    "task_results/artifacts/*/source_handles/context_checkpoints/plan-author-*-*.json",
    # The row states no writer in this tree: the automatic post-task reflection and
    # its routed store (``ouroboros/reflection.py``) are gone. The history is still
    # read (``journal_read(source='reflections')``, ``read_file``), and server.py
    # rotates it through ``rotate_jsonl_log_if_needed``, which takes the name as a
    # parameter the scan does not resolve.
    "logs/task_reflections.jsonl",
    # Live writers the scan cannot root: ``knowledge_versions.claim_record_path`` and ``_held_version_path`` build
    # ``shelf.parent / "knowledge_note_records" | "knowledge_held_versions"`` from the shelf they are handed. Every
    # writing call site hands them the global shelf: ``prepare_claim_write`` takes a record path only for
    # ``address.scope == "global"`` (a project note's claims hold nowhere), ``held_notes._entry`` retains versions
    # of global notes alone, and ``held_write`` writes only into a folder that retention already made.
    "memory/knowledge_note_records/*.json",
    "memory/knowledge_held_versions/*",
})


def stale_rows(text: str, paths=None) -> list[str]:
    """Inventory rows for which no scanned path reaches the row's own depth."""
    paths = scan_data_paths() if paths is None else paths
    return [
        row[0] for row in doc_rows(text)
        if not any(_covers(path, token, scan_prefix_ok=False)
                   for token in row for path in paths)
    ]


def _actor_sources(root=REPO):
    from ouroboros.artifacts import _SOURCE_HANDLE_CATEGORIES

    return source_scan(root, _SOURCE_HANDLE_CATEGORIES)


def _inventory_stale_rows(text, paths, scan):
    # Only for exact actor-source names: the generic path scan can keep them
    # alive via another writer, a reader, or an unrelated sibling in the cell.
    def actor_file(path):
        folder, _, leaf = path.removeprefix(STORE + "/").partition("/")
        return path.startswith(STORE + "/") and folder in scan.categories and leaf

    _, named = store_rows(text, scan.categories)
    backed, _ = match_rows(named, file_kinds(scan.writes))
    return {path for path in stale_rows(text, paths) if not actor_file(path)} | {
        f"{STORE}/{shape}" for shape in named - backed
    }


def test_every_inventory_row_is_still_real():
    """No row survives without a scanned path behind it.

    The backward direction drops the forward direction's scan-prefix rule: a
    scan path SHORTER than the row must not certify it, or every exact row is
    kept alive by the bare top-level token (``state``, ``logs``, ``skills``,
    ``archive``, …) the scan also produces — which is what made this check
    vacuous. ``test_a_fabricated_inventory_row_is_caught_as_stale`` is the
    mutant that proves it bites now.

    Making it bite cost two resolution facts and one exemption. The stdlib
    rotating handlers (`logs/server.log`, `logs/launcher.log`) and the
    oversized-task-text sink (`logs/tasks/*`) were resolved instead of
    exempted — a real writer must be SEEN, not excused. The exempted rows are
    named in ``STALE_ROW_EXEMPTIONS`` with their reasons. A plane that acquires
    a scanned writer must leave those exemptions.
    """
    text = DOC.read_text(encoding="utf-8")
    stale = _inventory_stale_rows(text, scan_data_paths(), _actor_sources())
    assert not set(stale) - STALE_ROW_EXEMPTIONS, (
        "PERSISTENCE.md rows no scanned writer path matches (stale?): "
        f"{sorted(set(stale) - STALE_ROW_EXEMPTIONS)}"
    )
    acquired = sorted(STALE_ROW_EXEMPTIONS - set(stale))
    assert not acquired, (
        "these rows have an in-tree writer now — drop them from "
        f"STALE_ROW_EXEMPTIONS: {acquired}"
    )


def test_a_fabricated_inventory_row_is_caught_as_stale():
    """A row for a file nothing writes must be reported, not absorbed.

    The scan population contains bare top-level tokens, and the forward
    matcher lets a SHORTER scan path count as "named by a deeper row" — so
    ``state`` used to certify any invented ``state/<anything>.json`` row and
    the no-stale-rows direction proved nothing at all.
    """
    text = DOC.read_text(encoding="utf-8")
    fabricated = "state/does_not_exist.json"
    mutant = text + (
        f"\n| `{fabricated}` | fabricated writer | none | none | none |\n"
    )
    paths, scan = scan_data_paths(), _actor_sources()
    assert _inventory_stale_rows(mutant, paths, scan) - STALE_ROW_EXEMPTIONS == {fabricated}
    # ... and the honest document adds nothing beyond its audited exemption.
    assert not _inventory_stale_rows(text, paths, scan) - STALE_ROW_EXEMPTIONS


# --- red-first pins (stage-2 fix wave, lane persistence-inventory) ----------


def test_constant_named_durable_files_are_visible_to_the_scan():
    """A durable file whose NAME lives in a module constant must be scanned.

    Collapsing every non-literal segment to ``*`` hid whole entities from the
    forward check: the name is a compile-time constant, so the scan can and
    must resolve it.
    """
    paths = scan_data_paths()
    hidden = sorted(p for p in (
        "state/claudexor_rotation_provisioning.json",
        "state/harness_programs.json",
        "state/extension_generation.json",
        "state/post_task_evolution_counter.json",
        "state/post_task_evolution_request.json",
        "state/presence_bindings.json",
        "state/request_wire_compatibility.json",
        "state/subagent_last_delegation.json",
        "logs/chat_annotations.jsonl",
    ) if p not in paths)
    assert not hidden, f"constant-named durable files invisible to the scan: {hidden}"


def test_unresolved_wildcard_never_certifies_an_exact_row():
    """An unresolved scan segment is a FAMILY, never proof about a NAME.

    ``state/*`` means "some file in state/ the scan could not name"; letting it
    match the exact row ``state/state.json`` made both directions of the
    contract vacuous — the wildcard absorbed every literal row.
    """
    assert not _covers("state/*", "state/state.json")
    assert not _covers("state/skills/*/*", "state/skills/*/review.json")
    # Family patterns still certify family scans (both spell the wildcard).
    assert _covers("state/*", "state/*")
    assert _covers("task_results/*", "task_results/*.json")


def test_parent_of_a_helper_returned_path_is_a_named_root(tmp_path):
    """``<helper>().parent / "name"`` is a NAMED plane, not an unrooted leaf.

    The parent of a path the scan already resolved is a fact the source states,
    so a sibling written through it must enter the population under its own
    name. The live writer that first exposed this (the acceptance api-fallback
    record beside ``state/reviewer_slot_last_execution.json``) was retired with
    the acceptance-rows decision, so the mechanism is pinned on a synthetic
    module shaped exactly like that writer — while the base stayed unresolved,
    such a durable record was invisible to the forward check and held no
    inventory row.
    """
    module = tmp_path / "ouroboros" / "synthetic_writer.py"
    module.parent.mkdir(parents=True)
    module.write_text(
        "import pathlib\n"
        "\n"
        "def _last_execution_path(drive_root):\n"
        '    return pathlib.Path(drive_root) / "state" / "reviewer_slot_last_execution.json"\n'
        "\n"
        "def record_sibling(drive_root, payload):\n"
        '    path = _last_execution_path(drive_root).parent / "sibling_disclosure.json"\n'
        '    path.write_text(payload, encoding="utf-8")\n',
        encoding="utf-8",
    )
    paths = scan_data_paths(tmp_path)
    assert "state/reviewer_slot_last_execution.json" in paths
    assert "state/sibling_disclosure.json" in paths

def test_no_parameter_rooted_spelling_lands_at_the_data_ROOT():
    """A path whose root came in as a parameter must not read as top-level.

    ``state_dir`` matches ``DATA_ROOT_MARKERS``, so a chain hanging off it is
    correctly seen as data-relative but WRONGLY placed at the data root:
    ``uninstalled.json`` and the ``__extension_imports/*-*`` family are
    per-skill state under ``state/skills/<name>/``. At the root they were
    certified by the basename / bare-token fallbacks — covered by accident,
    documented nowhere they actually live. Every such spelling belongs in
    ``SUBROOT_ALIASES`` with its call-site audit.
    """
    misrooted = sorted(
        path for path in scan_data_paths()
        if path.split("/")[0] in {"uninstalled.json", "__extension_imports"}
    )
    assert not misrooted, f"parameter-rooted spellings left at the data root: {misrooted}"


def test_resolved_observability_root_matches_real_writer_outputs(tmp_path):
    """Canonical root spelling must not turn blobs/calls into data-root stores."""
    from ouroboros import observability

    root = tmp_path / "data"
    call = observability.persist_call(root, task_id="inventory", call_id="call",
                                      call_type="llm_response", payload={"answer": "retained"})
    manifest = observability.read_call_manifest_ref(root, call["manifest_ref"], task_id="inventory")
    assert observability.read_blob_ref(root, manifest["full_payload_ref"]) == {"answer": "retained"}
    paths = scan_data_paths()
    for ref in (call["manifest_ref"], manifest["full_payload_ref"]):
        relative = pathlib.Path(ref["path"]).relative_to(root.resolve()).as_posix()
        assert relative.startswith("observability/")
        assert any(fnmatch.fnmatchcase(relative, path) for path in paths)
    assert {"observability/blobs/*.*.gz", "observability/calls/*/*.json",
            "observability/calls/*/*.model_send_violation.json", "observability/salvaged/*.txt"} <= paths
    assert not any(path.startswith(("blobs/", "calls/")) for path in paths)


def test_pure_resolved_store_helper_keeps_its_prefix(tmp_path):
    """Read-only root helpers need no mkdir; opaque locators declare no store."""
    module = tmp_path / "ouroboros" / "synthetic_writer.py"
    module.parent.mkdir(parents=True)
    module.write_text(
        "from pathlib import Path\n"
        "def store_root(data_dir):\n"
        "    return (Path(data_dir) / 'observability').resolve(strict=False)\n"
        "def writer(data_dir):\n"
        "    return store_root(data_dir) / 'blobs' / 'known.gz'\n"
        "def reader(locator):\n"
        "    return Path(locator).resolve() / 'unknown.json'\n"
        "def relative_reader(locator, relative):\n"
        "    root = (Path(locator) / 'observability').resolve()\n"
        "    return root / relative\n",
        encoding="utf-8",
    )
    paths = scan_data_paths(tmp_path)
    assert "observability/blobs/known.gz" in paths
    assert "observability/*" not in paths
    assert not any(path.startswith("blobs/") or path.endswith("unknown.json") for path in paths)


def test_literal_source_handle_calls_match_real_writer_outputs(tmp_path):
    """Call-site names match real writes, including sanitized/capped extensions."""
    from ouroboros.artifacts import read_actor_source_bytes, store_actor_source_bytes

    cases = [
        {"category": " context_checkpoints ", "source_id": " .queue / Ω * .", "extension": ".j-s_o+n"},
        {"category": "tool_results", "source_id": "inventory-tool", "extension": "abcdefghijklmnop"},
        {"category": "context_checkpoints", "source_id": "...", "extension": "!"},
        {"category": "context_checkpoints", "source_id": "presence-transport-queue", "extension": "json"},
    ]
    module = tmp_path / "ouroboros" / "synthetic_writer.py"
    module.parent.mkdir(parents=True)
    source = "from ouroboros.artifacts import store_actor_source_bytes\n"
    calls = []
    for index, args in enumerate(cases):
        source += "".join(f"{key.upper()}_{index} = {value!r}\n" for key, value in args.items())
        calls.append(
            f"def write_{index}(root):\n"
            f'    return store_actor_source_bytes(root, "inventory", category=CATEGORY_{index}, '
            f'source_id=SOURCE_ID_{index}, extension=EXTENSION_{index}, data=b"retained")\n'
        )
    constants = module.with_name("source_constants.py")
    constants.write_text(source, encoding="utf-8")
    source = "from ouroboros.source_constants import CATEGORY_0 as IMPORTED_CATEGORY\n" + source
    calls[0] = calls[0].replace("category=CATEGORY_0", "category=IMPORTED_CATEGORY")
    module.write_text(source + "".join(calls), encoding="utf-8")
    paths = scan_data_paths(tmp_path)
    assert len(paths) == len(cases)
    root = tmp_path / "data"
    for args in cases:
        ref = store_actor_source_bytes(root, "inventory", data=b"retained", **args)
        assert read_actor_source_bytes(root, "inventory", ref) == b"retained"
        relative = f'task_results/artifacts/inventory/{ref["path"]}'
        assert any(fnmatch.fnmatchcase(relative, path) for path in paths), (relative, paths)

    queue_path = "task_results/artifacts/*/source_handles/context_checkpoints/presence-transport-queue-*.json"
    row = f"| `{queue_path}` | writer | schema | retained | loss |\n"
    assert queue_path in paths and stale_rows(row, paths) == []
    # Removing just this writer must stale its exact row even while sibling
    # source stores remain. Reparse because the fixture source has changed.
    module.write_text(source + "".join(calls[:-1]), encoding="utf-8")
    assert stale_rows(row, _PathResolver(tmp_path).paths()) == [queue_path]


def test_dynamic_source_handle_arguments_do_not_certify_named_rows(tmp_path):
    module = tmp_path / "ouroboros" / "synthetic_writer.py"
    module.parent.mkdir(parents=True)
    module.with_name("foreign_constants.py").write_text(
        'DYNAMIC_ID = "presence-transport-queue"\n'
        'REBOUND_ID = "presence-transport-queue"\n'
        'UNKNOWN_ID = "presence-transport-queue"\n', encoding="utf-8")
    module.write_text(
        'from ouroboros.foreign_constants import DYNAMIC_ID\n'
        'from ouroboros.missing_module import UNKNOWN_ID\n'
        'CATEGORY = "context_checkpoints"\n'
        'DYNAMIC_ID = f"queue-{unknown}"\n'
        'REBOUND_ID = "first"\nREBOUND_ID = "second"\n'
        'CONDITIONAL_ID = "presence-transport-queue"\nif unknown:\n    CONDITIONAL_ID = unknown\n'
        'SHADOWED_ID = "presence-transport-queue"\n'
        'def write(root, source_id, category, extension, SHADOWED_ID):\n'
        '    store_actor_source_bytes(root, "inventory", category=CATEGORY, source_id=source_id, extension="json")\n'
        '    store_actor_source_bytes(root, "inventory", category=CATEGORY, source_id=DYNAMIC_ID, extension="json")\n'
        '    store_actor_source_bytes(root, "inventory", category=CATEGORY, source_id=f"queue-{source_id}", extension="json")\n'
        '    store_actor_source_bytes(root, "inventory", category=CATEGORY, source_id=REBOUND_ID, extension="json")\n'
        '    store_actor_source_bytes(root, "inventory", category=CATEGORY, source_id=CONDITIONAL_ID, extension="json")\n'
        '    store_actor_source_bytes(root, "inventory", category=CATEGORY, source_id=UNKNOWN_ID, extension="json")\n'
        '    store_actor_source_bytes(root, "inventory", category=CATEGORY, source_id=SHADOWED_ID, extension="json")\n'
        '    store_actor_source_bytes(root, "inventory", category=category, source_id="queue", extension="json")\n'
        '    store_actor_source_bytes(root, "inventory", category=CATEGORY, source_id="queue", extension=extension)\n'
        '    store_actor_source_bytes(root, "inventory", category="invalid", source_id="queue", extension="json")\n',
        encoding="utf-8",
    )
    assert scan_data_paths(tmp_path) == frozenset()


def test_live_call_evidence_replaces_unused_probe_artifacts():
    paths = scan_data_paths()
    assert "state/skills/.*-extension-imports.lock" in paths
    assert ".*-extension-imports.lock" not in paths
    assert "task_results/artifacts/*/conversation-wire.jsonl" in paths
    assert not any("/realtime-wire.jsonl" in path or "/realtime-prepared-" in path for path in paths)


def test_function_constants_and_parameters_do_not_rename_other_writers(tmp_path):
    """The returned census follows each function's own bindings, including nested helpers."""
    module = tmp_path / 'ouroboros' / 'synthetic_writer.py'
    module.parent.mkdir(parents=True)
    module.write_text(
        "from pathlib import Path\n"
        "LEAF = 'module.json'\n"
        "def unrelated(task, digest):\n"
        "    relative = f'.review-drive/{task}/{digest}.txt'\n"
        "    LEAF = 'unrelated.json'\n"
        "def constant(data_dir):\n"
        "    return Path(data_dir) / 'state' / LEAF\n"
        "def class_scope(data_dir):\n"
        "    class Holder:\n"
        "        LEAF = 'wrong-class.json'\n"
        "    return Path(data_dir) / 'state' / LEAF\n"
        "def dynamic(data_dir, relative):\n"
        "    return Path(data_dir) / 'uploads' / relative\n"
        "def positional(data_dir, LEAF, /):\n"
        "    return Path(data_dir) / 'state' / LEAF\n"
        "def keyword(data_dir, *, LEAF):\n"
        "    return Path(data_dir) / 'uploads' / LEAF\n"
        "def local(data_dir):\n"
        "    relative = 'payload.json'\n"
        "    return Path(data_dir) / 'state' / relative\n"
        "def downstream(data_dir):\n"
        "    return local(data_dir) / 'child.json'\n"
        "def outer(data_dir):\n"
        "    LEAF = 'outer.json'\n"
        "    def inner(data_dir):\n"
        "        LEAF = 'inner.json'\n"
        "        return Path(data_dir) / 'state' / LEAF\n"
        "    return Path(data_dir) / 'state' / LEAF\n",
        encoding='utf-8')
    assert scan_data_paths(tmp_path) == frozenset({
        'state/module.json', 'state/*', 'uploads/*', 'state/payload.json',
        'state/outer.json', 'state/inner.json', 'state/payload.json/child.json'})


def test_an_enclosing_binding_is_unknown_never_the_module_literal(tmp_path):
    """A nested function reads ``LEAF`` from the function around it (through a
    class body too), so the module's literal names no file here; the scan says
    unknown. The same holds for an exact source-store argument."""
    module = tmp_path / 'ouroboros' / 'synthetic_writer.py'
    module.parent.mkdir(parents=True)
    module.write_text(
        "from pathlib import Path\n"
        "LEAF = 'wrong.json'\n"
        "SOURCE = 'presence-transport-queue'\n"
        "def outer(data_dir, root, source):\n"
        "    LEAF = 'right.json'\n"
        "    SOURCE = source\n"
        "    def inner():\n"
        "        return Path(data_dir) / 'state' / LEAF\n"
        "    def deeper():\n"
        "        class Holder:\n"
        "            def method(self):\n"
        "                return Path(data_dir) / 'logs' / LEAF\n"
        "        return Holder\n"
        "    def store():\n"
        "        store_actor_source_bytes(root, 'inventory', category='context_checkpoints',\n"
        "                                 source_id=SOURCE, extension='json')\n"
        "    return inner, deeper, store\n",
        encoding='utf-8')
    assert scan_data_paths(tmp_path) == frozenset({'state/*', 'logs/*'})


def test_wait_and_pause_source_prefixes_have_lifetime_rows():
    for name in ("owner_wait", "budget_pause"):
        tree = ast.parse((REPO / "ouroboros" / (name + ".py")).read_text(encoding="utf-8"))
        prefixes = [node.args[2].left.value for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name) and node.func.id == "store_continuation_source"]
        assert prefixes
        for prefix in prefixes:
            assert any("/context_checkpoints/" + prefix in line.split("|")[1]
                       and "[disposable: ouroboros.saved_state_retirement.prune_worked_copies]" in line
                       for line in DOC.read_text(encoding="utf-8").splitlines() if line.startswith("|"))

    for term in ("park_task", "cause", "auto_resume", "resume_policy", "authority_notice_registered", "selection_door"):
        assert f"`{term}`" in next(line for line in DOC.read_text(encoding="utf-8").splitlines() if line.startswith("| task documents:"))
    for line in DOC.read_text(encoding="utf-8").splitlines():
        if "/context_checkpoints/" in line and ("owner-wait-" in line or "budget-pause-" in line):
            assert "prune_worked_copies" in line, "a saved state's row names the step that retires it"


# Exact actor-source files and the coarse data-path scan answer different questions.
# The latter still owns the population pin and storage planes outside the actor writer.
# Structural descendants already described by their container row, not arbitrary files.
_STORE_CONTAINER_GLOBS = {
    "delegated_readonly_inputs/*": "delegated_readonly_inputs",
    "working": "working/working_checkpoint-a*.json",
    "working/*.json": "working/working_checkpoint-a*.json",
}


def _missing_store_paths(paths, planes, categories):
    missing = set()
    for path in paths:
        if not path.startswith(STORE + "/"):
            continue
        relative = path.removeprefix(STORE + "/")
        folder = relative.partition("/")[0]
        if folder in categories or relative in {"*", "*/*.stream"}:
            continue  # actor writers / the existing streaming scratch plane
        if relative not in planes and _STORE_CONTAINER_GLOBS.get(relative) not in planes:
            missing.add(relative)
    return missing


def test_actor_source_kinds_have_their_own_retention_row_or_known_debt():
    from tests._persistence_source_kinds import UNROWED_SOURCE_KINDS

    scan = _actor_sources()
    planes, named = store_rows(DOC.read_text(encoding="utf-8"), scan.categories)
    _, missing = match_rows(named, file_kinds(scan.writes))
    findings = sorted(scan.findings) + debt_findings(missing, UNROWED_SOURCE_KINDS)
    findings.extend(f"give {STORE}/{path} a store row (the task's catch-all is not a row for it)"
                    for path in sorted(_missing_store_paths(scan_data_paths(), planes, scan.categories)))
    assert not findings, "\n".join(findings)


def _source_fixture(root, body, module="fixture"):
    path = root / "ouroboros" / f"{module}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    if body is not None:
        path.write_text("from ouroboros.artifacts import store_actor_source_bytes as put\n" + body, encoding="utf-8")
    return _actor_sources(root)


_STORE_TABLE = (
    "| Path | Writer | Retention |\n|---|---|---|\n"
    "| `task_results/artifacts/<task>/**` | tasks | [record] |\n"
    "| `task_results/artifacts/<task>/source_handles/tool_results` | sources | [record] |\n"
    "| `task_results/artifacts/<task>/source_handles/context_checkpoints` | sources | [record] |\n"
)


def _store_row(path, *, left="", right="", retention="[record]"):
    return f"| {left}`{STORE}/{path}`{right} | fixture | {retention} |\n"


@pytest.mark.parametrize(("folder", "name", "extension", "row", "wrong", "module", "function"), [
    ("tool_results", "f'example-{key}-{artifact}'", "zip", "example-<key>-<artifact>-<sha256>.zip",
     "example-<key>-<artifact>x-<sha256>.zip", "fixture", "produce"),
    ("tool_results", "key + '.producer'", "txt", "<call>.producer-<sha256>.txt",
     "<call>.producer-<sha256>.json", "fixture", "produce"),
    ("context_checkpoints", "key", "json", "<receipt>-<sha256>.json",
     "<digest>-<sha256>.json", "loop_round_limits", "_run_authored_context_view"),
])
def test_store_row_is_live_exactly_as_long_as_its_writer(tmp_path, folder, name, extension, row, wrong,
                                                     module, function):
    body = (f"def {function}(root, task, key, artifact):\n"
            f"    put(root, task, category={folder!r}, source_id={name}, data=b'', extension={extension!r})\n")
    scan = _source_fixture(tmp_path / "live", body, module)
    kinds = file_kinds(scan.writes)
    assert len(kinds) == 1 and not scan.findings
    kind, producers = next(iter(kinds.items()))
    debt = {(kind, producer) for producer in producers}
    paths = {f"{STORE}/{folder}/unrelated-*.{extension}" for folder in scan.categories}
    paths.add(f"{STORE}/{kind}")  # a retained reader may still spell the removed producer's name
    _, bare = store_rows(_STORE_TABLE, scan.categories)
    _, owing = match_rows(bare, kinds)
    assert debt_findings(owing, frozenset()) and not debt_findings(owing, debt)
    good = _STORE_TABLE + _store_row(f"{folder}/{row}", left="Retained: ")
    assert not _inventory_stale_rows(good, paths, scan)
    _, domains = store_rows(good, scan.categories)
    _, paid = match_rows(domains, kinds)
    assert not paid and not debt_findings(paid, frozenset())
    assert debt_findings(paid, debt)[0].startswith("drop or update paid/retired debt")

    # A valid sibling in the same cell doesn't justify the first, wrong filename.
    bad = _STORE_TABLE + _store_row(f"{folder}/{wrong}", right=f" beside `{STORE}/{folder}/{row}`")
    assert len(_inventory_stale_rows(bad, paths, scan)) == 1
    gone = _source_fixture(tmp_path / "gone", "def read(target):\n    return target.read_bytes()\n", module)
    assert _inventory_stale_rows(good, paths, gone) == {f"{STORE}/{kind}"}
    assert not _inventory_stale_rows(_STORE_TABLE, paths, gone)
    # A bare container's Writer cell names files only by their digest form, in both directions.
    listed = _STORE_TABLE + f"| `{STORE}/{folder}` | `fixture.produce` writes its file: `{row}` | [record] |\n"
    assert not _inventory_stale_rows(listed, paths, scan)
    assert not match_rows(store_rows(listed, scan.categories)[1], kinds)[1]
    assert _inventory_stale_rows(listed, paths, gone) == {f"{STORE}/{kind}"}
    example = _STORE_TABLE + f"| `{STORE}/{folder}` | `fixture.produce`; for example `{row}` | [record] |\n"
    assert match_rows(store_rows(example, scan.categories)[1], kinds)[1]  # an example certifies nothing
    assert not _inventory_stale_rows(example, paths, gone)


def test_store_scan_preserves_legacy_loop_pairs_and_actual_filenames(tmp_path):
    from ouroboros.artifacts import actor_source_reference

    scan = _source_fixture(tmp_path, '''
SOURCES = (("blocks", "json"), ("meta", "json"), ("flat", "md"))
def produce(root, task):
    for name, extension in SOURCES:
        put(root, task, category="context_checkpoints", source_id="legacy_" + name,
            data=b"", extension=extension)
    for name in ("unreadable", "cursor"):
        print(name)
''')
    observed = {leaf for _, leaf, _ in scan.writes}
    expected = {"legacy_blocks-*.json", "legacy_flat-*.md", "legacy_meta-*.json"}
    assert observed == expected and not scan.findings
    for shape in expected:
        source_id, extension = shape.split("-*.")
        ref = actor_source_reference(category="context_checkpoints", source_id=source_id, extension=extension,
                                     data=b"", measured={"size": 0, "sha256": "0" * 64})
        assert ref["path"].rsplit("/", 1)[-1] == shape.replace("*", "0" * 64)


def test_store_rows_cannot_inherit_a_shorter_or_example_shape(tmp_path):
    (tmp_path / "ouroboros").mkdir()
    (tmp_path / "ouroboros" / "constants.py").write_text(
        "from ouroboros.artifacts import store_actor_source_bytes\n"
        'FOCUS_DIR = "source_handles/context_checkpoints"\n'
        'FOCUS_PREFIX = "focus_source_"\n'
        'REBOUND = "leaked-a"\nREBOUND = "leaked-b"\n'
        'DYNAMIC = f"leaked-{unknown}"\n',
        encoding="utf-8",
    )
    (tmp_path / "ouroboros" / "unindexed.py").write_text('UNINDEXED = "leaked-unindexed"\n', encoding="utf-8")
    scan = _source_fixture(tmp_path, '''
import pathlib
from ouroboros.constants import DYNAMIC, FOCUS_DIR, FOCUS_PREFIX, REBOUND
from ouroboros.unindexed import UNINDEXED
def produce(root, task, ident):
    bundle = dict(category="context_checkpoints", source_id="owner-wait-" + ident, data=b"", extension="json")
    bundle.update(data=b"payload only")
    put(root, task, **bundle)
    part = "export-" + ident
    put(root, task, category="context_checkpoints", source_id="owner-wait-" + part, data=b"", extension="json")
    put(root, task, category=pathlib.PurePosixPath(FOCUS_DIR).name,
        source_id=f"{FOCUS_PREFIX}{ident}", data=b"", extension="md")
    name = "owner-wait-" + ident
    name += "-later"
    for opaque in (name, REBOUND, DYNAMIC, UNINDEXED, pathlib.PurePosixPath(ident).name):
        put(root, task, category="context_checkpoints", source_id=opaque, data=b"", extension="json")
''')
    kinds = file_kinds(scan.writes)
    assert not scan.findings
    good = _store_row("context_checkpoints/owner-wait-<id>-<sha256>.json")
    not_a_row = ("\n| Example | Notes |\n|---|---|\n"
                 f"| `{STORE}/context_checkpoints/owner-wait-export-<id>-<sha256>.json` | sample |\n")
    _, names = store_rows(_STORE_TABLE + good + not_a_row, scan.categories)
    _, missing = match_rows(names, kinds)
    # An unmodelled rebinding is an unknown name, never the documented first binding.
    assert set(missing) == {
        "context_checkpoints/owner-wait-export-*-*.json",
        "context_checkpoints/focus_source_*-*.md",
        "context_checkpoints/*-*.json",
    }
    real = (
        _store_row("context_checkpoints/owner-wait-export-<id>-<sha256>.json")
        + _store_row("context_checkpoints/focus_source_<reader>-<sha256>.md")
    )
    _, repaired = store_rows(_STORE_TABLE + good + real, scan.categories)
    assert set(match_rows(repaired, kinds)[1]) == {"context_checkpoints/*-*.json"}
    bad = _source_fixture(
        tmp_path / "bad",
        "import pathlib\ndef f(r, t, d):\n"
        "    put(r, t, category=pathlib.PurePosixPath(d).name, source_id='x', data=b'', extension='md')\n",
    )
    assert any("unknown source folder" in item for item in bad.findings)
    # A container for bundled inputs cannot certify an unrelated leaf.
    raw = {f"{STORE}/delegated_readonly_inputs/another.bin"}
    planes, _ = store_rows(_STORE_TABLE + _store_row("delegated_readonly_inputs"), scan.categories)
    assert _missing_store_paths(raw, planes, scan.categories) == {"delegated_readonly_inputs/another.bin"}
    planes, _ = store_rows(_STORE_TABLE + _store_row("delegated_readonly_inputs/another.bin"), scan.categories)
    assert not _missing_store_paths(raw, planes, scan.categories)


def test_a_bare_relative_import_rebinds_a_writer_name_like_any_import(tmp_path):
    """A top package's ``from . import other as put`` names no scanned module, yet it
    replaces ``put`` like any import; the writer imported after it is called again."""
    call = "def f(r, t):\n    put(r, t, category='context_checkpoints', source_id='kept', data=b'', extension='json')\n"
    replaced = _source_fixture(tmp_path / "replaced", "from . import other as put\n" + call, "__init__")
    assert not replaced.writes and not replaced.findings
    restored = _source_fixture(tmp_path / "restored", "from . import other as put\n"
                               "from ouroboros.artifacts import store_actor_source_bytes as put\n" + call, "__init__")
    assert restored.writes == {("context_checkpoints", "kept-*.json", "ouroboros.f")} and not restored.findings


def test_a_name_bound_again_names_no_imported_literal_or_folder(tmp_path):
    """A single ``from`` import names the file, and ``import pathlib`` still gives the folder.
    A plain ``import`` binds a module, never the package's string of that name, even beside a
    ``from`` import. Unpacking a name (where it is used, where it is defined, or locally) or
    importing it again as another object leaves its literal or ``pathlib.PurePosixPath`` unknown."""
    (tmp_path / "ouroboros" / "parts").mkdir(parents=True)
    (tmp_path / "ouroboros" / "constants.py").write_text(
        "from ouroboros.artifacts import store_actor_source_bytes\n"
        "FOLDER = 'source_handles/context_checkpoints'\nPREFIX = 'imported'\n"
        "REBOUND = 'imported'\nREBOUND, _ = pair\n", encoding="utf-8")
    (tmp_path / "ouroboros" / "parts" / "label.py").write_text("", encoding="utf-8")
    (tmp_path / "ouroboros" / "parts" / "__init__.py").write_text(
        "from ouroboros.artifacts import store_actor_source_bytes\nlabel = 'not-the-module'\n", encoding="utf-8")
    scan = _source_fixture(tmp_path, '''
import pathlib
import ouroboros.parts.label as label
from ouroboros.parts import label as mixed
import ouroboros.parts.label as mixed
import ouroboros.lookalike as paths
import pathlib as paths
from pathlib import PurePosixPath
from ouroboros.lookalike import Path as Later
from pathlib import PurePosixPath as Later
from ouroboros.constants import FOLDER, PREFIX, REBOUND
from ouroboros.constants import PREFIX as UNPACKED
UNPACKED, _ = pair
def single(r, t):
    put(r, t, category=PurePosixPath(FOLDER).name, source_id=PREFIX, data=b"", extension="json")
    put(r, t, category=pathlib.PurePosixPath(FOLDER).name, source_id="module", data=b"", extension="json")
def unpacked_here(r, t):
    put(r, t, category="context_checkpoints", source_id=UNPACKED, data=b"", extension="json")
def unpacked_there(r, t):
    put(r, t, category="context_checkpoints", source_id=REBOUND, data=b"", extension="json")
def unpacked_locally(r, t, pair):
    PREFIX, _ = pair
    put(r, t, category="context_checkpoints", source_id=PREFIX, data=b"", extension="json")
def plain_import(r, t):
    put(r, t, category="context_checkpoints", source_id=f"{label}", data=b"", extension="json")
def mixed_import(r, t):
    put(r, t, category="context_checkpoints", source_id=mixed, data=b"", extension="json")
def later(r, t):
    put(r, t, category=Later(FOLDER).name, source_id="later", data=b"", extension="json")
def later_module(r, t):
    put(r, t, category=paths.PurePosixPath(FOLDER).name, source_id="later", data=b"", extension="json")
''')
    single = "ouroboros.fixture.single"
    assert scan.writes == {
        ("context_checkpoints", "imported-*.json", single), ("context_checkpoints", "module-*.json", single),
        *(("context_checkpoints", "*-*.json", f"ouroboros.fixture.{name}") for name in (
            "unpacked_here", "unpacked_there", "unpacked_locally", "plain_import", "mixed_import")),
    }
    assert sorted(item.split(":")[0] for item in scan.findings) == [
        "ouroboros.fixture.later", "ouroboros.fixture.later_module"]
    assert all("unknown source folder" in item for item in scan.findings)


def test_a_populated_list_does_not_hide_a_write_with_a_fixed_id(tmp_path):
    scan = _source_fixture(tmp_path, '''
def produce(root, task, selected_name):
    selected = []
    selected.append(selected_name)
    for name in selected:
        put(root, task, category="tool_results", source_id="selected-item", data=b"", extension=name.suffix)
''')
    assert file_kinds(scan.writes) == {"tool_results/selected-item-*.*": {"ouroboros.fixture.produce"}}
    _, narrow = store_rows(_STORE_TABLE + _store_row("tool_results/selected-item-<sha256>.json"), scan.categories)
    assert match_rows(narrow, file_kinds(scan.writes))[1]
    _, exact = store_rows(_STORE_TABLE + _store_row("tool_results/selected-item-<sha256>.<ext>"), scan.categories)
    assert not match_rows(exact, file_kinds(scan.writes))[1]


def test_a_relay_branch_on_its_own_parameter_is_decided_by_each_caller(tmp_path):
    ledger = _source_fixture(tmp_path / "ledger", '''
def retain_text_source(root, task, *, record_id, role, part=""):
    put(root, task, category="context_checkpoints", data=b"", extension="txt",
        source_id=f"ledger-{record_id}-{role}" + (f"-{part}" if part else ""))
def produce(root, task, rid, parts):
    retain_text_source(root, task, record_id=rid, role="rebuttal")
    retain_text_source(root, task, record_id=rid, role="response", part="intention")
    retain_text_source(root, task, record_id=rid, role="prompt", part=",".join(parts))
''', "review_ledger")
    assert {leaf for _, leaf, _ in ledger.writes} == {  # no separator without a part
        "ledger-*-rebuttal-*.txt", "ledger-*-response-intention-*.txt", "ledger-*-prompt-*.txt", "ledger-*-prompt-*-*.txt"}
    native = _source_fixture(tmp_path / "native", '''
class NativeToolRoundReviewExecutor:
    def _store_source(self, source_id, payload):
        put(self.root, "t", category="context_checkpoints", source_id=f"call-{source_id}", data=b"",
            extension="txt" if isinstance(payload, str) else "json")
    def produce(self, rows):
        self._store_source("history", {"rows": rows})
        self._store_source("brief", "text")
        self._store_source("rows", rows)
''', "review_native_episode")
    # The visible payload picks one extension; an unseen one stays opaque, not both.
    assert {leaf for _, leaf, _ in native.writes} == {"call-history-*.json", "call-brief-*.txt", "call-rows-*.*"}
    assert not ledger.findings and not native.findings


@pytest.mark.parametrize(("store", "expected"), [
    ('{"root": root, "source_id": f"{call}-session-reads"}', {"*-session-reads-*.json"}),
    ('{"root": root}', {"session-reads-*.json"}),
    ('{"root": root, "source_id": ""}', {"session-reads-*.json"}),
    ('{"root": root, "source_id": None}', {"session-reads-*.json"}),
    ('{"source_id": "incorrect"}', set()),
    ('{"root": None, "source_id": "incorrect"}', set()),
    ("None", set()),
])
def test_session_reads_are_named_by_the_store_each_caller_passes(tmp_path, store, expected):
    scan = _source_fixture(tmp_path, f'''
def _stored_read_history(store):
    if not isinstance(store, dict) or store.get("root") is None:
        return {{}}
    return put(store["root"], "t", category="context_checkpoints", data=b"", extension="json",
               source_id=str(store.get("source_id") or "session-reads"))
def session_read_facts(run_dir, *, store=None):
    return _stored_read_history(store)
def settle(root, call):
    return session_read_facts("run", store={store})
''', "review_session_reads")
    assert {leaf for _, leaf, _ in scan.writes} == expected and not scan.findings
