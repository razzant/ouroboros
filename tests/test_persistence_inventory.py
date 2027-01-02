"""CPL-4 verify pair: every factual data/-path writer has a row in docs/PERSISTENCE.md.

The scanner AST-walks every runtime module (``ouroboros/``, ``supervisor/``,
``server.py``, ``launcher.py``, ``scripts/finish_rollback.py``) and collects every data-relative path it
constructs: ``/``-join chains rooted at a data-root expression, chains whose
leading literal is a known top-level data entity, ``pathlib.Path("literal")``
chain bases, ``drive_path("literal")`` calls, and source-handle stores with
literal or constant category, source id and extension arguments. The bundled
Desktop agents outbox supplies its own path outside those modules.

A segment is resolved to the name the SOURCE STATES — a module or imported
string constant, a literal ``Path`` chain, the literal text of an f-string, a
prefix a runtime helper returns, a variable or loop target inside one function
— and only then, having run out of facts, collapses to ``*``. That order is
the point: a durable file whose name sits in a module constant used to
normalize to ``*`` and vanish from the forward check, which is how twelve live
entities held no inventory row while this test passed.

Contract (both ways):

- every scanned path the scan can NAME must be covered by a backticked path
  pattern in the first column of a PERSISTENCE.md inventory row;
- a bare name (one segment: a file or a folder) in a row's first cell names
  something inside that row's own directory, and so does a relative wildcard
  (first segment ``*``), unless the row itself is about bare names (its first
  token has no ``/``), so a new ``state/<name>.json`` or ``tmp/<name>`` needs
  its own row;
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
  ``STALE_ROW_EXEMPTIONS``, each with its audited reason, asserted by equality.
"""

from __future__ import annotations

import ast
import fnmatch
import functools
import pathlib
import re

import pytest

from tests._persistence_source_kinds import STORE, Scope, debt_findings, file_kinds, match_rows, source_scan, store_rows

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
    "projects", "task_trees", "secrets",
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
    # `state_dir / "__extension_imports" / identity` tree (`skill/`, `complete.json`)
    # and extension_cache_lock spells `state_dir / f".extension-{purpose}.lock"`; every caller
    # passes `state_dir = skill_state_dir(drive_root, skill.name)` (extension_loader.py, the
    # catalog cache in extension_process_runner.py).
    "__extension_imports/*": "state/skills/*/__extension_imports/*",
    "__extension_imports/*/complete.json": "state/skills/*/__extension_imports/*/complete.json",
    "__extension_imports/*/skill": "state/skills/*/__extension_imports/*/skill",
    "__extension_imports/*/skill/*": "state/skills/*/__extension_imports/*/skill/*",
    ".extension-*.lock": "state/skills/*/.extension-*.lock",
    # The import lock is beside skill_state_dir, so deleting that skill's state
    # cannot make a concurrent acquirer lock another inode.
    ".*-extension-imports.lock": "state/skills/.*-extension-imports.lock",
}

# A spelling the scan misplaces at the data root, corrected only in the one module
# whose audited constructor produces it: the same name written at the data root by
# any other module still reads as a data-root path (and still needs its own row).
# Each maps to every data path the constructor really names; none means it names no
# data path.
CALL_SITE_ALIASES = {
    # read_snapshot (skill_source_catalog.py:410) reads `view_cache_dir(drive_root,
    # row) / SNAPSHOT_FILENAME`; view_cache_dir (skill_source_git.py:69) returns the
    # repository cache `state/skill_sources/repos/<key>` for a repository-root view
    # and its `views/<path-key>` otherwise, two returns no single prefix settles.
    ("ouroboros/skill_source_catalog.py", "catalog.json"): (
        "state/skill_sources/repos/*/catalog.json", "state/skill_sources/repos/*/views/*/catalog.json"),
    # install_isolated_dependencies (marketplace/isolated_deps.py:695) spells a work
    # build's cache `work_state_dir(drive_root, name) / "dependency_cache"`, where
    # work_state_dir is execution_domain.skill_state_dir under an import alias: the
    # work domain's own folder outside the data root. The service's own cache is the
    # other branch (:697), which the scan spells as `state/skills/*/dependency_cache`.
    ("ouroboros/marketplace/isolated_deps.py", "dependency_cache"): (),
    # _carried_file (tools/git_plumbing.py) spells `ctx.task_drive_root() / "carried_staging" /
    # f"{digest}.json"`; ToolContext.task_drive_root returns `drive_root / "task_drives" / <task>`,
    # a call whose name matches the `drive_root` marker but whose return the scan cannot expand.
    ("ouroboros/tools/git_plumbing.py", "carried_staging/*.json"): ("task_drives/*/carried_staging/*.json",),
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


def _scanned_files(root: pathlib.Path) -> list[pathlib.Path]:
    # Every listed module must read and parse (``_PathResolver`` fails by name otherwise). The checkout
    # always lists the entry files, so a moved one fails the scan. Synthetic roots can omit them.
    real = root.resolve() == REPO
    entries = (root / "server.py", root / "launcher.py", root / "scripts" / "finish_rollback.py")
    return sorted(
        p
        for p in list(root.glob("ouroboros/**/*.py"))
        + list(root.glob("supervisor/**/*.py"))
        + [entry for entry in entries if real or entry.exists()]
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

    Four resolution planes, each a fact the source states:

    * **constants** — follow the binding in this scope, including explicit
      imports, re-exports and call-time module handles like ``_queue().NAME``;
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
        from ouroboros.code_shape_facts import _is_handle

        self.root = root
        self.trees: dict[pathlib.Path, ast.Module] = {}
        self.modules: dict[str, Scope] = {}
        self.bindings: dict[ast.AST, Scope] = {}
        self._iteration_names: set[ast.Name] = set()
        self.scopes: dict[pathlib.Path, list] = {}
        self._nodes: dict[ast.AST, list] = {}
        for path in _scanned_files(root):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (OSError, SyntaxError, UnicodeError) as exc:
                # Skipping it would silently drop every path only this module spells.
                raise RuntimeError(f"persistence scan cannot read {path}: {exc}") from exc
            self.trees[path] = tree
            module = ".".join(path.relative_to(root).with_suffix("").parts)
            # Keep __init__ for the relative import base, drop it for the lookup.
            scope = self.modules[module.removesuffix(".__init__")] = Scope(module, module)
            self.scopes[path] = []
            self._index_scope(tree, scope, self.scopes[path])
        # Only a single, unshadowed definition can supply a call-time module.
        self.handles: dict[tuple[str, str], str] = {}
        modules = frozenset(self.modules)
        for path, tree in self.trees.items():
            outer = self.bindings[tree]
            rel = path.relative_to(root).as_posix()
            for fn in tree.body:
                if not _is_handle(fn, rel, modules) or fn.decorator_list:
                    continue
                if fn.name in outer.names or "*" in outer.names or len(outer.assigned[fn.name]) != 1:
                    continue
                inner, returned = self.bindings[fn], fn.body[-1].value
                if inner.settled(returned):
                    self.handles[outer.module, fn.name] = inner.callee(returned)
        self.prefixes: dict[str, str] = {}
        self.file_prefixes: dict[pathlib.Path, dict[str, str]] = {}
        # The file whose scopes are being resolved right now: name/attribute
        # prefixes are file-local facts (see ``_base_prefix``).
        self.current: pathlib.Path | None = None
        self._resolve_prefixes()

    def _index_scope(self, tree: ast.AST, scope: Scope, scopes: list) -> None:
        """Index each scope once, before the prefix rounds. A class does not enclose its methods."""
        scopes.append(tree)
        self.bindings[tree] = scope
        nodes = self._nodes[tree] = []

        def walk(node, targets=frozenset()):
            if isinstance(node, ast.Lambda):
                return
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                scope.bind(node.name, None)
                parent = scope.parent if isinstance(tree, ast.ClassDef) else scope
                self._index_scope(node, Scope(node.name, scope.module, parent), scopes)
                return
            nodes.append(node)
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                # Only the first iterable is evaluated outside the comprehension.
                walk(node.generators[0].iter, targets)
                targets = targets.union(n.id for gen in node.generators for n in ast.walk(gen.target)
                                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, ast.comprehension):
                        walk(child.target, targets)
                        if child is not node.generators[0]:
                            walk(child.iter, targets)
                        for condition in child.ifs:
                            walk(condition, targets)
                    else:
                        walk(child, targets)
                return
            if isinstance(node, ast.Name) and node.id in targets:
                self._iteration_names.add(node)
            if isinstance(node, ast.arg):
                scope.bind(node.arg, None)
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                for name in node.names:
                    scope.bind(name, None)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Del):
                scope.bind(node.id, None)
            else:
                scope.record_binding(node)
            for child in ast.iter_child_nodes(node):
                walk(child, targets)

        for node in ast.iter_child_nodes(tree):
            walk(node)

    # -- segments and chains ------------------------------------------------

    def _receiver(self, node: ast.expr, scope: Scope) -> Scope | None:
        """The module behind a handle call or a possibly re-exported import."""
        if isinstance(node, ast.Call):
            fn = node.func
            if not isinstance(fn, ast.Name) or fn in self._iteration_names or node.args or node.keywords:
                return None
            owner = scope.defining(fn.id)
            if owner and owner.parent is None:
                return self.modules.get(self.handles.get((owner.module, fn.id)))
            return None
        if not scope.settled(node):
            return None
        target = scope.callee(node)
        seen = set()
        while target and target not in seen:
            if target in self.modules:
                return self.modules[target]
            seen.add(target)
            module, _, name = target.rpartition(".")
            parent = self.modules.get(module)
            if not parent or name in parent.assigned or name in parent.unsettled or "*" in parent.names:
                return None
            target = parent.names.get(name)
        return None

    def _constant(self, node: ast.expr, scope: Scope, *, module_only=False) -> ast.expr | None:
        """One assigned expression, here or at the end of an explicit import chain."""
        root = node
        while isinstance(root, ast.Attribute):
            root = root.value
        if root in self._iteration_names:
            return None
        if isinstance(node, ast.Name):
            name, owner = node.id, scope.defining(node.id)
        elif isinstance(node, ast.Attribute):
            name, owner = node.attr, self._receiver(node.value, scope)
        else:
            return None
        seen = set()
        while owner and "*" not in owner.names and name not in owner.unsettled:
            if name in owner.assigned:
                # A closed-over variable can change. Source ids need module literals even locally.
                if name in owner.names or (owner.parent and (owner is not scope or module_only)):
                    return None
                values = owner.assigned[name]
                value = values[0] if len(values) == 1 else None
                # Path(IMPORTED_NAME) wraps a constant in the declaring module (task_custody).
                if (not module_only and isinstance(value, ast.Call) and _call_name(value) in PATH_CTORS
                        and len(value.args) == 1 and not value.keywords and isinstance(value.args[0], ast.Name)):
                    return self._constant(value.args[0], owner, module_only=True)
                return value
            target = owner.names.get(name)
            if not target or target in seen or name in owner.modules:
                return None
            seen.add(target)
            module, _, name = target.rpartition(".")
            owner = self.modules.get(module)
        return None

    def _segment(self, node: ast.expr, consts: Scope) -> str:
        literal = _literal_segment(node)
        if literal is not None:
            return literal
        value = self._constant(node, consts)
        if value is not None:
            return _literal_segment(value) or _literal_path_chain(value) or "*"
        return "*"

    def _chain(self, node: ast.expr, consts: Scope):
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

    def _base_prefix(self, base: ast.expr, consts: Scope,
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

    def resolve(self, node: ast.expr, consts: Scope,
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

    def _locals(self, scope: ast.AST, consts: Scope,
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

    def _scopes(self, path: pathlib.Path):
        for scope in self.scopes[path]:
            consts, nodes = self.bindings[scope], self._nodes[scope]
            yield scope, consts, nodes, self._locals(scope, consts, nodes)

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
                for fn in self.scopes[path]:
                    if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    consts, nodes = self.bindings[fn], self._nodes[fn]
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

    def _source_handle_path(self, node: ast.Call, scope: Scope) -> str | None:
        """Name literal source-store calls by the artifact writer's contract.

        Unlike a path f-string, a dynamic source id passes through sanitation
        and truncation before becoming a filename. Only exact strings can be
        resolved here; a guessed wildcard must not stand in for those bytes.
        """
        def exact_string(value: ast.expr) -> str | None:
            if isinstance(value, ast.Name):
                value = self._constant(value, scope, module_only=True)
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                return value.value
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

    def _aliased(self, rel: str) -> tuple[str, ...]:
        """The data paths a scanned spelling stands for, after the audited corrections."""
        site = CALL_SITE_ALIASES.get((self.current.relative_to(self.root).as_posix(), rel))
        return site if site is not None else (SUBROOT_ALIASES.get(rel, rel),)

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
                        if (ok and rel == "observability/*" and path == self.root / "ouroboros/observability.py"
                                and getattr(scope, "name", "") == "_ref_path" and ast.unparse(node) == "root / relative"):
                            # The three readers pass a blob locator or a task's call manifest. A module-wide
                            # alias would also cover a writer with an unknown filename in this same store.
                            found.update(("observability/blobs/*.*.gz", "observability/calls/*/*.json"))
                        elif ok and _is_named(rel):
                            found.update(self._aliased(rel))
                    elif isinstance(node, ast.Call) \
                            and _call_name(node) in DATA_REL_CALL_NAMES and node.args:
                        literal = _literal_segment(node.args[0])
                        if literal:
                            rel = _normalize([literal])
                            if rel:
                                found.update(self._aliased(rel))
                    elif isinstance(node, ast.Call) and _call_name(node) == UNINDEXED_CALL:
                        rel, ok = self.resolve(node, consts, local)
                        if ok and _is_named(rel):
                            found.update(self._aliased(rel))
                    elif (isinstance(node, ast.Call) and _call_name(node) == "checkout_path" and node.args
                          and path == self.root / "ouroboros/tools/review_subject.py"):
                        # The review writer chooses its own legacy path through the work domain.
                        # Resolve the real parent here and pin its new leaf against the helper below.
                        parent, ok = self.resolve(node.args[0], consts, local)
                        if ok and _is_named(parent):
                            found.update(self._aliased(f"{parent}/repo{UNINDEXED_SUFFIX}"))
                    elif isinstance(node, ast.Call) and _call_name(node) == "store_continuation_source" and len(node.args) >= 3:
                        name = node.args[2]
                        if isinstance(name, ast.BinOp) and isinstance(name.op, ast.Add) and isinstance(name.left, ast.Constant):
                            found.add(f"task_results/artifacts/*/source_handles/context_checkpoints/{name.left.value}*-*.json")
                    elif isinstance(node, ast.Call) and _call_name(node) == "store_actor_source_bytes":
                        rel = self._source_handle_path(node, consts)
                        if rel:
                            found.add(rel)
        return found


def _desktop_outbox(data_root):
    from ouroboros.contracts.skill_payload_policy import skill_state_dir_path
    from skills.desktop_agents.lib.store import Outbox

    return Outbox(skill_state_dir_path(data_root, "desktop_agents"))


@functools.lru_cache(maxsize=4)
def scan_data_paths(root: pathlib.Path = REPO) -> frozenset[str]:
    paths = set(_PathResolver(root).paths())
    # The imported writer belongs to this checkout, never to a synthetic tree.
    if root.resolve() == REPO:
        paths.add(_desktop_outbox(pathlib.Path()).db.as_posix())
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


# Scanned paths that must always be present — guards the scanner itself
# against a silent regression that would shrink coverage. The constant-named
# files are the stage-2 sentinels: each one was invisible to the scan while
# non-literal segments collapsed to ``*``.
SENTINELS = frozenset({
    "archive/rollback/*",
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


def _row_folder(head: str) -> str:
    """The directory a row's first token stands for: the token itself, less a trailing ``/**``,
    when its last segment has no dot (``state/i18n``, ``state/skills/*``), else that segment's
    parent (``state/mcp/calls`` for ``state/mcp/calls/server-*.json``)."""
    if "." in head.rsplit("/", 1)[-1]:
        return head.rsplit("/", 1)[0]
    return head.removesuffix("/**")


def _scoped_tokens(tokens: list[str]) -> list[str]:
    """A bare name (one segment: a file or a folder) names something in its row's own directory.

    Read globally, the ``state/i18n/`` row's ``<tag>.json`` (the token ``*.json``) answered for
    every ``.json`` path anywhere, and the job row's child folder ``tmp`` for every path under a
    top-level ``tmp/``, so a new writer passed with no row of its own. A relative wildcard (first
    segment ``*``) is rooted the same way: read globally, it stood for every top-level folder. A
    row whose first token has no ``/`` is about bare names (``settings.json``, the ``*.lock``
    sidecars) and keeps them global.
    """
    head = tokens[0]
    if "/" not in head:
        return tokens
    folder = _row_folder(head)
    return [f"{folder}/{token}" if "/" not in token or token.split("/", 1)[0] == "*" else token
            for token in tokens]


def doc_rows(text: str) -> list[list[str]]:
    """Every inventory-table row as its list of first-cell path patterns (``_scoped_tokens``)."""
    rows: list[list[str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("| `"):
            continue
        first_cell = stripped.strip("|").split("|", 1)[0]
        tokens = _pattern_tokens(first_cell)
        if tokens:
            rows.append(_scoped_tokens(tokens))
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
    # Bare file-name tokens (one segment with a dot) also cover a path by
    # basename. ``doc_rows`` leaves bare names only in a row about bare names
    # (``settings.json``, the ``*.lock`` sidecars); any other row's bare name,
    # a file or a folder, is already rooted in that row's directory. Only a
    # NAMED leaf may be matched this way: a wildcard leaf would be certified by
    # any dotted token (``*.lock`` used to answer for every unresolved path).
    if len(pat_segs) == 1 and "." in pat_segs[0] and "*" not in scan_segs[-1]:
        return _seg_match(scan_segs[-1], pat_segs[0])
    return False


def _undocumented(paths, text: str) -> set[str]:
    """The forward check's one computation: the paths no row's first-cell pattern covers."""
    patterns = [token for row in doc_rows(text) for token in row]
    assert patterns, "PERSISTENCE.md inventory tables not found"
    return {path for path in paths if not any(_covers(path, pattern) for pattern in patterns)}


# --- tests -----------------------------------------------------------------


def test_scan_is_populated_and_pinned(tmp_path):
    from ouroboros.tools.review_checkout import checkout_path

    paths = scan_data_paths()
    assert f"state/review_checkouts/*/{checkout_path(tmp_path).name}" in paths
    assert "uploads/views/*_*" in paths, "the shared original-retention writer must remain scanned"
    missing_sentinels = sorted(SENTINELS - paths)
    assert not missing_sentinels, (
        f"scanner regressed — sentinel paths vanished: {missing_sentinels}"
    )


def test_skill_cache_paths_keep_their_actual_state_owner():
    paths = scan_data_paths()
    assert {"state/skills/*/go", "state/skills/*/go-cache", "state/skills/*/dependency_cache"} <= paths
    assert "go" not in paths and "go-cache" not in paths


def test_desktop_outbox_has_its_own_inventory_row(tmp_path):
    """The generic skill directory would also cover the file if its own row vanished."""
    from ouroboros.code_intelligence_architecture import persistence_entities_written_by
    from skills.desktop_agents.lib import store

    outbox = _desktop_outbox(tmp_path)
    assert outbox.get("missing") is None  # opens an empty database without sending anything
    assert outbox.db.is_file() and outbox.db.stat().st_size > 0
    db = outbox.db.relative_to(tmp_path).as_posix()
    paths = scan_data_paths()
    assert db in paths
    writer = pathlib.Path(store.__file__).resolve().relative_to(REPO).as_posix()
    cells = [row.entity for row in persistence_entities_written_by(REPO, writer)]
    assert any(db in _BACKTICK_RE.findall(cell) for cell in cells), db

    # One real file keeps a grouped row alive. Check its SQLite siblings individually.
    def stale_databases(cells):
        named = set()
        for cell in cells:
            tokens = _pattern_tokens(cell)
            if tokens:
                named.update(path for path in _scoped_tokens(tokens)
                             if path.endswith((".sqlite", ".sqlite3", ".db")))
        return named - paths

    assert not stale_databases(cells)
    folder = pathlib.PurePosixPath(db).parent
    cell = f"`{db}`, `corr`, `old.sqlite`, `old.{{sqlite3,db}}`"
    assert stale_databases([cell]) == {f"{folder}/{name}" for name in ("old.sqlite", "old.sqlite3", "old.db")}


def test_every_scanned_path_has_an_inventory_row():
    """Every path the scan can NAME has a row; the rest is audited, not assumed."""
    uncovered = _undocumented(scan_data_paths(), DOC.read_text(encoding="utf-8"))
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
    # The promotion run's slice cursor: the row states no writer in this tree (the run attempts every member and
    # resumes through its job row's observations); the file an earlier body left is read by nothing.
    "state/child_ref_promotion_cursor.json",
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
    # The answers earlier versions kept beside a work's focus: a focus cites nothing now, so no writer is left, while
    # ``task_finalization.focus_source_projection`` still opens them.
    "task_results/artifacts/*/source_handles/context_checkpoints/focus_source_*-*.md",
    # The row states no writer in this tree: the automatic post-task reflection and
    # its routed store (``ouroboros/reflection.py``) are gone. The history is still
    # read (``journal_read(source='reflections')``, ``read_file``), and server.py
    # rotates it through ``rotate_jsonl_log_if_needed``, which takes the name as a
    # parameter the scan does not resolve.
    "logs/task_reflections.jsonl",
    # Outside the data root, which is all the scan follows: ``ready_copy._ready_home`` builds it under the copies' root.
    "subagent_worktrees/copies.noindex/.ready/*",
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
    sibling = "state/skills/desktop_agents/does_not_exist.sqlite"
    mutant = text + (
        f"\n| `{fabricated}` | fabricated writer | none | none | none |\n"
        f"| `{sibling}` | `skills/desktop_agents/lib/store.py` | none | [record] | none |\n"
    )
    paths, scan = scan_data_paths(), _actor_sources()
    assert _inventory_stale_rows(mutant, paths, scan) - STALE_ROW_EXEMPTIONS == {fabricated, sibling}
    # ... and the honest document adds nothing beyond its audited exemption.
    assert not _inventory_stale_rows(text, paths, scan) - STALE_ROW_EXEMPTIONS


def test_an_undocumented_writer_path_is_caught():
    """A path no row names must fail the forward check, whatever names other rows list.

    The ``state/i18n/`` row's ``<tag>.json`` used to read as a bare ``*.json`` that answered for
    every ``.json`` path anywhere, a child folder (the job row's ``tmp/``, ``assets/``) for
    everything under a top-level folder of that name, and a relative ``<token>/checkout.json``
    for any top-level name, so a new writer passed with no row of its own.
    """
    undocumented = {"does_not_exist.json", "logs/does_not_exist.jsonl", "skills/new_bucket/does_not_exist.json",
                    *(f"{plane}/does_not_exist.json" for plane in (
                        "state", "memory", "tmp", "cache", "assets", "tmp_scripts"))}
    # A file inside a row's own directory, a sidecar of the row about bare names, and a skill
    # job's own child folder stay covered.
    documented = {"state/i18n/ru.json", "state/skill_lifecycle.lock", "state/skills/x/jobs/y/assets/z.png"}
    assert _undocumented(undocumented | documented, DOC.read_text(encoding="utf-8")) == undocumented


@pytest.mark.parametrize("source", [b"def (\n", b"\xff"], ids=["syntax", "undecodable"])
def test_an_unreadable_module_fails_the_scan_by_name(tmp_path, source):
    """Skipping a module the scan cannot read or parse would drop every path only it spells."""
    broken = tmp_path / "ouroboros" / "broken.py"
    broken.parent.mkdir(parents=True)
    broken.write_bytes(source)
    with pytest.raises(RuntimeError, match="broken.py"):
        scan_data_paths(tmp_path)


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


def test_path_segments_follow_the_import_that_binds_them(tmp_path):
    """Only queue_transfer builds the snapshot path here; another writer cannot mask a miss."""
    supervisor = tmp_path / "supervisor"
    supervisor.mkdir()
    (tmp_path / "ouroboros").mkdir()
    (tmp_path / "ouroboros" / "delegate_progress.py").write_text(
        '_SNAPSHOT = "run_detail_timeline_snapshot"\n', encoding="utf-8")
    (supervisor / "queue_transfer_codec.py").write_text(
        '_SNAPSHOT, _DISPATCH, _ALIVE = "queue_snapshot.json", "queue_dispatch.json", "queue.alive"\n'
        '[FIRST, LAST] = ["first.json", "last.json"]\n', encoding="utf-8")
    (supervisor / "queue_transfer.py").write_text(
        "import pathlib\n"
        "from supervisor.queue_transfer_codec import _SNAPSHOT\n"
        "from .queue_transfer_codec import _DISPATCH as dispatch\n"
        "from . import queue_transfer_codec as codec\n"
        "WRAPPED = pathlib.Path(dispatch)\n"
        "class Backup:\n"
        "    _SNAPSHOT = 'backup.json'\n"
        "    PATH = DATA_DIR / 'state' / _SNAPSHOT\n"
        "    def original(self):\n"
        "        return DATA_DIR / 'archive' / _SNAPSHOT\n"
        "def transfer(q):\n"
        "    snapshot = q.DRIVE_ROOT / 'state' / _SNAPSHOT\n"
        "    return q.DRIVE_ROOT / 'state' / dispatch, q.DRIVE_ROOT / 'state' / codec._ALIVE\n"
        "def another(data_root, dispatch):\n"
        "    import supervisor.queue_transfer_codec as names\n"
        "    return data_root / 'logs' / names.LAST, data_root / 'tmp' / WRAPPED\n", encoding="utf-8")
    assert _PathResolver(tmp_path).paths() == {
        "state/queue_snapshot.json", "state/queue_dispatch.json", "state/queue.alive", "logs/last.json",
        "state/backup.json", "archive/queue_snapshot.json", "tmp/queue_dispatch.json"}


def test_unknown_or_shadowed_imports_never_borrow_an_unrelated_path(tmp_path):
    package = tmp_path / "ouroboros"
    package.mkdir()
    (package / "other.py").write_text("from .names import cycle\nLEAF = 'other.json'\n", encoding="utf-8")
    (package / "names.py").write_text(
        "from .other import cycle\n"
        "LEAF = 'original.json'\nLEAF, _ = pair\nKNOWN = 'known.json'\n", encoding="utf-8")
    (package / "writer.py").write_text(
        "from .names import LEAF, KNOWN, cycle\n"
        "from . import names\n"
        "from .names import KNOWN as REBOUND\n"
        "REBOUND = choose()\n"
        "def write(data_root, names, KNOWN):\n"
        "    return (data_root / 'state' / LEAF, data_root / 'logs' / REBOUND,\n"
        "            data_root / 'uploads' / names.KNOWN, data_root / 'memory' / KNOWN)\n"
        "def missing(data_root):\n"
        "    from .absent import LEAF\n"
        "    from . import absent\n"
        "    cyclic = data_root / 'cache' / cycle.KNOWN\n"
        "    return data_root / 'archive' / LEAF, data_root / 'tmp' / absent.KNOWN\n", encoding="utf-8")
    assert _PathResolver(tmp_path).paths() == {
        "state/*", "logs/*", "uploads/*", "memory/*", "cache/*", "archive/*", "tmp/*"}


def test_path_segments_through_a_module_getter_and_an_imported_module(tmp_path):
    package = tmp_path / "supervisor"
    package.mkdir()
    (package / "queue.py").write_text(
        "SCHEDULED_TASKS_FILE = Path('state/scheduled_tasks.json')\n"
        "STORE_REL = Path('state/current.sqlite')\n", encoding="utf-8")
    (package / "usage_store.py").write_text("STORE_REL = Path('state/usage.sqlite')\n", encoding="utf-8")
    (package / "store_switch.py").write_text("from . import usage_store\n", encoding="utf-8")
    (package / "writer.py").write_text(
        "from . import store_switch as switch\n"
        "from .store_switch import usage_store as us\n"
        "def _queue():\n"
        '    """Read the parent module at call time."""\n'
        "    from supervisor import queue\n"
        "    return queue\n"
        "def shadowed(drive_root, _queue):\n"
        "    return drive_root / 'memory' / _queue().SCHEDULED_TASKS_FILE\n"
        "def write(drive_root, root):\n"
        "    scheduled = Path(drive_root or _queue().DRIVE_ROOT) / _queue().SCHEDULED_TASKS_FILE\n"
        "    opaque = drive_root / 'archive' / switch.runtime.SCHEDULED_TASKS_FILE\n"
        "    unknown = drive_root / 'tmp' / factory().SCHEDULED_TASKS_FILE\n"
        "    imported = drive_root / 'uploads' / us.STORE_REL\n"
        "    return root / switch.usage_store.STORE_REL, drive_root / 'logs' / _queue().STORE_REL\n",
        encoding="utf-8")
    assert _PathResolver(tmp_path).paths() == {
        "state/scheduled_tasks.json", "logs/state/current.sqlite", "state/usage.sqlite",
        "uploads/state/usage.sqlite", "archive/*", "memory/*", "tmp/*"}


def test_comprehension_target_shadows_only_inside_the_comprehension(tmp_path):
    (tmp_path / "server.py").write_text(
        "LEAF = 'fixed.json'\n"
        "def write(data_root, files):\n"
        "    paths = [data_root / 'logs' / LEAF for LEAF in files]\n"
        "    return data_root / 'state' / LEAF\n", encoding="utf-8")
    assert _PathResolver(tmp_path).paths() == {"logs/*", "state/fixed.json"}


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
    ``SUBROOT_ALIASES`` with its call-site audit, or in ``CALL_SITE_ALIASES``
    when one module's constructor alone spells it.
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
    assert observability.container_blob_bytes(root, manifest["full_payload_ref"]) == b'{"answer": "retained"}'
    paths = scan_data_paths()
    container = root / "observability" / "call_containers" / "inventory.sqlite"
    assert container.is_file()
    for ref in (call["manifest_ref"], manifest["full_payload_ref"], {"path": str(container.resolve())}):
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


def test_reference_reader_does_not_cover_an_unknown_observability_writer(tmp_path):
    module = tmp_path / "ouroboros" / "observability.py"
    module.parent.mkdir()
    reader = (
        "def _observability_dir(data_dir):\n"
        "    return (data_dir / 'observability').resolve(strict=False)\n"
        "def _ref_path(data_dir, relative):\n"
        "    root = _observability_dir(data_dir)\n"
        "    return root / relative\n"
    )
    module.write_text(reader, encoding="utf-8")
    paths = _PathResolver(tmp_path).paths()
    assert {"observability/blobs/*.*.gz", "observability/calls/*/*.json"} <= paths
    assert "observability/*" not in paths
    module.write_text(reader + "def writer(data_dir, relative):\n"
                      "    root = _observability_dir(data_dir)\n"
                      "    (root / relative).write_bytes(b'new')\n", encoding="utf-8")
    assert "observability/*" in _undocumented(_PathResolver(tmp_path).paths(), DOC.read_text(encoding="utf-8"))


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
# The latter still owns the storage planes outside the actor writer.
# Structural descendants already described by their container row, not arbitrary files.
_STORE_CONTAINER_GLOBS = {
    "delegated_readonly_inputs/*": "delegated_readonly_inputs",
    "previous_versions/*": "previous_versions/*-**",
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
