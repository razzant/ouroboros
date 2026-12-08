"""Repository size-ratchet inventory and complexity metrics."""

from __future__ import annotations

import ast
import collections
import contextlib
import hashlib
import json
import math
import os
import pathlib
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Tuple

from ouroboros.tools.review_helpers import _VENDORED_NAMES, _VENDORED_PATHS, _VENDORED_SUFFIXES

TARGET_MODULE_LINES = 1000
MAX_MODULE_LINES = 1600
BAND_MODULE_MAX_LINES = 1500
MAX_MODULE_BYTES = 200_000
TARGET_FUNCTION_LINES = 150
MAX_FUNCTION_LINES = 300

SIZE_RATCHET_MANIFEST_PATH = "ouroboros/size_ratchet_manifest.py"
TEST_DURATIONS_PATH = "state/test-durations.json"  # under the data root
_GIT_READ_SECONDS = 120  # the time bound of one offline batch read (the pulse's and the pairwise check's)


class SizeRatchetRefUnavailable(ValueError):
    """A manifest-related git ref's blobs are not locally available in this checkout.

    Distinct from a genuinely malformed manifest (which raises bare ``ValueError``).
    The validator must STILL RUN tip-exactness against the live tree instead of
    being wholesale disabled by the advisory lane's broad ``except Exception``
    that swallowed every ValueError and reported "validator unavailable" on every
    advisory run while CI still BLOCKED on the size-ratchet findings.
    """


# Module inventory covers product, runtime and devtools code. Generated, vendored and
# environment directories remain outside the source ratchet, and so do test modules:
# one home per behaviour makes some of them long, and the diff pulse states their lines.
_MODULE_SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".venv",
        "__pycache__",
        "assets",
        "build",
        "dist",
        "node_modules",
        "python-standalone",
        "tests",
        "venv",
    }
)
# Function inventory intentionally preserves the pre-v7 runtime-health scope.
_FUNCTION_SKIP_DIR_NAMES = _MODULE_SKIP_DIR_NAMES | frozenset({"devtools"})
FUNCTION_COUNT_EXCLUDED_FILES = frozenset({"app.py", "demo_app.py", "launcher.py"})


@dataclass(frozen=True, order=True)
class GatedModule:
    """One strict-UTF-8 source module in the deterministic size inventory."""

    path: str
    line_count: int
    utf8_bytes: int
    _source_text: str = field(default="", repr=False, compare=False)


@dataclass(frozen=True, order=True)
class GatedFunction:
    """One Python function keyed by exact path and lexical qualname."""

    path: str
    qualname: str
    line_start: int
    line_count: int


@dataclass(frozen=True)
class SizeRatchetManifest:
    """Parsed data-only size ratchet manifest."""

    baseline_source_sha: str
    giant_paths: frozenset[str]
    function_debt: frozenset[tuple[str, str]]
    band_baseline_paths: frozenset[str]
    band_paths: Mapping[str, str | None]
    byte_baseline_debt: Mapping[str, int]
    byte_debt: Mapping[str, int]


@dataclass(frozen=True)
class SizeRatchetInventory:
    """Exact live debt derived from one candidate tree."""

    modules: tuple[GatedModule, ...]
    functions: tuple[GatedFunction, ...]
    giant_paths: frozenset[str]
    function_debt: frozenset[tuple[str, str]]
    band_paths: frozenset[str]
    byte_debt: Mapping[str, int]
    # Modules between the band and the hard gate (1501-1600 lines).
    above_band_paths: frozenset[str] = frozenset()

    def line_counts(self) -> dict[str, int]:
        return {module.path: module.line_count for module in self.modules}


def _exact_repo_relative_path(raw: str | pathlib.Path) -> str:
    text = str(raw)
    posix = pathlib.PurePosixPath(text)
    if (
        "\\" in text
        or posix.is_absolute()
        or not posix.parts
        or any(part in {"", ".", ".."} for part in posix.parts)
        or text != posix.as_posix()
    ):
        raise ValueError(f"path is not a canonical repo-relative path: {raw!r}")
    return posix.as_posix()


def _section_repo_relative_path(raw: str | pathlib.Path) -> str:
    """Normalize the legacy ``collect_sections`` display prefix only."""
    text = str(raw).replace("\\", "/")
    if text.startswith("repo/"):
        text = text[len("repo/") :]
    return _exact_repo_relative_path(text)


def is_gated_js_module(path: str) -> bool:
    """Return whether an exact repo-relative path is first-party web JavaScript."""
    rel = _exact_repo_relative_path(path)
    posix = pathlib.PurePosixPath(rel)
    if not (rel.startswith("web/") and rel.endswith(".js")):
        return False
    if any(part in _MODULE_SKIP_DIR_NAMES for part in posix.parts[:-1]):
        return False
    name = posix.name
    return (name not in _VENDORED_NAMES and rel not in _VENDORED_PATHS
            and not any(name.endswith(suffix) for suffix in _VENDORED_SUFFIXES))


def _is_gated_module_path(path: str) -> bool:
    posix = pathlib.PurePosixPath(path)
    if path.startswith("devtools/") and "vendor" in posix.parts[1:-1]:
        return False  # Unchanged upstream devtool sources keep their original boundaries.
    if any(part in _MODULE_SKIP_DIR_NAMES for part in posix.parts[:-1]):
        return False
    return path.endswith(".py") or is_gated_js_module(path)


def _filesystem_repo_paths(repo_dir: pathlib.Path) -> Iterator[str]:
    for raw_root, dirs, files in os.walk(repo_dir, topdown=True, followlinks=False):
        dirs[:] = sorted(name for name in dirs if name not in _MODULE_SKIP_DIR_NAMES)
        root = pathlib.Path(raw_root)
        for name in sorted(files):
            yield (root / name).relative_to(repo_dir).as_posix()


def candidate_repo_paths(repo_dir: pathlib.Path) -> tuple[str, ...]:
    """Return cached and nonignored untracked paths for a Git candidate tree."""
    root = pathlib.Path(repo_dir).resolve()
    try:
        top_level = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=root,
            check=False,
            capture_output=True,
        )
    except OSError:
        top_level = None
    if top_level is None or top_level.returncode != 0:
        return tuple(_filesystem_repo_paths(root))

    git_root = pathlib.Path(top_level.stdout.decode("utf-8").strip()).resolve()
    if git_root != root:
        return tuple(_filesystem_repo_paths(root))
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    paths = (item.decode("utf-8") for item in result.stdout.split(b"\0") if item)
    return tuple(sorted(path for path in paths if root.joinpath(*pathlib.PurePosixPath(path).parts).exists()))


def iter_gated_modules(
    repo_dir: pathlib.Path,
    *,
    repo_paths: Iterable[str] | None = None,
) -> Iterator[GatedModule]:
    """Yield the canonical source inventory.

    The default Git candidate sees cached and nonignored untracked paths. A
    deterministic filesystem fallback supports non-Git fixtures, while callers
    may inject an exact merge-base inventory.
    """
    root = pathlib.Path(repo_dir).resolve()
    injected = repo_paths is not None
    raw_paths = candidate_repo_paths(root) if repo_paths is None else repo_paths
    normalized: set[str] = set()
    for raw_path in raw_paths:
        rel = _exact_repo_relative_path(raw_path)
        if _is_gated_module_path(rel):
            normalized.add(rel)

    for rel in sorted(normalized):
        path = root.joinpath(*pathlib.PurePosixPath(rel).parts)
        if not path.exists():
            if injected:
                raise ValueError(f"injected gated source path does not exist: {rel}")
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"gated source path must be a regular file: {rel}")
        try:
            path.resolve().relative_to(root)
        except ValueError as exc:
            raise ValueError(f"gated source path escapes repository: {rel}") from exc
        text = _canonical_text(path.read_bytes())
        yield GatedModule(rel, len(text.splitlines()), len(text.encode("utf-8")), text)


def _canonical_text(raw: bytes) -> str:
    """A gated module's text as the inventory counts it: strict UTF-8 with LF line ends."""
    return raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def _iter_lexical_functions(tree: ast.AST, path: str) -> Iterator[GatedFunction]:
    def visit(node: ast.AST, scope: tuple[str, ...]) -> Iterator[GatedFunction]:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qualname = ".".join((*scope, node.name))
            if node.end_lineno is None:
                raise ValueError(f"missing function end line: {path}:{qualname}")
            yield GatedFunction(
                path=path,
                qualname=qualname,
                line_start=node.lineno,
                line_count=node.end_lineno - node.lineno + 1,
            )
            nested_scope = (*scope, node.name, "<locals>")
            for child in node.body:
                yield from visit(child, nested_scope)
            return
        if isinstance(node, ast.ClassDef):
            class_scope = (*scope, node.name)
            for child in node.body:
                yield from visit(child, class_scope)
            return
        if isinstance(node, ast.Lambda):
            return
        for child in ast.iter_child_nodes(node):
            yield from visit(child, scope)

    yield from visit(tree, ())


# (path, sha1 of the module text) -> its exact function inventory. Parsing is a
# pure function of that key, and one validation run inventories several trees
# (live tree, staged index, HEAD/parent refs for the pairwise transition) that
# share almost every module blob unchanged: each distinct text is parsed once,
# not once per tree. Bounded: cleared when it outgrows the working set.
_MODULE_FUNCTIONS_CACHE: dict[tuple[str, str], tuple[GatedFunction, ...]] = {}
_MODULE_FUNCTIONS_CACHE_LIMIT = 8192


def _module_functions(module: GatedModule) -> tuple[GatedFunction, ...]:
    key = (module.path, hashlib.sha1(module._source_text.encode("utf-8")).hexdigest())
    cached = _MODULE_FUNCTIONS_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        tree = ast.parse(module._source_text, filename=module.path)
    except SyntaxError as exc:
        raise ValueError(f"gated Python module has invalid syntax: {module.path}") from exc
    functions = tuple(_iter_lexical_functions(tree, module.path))
    if len(_MODULE_FUNCTIONS_CACHE) >= _MODULE_FUNCTIONS_CACHE_LIMIT:
        _MODULE_FUNCTIONS_CACHE.clear()
    _MODULE_FUNCTIONS_CACHE[key] = functions
    return functions


def _iter_gated_functions_from_modules(modules: Iterable[GatedModule]) -> Iterator[GatedFunction]:
    seen_keys: set[tuple[str, str]] = set()
    for module in modules:
        posix = pathlib.PurePosixPath(module.path)
        if not module.path.endswith(".py"):
            continue
        if posix.name in FUNCTION_COUNT_EXCLUDED_FILES:
            continue
        if any(part in _FUNCTION_SKIP_DIR_NAMES for part in posix.parts[:-1]):
            continue
        for function in _module_functions(module):
            key = (function.path, function.qualname)
            if key in seen_keys:
                raise ValueError(f"duplicate function ratchet key: {key!r}")
            seen_keys.add(key)
            yield function


def iter_gated_functions(
    repo_dir: pathlib.Path,
    *,
    repo_paths: Iterable[str] | None = None,
) -> Iterator[GatedFunction]:
    """Yield exact Python function debt while preserving the legacy skip scope."""
    yield from _iter_gated_functions_from_modules(iter_gated_modules(repo_dir, repo_paths=repo_paths))


def _inventory_of(modules: tuple[GatedModule, ...], functions: tuple[GatedFunction, ...]) -> SizeRatchetInventory:
    """These modules and functions with the exact debt sets every gate and metric reads from them."""
    return SizeRatchetInventory(
        modules=modules,
        functions=functions,
        giant_paths=frozenset(item.path for item in modules if item.line_count > MAX_MODULE_LINES),
        function_debt=frozenset(
            (item.path, item.qualname) for item in functions if item.line_count > MAX_FUNCTION_LINES
        ),
        band_paths=frozenset(
            item.path for item in modules if TARGET_MODULE_LINES < item.line_count <= BAND_MODULE_MAX_LINES
        ),
        byte_debt={item.path: item.utf8_bytes for item in modules if item.utf8_bytes > MAX_MODULE_BYTES},
        above_band_paths=frozenset(
            item.path for item in modules if BAND_MODULE_MAX_LINES < item.line_count <= MAX_MODULE_LINES
        ),
    )


def collect_size_ratchet_inventory(
    repo_dir: pathlib.Path,
    *,
    repo_paths: Iterable[str] | None = None,
) -> SizeRatchetInventory:
    """Collect one exact inventory for gates, health, census, and regeneration."""
    injected = tuple(repo_paths) if repo_paths is not None else None
    modules = tuple(iter_gated_modules(repo_dir, repo_paths=injected))
    return _inventory_of(modules, tuple(_iter_gated_functions_from_modules(modules)))


def _gated_blobs(
    root: pathlib.Path, ref: str, wanted: frozenset[str] | None = None, **run: Any,
) -> Iterator[tuple[str, bytes]]:
    """``(path, bytes)`` of each gated source in ``ref``'s tree, of ``wanted`` alone when given, read in
    one ``git cat-file --batch`` (``run`` adds an environment or a time bound to both Git calls): a path
    the tree lacks is absent; an object the local store lacks raises ``SizeRatchetRefUnavailable``; a
    non-regular gated entry or malformed output ``ValueError``."""
    tree = subprocess.run(["git", "ls-tree", "-rz", "--full-tree", ref], cwd=root, check=True,
                          capture_output=True, **run)
    entries: list[tuple[str, bytes]] = []
    for record in tree.stdout.split(b"\0"):
        if not record:
            continue
        try:
            metadata, raw_path = record.split(b"\t", 1)
            mode, object_type, object_id = metadata.split(b" ", 2)
        except ValueError as exc:
            raise ValueError(f"git ls-tree returned a malformed entry at {ref}") from exc
        path = _exact_repo_relative_path(raw_path.decode("utf-8"))
        if not _is_gated_module_path(path) or wanted is not None and path not in wanted:
            continue
        if object_type != b"blob" or mode not in {b"100644", b"100755"}:
            raise ValueError(f"gated source at {ref} must be a regular file: {path}")
        entries.append((path, object_id))

    # Avoid the observed parent/Git mutual pipe-write wait; blob validation stays below.
    with tempfile.TemporaryFile() as source_ids:
        source_ids.write(b"".join(object_id + b"\n" for _path, object_id in entries))
        source_ids.seek(0)
        batch = subprocess.run(["git", "cat-file", "--batch"], cwd=root, check=True, stdin=source_ids,
                               capture_output=True, **run).stdout
    cursor = 0
    for path, expected_id in entries:
        header_end = batch.find(b"\n", cursor)
        if header_end < 0:
            raise ValueError(f"git cat-file omitted the header for {path} at {ref}")
        header = batch[cursor:header_end].split(b" ")
        if header == [expected_id, b"missing"]:
            raise SizeRatchetRefUnavailable(
                f"git cat-file: object {expected_id.decode('ascii', errors='replace')} "
                f"for {path} at {ref} is not in the local object store"
            )
        if len(header) != 3 or header[0] != expected_id:
            raise ValueError(f"git cat-file returned a malformed header for {path} at {ref}")
        if header[1] != b"blob":
            raise ValueError(
                f"git cat-file returned a non-blob object for {path} at {ref}: {header[1]!r}"
            )
        try:
            size = int(header[2])
        except ValueError as exc:
            raise ValueError(f"git cat-file returned an invalid size for {path} at {ref}") from exc
        blob_start = header_end + 1
        blob_end = blob_start + size
        if blob_end >= len(batch) or batch[blob_end : blob_end + 1] != b"\n":
            raise ValueError(f"git cat-file returned a truncated blob for {path} at {ref}")
        yield path, batch[blob_start:blob_end]
        cursor = blob_end + 1
    if cursor != len(batch):
        raise ValueError(f"git cat-file returned unexpected trailing data at {ref}")


@contextlib.contextmanager
def _git_source_snapshot(repo_dir: pathlib.Path, ref: str) -> Iterator[tuple[pathlib.Path, tuple[str, ...]]]:
    root = pathlib.Path(repo_dir).resolve()
    with tempfile.TemporaryDirectory(prefix="ouroboros-size-ratchet-") as raw_temp:
        snapshot = pathlib.Path(raw_temp)
        paths: list[str] = []
        for path, data in _gated_blobs(root, ref):
            destination = snapshot.joinpath(*pathlib.PurePosixPath(path).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            paths.append(path)
        yield snapshot, tuple(paths)


def _tree_line_counts(root: pathlib.Path, ref: str, paths: Iterable[str]) -> dict[str, int]:
    """The inventory's line count of each gated module among ``paths`` that ``ref``'s tree holds, read
    offline within ``_GIT_READ_SECONDS`` as the pulse reads: a partial clone fetches nothing, and an
    object it lacks or a timeout raises (``SizeRatchetRefUnavailable``, ``subprocess.TimeoutExpired``)."""
    from ouroboros.reference_books import _OFFLINE_GIT

    offline = {"env": {**os.environ, **_OFFLINE_GIT}, "timeout": _GIT_READ_SECONDS}
    return {path: len(_canonical_text(data).splitlines())
            for path, data in _gated_blobs(root, ref, frozenset(paths), **offline)}


def collect_size_ratchet_inventory_at_ref(repo_dir: pathlib.Path, ref: str) -> SizeRatchetInventory:
    """Collect the canonical inventory from immutable Git blobs at ``ref``."""
    with _git_source_snapshot(repo_dir, ref) as (snapshot, paths):
        return collect_size_ratchet_inventory(snapshot, repo_paths=paths)


def module_is_grandfathered(path: str) -> bool:
    """Return whether the exact repo-relative path is current module debt."""
    return _exact_repo_relative_path(path) in GIANT_PATHS


def function_is_grandfathered(path: str, qualname: str) -> bool:
    """Return whether the exact (repo-relative path, qualname) key is debt."""
    return (_exact_repo_relative_path(path), str(qualname)) in FUNCTION_DEBT


def _literal_assignments(text: str) -> dict[str, Any]:
    tree = ast.parse(text, filename=SIZE_RATCHET_MANIFEST_PATH)
    values: dict[str, Any] = {}
    for index, node in enumerate(tree.body):
        if (
            index == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            raise ValueError("size manifest is data-only: expected literal assignments")
        name = node.targets[0].id
        if name in values:
            raise ValueError(f"duplicate size manifest assignment: {name}")
        try:
            if isinstance(node.value, ast.Dict):
                keys = [ast.literal_eval(key) for key in node.value.keys]
                if len(keys) != len(set(keys)):
                    raise ValueError(f"size manifest dict contains duplicate keys: {name}")
            values[name] = ast.literal_eval(node.value)
        except (TypeError, ValueError) as exc:
            if str(exc).startswith("size manifest dict contains duplicate keys"):
                raise
            raise ValueError(f"size manifest assignment must be literal: {name}") from exc
    return values


def parse_size_ratchet_manifest(text: str) -> SizeRatchetManifest:
    """Parse the checked-in data-only manifest without executing it."""
    values = _literal_assignments(text)
    required = {
        "BASELINE_SOURCE_SHA",
        "GIANT_PATHS",
        "FUNCTION_DEBT",
        "BAND_BASELINE_PATHS",
        "BAND_PATHS",
        "BYTE_BASELINE_DEBT",
        "BYTE_DEBT",
    }
    missing = sorted(required - values.keys())
    if missing:
        raise ValueError(f"size manifest missing assignments: {', '.join(missing)}")
    extra = sorted(values.keys() - required)
    if extra:
        raise ValueError(f"size manifest has unexpected assignments: {', '.join(extra)}")

    def manifest_path(raw: str, label: str) -> str:
        try:
            return _exact_repo_relative_path(raw)
        except ValueError as exc:
            raise ValueError(f"{label} path is not canonical POSIX repo-relative: {raw!r}") from exc

    def exact_paths(items: Any, label: str) -> frozenset[str]:
        if not isinstance(items, tuple):
            raise ValueError(f"{label} must be a tuple")
        if not all(isinstance(item, str) for item in items):
            raise ValueError(f"{label} paths must be strings")
        paths = tuple(manifest_path(item, label) for item in items)
        if len(paths) != len(set(paths)):
            raise ValueError(f"{label} contains duplicate or colliding paths")
        for raw, path in zip(items, paths):
            if raw != path:
                raise ValueError(f"{label} path is not canonical POSIX repo-relative: {raw!r}")
        return frozenset(paths)

    giant_paths = exact_paths(values["GIANT_PATHS"], "GIANT_PATHS")
    band_baseline_paths = exact_paths(values["BAND_BASELINE_PATHS"], "BAND_BASELINE_PATHS")
    raw_functions = values["FUNCTION_DEBT"]
    if not isinstance(raw_functions, tuple):
        raise ValueError("FUNCTION_DEBT must be a tuple")
    function_items: list[tuple[str, str]] = []
    for item in raw_functions:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], str)
            or not isinstance(item[1], str)
            or not item[1]
        ):
            raise ValueError("FUNCTION_DEBT entries must be (path, nonempty qualname) string pairs")
        rel = manifest_path(item[0], "FUNCTION_DEBT")
        function_items.append((rel, item[1]))
    if len(function_items) != len(set(function_items)):
        raise ValueError("FUNCTION_DEBT contains duplicate or colliding keys")
    for raw, (path, _qualname) in zip(raw_functions, function_items):
        if raw[0] != path:
            raise ValueError(f"FUNCTION_DEBT path is not canonical POSIX repo-relative: {raw[0]!r}")
    function_debt = frozenset(function_items)

    raw_band = values["BAND_PATHS"]
    if not isinstance(raw_band, dict):
        raise ValueError("BAND_PATHS must be a dict")
    band_paths: dict[str, str | None] = {}
    for path, rationale in raw_band.items():
        if not isinstance(path, str):
            raise ValueError("BAND_PATHS keys must be strings")
        rel = manifest_path(path, "BAND_PATHS")
        if rel in band_paths:
            raise ValueError(f"BAND_PATHS contains canonical path collision: {rel}")
        if path != rel:
            raise ValueError(f"BAND_PATHS path is not canonical POSIX repo-relative: {path!r}")
        if rationale is not None and (not isinstance(rationale, str) or not rationale.strip()):
            raise ValueError(f"BAND_PATHS rationale must be nonblank or None: {rel}")
        band_paths[rel] = rationale

    def byte_map(raw: Any, label: str) -> dict[str, int]:
        if not isinstance(raw, dict):
            raise ValueError(f"{label} must be a dict")
        parsed: dict[str, int] = {}
        for path, count in raw.items():
            if not isinstance(path, str):
                raise ValueError(f"{label} keys must be strings")
            rel = manifest_path(path, label)
            if rel in parsed:
                raise ValueError(f"{label} contains canonical path collision: {rel}")
            if path != rel:
                raise ValueError(f"{label} path is not canonical POSIX repo-relative: {path!r}")
            if isinstance(count, bool) or not isinstance(count, int) or count <= MAX_MODULE_BYTES:
                raise ValueError(f"{label} must store exact byte counts above {MAX_MODULE_BYTES}: {rel}")
            parsed[rel] = count
        return parsed

    sha = values["BASELINE_SOURCE_SHA"]
    if not isinstance(sha, str) or len(sha) != 40 or any(char not in "0123456789abcdef" for char in sha):
        raise ValueError("BASELINE_SOURCE_SHA must be a lowercase full commit SHA")
    return SizeRatchetManifest(
        baseline_source_sha=sha,
        giant_paths=giant_paths,
        function_debt=function_debt,
        band_baseline_paths=band_baseline_paths,
        band_paths=band_paths,
        byte_baseline_debt=byte_map(values["BYTE_BASELINE_DEBT"], "BYTE_BASELINE_DEBT"),
        byte_debt=byte_map(values["BYTE_DEBT"], "BYTE_DEBT"),
    )


def load_size_ratchet_manifest(path: pathlib.Path) -> SizeRatchetManifest:
    return parse_size_ratchet_manifest(path.read_text(encoding="utf-8"))


_CHECKED_IN_MANIFEST = load_size_ratchet_manifest(pathlib.Path(__file__).with_name("size_ratchet_manifest.py"))
GIANT_PATHS = _CHECKED_IN_MANIFEST.giant_paths
FUNCTION_DEBT = _CHECKED_IN_MANIFEST.function_debt


def validate_manifest_transition(
    current: SizeRatchetManifest,
    previous: SizeRatchetManifest,
    line_counts: Mapping[str, int] | None = None,
    recorded: Mapping[str, str | None] | None = None,
) -> list[str]:
    """Validate shrink-only debt and rationale authority against a previous manifest (the parent's,
    or the event base's across an interval). A recorded band rationale may be replaced by another
    (Git keeps the old text), never dropped; a new entry needs one. ``line_counts`` are the
    candidate tree's module lines: an entry with a reason leaves with its module or with the band,
    never while the module holds 1001-1600 lines. ``recorded`` are the reasons a drop is judged
    against, the previous manifest's unless a pairwise check names its fork point's."""
    errors: list[str] = []
    if current.baseline_source_sha != previous.baseline_source_sha:
        errors.append("BASELINE_SOURCE_SHA is immutable")
    if current.band_baseline_paths != previous.band_baseline_paths:
        errors.append("BAND_BASELINE_PATHS is immutable")
    if dict(current.byte_baseline_debt) != dict(previous.byte_baseline_debt):
        errors.append("BYTE_BASELINE_DEBT is immutable")

    for path in sorted(current.giant_paths - previous.giant_paths):
        errors.append(f"new module debt above {MAX_MODULE_LINES} lines: {path}")
    added_functions = current.function_debt - previous.function_debt
    removed_functions = previous.function_debt - current.function_debt
    # A same-qualname relocation — the function left exactly one path and appeared
    # at exactly one other in the same transition — moves existing debt, it does
    # not create it: the count is unchanged and the ratchet still names the
    # function. A fresh >300-line function, a swap onto a different qualname, or
    # an ambiguous many-to-one move is still refused.
    relocated_functions = {
        (path, qualname)
        for path, qualname in added_functions
        if sum(1 for _p, q in removed_functions if q == qualname) == 1
        and sum(1 for _p, q in added_functions if q == qualname) == 1
    }
    for path, qualname in sorted(added_functions - relocated_functions):
        errors.append(f"new function debt above {MAX_FUNCTION_LINES} lines: {path}:{qualname}")

    previous_band = set(previous.band_paths)
    for path in sorted(set(current.band_paths) - previous_band):
        if not (current.band_paths[path] or "").strip():
            errors.append(f"new or re-entered 1001-1600 path needs a nonblank rationale: {path}")
    reasons = previous.band_paths if recorded is None else recorded
    for path in sorted(path for path, reason in reasons.items() if reason is not None):
        lines = (line_counts or {}).get(path, 0)
        if path not in current.band_paths and TARGET_MODULE_LINES < lines <= MAX_MODULE_LINES:
            errors.append(f"band rationale dropped: {path} (entry removed at {lines} lines)")
        # A blank string never parses; the check still holds for an in-memory candidate.
        elif path in current.band_paths and not (current.band_paths[path] or "").strip():
            errors.append(f"band rationale dropped: {path}")

    for path in sorted(set(current.byte_debt) - set(previous.byte_debt)):
        errors.append(f"new or re-entered module debt above {MAX_MODULE_BYTES} UTF-8 bytes: {path}")
    for path in sorted(set(current.byte_debt) & set(previous.byte_debt)):
        if current.byte_debt[path] > previous.byte_debt[path]:
            errors.append(f"byte debt grew: {path} {previous.byte_debt[path]} -> {current.byte_debt[path]}")
    return errors


def _manifest_inventory_errors(
    manifest: SizeRatchetManifest,
    inventory: SizeRatchetInventory,
) -> list[str]:
    errors: list[str] = []

    for label, live, recorded, kept in (
        ("GIANT_PATHS", inventory.giant_paths, manifest.giant_paths, frozenset()),
        ("FUNCTION_DEBT", inventory.function_debt, manifest.function_debt, frozenset()),
        # A band entry stays while its module sits at 1501-1600 lines: such
        # modules mostly drift across 1500 and back in changes that never touch
        # them, and the entry keeps its recorded reason for the return.
        ("BAND_PATHS", inventory.band_paths, frozenset(manifest.band_paths), inventory.above_band_paths),
    ):
        for item in sorted(live - recorded):
            errors.append(f"{label} missing live entry: {item!r}")
        for item in sorted(recorded - live - kept):
            errors.append(f"{label} contains stale entry: {item!r}")
    if dict(inventory.byte_debt) != dict(manifest.byte_debt):
        errors.append(f"BYTE_DEBT differs from live exact counts: live={dict(inventory.byte_debt)!r}")
    return errors


def touched_band_errors(
    manifest: SizeRatchetManifest, line_counts: Mapping[str, int], touched: Iterable[str],
) -> list[str]:
    """A module of 1001-1600 lines whose file a change touched carries a nonblank band rationale.

    Untouched modules keep the record they have (a 1501-1600 module needs none, a baseline entry
    may stay ``None``), so a check of an unchanged tree never turns red; a touched 1001-1500 module
    without an entry is already the exactness check's missing live entry."""
    errors: list[str] = []
    for path in sorted(set(touched)):
        lines = line_counts.get(path)
        if (lines is None or not TARGET_MODULE_LINES < lines <= MAX_MODULE_LINES
                or (manifest.band_paths.get(path) or "").strip()):
            continue
        if lines > BAND_MODULE_MAX_LINES or path in manifest.band_paths:
            errors.append(f"touched {lines}-line module needs a nonblank band rationale: {path}")
    return errors


def _touched_paths(root: pathlib.Path, base: str, candidate: str | None) -> frozenset[str]:
    """Paths whose file differs between ``base`` and ``candidate`` (a tree-ish; ``None`` is the
    worktree with its untracked files: a file only the index dropped, ``git rm --cached``, is
    touched when Git would add it with other content or mode); a Git failure raises."""
    def names(*args: str, env: Mapping[str, str] | None = None) -> set[str]:
        run = subprocess.run(["git", "--no-optional-locks", *args], cwd=root, check=True, capture_output=True, env=env)
        return {item.decode("utf-8") for item in run.stdout.split(b"\0") if item}

    if candidate is not None:
        return frozenset(names("diff-tree", "-r", "--no-renames", "--name-only", "-z", base, candidate))
    changed = names("diff", "--no-renames", "--name-only", "-z", base, "--")
    untracked, same = names("ls-files", "--others", "--exclude-standard", "-z"), set()
    if kept := sorted(changed & untracked):  # deleted from the index, still on disk: add it to a scratch index
        with tempfile.TemporaryDirectory(prefix="ouroboros-ratchet-index-") as tmp:
            scratch = {**os.environ, "GIT_INDEX_FILE": os.path.join(tmp, "index"), "GIT_LITERAL_PATHSPECS": "1"}
            names("update-index", "--add", "--info-only", "--", *kept, env=scratch)
            same = set(kept) - names("diff-index", "--cached", "--name-only", "-z", base, "--", *kept, env=scratch)
    return frozenset((changed | untracked) - same)


def _touched_findings(
    root: pathlib.Path, manifest: SizeRatchetManifest, inventory: SizeRatchetInventory,
    base: str, candidate: str | None, *, staged: bool = False,
) -> list[str]:
    """``touched_band_errors`` of a candidate's inventory against ``base``, or a ``partial:``
    finding when Git cannot list what the candidate touched."""
    label = "staged " if staged else ""
    try:
        touched = _touched_paths(root, base, candidate)
    except (OSError, UnicodeDecodeError, subprocess.CalledProcessError) as exc:
        return [_partial_finding(f"{label}touched-file list", exc, "band rationales of touched modules")]
    return [f"{'staged: ' if staged else ''}{error}"
            for error in touched_band_errors(manifest, inventory.line_counts(), touched)]


def _parent_base_fabrication_errors(
    manifest: SizeRatchetManifest,
    inventory: SizeRatchetInventory,
) -> list[str]:
    """A degraded parent base is refused only for debt its manifest declares and its own tree lacks.

    Debt the parent's tree holds and its manifest omits makes that parent honestly red; its manifest
    is then stricter than the tree and lends the tip nothing (a tip that keeps the debt fails its own
    live check, and the transition reads the debt as new), so a fix-forward of a red parent passes.
    A band entry of a module that grew above the band is the same under-declaration."""
    errors: list[str] = []
    for label, live, recorded, kept in (
        ("GIANT_PATHS", inventory.giant_paths, manifest.giant_paths, frozenset()),
        ("FUNCTION_DEBT", inventory.function_debt, manifest.function_debt, frozenset()),
        ("BAND_PATHS", inventory.band_paths, frozenset(manifest.band_paths),
         inventory.above_band_paths | inventory.giant_paths),
    ):
        for item in sorted(recorded - live - kept):
            errors.append(f"{label} contains stale entry: {item!r}")
    live_bytes = dict(inventory.byte_debt)
    for path, recorded_bytes in sorted(dict(manifest.byte_debt).items()):
        if recorded_bytes > live_bytes.get(path, 0):
            errors.append(f"BYTE_DEBT declares more than the tree holds: {path!r}")
    return errors


def _bootstrap_baseline_errors(
    manifest: SizeRatchetManifest,
    inventory: SizeRatchetInventory,
) -> list[str]:
    """A fresh bootstrap seeds its immutable baselines from its own candidate tree."""
    errors: list[str] = []
    if manifest.band_baseline_paths != inventory.band_paths:
        errors.append("BAND_BASELINE_PATHS differs from the bootstrap candidate inventory")
    if dict(manifest.byte_baseline_debt) != dict(inventory.byte_debt):
        errors.append("BYTE_BASELINE_DEBT differs from the bootstrap candidate inventory")
    return errors


def _git_show_manifest(repo_dir: pathlib.Path, ref: str, manifest_path: str) -> str | None:
    """Return None only when a readable tree lacks the manifest, never on a read failure."""
    result = subprocess.run(
        ["git", "show", f"{ref}:{manifest_path}"],
        cwd=repo_dir,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return result.stdout
    listed = subprocess.run(
        ["git", "ls-tree", "--name-only", ref, "--", manifest_path],
        cwd=repo_dir, check=False, capture_output=True, text=True,
    )
    if listed.returncode == 0 and not listed.stdout.strip():
        return None
    detail = (listed.stderr if listed.returncode else result.stderr).strip().splitlines()
    raise SizeRatchetRefUnavailable(
        f"size-ratchet comparison ref {ref} is unavailable in this checkout: "
        f"{detail[0] if detail else 'git show failed'}"
    )


def _staged_manifest_inventory(
    repo_dir: pathlib.Path,
    index_tree: str,
    manifest_path: str,
) -> tuple[str | None, SizeRatchetManifest | None, SizeRatchetInventory | None]:
    """Read one immutable staged projection and label any typed failure."""
    staged_text = _git_show_manifest(repo_dir, index_tree, manifest_path)
    if staged_text is None:
        return None, None, None
    try:
        staged = parse_size_ratchet_manifest(staged_text)
        inventory = collect_size_ratchet_inventory_at_ref(repo_dir, index_tree)
    except SizeRatchetRefUnavailable:
        raise
    except ValueError as exc:
        raise ValueError(f"staged: {exc}") from exc
    return staged_text, staged, inventory


def _commit_parents(repo_dir: pathlib.Path, commit: str) -> list[str]:
    """Read exact parents from the object: a shallow history walk hides them."""
    raw = subprocess.run(
        ["git", "cat-file", "commit", commit],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    ).stdout
    header = raw.split(b"\n\n", 1)[0].split(b"\n")
    return [line[len(b"parent "):].decode("ascii") for line in header if line.startswith(b"parent ")]


def resolve_committed_manifest_text(
    repo_dir: pathlib.Path,
    *,
    manifest_path: str = SIZE_RATCHET_MANIFEST_PATH,
) -> str | None:
    """Merge-aware committed manifest authority for the checkout's ``HEAD``.

    The committed manifest from ``HEAD``'s tree; when that tree lacks it, the
    first parent (in parent order) whose tree carries it — a merge that landed
    the manifest through EITHER parent line keeps its authority, with no
    first-parent history replay. ``None`` means no committed manifest exists on
    ``HEAD`` or any of its parents: a bootstrap, accepted from the current tree
    (interval archaeology is an owner-accepted tradeoff — the official
    repository CI enforces the pairwise base-vs-tip transition instead). An
    unreadable ``HEAD`` or parent raises: only absence authorizes a bootstrap.
    """
    root = pathlib.Path(repo_dir).resolve()
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    text = _git_show_manifest(root, head, manifest_path)
    if text is not None:
        return text
    for parent in _commit_parents(root, head):
        text = _git_show_manifest(root, parent, manifest_path)
        if text is not None:
            return text
    return None


def _staged_tree_without_index_lock(root: pathlib.Path) -> str:
    """Return the staged tree id (``git write-tree``) without taking ``index.lock``.

    ``git write-tree`` rewrites the cache-tree extension into the index and
    therefore holds ``.git/index.lock`` with ``LOCK_DIE_ON_ERROR``: any
    concurrent ``git status`` / ``git diff`` refresh of the same checkout
    (parallel test workers, an agent shell, an editor) makes it die with exit
    128 even though the staged content is perfectly readable. The validator only
    needs the tree id, so it writes the tree from a private copy of the index
    (``GIT_INDEX_FILE``): same staged snapshot, no lock on the live index.
    An index without a checkout-level index file (bare/odd layouts) falls back
    to the plain command.
    """
    index_path = subprocess.run(
        ["git", "rev-parse", "--git-path", "index"],
        cwd=root, check=True, capture_output=True, text=True,
    ).stdout.strip()
    index_file = pathlib.Path(index_path)
    if not index_file.is_absolute():
        index_file = root / index_file
    if not index_file.is_file():
        return subprocess.run(
            ["git", "write-tree"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
    with tempfile.TemporaryDirectory(prefix="ouroboros-ratchet-index-") as tmp:
        private_index = pathlib.Path(tmp) / "index"
        private_index.write_bytes(index_file.read_bytes())
        env = dict(os.environ)
        env["GIT_INDEX_FILE"] = str(private_index)
        return subprocess.run(
            ["git", "write-tree"], cwd=root, check=True, capture_output=True, text=True, env=env
        ).stdout.strip()


def _partial_finding(comparison: str, exc: Exception, unchecked: str) -> str:
    """Name the unreadable comparison and the checks it prevented."""
    stderr = getattr(exc, "stderr", None) or ""
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", "replace")
    detail = next(iter(stderr.strip().splitlines()), str(exc))
    return f"partial: {comparison} unavailable ({type(exc).__name__}: {detail}); not checked: {unchecked}"


def _validate_manifest_candidate(
    root: pathlib.Path,
    current_text: str,
    *,
    manifest_path: str,
    include_staged: bool,
    inventory: SizeRatchetInventory | None = None,
) -> list[str]:
    """Shared exactness + merge-aware transition core for live and in-memory candidates."""
    current = parse_size_ratchet_manifest(current_text)
    inventory = inventory if inventory is not None else collect_size_ratchet_inventory(root)
    errors = _manifest_inventory_errors(current, inventory)

    try:
        previous_text = resolve_committed_manifest_text(root, manifest_path=manifest_path)
        previous = parse_size_ratchet_manifest(previous_text) if previous_text is not None else None
    except (OSError, SyntaxError, ValueError, subprocess.CalledProcessError) as exc:
        # Unreadable or unparseable is not absent. Keep the live exactness
        # findings without allowing an unknown authority to authorize growth.
        unchecked = "shrink-only transition" + (" and staged index" if include_staged else "")
        errors.append(_partial_finding("committed size-ratchet manifest", exc, unchecked))
        return errors
    if previous is None:
        errors.extend(f"bootstrap: {error}" for error in _bootstrap_baseline_errors(current, inventory))
    else:
        if current_text != previous_text:
            errors.extend(validate_manifest_transition(current, previous, inventory.line_counts()))
        errors.extend(_touched_findings(root, current, inventory, "HEAD", None))

    if not include_staged:
        return errors

    try:
        head_tree = subprocess.run(
            ["git", "rev-parse", "HEAD^{tree}"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
        index_tree = _staged_tree_without_index_lock(root)
    except (OSError, subprocess.CalledProcessError, SizeRatchetRefUnavailable) as exc:
        errors.append(_partial_finding("staged index tree", exc, "staged exactness and transition"))
        return errors
    if index_tree == head_tree:
        return errors
    try:
        staged_text, staged, staged_inventory = _staged_manifest_inventory(root, index_tree, manifest_path)
    except (OSError, subprocess.CalledProcessError, SizeRatchetRefUnavailable) as exc:
        # Malformed staged content still raises; unavailable objects retain
        # the findings already collected and explicitly disclose the gap.
        errors.append(_partial_finding("staged index inventory", exc, "staged exactness and transition"))
        return errors
    if staged_text is None:
        if previous is None:
            errors.append("staged: size-ratchet bootstrap manifest is missing from the changed index")
        else:
            errors.append("staged: size-ratchet manifest was removed after bootstrap")
        return errors
    assert staged is not None and staged_inventory is not None
    errors.extend(f"staged: {error}" for error in _manifest_inventory_errors(staged, staged_inventory))
    if previous is None:
        errors.extend(
            f"staged bootstrap: {error}" for error in _bootstrap_baseline_errors(staged, staged_inventory)
        )
        return errors
    if staged_text != previous_text:
        errors.extend(f"staged: {error}" for error in validate_manifest_transition(
            staged, previous, staged_inventory.line_counts()))
    errors.extend(_touched_findings(root, staged, staged_inventory, head_tree, index_tree, staged=True))
    return errors


def validate_size_ratchet(
    repo_dir: pathlib.Path,
    *,
    manifest_path: str = SIZE_RATCHET_MANIFEST_PATH,
    inventory: SizeRatchetInventory | None = None,
) -> list[str]:
    """Validate live and staged candidates against the merge-aware committed authority.

    Enforcement contract: the OFFICIAL repository's CI ``size_ratchet`` lane
    BLOCKS on these findings (tip exactness, except that a band entry may stay
    while its module sits at 1501-1600 lines, the rationale of each module the
    candidate touched against ``HEAD``, plus the pairwise base-vs-tip
    transition); every local surface (default pytest lanes exclude the marker;
    ``check_worktree_readiness`` and ``codebase_health`` report the findings)
    only WARNS. There is no committed-history replay: the previous manifest
    resolves from ``HEAD`` or any of its parents, and a checkout with no
    committed manifest anywhere bootstraps from its own tree — a locally
    evolved fork is never trapped by structural debt it inherited.

    An unreadable or unparseable committed authority, or an unavailable staged
    tree/inventory, retains the live findings plus a ``partial:`` finding naming
    the unchecked comparisons. It never becomes an empty PASS or a bootstrap.
    Malformed live or staged candidate content still raises.
    """
    root = pathlib.Path(repo_dir).resolve()
    current_path = root.joinpath(*pathlib.PurePosixPath(manifest_path).parts)
    current_text = current_path.read_text(encoding="utf-8")
    return _validate_manifest_candidate(root, current_text, manifest_path=manifest_path,
                                        include_staged=True, inventory=inventory)


def validate_size_ratchet_candidate(
    repo_dir: pathlib.Path,
    candidate_text: str,
    *,
    manifest_path: str = SIZE_RATCHET_MANIFEST_PATH,
) -> list[str]:
    """Validate one rendered in-memory manifest BEFORE it is written to disk.

    Pure candidate mode for ``scripts/regenerate_size_ratchet.py``: the same
    live-tree exactness, bootstrap, and shrink-only transition checks as
    ``validate_size_ratchet``, with no staged-index checks and no filesystem
    write first. The manifest module's own metrics sit far below every debt
    threshold today (an observation, not a structural guarantee), which keeps
    them out of the debt sets and makes validation against the current live
    inventory exact even while the old manifest bytes are still on disk.
    """
    root = pathlib.Path(repo_dir).resolve()
    return _validate_manifest_candidate(root, candidate_text, manifest_path=manifest_path, include_staged=False)


def validate_size_ratchet_transition_against_base(
    repo_dir: pathlib.Path,
    base_ref: str | None,
    *,
    manifest_path: str = SIZE_RATCHET_MANIFEST_PATH,
) -> list[str]:
    """Pairwise (interval-form) shrink-only check of HEAD's manifest vs a base.

    CI passes the event base (PR base.sha / push event.before) via
    ``OURO_SIZE_RATCHET_BASE_REF``. Base semantics — every hole here is a
    laundering vector, so degradations are deliberate and narrow: all-zeros
    (new-branch/tag push) degrades to HEAD's parent, never skips; a resolvable
    base WITHOUT the manifest FAILS (delete-then-rebootstrap laundering; true
    first adoption re-runs with a post-adoption base); empty/unresolvable
    (force-push loss) degrades to HEAD's parent whose manifest is first
    validated against the parent's own tree (fabricated bases are refused);
    no parent manifest at all = bootstrap, transition skipped. An unreadable
    tip, base or parent raises rather than passing as absent; unavailable
    parent inventory produces a failing finding, never a false PASS. A module
    HEAD changed since its merge-base with the base answers ``touched_band_errors``
    even when the manifest did not change (a moved-on base, ahead of HEAD, lends
    HEAD none of its own touches or reasons); with the parent degradation a merge answers only
    for what it changed against every parent, so a target merged into a branch lends the branch
    none of the target's touches. HEAD's line counts are read strictly, and a
    blob or touched list Git cannot give is a ``partial:`` finding, never absence."""
    root = pathlib.Path(repo_dir).resolve()
    tip_text = _git_show_manifest(root, "HEAD", manifest_path)
    if tip_text is None:
        return ["pairwise: HEAD does not carry the size-ratchet manifest"]

    ref = (base_ref or "").strip()
    if ref and not ref.strip("0"):
        ref = ""  # all-zeros: no event base — fall through to the parent degradation
    base_text: str | None = None
    base_commit = ""
    validate_parent_tree = False
    if ref:
        resolved = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
        if resolved.returncode == 0:
            base_commit = resolved.stdout.strip()
            base_text = _git_show_manifest(root, base_commit, manifest_path)
            if base_text is None:
                return [
                    f"pairwise: base {resolved.stdout.strip()[:12]} does not carry the "
                    "size-ratchet manifest — a deletion inside the interval retires the "
                    "ratchet's memory; for genuine first adoption re-run with a "
                    "post-adoption base"
                ]
    if base_text is None:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
        for parent in _commit_parents(root, head):
            base_text = _git_show_manifest(root, parent, manifest_path)
            if base_text is not None:
                validate_parent_tree = True  # the degraded parent base is always tree-verified
                base_commit = parent
                break
    if base_text is None:
        return []
    previous = parse_size_ratchet_manifest(base_text)
    if validate_parent_tree:
        # BEFORE the identical-text shortcut: a fabricated parent manifest that
        # pre-declares the tip's debt is byte-identical to the tip's manifest —
        # equality is exactly what the laundering constructs.
        try:
            parent_inventory = collect_size_ratchet_inventory_at_ref(root, base_commit)
            parent_errors = _parent_base_fabrication_errors(previous, parent_inventory)
        except Exception as exc:
            parent_errors = [f"pairwise-parent: inventory failed: {type(exc).__name__}: {exc}"]
        if parent_errors:
            return [
                "pairwise: the degraded parent-base manifest does not match the parent's own tree "
                "(a fabricated base cannot authorize a transition): " + "; ".join(parent_errors[:3])
            ]
    tip = parse_size_ratchet_manifest(tip_text)
    # HEAD's own change runs from its fork point with the base, the base itself for CI's bases (ancestors
    # of HEAD): a base ahead of HEAD (a target that moved on) lends HEAD neither its touches nor the
    # reasons it recorded, so a drop is judged against the fork's. A push that rewinds a published branch
    # (its `before` descends from HEAD) is out of scope: force-pushing `ouroboros` is forbidden by policy.
    fork = subprocess.run(["git", "merge-base", base_commit, "HEAD"], cwd=root, capture_output=True, text=True)
    since = fork.stdout.strip() if fork.returncode == 0 and fork.stdout.strip() else base_commit
    reasons = previous.band_paths
    try:
        touched = _touched_paths(root, since, "HEAD")
        if validate_parent_tree:  # no event base: a merge owes only what it changed against every parent
            for other in [parent for parent in _commit_parents(root, "HEAD") if parent != base_commit]:
                touched &= _touched_paths(root, other, "HEAD")
        if since != base_commit:
            forked = _git_show_manifest(root, since, manifest_path)
            reasons = parse_size_ratchet_manifest(forked).band_paths if forked else {}
        lines = _tree_line_counts(root, "HEAD", touched | (set(reasons) - set(tip.band_paths)))
        unread: list[str] = []
    except (OSError, subprocess.SubprocessError, SizeRatchetRefUnavailable) as exc:  # never read as absent
        touched, lines = frozenset(), {}
        unread = [_partial_finding("pairwise touched or recorded modules at HEAD", exc,
                                   "band rationales of touched modules and removed entries")]
    errors = [] if base_text == tip_text else validate_manifest_transition(tip, previous, lines, reasons)
    return errors + touched_band_errors(tip, lines, touched) + unread


def _metrics_from_inventory(inventory: SizeRatchetInventory) -> Dict[str, Any]:
    modules = inventory.modules
    functions = inventory.functions
    func_lens = [item.line_count for item in functions]
    py_files = [item for item in modules if item.path.endswith(".py")]
    js_files = [item for item in modules if item.path.endswith(".js")]
    hard_modules = [item for item in modules if item.line_count > MAX_MODULE_LINES]
    hard_functions = [item for item in functions if item.line_count > MAX_FUNCTION_LINES]
    return {
        "total_files": len(modules),
        "py_files": len(py_files),
        "js_files": len(js_files),
        "total_lines": sum(item.line_count for item in modules),
        "total_bytes": sum(item.utf8_bytes for item in modules),
        "total_functions": len(functions),
        "avg_function_length": round(sum(func_lens) / max(1, len(func_lens)), 1) if func_lens else 0,
        "max_function_length": max(func_lens) if func_lens else 0,
        "largest_files": [
            (item.path, item.line_count) for item in sorted(modules, key=lambda x: x.line_count, reverse=True)[:10]
        ],
        "longest_functions": [
            (item.path, item.line_start, item.line_count)
            for item in sorted(functions, key=lambda x: x.line_count, reverse=True)[:10]
        ],
        "target_drift_functions": [
            (item.path, item.line_start, item.line_count)
            for item in functions
            if item.line_count > TARGET_FUNCTION_LINES
        ],
        "grandfathered_functions": [
            (item.path, item.line_start, item.line_count)
            for item in hard_functions
            if (item.path, item.qualname) in FUNCTION_DEBT
        ],
        "oversized_functions": [
            (item.path, item.line_start, item.line_count)
            for item in hard_functions
            if (item.path, item.qualname) not in FUNCTION_DEBT
        ],
        "target_drift_modules": [
            (item.path, item.line_count) for item in modules if item.line_count > TARGET_MODULE_LINES
        ],
        "grandfathered_modules": [(item.path, item.line_count) for item in hard_modules if item.path in GIANT_PATHS],
        "oversized_modules": [(item.path, item.line_count) for item in hard_modules if item.path not in GIANT_PATHS],
    }


def compute_repo_complexity_metrics(
    repo_dir: pathlib.Path, *, inventory: SizeRatchetInventory | None = None,
) -> Dict[str, Any]:
    """Compute health metrics from the same production inventory as the hard gate."""
    return _metrics_from_inventory(inventory if inventory is not None else collect_size_ratchet_inventory(repo_dir))


def size_headroom_lines(
    inventory: SizeRatchetInventory, *, paths: Iterable[str] | None = None, limit: int = 5,
) -> list[str]:
    """Descriptive totals and per-unit capacity from the validation inventory.

    Show touched paths when supplied; otherwise show the closest ordinary
    boundaries before registered debt, so giant legacy files cannot hide a
    nearly-full ordinary module. Bounds are presentation only and disclosed.
    """
    selected = set(paths) if paths is not None else None
    lines = [f"Runtime functions: {len(inventory.functions)} (descriptive)."]
    modules = sorted(
        (m for m in inventory.modules if selected is None or m.path in selected),
        key=lambda m: (m.path in GIANT_PATHS or m.path in _CHECKED_IN_MANIFEST.byte_debt,
                       min((MAX_MODULE_LINES - m.line_count) / MAX_MODULE_LINES,
                           (MAX_MODULE_BYTES - m.utf8_bytes) / MAX_MODULE_BYTES), m.path),
    )
    for module in modules[:limit]:
        line_note = ("registered line debt" if module.path in GIANT_PATHS
                     else f"{MAX_MODULE_LINES - module.line_count} remaining")
        byte_note = ("registered byte debt" if module.path in _CHECKED_IN_MANIFEST.byte_debt
                     else f"{MAX_MODULE_BYTES - module.utf8_bytes} remaining")
        lines.append(f"{module.path}: {module.line_count}/{MAX_MODULE_LINES} lines ({line_note}); "
                     f"{module.utf8_bytes}/{MAX_MODULE_BYTES} UTF-8 bytes ({byte_note}).")
    if len(modules) > limit:
        lines.append(f"{len(modules) - limit} more modules omitted; codebase_health provides the overview.")
    functions_by_size = sorted(
        (f for f in inventory.functions if selected is None or f.path in selected),
        key=lambda f: ((f.path, f.qualname) in FUNCTION_DEBT, -f.line_count, f.path, f.qualname),
    )
    for function in functions_by_size[:limit]:
        note = ("registered function debt" if (function.path, function.qualname) in FUNCTION_DEBT
                else f"{MAX_FUNCTION_LINES - function.line_count} remaining")
        lines.append(f"{function.path}:{function.line_start} {function.qualname}: "
                     f"{function.line_count}/{MAX_FUNCTION_LINES} lines ({note}).")
    if len(functions_by_size) > limit:
        lines.append(f"{len(functions_by_size) - limit} more functions omitted.")
    return lines


DIFF_PULSE_QUESTION = (
    "Question: does each touched file still read as one coherent thought, and is all of this growth "
    "needed, or could the same behaviour live in fewer concepts, branches or state?"
)


def _untracked_lines(path: pathlib.Path) -> int:
    """Lines of an untracked file; 0 when unreadable or not UTF-8 text, as Git counts no lines of a binary."""
    try:
        return len(path.read_bytes().decode("utf-8").splitlines())
    except (OSError, UnicodeDecodeError):
        return 0


def _declared_tests(source: str, path: str) -> tuple[int, collections.Counter]:
    """A test module's items and its ``serial`` marks by resource, read from the text.

    A test function counts once per row of its literal ``parametrize`` lists; a computed
    list counts as one row and a bare mark under ``""``: what the source declares, not a
    collection.
    """
    nodes = list(ast.walk(ast.parse(source, filename=path)))
    calls = {id(node.func): node for node in nodes if isinstance(node, ast.Call)}
    items, marks = 0, collections.Counter()
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            items += math.prod(len(call.args[1].elts) for call in node.decorator_list
                               if isinstance(call, ast.Call) and getattr(call.func, "attr", "") == "parametrize"
                               and len(call.args) > 1 and isinstance(call.args[1], (ast.List, ast.Tuple)))
        elif isinstance(node, ast.Attribute) and node.attr == "serial" and getattr(node.value, "attr", "") == "mark":
            args = calls[id(node)].args if id(node) in calls else ()
            marks[str(args[0].value) if args and isinstance(args[0], ast.Constant) else ""] += 1
    return items, marks


def _recorded_test_seconds(paths: list[str]) -> tuple[float, int] | None:
    """What the last complete battery recorded for these test modules, on the slowest of
    its systems, and how many it did not record; ``None`` without a readable table (a file map
    per system whose values for them are finite, non-negative milliseconds)."""
    from ouroboros import config

    try:
        table = json.loads((pathlib.Path(config.DATA_DIR) / TEST_DURATIONS_PATH).read_text(encoding="utf-8"))
        systems = list(table["platforms"].values())
        if not all(isinstance(files, dict) for files in systems):
            return None
        recorded = []
        for path in paths:
            samples = [files[path] for files in systems if path in files]
            if any(type(value) not in (int, float) or not (math.isfinite(value) and value >= 0) for value in samples):
                return None  # every system's sample is checked before the slowest one is taken
            if samples:
                recorded.append(max(samples))
        seconds = sum(recorded) / 1000
    except Exception:  # a table of any shape Python cannot read is unknown, never a raise out of the pulse
        return None
    return (seconds, len(paths) - len(recorded)) if math.isfinite(seconds) else None


def _blob_texts(root: pathlib.Path, specs: list[str]) -> dict[str, str | None]:
    """The text of every git object spec (`rev:path`, `:path`), None where it is missing or absent from a
    partial clone (never fetched): one `git cat-file --batch` for all of them (a spec holding whitespace, or
    every spec when the batch input cannot be prepared, is read with its own `git show`)."""
    from ouroboros.reference_books import _OFFLINE_GIT, _git_bytes

    texts: dict[str, str | None] = {}
    batched = [spec for spec in specs if not any(char.isspace() for char in spec)]
    out = b""
    inputs = contextlib.ExitStack()
    try:
        if batched:
            try:
                source = inputs.enter_context(tempfile.TemporaryFile())
                source.write("".join(spec + "\n" for spec in batched).encode("utf-8"))
                source.seek(0)
            except OSError:
                batched = []  # only unstarted preparation falls back; a started batch is never repeated
        for spec in specs:
            if spec not in batched:
                raw = _git_bytes(root, "--no-optional-locks", "show", spec)
                texts[spec] = None if raw is None else raw.decode("utf-8", "replace")
        if batched:
            try:
                done = subprocess.run(["git", "--no-optional-locks", "cat-file", "--batch"], cwd=str(root),
                                      timeout=_GIT_READ_SECONDS, stdin=source, capture_output=True,
                                      env={**os.environ, **_OFFLINE_GIT})
                out = done.stdout if done.returncode == 0 else b""
            except (OSError, subprocess.SubprocessError):
                out = b""
    finally:
        with contextlib.suppress(OSError):
            inputs.close()  # a failed buffered write may fail again on close
    position = 0
    for spec in batched:  # `<oid> <type> <size>\n<bytes>\n`, or `<spec> missing\n`, in input order
        end = out.find(b"\n", position)
        if end < 0:
            texts[spec] = None
            continue
        header = out[position:end].split()
        position = end + 1
        if len(header) == 3 and header[2].isdigit():
            size = int(header[2])
            texts[spec] = out[position:position + size].decode("utf-8", "replace")
            position += size + 1
        else:
            texts[spec] = None
    return texts


def _change_texts(
    root: pathlib.Path, base: str, staged: bool, base_paths: list[str], current_paths: list[str],
) -> tuple[dict[str, str | None], dict[str, str | None]]:
    """Each path's text at ``base`` and in the candidate (the index when ``staged``, else the worktree),
    ``None`` where absent or unread. One `git cat-file --batch` a side: a `git show` per changed test
    module cost a large PR's commit fifty seconds of pulse (a spec with whitespace would split batch
    input; it is read alone)."""
    at_base = _blob_texts(root, [f"{base}:{path}" for path in base_paths])
    in_index = _blob_texts(root, [f":{path}" for path in current_paths]) if staged else {}

    def current(path: str) -> str | None:
        if staged:
            return in_index.get(f":{path}")
        try:
            return (root / path).read_bytes().decode("utf-8", "replace")
        except OSError:
            return None

    return ({path: at_base.get(f"{base}:{path}") for path in base_paths},
            {path: current(path) for path in current_paths})


def _suite_facts(
    rows: Mapping[str, tuple[int, int]], at_base: Mapping[str, str | None],
    current: Mapping[str, str | None], new: Iterable[str], unread: Iterable[str] = (),
) -> tuple[str, list[str]]:
    """The fact line's text on the suite and the sizes of ``rows``, the changed test sources
    with their added and removed lines: test modules left the module band, not the pulse. A
    module named ``unread`` (a side it has that was not read) is unreadable, never empty."""
    from ouroboros.test_selection import is_test_module

    added = removed = unreadable = 0
    marks: collections.Counter = collections.Counter()
    sized: list[tuple[int, int, str, str]] = []
    for path, (plus, minus) in rows.items():
        text = current.get(path)
        if text is not None:
            lines = len(text.splitlines())
            sized.append((minus - plus, -lines, path, f"{path} {lines} (+{plus}/-{minus})"))
        if not is_test_module(path):
            continue
        try:
            if path in unread:
                raise ValueError(path)
            items, had = _declared_tests(at_base.get(path) or "", path)
            count, has = _declared_tests(text or "", path)
        except (SyntaxError, ValueError, RecursionError, MemoryError):  # mid-edit or too deep: unread, never none
            unreadable += 1
            continue
        added, removed = added + max(count - items, 0), removed + max(items - count, 0)
        marks.update(has - had)
    items_fact = f"items +{added}/-{removed}" + (f" ({unreadable} unreadable)" if unreadable else "")
    resources = ", ".join(sorted(name or "bare" for name in marks))
    serial_fact = f"serial marks +{sum(marks.values())}" + (f" ({resources})" if marks else "")
    created = sum(1 for path in new if path in rows and (is_test_module(path) or path.endswith(".test.js")))
    recorded = _recorded_test_seconds([path for path in rows if is_test_module(path)])
    seconds_fact = ("recorded test-seconds unknown" if recorded is None
                    else f"{recorded[0]:.0f} recorded test-seconds of changed modules"
                    + (f" ({recorded[1]} not recorded)" if recorded[1] else ""))
    return f"tests: {items_fact}, new modules {created}, {serial_fact}, {seconds_fact}", [row[3] for row in sorted(sized)]


def _sizable_module_path(path: str) -> bool:
    """A gated module the pulse can size; a name the inventory rejects (a literal backslash in a POSIX file
    name) is counted in the change but not sized, as the worktree reader treats it, never an exception."""
    try:
        return _is_gated_module_path(_exact_repo_relative_path(path))
    except ValueError:
        return False


def diff_pulse(
    repo_dir: pathlib.Path, paths: Iterable[str] | None = None, *, staged: bool = False, limit: int = 5,
    subject_parent: str = "",
) -> str:
    """A change's size since its contribution base as one fact line, the touched books'
    balance, then one fixed question; ``""`` when Git cannot measure the checkout.

    The base is the book balance's (``reference_books.contribution_base``), so a branch's
    earlier commits stay in the totals and the files they created stay listed as new;
    without a cached official ref the line says so and measures from HEAD; it measures from
    HEAD too, naming the base, when the base's side cannot be read here (a partial clone never
    fetches it). ``subject_parent`` (a frozen review subject's parent) replaces both: every line but the
    books' balance, which names its own base, speaks of that subject's two sides. With no diff readable
    at all, the touched books' balance stands alone. ``staged`` reads the index (what a commit or a review
    subject holds) for the diff, the module sizes and the books' balance, otherwise the worktree and its
    untracked files. The staged change of a contribution that already has commits is one subject inside
    it: its owning manuals, directory fact and removed prose are read against HEAD under their own heading
    (``code_shape_facts.contact_notes``), so an earlier commit's manual or deletion is never called this
    change's, while the totals and the books' balance stay the contribution's and name its base. ``paths`` names the modules and books shown (an edit's files); omitted, every
    changed path is. A shown test source adds the suite's facts (declared items, new test modules,
    ``serial`` marks, recorded test-seconds, its lines); a shown Python source adds the code-shape line
    (``code_shape_facts``: module handles and the calls through them, re-exported names, a test's patched
    product-module names and ``git init`` call sites). A fact for the mind, never a gate: one shape and
    one question for any size; the list bounds are presentation only, counting the rest, every
    shown file's owning manuals are named, and a change that adds a runtime module says whether the
    hand-kept module directory is in it (``code_shape_facts.directory_note``).
    """
    from ouroboros.reference_books import _git_bytes, book_balance_note, contribution_base
    from ouroboros.tools.governance_context import BODY_INVARIANTS_CHAPTER as INVARIANTS

    root = pathlib.Path(repo_dir)
    upstream, merge_base = ("", "") if subject_parent else contribution_base(root)

    def diff(base: str, *options: str) -> bytes | None:
        return _git_bytes(root, "--no-optional-locks", "diff", *(("--cached",) if staged else ()),
                          "--no-renames", "-z", *options, base)

    def sides(base: str) -> tuple[dict[str, tuple[int, int]], list[str], set[str]] | None:
        numstat = diff(base, "--numstat")
        status = diff(base, "--name-status") if numstat is not None else None
        if status is None:
            return None
        counts: dict[str, tuple[int, int]] = {}
        for row in numstat.decode("utf-8", "replace").split("\0"):
            plus, _, rest = row.partition("\t")
            minus, _, path = rest.partition("\t")
            if path:  # a binary file's "-" counts no lines
                counts[path] = (int(plus) if plus.isdigit() else 0, int(minus) if minus.isdigit() else 0)
        fields = status.decode("utf-8", "replace").split("\0")  # `<A|D|M|T>\0<path>\0` per changed path
        states = dict(zip(fields[1::2], fields[0::2]))
        return (counts, [path for path, state in states.items() if state == "A"],
                {path for path, state in states.items() if state == "D"})

    for base in ((subject_parent,) if subject_parent else (merge_base, "HEAD") if merge_base else ("HEAD",)):
        if (read := sides(base)) is not None:
            break
    else:  # nothing to diff against here; the touched books keep whatever balance they have
        return book_balance_note(root, [str(path) for path in paths or ()], staged=staged)
    changed, new, gone = read
    # The staged change itself, where the contribution already has commits behind it (the gate's own subject).
    head = ((_git_bytes(root, "--no-optional-locks", "rev-parse", "--verify", "HEAD") or b"").decode().strip()
            if staged and base == merge_base else "")
    own = sides(head) if head and head != base else None
    if not staged:
        untracked = _git_bytes(root, "--no-optional-locks", "ls-files", "--others", "--exclude-standard", "-z")
        for path in (untracked or b"").decode("utf-8", "replace").split("\0"):
            if path:
                changed[path] = (_untracked_lines(root / path), 0)
                new.append(path)
    shown = list(dict.fromkeys(str(path) for path in paths)) if paths is not None else list(changed)

    def listed(items: list[str]) -> str:
        more = f" (+{len(items) - limit} more)" if len(items) > limit else ""
        return ", ".join(items[:limit]) + more if items else "none"

    suite = shape = ""
    rows = {path: changed[path] for path in shown if path in changed and path.endswith((".py", ".js"))
            and "tests" in pathlib.PurePosixPath(path).parts[:-1]}
    python = [path for path in shown if path in changed and path.endswith(".py")]
    # Staged, a module's size is the index's (read in the same batch), never the worktree's later edits.
    gated = [path for path in shown if _sizable_module_path(path)] if staged else []
    from ouroboros import code_shape_facts as shapes

    # Every changed governed text (a move between them is quiet); the staged change reads its own below.
    governed = [] if own else [path for path in changed if shapes.governed_text(path)]
    at_base, current = _change_texts(root, base, staged, [*python, *governed, shapes.MANIFEST_PATH], list(
        dict.fromkeys([*rows, *python, *gated, *governed, shapes.MANIFEST_PATH, INVARIANTS])))
    modules: list[tuple[GatedModule, int, int]] = []
    for path in shown:
        if staged:
            if (text := current.get(path)) is not None and path in gated:
                text = text.replace("\r\n", "\n").replace("\r", "\n")
                modules.append((GatedModule(path, len(text.splitlines()), len(text.encode())),
                                *changed.get(path, (0, 0))))
            continue
        try:
            modules.extend((module, *changed.get(module.path, (0, 0)))
                           for module in iter_gated_modules(root, repo_paths=[path]))
        except (OSError, ValueError):  # deleted, outside the checkout or not UTF-8 text: no size to show
            continue
    # Most grown first, then the largest: where the change put its weight.
    modules.sort(key=lambda row: (row[2] - row[1], -row[0].line_count, row[0].path))
    created = set(new)
    # A side the file has but that was not read is unknown to both readers, never an addition or a deletion.
    unread = [path for path in python if at_base[path] is None and path not in created
              or current[path] is None and path not in gone]
    if rows:
        facts, test_sizes = _suite_facts(rows, at_base, current, new, unread)
        suite = f"; {facts}, test module lines: {listed(test_sizes)}"
    if python:
        from ouroboros.code_shape_facts import module_names, pulse_line

        listing = _git_bytes(root, "--no-optional-locks", "ls-tree", "-r", "--name-only", "-z", base)
        before = None if listing is None else module_names(listing.decode("utf-8", "replace").split("\0"))
        after = None if before is None else (before - module_names(gone)) | module_names(created)
        shape = pulse_line([(path, at_base[path], current[path]) for path in python], before, after,
                           unreadable=unread, limit=limit)

    added, deleted = sum(plus for plus, _ in changed.values()), sum(minus for _, minus in changed.values())
    named = f"{upstream.removeprefix('refs/remotes/')} merge-base {merge_base[:12]}"
    since = (f"the subject's parent {base[:12]}" if subject_parent else named if base == merge_base else
             f"HEAD (contribution diff from {named} unavailable)" if merge_base else "HEAD (contribution base unavailable)")
    sizes = [f"{module.path} {module.line_count} (+{plus}/-{minus})" for module, plus, minus in modules]
    fact = (f"Diff pulse since {since}: files {len(changed)}, lines +{added}/-{deleted} (net {added - deleted:+d}); "
            f"added paths: {listed(new)}; module lines (target {TARGET_MODULE_LINES}, cap {MAX_MODULE_LINES}): "
            f"{listed(sizes)}{suite}.")
    # Where the body is touched the host names its manuals (BIBLE P1): owners per file, the directory fact (it
    # follows the shown files like its siblings; Git's own rename detection tells a move), then the prose that left.
    def contacts(base, changed, created, gone, shown, at_base, current):
        moved = {}
        if any(shapes.runtime_module(path) for path in gone) and any(
                path in created and shapes.runtime_module(path) for path in shown):
            pairs = (diff(base, "--name-status", "-M", "--diff-filter=R") or b"").decode("utf-8", "replace").split("\0")
            moved = dict(zip(pairs[2::3], pairs[1::3]))
        return shapes.contact_notes(shown, changed, created, gone, at_base, current, current[INVARIANTS], moved=moved,
                                    locator=f"git diff {'--cached ' if staged else ''}{base[:12]} --")

    if own:
        prose = [path for path in own[0] if shapes.governed_text(path)]
        notes = contacts(head, own[0], set(own[1]), own[2], list(own[0]) if paths is None else shown, *_change_texts(
            root, head, staged, [*prose, shapes.MANIFEST_PATH], [*prose, shapes.MANIFEST_PATH, INVARIANTS]))
        notes = [f"Of the staged change alone, since HEAD {head[:12]} (the totals above and the books' balance below "
                 "are the contribution's):", *notes] if any(notes) else []
    else:
        notes = contacts(base, changed, created, gone, shown, at_base, current)
    return "\n".join(part for part in (fact, shape, *notes, book_balance_note(root, shown, staged=staged),
                                       DIFF_PULSE_QUESTION) if part)


def compute_complexity_metrics(sections: List[Tuple[str, str]]) -> Dict[str, Any]:
    """Compatibility helper for callers that already hold in-memory sections."""
    modules: list[GatedModule] = []
    functions: list[GatedFunction] = []
    for raw_path, content in sections:
        rel = _section_repo_relative_path(raw_path)
        if not _is_gated_module_path(rel):
            continue
        raw = content.encode("utf-8")
        modules.append(GatedModule(rel, len(content.splitlines()), len(raw)))
        posix = pathlib.PurePosixPath(rel)
        if (
            rel.endswith(".py")
            and posix.name not in FUNCTION_COUNT_EXCLUDED_FILES
            and not any(part in _FUNCTION_SKIP_DIR_NAMES for part in posix.parts[:-1])
        ):
            try:
                tree = ast.parse(content, filename=rel)
            except SyntaxError as exc:
                raise ValueError(f"gated Python module has invalid syntax: {rel}") from exc
            functions.extend(_iter_lexical_functions(tree, rel))
    return _metrics_from_inventory(_inventory_of(tuple(sorted(modules)), tuple(sorted(functions))))


def collect_sections(
    repo_dir: pathlib.Path,
    drive_root: pathlib.Path,
) -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:
    """Compatibility collector backed by the untruncated production inventory."""
    del drive_root
    root = pathlib.Path(repo_dir).resolve()
    modules = tuple(iter_gated_modules(root))
    sections = [(f"repo/{module.path}", module._source_text) for module in modules]
    return sections, {
        "files": len(sections),
        "chars": sum(len(content) for _path, content in sections),
        "omitted": 0,
    }
