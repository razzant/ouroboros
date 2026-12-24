"""One skill's handlers run one at a time and another skill's run beside them (``one_handler``, ``one_async_handler``);
extension loads overlap while their importer-cache sweeps share one lock.

Every case here is EVENT-GATED: a handler stands inside until its gate opens, and one that has to wait is reported by
the lock it waits for. No case asserts a timing window as evidence.
"""
from __future__ import annotations

import asyncio
import inspect
import sys
import threading

import pytest

from ouroboros import extension_isolated_deps as deps
from ouroboros import extension_loader
from ouroboros.extension_plugin_api import PluginAPIImpl, _PluginAPIConfig
from tests._extension_loader_shared import _clear_loader_state, _prepare_extension  # noqa: F401  (autouse fixture)

GATE = 20.0  # generous upper bound: every wait below is released by an event


class _WatchedLock:
    """A lock that says when somebody finds it taken (and then waits as before) and when somebody gets it."""

    def __init__(self, inner, *, on_taken, on_got=lambda: None):
        self._inner, self._on_taken, self._on_got = inner, on_taken, on_got

    def acquire(self, blocking=True):
        got = self._inner.acquire(blocking=False)
        if not got:
            self._on_taken()
            got = blocking and self._inner.acquire(timeout=GATE)
            assert got or not blocking, "nobody ever freed the lock"
        if got:
            self._on_got()
        return got

    def release(self):
        self._inner.release()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *_exc):
        self.release()


# --------------------------------------------------------------------------
# The handlers of one skill, through the real PluginAPIImpl wrapper
# --------------------------------------------------------------------------

class _Skills:
    """Handlers as the server runs them: a coroutine on its loop, a plain function in a worker thread. ``waits`` is
    set when a handler of the skill in ``mine`` finds another one inside; ``on_got`` runs as one gets its turn."""

    def __init__(self, tmp_path, monkeypatch):
        self.root, self.seen, self.waits, self.on_got = tmp_path, [], threading.Event(), lambda: None
        real = deps._handler_lock(tmp_path / "mine")
        key = next(key for key, lock in deps._handler_locks.items() if lock is real)
        monkeypatch.setitem(deps._handler_locks, key,
                            _WatchedLock(real, on_taken=self.waits.set, on_got=lambda: self.on_got()))

    def start(self, kind, name, *, inside=None, leave=None, fails=False, folder="mine"):
        """Start a handler that says when it is inside and stays there until ``leave``. Each has a PluginAPI of its own,
        as after a reload: the folder makes the skill, however it is spelled."""
        def enter():
            self.seen.append(f"{name} in")
            if inside is not None:
                inside.set()

        def end(opened):
            assert opened, "the gate never opened"
            self.seen.append(f"{name} out")
            if fails:
                raise RuntimeError(name)

        def plain():
            enter()
            end(leave is None or leave.wait(GATE))

        async def coroutine():
            enter()
            await asyncio.sleep(0)
            end(leave is None or await asyncio.to_thread(leave.wait, GATE))

        api = PluginAPIImpl(_PluginAPIConfig(
            skill_name=folder, permissions=[], env_allowlist=[], state_dir=self.root, settings_reader=lambda: {},
            skill_dir=self.root / "elsewhere" / ".." / folder))
        handler = api._wrap_runtime_handler(coroutine if kind == "async" else plain)
        return asyncio.create_task(handler() if inspect.iscoroutinefunction(handler) else asyncio.to_thread(handler))


async def _reached(event):
    assert await asyncio.to_thread(event.wait, GATE), "the event never came"
    event.clear()


@pytest.mark.parametrize("second", ["sync", "async"])
@pytest.mark.parametrize("first", ["sync", "async"])
def test_a_skills_handlers_run_one_at_a_time_and_another_skills_run_beside_them(tmp_path, monkeypatch, first, second):
    """A skill author relies on it: the bundled Telegram card renderer reads a message id, awaits the send, then records
    the id. A coroutine that waits leaves the event loop to everybody else."""
    skills = _Skills(tmp_path, monkeypatch)

    async def main():
        inside, leave = threading.Event(), threading.Event()
        one = skills.start(first, "one", inside=inside, leave=leave)
        await _reached(inside)
        two = skills.start(second, "two")
        await _reached(skills.waits)
        await asyncio.wait_for(skills.start(second, "other skill", folder="other"), GATE)
        assert skills.seen == ["one in", "other skill in", "other skill out"]
        leave.set()
        await asyncio.wait_for(asyncio.gather(one, two), GATE)

    asyncio.run(main())
    assert skills.seen[3:] == ["one out", "two in", "two out"]


@pytest.mark.parametrize("cancelled", ["a waiting coroutine", "the request of a running thread"])
def test_a_cancellation_lets_nobody_in_beside_a_running_handler(tmp_path, monkeypatch, cancelled):
    """A coroutine cancelled while it waits holds nothing and frees nothing. Cancelling the request that awaits a plain
    handler does not end its thread, which keeps the skill until the handler really returns."""
    skills = _Skills(tmp_path, monkeypatch)

    async def main():
        inside, leave = threading.Event(), threading.Event()
        gone = running = skills.start("sync", "running", inside=inside, leave=leave)
        await _reached(inside)
        if cancelled == "a waiting coroutine":
            gone = skills.start("async", "cancelled")
            await _reached(skills.waits)
        gone.cancel()
        with pytest.raises(asyncio.CancelledError):
            await gone
        following = skills.start("sync", "following")
        await _reached(skills.waits)
        assert skills.seen == ["running in"]
        leave.set()
        await asyncio.wait_for(asyncio.gather(running, following, return_exceptions=True), GATE)

    asyncio.run(main())
    assert skills.seen == ["running in", "running out", "following in", "following out"]


@pytest.mark.parametrize("ending", ["cancelled", "cancelled as it gets its turn", "async error", "sync error"])
def test_a_handler_cancelled_or_failed_inside_frees_its_skill(tmp_path, monkeypatch, ending):
    skills = _Skills(tmp_path, monkeypatch)

    async def main():
        inside, leave = threading.Event(), threading.Event()
        if ending == "cancelled as it gets its turn":  # in the very step that takes the lock, before any await
            skills.on_got = lambda: asyncio.current_task().cancel()
        handler = skills.start("sync" if ending == "sync error" else "async", "ending", inside=inside, leave=leave,
                               fails=True)
        await _reached(inside)
        skills.on_got = lambda: None
        if ending == "cancelled":
            handler.cancel()
        elif ending.endswith("error"):
            leave.set()
        with pytest.raises(RuntimeError if ending.endswith("error") else asyncio.CancelledError):
            await asyncio.wait_for(handler, GATE)
        leave.set()
        await asyncio.wait_for(skills.start("async", "following"), GATE)

    asyncio.run(main())
    assert skills.seen[-2:] == ["following in", "following out"] and not skills.waits.is_set()


# --------------------------------------------------------------------------
# Extension loads, with real imports
# --------------------------------------------------------------------------

def test_two_no_deps_extension_loads_overlap_with_real_imports(tmp_path):
    """Two no-deps plugin imports run concurrently.

    Each plugin body blocks on a shared barrier at import time; a serialized
    lock would make the barrier time out instead of passing.
    """
    meeting = threading.Barrier(2)
    import builtins

    builtins._ouro_1195_meeting = meeting  # module-body rendezvous, removed below
    try:
        prepared = []
        for label in ("overlap_one", "overlap_two"):
            (tmp_path / label).mkdir(parents=True, exist_ok=True)
            prepared.append(_prepare_extension(
                tmp_path / label,
                label,
                (
                    "import builtins\n"
                    "builtins._ouro_1195_meeting.wait(timeout=5)\n"
                    "def register(api):\n"
                    f"    api.register_tool('ping', lambda ctx: '{label}', description='p', schema={{}})\n"
                ),
                permissions=["tool"],
            ))
        errors: list = []

        def load(loaded, drive_root):
            try:
                errors.append(extension_loader.load_extension(
                    loaded, lambda: {}, drive_root=drive_root, _force_in_process=True))
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=load, args=(loaded, drive_root))
            for loaded, _repo, drive_root in prepared
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=GATE)
        assert not any(thread.is_alive() for thread in threads), "no-deps loads were serialized"
        assert errors == [None, None], errors
        for label in ("overlap_one", "overlap_two"):
            name = extension_loader.extension_surface_name(label, "ping")
            assert extension_loader.get_tool(name) is not None
            extension_loader.unload_extension(label)
    finally:
        del builtins._ouro_1195_meeting


class _SweepGate:
    """A path-entry finder whose ``invalidate_caches`` runs INSIDE CPython's
    ``PathFinder.invalidate_caches`` sweep, after its snapshot of
    ``sys.path_importer_cache``.  It never claims a module."""

    def __init__(self, on_sweep):
        self._on_sweep = on_sweep

    def find_spec(self, fullname, target=None):
        return None

    def invalidate_caches(self):
        self._on_sweep()


def test_overlapping_loads_never_overlap_their_importer_cache_sweeps(tmp_path, monkeypatch):
    """The macOS CI failure of the overlap case above, made deterministic.

    ``PathFinder.invalidate_caches`` snapshots ``sys.path_importer_cache`` and
    then deletes each ``None`` entry by key; a second sweep that deletes the
    key first makes the earlier one raise ``KeyError`` (CI: ``python310.zip``)
    and the other plugin's rendezvous then breaks.  A gate parked in the cache
    pauses the first load INSIDE its sweep, before a ``None`` entry it still
    has to delete, until the second load has either swept past that entry (the
    race) or waits on the importer-cache lock (the repair).  Event-gated both
    ways; the plugin bodies still meet, so the sweep lock did not serialize
    the imports.
    """
    first_paused, second_moved = threading.Event(), threading.Event()
    waited: list = []

    def before_entry():
        if threading.current_thread().name == "sweep-first" and not first_paused.is_set():
            first_paused.set()
            waited.append(second_moved.wait(GATE))

    def after_entry():
        if threading.current_thread().name == "sweep-second":
            second_moved.set()

    monkeypatch.setattr(deps, "_lock", _WatchedLock(threading.RLock(), on_taken=after_entry))
    keys = [str(tmp_path / name) for name in ("gate-before", "absent.zip", "gate-after")]
    import builtins

    builtins._ouro_sweep_meeting = threading.Barrier(2)
    threads = []
    try:
        prepared = {}
        for label in ("sweep_one", "sweep_two"):
            (tmp_path / label).mkdir()
            prepared[label] = _prepare_extension(
                tmp_path / label,
                label,
                (
                    "import builtins\n"
                    "builtins._ouro_sweep_meeting.wait(timeout=5)\n"
                    "def register(api):\n"
                    f"    api.register_tool('ping', lambda ctx: '{label}', description='p', schema={{}})\n"
                ),
                permissions=["tool"],
            )
        # Appended last, in this order: the paused sweep has already snapshotted
        # the None entry it deletes once the gate returns.
        sys.path_importer_cache[keys[0]] = _SweepGate(before_entry)
        sys.path_importer_cache[keys[1]] = None
        sys.path_importer_cache[keys[2]] = _SweepGate(after_entry)
        results: dict = {}

        def load(label):
            loaded, _repo, drive_root = prepared[label]
            try:
                results[label] = extension_loader.load_extension(
                    loaded, lambda: {}, drive_root=drive_root, _force_in_process=True)
            except BaseException as exc:
                results[label] = exc

        first = threading.Thread(target=load, args=("sweep_one",), name="sweep-first")
        second = threading.Thread(target=load, args=("sweep_two",), name="sweep-second")
        first.start()
        threads.append(first)
        assert first_paused.wait(GATE), "the first load never entered its importer-cache sweep"
        second.start()
        threads.append(second)
        for thread in (first, second):
            thread.join(timeout=GATE * 2)
        assert not first.is_alive() and not second.is_alive(), "extension loads did not settle"
        assert waited == [True], "the second load neither swept nor waited on the importer-cache lock"
        assert results == {"sweep_one": None, "sweep_two": None}, results
        for label in prepared:
            extension_loader.unload_extension(label)
    finally:
        # A failed assertion can leave a load parked on a gate: open both and join
        # every started load before its hooks, and then the patched lock, go away.
        second_moved.set()
        builtins._ouro_sweep_meeting.abort()
        for thread in threads:
            thread.join(timeout=GATE)
        for key in keys:
            sys.path_importer_cache.pop(key, None)
        del builtins._ouro_sweep_meeting


def test_every_runtime_importer_cache_sweep_takes_the_shared_lock():
    """The race is a class: a direct sweep beside the helper would reopen it."""
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    sweeps: dict = {}
    for path in [*root.glob("ouroboros/**/*.py"), *root.glob("supervisor/**/*.py"),
                 root / "server.py", root / "launcher.py"]:
        text = path.read_text(encoding="utf-8")
        if "invalidate_caches" not in text:
            continue
        lines = [
            node.lineno for node in ast.walk(ast.parse(text))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "invalidate_caches"
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "importlib"
        ]
        if lines:
            sweeps[path.relative_to(root).as_posix()] = lines
    body, start = inspect.getsourcelines(deps.invalidate_import_caches)
    assert list(sweeps) == ["ouroboros/extension_isolated_deps.py"], sweeps
    assert all(start <= line < start + len(body) for line in sweeps[list(sweeps)[0]]), sweeps
