"""Every typed worker event — literal, module-constant typed or built by a function — must have a supervisor handler.

The supervisor drops an event whose type is not in EVENT_HANDLERS: it decays
to a content-free ``unknown_worker_event`` row in supervisor.jsonl (see
``dispatch_event``), so its payload is lost to every typed consumer.
v6.69.0 registered one branch of review_helpers' if/else and missed the
other; this scan closes the class: it walks the emitter call sites and
asserts each event type is either registered or on the explicit allowlist
below, with a reason. ``presence_result`` was the frame a dict-literal-only
scan could not see: ``pending_events.append(build_presence_result_event(...))``.
"""

import ast
import gc
import pathlib
from types import MappingProxyType
from typing import Mapping, NamedTuple

import pytest
from tests._source_scan import parse

REPO = pathlib.Path(__file__).resolve().parents[1]

# Types that are deliberately NOT in EVENT_HANDLERS. Every entry carries the
# reason it is safe; an unexplained entry is the exact failure mode this test
# exists to end (a place unknown events go to be silently blessed).
ALLOWLIST = {
    # Intercepted by server.py's dispatch loop BEFORE the registry lookup
    # (the restart path must run even when handler dispatch is degraded).
    "restart_request",
}

# Emitter shapes covered: queue puts, agent pending-event appends, and the
# review-helpers wrapper (whose queue put forwards a caller-built literal).
_QUEUE_HINTS = ("event_q", "event_queue", "out_q", "eq")
_WRAPPER_FUNCS = {"emit_review_event"}


def _dict_type(node, constants=None):
    """The event type of a dict literal: a literal string, or a module-level
    string constant given by bare name (`DISCLOSURE_X`) or attribute
    (`task_pacing.DISCLOSURE_X`) — the R36 pacing facts were emitted through
    constants and a literal-only scan blessed them unregistered."""
    if not isinstance(node, ast.Dict):
        return None
    constants = constants or {}
    for key, value in zip(node.keys, node.values):
        if not (isinstance(key, ast.Constant) and key.value == "type"):
            continue
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return value.value
        if isinstance(value, ast.Name):
            return constants.get(value.id)
        if isinstance(value, ast.Attribute):
            return constants.get(value.attr)
    return None


def _string_constants(trees):
    """UPPER_CASE module-level `NAME = "literal"` assignments across the scanned
    files, keyed by bare name (an attribute access resolves by its last part)."""
    constants = {}
    for tree in trees:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target, value = node.targets[0], node.value
            if (
                isinstance(target, ast.Name) and target.id.isupper()
                and isinstance(value, ast.Constant) and isinstance(value.value, str)
            ):
                constants.setdefault(target.id, value.value)
    return constants


def _receiver_name(func):
    parts = []
    node = func.value
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _call_name(func):
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _sources():
    """Each readable runtime source with its tree, one at a time."""
    for path in (REPO / "server.py", *(REPO / "ouroboros").rglob("*.py"), *(REPO / "supervisor").rglob("*.py")):
        try:
            tree = parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        yield path, tree


class _Read(NamedTuple):
    """What the scans keep of the files they read: what one file names, another may resolve."""

    constants: dict[str, str]
    returned: list[tuple[str, ast.Dict]]  # a function and a dict literal returned anywhere in it
    calls: list[tuple]  # whom the call hands its arguments, its file and line, those arguments
    handlers: dict[pathlib.Path, set]  # every file read, with the literal keys of its EVENT_HANDLERS tables


def _handed_to(call):
    """Whom a call hands its arguments: the supervisor (``event``), a worker (``command``) or nobody read here."""
    if _call_name(call.func) in _WRAPPER_FUNCS:
        return "event"
    if not isinstance(call.func, ast.Attribute):
        return ""
    attr, receiver = call.func.attr, _receiver_name(call.func).lower()
    if receiver.endswith("in_q"):  # a worker's input queue: commands only
        return "command" if attr in ("put", "put_nowait") else ""
    # Receiver-AGNOSTIC (the narrow name hints missed a real registered emitter, `q.put_nowait` in delegate_progress):
    # any `.put`/`.put_nowait` whose argument is a dict with a literal string `type` is scanned. A non-supervisor
    # queue that happens to match falls to the reasoned allowlist.
    return "event" if attr in ("put", "put_nowait") or attr == "append" and "pending_events" in receiver else ""


def _read(files):
    """Keep of ``files`` what the scans resolve, and not the trees: held together those of the runtime take 1.3 GB,
    and the Linux post-merge pass kept meeting its memory limit on them (#6040)."""
    read = _Read({}, [], [], {})
    collecting = gc.isenabled()
    gc.disable()  # AST nodes are acyclic; avoid a full heap walk between files.
    try:
        for path, tree in files:
            keys = read.handlers[path] = set()
            for name, value in _string_constants([tree]).items():
                read.constants.setdefault(name, value)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    read.returned.extend((node.name, inner.value) for inner in ast.walk(node)
                                         if isinstance(inner, ast.Return) and isinstance(inner.value, ast.Dict))
                elif isinstance(node, ast.Call) and (reader := _handed_to(node)):
                    read.calls.append((reader, path, node.lineno, node.args))
                elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict) and any(
                        getattr(target, "id", "").endswith("EVENT_HANDLERS") for target in node.targets):
                    keys |= {key.value for key in node.value.keys if isinstance(key, ast.Constant)}
    finally:
        if collecting:
            gc.enable()
    return read


def _builder_returns(returned, constants):
    """Function name -> event types of the dict literals it returns: one hop, by name, and not a dataflow
    analyser. A dict assigned to a local and put later stays out of its reach, as it does for the literal scan."""
    builders = {}
    for name, literal in returned:
        event_type = _dict_type(literal, constants)
        if event_type:
            builders.setdefault(name, set()).add(event_type)
    return builders


def _handed(read, reader, constants=None):
    """Type -> the sites that hand it to ``reader``, by the constants read with them unless a caller names others."""
    constants = read.constants if constants is None else constants
    builders = _builder_returns(read.returned, constants)
    handed = {}
    for whose, path, line, args in read.calls:
        if whose != reader:
            continue
        for arg in args:
            built = builders.get(_call_name(arg.func), ()) if isinstance(arg, ast.Call) else ()
            for event_type in {_dict_type(arg, constants), *built} - {None}:
                handed.setdefault(event_type, []).append(  # one spelling on every OS
                    f"{path.relative_to(REPO).as_posix()}:{line}"
                )
    return MappingProxyType({kind: tuple(sites) for kind, sites in handed.items()})


def _emitted_types(trees=None, constants=None):
    """Supervisor events of the runtime, or of the ``trees`` given.

    A put into a worker's ``in_q`` is answered by ``worker_main``, never by a
    supervisor handler: it is neither an event nor an allowlist excuse.
    """
    return _handed(_read(_sources() if trees is None else trees.items()), "event", constants)


def _registered_types(read):
    """The literal keys of the four registries; a file the scan did not read is an error here, never an empty table."""
    return frozenset().union(*(read.handlers[REPO / name] for name in (
        "supervisor/events.py",
        "supervisor/cognitive_operations.py",
        "supervisor/events_chat_delivery.py",
        "supervisor/telemetry_events.py",
    )))


class EventIndex(NamedTuple):
    emitted: Mapping[str, tuple[str, ...]]
    commands: Mapping[str, tuple[str, ...]]
    registered: frozenset[str]


@pytest.fixture(scope="session")
def event_index():
    """Read this candidate once; share only immutable facts, never mutable ASTs."""
    read = _read(_sources())
    return EventIndex(_handed(read, "event"), _handed(read, "command"), _registered_types(read))


def test_every_emitted_literal_type_has_a_handler(event_index):
    emitted, registered = event_index.emitted, event_index.registered
    # Sanity: the scan sees real emitters and the registry parse worked.
    assert "task_done" in emitted
    assert "task_done" in registered
    missing = {
        event_type: sites
        for event_type, sites in emitted.items()
        if event_type not in registered and event_type not in ALLOWLIST
    }
    assert not missing, (
        "Emitted worker event types without a registered handler (they would "
        f"be dropped as unknown_worker_event): {missing}. Register them in "
        "supervisor/events.py EVENT_HANDLERS or add an ALLOWLIST entry with "
        "a reason."
    )


def test_the_scan_sees_an_event_a_function_builds(event_index):
    """The pooled final's frame reached the dispatcher unregistered because only dict literals were read."""
    assert "ouroboros/agent_task_pipeline.py" in " ".join(event_index.emitted["presence_result"])
    source = (
        'def build_frame(task):\n'
        '    return {"type": "built_by_a_function", "task_id": task}\n'
        'def emit(ctx, q, task):\n'
        '    ctx.pending_events.append(build_frame(task))\n'
        '    q.put_nowait(build_frame(task))\n'
        '    q.put(unrelated(task))\n'
    )
    path = REPO / "server.py"  # any repository path: only its relative form is reported
    assert list(_emitted_types({path: ast.parse(source)}, {})) == ["built_by_a_function"]
    assert len(_emitted_types({path: ast.parse(source)}, {})["built_by_a_function"]) == 2


def test_the_scan_reports_a_site_in_one_spelling_on_every_os(monkeypatch):
    """Windows reported ``ouroboros\\agent_task_pipeline.py:935`` and the witness above, which reads the POSIX
    spelling, failed there only (post-merge run 41792459443). A Windows-spelled checkout keeps that visible here."""
    windows_checkout = pathlib.PureWindowsPath("D:/a/ouroboros/ouroboros")
    monkeypatch.setitem(globals(), "REPO", windows_checkout)
    tree = ast.parse('def emit(q):\n    q.put({"type": "spelled_once"})\n')
    sites = _emitted_types({windows_checkout / "ouroboros" / "agent_task_pipeline.py": tree}, {})
    assert sites["spelled_once"] == ("ouroboros/agent_task_pipeline.py:2",)


def test_allowlist_entries_stay_emitted(event_index):
    """An allowlist row for a type nobody emits any more is stale."""
    emitted = event_index.emitted
    stale = ALLOWLIST - set(emitted)
    assert not stale, f"ALLOWLIST rows no longer emitted anywhere: {stale}"


def test_worker_input_commands_are_not_supervisor_events(event_index):
    """The idle probe goes in on ``in_q``; only its answer is a supervisor event."""
    commands, emitted, registered = event_index.commands, event_index.emitted, event_index.registered
    assert "worker_quiescence" in commands and "worker_quiescence" not in emitted
    assert "worker_quiescence" not in registered | ALLOWLIST
    assert "worker_quiescent" in emitted and "worker_quiescent" in registered


def test_previously_dropped_types_are_registered(event_index):
    """The concrete v6.69.0-class omissions stay fixed."""
    registered = event_index.registered
    for event_type in (
        "review_wave_budget_partial_unknown",
        "task_message_injected",
        "plan_task_deadline_skip",
    ):
        assert event_type in registered, event_type


def test_the_scan_resolves_an_event_type_given_as_a_module_constant():
    """A literal-only scan once blessed constant-typed emitters unregistered and
    the supervisor dropped them as unknown_worker_event. No production emitter
    names its type through a constant today (the R36 pacing fact that did is
    deleted), so the resolver is pinned on its own source instead of on a live
    subject that can disappear again — losing the capability silently is
    exactly the failure this file exists to prevent."""
    source = (
        'DISCLOSURE_X = "typed_fact_by_name"\n'
        'def emit(event_q, ctx):\n'
        '    event_q.put({"type": DISCLOSURE_X})\n'
        '    ctx.pending_events.append({"type": pacing.DISCLOSURE_X})\n'
        '    emit_review_event(ctx, {"type": "typed_fact_by_literal"})\n'
    )
    tree = ast.parse(source)
    constants = _string_constants([tree])
    assert constants["DISCLOSURE_X"] == "typed_fact_by_name"
    dicts = [node for node in ast.walk(tree) if isinstance(node, ast.Dict)]
    assert [_dict_type(node, constants) for node in dicts] == [
        "typed_fact_by_name",  # bare name
        "typed_fact_by_name",  # attribute access, resolved by its last part
        "typed_fact_by_literal",
    ]
    assert _dict_type(dicts[0], {}) is None  # without the constant table: unresolvable
