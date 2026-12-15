"""Subprocess instrumentation for test_server_capture_exit; never replaces main.

The providerless server runs its real executable, lifespan and owned stop. Only
engine transport and optional background services are substituted. A ready boot
starts the native review pruner (normally a supervisor duty) and a ledgered child.
Capture gates and teardown observations leave the original functions intact.
"""
from contextlib import contextmanager
import functools
from importlib.metadata import EntryPoint
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import threading
import time


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def invoke(entrypoint, args):
    """Use the declared console callable, just as a generated script does."""
    if entrypoint == "script":
        sys.argv = [str(REPO / "server.py"), *args]
        return runpy.run_path(sys.argv[0], run_name="__main__")
    if entrypoint == "imported":
        import server
        sys.argv = ["server.py", *args]
        return server.main()
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    scripts = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["scripts"]
    name = "ouroboros-web" if entrypoint == "console" else "ouroboros"
    sys.argv = [name, *(["server"] if entrypoint == "cli" else []), *args]
    return EntryPoint(name, scripts[name], "console_scripts").load()()


def record(gates, name, *, announce=True, **facts):
    from ouroboros.utils import atomic_write_json

    row = {"pid": os.getpid(), "monotonic": time.monotonic(), **facts}
    atomic_write_json(gates / (name + ".json"), row)
    if announce:
        print(name, json.dumps(row), flush=True)


def await_release(gates):
    deadline = time.monotonic() + 90
    while not (gates / "release").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("bounded capture gate expired")
        time.sleep(0.02)


def gate(gates, kind, action, *, announce=True):
    @functools.wraps(action)
    def capture(*args, **kwargs):
        record(gates, kind + "-entered", announce=announce)
        await_release(gates)
        result = action(*args, **kwargs)
        record(gates, kind + "-returned", announce=announce)
        return result
    return capture


def capture_child_main(gates, args):
    """Instrument the real child entrypoint; its custody, lifeline and report stay real."""
    from ouroboros import delegate_capture_job, maintenance

    delegate_capture_job._capture = gate(
        gates, "ordinary", delegate_capture_job._capture, announce=False)
    maintenance.JOBS = {"delegate_capture": maintenance.JOBS["delegate_capture"]}
    return maintenance.main(args)


def observed_exit_code(process):
    """Read the launcher's own Popen exit status; a timeout proves no exit."""
    try:
        return process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        return None


def reader_at_stop(process, owner):
    code = process.poll()
    # POSIX poll() can return None while another thread is reaping. The reader
    # clears READY before reaping, so check it for this exact Popen after poll().
    return {"pid": process.pid, "code": code, "ready": owner._process is process and owner.pid == process.pid}


def main():
    scratch, generation = Path(sys.argv[1]), sys.argv[2]
    entrypoint = sys.argv[3] if len(sys.argv) > 3 else "script"
    gates = scratch / generation
    gates.mkdir(exist_ok=True)
    root = scratch / "data"
    from ouroboros import claudexor_daemon, maintenance, owned_shutdown, process_custody
    from ouroboros import review_checking, server_boot, server_entrypoint, server_process, server_restart
    from ouroboros import process_census, server_maintenance
    from ouroboros.gateway import history_reader
    from tests.test_recovered_capture import Engine

    report = functools.partial(record, gates)

    engine = Engine()
    claudexor_daemon.ensure_owned_gateway = lambda **kw: engine
    claudexor_daemon.read_owned_gateway = lambda **kw: engine
    wired_events = []

    def record_services(settings, **kwargs):
        """The real lifespan's ``services`` step reached on the providerless path: keep what it handed the
        6 h update check, and start none of the step's threads (the exit tests measure owned children)."""
        wired = kwargs.get("update_check")
        wired_events.extend(wired or ())
        report("update-check-wired", checks=0 if wired is None else len(wired),
               kinds=[] if wired is None else [type(event).__name__ for event in wired],
               ids=[] if wired is None else [id(event) for event in wired],
               set=[] if wired is None else [event.is_set() for event in wired],
               warm_daemon=kwargs.get("warm_daemon"))
    server_boot.start_background_services = record_services

    def report_check_at_exit():
        """Once the lifespan left: the very events it was handed, read again — the body's own stop (first) set
        by the lifespan on its way out, the same objects and not look-alikes rebuilt for the report."""
        if wired_events and not (gates / "update-check-at-exit.json").exists():
            report("update-check-at-exit", ids=[id(event) for event in wired_events],
                   set=[event.is_set() for event in wired_events], announce=False)

    review_checking._git_delta = gate(gates, "review", review_checking._git_delta)
    spawn, captures, readers = process_custody.spawn_supervised, [], []
    def instrumented_spawn(argv, **kwargs):
        capture = argv[1:3] == ["-m", "ouroboros.maintenance"]
        if capture:
            argv = [argv[0], "-m", "tests._server_capture_exit", "--capture-child", str(gates), *argv[3:]]
        process = spawn(argv, **kwargs)
        if capture:
            captures.append(process)
        if kwargs.get("purpose") == history_reader.PURPOSE:
            readers.append(process)
        return process
    process_custody.spawn_supervised = instrumented_spawn

    def drive_maintenance():
        # Providerless boot has no supervisor; drive its existing child owner explicitly.
        reader_reported = False
        while not maintenance.child.ordinary._stopped.is_set():
            if maintenance.child.owed():
                maintenance.child.tick(root, REPO)
            if not reader_reported and len(readers) == 1:
                process, owner = readers[0], history_reader.reader
                # The production READY frame already checked the child's self-reported PID
                # against this same Popen. On Windows that is the native reader, not a venv redirector.
                if owner._process is process and owner.pid == process.pid:
                    report("reader-ready", reader_pid=process.pid, code=process.poll())
                    reader_reported = True
            time.sleep(.02)

    children = []
    ready = server_boot.wait_supervisor_outcome

    def after_ready(*args, **kwargs):
        ready(*args, **kwargs)
        # Windows births a kept service only in its own launch Job: a genuine marker of its own, in its environment.
        marker = process_census.mint_marker(process_census.LAUNCH_SCOPE_PREFIX) if sys.platform == "win32" else ""
        child = process_custody.spawn_supervised(
            [sys.executable, "-c", "import time; time.sleep(120)"],
            drive_root=root, purpose="service:exit-regression", scope="session", owner_task_id="exit-test",
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            **({"scope_marker": marker, "env": {**os.environ, marker: process_census.SCOPE_VALUE}} if marker else {}),
        )
        children.append(child)
        report("ready", child_pid=child.pid)
        threading.Thread(target=drive_maintenance, name="test-maintenance-drive", daemon=True).start()
        threading.Thread(target=server_maintenance._prune_review_checkouts,
                         name="test-review-prune", daemon=True).start()

    server_boot.wait_supervisor_outcome = after_ready
    begin, stop = owned_shutdown.begin_owned_stop, owned_shutdown.stop_owned_work

    def beginning(*args, **kwargs):
        reader_before_stop = [reader_at_stop(process, history_reader.reader) for process in readers]
        result = begin(*args, **kwargs)
        report("stop-began", readers=reader_before_stop, records=owned_shutdown.owned_records(root))
        return result

    def stopped(*args, **kwargs):
        result = stop(*args, **kwargs)
        capture_exits = [{"pid": child.pid, "code": observed_exit_code(child)} for child in captures]
        reader_exits = []
        launched_readers = tuple(readers)
        for process in launched_readers:
            ledger = {key: value for key, value in process._ouroboros_custody.items() if key != "ts"}
            reader_exits.append({
                "pid": process.pid,
                "code": observed_exit_code(process) if len(launched_readers) == 1 else process.poll(),
                "record_id": process_custody.custody_record_id(ledger),
                "ledger_entry": ledger,
            })
        report("owned-stop", outcome=result,
               children=[{"pid": child.pid, "code": child.wait(timeout=2)} for child in children],
               maintenance=capture_exits, readers=reader_exits, records=owned_shutdown.owned_records(root))
        return result

    owned_shutdown.begin_owned_stop, owned_shutdown.stop_owned_work = beginning, stopped
    bus_stop = server_restart._shutdown_supervisor_event_bus

    def bus_stopped():
        bus_stop()
        report_check_at_exit()
        report("lifespan-finished")

    server_restart._shutdown_supervisor_event_bus = bus_stopped
    run = server_process._SignalStopServer.run

    def ran(self, *args, **kwargs):
        try:
            if early := os.environ.get("OUROBOROS_TEST_EARLY_SIGNAL"):
                import signal
                signal.raise_signal(getattr(signal, early))
                report("early-signal")
            return run(self, *args, **kwargs)
        finally:
            report_check_at_exit()
            report("server-finished")

    server_process._SignalStopServer.run = ran
    bind = server_entrypoint.bound_service_socket

    @contextmanager
    def bound(root, kind, *args, **kwargs):
        listener = None
        try:
            with bind(root, kind, *args, **kwargs) as listener:
                yield listener
        finally:
            report(kind + "-socket-closed", closed=listener is not None and listener.fileno() == -1)
            if stream := os.environ.get("OUROBOROS_TEST_BROKEN_STREAM"):
                getattr(sys, stream).close()  # After real teardown, before command-boundary flushing.

    server_entrypoint.bound_service_socket = bound
    # The CLI treats --port 0 as absent; its environment default still supports port 0.
    os.environ["OUROBOROS_SERVER_PORT"] = "0"
    try:
        result = invoke(entrypoint, ["--host", "127.0.0.1", "--port", "0"])
    except KeyboardInterrupt:
        if entrypoint == "imported":
            report("main-interrupted", error="KeyboardInterrupt")
            await_release(gates)  # imported main leaves exception/exit policy to its caller
        raise
    report("main-returned", result=result)
    if entrypoint == "imported":
        await_release(gates)
    raise SystemExit(result)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--capture-child"]:
        raise SystemExit(capture_child_main(Path(sys.argv[2]), sys.argv[3:]))
    main()
