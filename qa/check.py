"""Synthetic #5613 witness: two real server processes per fixture using packaged CLI.

Run only through safe_test inside a disposable Linux loopback-only namespace.
Only bundle detection, installation and the native GUI launcher are substituted
on the CLI side; unrelated server services are stubbed. No cold disk claim.
Source CLI's separate task-latch contract is exercised by tests/test_headless_cli.py.
The synthetic 120-row control holds a real write transaction before SQLite executes
CREATE; the paired 750k runs time unpaused CREATE with an ordinary history read.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.server
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from unittest.mock import patch

TOKEN = {name: f"fixture-5613-answer-{name}-6b823a" for name in ("first", "repeat")}
PRICE = 0.125
HISTORY_TOKEN = "fixture-5613-retained-dialogue-6b823a"
DISPLAY_BUDGET = 3.0  # Entire cold state or history HTTP response, not just the ledger wait.
PROJECTION = {"attempts_projection_task", "attempts_projection_root"}


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def state_facts(read):
    return [read.quality, read.source, read.values.get("initialization_id")]


def boundary(*, server_child):
    require(sys.platform == "linux" and os.geteuid() != 0, "unprivileged Linux required")
    require({name for _, name in socket.if_nameindex()} == {"lo"}, "loopback-only namespace required")
    require(os.environ.get("OUROBOROS_PYTEST_ACTIVE") == "1"
            and os.environ.get("OUROBOROS_ALLOW_LIVE_DATA_TESTS") != "1", "use safe_test")
    scratch = Path(os.environ["OUROBOROS_TEST_TEMP_ROOT"]).resolve(strict=True)
    for key, child in {"HOME": "home", "OUROBOROS_DATA_DIR": "data", "OUROBOROS_APP_ROOT": "app",
                       "OUROBOROS_SETTINGS_PATH": "data/settings.json", "TMPDIR": "tmp"}.items():
        require(Path(os.environ[key]).resolve() == scratch / child, f"unsafe {key}")
    cwd = Path.cwd()
    require(Path(os.environ["OUROBOROS_REPO_DIR"]).resolve() == cwd
            and not (cwd.is_relative_to(scratch) or scratch.is_relative_to(cwd)), "unexpected checkout")
    banned = ("OUROBOROS_URL", "OUROBOROS_PORT_FILE", "OUROBOROS_PACKAGED_CLI",
              "OUROBOROS_MANAGED_BY_LAUNCHER", "OUROBOROS_CLI_START_TIMEOUT", "OPENAI_API_KEY",
              "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY")
    require(not any(name in os.environ for name in banned), "inherited override or credentials")
    pid = os.environ.get("OUROBOROS_PID_FILE")
    expected = scratch / "app" / "ouroboros.pid"
    require(pid == (str(expected) if server_child else None) and expected.resolve() == expected, "unsafe PID file")
    os.environ.update(SQLITE_TMPDIR=str(scratch / "tmp"), PYTHONDONTWRITEBYTECODE="1", NO_PROXY="*")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(cwd))
    return scratch, scratch / "data"


def fixture_persist(store, path, *, seed=False):
    native = store._journal_mode

    def policy(subject, tier):
        subject = Path(subject)
        if subject == path or (seed and subject.parent == path.parent and subject.name.startswith(path.name + ".import-")):
            return "PERSIST"
        return native(subject, tier)

    return patch.object(store, "_journal_mode", policy)


def snapshot(root, *, tasks=()):
    from ouroboros import usage_store as s

    try:
        # Explicitly forbid a repair/import by the evidence reader.
        with s.hold(root, migrate=False, write=False) as tx:
            c = tx.conn
            return {
                "journal": c.execute("PRAGMA journal_mode").fetchone()[0],
                "synchronous": c.execute("PRAGMA synchronous").fetchone()[0],
                "page_size": c.execute("PRAGMA page_size").fetchone()[0],
                "schema_sha256": hashlib.sha256(json.dumps([tuple(row) for row in c.execute(
                    "SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name")]).encode()).hexdigest(),
                "indexes": {name: (page, ddl) for name, page, ddl in c.execute(
                    "SELECT name, rootpage, sql FROM sqlite_schema WHERE type='index'") if name in PROJECTION},
                "money": (tx.summary()["settled_usd"], tx.summary("fixture-priced-task")["settled_usd"]),
                "marker": tx.marker(),
                "historical_attempts": c.execute(
                    "SELECT count(*) FROM attempts WHERE attempt_id >= 'historic-' AND attempt_id < 'historic.'"
                ).fetchone()[0],
                "priced_row": tuple(c.execute(
                    "SELECT state,cost_usd FROM attempts WHERE attempt_id='historic-money'"
                ).fetchone() or ()),
                "task_attempts": {task_id: tuple(c.execute(
                    "SELECT count(*),coalesce(max(seq),0) FROM attempts WHERE task_id=? AND kind='attempt' AND state='settled'",
                    (task_id,)).fetchone()) for task_id in tasks},
            }
    finally:
        s.forget(root)


def retained(facts, rows, journal, names):
    require((facts["journal"], facts["synchronous"], facts["page_size"]) == (journal, 2, 4096), "journal facts mismatch")
    require(facts["money"] == (PRICE, PRICE) and facts["historical_attempts"] == rows
            and facts["priced_row"] == ("settled", str(PRICE)) and set(facts["indexes"]) == names,
            "historical rows, money or index set mismatch")


def seed(root, args, names):
    from ouroboros import _usage_open_sets as ops, store, usage_store as s

    n, journal, forced = args.rows, args.journal, args.fixture_persist
    path = root / s.STORE_REL
    require(shutil.disk_usage(root).free >= n * 8192 + 1_000_000_000, "insufficient fixture disk")
    original = {name: ddl for name, ddl in ops.INDEXES.items() if name not in names}
    with patch.object(ops, "INDEXES", original), fixture_persist(store, path, seed=True):
        require(s.migrate_from_journal(root, initialize_journal=True)["status"] == "completed", "fresh seed required")
    require(not store.wal_file(path), "bulk seed must start from PERSIST")
    tier = s._header_tier(path)
    require(store._journal_mode(path, tier).lower() == ("wal" if forced else journal), "native policy mismatch")
    pad = json.dumps({"padding": "m" * 3210})
    for first in range(1, n, 10_000):
        last = min(n - 1, first + 9_999)
        with s.hold(root, migrate=False) as tx:
            tx.conn.execute('''WITH RECURSIVE seq(i) AS (VALUES(?1) UNION ALL SELECT i+1 FROM seq WHERE i<?2)
                INSERT INTO attempts(attempt_id,revision,seq,seq_first,task_id,root_task_id,kind,state,review_skill,extra)
                SELECT printf('historic-%016d',i),1,i,i,
                    CASE WHEN i%4=0 THEN 'fixture-task-miss' ELSE printf('task-%08d',i%60000) END,
                    CASE WHEN i%4=0 THEN 'fixture-root-miss' ELSE printf('task-%08d',(i%60000)/4*4) END,
                    'attempt','settled',CASE WHEN i%4=0 THEN 'fixture-review' END,?3 FROM seq''', (first, last, pad))
            tx.set_meta("publication_marker", [0, last])
    previous = None
    for state in ("reserved", "dispatched", "settled"):
        item = dict(previous or dict(attempt_id="historic-money", task_id="fixture-priced-task",
                    root_task_id="fixture-priced-task", billing_group_id="fixture-priced-task", kind="attempt",
                    model="fixture", provider="fixture", category="task"), state=state, ts="2026-01-01T00:00:00Z")
        if state == "settled":
            item.update(cost_usd=PRICE, cost_final=True)
        with s.hold(root, migrate=False) as tx:
            previous = tx.write(item, previous)
    s.forget(root)
    if journal == "wal":
        require(s._select_journal(root, path, tier), "legacy WAL preparation declined")
    return path


def selection(root, names):
    """Trace the exact SELECT of Txn.dirty_owners; SQL and plans remain private."""
    from ouroboros import usage_store as s

    statements, ticks = [], 0

    def progress():
        nonlocal ticks
        ticks += 1
        return 0

    try:
        with s.hold(root, migrate=False) as tx:
            c = tx.conn
            first = c.execute("SELECT coalesce(max(revision),0) FROM dirty_owners").fetchone()[0] + 1
            c.execute("SAVEPOINT fixture")
            try:
                # Keep the timed seed and its history/marker unchanged. This extra case is rolled back.
                c.execute("INSERT INTO attempts (attempt_id,revision,seq,seq_first,task_id,root_task_id,kind,state) "
                          "VALUES ('fixture-subscription',1,?1,?1,'fixture-subscription-only',"
                          "'fixture-subscription-root','subscription_session','settled')", (tx.marker()[1] + 1,))
                c.executemany("INSERT OR REPLACE INTO dirty_owners VALUES (?, ?)", [
                    ("fixture-task-miss", first), ("fixture-root-miss", first + 1), ("fixture-priced-task", first + 2),
                    ("fixture-subscription-only", first + 3), ("fixture-subscription-root", first + 4)])
                c.set_trace_callback(statements.append)
                c.set_progress_handler(progress, 100)
                try:
                    eligible = tx.dirty_owners(since=first - 1)
                finally:
                    c.set_progress_handler(None, 0)
                    c.set_trace_callback(None)
                sql, = (sql for sql in statements if "FROM dirty_owners AS d" in sql)
                plan = [row[-1] for row in c.execute("EXPLAIN QUERY PLAN " + sql)]
            finally:
                c.execute("ROLLBACK TO fixture")
                c.execute("RELEASE fixture")
        require(eligible == [("fixture-priced-task", first + 2)], "projection eligibility changed")
        require(all(any(detail.startswith("SEARCH") and name in detail for detail in plan) for name in names),
                "missing addressed projection search")
        return ticks
    finally:
        s.forget(root)


class Model(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        facts = {"/props": {"default_generation_settings": {"n_ctx": 80000}, "total_slots": 1,
                            "model_path": "fixture.gguf", "build_info": "b0000-fixture"},
                 "/health": {"status": "ok"}, "/v1/models": {"object": "list", "data": [{"id": "local-model"}]}}
        self.reply(200 if self.path in facts else 404, facts.get(self.path, {"error": "not found"}))

    def do_POST(self):
        size = int(self.headers.get("content-length") or 0)
        if self.path != "/v1/chat/completions" or not 0 < size < 8 * 1024**2:
            return self.reply(400, {"error": "unexpected fixture request"})
        body = json.loads(self.rfile.read(size))
        text = json.dumps([row.get("content") for row in body.get("messages", ()) if row.get("role") == "user"])
        with self.server.request_lock:
            phase = self.server.phase
            addressed = TOKEN[phase] in text
            if addressed:
                self.server.received.append(time.monotonic())
            else:
                self.server.unaddressed += 1
        if not addressed:
            return self.reply(400, {"error": "unexpected prompt"})
        base = {"id": "chatcmpl-fixture-" + phase, "created": 1, "model": "local-model"}
        usage = {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
        message = {"role": "assistant", "content": TOKEN[phase]}
        if body.get("stream"):
            chunks = [{**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta,
                       "finish_reason": reason}]} for delta, reason in [(message, None), ({}, "stop")]]
            chunks.append({**base, "object": "chat.completion.chunk", "choices": [], "usage": usage})
            data = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n"
            return self.reply(200, data, "text/event-stream")
        self.reply(200, {**base, "object": "chat.completion", "usage": usage,
                         "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})

    def reply(self, status, payload, media="application/json"):
        data = (json.dumps(payload) if media == "application/json" else payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def wait_for_witness(path, *, deadline):
    while not path.is_file():
        require(time.monotonic() < deadline, f"missing overlap witness: {path.name}")
        time.sleep(0.03)


def serve(root, names, args):
    import server
    from ouroboros import _usage_open_sets as ops, claudexor_daemon, server_boot, server_liveness, store, usage_store as s
    from ouroboros.gateway import host_service
    from supervisor import git_ops, state

    require(server.DATA_DIR == root and server.REPO_DIR == Path.cwd(), "server resolved foreign roots")

    async def no_peer(*_args, **_kwargs):
        pass

    def bootstrap(_settings):
        git_ops.init(server.REPO_DIR, server.DATA_DIR, "")
        return True, "fixture checkout"

    def no_op(*_args, **_kwargs):
        pass

    server._bootstrap_supervisor_repo = bootstrap
    server._boot_managed_update_tasks = lambda *_: True
    server_boot.update_check_cadence = no_op
    server_boot.prepare_pinned_node = server_boot.seed_skills = server_boot.mcp_startup = no_op
    claudexor_daemon.warm_owned_daemon = lambda: False
    server_boot.serve_peer_door = no_peer
    host_service.host_service_port = lambda: 0
    migrate, ensure = s.migrate_from_journal, s._ensure_read_index
    supervisor_ready = server_liveness.note_supervisor_ready
    init_state = state.init_state
    state_reads = []
    wanted_ddl = {ops.INDEXES[name] for name in names}
    index_rows, ddl_windows = [], []
    if args.hold_usage:
        open_dialogue = server._open_dialogue

        def after_cold_state(*a, **kw):
            # The cold state read must precede opening the dialogue, not just its history request.
            wait_for_witness(root / "saw-cold-state", deadline=time.monotonic() + 35)
            return open_dialogue(*a, **kw)

        server._open_dialogue = after_cold_state

    def observe_init_state(*a, **kw):
        read = init_state(*a, **kw)
        state_reads.append(state_facts(read))
        return read

    def observe_supervisor():
        supervisor_ready()
        # executable_main may exit the process without returning to this instrument.
        timestamp = time.monotonic()
        with (root / f"supervisor-{args.server}.json").open("x", encoding="utf-8") as receipt:
            json.dump({"at": timestamp, "state_reads": state_reads[:]}, receipt)

    def measure_index(drive, path, tier, name, ddl, *a, **kw):
        start = time.monotonic()
        state = ensure(drive, path, tier, name, ddl, *a, **kw)
        if Path(drive) == root and name in names:
            index_rows.append((name, state, time.monotonic() - start))
        return state

    if names:
        create_index = ops.create_read_index

        def observe_ddl(conn, ddl, *a, **kw):
            if ddl not in wanted_ddl:
                return create_index(conn, ddl, *a, **kw)
            # _ensure_read_index entered store.transaction (BEGIN IMMEDIATE) on this connection.
            require(conn.in_transaction and s._process_lock(root / s.STORE_REL)._is_owned(),
                    "usage index witness outside the write transaction or process lock")
            if args.hold_usage and not ddl_windows:
                entered = time.monotonic()
                (root / "usage-lock-held").touch(exist_ok=False)
                wait_for_witness(root / "saw-held-usage", deadline=entered + 35)
                (root / "usage-lock-window.json").write_text(json.dumps([entered, time.monotonic()]), encoding="utf-8")
            entered = time.monotonic()
            result = create_index(conn, ddl, *a, **kw)
            ddl_windows.append((ddl, entered, time.monotonic()))
            return result

        ops.create_read_index = observe_ddl

    def measure_import(drive, *a, **kw):
        watched = Path(drive) == root and kw.get("initialize_journal")
        start = time.monotonic()
        report = migrate(drive, *a, **kw)
        if watched:
            expected = dict.fromkeys(names, "created" if args.server == "first" else "present")
            require(report.get("status") == "already_completed" and report.get("journal_selected") is True,
                    "usage migration did not confirm legacy store")
            observed = {n: state for n, state in report.get("open_set_indexes", {}).items() if n in PROJECTION}
            require(observed == expected and len(index_rows) == len(names)
                    and {n: state for n, state, _ in index_rows} == expected, "unexpected projection index outcome")
            require((len(ddl_windows), {ddl for ddl, _, _ in ddl_windows}) == (
                        (len(names), wanted_ddl) if args.server == "first" else (0, set())),
                    "projection index DDL count mismatch")
            (root / f"migration-{args.server}.json").write_text(json.dumps({
                "usage_seconds": time.monotonic() - start,
                "index_seconds": sum(elapsed for _, _, elapsed in index_rows),
                "projection_ddl_windows": [(start, end) for _, start, end in ddl_windows],
                "sqlite": sqlite3.sqlite_version,
            }), encoding="utf-8")
        return report

    s.migrate_from_journal, s._ensure_read_index = measure_import, measure_index
    state.init_state = observe_init_state
    server_liveness.note_supervisor_ready = observe_supervisor
    sys.argv = ["server.py", "--host", "127.0.0.1", "--port", "0"]
    with fixture_persist(store, root / s.STORE_REL) if args.fixture_persist else contextlib.nullcontext():
        server.executable_main()


def check_start(runtime, phase, engine, args, expected_state):
    from ouroboros import packaged_cli as cli
    from ouroboros.server_process import read_verified_service_binding, serves_data_root

    require(cli.START_TIMEOUT_SEC == 90, "unexpected packaged CLI start deadline")
    root = runtime.data_dir
    runtime.port_file.unlink(missing_ok=True)
    log_path, result_file = root / f"server-{phase}.log", root / f"task-{phase}.json"
    clock, proc, ready_url, intermediate = {}, None, None, None
    held_control = (args.expect, args.rows, phase) == ("candidate", 120, "first")
    want_history = held_control or (args.rows, phase) == (750_000, "first")
    state_window = history_window = None
    monitor_done, monitor_errors = threading.Event(), []
    with engine.request_lock:
        engine.phase, engine.received = phase, []
    finished = threading.Event()
    started = time.monotonic()
    ready = cli._wait_for_ready

    def addressed(url):
        if proc is None or proc.poll() is not None or not runtime.port_file.is_file():
            return False
        if not serves_data_root(url, root):
            return False
        binding = read_verified_service_binding(root)
        return binding["pid"] == proc.pid and url == f"http://127.0.0.1:{binding['port']}"

    def boot_tuple(boot):
        usage = next((row.get("state") for row in boot["steps"] if row["name"] == "usage_store"), None)
        return boot["phase"], boot["tasks_ready"], boot["dialogue_ready"], usage

    def boot_facts(url):
        require(addressed(url), "health does not belong to the fresh fixture process")
        return boot_tuple(cli._request_json(url + "/api/health", timeout=1)["boot"])

    def load(url, path):
        start = time.monotonic() - started
        body = cli._request_json(url + path, timeout=DISPLAY_BUDGET)
        end = time.monotonic() - started
        require(end - start <= DISPLAY_BUDGET and addressed(url), f"cold load out of budget or wrong server: {path}")
        return body, [start, end]

    def monitor():
        nonlocal intermediate, state_window, history_window
        try:
            while not finished.wait(0.1):
                if held_control and not (root / "usage-lock-held").is_file():
                    continue  # The cold GET must start after the real index transaction was entered.
                try:
                    port = int(runtime.port_file.read_text(encoding="utf-8").strip())
                except (OSError, ValueError):
                    continue
                url = f"http://127.0.0.1:{port}"
                if not addressed(url):
                    continue
                if held_control and state_window is None:
                    state, state_window = load(url, "/api/state")
                    accounting = state["accounting"]
                    require(boot_tuple(state["boot"]) == ("serving", False, False, "running")
                            and state["budget_limit"] == 10.0
                            and state["spent_usd"] is None and accounting["settled_usd"] is None
                            and accounting["available"] is False and accounting["error_code"] == "ledger_unavailable",
                            "cold state did not serve before dialogue with unavailable money")
                    (root / "saw-cold-state").touch(exist_ok=False)
                try:
                    facts = boot_facts(url)
                except (OSError, ValueError, KeyError, cli.PackagedCLIError):
                    continue  # Pre-listener or transient health response is not a positive sample.
                if facts == ("serving", False, True, "running") and intermediate is None:
                    intermediate = time.monotonic() - started
                if want_history and facts[2] is True:
                    if held_control:
                        require(facts == ("serving", False, True, "running"), "dialogue did not open under usage lock")
                    history, history_window = load(url, "/api/chat/history?chat_id=1")
                    matches = [row for row in history["messages"] if row.get("text") == HISTORY_TOKEN]
                    require(len(matches) == 1 and not history.get("error"), "cold Main history omitted the saved fixture row")
                    if held_control:
                        (root / "saw-held-usage").touch(exist_ok=False)
                    return
                if not want_history and intermediate is not None:
                    return
        except Exception as exc:
            monitor_errors.append(exc)
        finally:
            monitor_done.set()

    def observe_ready(*a, **kw):
        nonlocal ready_url
        if held_control:
            # Packaged readiness itself polls /api/state. Keep its first poll from warming
            # the fresh application's publication before the locked cold-state request.
            wait_for_witness(root / "saw-cold-state", deadline=started + 35)
        ready_url = ready(*a, **kw)
        clock["cli_ready_seconds"] = time.monotonic() - started
        require(addressed(ready_url), "not the fresh addressed server")
        require(clock["cli_ready_seconds"] <= 90, "CLI launch exceeded 90 seconds")
        return ready_url

    def launch(selected):
        nonlocal proc
        require(proc is None and selected is runtime, "unexpected second or foreign launch")
        server_args = [sys.executable, "-B", str(Path(__file__).resolve()), "--server", phase, "--journal", args.journal,
                       "--expect", args.expect, "--rows", str(args.rows)] + (["--fixture-persist"] if args.fixture_persist else [])
        if held_control:
            server_args.append("--hold-usage")
        proc = subprocess.Popen(server_args, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                env={**os.environ, **cli._roots_env(runtime)})

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        with log_path.open("xb") as log:
            with patch.object(cli, "resolve_packaged_runtime", lambda: runtime), \
                    patch.object(cli, "_bootstrap_runtime", lambda _: None), \
                    patch.object(cli, "_launch_desktop_app", launch), patch.object(cli, "_wait_for_ready", observe_ready):
                code = cli.main(["run", "--start", "--no-stream", "--result-json-out", str(result_file),
                                 f"Reply with exactly {TOKEN[phase]} and use no tools."])
            clock["cli_finished_seconds"] = time.monotonic() - started
            require(code == 0 and result_file.is_file() and ready_url is not None, "CLI success or result missing")
            require(addressed(ready_url), "post-response server identity changed")
            result = json.loads(result_file.read_text(encoding="utf-8"))
            task_id = result.get("task_id")
            with engine.request_lock:
                requests, unaddressed = engine.received[:], engine.unaddressed
            require(result.get("status") == "completed" and str(result.get("result") or "").strip() == TOKEN[phase]
                    and isinstance(task_id, str) and re.fullmatch(r"[0-9a-f]{8,64}", task_id)
                    and len(requests) == 1 and not unaddressed, "addressed loopback completion not confirmed")
            deadline = time.monotonic() + 5
            while boot_facts(ready_url) != ("ready", True, True, "done"):
                require(proc.poll() is None and time.monotonic() < deadline, "post-response gateway readiness incomplete")
                time.sleep(0.05)
            clock["first_model_seconds"] = requests[0] - started
            require(clock["cli_ready_seconds"] <= clock["first_model_seconds"] <= clock["cli_finished_seconds"],
                    "model request outside the addressed CLI interval")
            if want_history:
                require(monitor_done.wait(5), "cold history observer did not finish")
                if monitor_errors:
                    raise RuntimeError("cold UI read failed") from monitor_errors[0]
                require(history_window is not None, "cold history read missing")
    finally:
        os.environ.pop("OUROBOROS_URL", None)
        finished.set()
        watcher.join(timeout=4)
        if proc is not None:
            signalled = proc.poll() is None
            if signalled:
                proc.terminate()  # Exact fixture child. safe_test reaps the broader tree.
            status = proc.wait(timeout=35)
            require(signalled and status == 128 + signal.SIGTERM,
                    f"fixture child did not confirm handled SIGTERM: returncode={status}")
    require(not watcher.is_alive(), "cold UI observer did not exit")
    lock_window = None
    if held_control:
        entered, released = json.loads((root / "usage-lock-window.json").read_text(encoding="utf-8"))
        lock_window = [entered - started, released - started]
        require(state_window is not None and intermediate is not None and history_window is not None
                and 0 <= lock_window[0] <= state_window[0] <= state_window[1] <= intermediate
                <= history_window[0] <= history_window[1] <= lock_window[1] <= clock["cli_ready_seconds"],
                "cold state or dialogue read outside the witnessed lock interval")
    report = json.loads((root / f"migration-{phase}.json").read_text(encoding="utf-8"))
    require(report["sqlite"] == sqlite3.sqlite_version, "fixture server SQLite differs from probe")
    ddl_windows = [[start - started, end - started] for start, end in report["projection_ddl_windows"]]
    history_inside_ddl = history_window is not None and any(
        first <= history_window[0] <= history_window[1] <= last for first, last in ddl_windows)
    ready_report = json.loads((root / f"supervisor-{phase}.json").read_text(encoding="utf-8"))
    supervisor = ready_report["at"] - started
    require(0 < supervisor <= clock["cli_finished_seconds"], "startup note missing or too late")
    require(ready_report["state_reads"] == [expected_state], "boot did not read the current seeded primary state")
    return task_id, proc.pid, {
        **clock, "usage_seconds": report["usage_seconds"], "index_seconds": report["index_seconds"],
        "projection_ddl_calls": len(ddl_windows), "projection_ddl_windows_seconds": ddl_windows,
        "cold_state_window_seconds": state_window, "cold_history_window_seconds": history_window,
        "history_inside_projection_ddl": history_inside_ddl, "supervisor_seconds": supervisor,
        "dialogue_during_usage_seconds": intermediate, "held_control": held_control,
        "usage_lock_wait_window_seconds": lock_window, "phase_ready_after_response": True,
        "server_shutdown_returncode": status,
        "boot_state_quality": expected_state[0], "boot_state_source": expected_state[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", choices=("persist", "wal"), required=True)
    parser.add_argument("--fixture-persist", action="store_true")
    parser.add_argument("--expect", choices=("candidate", "legacy"), required=True)
    parser.add_argument("--rows", type=int, default=750_000)
    parser.add_argument("--server", choices=tuple(TOKEN), help=argparse.SUPPRESS)
    parser.add_argument("--hold-usage", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    require(args.rows in (120, 750_000) and (not args.fixture_persist or args.journal == "persist"), "invalid args")
    require((args.report is None) == bool(args.server)
            and args.hold_usage == ((args.expect, args.server, args.rows) == ("candidate", "first", 120)), "invalid mode")
    scratch, root = boundary(server_child=bool(args.server))
    from ouroboros import _usage_open_sets as ops, packaged_cli as cli, store, usage_store as s
    from ouroboros.config import DATA_DIR

    require(DATA_DIR == root and Path(s.__file__).resolve().parents[1] == Path.cwd(), "wrong product import or data root")
    names = PROJECTION.intersection(ops.INDEXES)
    require(names == (PROJECTION if args.expect == "candidate" else set())
            and all(isinstance(ops.INDEXES[name], str) for name in names), "wrong checkout")
    if args.server:
        serve(root, names, args)
        return
    require(not (root / s.STORE_REL).exists() and not (root / "settings.json").exists(), "expected fresh scratch")
    from ouroboros.test_environment import declare_scratch, isolated_environment

    defaults = isolated_environment(scratch, Path.cwd(), source={}, create=False)
    children = {relative.parts[0] for value in defaults.values() if Path(value).is_relative_to(scratch)
                and (relative := Path(value).relative_to(scratch)).parts}
    for directory in (scratch / child for child in sorted(children - {"pycache.noindex"})):
        if directory.is_dir():
            declare_scratch(directory, "process-temp", owner="synthetic startup qualification")
    from supervisor.message_bus import log_chat
    from supervisor.state import read_state, save_state

    # Once canonical chat history exists, a missing primary and backup are no longer a fresh root.
    save_state({}, drive_root=root)
    initial_state = state_facts(read_state(root))
    require(initial_state[:2] == ["current", "primary"] and isinstance(initial_state[2], str)
            and re.fullmatch(r"[0-9a-f]{32}", initial_state[2]), "initial primary state was not saved")
    path = seed(root, args, names)
    seeded = log_chat("out", 1, 0, HISTORY_TOKEN, drive_root=root, require_write=True,
                      ts="2026-01-01T00:00:01Z")
    require(seeded is not None and seeded["text"] == HISTORY_TOKEN, "cannot seed canonical Main history")
    seed_bytes = path.stat().st_size
    require(args.rows != 750_000 or 2.8 * 1024**3 < seed_bytes < 3.9 * 1024**3, "fixture not ~3 GiB")
    with fixture_persist(store, path) if args.fixture_persist else contextlib.nullcontext():
        initial = snapshot(root)
        retained(initial, args.rows, args.journal, set())
        require(initial["marker"] == [0, args.rows + 2], "seed publication marker mismatch")
        boot_series, task_ids, pids, stable_indexes = [], [], [], None
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model) as engine:
            engine.request_lock, engine.unaddressed, engine.phase = threading.Lock(), 0, "first"
            mock = threading.Thread(target=engine.serve_forever, daemon=True)
            mock.start()
            try:
                (root / "settings.json").write_text(json.dumps({"USE_LOCAL_MAIN": True, "USE_LOCAL_LIGHT": True,
                    "LOCAL_MODEL_PORT": engine.server_port, "LOCAL_MODEL_CONTEXT_LENGTH": 80000,
                    "OUROBOROS_MODEL": "local-model", "OUROBOROS_MODEL_LIGHT": "local-model", "OUROBOROS_MODEL_FALLBACKS": "",
                    "OUROBOROS_CONTEXT_MODE": "low", "OUROBOROS_TASK_REVIEW_MODE": "off", "OUROBOROS_SAFETY_MODE": "off",
                    "OUROBOROS_MAX_WORKERS": 1, "TOTAL_BUDGET": 10}), encoding="utf-8")
                runtime = cli.PackagedRuntime(scratch / "app", Path(sys.executable), scratch / "app", Path.cwd(), root,
                                              Path("VERSION").read_text().strip())
                previous = initial
                for phase in TOKEN:
                    before = snapshot(root, tasks=task_ids)
                    require(before == previous, "pre-boot ledger observation drifted")
                    require(not any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm")), "cold open has WAL sidecar")
                    require(state_facts(read_state(root)) == initial_state, "seeded state changed before boot")
                    task_id, pid, sample = check_start(runtime, phase, engine, args, initial_state)
                    require(state_facts(read_state(root)) == initial_state, "boot did not retain the seeded primary state")
                    require(task_id not in task_ids and pid not in pids, "duplicate fixture task or server")
                    task_ids.append(task_id)
                    pids.append(pid)
                    after = snapshot(root, tasks=task_ids)
                    retained(after, args.rows, args.journal, names)
                    count, seq = after["task_attempts"][task_id]
                    require(count == 1 and before["marker"][0] == after["marker"][0]
                            and before["marker"][1] < seq <= after["marker"][1]
                            and all(after["task_attempts"][k] == v for k, v in before["task_attempts"].items()),
                            "new settled task attempt or retained marker proof missing")
                    require(stable_indexes is None or stable_indexes == after["indexes"], "repeat index identity changed")
                    stable_indexes, previous = after["indexes"], after
                    boot_series.append({**sample, "history_before": before["historical_attempts"],
                        "history_after": after["historical_attempts"], "marker_before": before["marker"],
                        "marker_after": after["marker"], "new_settled_attempts": count, "state_retained": True})
            finally:
                engine.shutdown()
                mock.join(timeout=3)
        ticks = selection(root, names)
    report = {"cli_mode": "packaged", "expect": args.expect, "rows": args.rows, "journal": args.journal,
              "sqlite": sqlite3.sqlite_version, "fixture_persist": args.fixture_persist,
              "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "seed_bytes": seed_bytes,
              "seed_schema_sha256": initial["schema_sha256"],
              "selection_ticks": ticks, "boots": boot_series}
    with args.report.open("x", encoding="utf-8") as out:
        json.dump(report, out, sort_keys=True, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
