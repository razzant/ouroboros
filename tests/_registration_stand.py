"""Opt-in P diagnostic. From the checkout, with the project's Python:

python -I -S scripts/safe_test.py -- python -m tests._registration_stand --sizes 1000 10000 100000 1000000

One fresh hosted driver per size and axis. Cold means first pass after setup in that
process, warm repeats the sequence, changed follows another process's rename.
Use --operations to isolate a path. Turns and admissions leave their real records.
Compare like passes across sizes. Wall time includes child waits. CPU and peak RSS
are the host process's (RSS includes seeding; the manifest gives that baseline).
History work includes the reader child. On driver failure completed samples print as
partial before the error. --driver-timeout changes only this diagnostic's child bound;
set the outer safe_test timeout separately. Product deadlines still apply.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from tests import _registration_root as p
from tests._cost_meter import tagged, tag_of

HISTORY = {"history": p.project_chat_id(p.TARGET), "main_history": 1}
OPERATIONS = ("state", *HISTORY, "memory", "main", "project", "reply", "admission", "folder")
LIVE = "live-author"


def _timing(start):
    try:
        import resource
    except ImportError:
        rss = None
    else:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            rss *= 1024
    return dict(wall_s=time.monotonic() - start[0], cpu_s=time.process_time() - start[1], peak_rss_bytes=rss)


def _web(driver, srv, ctx, op, text):
    project = {"project": p.TARGET, "reply": p.OTHER}.get(op, "")
    chat = p.project_chat_id(project) if project else 1
    ctx.bridge.ui_send(text, sender_session_id="registration", client_message_id=tag_of(), chat_id=chat,
                       project_id=project,
                       task_metadata={"reply_to": "task:" + LIVE} if op == "reply" else {})
    update, = ctx.bridge.get_updates(offset=0, timeout=0)
    msg = update["message"]
    assert (msg["from"]["id"], msg["source"], msg["chat"]["id"], msg["text"]) == (1, "web", chat, text)
    driver._dispatch_turn(srv, ctx, update)


def _check_request(messages, op, text, size):
    from tests._stand import _messages_text

    body = "\n".join(_messages_text(messages))
    # Runtime metadata can repeat the opening text and routing IDs without showing any dialogue.
    owner = _messages_text(m for m in messages if m.get("role") == "user")
    assert any(text in part.splitlines() for part in owner), (op, text)
    lines = body.splitlines()
    for marker in p.MARKERS.values():
        assert any(line.endswith("] " + marker) for line in lines), (op, marker)
    hit = re.search(r"## Runtime context\s*\n(\{)", body)
    assert hit, op
    runtime, _ = json.JSONDecoder().raw_decode(body[hit.start(1):])
    manifest = runtime[op + "_routing_manifest"]
    if op == "project":
        assert runtime["project_room"]["project_id"] == p.TARGET and not manifest["active_roots"]
    else:
        assert len(manifest["projects"]) == 40 and manifest["omissions"]["projects"] == size - 40
    return {"request_chars": len(body), "route": op}


def _live(ctx, root):
    from ouroboros.conversation_lease import open_author_intake
    from ouroboros.task_results import write_task_result

    chat = p.project_chat_id(p.OTHER)
    task = dict(id=LIVE, chat_id=chat, project_id=p.OTHER, delegation_role="root", root_task_id=LIVE, drive_root=str(root))
    write_task_result(root, LIVE, "running", chat_id=chat, project_id=p.OTHER, title="Live",
                      root_task_id=LIVE, delegation_role="root")
    ctx.RUNNING[LIVE] = {"task": task, "attempt": 1}
    assert open_author_intake(root, LIVE, "work:" + LIVE, attempt=1)


def measure(meter, srv, client, result, root, spec, driver):
    """The existing cost driver's real server, parked supervisor and metered history reader."""
    from ouroboros import llm, memory_inventory, projects_registry as registry
    from ouroboros.gateway import history_reader
    from ouroboros.owner_mailbox import drain_owner_entries
    from supervisor import workers
    from tests import _turn_shapes

    size, ops = spec["size"], spec["operations"]
    seed_start = time.monotonic(), time.process_time()
    manifest, chats = p.seed(root, size, spec["axis"])
    manifest["seed"] = _timing(seed_start)
    manifest.update(python=sys.version.split()[0], sqlite=sqlite3.sqlite_version, platform=sys.platform,
                    operations=ops, dialogue_rows=len(p.MARKERS), recent=len(p._RECENT))
    result["registrations"] = {"manifest": manifest, "samples": []}
    ctx = driver._event_ctx(srv)
    ctx.update_state(lambda st: st.update(owner_id=1, owner_chat_id=1))
    checkpoint = root.parent / "samples.jsonl"
    checkpoint.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    if HISTORY.keys() & set(ops):
        assert history_reader.reader.ready.wait(driver.READY_TIMEOUT_SEC), history_reader.reader._failure
    driver.no_carrier_can_start()
    if {"main", "project"}.intersection(ops):
        driver._boot_census(srv, root)
        _turn_shapes.boot_catalogue(_turn_shapes.WIDE_WINDOW)
    if "reply" in ops:
        _live(ctx, root)
    seen_mail = set()
    requests, refuse = {}, llm.LLMClient.chat

    def first(self, *args, **kwargs):
        tag = tag_of()
        requests[tag] = (meter.snapshot(tag)["counts"], _timing(start), kwargs.get("messages") or args[0])
        return refuse(self, *args, **kwargs)

    llm.LLMClient.chat = first
    for phase in ("cold", "warm", "changed"):
        if phase == "changed":
            subprocess.run([sys.executable, "-c", "from ouroboros.projects_registry import update_project; "
                            "import sys; update_project(sys.argv[1], sys.argv[2], name=sys.argv[3])",
                            str(root), p.WAITING, p.NEW_NAME], check=True)
        name = p.NEW_NAME if phase == "changed" else p.OLD_NAME
        for op in ops:
            tag = f"T:{op}:{phase}"
            headers = {"x-cost-boundary": tag}
            text = f"Registration-{op}-{phase}"
            response, facts = None, {}
            before = len(result.get("model_calls", []))
            start = time.monotonic(), time.process_time()
            if op == "state":
                response = client.get("/api/state", headers=headers)
            elif op in HISTORY:
                response = client.get(f"/api/chat/history?chat_id={HISTORY[op]}", headers=headers)
            elif op == "memory":
                rows = tagged(tag, lambda: memory_inventory.open_rows_by_room(root))
            elif op in ("admission", "folder"):
                task = {"task_id": text, "description": text, "memory_mode": "empty"}
                if op == "admission":
                    task["project_id"] = p.ADMIT
                else:
                    task["workspace_root"] = str(root.parent / "folders" / p.ADMIT)
                # A ready pool admits to the real queue. No worker takes the work.
                with patch.object(workers, "_worker_pool_execution_state",
                                  return_value={"available": True, "disabled_reason": ""}):
                    response = client.post("/api/tasks", json=task, headers=headers)
            else:
                tagged(tag, lambda: _web(driver, srv, ctx, op, text))
            alive = meter.join_spawned(tag, timeout=driver.READY_TIMEOUT_SEC)
            assert not alive, (tag, alive)
            timing = _timing(start)
            driver.READER.merge(meter, result)
            counts = meter.snapshot(tag)["counts"]
            if response is not None:
                assert response.status_code == 200, (tag, response.text[:400])
                body = response.json()
                facts["wire_bytes"] = len(response.content)
            calls = result.get("model_calls", [])[before:]
            if op in ("main", "project"):
                assert calls == [tag], (tag, calls)
                counts, timing, messages = requests.pop(tag)
                facts.update(_check_request(messages, op, text, size))
                driver._lane_rows_ended()
            else:
                assert not calls, (tag, calls)
            if op == "state":
                p.check_question(body, name)
                ids = body["project_chat_ids"]
                assert ids == sorted(chats) and body["project_listable_count"] == size
                assert any(row["id"] == p.WAITING and row["name"] == name and row["closed"]
                           for row in body["projects"][50:])
                wire = json.dumps(ids, separators=(",", ":")).encode()
                assert wire in response.content
                facts.update(reservations=len(ids), reservation_bytes=len(wire),
                             projects=len(body["projects"]), question_project=name)
            elif op in HISTORY:
                assert result["read_paths"][tag] == ["child"]
                assert any(k.endswith("<- (reader child)") for k in meter.snapshot(tag)["callers"])
                assert p.MARKERS[HISTORY[op]] in [m.get("text") for m in body["messages"]]
                assert all(marker not in response.text for chat, marker in p.MARKERS.items() if chat != HISTORY[op])
                facts["reader"] = "child"
            elif op == "memory":
                p.check_memory(rows)
            elif op == "reply":
                mail, = drain_owner_entries(root, LIVE, seen_ids=seen_mail)
                assert mail["work_reply"] and mail["relay"]["text"] == text == mail["owner_rows"][0]["text"]
                assert mail["relay"]["reply_to"]["address"] == "task:" + LIVE
                facts["mailbox"] = LIVE
            elif op in ("admission", "folder"):
                assert body["ok"] and body["status"] == "scheduled" and body["task_id"] == text
                admitted, = [t for t in ctx.PENDING if t["id"] == text]
                assert admitted["project_id"] == p.ADMIT and admitted["_project_admission"]["project_id"] == p.ADMIT
                facts["admitted"] = admitted["project_id"]
            assert not counts.get("network_refused"), tag
            assert all(counts.get(k, 0) > 0 for k in ("statements", "vm_steps", "rows_crossed")), (tag, counts)
            sample = dict(phase=phase, operation=op, counts=counts, **timing, **facts)
            result["registrations"]["samples"].append(sample)
            with checkpoint.open("a", encoding="utf-8") as output:
                print(json.dumps(sample), file=output)
        assert registry.project_thread_name(root, p.project_chat_id(p.WAITING)) == name


def main():
    from tests._stand_cache import CHILD_TIMEOUT_SEC, drive

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--axis", choices=("open", "closed"))
    parser.add_argument("--driver-timeout", type=int, default=CHILD_TIMEOUT_SEC, help="seconds per size and axis")
    parser.add_argument("--operations", choices=OPERATIONS, nargs="+", default=OPERATIONS)
    args = parser.parse_args()
    if args.driver_timeout <= 0 or len(set(args.operations)) != len(args.operations):
        parser.error("use a positive driver timeout and name each operation once")
    if not __debug__ or not os.environ.get("OUROBOROS_TEST_TEMP_ROOT"):
        parser.error("run with assertions enabled under scripts/safe_test.py")
    for size in args.sizes:
        if not p.BASE <= size <= 1_000_000:
            parser.error(f"size outside {p.BASE}..1000000")
        for axis in ([args.axis] if args.axis else ("open", "closed")):
            with tempfile.TemporaryDirectory(dir=os.environ["OUROBOROS_TEST_TEMP_ROOT"]) as folder:
                home = Path(folder)
                (home / "repo").mkdir()
                (home / "data").mkdir()
                (home / "facts.json").write_text('{"k":1}', encoding="utf-8")
                (home / "data/settings.json").write_text(json.dumps({
                    "TOTAL_BUDGET": 100, "OUROBOROS_MAX_WORKERS": 2, "OUROBOROS_MODEL_FALLBACKS": []}), encoding="utf-8")
                try:
                    result = drive(home, plan="registrations", size=size, axis=axis, operations=args.operations,
                                   timeout=args.driver_timeout, driver_timeout=args.driver_timeout)
                except (RuntimeError, subprocess.TimeoutExpired):
                    checkpoint = home / "samples.jsonl"
                    if checkpoint.exists():
                        # A stopped writer may not have finished its final line.
                        lines = [json.loads(line) for line in checkpoint.read_bytes().split(b"\n")[:-1]]
                        if lines:
                            print(json.dumps(dict(partial=True, manifest=lines[0], samples=lines[1:])), flush=True)
                    raise
                print(json.dumps(result["registrations"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
