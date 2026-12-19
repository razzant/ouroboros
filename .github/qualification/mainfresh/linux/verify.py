"""Verify receipts from the disposable Ubuntu Main return qualification."""

import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree


EARLY = "Reply from the same connection: visible on return while every history response is held"
NODE_EXPECT = {
    **{f"Main return from {cover} paints delivered rows before saved history": EARLY
       for cover in ("Settings", "Project", "Settings (hide first)", "Settings (cover first)")},
    "Main: the first press after Settings checks the question (settled on the phone)": None,
    "Main: the first press after Settings checks the question (newly delivered, still open)":
        "the form is visible before history",
    "Main: leaving again during a real reconnect does not turn the outstanding gap into a quiet return":
        "the interrupted recovery owns one new whole read even with the overlapping receipt",
}
ENGINES = ("chromium", "webkit")
READER_WITNESS = "test_actual_reader_waits_for_short_queue_contention_and_falls_back_on_timeout"
READER_RED = re.compile(r"AssertionError: assert \(200, \[['\"]server['\"]\]\) == \(200, \[['\"]child['\"]\]\)")
BLOCKS = {"unheld-a": (("settings",), 3, 0, 0, False),
          "unheld-b": (("settings",), 2, 0, 0, False),
          "quick": (("settings",), 2, 0, 0, False),
          "hold": (("settings",), 2, 12, 0, True),
          "lifecycle": (("blur", "hidden", "gap"), 2, 0, 0, False),
          "noise-490": (("settings",), 2, 0, 490, False),
          "noise-510": (("settings",), 2, 0, 510, False),
          "narrow": (("settings",), 1, 0, 0, True),
          "question": (("settings",), 1, 0, 0, False)}


def exit_code(path):
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def emit(report, name, value, ok):
    (report / f"{name}.json").write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{name}: {'qualified' if ok else 'see evidence (qualification failed or incomplete)'}")
    return 0 if ok else 1


def check_node(report, lane):
    text = (report / f"{lane}.tap").read_text(encoding="utf-8", errors="replace")
    code = exit_code(report / f"{lane}.exit")
    rows = []
    starts = list(re.finditer(r"^(ok|not ok) (\d+) - ([^\n]+)$", text, re.M))
    for i, start in enumerate(starts):
        status, index, name = start.groups()
        skipped = bool(re.search(r"\s+#\s*(?:SKIP|TODO)\b", name, re.I))
        diagnostics = text[start.end(): starts[i + 1].start() if i + 1 < len(starts) else len(text)]
        assertion = bool(re.search(r"^  code: ['\"]?ERR_ASSERTION['\"]?\s*$", diagnostics, re.M))
        diagnostic = re.search(r"^  error: ([^\n]*)\n(?:    ([^\n]*))?", diagnostics, re.M)
        error = None
        if diagnostic:
            error = (diagnostic[2] if diagnostic[1] == "|-" else diagnostic[1] or "").strip("'\"")
        rows.append({"index": int(index), "name": name, "status": status,
                     "skipped_or_todo": skipped, "assertion": assertion, "error": error})
    plan = re.findall(r"^1\.\.(\d+)$", text, re.M)
    structural = (text.startswith("TAP version 13\n") and bool(rows) and plan == [str(len(rows))]
                  and [row["index"] for row in rows] == list(range(1, len(rows) + 1)))
    controls = [row for row in rows if row["name"] in NODE_EXPECT]
    matched = Counter(row["name"] for row in controls) == Counter(NODE_EXPECT.keys())
    if lane == "node-red":
        ok = (code == 1 and structural and matched and len(rows) == len(controls)
              and all(not row["skipped_or_todo"] and (
                  row["status"] == "ok" if NODE_EXPECT[row["name"]] is None else
                  row["status"] == "not ok" and row["assertion"] and row["error"] == NODE_EXPECT[row["name"]])
                      for row in controls))
    else:
        ok = (code == 0 and structural and matched and all(row["status"] == "ok" for row in rows)
              and not any(row["skipped_or_todo"] for row in controls))
    return emit(report, lane, {"exit": code, "complete_tap": structural, "expected_controls_present": matched,
                               "qualified": ok, "rows": rows}, ok)


def check_pytest(report, lane, xml, paths):
    code = exit_code(report / f"{lane}.exit")
    rows = []
    try:
        root = ElementTree.parse(xml)
    except (OSError, ElementTree.ParseError):
        root = None
    actual_server_instead_of_child = False
    if root is not None:
        for node in root.iter("testcase"):
            statuses = [tag.tag for tag in node if tag.tag in {"failure", "error", "skipped"}]
            rows.append({"class": node.get("classname", ""), "name": node.get("name", ""),
                         "result": "+".join(statuses) or "passed", "time_s": node.get("time")})
            failure = node.find("failure")
            if statuses == ["failure"] and node.get("name") == READER_WITNESS and failure is not None:
                actual_server_instead_of_child = bool(READER_RED.search(failure.get("message", "")))
    modules = {row["class"] for row in rows if row["result"] == "passed"}
    wanted = [path.removesuffix(".py").replace("/", ".") for path in paths if path.endswith(".py")]
    missing = [name for name in wanted if not any(m == name or m.startswith(name + ".") for m in modules)]
    names = [(row["class"], row["name"]) for row in rows]
    allowed = {"passed"} if lane == "size" else {"passed", "skipped"}
    witness = [row for row in rows if row["class"] == "tests.test_room_history_reader" and row["name"] == READER_WITNESS]
    if lane == "python-red":
        ok = code == 1 and len(rows) == len(witness) == 1 and actual_server_instead_of_child
    else:
        ok = (code == 0 and bool(rows) and len(names) == len(set(names)) and not missing
              and all(row["result"] in allowed for row in rows)
              and (lane != "python" or (len(witness) == 1 and witness[0]["result"] == "passed")))
    # Leave raw JUnit outside the archive; raw runner log stays separate from this projection.
    return emit(report, lane, {"exit": code, "junit_readable": root is not None, "qualified": ok,
                              "missing_passing_modules": missing, "actual_server_instead_of_child": actual_server_instead_of_child,
                              "reader_witness": witness, "cases": rows}, ok)


def finite_stats(values):
    sample = sorted(v for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    return {"n": len(sample), "median": statistics.median(sample) if sample else None,
            "p90_nearest_rank": sample[math.ceil(len(sample) * .9) - 1] if sample else None}


def browser_checks(row, side, unheld, hold, noise):
    timing, trace = row["timing"], row["browser"]
    gate, wall_gate = row.get("gate_browser_t"), row.get("gate_wall_ms")
    initial, target = row["initial_revision"], row["published_revision"]
    ret, joint = trace["returning"], trace["first"]["joint"]
    error = []
    history, posts = timing["history"], timing["main_seen_posts"]
    blocked = [r for r in history if "hold_enter_ms" in r]
    if row["unheld"] != unheld or row["noise_sent"] != (0 if row["case"] == "gap" else noise):
        error.append("wrong stimulus configuration")
    if unheld:
        if gate is not None or wall_gate is not None or blocked:
            error.append("ordinary unheld pair used a delay gate")
    elif (gate is None or wall_gate is None or not row["hold_observed"] or not blocked
          or any(r.get("release_ms", wall_gate) < wall_gate for r in history if r.get("fresh") and r.get("status") == 200)):
        error.append("no blocking request or fresh HTTP escaped the gate")
    elif hold and gate - trace["first"]["main"] < hold * 1000:
        error.append("long hold shorter than advertised")

    # A JS dispatch is the earliest attempt, even if the browser cancels it
    # before Playwright sees a request. A later observed POST cannot excuse it.
    acks = [a for a in trace["acknowledgements"] if a["revision"] > initial]
    arrivals = [p for p in posts if p["main_seen_revision"] > initial]
    covering_http = [r for r in history if r.get("covering") and r.get("revision") == target
                     and r.get("status") == 200 and "release_ms" in r and not r.get("route_error")]
    if target != initial + 3 or any(rev not in (initial, target) for rev in row["state_revisions"]):
        error.append("progress or the edit changed Main's revision; expected only three standalone arrivals")
    after_frames = [event["proof"] for event in trace["timeline"] if event["kind"] == "after-covering-frame"]
    resets = [event for event in trace["timeline"] if event["kind"] == "attention-reset"]

    def witnessed(ack):
        proof = ack["coveringFrame"]
        return (ack["revision"] == target and ack["attended"] and ack["focused"] and not ack["hidden"] and ack["main"]
                and proof is not None and proof in after_frames and proof["revision"] == target
                and proof["epoch"] == ack["epoch"] and proof["socket"] == ack["socket"] is not None
                and ret <= proof["response_t"] <= proof["t"] <= proof["after_t"] <= ack["t"]
                and (gate is None or gate < proof["response_t"])
                and not any(proof["epoch"] < event["epoch"] and event["t"] <= ack["t"] for event in resets))

    if not covering_http or not acks or not after_frames:
        error.append("missing covering HTTP, focused frame, or fresh JS ACK")
    elif not all(map(witnessed, acks)):
        error.append("fresh ACK sent before the renderer task after a covering frame or across an attention loss")
    if (not arrivals or row["final_seen_revision"] != target
            or any(p["main_seen_revision"] != target or p.get("status") != 200 or p.get("route_error")
                   or not any(r["release_ms"] <= p["start_ms"] for r in covering_http)
                   or wall_gate is not None and p["start_ms"] < wall_gate for p in arrivals)):
        error.append("fresh preferences POST missing, refused, or arrived before covering HTTP")

    joint_after_return = bool(joint and joint["focused"] and joint["operable"] and joint["t"] >= ret
                              and all(joint[key]["readable"] for key in ("result", "reply")))
    joint_before_release = joint_after_return and gate is not None and joint["t"] <= gate
    if side == "candidate" and row["case"] != "gap":
        if not joint_after_return or joint["t"] - ret > 1000 or not (unheld or joint_before_release):
            error.append("no post-return frame with both readable texts and operable question within 1 s")
        if not unheld:
            snapshot = row["snapshots"]["before-release"]
            if not (snapshot["focused"] and snapshot["operable"]
                    and all(snapshot["markers"][k]["readable"] for k in ("result", "reply"))):
                error.append("the joint view did not persist to the pre-release sample")
        if noise != 510 and timing["readable_updating_from_return_ms"] is not None:
            error.append("unnecessary visible Updating")
    if row["case"] == "gap" and joint_before_release:
        error.append("joint frame before recovery on the missing-socket control")
    if hold and side == "base" and joint_before_release:
        error.append("long baseline did not witness delayed render")
    if noise in (490, 510):
        if not any(not r["query"].get("cursor") and r["progress_rows"] == 60 and r["progress_from"] > 0
                   and r["window_complete"] is False and r["truncated_by"] == ["quota"] for r in covering_http):
            error.append("covering GET did not serve a quota-bounded progress window")
        before = row["snapshots"]["before"]["workTimeline"]
        away = row["snapshots"]["away-after-arrivals"]["workTimeline"]
        held = row["snapshots"]["before-release"]["workTimeline"]
        after = row["snapshots"]["after"]["workTimeline"]
        if not (all(t["expanded"] and t["rows"] > 0 for t in (before, away, held, after))
                and before["drawn"] and not away["drawn"] and held["drawn"] and after["drawn"]
                and before["steps"] == away["steps"] == []):
            error.append("the work timeline did not stay expanded and undrawn while away")
        if noise == 490 and side == "candidate" and held["steps"] != list(range(1, 491, 2)):
            error.append("490 WS frames did not draw all 245 steps for the expanded work before history")
        # Test the exact suffix drawn from the newest page. Retained earlier
        # live steps are allowed; duplicate or out-of-order rows are not.
        tail_start = 431 if noise == 490 else 452
        expected = list(range(tail_start | 1, noise, 2))
        if noise == 510:
            expected.insert(expected.index(509), "saved")
        steps = after["steps"]
        rank = lambda step: 508.5 if step == "saved" else step
        if steps != sorted(set(steps), key=rank) or [s for s in steps if rank(s) >= tail_start] != expected:
            error.append(f"{noise}-frame case lost, duplicated or reordered the recovered timeline tail")
        if noise == 510:
            snapshots = row["snapshots"]
            order = ["edit", "question", "result", "reply"]
            if ("saved" in held["steps"] or snapshots["after"]["rowOrder"] != order
                    or side == "candidate" and snapshots["before-release"]["rowOrder"] != order):
                error.append("overflow did not preserve dialogue order across live replay and the saved page")
            visible_recovery = any(event["kind"] == "status" and event["tone"] == "updating" and event["readable"]
                                   and ret <= event["t"] <= gate for event in trace["timeline"])
            if not visible_recovery or snapshots["after"]["status"]["tone"] == "updating":
                error.append("overflow recovery was not shown during the hold or did not clear after the bounded read")
    return error


def question_checks(row):
    proof = row["question_witness"]
    frame, click, posts = proof["first_frame"], proof["click"], proof["decisions"]
    witness = click["joint"] if click else None
    return [] if (frame["promptReadable"] and frame["hitTested"] and click and click["trusted"] is True
                  and click["onProvenOption"] and click["frame"] and frame["t"] <= click["t"]
                  and witness and witness["promptReadable"] and witness["hitTested"]
                  and len(posts) == 1 and posts[0]["accepted"] and posts[0]["while_history_held"]
                  and posts[0]["body"]["decision_id"] == "quiz:probe-question-task:probe-question"
                  and posts[0]["body"]["option_index"] == 0
                  and not any(proof[k] for k in ("released_before_observation", "fresh_history_released",
                                                 "fresh_ack_dispatched", "fresh_read_credit"))) else [
        "no trusted press on a jointly readable prompt/answer with one settled option while history was held"]


def arm(report, block, side):
    target = report / "browser" / block / side
    cases, count, hold, noise, screenshots = BLOCKS[block]
    unheld = block.startswith("unheld-")
    question = block == "question"
    code = exit_code(target / "exit")
    record = {"exit": code, "engines": {}, "errors": []}
    errors = record["errors"]
    if code != 0:
        errors.append("probe_not_successful (see exit, console, and partial repeats)")
    try:
        summary = json.loads((target / "summary.json").read_text(encoding="utf-8"))
        config = summary["configuration"]
        record["input_sha256"] = config["sources_sha256"]
        view = ({"width": 414, "height": 820}, "light") if block == "narrow" else ({"width": 1026, "height": 629}, "dark")
        if (tuple(config["case"]), config["repeats"], config["hold_seconds"], config["noise"], config["screenshots"],
                config["unheld"], config["engine"], Path(config["repo"]).name, (config["viewport"], config["theme"]),
                config["question_witness"], config["expanded_timeline"]) != (
                cases, count, hold, noise, screenshots, unheld, "both", side, view, question, noise == 490):
            errors.append("unexpected_inputs")
        if summary.get("engine_errors") or set(summary["engines"]) != set(ENGINES):
            errors.append("engine_setup_or_teardown (see summary.json)")
        for engine in ENGINES:
            with (target / engine / "repeats.jsonl").open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            expected = {(case, n) for case in cases for n in range(1, count + 1)}
            present = [(row["case"], row["repeat"]) for row in rows]
            if len(present) != len(expected) or set(present) != expected:
                errors.append(f"{engine}: missing or duplicate observations")
            for row in rows:
                meter = row["browser_resources"]
                tag = f"{engine}/{row['case']}/{row['repeat']}"
                if not row["measurement_valid"]:
                    errors.append(f"{tag}: invalid stimulus, rendering, or convergence")
                if (meter.get("state") != "sampled" or not meter.get("samples") or not meter.get("peak_rss_bytes")
                        or meter.get("cpu_s_lower_bound") is None):
                    errors.append(f"{tag}: missing browser process measurements")
                if row["measurement_valid"]:
                    checks = question_checks(row) if question else browser_checks(row, side, unheld, hold, noise)
                    errors.extend(f"{tag}: {item}" for item in checks)
            frames = ("question", "answered") if question else ("held", "after") if screenshots or noise == 510 else ()
            if any(not (target / engine / f"settings-001-{stage}.png").is_file() for stage in frames):
                errors.append(f"{engine}: missing inspection frames")
            record["engines"][engine] = summary["engines"][engine]
    except (OSError, KeyError, ValueError, TypeError) as exc:
        errors.append(f"incomplete_or_invalid_probe_evidence: {exc}")
    return record


def unheld_settings(report, side, engine):
    rows = []
    for block in ("unheld-a", "unheld-b"):
        with (report / "browser" / block / side / engine / "repeats.jsonl").open(encoding="utf-8") as stream:
            rows.extend(row for row in map(json.loads, stream) if row["measurement_valid"])
    by_metric = {key: finite_stats(row["timing"]["markers"][key]["visible_from_return_ms"] for row in rows)
                 for key in ("result", "reply")}
    for label in ("joint_from_return_ms", "canonical_edit_from_return_ms", "readable_updating_from_return_ms"):
        by_metric[label] = finite_stats(row["timing"][label] for row in rows)
    for label, field in (("browser_rss_bytes", "peak_rss_bytes"), ("browser_cpu_s_lower_bound", "cpu_s_lower_bound")):
        by_metric[label] = finite_stats(row["browser_resources"].get(field) for row in rows)
    return {"valid": len(rows), "metrics": by_metric}


def check_browser(report, base, candidate):
    records = {block: {side: {**arm(report, block, side), "product_sha": sha}
                       for side, sha in (("base", base), ("candidate", candidate))
                       if block != "question" or side == "candidate"} for block in BLOCKS}
    findings = []
    all_sources = {json.dumps(record.get("input_sha256"), sort_keys=True)
                   for pair in records.values() for record in pair.values()}
    if len(all_sources) != 1 or "null" in all_sources:
        findings.append("probe_sources_differ_or_missing")
    unheld = {}
    for engine in ENGINES:
        for side in ("base", "candidate"):
            try:
                unheld.setdefault(engine, {})[side] = unheld_settings(report, side, engine)
            except (OSError, KeyError, ValueError, TypeError) as exc:
                findings.append(f"{engine}/{side}: unheld comparison incomplete: {exc}")
    ok = not findings and not any(record["errors"] for pair in records.values() for record in pair.values())
    return emit(report, "browser-comparison", {"qualified": ok, "findings": findings, "blocks": records,
                                               "unheld_settings": unheld}, ok)


if __name__ == "__main__":
    mode, directory, *args = sys.argv[1:]
    report = Path(directory)
    if mode in {"node-red", "node-candidate"}:
        result = check_node(report, mode)
    elif mode == "pytest":
        lane, xml, *paths = args
        result = check_pytest(report, lane, Path(xml), paths)
    elif mode == "browser":
        result = check_browser(report, *args)
    else:
        raise SystemExit(f"Unknown qualification check: {mode}")
    raise SystemExit(result)
