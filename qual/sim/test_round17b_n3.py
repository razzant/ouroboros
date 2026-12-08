"""Round 17b (review/FIX-REPORT-13.md, "Round 17b"): n3's abrupt teardown window, checked three ways.

Usage: python3 -I -B test_round17b_n3.py <qual dir> <QUAL-16 report.json> <review/fix8-evidence/test_n3_poll_r12.py>
Prints OK/BAD per check; exit 1 when any check ends other than expected (about 1.5 min, real time in part C).

A. QUAL-16's saved n3 record (GitHub run 47906862664: the round-15 harness on product e0e360f8) judged again by
   this harness's own code: ``negatives._judge_teardown`` and ``negatives._judge_stops`` inside
   ``coordinator.Run.scenario``, so the status is the coordinator's own. The record is read as data (``json``) only.
   As saved, it holds no reading of the server's process object at the 0.531 s sample: the round-15 stand made
   none. The round-17b rule therefore gives NOT PROVEN, not PASS. An AUGMENTED copy adds the two readings the
   round-17b stand makes: server 3948 read signalled just before that sample's table read, and tunnel 6056 read
   signalled in a read ending by 0.578 s (one 15.6 ms tick after the 0.562 s sample that found it gone). That copy
   gives PASS with ``abrupt.teardown_window``. The augmentation is an assumption about the next run, not a fact
   of QUAL-16.
B. ``_judge_teardown`` alone on that sample's variants: the server alive at the sample; a wildcard or a foreign
   row on port P; tunnel 6056 alive 300 ms after; the server's state or the tunnel's end not observed; the 0.25 s
   limit with the 15.6 ms clock tick on either side.
C. The real ``door_port_held`` and ``_sample_stop`` (sampler thread, real time, coordinator's ``Run.scenario``) on
   round 12's modelled Windows (``test_n3_poll_r12.build``: fake ``psutil``/``_winapi`` reading the model). Only
   the abrupt kill's timeline is replaced: the server is signalled, the door's row vanishes 16 ms later, and the
   tunnels are signalled after a gap, as QUAL-16 recorded. Variants: the server still alive in the gap; a
   0.0.0.0:P row or a foreign 127.0.0.1:P row in it; the tunnels alive 0.45 s; the server's wait failing in it;
   and round 12's nominal stop (no gap). The graceful and held stops run round 12's model unchanged.
"""
import copy
import importlib.util
import json
import pathlib
import sys
import tempfile
import time

QUAL, REPORT, R12 = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
sys.path.insert(0, QUAL)
import coordinator  # noqa: E402  (the harness's own modules)
import negatives  # noqa: E402

RES_WIN = 0.015625  # Python 3.12's time.monotonic() tick on Windows; QUAL-16's sample times are multiples of it
results: list = []


def check(name: str, ok: bool, detail="") -> None:
    results.append(ok)
    print(f"{'OK ' if ok else 'BAD'} {name}: {str(detail)[:400]}", flush=True)


class Ctl:
    """The two sides' control APIs, as far as ``Run.scenario`` reads them for a judged record."""

    def __init__(self, name: str) -> None:
        self.name = name

    def info(self) -> dict:
        return {"calls": 0, "phase": "running", "server_pid": 3948}

    def calls_since(self, n: int) -> dict:
        return {"count": 0, "tools": [], "texts": [], "recent": []}


def scenario_status(folder: pathlib.Path, ev: dict) -> dict:
    """The coordinator's own status for ``_judge_stops`` on ``ev``."""
    run = coordinator.Run(Ctl("windows"), Ctl("linux"), folder)
    run.channel_up = lambda: True

    def judge(into: dict) -> None:
        into.update(copy.deepcopy(ev))
        negatives._judge_stops(run, into)

    run.scenario("n3_door_port_held", judge, needs_link=False)
    return run.report["scenarios"]["n3_door_port_held"]


def rejudge(ev16: dict, server_state, server_read: list, server_seen: dict, holders_seen: dict,
            resolution: float, label: str) -> dict:
    """``ev16`` with its abrupt record judged by the round-17b rule: the samples whose only violation was no row while
    a tunnel lived go to ``_judge_teardown`` with the given readings, the rest stay violations."""
    ev = copy.deepcopy(ev16)
    ab = ev["abrupt"]
    port = ab["door_port"]
    assert ab["violation_count"] == len(ab["violations"]), "the saved record cut its violations: not judged again"
    prefix = f"no 127.0.0.1:{port} row while tunnel ssh.exe "
    cands = [v for v in ab["violations"] if v.get("t") is not None and v["why"].startswith(prefix)
             and ";" not in v["why"]]
    rest = [v for v in ab["violations"] if v not in cands]
    candidates = [{"t": v["t"], "rows": v["rows"], "holders_alive": v["holders_alive"], "server": server_state,
                   "server_read": server_read} for v in cands]
    failed, tolerated, unproven = negatives._judge_teardown(candidates, server_seen, holders_seen, door_port=port,
                                                            server_pid=ab["server_pid"], resolution=resolution)
    ab["violations"] = rest + failed
    ab["violation_count"] = len(ab["violations"])
    ab["teardown_window"] = {"limit_s": negatives.TEARDOWN_LIMIT_S, "clock_resolution_s": resolution,
                             "tolerated": tolerated, "unproven": unproven, "outside": len(failed),
                             "server": server_seen, "holders": {str(k): v for k, v in holders_seen.items()},
                             "source": label}
    return ev


def part_a(tmp: pathlib.Path) -> dict:
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    rec16 = rep["scenarios"]["n3_door_port_held"]
    ev16 = rec16["evidence"]
    ab = ev16["abrupt"]
    check("A0 QUAL-16 n3 as recorded: FAIL, abrupt only, one violation at 0.531 s",
          rec16["status"] == "FAIL" and ab["violation_count"] == 1 and ab["violations"][0]["t"] == 0.531
          and ev16["graceful"]["violation_count"] == 0 and ev16["held"]["violation_count"] == 0,
          {"status": rec16["status"], "abrupt": ab["violations"], "marks": ab["marks"]})
    got = scenario_status(tmp / "a1", ev16)
    check("A1 the saved record, the round-16 judge's rules (no teardown window): FAIL as in QUAL-16",
          got["status"] == "FAIL" and "abrupt: 1 violation" in got.get("reason", ""), got.get("reason", "")[:200])
    t = ab["violations"][0]["t"]
    raw = rejudge(ev16, None, [], {"last_alive_at": None, "exit_seen_at": None},
                  {6056: {"last_alive_at": t, "exit_seen_at": ab["marks"]["holders_gone_at"]}}, RES_WIN,
                  "QUAL-16 as saved: no server reading per sample")
    got = scenario_status(tmp / "a2", raw)
    check("A2 the saved record under the round-17b rule: NOT-PROVEN (no reading of server 3948 at 0.531 s)",
          got["status"] == "NOT-PROVEN" and "(i)" in got.get("reason", "")
          and not raw["abrupt"]["teardown_window"]["tolerated"], got.get("reason", "")[:300])
    aug = rejudge(ev16, "exited", [0.515, 0.531], {"last_alive_at": 0.515, "exit_seen_at": 0.531},
                  {6056: {"last_alive_at": t, "exit_seen_at": 0.578}}, RES_WIN,
                  "AUGMENTED: QUAL-16 plus the readings a round-17b stand makes (assumed, not recorded)")
    got = scenario_status(tmp / "a3", aug)
    tw = (got.get("evidence") or {}).get("abrupt", {}).get("teardown_window") or {}
    check("A3 the augmented record: PASS, the 0.531 s sample in abrupt.teardown_window with its timings",
          got["status"] == "PASS" and len(tw.get("tolerated") or []) == 1 and not tw.get("unproven")
          and tw["tolerated"][0]["holders_signalled_after_s"] == {6056: 0.047},
          {"status": got["status"], "reason": got.get("reason", "")[:200], "tolerated": tw.get("tolerated")})
    return {"t": t, "aug": aug}


def part_b(t: float) -> None:
    base = {"t": t, "rows": [], "holders_alive": [6056], "server": "exited", "server_read": [0.515, 0.531]}
    server = {"last_alive_at": 0.515, "exit_seen_at": 0.531}

    def judge(cand=None, holder=None, res=RES_WIN):
        cand = {**base, **(cand or {})}
        holder = {"last_alive_at": t, "exit_seen_at": 0.578, **(holder or {})}
        f, ok, un = negatives._judge_teardown([cand], server, {6056: holder}, door_port=52293, server_pid=3948,
                                              resolution=res)
        return ("FAIL" if f else "NOT-PROVEN" if un else "TOLERATED"), (f or un or ok)[0]

    for name, kw, want, needle in (
            ("B0 the augmented sample", {}, "TOLERATED", ""),
            ("B1 server alive at the sample", {"cand": {"server": "alive"}}, "FAIL", "(i)"),
            ("B2 a 0.0.0.0:P row of another PID", {"cand": {"rows": [["0.0.0.0", 4242]]}}, "FAIL", "(ii)"),
            ("B3 a foreign [::]:P row", {"cand": {"rows": [["::", 4343]]}}, "FAIL", "(ii)"),
            ("B4 tunnel 6056 alive 300 ms after the sample", {"holder": {"last_alive_at": t + 0.30,
                                                                         "exit_seen_at": t + 0.32}}, "FAIL", "(iii)"),
            ("B5 server state missing at the sample", {"cand": {"server": None}}, "NOT-PROVEN", "(i)"),
            ("B6 server state unknown (its wait failed)", {"cand": {"server": "unknown"}}, "NOT-PROVEN", "(i)"),
            ("B7 tunnel end straddles the limit (alive +0.20 s, signalled +0.27 s)",
             {"holder": {"last_alive_at": t + 0.20, "exit_seen_at": t + 0.27}}, "NOT-PROVEN", "(iii)"),
            ("B8 tunnel end never observed (alive +0.10 s, then no reading)",
             {"holder": {"last_alive_at": t + 0.10, "exit_seen_at": None}}, "NOT-PROVEN", "(iii)"),
            ("B9 signalled at +0.25 s minus one tick: within the limit", {"holder": {
                "exit_seen_at": t + 0.25 - RES_WIN}}, "TOLERATED", ""),
            ("B10 signalled at +0.25 s exactly: the tick makes it unproven", {"holder": {
                "exit_seen_at": t + 0.25}}, "NOT-PROVEN", "(iii)"),
            ("B11 alive at +0.25 s plus two ticks: proven past the limit", {"holder": {
                "last_alive_at": t + 0.25 + 2 * RES_WIN, "exit_seen_at": t + 0.30}}, "FAIL", "(iii)"),
            ("B12 the sample's table read missing", {"cand": {"rows": None}}, "NOT-PROVEN", "(ii)")):
        got, entry = judge(**kw)
        why = entry.get("why", "")
        check(f"{name}: {want}", got == want and needle in why, {"got": got, "why": why})


def part_c() -> None:
    spec = importlib.util.spec_from_file_location("n3_poll_r12", R12)
    r12 = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, [str(R12), QUAL]  # it reads sys.argv[1] to find the harness (already imported here)
    try:
        spec.loader.exec_module(r12)
    finally:
        sys.argv = argv

    class World(r12.World):
        def __init__(self, case: str, folder: pathlib.Path) -> None:
            super().__init__(case, folder)
            self.row_gone, self.extra_rows, self.server_wait_fails = False, [], False

        def door_row(self) -> bool:
            return (self.server_alive or self.tunnels_alive) and not self.row_gone

        def table(self, kind: str = "tcp") -> list:
            rows = super().table(kind)
            with self.lock:
                extra = list(self.extra_rows)
            return rows + [r12.Conn(-1, 2, 1, r12.Addr(ip, r12.PORT), (), "LISTEN", pid) for ip, pid in extra]

    def timeline(world, variant: str) -> None:
        lock = world.lock

        def tunnels_end() -> None:
            with lock:
                world.tunnels_alive, world.queued, world.extra_rows = False, [], []

        if variant == "server_alive":  # the row vanishes while the server still runs
            with lock:
                world.row_gone = True
            time.sleep(0.12)
            with lock:
                world.server_alive = False
            tunnels_end()
            return
        with lock:
            world.server_alive = False
            world.server_wait_fails = variant == "server_unknown"
        time.sleep(0.016)
        with lock:
            world.row_gone = True
            if variant == "wildcard":
                world.extra_rows = [("0.0.0.0", 5151)]
            if variant == "foreign_exact":
                world.extra_rows = [("127.0.0.1", r12.FOREIGN)]
        time.sleep(0.45 if variant == "slow_holder" else 0.12)
        tunnels_end()

    def run_case(case: str, variant: str) -> dict:
        with tempfile.TemporaryDirectory(prefix=f"n3-r17b-{case}-") as tmp:
            world = World(case, pathlib.Path(tmp))
            run = r12.build(world)
            winapi = sys.modules["_winapi"]
            wait0 = winapi.WaitForSingleObject

            def wait(handle, ms):
                if world.server_wait_fails and handle[1] == world.pids()[0]:
                    raise OSError(6, "[sim] WaitForSingleObject failed for the server")
                return wait0(handle, ms)

            winapi.WaitForSingleObject = wait
            stop0, start0 = run.win.stop, run.win.start

            def stop() -> dict:
                if world.held or variant == "nominal":
                    return stop0()
                timeline(world, variant)
                return {"killed": True}

            def start() -> dict:
                got = start0()
                with world.lock:
                    world.row_gone, world.extra_rows, world.server_wait_fails = False, [], False
                return got

            run.win.stop, run.win.start = stop, start
            run.scenario("n3_door_port_held", run.n3_door_port_held, needs_link=False)
            return run.report["scenarios"]["n3_door_port_held"]

    for case, variant, want, test in (
            ("C0", "qual16", "PASS", lambda tw, rec: len(tw.get("tolerated") or []) >= 2 and not tw.get("unproven")
             and tw.get("outside") == 0 and all(x["server"] == "exited" and x["rows"] == [] for x in tw["tolerated"])
             and all(0 <= v <= 0.25 for x in tw["tolerated"] for v in x["holders_signalled_after_s"].values())
             and "error" in (tw.get("job") or {})
             and not any("teardown_window" in (rec["evidence"].get(k) or {}) for k in ("graceful", "held"))),
            ("C1", "server_alive", "FAIL", lambda tw, rec: "(i) the server" in rec.get("reason", "")),
            ("C2", "wildcard", "FAIL", lambda tw, rec: "(ii) port" in rec.get("reason", "")),
            ("C3", "foreign_exact", "FAIL", lambda tw, rec: "not exactly one of the server's" in rec.get("reason", "")),
            ("C4", "slow_holder", "FAIL", lambda tw, rec: "(iii) tunnel ssh.exe" in rec.get("reason", "")),
            ("C5", "server_unknown", "NOT-PROVEN", lambda tw, rec: "(i) the server" in rec.get("reason", "")
             and not tw.get("outside")),
            ("C6", "nominal", "PASS", lambda tw, rec: tw.get("tolerated") == [] and tw.get("unproven") == [])):
        rec = run_case(case, variant)
        tw = (rec.get("evidence") or {}).get("abrupt", {}).get("teardown_window") or {}
        ok = rec["status"] == want and test(tw, rec)
        check(f"{case} {variant}: {want}", ok, {"status": rec["status"], "reason": rec.get("reason", "")[:240],
                                                 "tolerated": len(tw.get("tolerated") or []),
                                                 "unproven": len(tw.get("unproven") or []),
                                                 "outside": tw.get("outside"), "job": tw.get("job")})


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="n3-r17b-a-") as folder:
        got = part_a(pathlib.Path(folder))
    part_b(got["t"])
    part_c()
    print(f"{sum(results)} of {len(results)} checks as expected", flush=True)
    sys.exit(0 if all(results) else 1)
