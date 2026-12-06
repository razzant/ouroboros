"""QA witness, not a product test: where ``test_a_frozen_older_page_steps_over_rows_imported_after_it_froze``
(read from tests/test_qa_frozen_page_probe_subject.py: the earlier candidate's exact bytes, its seeding body without the
later synchronous checks; the product file keeps those checks) spends its time, its later writes flushed (FULL) against the
candidate's scoped
``synchronous = OFF``, on one SQLite.

A flow calls the candidate test function itself: its 1,000 + 2,000 rows, real appends, order, times, asserts and
bound of 16 stay as they are, observed only from outside the calls it already makes (phase clocks, every COMMIT,
open and close, the statements by text, its four pages and costs). A FULL flow swaps the candidate's ``_unflushed``
scope for a null one (the base test plus the candidate's final row check); an OFF flow keeps it. Flows run A B B A
on the store's native journal, then again with PERSIST forced at create where native is WAL (setup-python 3.10 on
Windows CI is PERSIST natively, so there that half records ``same_as_native`` and runs nothing). The controls check
the scope's restore of FULL (also when a write raises), its exact closes and that its neighbours keep their handles
and FULL, with four deliberately broken scopes that must each fail in their own way. The last test compares the
flows' pages, costs, rows, opens, closes and write statements and writes the summary; it asserts no time.

Evidence: $OUROBOROS_TEST_EVIDENCE_ROOT (else a pytest temp dir): frozen-page-phases.jsonl (one line per event,
written as it happens), frozen-page-phases-summary.json, flows/<flow>/ (phases.json and the test's own JSON).
"""
from __future__ import annotations

import contextlib
import gc
import hashlib
import inspect
import json
import os
import platform
import re
import sqlite3
import sys
import time
from datetime import timedelta
from pathlib import Path

import pytest

from ouroboros import dialogue_store as ds
from ouroboros import store, store_timing
from tests import test_qa_frozen_page_probe_subject as target

NAME = "test_a_frozen_older_page_steps_over_rows_imported_after_it_froze"
FRAGMENTS = ("_bulk_room(root, 1_000)", "later = 2_000", "for n in range(later):", 'ds.append(root, "chat", {',
             "assert slopes[name] <= 16", "with _unflushed(monkeypatch, ds.path(root)):")
SLOTS = ("A1-full", "B1-off", "B2-off", "A2-full")
FLOWS = [(journal, slot) for journal in ("native", "persist") for slot in SLOTS]
PHASES = ("setup", "cutover", "first_reads", "metered_before", "writes", "metered_after", "tail")
PROGRESS_EVERY = 250
LATER = 2_000
DIALOG = ds.STORE_REL.as_posix()
OFF_PRAGMA = "PRAGMA synchronous = OFF"
RESULTS: dict = {}
_LITERAL = re.compile(r"'(?:[^']|'')*'|\b\d+(?:\.\d+)?\b")


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    chosen = os.environ.get("OUROBOROS_TEST_EVIDENCE_ROOT")
    path = Path(chosen) if chosen else tmp_path_factory.mktemp("qa-frozen-page")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _emit(evidence, record):
    with (evidence / "frozen-page-phases.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _spread(values):
    if not values:
        return {"n": 0}
    ordered = sorted(values)

    def at(q):
        return round(ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))], 6)
    return {"n": len(ordered), "sum": round(sum(ordered), 6), "min": round(ordered[0], 6), "p50": at(0.5),
            "p90": at(0.9), "p99": at(0.99), "max": round(ordered[-1], 6)}


def _rel(base, key):
    try:
        return Path(key).relative_to(base).as_posix()
    except ValueError:
        return "outside:" + Path(key).name


def _pool(base):
    """The handles every thread's pool holds now, relative to ``base``."""
    with store._CONNECTION_GUARD:
        keys = [name for pool in list(store._CONNECTION_POOLS) for name, entry in pool.entries.items()
                if entry.conn is not None]
    return sorted(_rel(base, key) for key in keys)


def _platform():
    return {"python": platform.python_version(), "sqlite": sqlite3.sqlite_version, "platform": sys.platform,
            "system": platform.platform(), "machine": platform.machine(), "cpus": os.cpu_count(),
            "store_module": store.__file__, "target_module": target.__file__}


class _Observer:
    """What one flow did, by phase: switches, opens, closes, reads, commits, appends and statements."""

    def __init__(self, base, evidence, flow):
        self.base, self.evidence, self.flow = base, evidence, flow
        self.phase, self.switches, self.meter = "", [], None
        self.opens, self.closes, self.reads, self.metered, self.pages = [], [], [], [], []
        self.commits, self.appends, self.synchronous, self.statements, self.seen = {}, [], {}, {}, {}
        self.t0 = time.perf_counter()

    def switch(self, phase):
        if phase == self.phase:
            return
        wall, cpu = time.perf_counter(), time.process_time()
        self.switches.append({"phase": phase, "wall": wall, "cpu": cpu, "meter": store_timing.snapshot(self.meter)})
        self.phase = phase
        _emit(self.evidence, {"kind": "switch", "flow": self.flow, "phase": phase, "at": round(wall - self.t0, 6)})

    def trace(self, sql):
        bucket = self.statements.setdefault(self.phase, {})
        key = " ".join(_LITERAL.sub("?", sql).split())[:160]
        bucket[key] = bucket.get(key, 0) + 1

    def progress(self):
        began = next(mark["wall"] for mark in self.switches if mark["phase"] == "writes")
        recent = self.appends[-PROGRESS_EVERY:]
        _emit(self.evidence, {"kind": "progress", "flow": self.flow, "appends": len(self.appends),
                              "since_writes": round(time.perf_counter() - began, 6),
                              "commits_sum": round(sum(self.commits.get("writes:dialog", [])), 6),
                              "last_block": _spread(recent)})


def _observe(monkeypatch, obs):
    """Observers around the calls the target already makes; none adds a statement to a metered read."""
    real_connect, real_commit, real_close = store.connect, store.commit, store.close_connections
    real_append, real_read, real_metered, real_bulk = ds.append, target._read, target._metered, target._bulk_room

    def connect(path, *args, **kwargs):
        conn = real_connect(path, *args, **kwargs)
        obs.opens.append({"phase": obs.phase, "path": _rel(obs.base, os.path.abspath(path)),
                          "create": bool(kwargs.get("create")), "shared": bool(kwargs.get("shared"))})
        conn.set_trace_callback(obs.trace)  # _metered replaces it with its own on the connections it opens
        return conn

    def commit(conn):
        kind = getattr(conn, "_store_kind", "other")
        if obs.phase == "writes" and id(conn) not in obs.seen:  # once per write connection, inside its transaction
            obs.seen[id(conn)] = conn
            obs.synchronous.setdefault(kind, []).append(conn.execute("PRAGMA synchronous").fetchone()[0])
        began = time.perf_counter()
        try:
            real_commit(conn)
        finally:
            obs.commits.setdefault(f"{obs.phase}:{kind}", []).append(time.perf_counter() - began)

    def close_connections(path=None):
        before = set(_pool(obs.base))
        began = time.perf_counter()
        try:
            real_close(path)
        finally:
            obs.closes.append({"phase": obs.phase, "wall": time.perf_counter() - began,
                               "path": None if path is None else _rel(obs.base, os.path.abspath(path)),
                               "closed": sorted(before - set(_pool(obs.base)))})

    def append(root, stream, row, **kwargs):
        began = time.perf_counter()
        try:
            return real_append(root, stream, row, **kwargs)
        finally:
            obs.appends.append(time.perf_counter() - began)
            if len(obs.appends) % PROGRESS_EVERY == 0:
                obs.progress()

    def read(root, quota, cursor=None, around=None):
        began = time.perf_counter()
        result = real_read(root, quota, cursor, around)
        obs.reads.append({"phase": obs.phase, "wall": time.perf_counter() - began})
        return result

    def metered(patcher, measured):
        index = len(obs.metered)
        obs.switch("metered_before" if index < 2 else "metered_after")
        began, cpu = time.perf_counter(), time.process_time()
        counts, result = real_metered(patcher, measured)
        obs.metered.append({"index": index, "wall": time.perf_counter() - began, "cpu": time.process_time() - cpu,
                            "counts": dict(counts)})
        obs.pages.append(result)
        obs.switch({1: "writes", 3: "tail"}.get(index, obs.phase))
        return counts, result

    def bulk_room(*args, **kwargs):
        obs.switch("cutover")
        try:
            return real_bulk(*args, **kwargs)
        finally:
            obs.switch("first_reads")

    for owner, name, value in ((store, "connect", connect), (store, "commit", commit),
                               (store, "close_connections", close_connections), (ds, "append", append),
                               (target, "_read", read), (target, "_metered", metered), (target, "_bulk_room", bulk_room)):
        monkeypatch.setattr(owner, name, value)


def _store_facts(root):
    path = ds.path(root)
    facts = {"tier": ds._tier(root), "filesystem": store._filesystem_type(path),
             "files": {name: os.path.getsize(path.parent / name) for name in sorted(os.listdir(path.parent))
                       if name.startswith(path.name)}}
    with ds.transaction(root, write=False) as conn:
        for pragma in ("journal_mode", "synchronous", "fullfsync", "checkpoint_fullfsync", "page_size", "page_count",
                       "freelist_count", "wal_autocheckpoint", "journal_size_limit"):
            facts[pragma] = conn.execute(f"PRAGMA {pragma}").fetchone()[0]
    return facts


def _later_rows(root):
    return [(entry.row["client_message_id"], entry.row["ts"], entry.row["text"]) for entry in ds.iter_rows(root, "chat")
            if entry.row.get("text", "").startswith("later ")]


def _phase_table(obs):
    marks = obs.switches
    table = {}
    for this, following in zip(marks, marks[1:]):
        meter = {key: round(value - this["meter"].get(key, 0), 6) for key, value in following["meter"].items()
                 if isinstance(value, (int, float)) and not key.endswith("max_sec")}
        phase = this["phase"]
        closes = [close for close in obs.closes if close["phase"] == phase]
        commits = {key.split(":", 1)[1]: _spread(values) for key, values in obs.commits.items()
                   if key.split(":", 1)[0] == phase}
        statements = obs.statements.get(phase, {})
        table[phase] = {
            "wall": round(following["wall"] - this["wall"], 6), "cpu": round(following["cpu"] - this["cpu"], 6),
            "store_timing": {key: value for key, value in meter.items() if value},
            "closes": {"calls": len(closes), "closed": sum(len(close["closed"]) for close in closes),
                       "wall": round(sum(close["wall"] for close in closes), 6)},
            "reads": {"calls": sum(read["phase"] == phase for read in obs.reads),
                      "wall": round(sum(read["wall"] for read in obs.reads if read["phase"] == phase), 6)},
            "opens": sum(opened["phase"] == phase for opened in obs.opens), "commits": commits,
            "statements_traced": sum(statements.values())}
    return table


@pytest.mark.parametrize(("journal", "slot"), FLOWS, ids=[f"{journal}-{slot}" for journal, slot in FLOWS])
def test_flow(journal, slot, tmp_path, monkeypatch, evidence):
    flow, off = f"{journal}-{slot}", slot.endswith("off")
    source = inspect.getsource(getattr(target, NAME))
    scope = getattr(target, "_unflushed", None)
    probe = tmp_path / "probe.sqlite"
    probe.touch()
    native = store._journal_mode(probe, store.TIER_ENFORCED)
    header = {"flow": flow, "journal": journal, "slot": slot, "off": off, "native_journal": native,
              "target_sha256": _sha(source), "scope_sha256": _sha(inspect.getsource(scope)) if scope else None,
              "missing_fragments": [fragment for fragment in FRAGMENTS if fragment not in source], **_platform()}
    _emit(evidence, {"kind": "flow_start", **header})
    if journal == "persist" and native == "PERSIST":
        RESULTS[flow] = {**header, "same_as_native": True}
        _emit(evidence, {"kind": "flow_end", "flow": flow, "same_as_native": True})
        return
    if scope is None or header["missing_fragments"]:
        pytest.fail(f"not the candidate test: scope present={scope is not None}, missing {header['missing_fragments']}")
    if journal == "persist":
        monkeypatch.setattr(store, "_journal_mode", lambda _path, _tier: "PERSIST")
    if not off:
        monkeypatch.setattr(target, "_unflushed", lambda _patcher, _path: contextlib.nullcontext())
    flow_dir = evidence / "flows" / flow
    flow_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("OUROBOROS_TEST_EVIDENCE_ROOT", str(flow_dir))
    store.close_connections()
    gc.collect()
    obs = _Observer(tmp_path, evidence, flow)
    _observe(monkeypatch, obs)
    with store_timing.metered() as meter:
        obs.meter = meter
        obs.switch("setup")
        try:
            getattr(target, NAME)(tmp_path, monkeypatch)
        finally:
            obs.switch("end")
            _emit(evidence, {"kind": "flow_phases", "flow": flow, "phases": _phase_table(obs),
                             "appends": _spread(obs.appends)})
    root = tmp_path / "data"
    page = obs.pages[0]
    lowest, highest = (int(page["messages"][index]["text"].split()[1]) for index in (0, -1))
    expected = [(f"later-{n}", (target.OLD + timedelta(minutes=lowest + n % (highest - lowest), seconds=30)).isoformat(),
                 f"later {n}") for n in range(LATER)]
    chat = list(ds.iter_rows(root, "chat"))
    digest = hashlib.sha256()
    for entry in chat:
        digest.update(f"{entry.seq}\t{ds.encode(entry.row)}\n".encode("utf-8"))
    measured = json.loads((flow_dir / "frozen-page-after-later-imports.json").read_text(encoding="utf-8"))
    result = {
        **header, "same_as_native": False, "phases": _phase_table(obs), "appends": _spread(obs.appends),
        "write_commits": _spread(obs.commits.get("writes:dialog", [])), "writes_synchronous": obs.synchronous,
        "write_statements": obs.statements.get("writes", {}), "store": _store_facts(root),
        "opens": [(opened["phase"], opened["path"], opened["create"], opened["shared"]) for opened in obs.opens],
        "closes": [(close["phase"], close["path"], close["closed"]) for close in obs.closes],
        "pages_sha256": [_sha(json.dumps(each, sort_keys=True)) for each in obs.pages],
        "costs": [entry["counts"] for entry in obs.metered], "slopes": measured["slopes_steps_per_later_row"],
        "later_rows_exact": _later_rows(root) == expected, "chat_rows": len(chat), "rows_sha256": digest.hexdigest()}
    store.close_connections()
    (flow_dir / "phases.json").write_text(json.dumps(result, indent=2, sort_keys=True, default=str), encoding="utf-8")
    RESULTS[flow] = result
    _emit(evidence, {"kind": "flow_end", "flow": flow, "wall": {phase: result["phases"][phase]["wall"]
                                                                for phase in PHASES if phase in result["phases"]},
                     "later_rows_exact": result["later_rows_exact"], "chat_rows": result["chat_rows"],
                     "writes_synchronous": obs.synchronous, "store": result["store"]})
    assert result["later_rows_exact"] and result["chat_rows"] == 1_000 + LATER


# ---- the scope's own controls, on small stores --------------------------------------------------------------------

def _later(n):
    return {"ts": (target.OLD + timedelta(minutes=n, seconds=30)).isoformat(), "direction": "in",
            "chat_id": target.BULK_CHAT, "type": "place_arrival", "text": f"later {n}", "source": "presence:chat",
            "client_message_id": f"later-{n}", "task_id": f"turn-later-{n}", "place_id": "place",
            "sender_session_id": "person", "historical_import": {
                "version": 1, "authorship": "participant", "received_at": "2026-10-26T10:00:00+00:00"}}


class _Interrupted(RuntimeError):
    pass


def _broken(variant):
    """The candidate's scope with one deliberate defect, so each control is shown able to fail."""
    @contextlib.contextmanager
    def scope(monkeypatch, path):
        real, wanted = store.connect, os.path.abspath(path)

        def connect(opened, *args, **kwargs):
            conn = real(opened, *args, **kwargs)
            if variant == "unscoped-off" or os.path.abspath(opened) == wanted:
                conn.execute(OFF_PRAGMA)
            return conn

        def close():
            store.close_connections() if variant == "close-all" else store.close_connections(path)
        if variant != "no-entry-close":
            close()
        with monkeypatch.context() as patch:
            patch.setattr(store, "connect", connect)
            try:
                yield
            finally:
                if variant != "no-exit-close":
                    close()
    return scope


def _control(base, monkeypatch, scope, interrupt):
    """``data`` is the scope's store, holding a cached handle at entry; ``warm`` a neighbour with a cached handle,
    ``cold`` one first opened inside. With ``interrupt`` the third write on ``data`` fails at its COMMIT."""
    roots = {name: base / name for name in ("data", "warm", "cold")}
    for each in roots.values():
        target._bulk_room(each, 60)
    store.close_connections()
    with ds.transaction(roots["warm"], write=False) as conn:
        warm = conn
    with ds.transaction(roots["data"], write=False) as conn:
        cached = conn
    facts, closes, armed = {}, [], []
    real_close, real_commit = store.close_connections, store.commit

    def close(path=None):
        before = set(_pool(base))
        real_close(path)
        closes.append(sorted(before - set(_pool(base))))

    def commit(conn):
        if armed:
            armed.clear()
            raise _Interrupted("a write failed inside the scope")
        real_commit(conn)

    def synchronous(name, handle=None):
        with ds.transaction(roots[name], write=False) as conn:
            return conn.execute("PRAGMA synchronous").fetchone()[0], conn is handle

    with monkeypatch.context() as patch:
        patch.setattr(store, "close_connections", close)
        patch.setattr(store, "commit", commit)
        try:
            with scope(monkeypatch, ds.path(roots["data"])):
                ds.append(roots["warm"], "chat", _later(10))
                facts["inside_warm"], facts["inside_warm_same_handle"] = synchronous("warm", warm)
                ds.append(roots["cold"], "chat", _later(20))
                facts["inside_cold"] = synchronous("cold")[0]
                for n in range(2):
                    ds.append(roots["data"], "chat", _later(n))
                facts["inside_root"], facts["inside_root_same_handle"] = synchronous("data", cached)
                if interrupt:
                    armed.append(True)
                ds.append(roots["data"], "chat", _later(2))
        except _Interrupted:
            facts["raised"] = True
    facts["after_root"] = synchronous("data")[0]
    facts["after_warm"], facts["after_warm_same_handle"] = synchronous("warm", warm)
    facts["after_cold"] = synchronous("cold")[0]
    facts["closes"] = closes
    facts["rows"] = {name: [row[0] for row in _later_rows(each)] for name, each in roots.items()}
    store.close_connections()
    return facts


GOOD = {"inside_warm": 2, "inside_warm_same_handle": True, "inside_cold": 2, "inside_root": 0,
        "inside_root_same_handle": False, "after_root": 2, "after_warm": 2, "after_warm_same_handle": True,
        "after_cold": 2, "closes": [[f"data/{DIALOG}"], [f"data/{DIALOG}"]],
        "rows": {"data": ["later-0", "later-1", "later-2"], "warm": ["later-10"], "cold": ["later-20"]}}
GOOD_INTERRUPTED = {**GOOD, "raised": True, "rows": {**GOOD["rows"], "data": ["later-0", "later-1"]}}
EXPECTED_DIFF = {"candidate": [], "no-exit-close": ["after_root", "closes"],
                 "close-all": ["after_warm_same_handle", "closes", "inside_warm_same_handle"],
                 "no-entry-close": ["closes", "inside_root", "inside_root_same_handle"],
                 "unscoped-off": ["after_cold", "inside_cold"]}


@pytest.mark.parametrize("interrupt", [False, True], ids=["returns", "a-write-raises"])
@pytest.mark.parametrize("variant", list(EXPECTED_DIFF))
def test_scope_controls(variant, interrupt, tmp_path, monkeypatch, evidence):
    if variant == "candidate":
        scope = getattr(target, "_unflushed", None) or pytest.fail("the candidate's _unflushed scope is absent")
    else:
        scope = _broken(variant)
    facts = _control(tmp_path, monkeypatch, scope, interrupt)
    good = GOOD_INTERRUPTED if interrupt else GOOD
    differs = sorted(key for key in good if facts.get(key) != good[key])
    _emit(evidence, {"kind": "control", "variant": variant, "interrupt": interrupt, "facts": facts,
                     "differs_in": differs})
    assert differs == EXPECTED_DIFF[variant], (variant, interrupt, facts)


# ---- the flows agree; the summary --------------------------------------------------------------------------------

def _agreement(results):
    """``(problems, summary)`` of the flows' records (``RESULTS`` here, or their saved ``phases.json`` read back).

    One journal's flows agree on everything the test compares (pages, costs, slopes), the stored rows, the write
    statements apart from the scope's one OFF pragma, the synchronous level a write ran at, the opens of the writes
    and of the reads after them, the scope's two closes (the first closes nothing, the second the write handle) and
    the set of handles closed over the flow. Journals agree on pages and rows; their reads may cost differently."""
    results = json.loads(json.dumps(results, default=str))  # tuples as lists, as phases.json holds them
    ran = {flow: result for flow, result in results.items() if not result["same_as_native"]}
    problems = [] if len(ran) in (4, 8) else [f"flows run: {sorted(ran)}"]
    store_file = f"data/{DIALOG}"
    groups = {}
    for flow, result in ran.items():
        groups.setdefault(result["journal"], {})[flow] = result
    agree = {}
    for journal, group in groups.items():
        first = next(iter(group.values()))
        without_off = {key: value for key, value in first["write_statements"].items() if key != OFF_PRAGMA}
        reads_after = [opened for opened in first["opens"] if opened[0] == "metered_after"]
        closed_first = sorted(handle for close in first["closes"] for handle in close[2])
        for flow, result in group.items():
            def check(fact, seen, wanted):
                if seen != wanted:
                    problems.append(f"{flow} {fact}: {seen!r} != {wanted!r}")
            check("pages, costs, slopes", [result["pages_sha256"], result["costs"], result["slopes"]],
                  [first["pages_sha256"], first["costs"], first["slopes"]])
            check("rows", [result["rows_sha256"], result["later_rows_exact"], result["chat_rows"]],
                  [first["rows_sha256"], True, 1_000 + LATER])
            statements = result["write_statements"]
            check("OFF pragmas in the writes", statements.get(OFF_PRAGMA, 0), int(result["off"]))
            check("write statements", {key: value for key, value in statements.items() if key != OFF_PRAGMA},
                  without_off)
            check("synchronous of the writes", result["writes_synchronous"], {"dialog": [0 if result["off"] else 2]})
            check("opens of the writes", [opened for opened in result["opens"] if opened[0] == "writes"],
                  [["writes", store_file, False, True]])
            check("opens of the reads after", [opened for opened in result["opens"] if opened[0] == "metered_after"],
                  reads_after)
            check("closes of the writes", [close for close in result["closes"] if close[0] == "writes"],
                  [["writes", store_file, []], ["writes", store_file, [store_file]]] if result["off"] else [])
            check("handles closed over the flow", sorted(handle for close in result["closes"] for handle in close[2]),
                  closed_first)
        agree[journal] = {"pages_sha256": first["pages_sha256"], "costs": first["costs"], "slopes": first["slopes"],
                          "rows_sha256": first["rows_sha256"], "write_statements_without_off": without_off,
                          "closed_handles": closed_first}
    reference = next(iter(agree.values()), {})
    for journal, facts in agree.items():
        if [facts["pages_sha256"], facts["rows_sha256"]] != [reference["pages_sha256"], reference["rows_sha256"]]:
            problems.append(f"{journal}: pages or rows differ from the other journal")
    arms = {}
    for result in ran.values():
        phases = result["phases"]
        arms.setdefault(result["journal"], {}).setdefault("off" if result["off"] else "full", []).append({
            "slot": result["slot"], **{phase: phases[phase]["wall"] for phase in PHASES},
            "total": round(sum(phases[phase]["wall"] for phase in PHASES), 6), "appends_sum": result["appends"]["sum"],
            "write_commits_sum": result["write_commits"]["sum"], "write_commit_p50": result["write_commits"]["p50"],
            "write_commit_p99": result["write_commits"]["p99"], "write_commit_max": result["write_commits"]["max"],
            "scope_closes_wall": phases["writes"]["closes"]["wall"],
            "metered_closes_wall": round(phases["metered_before"]["closes"]["wall"]
                                         + phases["metered_after"]["closes"]["wall"], 6)})

    def mean(rows, key):
        return round(sum(row[key] for row in rows) / len(rows), 6)
    comparison = {}
    for journal, by_arm in arms.items():
        full, off = by_arm.get("full", []), by_arm.get("off", [])
        if not (full and off):
            problems.append(f"{journal}: an arm is missing")
            continue
        comparison[journal] = {
            "writes_mean": {"full": mean(full, "writes"), "off": mean(off, "writes")},
            "total_mean": {"full": mean(full, "total"), "off": mean(off, "total")},
            "write_commits_sum_mean": {"full": mean(full, "write_commits_sum"), "off": mean(off, "write_commits_sum")},
            "writes_share_of_total_full": round(mean(full, "writes") / mean(full, "total"), 4),
            "commit_share_of_writes": {"full": round(mean(full, "write_commits_sum") / mean(full, "writes"), 4),
                                       "off": round(mean(off, "write_commits_sum") / mean(off, "writes"), 4)},
            "writes_full_over_off": round(mean(full, "writes") / mean(off, "writes"), 3),
            "other_phases_mean": {arm: {phase: mean(rows, phase) for phase in PHASES if phase != "writes"}
                                  for arm, rows in (("full", full), ("off", off))}}
    first = next(iter(ran.values()), {})
    summary = {"synthetic": True, "platform": {key: first.get(key) for key in (
                   "python", "sqlite", "platform", "system", "machine", "cpus", "native_journal")},
               "target_sha256": first.get("target_sha256"), "scope_sha256": first.get("scope_sha256"),
               "flows_run": sorted(ran), "same_as_native": sorted(flow for flow in results if flow not in ran),
               "store": {flow: result["store"] for flow, result in ran.items()}, "agree": agree, "arms": arms,
               "comparison": comparison, "problems": problems}
    return problems, summary


def test_flows_agree(evidence):
    problems, summary = _agreement(RESULTS)
    (evidence / "frozen-page-phases-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True),
                                                              encoding="utf-8")
    _emit(evidence, {"kind": "summary", "comparison": summary["comparison"], "problems": problems})
    assert not problems, problems
