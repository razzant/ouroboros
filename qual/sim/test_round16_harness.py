"""Round 16 (FIX-BRIEF-13, QUAL-15 s6/s8): failing-first simulations of the qualification harness, items H1-H7.

Usage: python3 -I -B test_round16_harness.py <qual dir> <before qual dir> <impl checkout> <scratch dir>

<before qual dir> is the round-15 harness (the copy QUAL-15 ran, FIX-REPORT-11's SHA-256, checked first). <impl
checkout> is the product tree under test (impl/ouroboros); from it this test imports the pure modules the product
uses to build a local route's first user message (``ouroboros.llm_messages``, ``ouroboros.peer_letters``,
``ouroboros.live_works``) and executes, in a namespace of their own, the row reader of the checkout's E2E stand
(``tests/system_e2e/harness.py``: ``turn_texts`` and the functions it calls, by name from its source; the module itself
imports pytest, which this test does not need). No network, no product server, no test suite. Exit 1 when any check
ends other than expected.

The QUAL-15 raw records are read from <qual dir>/run-15/art (report.json, the s6 and s8 transcripts) and two terminal
payloads kept beside this file (sim/qual15/, byte-identical to the s8 transcript's rows, checked below). The
transcripts keep each request's last rows only, never its first user message, so the receiver's first message is
rebuilt with the product's own builders around the real values (H1); everything else is the raw record.

Both coordinators, both scripts.py and both side.py are loaded as modules (nothing is written into qual/). Each failing
path runs on the round-15 copy first (red: the misroute, the spin, the leftover, the false lateness) and then on the
new code (green); controls show the new code still fails what it must fail, and NOT PROVEN stays NOT PROVEN. The
coordinators' scenario methods run against fake sides (``FakeCtl``: the coordinator's own ``Ctl`` with its transport
replaced) on a virtual clock (each module's ``time``), so every wait is instant and bounded.
"""
import ast
import copy
import faulthandler
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import sys
import types

QUAL, OLD_DIR, IMPL, SCRATCH = (pathlib.Path(a).resolve() for a in sys.argv[1:5])
SCRATCH.mkdir(parents=True, exist_ok=True)
ART = QUAL / "run-15" / "art"
FIXTURES = pathlib.Path(__file__).resolve().parent / "qual15"
TALLY = {"ok": 0, "bad": 0}

BEFORE_SHA = {  # the round-15 harness QUAL-15 ran (FIX-REPORT-11)
    "coordinator.py": "6027941229948f7bd1c6c2a9e1b575a4fa849cc4ed26ea394fd1e4b3532532e8",
    "scripts.py": "657b74d9da7863f067c4385b484440f12f8dfbd7b41af4a86d545edc4c608245",
    "side.py": "7bce3861b8af98496242537b3f92f1d6b988055a463b8971b439e5071df56c64",
    "windows-peer-qual.yml": "a7f0b20d0bdfa14e8351fa266a648007df8f5c2ab3d6cba3118a73dba83393e6",
    "README.md": "f0dccc575901a0ba9bf810e0bcc57215a20f8067bdf77dcf762de84b46cf0896",
    "summarize.py": "248475302364aa9f64eeb7e88fcfb1d4cd7bc14ea3531b6d56c8f55736e9cf15",
}
SLOW_QUAL = 4.0  # the workflow's --slow: bound 195 s, exchange budget 960 s
LINK16 = "413b473a093d30ba"  # QUAL-15's link (win-server-stdio.log)


def check(area: str, name: str, ok, detail="") -> bool:
    TALLY["ok" if ok else "bad"] += 1
    print(f"{'OK ' if ok else 'BAD'} [{area}] {name}" + (f": {str(detail)[:900]}" if detail != "" else ""), flush=True)
    return bool(ok)


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_side(name: str, path: pathlib.Path):
    """side.py as a module: its import prints one line and enables faulthandler on stderr; both go to a scratch log."""
    log = (SCRATCH / f"{name}-import.log").open("w", encoding="utf-8")
    saved = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = log
    try:
        mod = load(name, path)
    finally:
        sys.stdout, sys.stderr = saved
        faulthandler.disable()
        log.close()
    mod.say = lambda message: None
    return mod


def source_defs(path: pathlib.Path, names: set, ns: dict) -> types.SimpleNamespace:
    """The named top-level functions, classes and assignments of a source file, executed in ``ns``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    keep, found = [], set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            keep.append(node)
            found.add(node.name)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            keep.append(node)
            found.update(t.id for t in node.targets if isinstance(t, ast.Name))
    assert found == names, f"{path.name}: missing {names - found}"
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    return types.SimpleNamespace(**{k: ns[k] for k in names})


# -- setup -------------------------------------------------------------------------------------------------------
print("== setup")
got = {name: sha(OLD_DIR / name) for name in BEFORE_SHA}
check("setup", "before copy: SHA-256 of the round-15 harness", got == BEFORE_SHA,
      {k: v[:12] for k, v in got.items() if BEFORE_SHA[k] != v} or "all six match FIX-REPORT-11")
sys.path.insert(0, str(IMPL))
os.environ.setdefault("OUROBOROS_E2E_DEEP", "mock")
import ouroboros.live_works as LW  # noqa: E402 - the product under test
import ouroboros.llm_messages as LM  # noqa: E402
import ouroboros.peer_letters as PL  # noqa: E402

HARNESS = IMPL / "tests" / "system_e2e" / "harness.py"
STAND = source_defs(HARNESS, {"message_text", "_NOTICE_END_LINE", "NoticeFrameError", "_after_local_notice",
                              "_without_local_notice", "turn_texts", "body_text"}, {"re": re})
print(f"   product: {IMPL} harness.py sha256 {sha(HARNESS)[:16]}, llm_messages.py "
      f"{sha(IMPL / 'ouroboros' / 'llm_messages.py')[:16]}, peer_letters.py "
      f"{sha(IMPL / 'ouroboros' / 'peer_letters.py')[:16]}")
NEW_C, OLD_C = load("coordinator_new", QUAL / "coordinator.py"), load("coordinator_old", OLD_DIR / "coordinator.py")
NEW_S, OLD_S = load("scripts_new", QUAL / "scripts.py"), load("scripts_old", OLD_DIR / "scripts.py")
NEW_SIDE, OLD_SIDE = load_side("side_new", QUAL / "side.py"), load_side("side_old", OLD_DIR / "side.py")
NEW_SUM, OLD_SUM = load("summarize_new", QUAL / "summarize.py"), load("summarize_old", OLD_DIR / "summarize.py")
NEW_S.use_stand(STAND)  # what side.py's boot does with the checkout's harness module
REPORT = json.loads((ART / "report.json").read_text(encoding="utf-8"))
S6T = json.loads((ART / "transcripts" / "s6_drop_without_duplicates.json").read_text(encoding="utf-8"))
S8T = json.loads((ART / "transcripts" / "s8_linux_restart_reconnect.json").read_text(encoding="utf-8"))
S8EV = REPORT["scenarios"]["s8_linux_restart_reconnect"]["evidence"]
check("setup", "QUAL-15 record: s8 at --slow 4, bound 195 s", REPORT.get("slow") == SLOW_QUAL and S8EV.get("bound_s") == 195,
      (REPORT.get("slow"), S8EV.get("bound_s")))


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def call(call_id: str, name: str, args: dict) -> dict:
    return {"role": "assistant", "content": "still working", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def result(call_id: str, text: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def rows_of(recent_item) -> list:
    """A transcript ``recent`` entry (``[role, text, tool names]`` rows) as request messages; a row with tool names
    becomes an assistant call of the first (its arguments are not kept), its next tool row that call's result."""
    out, pending = [], None
    for n, (role, text, tools) in enumerate(recent_item):
        if role == "assistant" and tools:
            pending = f"call_t{n}"
            out.append({"role": "assistant", "content": text, "tool_calls": [
                {"id": pending, "type": "function", "function": {"name": tools[0], "arguments": "{}"}}]})
        elif role == "tool":
            out.append(result(pending or f"call_t{n}", text))
            pending = None
        else:
            out.append({"role": role, "content": text})
    return out


def step_of(mod, routes, body_text=STAND.body_text):
    """The routed step side.py builds from the coordinator's routes (``Side.script``'s ``scripts.route``)."""
    return mod.route([(tag, mod.FACTORIES[name](body_text, **args)) for tag, name, args in routes])


def routes_of(cmod, tag: str) -> dict:
    """``Run._exchange_routes`` of ``cmod`` with QUAL-15's place ids (the method reads only these attributes)."""
    fake = types.SimpleNamespace(win=types.SimpleNamespace(name="windows"), lin=types.SimpleNamespace(name="linux"),
                                 place_win="4c00ae0ae1f650d195ecd28de9848e61", place_lin="673c75b877d352d0b65be772713a5400")
    return cmod.Run._exchange_routes(fake, tag)


# -- H1: the stub reads the task, not the host notice ------------------------------------------------------------
print("== H1: the receiver's own task is read without the local host notice (QUAL-15 s6 hop 1)")
roster_row = S6T["linux"]["recent"][2][1][1]  # the real [INDEPENDENT_ROOTS] row on Linux at 18:27:20
m = re.search(r'- (\w+) · suggested name "([^"]+)" · chat=(\d+) · (\w+)\n  started_at=(\S+)', roster_row)
check("H1", "the real Linux roster lists the live sender titled with [S6X-L2W-ASSIGN]",
      m is not None and "[S6X-L2W-ASSIGN]" in m.group(2) and m.group(1) == "1bd3a3926d068435", roster_row[-300:])
work = LW.work_entry({"task_id": m.group(1), "suggested_name": m.group(2), "chat_id": int(m.group(3)), "project_id": "",
                      "project_name": "", "status": m.group(4), "started_at": m.group(5)})
runtime = ("## Runtime context\n\n" + json.dumps({"live_works_present": {"works": "one line per work, after this object",
                                                                        "incomplete": False}}, separators=(",", ":"))
           + LW.works_lines([work]))
head = S6T["linux"]["texts"][0][:3000]  # the real system prompt's opening (the stable block)
OBJECTIVE = PL.letter_objective(None, {"chain": [{"install_id": "8a55606322d04ab381fc87df0eb72418",
                                                  "task_id": "33cb0e50da88a008"}]},
                                {"label": "Windows laptop", "basis": "mine", "key_id": "c29174d5593a40ae94065b4c7dafb09a"},
                                "Synthetic exchange [S6X-W2L-LETTER]")
canonical = [{"role": "system", LM.STABLE_PREFIX_BLOCKS_KEY: 1,
              "content": [{"type": "text", "text": head}, {"type": "text", "text": runtime}]},
             user(OBJECTIVE)] + [user(text) for role, text, _ in S6T["linux"]["recent"][2] if role == "user"]
sent, moved, notice = LM.project_local_system_prefix(canonical)
BODY_H1 = {"messages": sent, "tools": [{"type": "function", "function": {"name": "delegate_to_ouroboros"}}]}
first = sent[1]["content"]
check("H1", "product projection: the first user message opens with the local notice naming the sender's tag, then "
      "the letter", moved == 1 and first.startswith("[SYSTEM NOTICE]\n") and "[S6X-L2W-ASSIGN]" in first[:notice["chars"]]
      and first.endswith(OBJECTIVE), {"moved": moved, "notice": notice, "head": first[:160]})
check("H1", "the stand's turn_texts cuts exactly the notice: the objective first, the other rows whole",
      STAND.turn_texts(BODY_H1) == [OBJECTIVE] + [t for r, t, _ in S6T["linux"]["recent"][2] if r == "user"],
      [t[:80] for t in STAND.turn_texts(BODY_H1)])
old_own, new_own = OLD_S.own_text(BODY_H1), NEW_S.own_text(BODY_H1)
check("H1", "red: the round-15 own_text is the notice plus the task, naming [S6X-L2W-ASSIGN]",
      "[S6X-L2W-ASSIGN]" in old_own and old_own.startswith("[SYSTEM NOTICE]"), old_own[:120])
check("H1", "green: the new own_text is the letter objective alone", new_own == OBJECTIVE, new_own[:120])
check("H1", "task_text: the round-15 one drops the task row (it opens with [SYSTEM NOTICE]); the new one holds the "
      "letter and not the sender's ASSIGN tag", "[S6X-W2L-LETTER]" not in OLD_S.task_text(BODY_H1)
      and "[S6X-W2L-LETTER]" in NEW_S.task_text(BODY_H1) and "[S6X-L2W-ASSIGN]" not in NEW_S.task_text(BODY_H1),
      (OLD_S.task_text(BODY_H1)[:80], NEW_S.task_text(BODY_H1)[:80]))
old_lin, new_lin = routes_of(OLD_C, "S6X")["linux"], routes_of(NEW_C, "S6X")["linux"]
old_answer, new_answer = step_of(OLD_S, old_lin)(BODY_H1), step_of(NEW_S, new_lin)(BODY_H1)
check("H1", "red (QUAL-15 s6): the round-15 Linux route delegates the letter back",
      old_answer.get("tool") == "delegate_to_ouroboros" and "[S6X-L2W-LETTER]" in json.dumps(old_answer), old_answer)
check("H1", "green: the new Linux route answers the letter with its RESULT",
      new_answer == {"final": NEW_C.exchange_text("S6X-W2L")}, new_answer)
check("H1", "either fix alone answers it: new scripts with the round-15 order, round-15 scripts with the new order",
      step_of(NEW_S, old_lin)(BODY_H1) == new_answer and step_of(OLD_S, new_lin)(BODY_H1) == new_answer)
# The Windows side of the same s6: the live S6 work sender "Once-only work [S6]" is in the notice of an L2W receiver.
s6_canonical = copy.deepcopy(canonical)
s6_canonical[0]["content"][1]["text"] = runtime.replace(m.group(2), "Once-only work [S6]")
s6_canonical[1] = user(OBJECTIVE.replace("[S6X-W2L-LETTER]", "[S6X-L2W-LETTER]").replace("Windows laptop",
                                                                                          "Linux research"))
body_s6w = {"messages": LM.project_local_system_prefix(s6_canonical)[0], "tools": BODY_H1["tools"]}
s6_routes = [("[S6]", "assign", dict(place_id="4c00ae0ae1f650d195ecd28de9848e61", letter="Synthetic once-only work "
                                     "[S6-LETTER]", answer="S6-ANSWER", expect="S6-RESULT", final="S6-FINAL"))]
old_w = step_of(OLD_S, s6_routes + routes_of(OLD_C, "S6X")["windows"])(body_s6w)
new_w = step_of(NEW_S, s6_routes + routes_of(NEW_C, "S6X")["windows"])(body_s6w)
check("H1", "Windows: a notice listing the live S6 sender sends the round-15 L2W receiver to the S6 step; the new one "
      "answers its letter", old_w.get("tool") == "delegate_to_ouroboros" and "[S6-LETTER]" in json.dumps(old_w)
      and new_w == {"final": NEW_C.exchange_text("S6X-L2W")}, (old_w, new_w))

# assign's memo key: one conversation, two requests whose notices differ (the roster moved on)
later = copy.deepcopy(canonical)
later[0]["content"][1]["text"] += "\nrecent activity: one more row"
body_later = {"messages": LM.project_local_system_prefix(later)[0], "tools": BODY_H1["tools"]}
key = lambda mod, body: hashlib.sha256(mod.own_text(body).encode("utf-8")).hexdigest()  # noqa: E731 - assign's key
check("H1", "assign's memo key: the round-15 key changes with the notice, the new one is the task's",
      key(OLD_S, BODY_H1) != key(OLD_S, body_later) and key(NEW_S, BODY_H1) == key(NEW_S, body_later))
RUN_A, RUN_B = "8bae9d2d25b544ceb4f4dbdf115271f7", "b2d06d6eb54743f7973630406854a9cb"
RECEIPT_A = S8T["windows"]["recent"][195][0][1]  # the real receipt of run 8bae9d2d (521 chars, whole)
check("H1", "the real receipt names run 8bae9d2d", json.loads(RECEIPT_A).get("run_id") == RUN_A, RECEIPT_A[:120])


def sender_body(canon: list, receipt: str) -> dict:
    """A sender conversation (canonical messages, projected) after its delegate_to_ouroboros got ``receipt``."""
    msgs = LM.project_local_system_prefix(canon)[0] + [call("call_d1", "delegate_to_ouroboros", {}),
                                                       result("call_d1", receipt)]
    return {"messages": msgs, "tools": BODY_H1["tools"]}


assign_canon = copy.deepcopy(canonical)
assign_canon[1] = user("Ask the other Ouroboros for the S6X W2L exchange. [S6X-W2L-ASSIGN]")
b1 = sender_body(assign_canon, RECEIPT_A)
later_canon = copy.deepcopy(assign_canon)
later_canon[0]["content"][1]["text"] += "\nrecent activity: one more row"
b2 = sender_body(later_canon, RECEIPT_A.replace(RUN_A, RUN_B))  # the same conversation's task, another run shown


def assign_step(mod):
    return mod.assign(STAND.body_text, place_id="4c00ae0ae1f650d195ecd28de9848e61", letter="Synthetic exchange "
                      "[S6X-W2L-LETTER]", answer="", expect="S6X-W2L-RESULT", final="S6X-W2L-FINAL")


old_step, new_step = assign_step(OLD_S), assign_step(NEW_S)
old_step(b1), new_step(b1)
old_b2, new_b2 = old_step(b2), new_step(b2)
check("H1", "behaviour: the round-15 memo misses the run binding conflict when the notice changed; the new one "
      "keeps the conversation's run", old_b2.get("tool") == "delegate_wait" and "run binding conflict"
      in str(new_b2.get("final")), (old_b2, new_b2))


def hold_for(tag: str) -> dict:
    return {"tag": tag, "after_tool": ""}


gate_old, gate_new = OLD_SIDE.QualGate(OLD_S), NEW_SIDE.QualGate(NEW_S)
check("H1", "QualGate._matches: the round-15 gate holds a conversation whose notice only lists the gated tag; the new "
      "one does not", gate_old._matches(hold_for("[S6X-L2W-ASSIGN]"), BODY_H1) is True
      and gate_new._matches(hold_for("[S6X-L2W-ASSIGN]"), BODY_H1) is False)
check("H1", "QualGate._matches control: the conversation's own tag is still held",
      gate_new._matches(hold_for("[S6X-W2L-LETTER]"), BODY_H1) is True)
half = copy.deepcopy(BODY_H1)
half["messages"][1]["content"] = half["messages"][1]["content"].replace(notice["end"], "[END NOTICE]")
try:
    NEW_S.own_text(half)
    raised = None
except STAND.NoticeFrameError as exc:
    raised = exc
log = NEW_SIDE.TurnLog()
log.note(NEW_S, half, {"final": "x"}, 1.0)
check("H1", "a half-framed notice: own_text raises the stand's NoticeFrameError, the gate does not hold it, the turn "
      "log counts it unreadable", raised is not None and gate_new._matches(hold_for("[S6X-W2L-LETTER]"), half) is False
      and log.read()["unreadable"] == 1, raised)
check("H1", "no stand installed (a simulation without the checkout): the new reader reads every user row whole",
      load("scripts_bare", QUAL / "scripts.py").own_text(BODY_H1) == old_own)
wait_notice = f"[SYSTEM NOTICE]\nwait\n[BEGIN_TASK_WAIT_OUTPUT]\n{RECEIPT_A}\n[END_TASK_WAIT_OUTPUT]"
quoting = copy.deepcopy(canonical)
quoting[0]["content"][1]["text"] += "\n" + wait_notice  # recent activity quoting another conversation's wait output
body_q = {"messages": LM.project_local_system_prefix(quoting)[0]}
check("H1", "wait_outputs: a wait output quoted inside the notice is not delivered here (round 15 counted it)",
      len(OLD_S.wait_outputs(body_q)) == 1 and NEW_S.wait_outputs(body_q) == [])

# -- H2: route precedence ------------------------------------------------------------------------------------------
print("== H2: a LETTER tag in the task wins over ASSIGN")
for cmod, label, want in ((OLD_C, "round 15", "ASSIGN"), (NEW_C, "new", "LETTER")):
    for side in ("windows", "linux"):
        tags = [tag for tag, _, _ in routes_of(cmod, "S8R1X")[side]]
        check("H2", f"{label} {side}: the first route is the {want} one", want in tags[0], tags)
both = {"messages": [user("[S8R1X-W2L-LETTER] and [S8R1X-L2W-ASSIGN] both in the task")]}
bare_new, bare_old = load("scripts_bare2", QUAL / "scripts.py"), OLD_S  # no stand: the order alone decides
check("H2", "a task naming both tags: the round-15 Linux route delegates, the new one answers the letter",
      step_of(bare_old, routes_of(OLD_C, "S8R1X")["linux"])(both).get("tool") == "delegate_to_ouroboros"
      and step_of(bare_new, routes_of(NEW_C, "S8R1X")["linux"])(both) == {"final": NEW_C.exchange_text("S8R1X-W2L")})

# -- H3: assign ends when its run ended without the expected text -------------------------------------------------
print("== H3: assign stops on a terminal run without the expected result (QUAL-15 R5X: run 8bae9d2d cancelled)")
CANCELLED = (FIXTURES / "terminal-cancelled-8bae9d2d.json").read_text(encoding="utf-8")
NOROUTE = (FIXTURES / "terminal-succeeded-noroute-62a870f6.json").read_text(encoding="utf-8")
check("H3", "fixture = the s8 transcript's tool row (Windows recent[199], byte for byte)",
      CANCELLED == S8T["windows"]["recent"][199][1][1] and json.loads(CANCELLED)["state"] == "cancelled")
noroute_row = next((row[1] for item in S6T["windows"]["recent"] + S8T["windows"]["recent"] for row in item
                    if row[0] == "tool" and '"run_id": "62a870f660ad4e318664bb4b3092af6a"' in row[1]
                    and '"status": "terminal"' in row[1]), None)
check("H3", "fixture 2 = a raw transcript row (run 62a870f6 succeeded with the stub's no-route text)",
      noroute_row is not None and json.loads(noroute_row) == json.loads(NOROUTE), (noroute_row or "")[:80])
r5x = [user("Ask the other Ouroboros for the S8R5X L2W exchange. [S8R5X-L2W-ASSIGN]"),
       call("call_d1", "delegate_to_ouroboros", {}), result("call_d1", RECEIPT_A)]


def spin(mod, base: list, payload: str, expect: str = "S8R5X-L2W-RESULT", limit: int = 80):
    """Drive one assign step: every delegate_wait it asks for is answered with ``payload``; at most ``limit`` turns."""
    step = mod.assign(STAND.body_text, place_id="673c75b877d352d0b65be772713a5400", letter="Synthetic exchange "
                      "[S8R5X-L2W-LETTER]", answer="", expect=expect, final="S8R5X-L2W-FINAL")
    msgs = list(base)
    for n in range(limit):
        answer = step({"messages": msgs})
        if "final" in answer:
            return answer["final"], n
        msgs += [call(f"call_w{n}", answer["tool"], answer["arguments"]), result(f"call_w{n}", payload)]
    return None, limit


old_final, old_turns = spin(OLD_S, r5x, CANCELLED)
new_final, new_turns = spin(NEW_S, r5x, CANCELLED)
check("H3", "red: the round-15 assign waits on the cancelled run until the step cap (QUAL-15's 60 calls)",
      old_final is not None and "step cap after 60 calls" in old_final, (old_turns, (old_final or "")[:120]))
check("H3", "green: the new assign ends on the first request that shows the run terminal (one wait), naming the run "
      "and its state", new_turns == 1 and new_final.startswith(
    f"S8R5X-L2W-FINAL: run {RUN_A} ended cancelled without the expected result"), (new_turns, new_final[:160]))
check("H3", "the final is never read as a result: judge_result fails it",
      NEW_C.judge_result("x", {**NEW_C.final_facts(new_final), "expected_chars": 46, "expected_sha256": "0" * 64}) != [])
check("H3", "a run that succeeded without the expected text ends too (ended succeeded)",
      "ended succeeded without the expected result" in str(spin(NEW_S, [*r5x[:2], result("call_d1", RECEIPT_A.replace(
          RUN_A, "62a870f660ad4e318664bb4b3092af6a"))], NOROUTE)[0]))
good = json.loads(NOROUTE)
good["run_id"], good["primary_output"] = RUN_A, {"bytes": 46, "text": NEW_C.exchange_text("S8R5X-L2W"),
                                                  "truncated": False}
good["output_delivery"] = {"complete": True, "inline_is_preview": False, "total_chars": 46}
check("H3", "control: a terminal payload carrying the result ends with the result, as in round 15",
      spin(NEW_S, r5x, json.dumps(good))[0] == spin(OLD_S, r5x, json.dumps(good))[0]
      and "S8R5X-L2W-FINAL: S8R5X-L2W-RESULT run=" in str(spin(NEW_S, r5x, json.dumps(good))[0]))
running = json.dumps({"status": "running", "run_id": RUN_A, "state": "running"})
check("H3", "control: a run still running is waited on (delegate_wait), not ended",
      NEW_S.assign(STAND.body_text, place_id="p", letter="l", answer="", expect="S8R5X-L2W-RESULT", final="F")(
          {"messages": r5x + [call("call_w0", "delegate_wait", {"run_id": RUN_A}), result("call_w0", running)]}
      ).get("tool") == "delegate_wait")
slept_head = S8T["windows"]["recent"][198][0][1]
slept_head = slept_head[:slept_head.index("[BEGIN_TASK_WAIT_OUTPUT]") + len("[BEGIN_TASK_WAIT_OUTPUT]\n")] \
    if "[BEGIN_TASK_WAIT_OUTPUT]" in slept_head else None
check("H3", "the real slept-wait notice of run 8bae9d2d (recent[198]) opens its output block", slept_head is not None,
      S8T["windows"]["recent"][198][0][1][:160])
slept = r5x + [user(slept_head + CANCELLED + "\n[END_TASK_WAIT_OUTPUT]")]
check("H3", "the cancelled state delivered by a slept wait's notice ends it as well",
      str(NEW_S.assign(STAND.body_text, place_id="p", letter="l", answer="", expect="S8R5X-L2W-RESULT", final="F")(
          {"messages": slept}).get("final", "")).startswith(f"F: run {RUN_A} ended cancelled"))


# -- the fake pair: the coordinator's own Ctl over simulated sides, on a virtual clock -----------------------------
import threading  # noqa: E402
import time as real_time  # noqa: E402


class Clock:
    """Every wait instant: ``sleep`` moves the clock."""

    def __init__(self, t0: float) -> None:
        self.t = float(t0)

    def time(self) -> float:
        return self.t

    def monotonic(self) -> float:
        return self.t

    def sleep(self, seconds) -> None:
        self.t += max(0.0, float(seconds))

    def gmtime(self, t=None):
        return real_time.gmtime(self.t if t is None else t)

    def strftime(self, fmt, t=None):
        return real_time.strftime(fmt, t if t is not None else real_time.gmtime(self.t))


ENDED_ROWS = ("completed", "failed", "cancelled")


class World:
    """One side as the coordinator reads it through side.py: its task list (``/api/tasks``, newest first, 50 unless
    ``limit=0``), cancel with or without ``cascade`` (a ``stubborn`` task accepts it and runs on), scripts (each
    ``/script`` records which ``watch`` tasks were live then, on both sides), the gate, the turn log (``/turns`` on this
    side's clock, ``offset`` seconds ahead), events and per-task wait answers."""

    def __init__(self, name: str, clock: Clock, offset: float = 0.0) -> None:
        self.name, self.clock, self.offset = name, clock, offset
        self.tasks: list = []
        self.stubborn: set = set()
        self.watch: list = []  # (world, task id): leftovers whose liveness each /script records
        self.scripts: list = []
        self.requests: list = []
        self.events: dict = {}
        self.waits: dict = {}
        self.turn_log = NEW_SIDE.TurnLog()
        self.hold: dict | None = None
        self.on_submit = None
        self.n = 0

    def add(self, task_id: str, title: str, status: str = "running", parent: str = "") -> dict:
        row = {"task_id": task_id, "status": status, "title": title, "description": title, "parent_task_id": parent}
        self.tasks.append(row)
        return row

    def row(self, task_id: str):
        return next((r for r in self.tasks if r["task_id"] == task_id), None)

    def live(self, task_id: str) -> bool:
        row = self.row(task_id)
        return row is not None and row["status"] not in ENDED_ROWS

    def gate_facts(self) -> dict:
        return {"hold": dict(self.hold)} if self.hold else {}

    def api(self, method: str, path: str, payload, want_status: bool):
        if method == "GET" and path.startswith("/api/tasks") and path.count("/") == 2:
            limit = int((re.search(r"limit=(\d+)", path) or [None, "50"])[1])
            rows = [dict(r) for r in reversed(self.tasks)]
            body = {"tasks": rows if limit == 0 else rows[:limit]}
        elif method == "POST" and re.fullmatch(r"/api/tasks/[^/]+/cancel", path):
            task_id = path.split("/")[3]
            if task_id not in self.stubborn:
                for r in self.tasks:
                    if r["task_id"] == task_id or ((payload or {}).get("cascade") and r["parent_task_id"] == task_id):
                        r["status"] = "cancelled"
            body = {"ok": True, "task_id": task_id}
        else:
            body = {}
        return {"status": 200, "body": body} if want_status else body

    def handle(self, method: str, path: str, body):
        self.requests.append((self.clock.t, method, path, copy.deepcopy(body)))
        if path == "/info":
            return {"calls": len(self.requests), "pid": 4242, "up": True, "gate": self.gate_facts()}
        if path == "/api":
            return self.api(body["method"], body["path"], body.get("payload"), bool(body.get("status")))
        if path == "/script":
            self.scripts.append({"at": self.clock.t, "routes": [r["tag"] for r in body.get("routes") or []],
                                 "live": [tid for world, tid in self.watch if world.live(tid)]})
            return {"script": "route", "repeat": body.get("repeat")}
        if path == "/submit":
            self.n += 1
            task_id = f"{self.name[:3]}-task-{self.n}"
            self.add(task_id, body["description"])
            if self.on_submit:
                self.on_submit(task_id, body["description"])
            return {"task_id": task_id}
        if path == "/wait":
            got = self.waits.get(body["task_id"])
            return got(body) if callable(got) else (got or {"row": {"status": "running"}, "stored": {}})
        if path == "/gate":
            if body.get("tag"):
                self.hold = {"tag": body["tag"], "arrived": False, "released": False, "timed_out": False}
            return self.gate_facts()
        if path == "/gate_release":
            if self.hold:
                self.hold.update(released=True, timed_out=False)
            return self.gate_facts()
        if path.startswith("/turns"):
            tag = urllib_unquote(path.split("tag=", 1)[1]) if "tag=" in path else ""
            return {**self.turn_log.read(tag), "now": self.clock.t + self.offset}
        if path.startswith("/events"):
            kind = urllib_unquote(path.split("type=", 1)[1])
            return {"rows": list(self.events.get(kind, []))}
        raise AssertionError(f"{self.name}: unexpected {method} {path}")


def urllib_unquote(text: str) -> str:
    import urllib.parse
    return urllib.parse.unquote(text)


def fake_ctl(cmod, world: World):
    class FakeCtl(cmod.Ctl):
        def _call(self, method, path, body=None, timeout=900):
            return world.handle(method, path, body)
    return FakeCtl(f"http://fake-{world.name}", world.name)


def make_run(cmod, win: World, lin: World):
    run = cmod.Run(fake_ctl(cmod, win), fake_ctl(cmod, lin), SCRATCH / f"out-{cmod.__name__}")
    run.save = lambda: None
    run._save_transcript = lambda name, marks: ({}, None)
    run.place_win, run.place_lin = "4c00ae0ae1f650d195ecd28de9848e61", "673c75b877d352d0b65be772713a5400"
    run.link_ok, run.link_id = True, "c29174d5593a40ae94065b4c7dafb09a"
    return run


T_R1 = S8EV["items"][0]["restarts"][0]["t_stop"]  # QUAL-15 R1's stop on the coordinator's clock


def set_clock(t0: float) -> Clock:
    clock = Clock(t0)
    for cmod in (NEW_C, OLD_C):
        cmod.time, cmod.SLOW = clock, SLOW_QUAL
    return clock


def leftover_pair(clock: Clock, crowd: int = 0, stubborn: str = ""):
    """QUAL-15's s6 leftovers (RUN-15-ANALYSIS §1: both exchange senders and their chain receivers still live into s8),
    a receiver's helper (a child no tag names), the owner's own task and a finished harness task, which must stay
    untouched; ``crowd`` newer finished rows push the oldest leftover out of the default (newest 50) task list."""
    win, lin = World("windows", clock), World("linux", clock)
    win.add("letter-0469f1e0a59e667c14f1f918", "qual assignment [S6X-L2W-LETTER] (oldest)")
    win.add("33cb0e50da88a008", "Ask the other Ouroboros for the S6X W2L exchange. [S6X-W2L-ASSIGN]")
    win.add("letter-eae68a974c62ae010ae81722", "qual assignment")
    win.add("helper-eae6", "a helper of that receiver", parent="letter-eae68a974c62ae010ae81722")
    win.add("owner-work-1", "The owner's own work")
    win.add("letter-done-1", "qual assignment", status="completed")
    lin.add("1bd3a3926d068435", "Ask the other Ouroboros for the S6X L2W exchange. [S6X-L2W-ASSIGN]")
    lin.add("letter-af78d76042997e60d0bd8828", "qual assignment")
    if stubborn:
        lin.add(stubborn, "qual assignment")
        lin.stubborn.add(stubborn)
    for n in range(crowd):
        win.add(f"done-{n}", "Synthetic finished work [S2]", status="completed")
    watch = [(win, "letter-0469f1e0a59e667c14f1f918"), (win, "33cb0e50da88a008"),
             (win, "letter-eae68a974c62ae010ae81722"), (win, "helper-eae6"), (lin, "1bd3a3926d068435"),
             (lin, "letter-af78d76042997e60d0bd8828")] + ([(lin, stubborn)] if stubborn else [])
    win.watch = lin.watch = watch
    return win, lin


# -- H4: scenario switch hygiene -----------------------------------------------------------------------------------
print("== H4: before a scenario or an s8 step sets its scripts, the earlier harness tasks are cancelled and ended")


def scenario_drive(cmod, **pair):
    clock = set_clock(T_R1 - 600)
    win, lin = leftover_pair(clock, **pair)
    run = make_run(cmod, win, lin)

    def fn(ev):
        run.win.route(("[S8R1-ASSIGN]", "plain_final", {"final": "x"}))
        ev["route_at"] = clock.t

    run.scenario("s8_linux_restart_reconnect", fn, needs_link=False)
    return run, win, lin, run.report["scenarios"]["s8_linux_restart_reconnect"], clock


run_o, win_o, lin_o, rec_o, _ = scenario_drive(OLD_C, crowd=60)
run_n, win_n, lin_n, rec_n, clock_n = scenario_drive(NEW_C, crowd=60)
check("H4", "red: with the round-15 harness the earlier scenario's tasks are live when the next scripts are set "
      "(QUAL-15: s6's chains lived into s8)", len(win_o.scripts[0]["live"]) == 6, win_o.scripts[0])
check("H4", "green: with the new harness none is live then", win_n.scripts[0]["live"] == [], win_n.scripts[0])
q = rec_n.get("quiesce_before") or {}
check("H4", "what was cancelled is recorded per side, with the cancel's answer", sorted(q.get("windows_cancel", {}))
      == ["33cb0e50da88a008", "letter-0469f1e0a59e667c14f1f918", "letter-eae68a974c62ae010ae81722"]
      and sorted(q.get("linux_cancel", {})) == ["1bd3a3926d068435", "letter-af78d76042997e60d0bd8828"]
      and set(q["windows_cancel"].values()) == {200} and q.get("still_live") == {}, q)
cancels = [b for _, m, p, b in win_n.requests + lin_n.requests if p == "/api" and b["path"].endswith("/cancel")]
check("H4", "every cancel cascades to the task's children (the receiver's helper ended too)",
      cancels and all((b.get("payload") or {}).get("cascade") is True for b in cancels)
      and win_n.row("helper-eae6")["status"] == "cancelled", [b["path"] for b in cancels])
check("H4", "the list read is limit=0: the oldest leftover, outside the newest 50 rows, is cancelled too",
      "letter-0469f1e0a59e667c14f1f918" in q.get("windows_cancel", {})
      and any(b["path"] == "/api/tasks?limit=0" for _, m, p, b in win_n.requests if p == "/api"))
check("H4", "the owner's own task and finished harness tasks are untouched",
      win_n.row("owner-work-1")["status"] == "running" and win_n.row("letter-done-1")["status"] == "completed"
      and not any("owner-work-1" in b["path"] or "letter-done-1" in b["path"] for b in cancels))
check("H4", "the scenario itself runs and passes after the quiesce", rec_n.get("status") == "PASS"
      and rec_o.get("status") == "PASS" and "quiesce_before" not in rec_o, (rec_n.get("status"), rec_o.get("status")))
_, _, lin_s, rec_s, clock_s = scenario_drive(NEW_C, stubborn="letter-c0a521abdbaa892f0d67274e")
qs = rec_s.get("quiesce_before") or {}
check("H4", "a task that does not end: the wait is bounded (60 x slow), recorded with what is still live, never raised",
      rec_s.get("status") == "PASS" and "timed out" in str(qs.get("wait")) and "letter-c0a521abdbaa892f0d67274e"
      in json.dumps(qs.get("still_live")) and 240 <= qs.get("seconds", 0) <= 245, {k: qs.get(k) for k in
                                                                                 ("wait", "still_live", "seconds")})
broken = make_run(NEW_C, World("windows", clock_s), World("linux", clock_s))
broken.win.api = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("side down"))
qb = broken._quiesce("before x")
check("H4", "an unreadable side is recorded, never raised", "side down" in str(qb.get("windows_error"))
      and "linux_live" in qb, qb)


def s8_step_drive(cmod, step: str):
    clock = set_clock(T_R1 - 600)
    win, lin = leftover_pair(clock)
    run = make_run(cmod, win, lin)
    seen = {}

    def restart(label, **kw):
        seen["live"] = [tid for world, tid in win.watch if world.live(tid)]
        seen["at"] = clock.t
        return {"label": label, "t_stop": clock.t}

    run._s8_restart = restart
    run.win.owner_log = run.lin.owner_log = log = []
    items: list = []
    if step == "idle":
        run._s8_idle("R3", items)
    else:
        run._s8_burst("R4", "R5", items)
    return items, seen, log


for step in ("idle", "burst"):
    items_o, seen_o, _ = s8_step_drive(OLD_C, step)
    items_n, seen_n, log_n = s8_step_drive(NEW_C, step)
    check("H4", f"s8 {step} step: leftovers live at its restart with round 15, none with the new harness",
          len(seen_o["live"]) == 6 and seen_n["live"] == [] and "quiesce" in items_n[0], (seen_o, seen_n))
    t_stop = seen_n["at"]
    check("H4", f"s8 {step} step: the quiesce's owner writes all precede the stop, so no restart's owner actions "
          f"(stop < t < exchange start) can hold them", log_n and max(a["t"] for a in log_n) <= t_stop
          and [a for a in log_n if t_stop < a["t"] < t_stop + 1e9] == [], [(round(a["t"] - t_stop, 1), a["path"])
                                                                          for a in log_n][-3:])


# -- H5: s8 budgets ------------------------------------------------------------------------------------------------
print("== H5: the reconnect bound stays as strict; the exchange gets its own budget; latencies are recorded")
set_clock(T_R1)
BOUND = NEW_C.s8_bound()
check("H5", "bound and budget at --slow 4: 195 s from the door's listening; the exchange's own 960 s from its start",
      BOUND == OLD_C.s8_bound() == 195 and NEW_C.s8_exchange_budget() == 960, (BOUND, NEW_C.s8_exchange_budget()))
judged = [(item["label"], r) for item in S8EV["items"] for r in item["restarts"] if not r.get("superseded")]
backs = {}
for label, r in judged:
    back = NEW_C.channel_back(r["win_log"]["matched"], r["door_listen_at"], r.get("renewed_at"), r.get("timeline"),
                              r.get("t_stop"), r.get("broke_at"), LINK16)
    backs[r["label"]] = round(back["at"] - r["door_listen_at"], 1) if NEW_C._num(back.get("at")) else None
check("H5", "QUAL-15 raw records: the channel was back 7-12 s after each judged door listened (win_log rise lines)",
      len(backs) == 5 and all(v is not None and 5 <= v <= 15 for v in backs.values()), backs)
check("H5", "QUAL-15 as recorded still fails on the new harness (no answer arrived in any exchange)",
      all(NEW_C.judge_restart(r, BOUND) for _, r in judged)
      and all(any("ended timeout" in p for p in NEW_C.judge_restart(r, BOUND)) for _, r in judged))


def assign_final(tag: str, d: str, run: str, expect: str = "", text: str = "") -> str:
    """The final the new assign step writes for a run delivered whole (a terminal payload carrying the text)."""
    expect, text = expect or f"{tag}-{d}-RESULT", text or NEW_C.exchange_text(f"{tag}-{d}")
    receipt = RECEIPT_A.replace(RUN_A, run)
    payload = json.loads(NOROUTE)
    payload.update(run_id=run, primary_output={"bytes": len(text), "text": text, "truncated": False},
                   output_delivery={"complete": True, "inline_is_preview": False, "total_chars": len(text)})
    base = [user(f"Ask the other Ouroboros. [{tag}-{d}-ASSIGN]"), call("call_d1", "delegate_to_ouroboros", {}),
            result("call_d1", receipt), call("call_w1", "delegate_wait", {"run_id": run}),
            result("call_w1", json.dumps(payload))]
    step = NEW_S.assign(STAND.body_text, place_id="p", letter="l", answer="", expect=expect, final=f"{tag}-{d}-FINAL")
    return step({"messages": base})["final"]


def slow_exchange(r: dict, tag: str, reply_after: float, start_after: float = 60.0, budget=960.0) -> dict:
    """A successful exchange of restart ``r``: started ``start_after`` s after its door was seen listening, both
    replies ``reply_after`` s after the start (the loaded guest's pace, RUN-15-ANALYSIS §2)."""
    start = r["door_seen_at"] + start_after
    out = {"tag": tag, "started_at": start, "deadline": start + budget if budget else None}
    if budget:
        out["budget_s"] = budget
    for n, d in enumerate(("W2L", "L2W")):
        run = f"{n + 1:x}" * 32
        final = assign_final(tag, d, run)
        text = NEW_C.exchange_text(f"{tag}-{d}")
        out[d] = {"sent_at": start + 0.5 + n, "submitted_at": start + 3 + n, "task_id": f"t{d}", "window_s": budget,
                  "reply_at": start + reply_after + n, "status": "completed", "sender_final": final,
                  "expected_chars": len(text), "expected_sha256": hashlib.sha256(text.encode()).hexdigest(),
                  **NEW_C.final_facts(final)}
    return out


R1 = copy.deepcopy(next(r for _, r in judged))
slow = copy.deepcopy(R1)
slow["exchange"] = slow_exchange(R1, "S8R1X", reply_after=420)
late_by = slow["exchange"]["L2W"]["reply_at"] - (R1["door_listen_at"] + BOUND)
check("H5", f"the slow exchange answers {late_by:.0f} s after door + bound, within its own budget",
      late_by > 0 and slow["exchange"]["L2W"]["reply_at"] < slow["exchange"]["started_at"] + 960)
old_p, new_p = OLD_C.judge_restart(slow, BOUND), NEW_C.judge_restart(slow, BOUND)
check("H5", "red: the round-15 judge fails a successful exchange the slow guest finished after door + bound",
      any("after its deadline" in p for p in old_p), old_p)
check("H5", "green: with the channel back 7.4 s after the door by host records (R1's rise line), the new judge passes it",
      new_p == [],
      new_p)
slow_new = copy.deepcopy(slow)
slow_new["channel_back"] = NEW_C.channel_back(R1["win_log"]["matched"], R1["door_listen_at"], R1.get("renewed_at"),
                                             R1.get("timeline"), R1.get("t_stop"), R1.get("broke_at"), LINK16)
check("H5", "the same with the channel_back record a round-16 run keeps", NEW_C.judge_restart(slow_new, BOUND) == [],
      slow_new["channel_back"])
rise = next(line for line in R1["win_log"]["matched"] if "return_check_verified" in line)


def with_lines(lines, renewed=None, broke=None, timeline=None, link=LINK16) -> dict:
    r = copy.deepcopy(slow)
    r["renewed_at"], r["broke_at"] = renewed, broke
    r["timeline"] = timeline if timeline is not None else []
    r["channel_back"] = NEW_C.channel_back(lines, r["door_listen_at"], renewed, r["timeline"], r["t_stop"], broke, link)
    return r


def stamp(at: float) -> str:
    return real_time.strftime("%Y-%m-%dT%H:%M:%S", real_time.gmtime(at)) + f".{int(at % 1 * 1000):03d}Z"


door = R1["door_listen_at"]
moved = lambda at: stamp(at) + rise[rise.index("Z") + 1:]  # noqa: E731 - the real line at another time
controls = {
    "the rise logged 196 s after the door": with_lines([moved(door + 196)]),
    "no host record of a return (the card showed the drop, never up again)": with_lines([], broke=R1["broke_at"]),
    "no host record and no drop seen (QUAL-12 R5: the outage fell between two checks)": with_lines([]),
    "a rise logged before the door could listen": with_lines([moved(door - 5)]),
    "a rise line without return_check_verified": with_lines([moved(door + 8).replace("return_check_verified", "-")]),
    "another link's rise": with_lines([moved(door + 8).replace(LINK16, "ffffffffffffffff")]),
    "the rise 194 s after the door was seen, 196 s after its earliest listening": with_lines(
        [moved(R1["door_seen_at"] + 194)]),
}
check("H5", "QUAL-15 R1: the door was seen listening 2.1 s after its earliest listening time",
      1 < R1["door_seen_at"] - door < 3 and R1["door_seen_at"] + 194 - door > BOUND, R1["door_seen_at"] - door)
for name, r in controls.items():
    problems = NEW_C.judge_restart(r, BOUND)
    check("H5", f"control, fails as in round 15: {name}", any("after its deadline" in p for p in problems)
          and any("(the round-15 rule)" in p for p in problems), [p for p in problems if "deadline" in p
                                                                  or "round-15" in p][:2])
timely = with_lines([])
timely["exchange"] = slow_exchange(R1, "S8R1X", reply_after=60)
check("H5", "control: with no host record a timely exchange passes, as in round 15 (old and new alike)",
      NEW_C.judge_restart(timely, BOUND) == [] and OLD_C.judge_restart(timely, BOUND) == [])
past = copy.deepcopy(slow)
past["exchange"] = slow_exchange(R1, "S8R1X", reply_after=965)
check("H5", "control: an answer after the exchange's own budget fails", any(
    "after its deadline" in p for p in NEW_C.judge_restart(past, BOUND)))
unstarted = copy.deepcopy(slow)
del unstarted["exchange"]["started_at"]
check("H5", "control: an exchange record without started_at (an older record) is judged by the round-15 rule",
      any("after its deadline" in p for p in NEW_C.judge_restart(unstarted, BOUND)))
early = copy.deepcopy(slow)
early["exchange"]["W2L"]["sent_at"] = R1["door_seen_at"] - 1
check("H5", "control: an exchange started before the door was seen is not fresh",
      any("not fresh" in p for p in NEW_C.judge_restart(early, BOUND)))
late_ready = copy.deepcopy(slow_new)  # the channel back 7.4 s after the door, the server ready only 204 s after it
late_ready["linux_up_at"] = door + 204
late_ready["exchange"] = slow_exchange(R1, "S8R1X", reply_after=4, start_after=door + 205 - R1["door_seen_at"])
lr_old, lr_new = OLD_C.judge_restart(late_ready, BOUND), NEW_C.judge_restart(late_ready, BOUND)
check("H5", "control: the channel back in time but the restarted server ready 204 s after the door fails, as in round "
      "15 (the bound still covers the readiness; only the exchange after it has its own budget)",
      any("after its deadline" in p for p in lr_old) and any("after its deadline" in p for p in lr_new)
      and any("ready 204 s after the door" in p for p in lr_new), [p for p in lr_new if "round-15" in p][:1])
edge = copy.deepcopy(slow_new)
edge["linux_up_at"] = door + BOUND
edge["exchange"] = slow_exchange(R1, "S8R1X", reply_after=300, start_after=door + BOUND + 1 - R1["door_seen_at"])
check("H5", "the server ready exactly at the bound is in time; the exchange after it then has its own budget",
      NEW_C.judge_restart(edge, BOUND) == [] and any("after its deadline" in p for p in OLD_C.judge_restart(edge, BOUND)),
      NEW_C.judge_restart(edge, BOUND))
s8_view = {"items": [{"label": "R1", "status": "PASS", "problems": [], "restarts": [slow_new]}]}
old_line = next(line for line in OLD_SUM._s8(s8_view) if line.startswith("- s8 R1 "))
new_line = next(line for line in NEW_SUM._s8(s8_view) if line.startswith("- s8 R1 "))
check("H5", "red: the round-15 job summary shows each reply only against the door and the bound (a passed slow "
      "exchange reads as a missed bound)", "(bound 195" in old_line and "channel back" not in old_line
      and "exchange budget" not in old_line and re.search(r"reply 4\d\d s after the door's earliest", old_line), old_line)
check("H5", "green: the job summary also shows the channel's return by host records, the exchange's budget and each "
      "reply from the exchange's start", re.search(r"channel back \d+ s after the door's earliest listening \(win_log\)",
                                                  new_line) and "exchange budget 960 s from its start" in new_line
      and re.search(r"reply 4\d\d s after the door's earliest listening, 42\d s after its start", new_line), new_line)
np_rec = copy.deepcopy(slow)
np_rec["stop"]["leftovers"] = [{"pid": 4321}]
np_p = NEW_C.judge_restart(np_rec, BOUND)
check("H5", "NOT PROVEN stays NOT PROVEN: a stop that left the old server is never passed by a good exchange",
      np_p and all(p.startswith(NEW_C.NOT_PROVEN) for p in np_p) and NEW_C.problems_status(np_p) == "NOT-PROVEN", np_p)
check("H5", "exit codes unchanged: PASS 0, PARTIAL-PASS 2, FAIL / NOT-PROVEN / anything else 1",
      [NEW_C.exit_code(v) for v in ("PASS", "PARTIAL-PASS", "FAIL", "NOT-PROVEN", None)] == [0, 2, 1, 1, 1]
      == [OLD_C.exit_code(v) for v in ("PASS", "PARTIAL-PASS", "FAIL", "NOT-PROVEN", None)])

# property over every real s8 record kept (QUAL-4 ... QUAL-15)
compared, regressions, widened, skipped = 0, [], [], []
for report_path in sorted((QUAL).glob("run-*/art/report.json"), key=lambda p: int(p.parts[-3].split("-")[1])):
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    ev = ((rep.get("scenarios") or {}).get("s8_linux_restart_reconnect") or {}).get("evidence") or {}
    if not isinstance(ev.get("items"), list):
        continue
    for cmod in (NEW_C, OLD_C):
        cmod.SLOW = float(rep.get("slow") or 1.0)
    bound = ev.get("bound_s") or NEW_C.s8_bound()
    for item in ev["items"]:
        try:
            old_i, new_i = OLD_C.judge_item(item, bound), NEW_C.judge_item(item, bound)
        except Exception as exc:  # an older record shape both judges cannot read
            skipped.append(f"{report_path.parts[-3]} {item.get('label')}: {type(exc).__name__}")
            continue
        compared += 1
        if not old_i and new_i:
            regressions.append((report_path.parts[-3], item.get("label"), new_i[:2]))
        gone, added = set(old_i) - set(new_i), set(new_i) - set(old_i)
        if gone and not all("after its deadline" in p for p in gone):
            regressions.append((report_path.parts[-3], item.get("label"), sorted(gone)[:2]))
        if any("(the round-15 rule)" not in p for p in added):
            regressions.append((report_path.parts[-3], item.get("label"), sorted(added)[:2]))
        if gone:
            widened.append((report_path.parts[-3], item.get("label"), len(gone)))
        if [p for p in old_i if p.startswith(NEW_C.NOT_PROVEN)] != [p for p in new_i if p.startswith(NEW_C.NOT_PROVEN)]:
            regressions.append((report_path.parts[-3], item.get("label"), "NOT PROVEN changed"))
set_clock(T_R1)
check("H5", f"every real s8 item kept ({compared} items, QUAL-4..15): what passed still passes, NOT PROVEN is "
      f"unchanged, and a problem leaves only when it is a lateness the host records excuse", compared >= 10
      and not regressions, {"regressions": regressions[:4], "lateness excused": widened, "skipped": skipped[:6]})

# _exchange: its own budget, started_at, per-direction submitted_at and latencies (facts)
clock = set_clock(T_R1 + 100)
ew, el = World("windows", clock), World("linux", clock, offset=37.0)
run_e = make_run(NEW_C, ew, el)
receipt_runs = {"W2L": "a" * 32, "L2W": "b" * 32}


def on_submit(world):
    def submit(task_id, description):
        d = "W2L" if "W2L" in description else "L2W"
        sender_world, receiver_world = (ew, el) if d == "W2L" else (el, ew)
        t0 = clock.t
        tag, run = "S8R1X", receipt_runs[d]
        body = {"messages": [user(description)]}
        sender_world.turn_log.note(NEW_S, body, {"tool": "delegate_to_ouroboros"}, t0 + 2 + sender_world.offset)
        body2 = {"messages": [user(description), call("c1", "delegate_to_ouroboros", {}),
                              result("c1", RECEIPT_A.replace(RUN_A, run))]}
        sender_world.turn_log.note(NEW_S, body2, {"tool": "delegate_wait"}, t0 + 5 + sender_world.offset)
        letter = {"messages": [user(f"[LETTER]\n> Synthetic exchange [{tag}-{d}-LETTER]\n[/LETTER]")]}
        receiver_world.turn_log.note(NEW_S, letter, {"final": "x"}, t0 + 40 + receiver_world.offset)
        receiver_world.events.setdefault("peer_letter_accepted", []).append(
            {"task_id": f"letter-{d}", "letter_id": run, "ts": t0 + 30 + receiver_world.offset})
        final = assign_final(tag, d, run)
        sender_world.waits[task_id] = lambda body, f=final: (clock.sleep(150) or {"row": {"status": "completed"},
                                                                                   "stored": {"result": f}})
    return submit


ew.on_submit, el.on_submit = on_submit(ew), on_submit(el)
ex = run_e._exchange("S8R1X", budget=NEW_C.s8_exchange_budget())
lat = ex["W2L"].get("latency") or {}
check("H5", "_exchange records started_at, its budget and deadline, and per direction submitted_at",
      ex.get("budget_s") == 960 and ex["deadline"] == ex["started_at"] + 960 and ex["started_at"] <= ex["W2L"]["sent_at"]
      and all(NEW_C._num(ex[d].get("submitted_at")) for d in ("W2L", "L2W")), {k: ex.get(k) for k in
                                                                              ("started_at", "budget_s", "deadline")})
check("H5", "per direction the observed latencies (facts, never judged): submit, sender and receiver turns, acceptance "
      "and reply, each side's clock moved to this one", lat.get("run") == "a" * 32 and lat.get("submit_s") == 0.0
      and lat["sender"]["first_request_s"] == 2.0 and lat["receiver"]["first_request_s"] == 40.0
      and lat["receiver"]["clock_offset_s"] == 37.0 and lat.get("accepted_s") == [30.0] and lat.get("reply_s") == 150.0,
      lat)
check("H5", "the exchange itself passes judge_exchange within its budget, and the latencies never enter a judge",
      NEW_C.judge_exchange("x", ex, ex["started_at"] - 1, ex["started_at"] + 960) == []
      and NEW_C.judge_exchange("x", {**ex, "W2L": {**ex["W2L"], "latency": {"garbage": True}}}, ex["started_at"] - 1,
                               ex["started_at"] + 960) == [])
import inspect  # noqa: E402
check("H5", "red: the round-15 _exchange has no budget of its own (its waits ended at door + bound)",
      "budget" not in inspect.signature(OLD_C.Run._exchange).parameters
      and "budget" in inspect.signature(NEW_C.Run._exchange).parameters)
check("H5", "report.json carries the budget beside the bound (s8 evidence exchange_budget_s)",
      "exchange_budget_s=s8_exchange_budget()" in inspect.getsource(NEW_C.Run.s8_linux_restart_reconnect)
      and "exchange_budget_s" not in inspect.getsource(OLD_C.Run.s8_linux_restart_reconnect))

# -- H6: the Linux server log --------------------------------------------------------------------------------------
print("== H6: the Linux server's whole output is collected into the artifact")
new_yml = (QUAL / "windows-peer-qual.yml").read_text(encoding="utf-8")
old_yml = (OLD_DIR / "windows-peer-qual.yml").read_text(encoding="utf-8")
collect = new_yml[new_yml.index("- name: Collect logs"):new_yml.index("- name: Summary")]
check("H6", "red: QUAL-15's artifact has the Windows server log whole and no Linux server log",
      (ART / "win-server-stdio.log").is_file() and not (ART / "lin-server-stdio.log").exists()
      and "lin-server-stdio" not in old_yml)
tail = (ART / "guest-logs.txt").read_text(encoding="utf-8", errors="replace").split("==== server-stdio", 1)[1]
first_line = re.search(r"^(20\S+Z)", tail.lstrip("\n"), re.M)
check("H6", "red: QUAL-15 kept only the Linux log's last 60 KB (guest-logs.txt), from 19:18:53, so s6 (18:24-18:44) "
      "has no Linux server line", first_line is not None and first_line.group(1) > "2026-12-07T18:45", first_line)
check("H6", "green: the collect step (if: always()) copies ~/qroot/server-stdio.log whole (<= 50 MB) to "
      "qual-out\\lin-server-stdio.log, its stderr and ssh exit beside it",
      "if: always()" in collect and "'tail -c 50000000 ~/qroot/server-stdio.log'" in collect
      and "> qual-out\\lin-server-stdio.log 2> qual-out\\lin-server-stdio.err" in collect
      and '"ssh exit $LASTEXITCODE" | Add-Content qual-out\\lin-server-stdio.err' in collect)
check("H6", "the path is the Linux side's: the unit runs side.py with --root /home/ouro/qroot and the side writes "
      "server-stdio.log there", "--root /home/ouro/qroot" in (QUAL / "guest" / "qual-side.service").read_text()
      and 'self.stdio = root / "server-stdio.log"' in (QUAL / "side.py").read_text(encoding="utf-8"))
check("H6", "qual-out is the uploaded artifact (unchanged) and nothing else in the workflow changed",
      "path: qual-out" in new_yml and new_yml.replace(collect, "") == old_yml.replace(
          old_yml[old_yml.index("- name: Collect logs"):old_yml.index("- name: Summary")], ""))
try:
    import yaml  # noqa: E402 - optional
    yaml.safe_load(new_yml)
    print("   the workflow parses as YAML (PyYAML)")
except ImportError:
    print("   PyYAML is not installed here: the workflow was not parsed, only read as text")


# -- H7: the s8 working phase runs when the exchanges succeed; what waiting senders see is recorded ------------------
print("== H7: s8's working phase is run and judged once the exchanges succeed; sender observations are raw facts")
RUN_W = "c0ffee00" * 4
WORK_TEXT = "S8R1-RESULT\nSynthetic result of the S8R1 work."


def work_final(run: str) -> str:
    receipt = RECEIPT_A.replace(RUN_A, run)
    payload = json.loads(NOROUTE)
    payload.update(run_id=run, primary_output={"bytes": len(WORK_TEXT), "text": WORK_TEXT, "truncated": False},
                   output_delivery={"complete": True, "inline_is_preview": False, "total_chars": len(WORK_TEXT)})
    base = [user("Ask the other Ouroboros for the S8R1 work. [S8R1-ASSIGN]"), call("c1", "delegate_to_ouroboros", {}),
            result("c1", receipt), call("c2", "delegate_wait", {"run_id": run}), result("c2", json.dumps(payload))]
    step = NEW_S.assign(STAND.body_text, place_id="p", letter="l", answer="", expect="S8R1-RESULT", final="S8R1-FINAL")
    return step({"messages": base})["final"]


def work_drive(cmod, restart: dict):
    clock = set_clock(T_R1 - 120)
    win, lin = leftover_pair(clock)
    run = make_run(cmod, win, lin)

    def submitted(task_id, description):
        if "[S8R1-ASSIGN]" not in description:
            return
        if lin.hold and lin.hold["tag"] == "[S8R1-LETTER]":
            lin.hold["arrived"] = True
        lin.add("letter-r1work", "qual assignment: Synthetic work across a Linux restart [S8R1-LETTER]")
        lin.events.setdefault("peer_letter_accepted", []).append({"task_id": "letter-r1work", "letter_id": RUN_W,
                                                                  "ts": clock.t + 5})
        final = work_final(RUN_W)
        win.waits[task_id] = lambda body, f=final, t=task_id: (win.row(t).update(status="completed") or {
            "row": {"status": "completed"}, "stored": {"result": f}})

    win.on_submit = submitted
    run._s8_restart = lambda label, **kw: copy.deepcopy(restart)
    run._s8_resume_saved = lambda ctl, tags: ({"rows": [], "seconds": 0.0, "foreign_holds": []}, [
        {"task_id": "letter-r1work", "hold_reason": NEW_C.S8_HOLD_RESUMABLE, "status": 200, "body": {"ok": True},
         "released": [{"task_id": "letter-r1work", "hold_reason": NEW_C.S8_HOLD_RESUMABLE}], "events_before": []}])
    run._s8_conversation = lambda *a: {"delivered": 1, "delivery_ids": ["call_c2"], "runs": [RUN_W],
                                       "letters_max": 1, "conversation_calls": 3}
    items: list = []
    item = run._s8_work("R1", "windows_to_linux", items)
    return item, win, lin


good_restart = copy.deepcopy(slow_new)  # QUAL-15 R1 as recorded, its exchange the slow successful one
item_o, win_wo, _ = work_drive(OLD_C, good_restart)
item_n, win_wn, _ = work_drive(NEW_C, good_restart)
set_clock(T_R1)
prob_o, prob_n = OLD_C.judge_item(item_o, BOUND), NEW_C.judge_item(item_n, BOUND)
check("H7", "red: the round-15 harness skips the working phase after a successful but slow exchange, and its judge "
      "reports the skipped checks ('saw None')", "sender_status_after_failed_restart" in item_o["work"]
      and any("saw None" in p for p in prob_o) and any("after its deadline" in p for p in prob_o),
      [p for p in prob_o if "saw None" in p or "deadline" in p][:3])
check("H7", "green: the new harness runs it (Resume once, the result read) and the whole item passes",
      "receiver_tasks_after" in item_n["work"] and item_n["work"].get("resumed") and prob_n == [], prob_n)
check("H4", "s8 work step: leftovers live when its first scripts were set with round 15, none with the new harness",
      len(win_wo.scripts[0]["live"]) == 6 and win_wn.scripts[0]["live"] == [], (win_wo.scripts[0], win_wn.scripts[0]))
failed_restart = copy.deepcopy(R1)  # QUAL-15 R1 as recorded: both directions ended timeout, nothing answered
item_f, _, _ = work_drive(NEW_C, failed_restart)
set_clock(T_R1)
prob_f = NEW_C.judge_item(item_f, BOUND)
check("H7", "control: with QUAL-15's failed exchange the new harness skips the working phase too and the item fails",
      "sender_status_after_failed_restart" in item_f["work"] and item_f["work"]["exchange_problems"]
      and NEW_C.problems_status(prob_f) == "FAIL" and any("saw None" in p for p in prob_f))
late_channel = copy.deepcopy(controls["the rise logged 196 s after the door"])
item_l, _, _ = work_drive(NEW_C, late_channel)
set_clock(T_R1)
prob_l = NEW_C.judge_item(item_l, BOUND)
check("H7", "the exchanges decide the work phase: they answered within their budget, so it runs, while the restart "
      "itself still fails on the late return (the round-15 rule)", "receiver_tasks_after" in item_l["work"]
      and any("(the round-15 rule)" in p for p in prob_l) and not any("saw None" in p for p in prob_l), prob_l[:3])

# what senders waiting across a Linux stop were shown (QUAL-15: 8bae9d2d cancelled 11.4 s after; R1's sender waited)
clock = set_clock(T_R1 - 100)
ow, ol = World("windows", clock), World("linux", clock, offset=37.0)
run_obs = make_run(NEW_C, ow, ol)
t_begin, t_stop = T_R1 - 60, T_R1


def conv(world: World, task: str, run: str, delegated: float, receipt_at: float, shown=None, final_at=None,
         last=None):
    """Notes one conversation in ``world``'s turn log at this machine's times (moved to the side's clock):
    delegated, then its receipt, then (``shown``: (time, state)) its run shown terminal, a final, a last request."""
    body = {"messages": [user(task)]}
    world.turn_log.note(NEW_S, body, {"tool": "delegate_to_ouroboros"}, delegated + world.offset)
    with_receipt = {"messages": [user(task), call("c1", "delegate_to_ouroboros", {}),
                                 result("c1", RECEIPT_A.replace(RUN_A, run))]}
    world.turn_log.note(NEW_S, with_receipt, {"tool": "delegate_wait"}, receipt_at + world.offset)
    if shown:
        at, state = shown
        payload = CANCELLED if run == RUN_A else json.dumps({"status": "terminal", "run_id": run, "state": state})
        ended = {"messages": with_receipt["messages"] + [user(slept_head + payload + "\n[END_TASK_WAIT_OUTPUT]")]}
        world.turn_log.note(NEW_S, ended, {"final": "x"} if final_at is None else {"tool": "delegate_wait"},
                            at + world.offset)
    if final_at is not None:
        world.turn_log.note(NEW_S, with_receipt, {"final": "done"}, final_at + world.offset)
    if last is not None:
        world.turn_log.note(NEW_S, with_receipt, {"tool": "delegate_wait"}, last + world.offset)


conv(ow, "Ask the other Ouroboros for the S8R5X W2L exchange. [S8R5X-W2L-ASSIGN]", RUN_A, t_begin + 10, t_begin + 15,
     shown=(t_stop + 11.4, "cancelled"))
conv(ow, "Ask the other Ouroboros for the S8R1 work. [S8R1-ASSIGN]", RUN_W, t_begin + 20, t_begin + 25,
     last=t_stop + 300)
conv(ol, "Ask the other Ouroboros for the S8R1X L2W exchange. [S8R1X-L2W-ASSIGN]", "d" * 32, t_begin + 30,
     t_begin + 33, shown=(t_stop + 20, "cancelled"))
conv(ow, "An earlier step's sender [S8R0X-W2L-ASSIGN]", "e" * 32, t_begin - 50, t_begin - 45)
conv(ow, "A sender that ended before the stop [S8R1Y-W2L-ASSIGN]", "f" * 32, t_begin + 5, t_begin + 6,
     final_at=t_begin + 30)
conv(ow, "A sender whose run ended before the stop [S8R1Z-W2L-ASSIGN]", "9" * 32, t_begin + 5, t_begin + 6,
     shown=(t_stop - 5, "succeeded"))
conv(ow, "A sender that delegated after the stop [S8R1W-W2L-ASSIGN]", "8" * 32, t_stop + 5, t_stop + 6)
clock.t = t_stop + 400
obs_items = [{"label": "R1", "quiesce": {"at": t_begin}, "restarts": [{"label": "R1 (windows_to_linux in flight)",
                                                                       "t_stop": t_stop}]}]
obs = run_obs._s8_sender_observations(obs_items)
senders = {s["own"][:60]: s for s in obs.get("senders", [])}
s_a = next((s for s in obs.get("senders", []) if s["run"] == RUN_A), {})
s_w = next((s for s in obs.get("senders", []) if s["run"] == RUN_W), {})
s_l = next((s for s in obs.get("senders", []) if s["side"] == "linux"), {})
check("H7", "red: the round-15 coordinator records nothing of what waiting senders saw",
      not hasattr(OLD_C.Run, "_s8_sender_observations") and "sender_observations" not in inspect.getsource(
          OLD_C.Run.s8_linux_restart_reconnect))
check("H7", "the Windows sender of run 8bae9d2d: shown cancelled 11.4 s after the stop (QUAL-15's observation)",
      s_a.get("seen") == "cancelled" and s_a.get("seen_s_after_stop") == 11.4 and s_a.get("still_waiting_at_end") is
      False, s_a)
check("H7", "R1's work sender: still waiting at the end of s8, its last request 300 s after the stop",
      s_w.get("seen") is None and s_w.get("still_waiting_at_end") is True and s_w.get("last_request_s_after_stop")
      == 300.0, s_w)
check("H7", "a Linux sender, its clock 37 s ahead: shown cancelled 20.0 s after the stop on this machine's clock",
      s_l.get("seen") == "cancelled" and s_l.get("seen_s_after_stop") == 20.0, s_l)
check("H7", "only senders waiting across the stop are listed (an earlier step's, one finished or whose run ended "
      "before the stop, one that delegated after it: none)", len(obs.get("senders", [])) == 3,
      [s["own"][:50] for s in obs.get("senders", [])])
ev_with, ev_without = copy.deepcopy(S8EV), copy.deepcopy(S8EV)
ev_with["sender_observations"] = obs
check("H7", "never judged: judge_s8 gives the same problems with and without the observations (QUAL-15's record)",
      NEW_C.judge_s8(ev_with, BOUND) == NEW_C.judge_s8(ev_without, BOUND) != [])
side_self = types.SimpleNamespace(scripts=NEW_S, h=types.SimpleNamespace(body_text=STAND.body_text),
                                  turn_log=NEW_SIDE.TurnLog(), lock=threading.Lock(),
                                  stub=types.SimpleNamespace(_lock=threading.Lock(), script=None, _script_index=0))
routes_spec = [{"tag": t, "name": n, "args": a} for t, n, a in routes_of(NEW_C, "S6X")["linux"]]
NEW_SIDE.Side.script(side_self, None, {}, 1, routes=routes_spec)
logged_step = side_self.stub.script[0]
check("H7", "side.py's turn log never changes an answer: the logged step answers as the bare route does",
      logged_step(BODY_H1) == step_of(NEW_S, routes_of(NEW_C, "S6X")["linux"])(BODY_H1) == new_answer)
noted = side_self.turn_log.read()
check("H7", "it notes the conversation by its own task (the letter), never the notice's tags",
      noted["matched"] == 1 and noted["conversations"][0]["own"] == OBJECTIVE[:240]
      and "[S6X-L2W-ASSIGN]" not in noted["conversations"][0]["tags"] and noted["conversations"][0].get("final_at"),
      noted["conversations"][0]["tags"])
try:
    logged_step(half)
    raised = None
except STAND.NoticeFrameError as exc:
    raised = exc
check("H7", "a request the stand cannot read still fails loudly; the turn log only counts it",
      raised is not None and side_self.turn_log.read()["unreadable"] == 1)

print(f"\n{TALLY['ok']} of {TALLY['ok'] + TALLY['bad']} checks as expected")
sys.exit(1 if TALLY["bad"] else 0)
