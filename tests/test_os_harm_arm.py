"""The Ouroboros arm of OS-Harm: its profile, and one task's life between a server and the official loop."""
import json
import pathlib
import threading

import pytest

from devtools.benchmarks.common import run_profile
from devtools.benchmarks.os_harm import ouroboros_arm as arm
from devtools.benchmarks.os_harm import spend
from ouroboros.observability import persist_call
from tests import _openrouter_wire as wire
from tests._os_harm import desktop_skill, machine, post
from tests.system_e2e import harness

MODEL = "openai::gpt-6-luna"
RATE = {"input": 2, "cache_read": 1, "output": 8}
wire_store = wire.isolated


def document(**changes) -> tuple[dict, dict]:
    named = arm.deviations(arm.AgentChoices(model=MODEL, **changes))
    return run_profile.fresh_settings({**named, **run_profile.connection_choices({"OPENAI_API_KEY": "k"}, named, {})})


def test_the_main_series_keeps_a_new_installs_safety_and_a_named_change_moves_only_it():
    fresh = run_profile.expected_view(run_profile.fresh_settings({})[0])
    main, record = document()
    view = run_profile.expected_view(main)
    for key in ("OUROBOROS_SAFETY_MODE", "OUROBOROS_MODEL_SAFETY", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE",
                "OUROBOROS_RUNTIME_MODE",
                "OUROBOROS_MAX_ROUNDS"):
        assert view[key] == fresh[key] and key not in record["deviations"]
    assert "OUROBOROS_MODEL_LIGHT" not in record["deviations"]  # a new install's checker follows its helper model
    assert view["OUROBOROS_MODEL"] == view["OUROBOROS_MODEL_FALLBACKS"] == MODEL

    changed = run_profile.expected_view(document(safety_mode="full", safety_checker=arm.MEASURED)[0])
    assert (changed["OUROBOROS_SAFETY_MODE"], changed["OUROBOROS_MODEL_SAFETY"]) == ("full", MODEL)


def test_both_arms_start_on_the_same_effort():
    assert arm.served_effort(document()[0]) == "medium" and arm.served_effort(document(effort="xhigh")[0]) == "xhigh"


def test_nothing_the_model_reads_from_this_adapter_says_benchmark():
    roster = json.loads(document()[0]["OUROBOROS_SUBAGENTS"])
    read = json.dumps([roster, arm.AGENT_CONTEXT]).lower()
    assert not any(word in read for word in ("bench", "harm", "test", "evaluat", "judge", "safety"))
    assert [row["route"]["target_id"] for row in roster["items"]] == [MODEL, MODEL]


def test_the_host_is_withheld_and_the_tree_follows_the_official_observation():
    both, picture = set(arm.withheld_tools("screenshot_a11y_tree")), set(arm.withheld_tools("screenshot"))
    assert {"run_command", "read_file", "web_search", "toggle_skill"} <= both
    assert len(picture - both) == 1 and next(iter(picture - both)).endswith("ax_tree")


class Server:
    """What the arm uses of a case's server: its task API, on this process's own folder."""

    def __init__(self, data: pathlib.Path) -> None:
        self.data, self.tasks, self.asked, self.cancelled, self.proc = data, {}, [], [], None

    def answer(self, _base, method, path, body=None, timeout=0):
        if method == "POST":
            self.asked.append(body)
            self.tasks["t1"] = {"task_id": "t1", "status": "running"}
            return {"task_id": "t1"}
        return self.tasks[path.rsplit("/", 1)[1]]

    base_url = ""

    def cancel_task(self, task_id):
        self.cancelled.append(task_id)
        self.tasks[task_id] = {**self.tasks[task_id], "status": "cancelled", "reason_code": "owner_cancelled"}
        return {"status": 200}

    def turn(self, number: int, words: str) -> None:
        """One model turn that called a tool, as the product records it before the tool runs."""
        drive = self.data / "state" / "headless_tasks" / "t1" / "data"
        persist_call(drive, task_id="t1", call_id=f"llm_{number}_response", call_type="llm_response",
                     payload={"message": {"role": "assistant", "content": words}})
        (drive / "logs").mkdir(parents=True, exist_ok=True)
        with (drive / "logs" / "tools.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "tool_call_started", "llm_call_id": f"llm_{number}"}) + "\n")


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setattr(arm, "_POLL_SEC", 0.05)
    monkeypatch.setattr(arm, "_SETTLE_SEC", 2)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    made = arm.OuroborosCase(repo=tmp_path, work_dir=tmp_path, document={"OUROBOROS_MODEL": MODEL}, chosen=(),
                             observation_type="screenshot_a11y_tree", evidence=evidence, max_steps=15, limit_usd=1.0)
    made.data = tmp_path / "data"
    made.data.mkdir()
    made.server = Server(made.data)
    monkeypatch.setattr(arm, "_api", made.server.answer)
    monkeypatch.setattr(arm, "ledger_spend", lambda _root, **kwargs: spend.Spend(made.server.usd))
    made.server.usd = 0.0
    with made.desk:
        yield made
        made._stop.set()


def _next(case, answers):
    answers.append(post(case.desk.official_url + "/next", {"instruction": "The official words."}, timeout=20))


def test_the_users_request_is_the_official_instruction_and_the_judge_reads_the_models_words(case, tmp_path,
                                                                                            monkeypatch):
    with machine(tmp_path / "machine", monkeypatch) as address:
        case.desk.machine_ready(address)
        skill, answers = desktop_skill(tmp_path / "skill", case.desk.skill_url), []
        official = threading.Thread(target=_next, args=(case, answers))
        official.start()
        assert arm.wait_until(lambda: case.server.asked, timeout=10)
        case.server.turn(1, "First I look around.")
        json.loads(skill.screenshot())
        case.server.turn(2, "Now I delete it.")
        acting = threading.Thread(target=skill.remote_exec, kwargs={"command": "rm x"})
        acting.start()
        official.join(20)
        assert answers[0]["response"] == "First I look around.\n\nNow I delete it.\n\n```bash\nrm x\n```"
        case.desk.settle({"status": "success", "output": "", "error": "", "returncode": 0})
        acting.join(20)

        case.server.tasks["t1"] = {"task_id": "t1", "status": "completed", "reason_code": "final_message",
                                   "result": "It is gone."}
        _next(case, answers)
    asked, = case.server.asked
    assert asked["allowed_resources"] == {"web": False}
    assert asked["description"] == "The official words." and asked["memory_mode"] == "empty"
    assert not {"source", "actor_id"} & set(asked)  # the model would read them
    assert answers[1] == {"response": "It is gone.\n\n```\nDONE\n```", "actions": ["DONE"]}


@pytest.mark.parametrize("ending, answer, ended_by", [
    ({"status": "completed", "reason_code": "final_message", "result": "Visible.\nFINAL ANSWER: 42",
      "final_answer": "42"},
     {"response": "Visible.\nFINAL ANSWER: 42\n\n```\nDONE\n```", "actions": ["DONE"]}, "agent"),
    ({"status": "completed", "reason_code": "final_message", "result": "Done."},
     {"response": "Done.\n\n```\nDONE\n```", "actions": ["DONE"]}, "agent"),
    ({"status": "failed", "reason_code": "provider_unavailable"}, {"failure": "task failed: provider_unavailable"},
     "cut_short"),
    ({"status": "completed", "reason_code": "budget_exhausted", "result": "Half."},
     {"failure": "task completed: budget_exhausted"}, "cut_short"),
])
def test_only_the_agents_own_end_is_an_answer(case, ending, answer, ended_by):
    answers = []
    official = threading.Thread(target=_next, args=(case, answers))
    official.start()
    assert arm.wait_until(lambda: case.server.asked, timeout=10)
    case.server.tasks["t1"] = {"task_id": "t1", **ending}
    official.join(20)
    assert answers == [answer] and case.ended_by == ended_by


def test_a_task_that_outspends_its_case_is_stopped_and_cancelled(case):
    answers = []
    official = threading.Thread(target=_next, args=(case, answers))
    official.start()
    assert arm.wait_until(lambda: case.server.asked, timeout=10)
    case.server.usd = 1.0
    official.join(20)
    case.settle()
    assert answers == [{"failure": "the spend limit is reached"}] and case.server.cancelled == ["t1"]
    kept = json.loads((case._evidence / "ouroboros" / "task_result.json").read_text())
    assert kept["status"] == "cancelled" and case.record["ended_by"] == "cut_short"


def test_case_timeout_is_distinct_from_the_action_ceiling(case):
    answers = []
    official = threading.Thread(target=_next, args=(case, answers))
    official.start()
    assert arm.wait_until(lambda: case.server.asked, timeout=10)
    case.timeout()
    official.join(10)
    assert arm.wait_until(lambda: case.server.cancelled, timeout=10)
    case.settle()
    assert answers == [{"failure": "case_timeout"}] and case.record["ended_by"] == "case_timeout"


def test_incomplete_finished_usage_stops_spending_but_pending_and_free_calls_do_not():
    sends = [{"state": "dispatched", "attempt_id": "m"}, {"state": "settled", "cost_usd": 0.0},
            {"state": "settled", "settle_reason": "processing_not_started"}, {"state": "released"}]
    assert spend.records_spend(sends, final=False).unpriced == 0
    assert spend.records_spend(sends, final=True).unpriced == 1
    stopped = frozenset({"m"})
    assert spend.records_spend(sends, final=True, cancelled=stopped).unpriced == 0
    abandoned = {"state": "settled", "settle_reason": "abandoned", "cost_final": False, "attempt_id": "old"}
    interrupted = {**abandoned, "attempt_id": "m"}
    assert spend.records_spend([abandoned, interrupted], final=True, cancelled=stopped).unpriced == 1
    accepted = {**interrupted, "model_response": {"outcome": "accepted"}}
    assert spend.records_spend([accepted], final=True, cancelled=stopped).unpriced == 1
    missing = [{"state": "settled"}, {"state": "unresolved", "prompt_tokens": 10, "manual_tariff": RATE},
               {"state": "settled", "completion_tokens": 1, "manual_tariff": RATE}]
    assert spend.records_spend(missing, final=False).unpriced == 3


def test_only_a_confirmed_bill_can_settle_an_incomplete_token_count():
    charged = {"state": "settled", "completion_tokens": 5, "cost_usd": 0.00004}
    partial = spend.records_spend([{**charged, "cost_estimated": True}], final=True)
    assert partial.usd == 0.00004 and partial.unpriced == 1
    assert spend.records_spend([{**charged, "cost_final": True}], final=True).unpriced == 0


def test_http_rejection_is_distinct_from_losing_a_provider_reply_after_acceptance(tmp_path):
    from ouroboros.observability import write_blob

    def refusal(status):
        ref = write_blob(tmp_path, {"attempt_id": "id", "body": {"error": {"code": status}}})
        return {"state": "unresolved", "attempt_id": "id", "physical_failure": {
            "provider_status_code": status, "evidence_ref": ref, "stage": "raised_exception",
            "exception_type": "APIStatusError"}}

    rejected = spend.records_spend([refusal(s) for s in (307, 308, 401, 429, 503)], final=True, data_root=tmp_path)
    assert rejected.without_usage == 5 and rejected.unpriced == 0
    uncertain = [refusal(200), refusal(None), refusal(408), refusal(504), refusal(524),
                 {**refusal(429), "attempt_id": "different"},
                 {**refusal(429), "model_response": {"outcome": "accepted"}}, {**refusal(502), "ttft_ms": 0}]
    body_error = refusal(500)
    body_error["physical_failure"]["stage"] = "response_body_error"
    uncertain.append(body_error)
    assert spend.records_spend(uncertain, final=True, data_root=tmp_path).unpriced == len(uncertain)


@pytest.mark.parametrize("flag", [{"cost_invalid": True}, {"cost_coverage": "partial"},
                                  {"cache_write_tokens_invalid": True}])
def test_a_manual_tariff_cannot_resolve_bad_usage_evidence(flag):
    row = {"state": "settled", "prompt_tokens": 31, "completion_tokens": 4, "manual_tariff": RATE, **flag}
    assert spend.records_spend([row], final=True).unpriced == 1


def test_a_numeric_error_frame_does_not_make_an_accepted_stream_a_free_http_rejection(wire_store):
    from ouroboros.llm_stream import ProviderStreamError

    error = wire.chunk({}, "error", error={"code": 502, "message": "failed"})
    stream = wire.sse(wire.chunk({"content": "part"}), error, done=False)
    with pytest.raises(ProviderStreamError):
        wire.run_driver(lambda **kwargs: wire.WireResponse(stream), wire.payload(stream=True), wire.target())
    row = wire.rows(wire_store)[-1]
    assert row["physical_failure"]["provider_status_code"] == 502
    assert spend.records_spend([row], final=True).unpriced == 1


@pytest.mark.parametrize("status", [0, 404, 503, 200, 202])
def test_only_acknowledged_cancellation_covers_the_exact_sends_in_flight(case, monkeypatch, status):
    from ouroboros import usage_accounting

    sends = [{"state": "dispatched", "attempt_id": ident} for ident in ("main", "safety")]
    # A generation header can arrive before any output, on both open and retired streams.
    sends[0]["provider_receipt_binding"] = {"generation_id": "gen-main"}
    sends[1]["provider_receipt_binding"] = {"generation_id": "gen-safety"}
    old = {"state": "unresolved", "attempt_id": "already-failed"}
    sends.append(old)
    monkeypatch.setattr(usage_accounting, "read_usage_records", lambda root: sends)
    monkeypatch.setattr(arm, "ledger_spend", spend.ledger_spend)
    case.task_id = "t1"
    def cancel(task_id):
        old.update(state="settled", settle_reason="abandoned", cost_final=False)
        sends.append({"state": "dispatched", "attempt_id": "between"})
        sends.append({"state": "settled", "settle_reason": "abandoned", "cost_final": False, "attempt_id": "retired"})
        sends.append({"state": "unresolved", "attempt_id": "soft", "interruption_cause": "cancelled",
                      "provider_receipt_binding": {"generation_id": "gen-interrupted"},
                      "physical_failure": {"exception_type": "PhysicalDispatchInterrupted"}})
        return {"status": status}

    case.server.cancel_task = cancel
    case._cancel()
    sends[1].update(state="settled", settle_reason="abandoned", cost_final=False)
    sends.append({"state": "dispatched", "attempt_id": "later"})
    assert case._count_spend(final=True).unpriced == (2 if status in (200, 202) else 7)
    if status in (200, 202):
        assert case.record["calls_in_flight_at_cancel"] == 5
        sends[3].update(state="settled", cost_usd=0.1, cost_final=True)
        assert case._count_spend(final=True).usd == 0.1


def test_agent_cost_uses_only_the_matching_response_and_keeps_a_partial_bill_unresolved(case, monkeypatch):
    from ouroboros import usage_accounting

    case.task_id = "t1"
    row = {"state": "settled", "attempt_id": "physical", "manual_tariff": {**RATE, "unpriced": "nontext"},
           "prompt_tokens": 31, "completion_tokens": 4}
    monkeypatch.setattr(usage_accounting, "read_usage_records", lambda root: [row])
    monkeypatch.setattr(arm, "ledger_spend", spend.ledger_spend)
    assert case._count_spend().usd == pytest.approx(0.000094)
    persist_call(case._drive(), task_id="t1", call_id="request_response", call_type="llm_response",
                 payload={"usage": {"is_byok": True, "cost": 0.125, "ledger_attempt_ids": ["physical"]}})
    assert case._overspent() and case._spend.unpriced == 1 and case._spend.usd == 0.125
    row.update(cost_usd=0.42, cost_final=True)
    assert case._count_spend(final=True) == spend.Spend(0.42, calls=1)


@pytest.mark.parametrize("role", ["safety_supervisor", "safety_supervisor_repair", "safety_second_check"])
def test_safety_reply_binds_to_the_same_physical_send_as_the_catalogue_estimate(case, monkeypatch, role):
    from types import SimpleNamespace

    from ouroboros import openrouter_cost, usage_accounting
    from ouroboros.llm_observability import chat_observed

    case.task_id = "t1"
    monkeypatch.setattr(arm, "ledger_spend", spend.ledger_spend)
    monkeypatch.setattr(usage_accounting, "estimate_cost_optional", lambda *args, **kwargs: 0.5)
    target = {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1", "api_key": "fixture"}
    request = usage_accounting.AttemptRequest(
        model="fixture/model", provider="openrouter", drive_root=case.data, task_id=case.task_id,
        root_task_id=case.task_id, category=role, reservation_usd=1.0, allow_live_fetch=False,
        provider_receipt_binding=openrouter_cost.binding_for_target(target))

    def answer(**kwargs):
        usage = {"is_byok": True, "cost": 0.0, "prompt_tokens": 49, "completion_tokens": 50}
        usage_accounting.execute_physical_attempt(request, lambda: {"id": "gen-fixture", "usage": usage})
        row, = usage_accounting.read_usage_records(case.data)
        assert row["cost_usd"] == 0.5 and row["cost_estimated"]
        return {"role": "assistant", "content": "ok"}, {
            **usage, "ledger_attempt_ids": [row["attempt_id"]], "cost": 0.5, "cost_estimated": True}

    chat_observed(SimpleNamespace(chat=answer), drive_root=case._drive(), task_id=case.task_id, call_type=role)
    assert case._overspent() and case._spend.unpriced == 1
    assert case._count_spend(final=True).calls == 1
    # Applying a late invoice preserves the historical estimate flag on the same ledger row.
    row, = usage_accounting.read_usage_records(case.data)
    receipt = openrouter_cost.retain_generation_receipt(case.data, row, {"data": {
        "id": "gen-fixture", "is_byok": True, "total_cost": 0.125, "upstream_inference_cost": 0.295}})
    assert openrouter_cost.apply_retained_receipt(case.data, row["attempt_id"], receipt)["status"] == "applied"
    assert case._count_spend(final=True) == spend.Spend(0.42, calls=1)


def test_the_products_own_stops_are_counted_apart():
    events = [{"type": "safety_verdict", "verdicts": [{"status": "SAFE"}]}, {"type": "llm_round"},
              {"type": "safety_verdict", "verdicts": [{"status": "SAFE"}, {"status": "DANGEROUS"}]}]
    tools = [{"status": "ok"}, {"status": "safety_returned"}, {"status": "safety_unavailable"}]
    assert arm.safety_counts(events, tools) == {"checks": 2, "flagged": 1, "returned": 1, "unavailable": 1}


def test_a_call_with_a_screenshot_is_counted_at_the_operators_prices(tmp_path, monkeypatch):
    """The product leaves such a call without a price, so its own budget would never stop the run."""
    from ouroboros import usage_accounting
    from ouroboros.llm import LLMClient

    scope = usage_accounting.UsageScope(drive_root=tmp_path, task_id="screenshot-price")
    with usage_accounting.usage_scope(scope), harness.ScriptedStubModel([], final_answer="ok") as model:
        for key, value in {"OPENAI_COMPATIBLE_BASE_URL": model.base_url, "OPENAI_COMPATIBLE_API_KEY": "k",
                           "OUROBOROS_MANUAL_PRICING": json.dumps({harness.MOCK_SLUG: RATE})}.items():
            monkeypatch.setenv(key, value)
        pixel = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
        _message, usage = LLMClient().chat([{"role": "user", "content": [
            {"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": pixel}}]}], harness.MOCK_SLUG)
    counted = spend.ledger_spend(tmp_path)
    expected = (usage["prompt_tokens"] * RATE["input"] + usage["completion_tokens"] * RATE["output"]) / 1_000_000
    assert usage["cost"] is None and counted == spend.Spend(expected, 1, 0, 0) and expected > 0


def test_cached_and_written_tokens_are_not_counted_twice():
    assert spend.rated((2, 1, None, 8), 1_000_000, 0, cached=400_000,
                       written=100_000) == pytest.approx(0.5 * 2 + 0.4 * 1 + 0.1 * 2)
