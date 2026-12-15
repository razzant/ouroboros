"""Auto (``ouroboros/auto_route.py``): one opt-in, no-tools judgment picks a new unpinned Main request's model, from two
tiers or, where the owner saved a Simple model, three.

The evaluator is a fake transport that records exactly what it was sent: the contract is in those bytes, in the one
durable lead, and in every request that must never reach it.
"""
from __future__ import annotations

import copy
import json
import queue
import types

import pytest

from ouroboros import auto_route, config
from ouroboros.auto_route import AUTO_ROUTE_KEY, choose_lead, normalize_auto_route
from ouroboros.usage_accounting import UsageScope, current_usage_scope, usage_scope
from tests._task_settings_helpers import isolated_runtime, save_owner  # noqa: F401 -- the shared isolated root

JUDGE, SOL, ASTRA = "claudexor::grok=grok-4.7", "claudexor::codex=gpt-6.2-sol", "claudexor::codex=gpt-6.3-astra"
ON = {"enabled": True, "evaluator": JUDGE, "routine": SOL, "complex": ASTRA}
TERRA = "claudexor::codex=gpt-6.1-terra"
THREE = {**ON, "simple": TERRA}  # the optional third tier
MAIN = {"source": "main"}
HELD = {"source": "main", "no_priced_fallback": True}  # nothing judged the request: Main, and no paid way out of it
PRICED = "openai::gpt-6.1-terra"
WORDS = "Rename the report file and tell me when it is done."
ACCOUNTS = "OUROBOROS_MODEL_ACCOUNTS"
SONNET = "anthropic@work::claude-sonnet-5-5"  # a metered evaluator, on a connection the owner named
METERED = {**ON, "evaluator": SONNET}
KEY = {"kind": "anthropic", "name": "work", "api_key": "test-key-not-real"}


class Evaluator:
    """The only two things Auto may ask of a client: which raw sources exist, and one chat."""

    def __init__(self, reply="routine", sources=("codex", "grok"), during=None):
        self.reply, self.sources, self.during, self.calls = reply, sources, during, []

    def claudexor_model_sources(self):
        return {"sources": [{"id": source} for source in self.sources]}

    def chat(self, **kwargs):
        self.calls.append({**kwargs, "scope": current_usage_scope()})
        if self.during:
            self.during()
        if isinstance(self.reply, Exception):
            raise self.reply
        return {"role": "assistant", "content": self.reply}, {}


def request(**changes):
    metadata = {"lead": dict(MAIN), "work_kind": "owner", "started_recipient": {"task_id": "turn"},
                **changes.pop("metadata", {})}
    return {"id": "turn", "type": "task", "chat_id": 1, "_is_direct_chat": True, "text": WORDS,
            "origin_message_text": WORDS, "metadata": metadata, **changes}


@pytest.fixture
def turn(isolated_runtime, monkeypatch):  # noqa: F811 -- the imported fixture, used by name
    from ouroboros.task_results import load_task_result, write_task_result

    root = isolated_runtime
    monkeypatch.setenv(AUTO_ROUTE_KEY, json.dumps(ON))
    save_owner({"OUROBOROS_MODEL": ASTRA})  # a subscription Main; a test of a priced one says so

    def run(task=None, llm=None, *, stored=True):
        task, llm = task or request(), llm or Evaluator()
        if stored:
            write_task_result(root, task["id"], "running", result="Task is starting.", chat_id=1)
        agent = types.SimpleNamespace(
            llm=llm, _event_queue=queue.Queue(),
            env=types.SimpleNamespace(drive_root=root, drive_path=lambda name: root / name))
        with usage_scope(UsageScope(drive_root=root, task_id=task["id"], root_task_id=task["id"], category="task")):
            choose_lead(agent, task)
        log = root / "logs" / "events.jsonl"
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
        return types.SimpleNamespace(
            task=task, llm=llm, lead=task["metadata"].get("lead"), stored=load_task_result(root, task["id"]) or {},
            frames=list(agent._event_queue.queue), rows=[row for row in rows if row.get("type") == "auto_route"])

    run.root = root
    return run


# --- the setting ---------------------------------------------------------------------------------------

def test_auto_ships_off_and_an_object_or_its_text_is_one_canonical_choice():
    assert config.SETTINGS_DEFAULTS[AUTO_ROUTE_KEY] == "{}"
    assert normalize_auto_route(None) == normalize_auto_route("") == normalize_auto_route("{}") == ({}, "{}")
    choice, text = normalize_auto_route({**ON, "evaluator": f" {JUDGE} "})
    assert choice == ON and json.loads(text) == ON
    assert normalize_auto_route(text) == (ON, text)
    assert json.loads(config.coerce_settings_raw({AUTO_ROUTE_KEY: ON})[AUTO_ROUTE_KEY]) == ON
    assert normalize_auto_route({"enabled": False, "routine": SOL})[0] == {"enabled": False, "routine": SOL}


def test_simple_is_optional_and_an_empty_one_is_the_two_tiers_as_before():
    assert normalize_auto_route(THREE)[0] == THREE and json.loads(normalize_auto_route(THREE)[1]) == THREE
    assert normalize_auto_route({**ON, "simple": ""}) == normalize_auto_route({**ON, "simple": None}) == normalize_auto_route(ON)
    assert normalize_auto_route({"enabled": False, "simple": TERRA})[0] == {"enabled": False, "simple": TERRA}


@pytest.mark.parametrize("route,canonical", [
    ("x-ai/grok-4.7", "x-ai/grok-4.7"), ("openrouter::x-ai/grok-4.7", "x-ai/grok-4.7"),
    ("openrouter@work::openai/gpt-6-luna", "openrouter@work::openai/gpt-6-luna"), ("openai::gpt-6-luna", "openai::gpt-6-luna"),
    ("anthropic@default::claude-sonnet-5-5", "anthropic::claude-sonnet-5-5")])
def test_the_evaluator_may_be_any_exact_model_of_an_api_connection_and_an_answer_never(route, canonical):
    assert normalize_auto_route({**ON, "evaluator": route})[0] == {**ON, "evaluator": canonical}
    for field in ("simple", "routine", "complex"):
        with pytest.raises(ValueError, match=f"{AUTO_ROUTE_KEY}.{field}"):
            normalize_auto_route({**ON, field: route})


def test_the_evaluator_alone_may_be_sonnet_on_a_named_anthropic_key():
    assert normalize_auto_route({**ON, "evaluator": f" {SONNET} "})[0] == METERED
    assert normalize_auto_route(json.dumps(METERED)) == (METERED, normalize_auto_route(METERED)[1])
    assert normalize_auto_route({"enabled": False, "evaluator": SONNET})[0] == {"enabled": False, "evaluator": SONNET}


@pytest.mark.parametrize("bad", [
    {**ON, "evaluator": "openrouter/auto"}, {**ON, "evaluator": "openrouter@work::openrouter/auto"},  # it picks the paid model
    {**ON, "evaluator": "anthopic::claude-sonnet-5-5"}, {**ON, "evaluator": "grok-4.7"},  # never a silent OpenRouter id
    {**ON, "evaluator": "anthropic@Work Key::claude-sonnet-5-5"}, {**ON, "evaluator": f"{SONNET} (local)"},
    {**ON, "routine": SONNET}, {**ON, "complex": SONNET}, {**ON, "simple": SONNET},  # an answer is never metered
    "not json", "[]", [], {**ON, "enabled": "true"}, {**ON, "enabled": 1}, {**ON, "fallback": SOL},
    {key: value for key, value in ON.items() if key != "complex"},
    {**ON, "routine": ""}, {**ON, "routine": ["claudexor::codex=x"]},
    {**ON, "evaluator": "claudexor@lab::grok=grok-4.7"},  # another computer's engine
    {**ON, "complex": "claudexor::codex"}, {**ON, "complex": f"{ASTRA} (local)"},
    {"enabled": False, "evaluator": "openrouter/free"},
    {**ON, "simple": PRICED}, {**ON, "simple": "claudexor@lab::codex=gpt-6.1-terra"}, {**ON, "simple": ["x"]},
])
def test_only_this_engines_subscriptions_or_the_one_metered_evaluator_make_a_choice(bad, monkeypatch):
    with pytest.raises(ValueError, match=AUTO_ROUTE_KEY):
        normalize_auto_route(bad)
    monkeypatch.setenv(AUTO_ROUTE_KEY, bad if isinstance(bad, str) else json.dumps(bad))
    assert auto_route.auto_route_setting() == {}  # a document that says it anyway only reads as off


def test_a_wrong_choice_is_refused_at_the_save_and_nothing_is_written(isolated_runtime):  # noqa: F811
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.settings import api_settings_post

    save_owner({"OUROBOROS_MODEL": SOL})
    before = config.SETTINGS_PATH.read_bytes()
    app = Starlette(routes=[Route("/api/settings", api_settings_post, methods=["POST"])])
    app.state.drive_root = isolated_runtime
    with TestClient(app) as client:
        answer = client.post("/api/settings", json={AUTO_ROUTE_KEY: {**ON, "evaluator": "openrouter/auto"}})
    assert answer.status_code == 400 and answer.json()["code"] == "auto_route_invalid", answer.text
    assert answer.json()["saved"] is False and config.SETTINGS_PATH.read_bytes() == before


# --- the judgment --------------------------------------------------------------------------------------

@pytest.mark.parametrize("reply,model", [("routine", SOL), ("Complex.", ASTRA), ("unclear", ASTRA)])
def test_one_verdict_becomes_the_works_durable_lead(turn, reply, model):
    """Doubt takes the stronger model, and the start stamp of Main's recipient goes with the follow it named."""
    from ouroboros.route_choice import task_lead

    done = turn(llm=Evaluator(reply))
    lead = {"source": "auto", "model": model, "use_local": False}
    assert len(done.llm.calls) == 1
    assert done.lead == done.stored["metadata"]["lead"] == task_lead(done.task["metadata"]) == lead
    assert "started_recipient" not in done.task["metadata"]
    assert done.frames == [{"type": "direct_turn_bound", "task_id": "turn", "task_attempt": 1, "facts": {"lead": lead}}]
    [row] = done.rows
    assert (row["verdict"], row["model"], row["cause"]) == (reply.strip(".").lower(), model, "")
    assert WORDS not in json.dumps(row)
    assert not turn(done.task, done.llm, stored=False).frames and len(done.llm.calls) == 1  # judged once


@pytest.mark.parametrize("reply,model", [("simple", TERRA), ("routine", SOL), ("complex", ASTRA), ("unclear", ASTRA)])
def test_with_a_simple_model_the_evaluator_chooses_among_three_and_doubt_still_takes_complex(turn, monkeypatch, reply, model):
    monkeypatch.setenv(AUTO_ROUTE_KEY, json.dumps(THREE))
    done = turn(llm=Evaluator(reply))
    [call] = done.llm.calls
    instruction = call["messages"][0]["content"]
    assert "which of three models" in instruction and "\nsimple: self-evident and without risk" in instruction
    assert "first simple, routine, complex or unclear, then one of medium, " in instruction
    lead = {"source": "auto", "model": model, "use_local": False}
    assert done.lead == done.stored["metadata"]["lead"] == lead and done.frames[0]["facts"] == {"lead": lead}
    assert (done.rows[0]["verdict"], done.rows[0]["model"]) == (reply, model)


def test_without_a_simple_model_the_evaluator_is_never_offered_one(turn):
    """Two tiers are named, and "simple" there is no usable word."""
    [call] = turn().llm.calls
    instruction = call["messages"][0]["content"]
    assert "which of two models" in instruction and "simple:" not in instruction
    assert "first routine, complex or unclear, then one of medium, " in instruction
    done = turn(request(id="other"), Evaluator("simple"))
    assert done.lead == HELD and not done.frames and done.rows[-1]["cause"] == "verdict_unusable"


def test_the_evaluator_is_sent_this_requests_words_alone_with_no_tools(turn):
    """The composed turn text, the quoted message, file names and the rest of the metadata stay here."""
    secret = "sk-ant-api03-" + "Qw7" * 24
    done = turn(request(
        text="[Reply to: PRIVATE EARLIER MESSAGE]\nUse it.\n[ATTACHMENTS]\npayroll.xlsx", attachments=[{"name": "payroll.xlsx"}],
        origin_message_text=f"Use the key {secret} here.",
        metadata={"reply_reference": {"text": "PRIVATE EARLIER MESSAGE"}, "note": "PRIVATE NOTE"}))
    [call] = done.llm.calls
    sent = json.dumps(call["messages"])
    assert [message["role"] for message in call["messages"]] == ["system", "user"]
    assert "REDACTED" in call["messages"][1]["content"] and secret not in sent
    for private in ("PRIVATE", "payroll.xlsx", "Reply to"):
        assert private not in sent
    assert "not shown: yes. It comes with files or images that are not shown: yes." in call["messages"][0]["content"]
    assert call["tools"] is None and call["model"] == JUDGE and call["model_account_override"] == ""
    assert call["wait_for_resources"] is False and call["timeout"] == auto_route.EVALUATION_SEC
    assert "response_format" not in call  # this transport refuses it before the send
    assert (call["scope"].task_id, call["scope"].category) == ("turn", "auto_route")


UPLOAD = {"origin_message_snapshot": {"source": "web", "attachments": [{"name": "quarterly-report.pdf", "upload": "u1"}]}}
TAIL = "[Attached file: quarterly-report.pdf]"


def test_a_web_uploads_file_names_never_reach_the_evaluator(turn):
    """The composer writes each file's name under the typed words; history strips that exact tail, so does Auto."""
    done = turn(request(origin_message_text=f"{WORDS}\n\n{TAIL}", metadata=UPLOAD))
    [call] = done.llm.calls
    assert "quarterly-report" not in json.dumps(call["messages"]) and WORDS in call["messages"][1]["content"]
    assert "files or images that are not shown: yes" in call["messages"][0]["content"]


@pytest.mark.parametrize("main,lead", [(ASTRA, HELD), (PRICED, {"source": "auto", "model": ASTRA, "use_local": False})])
@pytest.mark.parametrize("words", [TAIL, ""])  # the composer's tail alone; a host placeholder the door left no words for
def test_a_file_without_typed_words_asks_nobody_and_opens_no_paid_answer(turn, main, lead, words):
    save_owner({"OUROBOROS_MODEL": main})
    done = turn(request(origin_message_text=words, metadata=UPLOAD))
    assert not done.llm.calls and done.lead == done.stored["metadata"]["lead"] == lead
    assert done.rows[0]["cause"] == "no_typed_words"


def test_masking_that_cannot_finish_sends_nothing(turn, monkeypatch):
    from ouroboros.secret_masking import MaskingFailed

    def broken(*_args, **_kwargs):
        raise MaskingFailed("incomplete")

    monkeypatch.setattr("ouroboros.utils.sanitize_tool_result_for_log", broken)
    done = turn()
    assert not done.llm.calls and done.lead == HELD


@pytest.mark.parametrize("sources,simple,cause", [
    (("codex",), "", "evaluator_transport_unavailable"), (("grok",), "", "routine_transport_unavailable"),
    ((), "", "evaluator_transport_unavailable"), (("codex", "grok"), "claudexor::claude=claude-haiku-5-5", "simple_transport_unavailable"),
])
def test_a_source_without_a_raw_model_operation_is_never_reached_another_way(turn, monkeypatch, sources, simple, cause):
    """An Agent Run carries a harness prompt, tools and vendor memory: it is no substitute for the missing transport."""
    from ouroboros.gateways.claudexor import ClaudexorGateway

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Auto started an Agent Run")

    monkeypatch.setattr(ClaudexorGateway, "start_run", forbidden)
    monkeypatch.setenv(AUTO_ROUTE_KEY, json.dumps({**ON, "simple": simple}))
    done = turn(llm=Evaluator(sources=sources))
    assert not done.llm.calls and done.lead == HELD and not done.frames
    assert done.rows[0]["cause"] == cause


@pytest.mark.parametrize("reply", ["", "routine or complex", "simple", "I will rename it now.", TimeoutError("late"),
                                   RuntimeError("quota"), "routine\ncomplex", "routine\n\nhigh", "complex\nroutine"])
def test_no_usable_verdict_leaves_the_work_on_main_after_one_attempt(turn, reply):
    done = turn(llm=Evaluator(reply))
    assert len(done.llm.calls) == 1 and done.lead == done.stored["metadata"]["lead"] == HELD and not done.frames
    assert done.task["metadata"]["started_recipient"] == {"task_id": "turn"}
    assert done.rows[0]["cause"] and not done.rows[0]["model"]


FAILURES = [  # reply, declared sources, how many times the configured evaluator is asked
    (TimeoutError("late"), ("codex", "grok"), 1), ("neither", ("codex", "grok"), 1), ("routine", ("codex",), 0), ("routine", (), 0)]


@pytest.mark.parametrize("reply,sources,asked", FAILURES)
def test_a_failed_judgment_never_opens_a_priced_fallback(turn, reply, sources, asked):
    """Timeout, unusable word or no evaluator: the work follows Main, and its chain keeps no priced row."""
    from ouroboros.loop_routes import fallback_candidates
    from ouroboros.model_slots import task_model_binding
    from ouroboros.route_choice import task_lead

    spare = "claudexor::codex=gpt-6-luna"
    save_owner({"OUROBOROS_MODEL": ASTRA, "OUROBOROS_MODEL_FALLBACKS": f"{PRICED},{spare}"})
    done = turn(llm=Evaluator(reply, sources))
    assert [call["model"] for call in done.llm.calls] == [JUDGE] * asked  # no other evaluator stands in
    assert done.lead == done.stored["metadata"]["lead"] == HELD

    def chain(metadata):
        ctx = types.SimpleNamespace(task_metadata=metadata, primary_route={"model": ASTRA, "role": "main", "use_local": False})
        return [row[0] for row in fallback_candidates(ctx, ASTRA, False, "", None)]

    assert chain(done.task["metadata"]) == chain(done.stored["metadata"]) == [spare]
    assert chain({"lead": MAIN}) == [PRICED, spare]  # work Auto does not judge keeps its owner's whole chain
    assert task_lead(done.task["metadata"]) is None  # a follow still: Main's own account, window and tier
    assert task_model_binding({"task_metadata": done.task["metadata"]})[0] == "main"


@pytest.mark.parametrize("reply,sources,asked", FAILURES)
def test_a_priced_main_is_not_the_fallback_of_a_failed_judgment(turn, reply, sources, asked):
    save_owner({"OUROBOROS_MODEL": PRICED})
    done = turn(llm=Evaluator(reply, sources))
    lead = {"source": "auto", "model": ASTRA, "use_local": False}
    assert [call["model"] for call in done.llm.calls] == [JUDGE] * asked
    assert done.lead == done.stored["metadata"]["lead"] == lead and "started_recipient" not in done.task["metadata"]
    assert [frame["facts"] for frame in done.frames] == [{"lead": lead}]
    assert done.rows[0]["cause"] and (done.rows[0]["verdict"], done.rows[0]["model"]) == ("", ASTRA)


def test_the_spent_budget_gate_prices_the_lead_auto_opens_on_never_a_priced_main(turn, monkeypatch):
    """The gate runs before the judgment; every lead Auto can bind is a subscription, so a spent API budget does not
    refuse the request. Work Auto does not judge is priced as before."""
    from ouroboros import usage_admission

    save_owner({"OUROBOROS_MODEL": PRICED})
    task = request()
    assert usage_admission.task_route(task)[0] == PRICED and usage_admission.task_route(auto_route.gate_work(task))[0] == ASTRA
    priced = []
    monkeypatch.setattr(usage_admission, "needs_paid_admission",
                        lambda work, root: priced.append(usage_admission.task_route(work)[0]) or False)
    usage_admission.start_gate_refuses(task, turn.root, None)
    usage_admission.start_gate_refuses(request(metadata={"project_id": "p1"}), turn.root, None)
    monkeypatch.setenv(AUTO_ROUTE_KEY, json.dumps({**ON, "enabled": False}))
    usage_admission.start_gate_refuses(task, turn.root, None)
    assert priced == [ASTRA, PRICED, PRICED] and task["metadata"]["lead"] == MAIN  # the turn's own row is untouched


def test_a_priced_main_changes_nothing_for_a_verdict_or_while_auto_is_off(turn, monkeypatch):
    save_owner({"OUROBOROS_MODEL": PRICED})
    assert turn(llm=Evaluator("routine")).lead == {"source": "auto", "model": SOL, "use_local": False}
    monkeypatch.setenv(AUTO_ROUTE_KEY, json.dumps({**ON, "enabled": False}))
    assert turn(request(id="other")).lead == MAIN


@pytest.mark.parametrize("reply,model", [("routine", SOL), ("unclear", ASTRA)])
def test_the_metered_evaluator_is_asked_once_on_its_named_key_and_never_answers(turn, monkeypatch, reply, model):
    """The engine needs to declare only the answering models' source; an account pin says nothing of a key."""
    monkeypatch.setenv(AUTO_ROUTE_KEY, json.dumps(METERED))
    save_owner({"OUROBOROS_MODEL": ASTRA, "OUROBOROS_CONNECTIONS": [KEY], ACCOUNTS: json.dumps({"main": "work"})})
    done = turn(llm=Evaluator(reply, sources=("codex",)))
    [call] = done.llm.calls
    assert (call["model"], call["tools"], call["model_account_override"], call["use_local"]) == (SONNET, None, "", False)
    assert call["wait_for_resources"] is False and call["scope"].category == "auto_route"
    assert done.lead == {"source": "auto", "model": model, "use_local": False, "account": "work"}
    assert (done.rows[0]["evaluator"], done.rows[0]["cause"]) == (SONNET, "")


@pytest.mark.parametrize("connections", [
    [], [{**KEY, "enabled": False}], [{**KEY, "api_key": ""}], [{**KEY, "name": "other"}], [{**KEY, "kind": "openrouter"}]])
def test_a_metered_evaluator_without_its_own_key_sends_nothing_and_borrows_no_other(turn, monkeypatch, connections):
    monkeypatch.setenv(AUTO_ROUTE_KEY, json.dumps(METERED))
    save_owner({"OUROBOROS_MODEL": ASTRA, "ANTHROPIC_API_KEY": "test-builtin-not-real", "OUROBOROS_CONNECTIONS": connections})
    done = turn(llm=Evaluator(sources=("codex",)))
    assert not done.llm.calls and done.lead == HELD and not done.frames
    assert done.rows[0]["cause"] == "evaluator_connection_unavailable"


@pytest.mark.parametrize("main,lead", [(ASTRA, HELD), (PRICED, {"source": "auto", "model": ASTRA, "use_local": False})])
def test_a_failed_metered_judgment_opens_no_paid_answer(turn, monkeypatch, main, lead):
    from ouroboros.loop_routes import fallback_candidates

    spare = "claudexor::codex=gpt-6-luna"
    monkeypatch.setenv(AUTO_ROUTE_KEY, json.dumps(METERED))
    save_owner({"OUROBOROS_MODEL": main, "OUROBOROS_CONNECTIONS": [KEY], "OUROBOROS_MODEL_FALLBACKS": f"{SONNET},{PRICED},{spare}"})
    done = turn(llm=Evaluator(TimeoutError("late")))
    assert [call["model"] for call in done.llm.calls] == [SONNET] and done.lead == lead
    role = "lead" if lead["source"] == "auto" else "main"
    ctx = types.SimpleNamespace(task_metadata=done.task["metadata"], primary_route={"model": ASTRA, "role": role, "use_local": False})
    assert [row[0] for row in fallback_candidates(ctx, ASTRA, False, "", None)] == [spare]


# --- the effort recommended with the model ---------------------------------------------------------------

LEVELS = ("low", "medium", "high", "xhigh", "max")


@pytest.fixture
def listed(monkeypatch):
    """What the engine's list says each model takes; a test of another list replaces it."""
    monkeypatch.setattr(auto_route, "_model_efforts", lambda _route, _account: LEVELS)
    for key, value in (("OUROBOROS_EFFORT_MIN", "low"), ("OUROBOROS_EFFORT_TASK", "xhigh"), ("OUROBOROS_EFFORT_MAX", "max")):
        monkeypatch.setenv(key, value)  # the effort range is a next-task key: the process environment holds it


def opens_on(task):
    from ouroboros.agent_dispatch import _initial_effort_for

    return _initial_effort_for(task, "task")


@pytest.mark.parametrize("reply,model,effort", [("routine medium", SOL, "medium"), ("Complex, high.", ASTRA, "high")])
def test_one_reply_names_the_model_and_the_effort_it_opens_on(turn, listed, reply, model, effort):
    done = turn(llm=Evaluator(reply))
    assert len(done.llm.calls) == 1
    assert done.lead == done.stored["metadata"]["lead"] == {"source": "auto", "model": model, "use_local": False, "effort": effort}
    assert opens_on(done.task) == effort and done.rows[0]["effort"] == done.rows[0]["proposed_effort"] == effort
    assert opens_on({**done.task, "reasoning_effort": "max"}) == "max"  # an explicit one comes first


@pytest.mark.parametrize("reply", ["routine", "routine low", "routine none", "routine ultra", "routine deep", "unclear medium", "routine medium2"])
def test_a_missing_unknown_low_or_doubtful_effort_keeps_the_verdict_and_the_ordinary_effort(turn, listed, reply):
    done = turn(llm=Evaluator(reply))
    assert done.lead["source"] == "auto" and "effort" not in done.lead and opens_on(done.task) == "xhigh"


def test_two_verdicts_or_a_sentence_are_still_no_answer(turn, listed):
    for number, reply in enumerate(("routine complex", "routine medium please", "medium routine", "routine (complex)",
                                    "routine [unclear]", "routine/complex", "`routine`, `complex`", "routine2",
                                    "routine-ish", "routine123medium", "routine _complex_", "**routine** __complex__",
                                    "routine [complex](https://example.test)")):
        done = turn(request(id=f"t{number}"), Evaluator(reply))
        assert done.lead == HELD and done.rows[-1]["cause"] == "verdict_unusable"


def test_an_explicit_effort_or_a_model_that_does_not_name_the_level_takes_no_recommendation(turn, listed, monkeypatch):
    assert "effort" not in turn(request(reasoning_effort="max"), Evaluator("routine medium")).lead
    monkeypatch.setattr(auto_route, "_model_efforts", lambda _route, _account: ("low", "high"))
    done = turn(request(id="b"), Evaluator("routine medium"))
    assert "effort" not in done.lead
    assert (done.rows[-1]["proposed_effort"], done.rows[-1]["effort"]) == ("medium", "")  # proposed, not applied

    def unread(_route, _account):
        raise TimeoutError("late")

    monkeypatch.setattr(auto_route, "_model_efforts", unread)
    assert turn(request(id="c"), Evaluator("routine medium")).lead == {"source": "auto", "model": SOL, "use_local": False}


def test_the_offered_efforts_are_the_owners_range_from_medium_up(isolated_runtime, monkeypatch):  # noqa: F811
    def offered(low, high):
        for key, value in (("OUROBOROS_EFFORT_MIN", low), ("OUROBOROS_EFFORT_TASK", high), ("OUROBOROS_EFFORT_MAX", high)):
            monkeypatch.setenv(key, value)
        return auto_route.offered_efforts(ON)

    assert offered("none", "high") == ("medium", "high") and offered("high", "ultra") == ("high", "xhigh", "max")
    assert offered("low", "low") == offered("low", "medium") == ()
    assert auto_route.evaluation_messages(request(), WORDS, ON)[0]["content"].endswith(
        "Return exactly one word: routine, complex or unclear.")


def test_the_recommended_effort_stays_with_its_model_and_never_moves_to_a_fallback(turn, listed):
    from ouroboros.auto_route import elsewhere_effort, kept_effort

    def started():
        ctx = types.SimpleNamespace(task_metadata={"lead": {"source": "auto", "model": SOL, "use_local": False, "effort": "medium"}})
        assert kept_effort(ctx, SOL, "medium") == "medium"
        return ctx

    ctx = started()
    assert elsewhere_effort(ctx, TERRA, "medium") == "xhigh" and elsewhere_effort(ctx, SOL, "medium") == "medium"  # a trial
    assert kept_effort(ctx, TERRA, "medium") == "xhigh"  # adopted
    assert kept_effort(ctx, TERRA, "medium") == "medium"  # chosen later by the mind itself: not read as Auto's again
    assert kept_effort(started(), TERRA, "medium", asked=True) == "medium"  # a switch that names its effort
    plain = types.SimpleNamespace(task_metadata={"lead": MAIN})
    assert kept_effort(plain, TERRA, "medium") == "medium"


# --- the account the owner pinned ------------------------------------------------------------------------

@pytest.mark.parametrize("reply,model", [("routine", SOL), ("complex", ASTRA), ("simple", TERRA)])
def test_mains_pinned_account_stays_with_the_model_auto_chose(turn, monkeypatch, reply, model):
    """The sends of a lead take the engine's own pick of account, so without the pin on its lead the work would leave
    the account its owner pinned Main to."""
    from ouroboros.model_slots import task_model_binding
    from ouroboros.route_choice import lead_snapshot

    monkeypatch.setenv(AUTO_ROUTE_KEY, json.dumps(THREE))
    save_owner({"OUROBOROS_MODEL": ASTRA, ACCOUNTS: json.dumps({"main": "work"})})
    done = turn(llm=Evaluator(reply))
    lead = {"source": "auto", "model": model, "use_local": False, "account": "work"}
    assert done.lead == done.stored["metadata"]["lead"] == lead and done.frames[0]["facts"] == {"lead": lead}
    assert task_model_binding({"task_metadata": done.task["metadata"]}) == ("lead", "work")
    assert lead_snapshot({**lead, "account": ""}) is None  # an unreadable pin is no lead, never an automatic account
    assert "account" not in lead_snapshot({**lead, "source": "owner"})


def test_without_a_pin_the_chosen_model_keeps_the_engines_own_pick(turn):
    from ouroboros.model_slots import task_model_binding

    save_owner({"OUROBOROS_MODEL": ASTRA, ACCOUNTS: json.dumps({"light": "spare"})})
    done = turn()
    assert "account" not in done.lead and task_model_binding({"task_metadata": done.task["metadata"]}) == ("lead", "")


@pytest.mark.parametrize("main,routes", [
    ("claudexor::claude=claude-opus-5-5", {}),  # the pin is another source's
    ("claudexor@lab::codex=gpt-6.3-astra", {}),  # the same source on another computer
    (ASTRA, {"routine": "claudexor::grok=grok-4.7"}),  # one of the two models cannot run on it
    (ASTRA, {"simple": "claudexor::grok=grok-4.7"}),  # nor can the optional third
])
def test_a_pin_that_a_chosen_model_cannot_keep_leaves_the_work_on_main_unjudged(turn, monkeypatch, main, routes):
    monkeypatch.setenv(AUTO_ROUTE_KEY, json.dumps({**ON, **routes}))
    save_owner({"OUROBOROS_MODEL": main, ACCOUNTS: json.dumps({"main": "work"})})
    done = turn()
    assert not done.llm.calls and done.lead == HELD and not done.frames
    assert done.rows[0]["cause"] == "main_account_pinned"


def test_an_account_pinned_during_the_judgment_is_kept(turn):
    save_owner({"OUROBOROS_MODEL": ASTRA})
    done = turn(llm=Evaluator("routine", during=lambda: save_owner(
        {"OUROBOROS_MODEL": ASTRA, ACCOUNTS: json.dumps({"main": "work"})})))
    assert done.lead == {"source": "auto", "model": SOL, "use_local": False, "account": "work"}


@pytest.mark.parametrize("evaluator,light,accounts,account", [
    (JUDGE, JUDGE, {"light": "second"}, "second"),
    ("claudexor::codex=gpt-6-luna", "", {"main": "work"}, "work"),
    ("claudexor::codex=gpt-6-luna", "claudexor::codex=gpt-6-luna", {"light": "spare", "main": "work"}, "spare"),
    (JUDGE, "", {"main": "work"}, ""),  # a pin of another source names no account here
])
def test_the_evaluator_keeps_the_account_pinned_on_its_own_source(turn, monkeypatch, evaluator, light, accounts, account):
    monkeypatch.setenv(AUTO_ROUTE_KEY, json.dumps({**ON, "evaluator": evaluator}))
    save_owner({"OUROBOROS_MODEL": ASTRA, "OUROBOROS_MODEL_LIGHT": light, ACCOUNTS: json.dumps(accounts)})
    [call] = turn().llm.calls
    assert call["model"] == evaluator and call["model_account_override"] == account


# --- who is judged ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("changes", [
    {"metadata": {"lead": {"source": "room", "model": ASTRA, "use_local": False}}},  # the chat's or a room's model
    {"metadata": {"lead": {"source": "owner", "model": ASTRA, "use_local": False}}},
    {"metadata": {"lead": None}},  # an admission that recorded no follow
    {"model": ASTRA}, {"owner_model": {"request_id": "r"}}, {"project_id": "alpha"}, {"chat_id": 6598112},
    {"_is_direct_chat": False}, {"_presence_turn": True}, {"_attempt": 2}, {"_working_recovery": {}},
    {"timeout_retry_from": "older"}, {"original_task_id": "older"}, {"type": "deep_self_review"},
    {"admission_author": {"late_report_ref": {"id": "x"}}}, {"origin_message_text": ""},
    {"metadata": {"work_kind": "consciousness"}}, {"metadata": {"late_answer": {"quiz_id": "q"}}},
    {"metadata": {"card_press": {"card_id": "c"}}}, {"metadata": {"model_role": "light"}},
    {"metadata": {"execution_transport": "realtime"}}, {"metadata": {"delegation_role": "subagent"}},
])
def test_pins_continuations_and_other_rooms_are_never_judged(turn, changes):
    task = request(**copy.deepcopy(changes))
    before = copy.deepcopy(task)
    done = turn(task)
    assert not done.llm.calls and done.task == before and not done.frames and not done.rows


@pytest.mark.parametrize("value", ["", "{}", json.dumps({**ON, "enabled": False})])
def test_nothing_is_asked_while_auto_is_off(turn, monkeypatch, value):
    monkeypatch.setenv(AUTO_ROUTE_KEY, value)
    done = turn()
    assert not done.llm.calls and done.lead == MAIN and not done.rows


def test_an_owners_act_during_the_judgment_wins(turn):
    from ouroboros.task_store import patch_document

    chosen = {"source": "owner", "model": ASTRA, "use_local": False}

    def owner_acts():
        patch_document(turn.root, "turn", lambda row: {
            **row, "owner_model": {"request_id": "r"}, "metadata": {**(row.get("metadata") or {}), "lead": chosen}})

    done = turn(llm=Evaluator("routine", during=owner_acts))
    assert done.stored["metadata"]["lead"] == chosen and done.lead == HELD and not done.frames
    assert done.rows[0]["cause"] == "superseded"


def test_a_choice_that_cannot_be_saved_is_not_used(turn, monkeypatch):
    """The limit needs no document: the turn's own copy holds it for the RUNNING record to store."""
    done = turn(stored=False)
    assert done.lead == HELD and not done.frames and done.rows[0]["cause"] == "superseded"

    def busy(*_args, **_kwargs):
        raise OSError("store busy")

    monkeypatch.setattr("ouroboros.task_store.patch_document", busy)
    done = turn(request(id="other"), stored=False)
    assert done.lead == HELD and done.rows[-1]["cause"] == "OSError"


@pytest.mark.parametrize("main,lead", [(ASTRA, HELD), (PRICED, {"source": "auto", "model": ASTRA, "use_local": False})])
def test_a_start_killed_during_the_judgment_returns_under_the_same_limit(turn, monkeypatch, main, lead):
    """The retry is rebuilt from a queue row that still holds the plain follow; the document holds what Auto wrote."""
    from ouroboros.task_store import patch_document

    class Killed(BaseException):
        pass

    def die():
        raise Killed

    save_owner({"OUROBOROS_MODEL": main})
    with pytest.raises(Killed):
        turn(llm=Evaluator("routine", during=die))
    monkeypatch.setenv(AUTO_ROUTE_KEY, "{}")  # switched off meanwhile: work already begun keeps its lead
    again = turn(request(_attempt=2), stored=False)
    assert again.lead == lead and not again.llm.calls and not again.rows and not again.frames
    assert ("started_recipient" in again.task["metadata"]) is (lead == HELD)
    patch_document(turn.root, "turn", lambda row: {**row, "owner_model": {"request_id": "r", "action": "follow"}})
    assert turn(request(_attempt=2), stored=False).lead == MAIN  # an owner's act speaks for itself


def test_a_continue_and_an_owners_return_keep_the_limit_and_only_a_true_mark_is_one():
    """Both copy the stored lead through ``lead_snapshot``; an owner's "follow Main" writes a plain follow instead."""
    from ouroboros.auto_route import auto_lead
    from ouroboros.route_choice import lead_snapshot

    assert lead_snapshot(HELD) == HELD and auto_lead({"lead": HELD}) == HELD
    assert lead_snapshot({**MAIN, "no_priced_fallback": "yes"}) == lead_snapshot(MAIN) == MAIN
    assert auto_lead({"lead": MAIN}) is None and auto_lead({"lead": HELD, "delegation_role": "subagent"}) is None
    assert auto_lead({"lead": {"source": "owner", "model": ASTRA, "use_local": False}}) is None


# --- where the choice goes ---------------------------------------------------------------------------------

def test_the_queue_row_takes_autos_choice_only_over_a_plain_follow_of_main(monkeypatch):
    from supervisor import conversation_lane

    monkeypatch.setattr("supervisor.queue_snapshot.persist_queue_snapshot", lambda **_kwargs: True)
    auto = {"source": "auto", "model": SOL, "use_local": False}
    room = {"source": "room", "model": ASTRA, "use_local": False}

    def land(row, lead=auto, attempt=1):
        row = {"id": "turn", **copy.deepcopy(row)}
        conversation_lane.handle_direct_turn_bound(
            {"type": "direct_turn_bound", "task_id": "turn", "task_attempt": attempt, "facts": {"lead": dict(lead)}},
            types.SimpleNamespace(RUNNING={"turn": {"task": row, "attempt": 1}}))
        return row["metadata"]

    follow = {"metadata": {"lead": MAIN, "started_recipient": {"task_id": "turn"}, "kept": 1}}
    assert land(follow) == {"lead": auto, "kept": 1}
    assert land(follow, {**auto, "account": "work"})["lead"] == {**auto, "account": "work"}
    assert land(follow, attempt=2) == follow["metadata"]
    assert land(follow, room) == follow["metadata"]  # an admission frame still never replaces a held follow
    assert land({**follow, "owner_model": {"action": "follow"}}) == follow["metadata"]
    assert land({"metadata": {"lead": room}}) == {"lead": room}


def test_the_turn_is_judged_before_its_running_record_and_context(turn, monkeypatch):
    from ouroboros.agent import Env, OuroborosAgent
    from ouroboros.project_dialogue import build_owner_message_ref

    class Reached(BaseException):
        pass

    seen = []

    def prepare(_self, task, _refusal=None):
        seen.append(task["metadata"]["lead"])
        raise Reached

    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr(OuroborosAgent, "_prepare_task_context", prepare)
    agent = OuroborosAgent(Env(repo_dir=config.REPO_DIR, drive_root=turn.root))
    agent.llm = Evaluator("routine")
    task = request(origin_message_ref=build_owner_message_ref(
        chat_id=1, client_message_id="m1", ts="2026-12-14T00:00:00Z", text=WORDS))
    with usage_scope(UsageScope(drive_root=turn.root, task_id="turn", root_task_id="turn")), pytest.raises(Reached):
        agent._handle_task_scoped(task)
    assert seen == [{"source": "auto", "model": SOL, "use_local": False}]


@pytest.mark.parametrize("reply,lead", [
    ("routine", {"source": "auto", "model": SOL, "use_local": False, "account": "work"}), (TimeoutError("late"), HELD)])
def test_the_lead_is_written_to_the_turns_real_document_and_outlives_its_start(turn, monkeypatch, reply, lead):
    """No seeded row: the document is the one the turn itself opens, holds the unjudged lead while the evaluator is asked
    and the outcome after it, and the RUNNING record the same turn stores next, like any later copy made before the
    choice, keeps that."""
    from ouroboros.agent import Env, OuroborosAgent
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.task_results import load_task_result, write_task_result

    class Stored(BaseException):
        pass

    root, opened = turn.root, []
    persist = OuroborosAgent._persist_running_record

    def persisted(self, task):
        assert persist(self, task) is True
        raise Stored

    save_owner({"OUROBOROS_MODEL": ASTRA, ACCOUNTS: json.dumps({"main": "work"})})
    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr(OuroborosAgent, "_persist_running_record", persisted)
    agent = OuroborosAgent(Env(repo_dir=config.REPO_DIR, drive_root=root))
    agent.llm = Evaluator(reply, during=lambda: opened.append(load_task_result(root, "turn")))
    ref = build_owner_message_ref(chat_id=1, client_message_id="m1", ts="2026-12-14T00:00:00Z", text=WORDS)
    assert not load_task_result(root, "turn")
    with usage_scope(UsageScope(drive_root=root, task_id="turn", root_task_id="turn")), pytest.raises(Stored):
        agent._handle_task_scoped(request(origin_message_ref=ref, metadata={"kept": 1}))

    [before] = opened
    assert before["result"] == "Task is starting." and before["metadata"]["lead"] == HELD
    stored = load_task_result(root, "turn")
    assert (stored["status"], stored["result"], stored["origin_message_text"]) == ("running", "Task is running.", WORDS)
    assert stored["metadata"]["lead"] == lead and stored["metadata"]["kept"] == 1
    assert ("started_recipient" in stored["metadata"]) is (lead == HELD)  # it names Main's recipient
    write_task_result(root, "turn", "running", metadata={"lead": dict(MAIN), "kept": 2})
    later = load_task_result(root, "turn")["metadata"]
    assert later["lead"] == lead and later["kept"] == 2


def test_a_pinned_account_is_not_left_by_the_fallback_chain(isolated_runtime):  # noqa: F811
    """A row of the pinned source without an account of its own would hand the choice of account to the engine."""
    from ouroboros.loop_routes import fallback_candidates

    unnamed, named, other = "claudexor::codex=gpt-6-luna", "claudexor::codex=gpt-6.1-sol", "claudexor::claude=claude-opus-5-5"
    save_owner({"OUROBOROS_MODEL": ASTRA, "OUROBOROS_MODEL_FALLBACKS": ",".join((unnamed, named, other, "openai::gpt-6.1-terra")),
                ACCOUNTS: json.dumps({"main": "work", "fallback": ["", "spare", "", ""]})})

    def chain(**account):
        lead = {"source": "auto", "model": SOL, "use_local": False, **account}
        ctx = types.SimpleNamespace(task_metadata={"lead": lead}, primary_route={"model": SOL, "role": "lead", "use_local": False})
        return [row[0] for row in fallback_candidates(ctx, SOL, False, "", None)]

    assert chain(account="work") == [named, other]
    assert chain() == [unnamed, named, other]


@pytest.mark.parametrize("main", [ASTRA, "claudexor::claude=claude-opus-5-5"])
def test_unjudged_work_keeps_mains_pinned_account_in_its_fallbacks(turn, main):
    """Nothing judged the work, so it follows Main with no account on its lead: Main's live pin is the one kept, and
    a row of Main's source without its own account would hand the account to the engine."""
    from ouroboros.loop_routes import fallback_candidates

    unnamed, named, other = "claudexor::codex=gpt-6-luna", "claudexor::codex=gpt-6.1-sol", "claudexor::grok=grok-4.7"
    save_owner({"OUROBOROS_MODEL": main, "OUROBOROS_MODEL_FALLBACKS": ",".join((unnamed, named, other)),
                ACCOUNTS: json.dumps({"main": "work", "fallback": ["", "spare", ""]})})
    done = turn(llm=Evaluator(TimeoutError("late")))
    assert done.lead == HELD
    ctx = types.SimpleNamespace(task_metadata=done.task["metadata"], primary_route={"model": main, "role": "main", "use_local": False})
    chain = [row[0] for row in fallback_candidates(ctx, main, False, "", None)]
    assert chain == ([named, other] if main == ASTRA else [unnamed, named, other])  # another source keeps its own pick


def test_the_chosen_model_on_its_own_account_is_never_its_own_fallback(isolated_runtime):  # noqa: F811
    """The lead's account is part of the acting binding: the same model on the same account is no alternative, on
    another named account it is."""
    from ouroboros.loop_routes import fallback_candidates

    save_owner({"OUROBOROS_MODEL": ASTRA, "OUROBOROS_MODEL_FALLBACKS": f"{SOL},{SOL}",
                ACCOUNTS: json.dumps({"main": "work", "fallback": ["work", "spare"]})})
    lead = {"source": "auto", "model": SOL, "use_local": False, "account": "work"}
    ctx = types.SimpleNamespace(task_metadata={"lead": lead}, primary_route={"model": SOL, "role": "lead", "use_local": False})
    assert [row[1] for row in fallback_candidates(ctx, SOL, False, "", None)] == ["fallback:1"]


@pytest.mark.parametrize("lead", [HELD, {"source": "auto", "model": ASTRA, "use_local": False}])
def test_the_minds_own_switch_never_moves_autos_work_onto_a_priced_api(isolated_runtime, lead):  # noqa: F811
    """Main or Light priced: the acting model may not open the paid answer Auto never opens; my human still may."""
    from ouroboros.tools.control_models import tactical_switch_refusal

    save_owner({"OUROBOROS_MODEL": ASTRA, "OUROBOROS_MODEL_LIGHT": PRICED})
    ctx = types.SimpleNamespace(task_metadata={"lead": lead}, primary_route={"model": ASTRA, "role": "main", "use_local": False})
    assert "never opens a paid answer" in tactical_switch_refusal(ctx, PRICED, False)
    assert auto_route.switch_refusal({"lead": lead}, SOL, False) == ""
    assert auto_route.switch_refusal({"lead": lead}, "qwen3", True) == ""  # the local lane
    assert auto_route.switch_refusal({"lead": MAIN}, PRICED, False) == ""  # work Auto did not judge keeps every switch


def test_autos_work_never_falls_back_to_a_priced_route(isolated_runtime):  # noqa: F811
    from ouroboros.loop_routes import fallback_candidates

    spare = "claudexor::codex=gpt-6-luna"
    save_owner({"OUROBOROS_MODEL": ASTRA, "OUROBOROS_MODEL_FALLBACKS": f"openai::gpt-6.1-terra,{spare}"})

    def chain(lead, acting=SOL):
        ctx = types.SimpleNamespace(task_metadata={"lead": lead},
                                    primary_route={"model": SOL, "role": "lead", "use_local": False})
        return [row[0] for row in fallback_candidates(ctx, acting, False, "" if acting == SOL else "fallback:1", None)]

    auto = {"source": "auto", "model": SOL, "use_local": False}
    assert chain(auto) == [spare]
    assert chain(auto, acting=spare) == [SOL]  # the primary Auto chose stays the way back
    assert chain({**auto, "source": "owner"}) == ["openai::gpt-6.1-terra", spare]
