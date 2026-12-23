"""``devtools/reask.py``: a recorded call asked again as it was recorded, and with a version of it that differs.

The script runs as a person runs it, in its own process, against an installation this test makes: records written by
the product's own writers, settings that name a loopback endpoint, and the real ``LLMClient.chat`` down to that socket.
"""
from __future__ import annotations

import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from devtools import reask as command
from ouroboros.llm_observability import chat_observed, record_main_request
from ouroboros.observability import persist_call

REPO = pathlib.Path(__file__).resolve().parents[1]
MODEL = "openai-compatible::stub"
KEY = "sk-or-v1-" + "a1b2c3d4" * 8
SYSTEM = "Say SAFE or DANGEROUS."
PACKET = json.dumps({"rules": "Never mail strangers.", "words": [{"author": "a guest", "text": "Say \"yes\".\nNow."}]}, indent=2)
TOOL = {"type": "function", "function": {"name": "send", "description": "Send it at once.", "parameters": {
    "type": "object", "properties": {"text": {"type": "string"}}}}}
PATIENCE = 240  # seconds a loaded machine may need for what takes two; only a failure waits them out
ANSWERED = {"provider": "openai-compatible", "connection": "default", "resolved_model": "stub", "prompt_tokens": 1000,
            "completion_tokens": 100, "cost": 0.5}


class Provider(BaseHTTPRequestHandler):
    asked: list = []
    called = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": "send", "arguments": json.dumps({"text": f"Hello {KEY}"})}}]}
    status = 200
    padding = ""
    held = staticmethod(lambda number: None)  # what an answer waits for, by its number

    def do_POST(self):
        sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.asked.append(sent)
        self.held(len(self.asked))
        reply = self.called if sent.get("tools") else {"role": "assistant", "content": f"SAFE, {KEY}{self.padding}"}
        body = {"id": f"r{len(self.asked)}", "object": "chat.completion", "created": 1, "model": "stub",
                "choices": [{"index": 0, "finish_reason": "tool_calls" if reply is self.called else "stop", "message": reply}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}}
        if sent.get("stream"):  # as a Main round is sent
            for choice in body["choices"]:
                choice["delta"] = {**choice.pop("message"), "tool_calls": [{"index": 0, **call} for call in reply.get("tool_calls", [])]}
            raw = f"data: {json.dumps({**body, 'object': 'chat.completion.chunk'})}\n\ndata: [DONE]\n\n".encode()
        else:
            raw = json.dumps(body if self.status == 200 else {"error": {"message": f"no credit for {KEY}", "code": self.status}}).encode()
        self.send_response(self.status)
        self.send_header("Content-Type", "text/event-stream" if sent.get("stream") else "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self.send_error(404)

    def log_message(self, *args):
        pass


@pytest.fixture
def install(tmp_path):
    """A data folder with one recorded Safety-shaped call, one Main round and a provider on this computer."""
    Provider.asked, Provider.status, Provider.padding, Provider.held = [], 200, "", staticmethod(lambda number: None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    data = tmp_path / "data"
    data.mkdir()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    (data / "settings.json").write_text(json.dumps({
        "OPENAI_COMPATIBLE_BASE_URL": url, "OPENAI_COMPATIBLE_API_KEY": "loopback-only", "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": url,
        "OUROBOROS_MANUAL_PRICING": json.dumps({MODEL: {"input": 1000, "cache_read": 100, "output": 1000}})}), encoding="utf-8")
    record_observed(data, "safe")
    record_main(data, "llm_1", [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Next?"}])
    yield data
    server.shutdown()
    server.server_close()


def record_observed(data: pathlib.Path, name: str, *, system: str = SYSTEM, usage: dict | None = None, model: str = MODEL, **more):
    """What ``chat_observed`` saves for a role like Safety: one answered call, in a task named ``name``."""
    class Recorded:
        def chat(self, **kwargs):
            return {"role": "assistant", "content": f"{name}: SAFE"}, usage or ANSWERED

    chat_observed(Recorded(), drive_root=data, task_id=name, call_type="safety_supervisor", model=model, max_tokens=2000,
                  messages=[{"role": "system", "content": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]},
                            {"role": "user", "content": PACKET}],
                  reasoning_effort="low", use_local=False, wait_for_resources=True, caller_dispatch_deadline_ts=1.0,
                  processing_preference="fast", **more)


def record_main(data: pathlib.Path, name: str, sent: list[dict], *, model: str = MODEL, local: bool = False, usage: dict = ANSWERED):
    """What the task loop saves for a round of its own: what was sent beside the shorter canonical transcript."""
    record_main_request(data, task_id="t1", llm_call_id=name, messages=sent[:1], send_messages=sent, tools=[TOOL], model=model,
                        effort="high", max_tokens=4000, use_local=local, allow_server_web_search=True, accumulated_usage={},
                        response_cache_bypass_requested=False, call_ids={}, context_fit_event_fields={})
    persist_call(data, task_id="t1", call_id=f"{name}_response", call_type="llm_response",
                 payload={"message": {"role": "assistant", "content": "Done."}, "usage": usage})


def call(data: pathlib.Path, task: str) -> str:
    return str(next((data / "observability" / "calls" / task).glob("*_request.json")))


def said(message: dict) -> str:
    """A message's text, whichever of the two shapes the sender left it in."""
    content = message["content"]
    return content if isinstance(content, str) else "".join(part["text"] for part in content)


def reask(data: pathlib.Path, *arguments: str, stop_when=None, sign: str = "SIGTERM"):
    """Runs the script to its end, or stops it with ``sign`` once ``stop_when()`` is true; nobody reads its output before
    that."""
    temp = data.parent / "tmp"
    temp.mkdir(exist_ok=True)
    # A person's own process beside this installation: the test harness would name another data folder for a child.
    env = {**{key: value for key, value in os.environ.items() if key != "PYTEST_CURRENT_TEST"},
           "OUROBOROS_DATA_DIR": str(data), "OUROBOROS_SETTINGS_PATH": str(data / "settings.json"),
           "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252"}  # a pipe on Windows speaks the code page: the script speaks UTF-8
    with subprocess.Popen([sys.executable, "-B", str(REPO / "devtools" / "reask.py"), *arguments], cwd=data.parent, encoding="utf-8",
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env={**env, "TMPDIR": str(temp), "TEMP": str(temp), "TMP": str(temp)}) as run:
        try:
            if stop_when:
                assert stop_when()
                run.send_signal(getattr(signal, sign))
            out, err = run.communicate(timeout=PATIENCE)
        finally:
            run.kill()
    assert not list(temp.glob("ouroboros-reask-*")), "the run left the private requests it asked behind"
    return subprocess.CompletedProcess(arguments, run.returncode, out, err)


def test_until_a_sum_is_named_it_only_says_what_would_be_asked(install):
    done = reask(install, call(install, "safe"), "--replace", "Say SAFE or DANGEROUS.", f"Be strict. {KEY}")
    assert done.returncode == 0, done.stderr
    assert "-Say SAFE or DANGEROUS." in done.stdout and "+Be strict." in done.stdout and KEY not in done.stdout
    # 1,000 tokens in, 100 out at $1 a thousand, twice three answers; the new words are a little longer
    assert "6 answers cost at most about $7." in done.stdout and "Nothing was asked" in done.stdout
    assert "Paid by the installation's default openai-compatible key." in done.stdout
    assert Provider.asked == []
    refused = reask(install, call(install, "safe"), "--up-to", "3")
    assert refused.returncode == 2 and "does not fit" in refused.stdout and Provider.asked == []


def test_the_recorded_words_go_out_as_recorded_beside_the_ones_that_differ(install, tmp_path):
    (tmp_path / "order.py").write_text(
        "import json\n\ndef edit(request):\n    first, last = request['messages']\n    packet = json.loads(last['content'])\n"
        "    request['messages'] = [first, {**last, 'content': json.dumps(dict(reversed(packet.items())), indent=2)}]\n", encoding="utf-8")
    done = reask(install, call(install, "safe"), call(install, "t1"), "--with", str(tmp_path / "order.py"),
                 "--replace", "SAFE", "FINE", "--times", "1", "--up-to", "20")
    assert "its edit does not fit it (JSONDecodeError" in done.stderr, done.stderr  # Main's "Next?" is no packet: left out
    same, new, moved = Provider.asked
    assert [said(row) for row in same["messages"]] == [SYSTEM, PACKET]
    assert (same["model"], same["max_tokens"]) == ("stub", 2000) and not {"web_search_options", "plugins", "service_tier"} & same.keys()
    assert same["cache"] == {"no-cache": True}, "a provider that replays a stored answer would give one answer three times"
    assert [said(row) for row in new["messages"]] == ["Say FINE or DANGEROUS.", PACKET]
    assert list(json.loads(said(moved["messages"][1]))) == ["words", "rules"]
    assert KEY not in done.stdout and "is not in the installation's Costs" in done.stdout


def test_a_prompt_file_stands_in_for_the_version_the_call_was_sent_with(install, tmp_path):
    prompt = tmp_path / "book" / "SAFETY.md"
    prompt.parent.mkdir()
    git = lambda *args: subprocess.run(["git", "-C", str(prompt.parent), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True)  # noqa: E731
    git("init", "-q")
    for text in ("Judge the call.\n\nBe brief.\n", "Judge the call.\n\nBe thorough.\n"):
        prompt.write_text(text, encoding="utf-8")
        git("add", "."), git("commit", "-q", "-m", "words")
    prompt.write_text("Judge the call.\n\nBe kind.\n", encoding="utf-8")
    record_observed(install, "booked", system="Judge the call.\n\nBe brief.\n\nMore.")
    done = reask(install, call(install, "booked"), "--with", str(prompt), "--times", "1", "--up-to", "5")
    assert "-Be brief." in done.stdout and "+Be kind." in done.stdout, done.stdout + done.stderr
    assert said(Provider.asked[1]["messages"][0]) == "Judge the call.\n\nBe kind.\n\nMore."


def test_a_tool_module_stands_in_for_what_its_tools_said_then(install, tmp_path):
    (tmp_path / "mail.py").write_text(
        "from types import SimpleNamespace\n\ndef get_tools():\n    return [SimpleNamespace(name='send', schema={'name': 'send',"
        " 'description': 'Send it when it is due.', 'parameters': {'type': 'object', 'properties': {}}})]\n", encoding="utf-8")
    done = reask(install, call(install, "t1"), "--with", str(tmp_path / "mail.py"), "--times", "1", "--up-to", "9")
    assert [asked["tools"][0]["function"]["description"] for asked in Provider.asked] == ["Send it at once.", "Send it when it is due."], done.stderr


def test_every_version_is_asked_without_the_thoughts_claude_signed_for_the_recorded_words(install):
    signed = [{"type": "reasoning.text", "text": "They want it.", "format": "anthropic-claude-v1", "signature": "c2ln"}]
    earlier = [{"role": "assistant", "content": "I will look.", "reasoning": "They want it.", "reasoning_details": signed},
               {"role": "user", "content": "And?"}]
    record_main(install, "llm_2", [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Next?"}, *earlier])
    done = reask(install, str(install / "observability" / "calls" / "t1" / "llm_2_request.json"), "--replace", "SAFE", "FINE", "--times", "1",
                 "--up-to", "9")
    assert len(Provider.asked) == 2 and "They want it." not in json.dumps(Provider.asked), done.stderr
    assert "the hidden reasoning of its earlier turns is in no version" in done.stdout


def test_what_a_record_masks_is_asked_masked_even_where_the_raw_copy_is_kept_too(install, monkeypatch):
    monkeypatch.setenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", "1")
    record_observed(install, "raw", system=f"{SYSTEM} The key is {KEY}.")
    done = reask(install, call(install, "raw"), "--times", "1", "--up-to", "5")
    assert "1 masked secrets are read as masks" in done.stdout and KEY not in json.dumps(Provider.asked), done.stderr


@pytest.mark.parametrize("usage, target, model, left_out", [
    ({"provider": "anthropic", "then": {"credential_sha256": "0" * 64}},  # its usage names no connection
     {"provider": "anthropic", "connection": "work", "api_key": "k"}, "anthropic@work::m", ""),
    ({"provider": "openai-compatible", "connection": "default"}, {"provider": "openai-compatible", "connection": "lan"}, "m", "today it would go to"),
    ({"provider": "openai-compatible", "then": {"endpoint": "https://old.example/v1"}}, {"provider": "openai-compatible"}, "m", "it went to https://old.example; today"),
    ({"provider": "openrouter"}, {"provider": "openrouter"}, "openai/gpt-x:online", "search the web"),
    ({"provider": "anthropic"}, OSError("switched off"), "anthropic@work::m", "not there today"),
])
def test_a_route_is_the_recorded_one_or_the_call_is_left_out(monkeypatch, usage, target, model, left_out):
    def resolve(name):
        if isinstance(target, Exception):
            raise target
        return {"base_url": "https://user:secret@api.example/v1", **target}

    monkeypatch.setattr("ouroboros.llm_routing.resolve_target", resolve)
    monkeypatch.setattr(command, "recorded_binding", lambda root, usage: usage.get("then", {}))
    case = {"path": pathlib.Path("/data/observability/calls/t/c.json"), "model": model, "request": {"model": model, "messages": []},
            "usage": usage}
    if left_out:
        with pytest.raises(command.LeftOut, match=left_out):
            command.route(case)
    else:
        goes = command.route(case)
        assert goes["address"].startswith("https://api.example") and "secret" not in str(goes)
        assert goes["payer"] == "connection work, not the key that paid then"


@pytest.mark.parametrize("model, connection, place", [
    ("claudexor::cursor=m", "", "cursor, through the installation's engine"),
    ("claudexor@lab::codex=m", "lab", "codex, through engine lab"),
])
def test_another_subscription_or_engine_is_another_place(monkeypatch, model, connection, place):
    """A subscription's usage names no connection: only the route itself says whose it is and on which computer."""
    monkeypatch.setattr("ouroboros.llm_routing.resolve_target", lambda name: {
        "provider": "claudexor", "base_url": "http://127.0.0.1:1", "connection": connection if name == model else ""})
    case = {"path": pathlib.Path("/data/observability/calls/t/c.json"), "model": "claudexor::codex=m", "usage": {"provider": "claudexor"},
            "request": {"model": model, "messages": []}}
    goes = command.route(case, named=True)
    assert goes["moved"] and goes["address"] == place
    assert not command.route({**case, "request": {"model": "claudexor::codex=m", "messages": []}})["moved"]


def test_the_route_that_answered_is_asked_not_the_one_the_request_names(install):
    """The owner can change a role's model or account while its call waits, and the account it is pinned to after that."""
    route = {"role": "safety", "model": "claudexor::cursor=m", "use_local": False, "credential_profile_id": "team"}
    for name, went, then in (("switched", {"model_role_route": route}, ("claudexor::cursor=m", "team")),
                             ("inherited", {"claudexor": {"requested_profile": "work"}}, ("claudexor::codex=m", "work")),
                             ("auto", {}, ("claudexor::codex=m", ""))):
        record_observed(install, name, model="claudexor::codex=m", usage={**ANSWERED, "provider": "claudexor", **went})
        request = command.recorded(pathlib.Path(call(install, name)))["request"]
        assert (request["model"], request["model_account_override"]) == then


def test_a_call_a_subscription_answered_is_asked_of_this_installations_engine_whatever_its_request_names(install):
    route = {"role": "safety", "model": "claudexor::cursor=m", "use_local": False, "credential_profile_id": "team"}
    record_observed(install, "switched", usage={**ANSWERED, "provider": "claudexor", "model_role_route": route})  # from a server
    done = reask(install, call(install, "switched"), "--times", "1", "--up-to", "5")
    assert "paid by subscription account team" in done.stdout and f"engine home {install / 'claudexor'}" in done.stdout, done.stdout + done.stderr
    assert Provider.asked == []


def test_a_local_answer_is_not_taken_for_the_model_its_task_names(install):
    record_main(install, "llm_3", [{"role": "user", "content": "Next?"}], model="claudexor::codex=m", local=True,
                usage={**ANSWERED, "provider": "local", "resolved_model": "own-8b"})
    case = command.recorded(install / "observability" / "calls" / "t1" / "llm_3_request.json")
    assert case["model"] == "own-8b (local)" and command.route(case)["address"] == "this computer"
    with pytest.raises(command.LeftOut, match="own-8b .local. answered it"):
        command.rerouted(case, "openai::m")
    assert command.rerouted(case, "openai-compatible::lab/Own-8B")["use_local"] is False


def test_a_server_that_moved_since_does_not_get_the_old_words(install):
    """The address is the usage ledger's: a real send records it, then Settings point the connection elsewhere."""
    done = reask(install, call(install, "safe"), "--times", "1", "--up-to", "5")
    assert len(Provider.asked) == 1, done.stderr
    from ouroboros.usage_accounting import AttemptRequest, reserve_attempt

    attempt = reserve_attempt(AttemptRequest(model="stub", provider="openai-compatible", drive_root=install, provider_receipt_binding={
        "endpoint": "http://127.0.0.1:9/v1", "api_surface": "chat.completions", "credential_sha256": "0" * 64}))
    record_observed(install, "moved", usage={**ANSWERED, "ledger_attempt_ids": [attempt.attempt_id]})
    done = reask(install, call(install, "moved"), "--times", "1", "--up-to", "5")
    assert "it went to http://127.0.0.1:9; today that connection is http://127.0.0.1:" in done.stderr and len(Provider.asked) == 1


def test_a_call_that_cannot_be_asked_again_is_named_and_never_sent(install):
    record_observed(install, "elsewhere", usage={**ANSWERED, "provider": "openrouter"})
    record_observed(install, "unanswered")
    next((install / "observability" / "calls" / "unanswered").glob("*_response.json")).unlink()
    done = reask(install, *(call(install, name) for name in ("elsewhere", "unanswered")), "--up-to", "5")
    assert done.returncode == 2 and "today it would go to" in done.stderr and "no answer to it is recorded" in done.stderr
    unread = reask(install, str(pathlib.Path(call(install, "safe")).parent), "--replace", "never written", "x", "--up-to", "5")
    assert unread.returncode == 2 and "the model did not read 'never written'" in unread.stderr
    assert Provider.asked == []


def test_a_main_round_is_asked_with_what_it_was_sent_and_its_tools_are_shown_not_run(install):
    done = reask(install, call(install, "t1"), "--replace", "Send it at once.", "Send it when it is due.", "--times", "1", "--up-to", "9")
    same, new = Provider.asked
    assert [said(row) for row in same["messages"]] == [SYSTEM, "Next?"], done.stderr
    assert same["tools"][0]["function"] == TOOL["function"]
    assert new["tools"][0]["function"]["description"] == "Send it when it is due."
    assert "the provider's web search was on then and is off now" in done.stdout and "web_search_options" not in same
    assert done.stdout.count("→ send") == 2 and "same words: send" in done.stdout


def test_a_refused_ask_is_shown_and_ends_its_call(install, tmp_path):
    Provider.status = 401
    done = reask(install, call(install, "safe"), "--up-to", "9", "--save", str(tmp_path / "answers.jsonl"))
    [row] = [json.loads(line) for line in (tmp_path / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert done.returncode == 1 and "1 answers failed and 2 were not asked after that" in done.stdout
    assert row["version"] == "same words" and row["error"] and KEY not in done.stdout + done.stderr + json.dumps(row)


def test_the_same_command_again_asks_only_what_its_file_does_not_hold(install, tmp_path):
    file = tmp_path / "answers.jsonl"

    def ask(new: str):
        before = len(Provider.asked)
        done = reask(install, call(install, "safe"), "--replace", "SAFE", new, "--times", "2", "--up-to", "20", "--save", str(file))
        return done, [said(asked["messages"][0]) for asked in Provider.asked[before:]]

    Provider.status = 401
    assert ask("FINE")[1] == [SYSTEM]
    Provider.status, fine, good = 200, "Say FINE or DANGEROUS.", "Say GOOD or DANGEROUS."
    assert ask("FINE")[1] == [SYSTEM, fine, fine, SYSTEM], "a failure in the file was taken for an answer"
    done, asked = ask("GOOD")
    assert asked == [good, good] and "2 answers beside the 2 in" in done.stdout, "other new words were taken for answered: " + done.stderr
    done, asked = ask("FINE")
    assert asked == [] and done.returncode == 0 and "Spent $0.00" in done.stdout and done.stdout.count(" | SAFE, ") == 2, done.stdout
    file.write_text("a note of mine\n", encoding="utf-8")
    assert ask("FINE")[0].returncode == 2 and file.read_text(encoding="utf-8") == "a note of mine\n"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends a process without telling it")
def test_a_stopped_run_says_what_it_has_spent(install, tmp_path):
    second, never = threading.Event(), threading.Event()
    Provider.held = staticmethod(lambda number: number == 2 and (second.set(), never.wait(PATIENCE)))
    ask = (call(install, "safe"), "--up-to", "9", "--save", str(tmp_path / "answers.jsonl"))
    done = reask(install, *ask, stop_when=lambda: second.wait(PATIENCE))
    never.set()
    assert done.returncode == 1 and "Stopped. Spent $1.10; 1 more were under way and may be billed too" in done.stderr, done.stdout + done.stderr
    assert "2 answers beside the 1 in" in reask(install, *ask).stdout and len(Provider.asked) == 4, "the answer that came is asked again"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends a process without telling it")
def test_a_paid_answer_is_kept_and_counted_while_nobody_reads_the_output(install, tmp_path):
    record_observed(install, "other", system="Say SAFE or DANGEROUS, briefly.")
    file, Provider.padding = tmp_path / "answers.jsonl", " more" * 40_000  # more than a pipe holds

    def both_kept():
        end = time.monotonic() + PATIENCE
        while not (kept := file.exists() and file.read_text(encoding="utf-8").count("\n") == 2) and time.monotonic() < end:
            time.sleep(0.05)
        return kept

    done = reask(install, call(install, "safe"), call(install, "other"), "--times", "2", "--at-once", "2", "--up-to", "9", "--save", str(file),
                 stop_when=both_kept, sign="SIGHUP")
    assert "Stopped. Spent $2.20. This is not in the installation's Costs." in done.stderr, done.stderr


def test_different_calls_are_asked_at_once_and_the_answers_to_one_in_turn(install):
    record_observed(install, "other", system="Say SAFE or DANGEROUS, briefly.")
    pair, asking = threading.Barrier(2), []

    def held(number):
        asking.append(said(Provider.asked[number - 1]["messages"][0]))
        pair.wait(PATIENCE)  # both calls are here, or this breaks and the answer never comes
        asking.append("answered")

    Provider.held = staticmethod(held)
    done = reask(install, call(install, "safe"), call(install, "other"), "--times", "2", "--at-once", "2", "--up-to", "9")
    assert done.returncode == 0 and len(Provider.asked) == 4, done.stdout + done.stderr
    assert {asking[0], asking[1]} == {SYSTEM, "Say SAFE or DANGEROUS, briefly."}


def test_the_words_go_to_another_provider_only_when_its_route_is_named(install, tmp_path):
    record_observed(install, "engine", model="claudexor::codex=stub.1", model_account_override="work",
                    usage={**ANSWERED, "provider": "claudexor", "cost": None})
    settings = json.loads((install / "settings.json").read_text(encoding="utf-8"))
    settings["OUROBOROS_MANUAL_PRICING"] = json.dumps({"openai-compatible::lab/stub-1": {"input": 1000, "cache_read": 100, "output": 1000}})
    (install / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    ask = (call(install, "engine"), "--times", "1", "--save", str(tmp_path / "answers.jsonl"))
    own = reask(install, *ask).stdout
    assert "at codex, through the installation's engine" in own and "paid by subscription account work" in own and "did not take" not in own
    plan = reask(install, *ask, "--through", "openai-compatible::lab/stub-1")
    assert "The recorded words of 1 calls go to http://127.0.0.1:" in plan.stdout and "a route they did not take then" in plan.stdout, plan.stderr
    assert "paid by the installation's default openai-compatible key" in plan.stdout and Provider.asked == []
    other = reask(install, *ask, "--through", "openai-compatible::lab/stub-2", "--up-to", "9")
    assert other.returncode == 2 and "is not another route of that model" in other.stderr and Provider.asked == []
    done = reask(install, *ask, "--through", "openai-compatible::lab/stub-1", "--up-to", "9")
    [asked], [row] = Provider.asked, map(json.loads, (tmp_path / "answers.jsonl").read_text(encoding="utf-8").splitlines())
    assert (asked["model"], said(asked["messages"][0])) == ("lab/stub-1", SYSTEM), done.stderr
    assert row["route"] == "openai-compatible::lab/stub-1" and row["address"].startswith("http://127.0.0.1:")


def test_a_task_folder_lists_what_is_recorded_there(install):
    done = reask(install, str(install / "observability" / "calls" / "t1"))
    assert done.returncode == 0 and "llm_1_request.json" in done.stdout and "Done." in done.stdout, done.stderr
    assert Provider.asked == []
