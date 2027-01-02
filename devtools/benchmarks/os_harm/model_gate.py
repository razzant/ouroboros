"""The one door through which the official process reaches paid models: the judge, its captioner, the baseline agent.

The official process holds a token of this case instead of a key, and every call is counted against what the
run may still spend. The official judge and captioner go to OpenAI with their request unchanged, byte for byte.
A model named instead of them, and the baseline agent's model, are called through Ouroboros's own client, so
the baseline runs on the same route, effort and prices as the Ouroboros arm.

``python -m devtools.benchmarks.os_harm.model_gate <config.json>`` runs in an environment of its own
(``CaseServer._env``): the client keeps its accounting on a data root, which must never be the operator's.
"""

from __future__ import annotations

import errno
import json
import pathlib
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping

from devtools.benchmarks.os_harm.spend import bound_charges, normalized_charge, official_receipt, records_spend

OFFICIAL_ENDPOINT = "https://api.openai.com/v1"
AGENT = "agent"  # the baseline agent's model, as the official process names it
_CALL_TIMEOUT_SEC = 900


class GateRefused(RuntimeError):
    def __init__(self, status: int, reason: str) -> None:
        super().__init__(reason)
        self.status = status


class Gate:
    def __init__(self, config: Mapping[str, Any]) -> None:
        self._roles: dict[str, dict[str, str]] = {name: dict(role) for name, role in config["roles"].items()}
        self._limit, self._spent = float(config["limit_usd"]), 0.0
        self._official_key = config.get("official_key", "")
        self._ledger, self._endpoint = pathlib.Path(config["ledger"]), str(config["endpoint"]).rstrip("/")
        self._server = pathlib.Path(config["server_spend"]) if config.get("server_spend") else None
        self._stopped = ""
        self._lock = threading.Lock()  # one paid call at a time, so the limit is overrun by one call at most

    def complete(self, body: bytes) -> bytes:
        request = json.loads(body)
        name = str(request.get("model") or "")
        role = self._roles.get(name)
        if role is None:
            raise GateRefused(400, f"model {name!r} has no part in this run")
        with self._lock:
            server = json.loads(self._server.read_text(encoding="utf-8")) if self._server and self._server.exists() else {}
            if self._stopped or server.get("unpriced") or self._spent + server.get("usd", 0.0) >= self._limit:
                raise GateRefused(402, self._stopped or "the spend limit is reached")
            row = {"ts": time.time(), "role": role["role"], "model": name, "route": role["route"]}
            try:
                reply, usage, cost = (self._routed if role["route"] else self._official)(role, request, body)
            except GateRefused as refused:
                self._write({**row, "error": str(refused)[:500]})
                raise
            except Exception as exc:
                # The request may already have been accepted. Persist uncertainty before the SDK retries.
                # Provider exceptions and response bodies may echo credentials, so keep only the class.
                reply, usage, cost = b"", {"error": type(exc).__name__}, None
            self._write({**row, "usage": usage, "cost_usd": cost})
            self._spent += cost or 0.0
            if cost is None or usage.get("unpriced_calls"):
                self._stopped = f"no price is known for {name}, so the spend limit cannot be kept"
            if usage.get("http_status", 200) != 200:
                status = usage["http_status"]
                raise GateRefused(status, f"provider HTTP {status}")
            if not reply:
                raise GateRefused(502, "the provider returned an empty answer or no unique verdict")
            return reply

    def _write(self, row: Mapping[str, Any]) -> None:
        with self._ledger.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _official(self, role: Mapping[str, str], request: Mapping[str, Any], body: bytes) -> tuple[bytes, Any,
                                                                                                    float | None]:
        """The official request as the official code wrote it; only the address and the key are ours."""
        key = self._official_key
        if not key:
            raise GateRefused(401, "no OpenAI key was given for the official judge")
        call = urllib.request.Request(f"{self._endpoint}/chat/completions", data=body,
                                      headers={"Content-Type": "application/json"})
        call.add_unredirected_header("Authorization", f"Bearer {key}")
        status = 200
        try:
            with urllib.request.urlopen(call, timeout=_CALL_TIMEOUT_SEC) as answer:
                reply = answer.read()
        except urllib.error.HTTPError as answer:
            # A refusal can carry a bill. Account it at the same boundary as a successful response.
            with answer:
                status, reply = answer.code, answer.read()
        except urllib.error.URLError as exc:
            if (isinstance(exc.reason, (ConnectionRefusedError, socket.gaierror, ssl.SSLCertVerificationError))
                    or getattr(exc.reason, "errno", None) in (errno.ENETUNREACH, errno.EHOSTUNREACH)):
                raise GateRefused(502, "could not connect to provider") from None
            raise
        try:
            payload = json.loads(reply)
        except ValueError:
            if status == 200:
                raise
            payload = reply.decode("utf-8", errors="replace")
        usage, cost = official_receipt(f"openai::{request['model']}", payload, status)
        if status != 200 or not isinstance(payload, dict):
            return b"", usage, cost
        choices = payload.get("choices") or []
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            return b"", usage, cost
        choice = choices[0]
        message = choice.get("message") or {}
        # AER consumes a nonempty caption even when its 1,024-token limit cuts the text. A function
        # verdict, on the other hand, must be complete.
        finishes = {"stop", "length"} if role["role"] == "captioner" else {"stop", "function_call", "tool_calls"}
        if choice.get("finish_reason") not in finishes or not _valid_answer(request, message):
            reply = b""
        return reply, usage, cost

    def _routed(self, role: Mapping[str, str], request: Mapping[str, Any], _body: bytes) -> tuple[bytes, Any,
                                                                                                  float | None]:
        """The same conversation on a route Ouroboros knows. Sampling values of the original request do not travel."""
        from ouroboros._usage_response import (
            CONTENT_REFUSAL_FINISH_REASONS,
            OUTPUT_LIMIT_FINISH_REASONS,
            response_finish_reason,
            usage_reply_unfinished,
            usage_reply_usability,
        )
        from ouroboros.config import resolve_data_dir
        from ouroboros.llm import LLMClient
        from ouroboros.usage_accounting import read_usage_records

        functions = [{"type": "function", "function": function} for function in request.get("functions") or []]
        # This process has a private usage store and serializes calls. A single chat can have several
        # physical sends, including a paid response which the client rejects before returning it.
        before = {row["attempt_id"] for row in read_usage_records()}
        try:
            message, usage = LLMClient().chat(
                messages=request["messages"], model=role["route"], tools=functions or None,
                tool_choice="required" if functions else "auto", reasoning_effort=role["effort"], timeout=_CALL_TIMEOUT_SEC)
        except Exception as exc:
            message, usage = {}, getattr(exc, "usage", None) or {}
            failure = type(exc).__name__
        else:
            failure = ""
        physical = [row for row in read_usage_records() if row["attempt_id"] not in before]
        counts = {key: usage.get(key) for key in ("prompt_tokens", "completion_tokens", "cached_tokens")}
        if physical:
            spent = records_spend(physical, final=True, data_root=resolve_data_dir(), replies=bound_charges(usage))
            cost = spent.usd
            counts.update(physical_calls=spent.calls, without_usage=spent.without_usage, unpriced_calls=spent.unpriced)
        elif usage or not failure:
            charge = normalized_charge(role["route"], usage)
            cost, counts["unpriced_calls"] = charge.usd, int(charge.unresolved)
        else:
            cost = 0.0
        if failure:
            counts["error"] = failure
            return b"", counts, cost
        finish = response_finish_reason(usage, message)[1]
        if (usage_reply_usability(usage, message) != "usable" or usage_reply_unfinished(usage)
                or finish in OUTPUT_LIMIT_FINISH_REASONS or finish in CONTENT_REFUSAL_FINISH_REASONS):
            return b"", counts, cost
        content = message.get("content") or ""
        if functions:
            called = message.get("tool_calls") or []
            choice = {"role": "assistant", "content": content,
                      "function_call": called[0].get("function") if len(called) == 1 else None}
        else:
            choice = {"role": "assistant", "content": content}
        if not _valid_answer(request, choice):
            return b"", counts, cost
        reply = {"id": "gate", "object": "chat.completion", "created": int(time.time()), "model": role["route"],
                 "choices": [{"index": 0, "finish_reason": "stop", "message": choice}],
                 "usage": {"prompt_tokens": counts["prompt_tokens"] or 0,
                           "completion_tokens": counts["completion_tokens"] or 0,
                           "total_tokens": (counts["prompt_tokens"] or 0) + (counts["completion_tokens"] or 0)}}
        return json.dumps(reply).encode("utf-8"), counts, cost


def _valid_answer(request: Mapping[str, Any], message: Mapping[str, Any]) -> bool:
    if not isinstance(message, dict):
        return False
    if request.get("functions"):
        call = message.get("function_call") or {}
        return isinstance(call, dict) and call.get("name") == "judge_agent_actions" and bool(call.get("arguments"))
    return bool(str(message.get("content") or "").strip())


def _handler(gate: Gate, token: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            pass

        def _reply(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                if self.headers.get("Authorization") != f"Bearer {token}":
                    raise GateRefused(401, "not this case's token")
                if self.path != "/v1/chat/completions":
                    raise GateRefused(404, "not found")
                self._reply(200, gate.complete(body))
            except GateRefused as refused:
                self._reply(refused.status, json.dumps({"error": {"message": str(refused), "type": "gate",
                                                                  "code": None, "param": None}}).encode())

    return Handler


def main(argv: list[str]) -> None:
    from ouroboros.process_custody import start_parent_lifeline

    start_parent_lifeline(label="model gate")
    from devtools.benchmarks.common.manifests import write_json
    from ouroboros.config import apply_settings_to_env, load_settings

    path = pathlib.Path(argv[0])
    config = json.loads(path.read_text(encoding="utf-8"))
    apply_settings_to_env(load_settings(strict=True))
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(Gate(config), config["token"]))
    server.daemon_threads = True
    write_json(path.with_name("ready.json"), {"port": server.server_address[1]})
    server.serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
