#!/usr/bin/env python3
"""Ask recorded model calls again, in other words, and read the answers side by side.

    python devtools/reask.py CALL... [--replace OLD NEW]... [--with FILE...]... [--times 3]
                             [--through MODEL] [--at-once 1] [--up-to USD] [--save FILE]

CALL is a recorded request, DATA/observability/calls/<task>/<call>_request.json; a pattern takes several, and a task's
folder lists the calls it holds. What should differ is named by
  --replace OLD NEW   exact words and what stands in their place wherever the model reads them; all pairs together
                      make one version;
  --with FILE...      a prompt file (prompts/SAFETY.md) in place of the version the call was sent with, found in that
                      file's git history; a tool module (ouroboros/tools/X.py) in place of what its tools said then;
                      or a Python file whose edit(request) moves, rewrites, adds or removes anything in
                      request["messages"] and request["tools"]. The files after one --with make one version together;
                      each further --with makes another.
Without --up-to nothing is asked: you see what differs, what was answered then, where a new ask would go and what it
would cost. With it each version, and the recorded words beside them, is asked --times times on the route the call took.
  --through MODEL     another route of the same model instead: openai/gpt-x for a call that claudexor::codex=gpt-x
                      answered. The recorded words then go to a provider that may not have had them; the plan says so;
  --at-once N         this many calls at a time. The answers to one call still come one after another, because each
                      next one is read from the provider's cache;
  --save FILE         keep every answer as it comes. The same command again asks only what the file does not hold.

It shows and never judges: no score, no threshold. No tool the model calls is run and the provider's web search is off.
Requests and answers are private words of the installation; what is printed or saved is yours to keep.
"""
from __future__ import annotations

import argparse
import atexit
import copy
import difflib
import glob
import hashlib
import inspect
import json
import os
import re
import runpy
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from fnmatch import fnmatchcase
from functools import cache, partial
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LIMITS = ("These are next replies and nothing more: no tool ran and no work went on from them. The recorded words asked "
          "again show how much an answer varies by itself; read a difference only against that.")
#: What belonged to the moment of the recorded call, never to the question it asked: its deadlines, waits and paid speed.
MOMENT = frozenset({"processing_preference", "timeout", "wait_for_resources", "allow_server_web_search", "bypass_response_cache", "cache_affinity",
                    "chat_conversation_id", "model_turn_state", "model_poll_control", "model_operation_observer",
                    "schema_reader", "caller_deadline_ts", "caller_execution_deadline", "caller_dispatch_deadline_ts"})
#: Protocol fields of a message or a schema: replaced words never land in them.
WIRE = frozenset({"role", "type", "id", "tool_call_id", "response_id", "cache_control", "required"})
#: The engine's and the wire's own copies of a call that is recorded beside them as it was made.
COPIES = ("llm_claudexor_request", "physical_llm_candidate")


class LeftOut(Exception):
    """This call cannot be asked again, or this version does not apply to it; the others can."""


# --- what was recorded -----------------------------------------------------------------------------------------------

@cache
def folded(folder: Path, pattern: str = "*") -> dict:
    """A long finished task's cards leave its folder for its container, not their addresses (``ouroboros/call_cards.py``):
    ``{address: reader}``. Asked before the run's own data folder is settled, so nothing that settles one is loaded."""
    from ouroboros import task_source_dense as dense

    container = folder.parent.parent / "call_containers" / f"{folder.name}.sqlite"
    if folder.parent.name != "calls" or not container.is_file():
        return {}
    held = dense.by_hand(container)
    return {folder / name: partial(dense.card, held, name) for name in dense.cards(held) if fnmatchcase(name, pattern)}


def recorded(path: Path) -> dict:
    """The recorded request as arguments of ``LLMClient.chat``, and the answer it got. Both are the masked copies every
    record keeps, also where a debug setting keeps the raw ones beside them."""
    from ouroboros import call_cards
    from ouroboros.llm import LLMClient
    from ouroboros.observability import read_blob_ref, read_call_manifest
    from ouroboros.reasoning_artifacts import retire_prefix_bound_reasoning

    if len(path.parents) < 4 or path.parents[1].name != "calls":
        raise LeftOut("it is not in its data folder; name it there, or in a copy of that folder (DATA/observability/calls/TASK)")
    root, facts = path.parents[3], json.loads(call_cards.read(path))
    call, task = str(facts.get("call_id") or ""), facts.get("task_id")
    answer = call.removesuffix("_request") + "_response"
    if not call.endswith("_request") or call_cards.size(path.with_name(f"{answer}.json")) is None:
        raise LeftOut("no answer to it is recorded, so there is nothing to compare with and no proof of where it went")
    try:
        body, then = (read_blob_ref(root, read_call_manifest(root, task_id=task, call_id=name)[0]["redacted_projection_ref"],
                                    task_id=task) for name in (call, answer))
    except (OSError, ValueError, KeyError) as exc:
        raise LeftOut(f"its record cannot be read here now ({type(exc).__name__}: {exc})") from None
    usage = then.get("usage") or {}
    if isinstance(body.get("kwargs"), dict):
        request = {key: value for key, value in body["kwargs"].items() if key in inspect.signature(LLMClient.chat).parameters}
    elif isinstance(body.get("messages"), list) and "tools" in body:  # a Main round is saved by parts
        request = {**{key: body[key] for key in ("model", "reasoning_effort", "max_tokens", "use_local")}, "stream": True,
                   "messages": body.get("send_messages") or body["messages"], "tools": body["tools"]}
        if request["use_local"]:
            request["model_role"] = "main"  # the built-in server lets only Main's own work reason
    else:
        raise LeftOut("it is not a request made through LLMClient.chat")
    if any(said.startswith("[original omitted from this record") for _, said in texts(request["messages"])):
        raise LeftOut("it carried a picture, sound or file whose original the record does not keep")
    request = {**{key: value for key, value in request.items() if key not in MOMENT}, "tools": request.get("tools") or None}
    # A role's model or account can be changed while its call waits: the answer says which route gave it. Without an account
    # "" says so, since None would let the send take the one the role is pinned to today.
    gave = usage.get("model_role_route") or {
        "model": request["model"], "use_local": request.get("use_local"),
        "credential_profile_id": request.get("model_account_override") or (usage.get("claudexor") or {}).get("requested_profile")}
    request.update(model=gave["model"], use_local=bool(gave.get("use_local")), model_account_override=gave.get("credential_profile_id") or "")
    # Claude signs a thought for the exact words before it: changed words would lose the thoughts of earlier turns and
    # the recorded words keep them, two differences instead of one. Every version is asked without them.
    for message in request["messages"]:
        retire_prefix_bound_reasoning(message)
    # A round on the local model still names the cloud model its task had.
    model = f"{usage.get('resolved_model')} (local)" if request["use_local"] else request["model"]
    return {"path": path, "at": str(facts.get("created_at"))[:16], "kind": facts.get("call_type"), "model": model,
            "request": request, "message": then.get("message") or {}, "usage": usage, "masked": (facts.get("redaction") or {}).get("count") or 0,
            "web": bool(body.get("allow_server_web_search") or (body.get("kwargs") or {}).get("allow_server_web_search"))}


def recorded_binding(root: Path, usage: dict) -> dict:
    """The endpoint and the key's fingerprint the usage ledger kept for the attempt that answered: the call itself names
    neither. Empty where the ledger kept none, and beside a copy of records without it."""
    from ouroboros import usage_store
    from ouroboros.usage_accounting import UsageAccountingError

    if not (ids := usage.get("ledger_attempt_ids")) or not (root / usage_store.STORE_REL).is_file():
        return {}
    try:
        with usage_store.hold(root, write=False, migrate=False, timeout_sec=5, inspect_only=True) as ledger:
            return (ledger.attempt(ids[-1]) or {}).get("provider_receipt_binding") or {}
    except (UsageAccountingError, OSError, sqlite3.Error):
        return {}


def rerouted(case: dict, model: str) -> dict:
    """The recorded request as another route of the same model gets it: without the account that answered and without
    the thoughts that only the recorded route can read."""
    from ouroboros.llm import LLMClient
    from ouroboros.provider_models import parse_model_route

    then, now = (re.split("[/=]", parse_model_route(name).model)[-1].replace(".", "-").lower() for name in (case["model"], model))
    if then != now:
        raise LeftOut(f"{case['model']} answered it, and {model} is not another route of that model")
    return {**case["request"], "model": model, "use_local": False, "model_account_override": "",
            "messages": LLMClient.sanitize_reasoning_on_model_switch(case["request"]["messages"], case["model"], model)}


def route(case: dict, named: bool = False) -> dict:
    """The provider and the address a new ask goes to, and who pays for it. The recorded words take no route they did not
    take then, ``LeftOut``, unless the person ``named`` this one: then ``moved`` says that they do."""
    from ouroboros.llm_ollama_guard import shown_address
    from ouroboros.llm_routing import resolve_target
    from ouroboros.provider_models import parse_model_route
    from ouroboros.transport_custody import carries_add_on_charge

    request, usage = case["request"], case["usage"]
    if carries_add_on_charge(request):
        raise LeftOut("its model or tools make the provider search the web, which this command never does")
    try:
        target = {"provider": "local"} if request.get("use_local") else resolve_target(request["model"])
    except Exception as exc:  # a connection removed or switched off since
        raise LeftOut(f"its route is not there today ({exc})") from None
    connection, address = str(target.get("connection") or "default"), str(target.get("base_url") or "")
    provider, then, moved = str(target["provider"]), recorded_binding(case["path"].parents[3], usage), ""
    was, now = parse_model_route(case["model"]), parse_model_route(request["model"])
    went, source = usage.get("connection") or was.connection or "default", ""
    if provider == "claudexor":
        source = now.model.partition("=")[0]  # whose subscription
    if usage.get("provider") != provider or went != connection or source and source != was.model.partition("=")[0]:
        moved = f"it went to {usage.get('provider')}/{went}; today it would go to {provider}/{connection}"
    elif then.get("endpoint") and address and then["endpoint"].rstrip("/") != address.rstrip("/"):
        moved = f"it went to {shown_address(then['endpoint'])}; today that connection is {shown_address(address)}"
    if moved and not named:
        raise LeftOut(moved)
    unsure = "" if moved or then.get("endpoint") or provider != "openai-compatible" else " (nothing beside this record says which server it went to)"
    if provider == "claudexor":
        account = request.get("model_account_override")
        payer = f"subscription account {account}" if account else "a subscription account its engine picks"
        place = f"{source}, through " + ("the installation's engine" if connection == "default" else f"engine {connection}")
    else:  # a key that was replaced since is another person's bill
        payer = f"connection {connection}" if connection != "default" else f"the installation's default {provider} key"
        key = hashlib.sha256(str(target.get("api_key") or "").encode("utf-8")).hexdigest()
        payer += ", not the key that paid then" if then.get("credential_sha256") not in (None, key) else ""
        place = (shown_address(address) if address else "this computer") + unsure
    server = hashlib.sha256((source or address).encode("utf-8")).hexdigest()  # the whole address may hold a password
    return {"moved": moved, "provider": provider, "address": place, "server": server,
            "payer": "nobody, it runs here" if provider == "local" else payer}


# --- what should differ ----------------------------------------------------------------------------------------------

def texts(node, at: str = ""):
    """Every value a request holds, as text, with its place."""
    if not isinstance(node, (dict, list)):
        yield at, node if isinstance(node, str) else json.dumps(node)
        return
    for key, item in node.items() if isinstance(node, dict) else enumerate(node):
        yield from texts(item, f"{at}/{key}")


def swap(node, old: str, new: str):
    """``node`` with ``old`` replaced by ``new`` in every text the model reads."""
    if isinstance(node, str):
        return node.replace(old, new)
    if isinstance(node, dict):
        return {key: item if key in WIRE else swap(item, old, new) for key, item in node.items()}
    return [swap(item, old, new) for item in node] if isinstance(node, list) else node


def replacing(pairs: list[list[str]]):
    def edit(request):
        for old, new in pairs:
            if not old or (changed := swap(request, old, new)) == request:
                raise LeftOut(f"the model did not read {old[:60]!r} in it")
            request = changed
        return request
    return edit


def standing_in(path: Path):
    """What one ``--with`` file changes: a Python file's own ``edit``, the present words of a tool module's tools, or the
    present text of a prompt file in place of the version the call was sent with."""
    if path.suffix == ".py":
        module = runpy.run_path(str(path))
        if "edit" in module:
            return module["edit"]
        present = {entry.name: entry.schema for entry in module["get_tools"]()}

        def described(request):
            for tool in request["tools"] or ():
                tool["function"] = present.get(tool["function"]["name"], tool["function"])
            return request
        return described
    versions: dict[str, str] = {}

    def git(*arguments: str) -> str:
        return subprocess.run(["git", "-C", str(path.parent), *arguments], capture_output=True, encoding="utf-8").stdout

    def edit(request):
        read = [text for _, text in texts(request)]
        for commit in git("log", "--format=%H", "--", path.name).split():
            if commit not in versions:
                versions[commit] = git("show", f"{commit}:./{path.name}").replace("\r\n", "\n").strip()
            if versions[commit] and any(versions[commit] in text for text in read):
                return swap(request, versions[commit], path.read_text(encoding="utf-8").strip())
        raise LeftOut(f"no committed version of {path.name} stands in it whole; --replace or a Python file can still change it")
    return edit


def version(request: dict, edits: list) -> dict:
    """The recorded request with these edits. Only what the model reads can differ, so an answer differs by nothing else."""
    changed = {key: request.get(key) for key in ("messages", "tools")}
    for edit in edits:
        before, draft = changed, copy.deepcopy(changed)
        try:
            given = edit(draft)  # it may write into the lists it got or put other ones in their place
            changed = {**draft, **(given or {})}
        except LeftOut:
            raise
        except Exception as exc:  # an edit written for one shape of request meets another
            raise LeftOut(f"its edit does not fit it ({type(exc).__name__}: {exc})") from None
        if changed == before or set(changed) != {"messages", "tools"}:
            raise LeftOut("an edit changes nothing in it" if changed == before else "an edit may change messages and tools only")
    return {**request, **changed}


# --- what is shown ---------------------------------------------------------------------------------------------------

def masked(value, tool: str = ""):
    from ouroboros.redaction import redact_call_projection

    return redact_call_projection(value, tool=tool).value


def shown(message: dict) -> dict:
    """An answer as it may be read and kept: what it says, and each tool call it proposes masked by that tool's rules."""
    content = message.get("content") or message.get("refusal") or ""
    if isinstance(content, list):
        content = "\n".join(str(part.get("text") or f"[{part.get('type')}]") for part in content if isinstance(part, dict))
    calls = []
    for call in message.get("tool_calls") or []:
        name, arguments = str((call.get("function") or {}).get("name")), (call.get("function") or {}).get("arguments") or "{}"
        try:
            arguments = json.loads(arguments)
        except (TypeError, ValueError):
            pass
        calls.append({"name": name, "arguments": masked(arguments, name)})
    return {"content": masked(str(content).strip()), "calls": calls}


def words(answer: dict) -> str:
    calls = [f"→ {call['name']} {json.dumps(call['arguments'], ensure_ascii=False)}" for call in answer["calls"]]
    return "\n".join(filter(None, [answer.get("error"), answer["content"], *calls])) or "(nothing)"


def glance(answer: dict) -> str:
    """The same answer in a line: the tools it asks for, else how it begins."""
    line = " + ".join(call["name"] for call in answer["calls"]) or " ".join(words(answer).split())
    return line if len(line) <= 90 else line[:89] + "…"


def difference(before: dict, after: dict) -> list[str]:
    old, new, rows = dict(texts(before)), dict(texts(after)), []
    for place in dict.fromkeys([*old, *new]):
        if old.get(place) != new.get(place):
            rows += difflib.unified_diff(*((side.get(place) or "").splitlines() for side in (old, new)), place, place, n=1, lineterm="")
    return masked("\n".join(rows)).splitlines()


def usd(value: float) -> str:
    return f"${value:.2f}" if value >= 0.1 or not value else f"${value:.4f}"


def price(case: dict, request: dict) -> float | None:
    """The most one answer as long as the recorded one costs: nothing is read from the cache, and what was cached then is
    written to it again. The provider's catalog says, else the owner's own tariff; ``None`` when neither does, or a
    subscription pays."""
    from ouroboros.manual_pricing import manual_pricing
    from ouroboros.pricing import estimate_cost_optional

    usage, model, provider = case["usage"], request["model"], case["provider"]
    if provider in ("local", "claudexor") or not usage.get("prompt_tokens"):
        return 0.0 if provider == "local" else None
    size = [sum(len(text) for _, text in texts(side)) for side in (request, case["request"])]
    read, wrote = usage["prompt_tokens"] * size[0] // max(size[1], 1), usage.get("completion_tokens") or 0
    cached = {"cache_write_tokens": sum(usage.get(key) or 0 for key in ("cached_tokens", "cache_write_tokens"))}
    known = [estimate_cost_optional(model, read, wrote, provider=provider, cache_usage=split) for split in (
        {**cached, "prompt_cache_ttl": usage.get("prompt_cache_ttl") or ""}, cached, {})]  # a model may price no writes
    tariff = manual_pricing(model, provider=provider) if known == [None] * 3 else None
    if tariff is not None:
        known = [(read * max(tariff[0], tariff[2] or 0) + wrote * tariff[3]) / 1_000_000]
    return max((value for value in known if value is not None), default=None)


def plan(case: dict, seen: dict) -> str:
    """What would be asked, where, for how much; what the record cannot give back; what differs, in full for the first
    of many calls (``seen``: each difference with the first call that has it); what was answered."""
    usage, most = case["usage"], case["most"]
    then = "" if usage.get("cost") is None else f" (it cost {usd(usage['cost'])} then)"
    facts = [f"its words go to {case['address']} ({case['request']['model']}), a route they did not take then"] if case["moved"] else []
    facts += [f"{len(case['got'])} answers are kept already"] if case["got"] else []
    facts += [f"{len(most)} answers cost " + ("no known sum" if None in most else f"at most about {usd(sum(most))}") + then,
              f"paid by {case['payer']}"] if most else []
    facts += [f"{case['masked']} masked secrets are read as masks"] if case["masked"] else []
    facts += ["the provider's web search was on then and is off now"] if case["web"] else []
    turns = [row for row in case["request"]["messages"] if row.get("role") == "assistant"]
    if turns and not any(row.get("reasoning_details") or row.get("reasoning_content") for row in turns):
        facts.append("the hidden reasoning of its earlier turns is in no version")
    changes = [row for _, request in case["versions"][1:] for row in difference(case["request"], request)]
    first, twin = not seen, seen.setdefault(tuple(changes), case["path"].name)
    if changes and not first:
        facts.append(f"it differs as {twin} does" if twin != case["path"].name else
                     f"it differs in its own way, {len(changes)} lines; name it alone to read them")
        changes = []
    head = (f"{case['path'].name}  {case['at']}  {case['kind']}  {usage.get('prompt_tokens') or 'unknown'} tokens read by "
            f"{case['model']}" + ("" if case["moved"] else f" at {case['address']}"))
    return "\n".join([head, *("   " + fact for fact in facts), *changes, "then: " + words(shown(case["message"])), ""])


# --- asking ----------------------------------------------------------------------------------------------------------

def ask(client, request: dict, provider: str) -> tuple[dict, dict]:
    extra = {"bypass_response_cache": True} if provider not in ("local", "claudexor") else {}  # repeats are new answers
    try:  # the ordinary speed, whose price the plan names, not the one the role has today
        message, usage = client.chat(**request, **extra, processing_preference="", allow_server_web_search=False,
                                     wait_for_resources=False, cache_affinity="reask")
    except Exception as exc:  # a refusal is a fact to show; an unusable reply keeps what the model gave
        error = masked(f"{type(exc).__name__}: {exc}")
        return {**shown(getattr(exc, "reply_message", None) or {}), "error": error}, getattr(exc, "usage", None) or {}
    return shown(message), usage


def lacking(case: dict, times: int):
    """The answers a call still lacks: every version ``times`` times, in turn, each round starting with another one, so
    that all meet the same hour."""
    for number in range(times):
        first = number % len(case["versions"])
        for name, request in case["versions"][first:] + case["versions"][:first]:
            if (name, number + 1) not in case["got"]:
                yield name, number + 1, request


def fingerprint(case: dict, request: dict) -> str:
    """What was asked and where, so that a kept answer stands for nothing else."""
    return hashlib.sha256(json.dumps([case["server"], request], default=str).encode("utf-8")).hexdigest()[:16]


def kept(file: Path | None) -> dict:
    """The answers an earlier run left in ``file``, each under exactly what was asked: a changed edit is asked anew. A
    failure is no answer."""
    if not (file and file.exists()):
        return {}
    with open(file, encoding="utf-8") as rows:
        return {(row["call"], row["version"], row["request"], row["number"]): row
                for row in map(json.loads, rows) if "error" not in row}


def bill(sent: list, spent: list) -> str:
    """What this run has cost so far: ``sent`` holds every ask, ``spent`` the cost of each that came back."""
    unknown = f"; {spent.count(None)} answers named no cost" if None in spent else ""
    under_way = f"; {len(sent) - len(spent)} more were under way and may be billed too" if len(sent) > len(spent) else ""
    return f"Spent {usd(sum(filter(None, spent)))}{unknown}{under_way}. This is not in the installation's Costs."


def ask_all(cases: list[dict], args: argparse.Namespace, sent: list, spent: list, counting: threading.Lock, save) -> None:
    """Every answer that is still missing. Different calls go side by side; the answers to one follow each other, since
    each is read from the last one's cache. An answer is counted and kept before it is printed: it is paid for, and
    whoever reads the output may be slow or gone."""
    from ouroboros.llm import LLMClient

    client, speaking = LLMClient(), threading.Lock()

    def one(case: dict) -> None:
        for name, number, request in lacking(case, args.times):
            sent.append(name)
            answer, usage = ask(client, request, case["provider"])
            account, cost = ((usage.get("claudexor") or {}).get("route") or {}).get("credentialProfileId"), usage.get("cost")
            paid = ", ".join(filter(None, [account, "" if cost is None else usd(cost)]))
            try:
                with counting:
                    spent.append(cost)
                    case["got"][name, number] = answer
                    if save:
                        save.write(json.dumps({
                            "call": str(case["path"]), "version": name, "number": number, "request": fingerprint(case, request), **answer,
                            "cost": cost, "route": request["model"], "address": case["address"], "account": account,
                            "served_by": usage.get("response_provider"), "model": usage.get("resolved_model")}, ensure_ascii=False) + "\n")
            finally:
                with speaking:
                    print(f"\n=== {case['path'].name}: {name}, {number}" + (f" ({paid})" if paid else "") + f"\n{words(answer)}")
            if answer.get("error") and not (answer["content"] or answer["calls"] or usage):
                return  # refused before the model read it: the next would be too

    with ThreadPoolExecutor(args.at_once) as pool:
        jobs = [pool.submit(one, case) for case in cases]
        while (seen := wait(jobs, 1, FIRST_EXCEPTION)).not_done and not any(job.exception() for job in seen.done):
            pass  # awake every second, so that a stop is heard on Windows too
        pool.shutdown(wait=False, cancel_futures=True)
    for job in seen.done:
        job.result()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("calls", nargs="+", metavar="CALL")
    parser.add_argument("--replace", nargs=2, action="append", default=[], metavar=("OLD", "NEW"))
    parser.add_argument("--with", dest="files", nargs="+", action="append", default=[], metavar="FILE", type=Path)
    parser.add_argument("--times", type=int, default=3)
    parser.add_argument("--through", metavar="MODEL", help="ask another route of the same model")
    parser.add_argument("--at-once", type=int, default=1, metavar="N", help="ask this many calls at a time")
    parser.add_argument("--up-to", type=float, metavar="USD", help="ask, if everything asked for fits this sum")
    parser.add_argument("--save", type=Path, metavar="FILE", help="keep each answer there, one JSON row each; ask only what it lacks")
    args = parser.parse_args(argv)
    if args.times < 1 or args.at_once < 1 or (args.up_to is not None and args.up_to <= 0):
        parser.error("--times, --at-once and --up-to are more than zero")
    try:
        earlier = kept(args.save)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"{args.save} is not a file of answers this command kept ({type(exc).__name__}: {exc})")
    for stream in (sys.stdout, sys.stderr):  # a pipe on Windows speaks the system's code page, not everyone's words
        stream.reconfigure(encoding="utf-8", errors="backslashreplace", line_buffering=True)
    sys.path.insert(0, str(REPO))
    found = [path for call in args.calls for path in sorted({Path(hit).resolve() for hit in glob.glob(call)} | {
        path for folder in glob.glob(str(Path(call).parent)) for path in folded(Path(folder).resolve(), Path(call).name)})
        or [Path(call).resolve()]]
    if missing := [str(path) for path in [*found, *(path for files in args.files for path in files)]
                   if not path.exists() and path not in folded(path.parent)]:
        parser.error(f"not there: {', '.join(missing)}")
    kinds = {row: json.loads(row.read_bytes() if row.exists() else folded(row.parent)[row]()) for path in found
             for row in (sorted({*path.glob("*_request.json"), *folded(path, "*_request.json")}) if path.is_dir() else [path])}
    paths = [path for path, facts in kinds.items() if facts.get("call_type") not in COPIES]
    if not paths:
        parser.error("no recorded request of LLMClient.chat there")
    listing = args.up_to is None and not args.replace and not args.files and any(path.is_dir() for path in found)

    # The product's own door for a script beside an installation: its keys and engine are used, its settings and ledger
    # are not written, and the run keeps a ledger of its own. That folder also holds the private requests asked here,
    # so it goes when the run ends.
    from ouroboros.review_run_isolation import ATTACH_HOME_ENV, isolate_review_data

    host = Path(os.environ.get("OUROBOROS_DATA_DIR") or [*paths[0].parents][:4][-1])  # DATA/observability/calls/TASK/CALL
    own = Path(tempfile.mkdtemp(prefix="ouroboros-reask-"))
    atexit.register(shutil.rmtree, own, ignore_errors=True)

    sent, spent, counting = [], [], threading.Lock()

    def stopped(*_):  # at once, not after the answers under way; every one that came is counted and kept
        try:
            if sent and counting.acquire(timeout=1):
                last = threading.Thread(target=print, args=(f"\nStopped. {bill(sent, spent)}",), kwargs={"file": sys.stderr}, daemon=True)
                last.start(), last.join(1)  # and no longer, if nobody reads it
        finally:
            for _ in range(20):  # an ask that was just going out may still be writing there
                if own.exists():
                    shutil.rmtree(own, ignore_errors=True)
            os._exit(1)
    for sign in {signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)}:  # a closed terminal hangs up
        signal.signal(sign, stopped)
    engine = args.up_to is not None and any(str(args.through or kinds[path].get("model")).startswith("claudexor") for path in paths)
    try:
        isolate_review_data(host_data=host, drive_root=str(own), run_cap=str(args.up_to or 1), attach_host_engine=engine)
    except RuntimeError as exc:
        parser.error(f"{exc}. OUROBOROS_DATA_DIR names the installation whose keys and engine ask")
    from ouroboros.config import apply_settings_to_env, load_settings
    from ouroboros.utils import TRANSPORT_NO_PROXY_ENV, WORKER_PROCESS_ENV

    apply_settings_to_env(load_settings())
    # The installation's server owns its local model; this process learns its window and port as a worker does.
    os.environ[WORKER_PROCESS_ENV] = "1"
    os.environ.setdefault(TRANSPORT_NO_PROXY_ENV, "0")  # that flag alone would pass by the system's proxy
    if (serving := host / "state" / "server_port.bindings.json").is_file():
        (own / "state").mkdir(exist_ok=True)
        shutil.copy(serving, own / "state")
    try:
        edits = ([("new words", [replacing(args.replace)])] if args.replace else []) + [
            (" + ".join(map(str, files)), [standing_in(path.resolve()) for path in files]) for files in args.files]
    except KeyError:
        parser.error("a Python file after --with has edit(request) or is a tool module with get_tools()")
    cases, seen = [], {}
    for path in paths:
        try:
            case = recorded(path)
            if listing:
                print(f"{path}\n   {case['at']}  {case['kind']}  {case['usage'].get('prompt_tokens') or 'unknown'} tokens read by "
                      f"{case['model']}  → {glance(shown(case['message']))}")
                continue
            if args.through:
                case["request"] = rerouted(case, args.through)
            case.update(route(case, bool(args.through)))
            case["versions"] = [("same words", case["request"]), *((name, version(case["request"], steps)) for name, steps in edits)]
            case["got"] = {(name, number): earlier[key] for name, request in case["versions"] for number in range(1, args.times + 1)
                           if (key := (str(path), name, fingerprint(case, request), number)) in earlier}
            most = {name: price(case, request) for name, request in case["versions"]}
            case["most"] = [most[name] for name, _, _ in lacking(case, args.times)]
        except LeftOut as why:
            print(masked(f"left out: {path.name}: {why}\n"), file=sys.stderr)
            continue
        cases.append(case)
        print(plan(case, seen))
    if listing or not cases:
        return 0 if listing else 2

    most, held = [value for case in cases for value in case["most"]], sum(len(case["got"]) for case in cases)
    priced = [value for value in most if value is not None]
    print(f"{len(most)} answers" + (f" beside the {held} in {args.save}" if held else "")
          + (f": at most about {usd(sum(priced))}, when none is read from the cache and each is as long as the recorded one" if priced else "")
          + (f"; {len(most) - len(priced)} have no price in dollars, so only their number bounds those" if len(priced) < len(most) else "")
          + f". Paid by {'; '.join(dict.fromkeys(case['payer'] for case in cases))}.")
    if moved := [case["address"] for case in cases if case["moved"] and case["most"]]:
        print(f"The recorded words of {len(moved)} calls go to {', '.join(dict.fromkeys(moved))}, a route they did not take then.")
    if most and (args.up_to is None or sum(priced) > args.up_to):
        print("Nothing was asked. " + ("Add --up-to USD to ask." if args.up_to is None else f"That does not fit --up-to {args.up_to:g}."))
        return 0 if args.up_to is None else 2
    save = args.save and os.fdopen(os.open(args.save, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "w", encoding="utf-8",
                                   errors="backslashreplace", buffering=1)

    if any(case["provider"] == "claudexor" for case in cases):  # known only now: a role can move to a subscription while its call waits
        os.environ[ATTACH_HOME_ENV] = str(host / "claudexor")
    try:
        ask_all(cases, args, sent, spent, counting, save)
    except OSError as exc:  # the file or whoever reads the output is gone
        print(f"\nStopped: {exc}. {bill(sent, spent)}", file=sys.stderr)
        return 1
    for case in cases:
        lines = {name: [glance(case["got"][name, number]) for number in range(1, args.times + 1) if (name, number) in case["got"]]
                 for name, _ in case["versions"]}
        print(f"\n=== {case['path'].name}, in a line each", f"   then: {glance(shown(case['message']))}",
              *(f"   {name}: {' | '.join(row) or '(not asked)'}" for name, row in lines.items()), sep="\n")
    failed = sum("error" in answer for case in cases for answer in case["got"].values())
    short = f" {failed} answers failed and {len(most) - len(spent)} were not asked after that." if failed else ""
    print(f"\n{LIMITS}\n{bill(sent, spent)}{short}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
