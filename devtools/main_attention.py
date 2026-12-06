"""Compare first model actions on fictional room events. No tool dispatcher or agent loop."""

import argparse
import hashlib
import json
import re
import secrets
import sys
from pathlib import Path


def snapshot():
    from ouroboros.tools import control, core, project_journal

    names = ("send_user_message", "update_focus", "escalate", "finish_task", "update_scratchpad")
    entries = {entry.name: entry.schema for module in (control, core, project_journal)
               for entry in module.get_tools()}
    return {
        "system": Path("prompts/SYSTEM.md").read_text(encoding="utf-8"),
        "tools": [{"type": "function", "function": entries[name]} for name in names],
    }


def compare(paths, model, selected, *, client=None):
    policies = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    cases = Path(__file__).with_name("main_attention_cases.jsonl").read_text(encoding="utf-8").splitlines()
    if selected and not selected <= set(range(1, len(cases) + 1)):
        raise SystemExit(f"Choose case numbers between 1 and {len(cases)}.")
    if model:
        from ouroboros._usage_response import response_finish_reason, usage_reply_usability
        from ouroboros.llm import LLMClient
        from ouroboros.model_wait import current_model_wait
        from ouroboros.provider_models import parse_claudexor_model

        source, native = parse_claudexor_model(model)
        if source != "codex" or not selected:
            raise ValueError("Choose a configured Claudexor Codex route and explicit case numbers.")
        if current_model_wait() is not None:
            raise ValueError("Run in a comparison context without an owner-facing model wait.")
        if client is None:
            client = LLMClient()
        operations, attempts = set(), set()
    for number, line in enumerate(cases, 1):
        if selected and number not in selected:
            continue
        facts = json.loads(line)
        for arm in ((0, 1) if number % 2 else (1, 0)):
            policy = policies[arm]
            request = {
                "messages": [{"role": "system", "content": policy["system"]},
                             {"role": "user", "content": facts + "\n\nTake your next step."}],
                "tools": policy["tools"], "reasoning_effort": "medium", "max_tokens": 4096,
                "tool_choice": "auto", "wait_for_resources": False,
            }
            digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
            row = {"case": number, "arm": arm, "parameters_sha256": digest}
            if model:
                row["requested_model"] = native
                try:
                    message, usage = client.chat(model=model, **request)
                except Exception as exc:
                    row.update(_failure(exc))
                    print(json.dumps(row), flush=True)
                    raise SystemExit(f"Comparison stopped at case {number}, arm {arm}.") from None
                row.update(_receipt(usage))
                operation, physical = row["operation_id"], row["ledger_attempt_ids"]
                # A single surviving ID does not prove the original receipt named one attempt.
                distinct = (operation and operation not in operations and len(physical) == 1
                            and len(usage["ledger_attempt_ids"]) == 1
                            and physical[0] not in attempts)
                operations.add(operation)
                attempts.update(physical)
                row["route_matched"] = bool(
                    distinct and row["provider"] == "claudexor" and row["outcome"] == "completed"
                    and row["route_source"] == source and row["route_model"] == native
                    and not (row["substituted"] or row["account_rotated"] or row["served_model_conflict"])
                )
                row.update(finish_reason=_token(response_finish_reason(usage, message)[1]),
                           response_status=_token(_mapping(usage).get("response_status")),
                           usability=usage_reply_usability(usage, message), refused=bool(_mapping(message).get("refusal")),
                           content=_mapping(message).get("content"), tool_calls=_mapping(message).get("tool_calls", []))
            print(json.dumps(row), flush=True)


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _token(value):
    from ouroboros.utils import sanitize_tool_result_for_log

    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}", value):
        if sanitize_tool_result_for_log(value) == value:
            return value
    return None


def _attempt_ids(refs):
    return [ref for ref in refs if _token(ref)] if isinstance(refs, (list, tuple)) else []


def _receipt(usage, exc=None):
    usage = _mapping(usage)
    operation = _mapping(usage.get("claudexor"))
    route = _mapping(operation.get("route") or getattr(exc, "route", None))
    attempts = _attempt_ids(usage.get("ledger_attempt_ids"))
    if exc is not None:
        attempts.extend(_attempt_ids(getattr(exc, "ledger_attempt_ids", None)))
        capture = getattr(exc, "physical_attempt_capture", None)
        attempts.extend(_attempt_ids((getattr(exc, "attempt_id", None), getattr(capture, "attempt_id", None))))
        attempts = list(dict.fromkeys(attempts))
    observed = [_token(route[k]) for k in ("actualModel", "observedModel") if route.get(k) is not None]
    custody = _mapping(operation.get("result_custody"))
    digest = _mapping(custody.get("response_ref")).get("sha256")
    return {"operation_id": _token(operation.get("operation_id")) or _token(getattr(exc, "operation_id", None)),
            "ledger_attempt_ids": attempts, "response_sha256": digest if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) else None,
            "provider": _token(usage.get("provider")), "outcome": _token(operation.get("outcome")),
            "route_source": _token(route.get("source")), "route_model": _token(route.get("model")),
            "served_model": observed[0] if len(set(observed)) == 1 else None,
            "served_model_conflict": any(model is None or model != route.get("model") for model in observed),
            "account_rotated": bool(operation.get("account_rotation")),
            "substituted": bool(operation.get("substituted") or operation.get("served_other_model"))}


def _failure(exc):
    context = _mapping(_mapping(getattr(exc, "problem", None)).get("context"))
    row = _receipt(getattr(exc, "usage", None), exc)
    row.update(error=_token(type(exc).__name__), call_stage="client.chat", code=_token(getattr(exc, "code", None)),
               stage=_token(context.get("stage")), cause=_token(context.get("errorCode")),
               vendor_code=_token(context.get("vendorCode")), reason=_token(context.get("reason")),
               parameter=_token(context.get("parameter")), route_matched=False)
    if isinstance(context.get("generationStarted"), bool):
        row["generation_started"] = context["generationStarted"]
    if row["code"] == "model_substituted":
        row["substituted"] = True
        row["refused_observed_model"] = _token(context.get("observed_model"))
    return row


def blind(choices, key_path):
    """Keep arm order, transport evidence and call IDs out of the grading packet."""
    rows = [json.loads(line) for line in choices.read_text(encoding="utf-8").splitlines()]
    secrets.SystemRandom().shuffle(rows)
    with key_path.open("x", encoding="utf-8") as key:
        for row in sorted(rows, key=lambda item: item["case"]):
            label = secrets.token_hex(8)
            print(json.dumps({"id": label, **row}), file=key)
            calls = row.get("tool_calls") or []
            actions = [_mapping(call).get("function") for call in calls] if isinstance(calls, list) else None
            print(json.dumps({"id": label, "case": row["case"], "content": row.get("content"), "actions": actions}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("snapshot", help="capture the policy and tool schemas from the current source directory")
    pair = sub.add_parser("compare", help="print paired request hashes, or obtain model choices with --model")
    pair.add_argument("policy", nargs=2, type=Path, metavar="SNAPSHOT")
    pair.add_argument("--model", help="request one completion per arm and case on this configured Claudexor Codex route")
    pair.add_argument("--case", type=int, action="append", help="limit to this case number (repeatable)")
    grade = sub.add_parser("blind", help="print arm-masked choices for grading and save a private key")
    grade.add_argument("choices", type=Path)
    grade.add_argument("--key", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    if args.command == "snapshot":
        print(json.dumps(snapshot()))
    elif args.command == "blind":
        blind(args.choices, args.key)
    else:
        compare(args.policy, args.model, set(args.case or ()))


if __name__ == "__main__":
    main()
