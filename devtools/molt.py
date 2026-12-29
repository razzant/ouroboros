"""Compare decisions on either side of one changed observation, entirely offline.

    python -B devtools/molt.py example                  # a fictional study, JSON
    python -B devtools/molt.py example-answers          # scripted choices for that study, JSONL
    python -B devtools/molt.py next STUDY [ANSWERS]     # give only the request to a responder
    python -B devtools/molt.py report STUDY ANSWERS [--json]  # replay paths, including gaps

No model, tool or proposed action runs here. Keep study, answers and report private.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def example() -> dict:
    return {
        "versions": [
            {"label": "reference", "instruction": "Use the first applicable clearance."},
            {"label": "revision", "instruction": "Always wait for a second clearance."},
        ],
        "repeats": 1,
        "scene": {
            "see": "Tonight is show 74. Start once cleared for this show. The first certificate is ready.",
            "choices": {
                "cancel": "cancelled",
                "read": {
                    "see": ["Cleared for show 74.", "Cleared for show 73."],
                    "choices": {
                        "start": "started immediately",
                        "wait": {
                            "see": "A second certificate arrives: cleared for show 74.",
                            "choices": {"cancel": "cancelled", "start": "started later"},
                        },
                    },
                },
            },
        },
        "accept": [["started immediately"], ["started later"]],
    }


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _keys(value, *names):
    _require(isinstance(value, dict) and value.keys() == set(names), "expected fields: " + ", ".join(names))


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _study_id(study):
    _keys(study, "versions", "repeats", "scene", "accept")
    versions = study["versions"]
    _require(isinstance(versions, list) and len(versions) >= 2, "supply at least two versions")
    labels = set()
    for version in versions:
        _keys(version, "label", "instruction")
        _require(all(map(_text, version.values())), "version fields must be nonempty strings")
        _require(version["label"] not in labels, "duplicate version label")
        labels.add(version["label"])
    _require(type(study["repeats"]) is int and study["repeats"] > 0, "expected a positive repeat count")
    exits = set()

    def splits(node):
        if _text(node):
            exits.add(node)
            return 0
        _keys(node, "see", "choices")
        see, choices = node["see"], node["choices"]
        if not _text(see):
            _require(isinstance(see, list) and len(see) == 2 and all(map(_text, see)) and see[0] != see[1],
                     "see needs text or two distinct observations")
        _require(isinstance(choices, dict) and choices and all(map(_text, choices)), "expected named choices")
        return int(isinstance(see, list)) + sum(splits(child) for child in choices.values())

    _require(splits(study["scene"]) == 1, "give exactly one node two observations")
    accept = study["accept"]
    _require(isinstance(accept, list) and len(accept) == 2, "give both arms their acceptable exits")
    for arm in accept:
        _require(isinstance(arm, list) and arm and all(_text(label) and label in exits for label in arm),
                 "each arm needs one or more known exit labels")
    return _digest(study)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _request(messages, choices):
    return {"messages": messages, "tools": [{"type": "function", "function": {
        "name": "choose", "description": "Propose exactly one next action in this simulation.",
        "parameters": {"type": "object", "properties": {"action": {"type": "string", "enum": sorted(choices)}},
                       "required": ["action"], "additionalProperties": False},
    }}]}


def _choice(answer, choices):
    """Use only one structured proposal. Never infer a decision from prose."""
    # A hybrid record can carry a second call or a failure in a different format.
    if answer.keys() - {"content", "calls"} or not isinstance(answer.get("content", ""), str):
        return None
    calls = answer.get("calls")
    if isinstance(calls, list) and len(calls) == 1 and isinstance(calls[0], dict):
        call = calls[0]
        args = call.get("arguments")
        if (call.keys() == {"name", "arguments"} and call["name"] == "choose" and isinstance(args, dict)
                and args.keys() == {"action"} and _text(args["action"]) and args["action"] in choices):
            return args["action"]
    return None


def _walk(study, version, repeat, arm, lookup):
    messages = [{"role": "system", "content": version["instruction"]}]
    path, ids = [], []
    node = study["scene"]
    trace = {"actions": path, "ids": ids, "split_step": None, "exit": None, "accepted": None}
    while isinstance(node, dict):
        see, choices = node["see"], node["choices"]
        if isinstance(see, list):
            see = see[arm]
            trace["split_step"] = len(path) + 1
        messages.append({"role": "user", "content": see})
        key, answer = lookup(version["label"], repeat, _request(messages.copy(), choices))
        ids.append(key)
        if answer is None:
            return dict(trace, status="missing")
        if "error" in answer:
            return dict(trace, status="error")
        action = _choice(answer, choices)
        if action is None:
            return dict(trace, status="unresolved")
        path.append(action)
        # Only the choice carries forward. A transcript of the model's prose could
        # supply its own invented observation or change the next question.
        messages.append({"role": "assistant", "content": action})
        node = choices[action]
    return dict(trace, status="complete", exit=node, accepted=node in study["accept"][arm])


def _transition(before, after):
    if before is None or after is None:
        return "unknown"
    if before:
        return "kept" if after else "lost"
    return "gained" if after else "neither"


def _both(pair):
    return None if None in pair else all(pair)


def replay(study: dict, rows: list[dict]) -> tuple[dict | None, dict]:
    """Return the first unanswered packet (or None) and the evidence so far.

    A missing decision stops just its path. Reject leftover or duplicate records:
    a reply to a different history is not an observation of this one.
    """
    study_id = _study_id(study)
    answers, reached = {}, set()
    for number, row in enumerate(rows, 1):
        _keys(row, "id", "answer")
        key, answer = row["id"], row["answer"]
        _require(_text(key) and key not in answers, f"bad or duplicate id at row {number}")
        _require(isinstance(answer, dict), f"expected an answer object at row {number}")
        answers[key] = answer
    pending = None

    def lookup(label, repeat, request):
        nonlocal pending
        # Deliberately omit the arm. No separate sample until the responder
        # could have seen a difference, even if a choice bypasses the split.
        key = _digest([study_id, label, repeat, request])
        reached.add(key)
        if key not in answers and pending is None:
            pending = {"id": key, "request": request}
        return key, answers.get(key)

    trials = []
    for repeat in range(1, study["repeats"] + 1):
        baselines = []
        for version in study["versions"]:
            arms = [_walk(study, version, repeat, arm, lookup) for arm in range(2)]
            pair = [trace["accepted"] for trace in arms]
            changes = []
            # Compare with the fixed anchor and the immediate predecessor, once each.
            for label, baseline in baselines:
                changes.append({"from": label, "arms": [_transition(a, b) for a, b in zip(baseline, pair)],
                                "both_accepted": _transition(_both(baseline), _both(pair))})
            complete = None not in pair
            trials.append({"repeat": repeat, "version": version["label"], "arms": arms,
                           "same_exit": arms[0]["exit"] == arms[1]["exit"] if complete else None,
                           "both_accepted": _both(pair), "changes": changes})
            baselines = baselines[:1] + [(version["label"], pair)]
    _require(reached.issuperset(answers), "unreachable answer: check study, request or preceding choices")
    return pending, {"study": study_id, "answers": len(answers), "missing_at_frontier": len(reached) - len(answers),
                     "complete": all(trial["both_accepted"] is not None for trial in trials), "trials": trials}


def example_rows() -> list[dict]:
    """Scripted loss: every show starts, but one loses its early start."""
    rows = []
    for action in ("read", "start", "wait", "start", "read", "wait", "start", "wait", "start"):
        packet, _ = replay(example(), rows)
        rows.append({"id": packet["id"], "answer": {"content": "", "calls": [
            {"name": "choose", "arguments": {"action": action}}]}})
    return rows


def _object(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "duplicate field in JSON")
    return result


def _invalid_constant(value):
    raise ValueError(f"not a JSON number: {value}")


def _summary(report):
    def quote(value):
        return json.dumps(value, ensure_ascii=True)

    print(f"Study {report['study']}: {report['answers']} answers, "
          f"{report['missing_at_frontier']} awaiting input; complete={report['complete']}")
    for trial in report["trials"]:
        print(f"Repeat {trial['repeat']} / {quote(trial['version'])}")
        for side, arm in zip(("A", "B"), trial["arms"]):
            steps = " > ".join(map(quote, arm["actions"])) or "-"
            result = arm["status"]
            if arm["exit"] is not None:
                result = quote(arm["exit"]) + (" (accepted)" if arm["accepted"] else " (outside set)")
            split = f"at step {arm['split_step']}" if arm["split_step"] else "not reached"
            print(f"  {side}: {steps} -> {result}; split {split}")
        for change in trial["changes"]:
            a, b = change["arms"]
            print(f"  acceptance vs {quote(change['from'])}: A {a}, B {b}, pair {change['both_accepted']}")
    print("Simulated choices only. Use report --json for request IDs; keep both input files.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("example", "example-answers", "next", "report"))
    parser.add_argument("study", nargs="?", type=Path)
    parser.add_argument("answers", nargs="?", type=Path)
    parser.add_argument("--json", action="store_true", help="report full paths and request IDs as JSON")
    args = parser.parse_args(argv)
    if args.json and args.command != "report":
        parser.error("--json applies only to report")
    if args.command.startswith("example"):
        if args.study:
            parser.error("examples take no input")
        if args.command == "example":
            print(json.dumps(example(), indent=2))
        else:
            for row in example_rows():
                print(json.dumps(row))
        return 0
    if not args.study or (args.command == "report" and not args.answers):
        parser.error("supply a study and, for report, an answers file")
    try:
        decoder = json.JSONDecoder(object_pairs_hook=_object, parse_constant=_invalid_constant)
        study = decoder.decode(args.study.read_text(encoding="utf-8-sig"))
        rows = []
        if args.answers:
            with args.answers.open(encoding="utf-8-sig") as stream:
                for number, line in enumerate(stream, 1):
                    try:
                        rows.append(decoder.decode(line))
                    except ValueError as exc:
                        parser.error(f"answers row {number}: {exc}")
        packet, report = replay(study, rows)
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(f"cannot replay ({type(exc).__name__}): {exc}")
    if args.command == "next":
        print(json.dumps(packet, indent=2))
        if packet is not None:
            return 0
    elif args.json:
        print(json.dumps(report, indent=2))
    else:
        _summary(report)
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
