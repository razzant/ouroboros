"""The resident ``[Current review decisions]`` row carries the owner's 6A content behind one address table.

Pure, synthetic: an incident-shaped plan history (earlier-schema waves with reviewer receipts, repeated
readers and decision-bearing attachments, then the plan record's asks and objections) and a ledger-shaped
commit history. No drive, no producer, no provider.
"""
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest

from ouroboros import review_history_view as view
from ouroboros import review_resident_rows as resident

TASK = "incident-task"
WAVES, REVIEWERS, FINDINGS, ASKS = 8, 4, 3, 3
FINDING = "The spec names no rollback path for the migrated store; a failed upgrade leaves the task half-moved. "
RATIONALE = "Rejected: the migration is write-once and the old store is retained until the new one is verified. "
RECOMMENDATION = "Add an explicit rollback step before the upgrade cut-over."
ATTACHMENT = "OWNER DECISION 3A: keep the typed facts resident, bodies go by address. " * 40
LETTER = "Reviewers, please check the revised rollback path against your earlier objection. " * 10
REPLY = "The rollback path is now explicit; I withdraw the objection on the store but hold the one on timing. " * 12
OBJECTION = "The cut-over window is not bounded; a slow provider makes the upgrade unbounded. "


def ref(name, payload):
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path = f"source_handles/context_checkpoints/{name}.json"
    return {"kind": "task_source", "root": "artifact_store", "path": path, "size": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "read": {"tool": "read_file", "arguments": {"root": "artifact_store", "path": path, "start_line": 1,
                                                        "max_lines": 2000, "start_char": 0}}}


def address(source, field=""):
    """The earlier-schema producer's address object: the immutable ref, a display alias and the reader."""
    return {"source_ref": source, "field": field, "file": "/display/artifacts/" + source["path"],
            "read": {"tool": "read_file", "arguments": {"root": "artifact_store", "path": source["path"]}}}


def receipt(seed, chars):
    return {"route_fingerprint": hashlib.sha256(seed.encode()).hexdigest(), "manifest": seed * (chars // len(seed) + 1)}


def wave(n, *, receipt_chars=600):
    fingerprint = format(n, "064x")
    source = ref(f"plan-review-wave-{n:04d}-{fingerprint[:8]}", {"cycle_index": n})
    findings = [{"finding_id": f"s{j % REVIEWERS}:f{n}-{j}", "class": "blocking" if j == 0 else "note",
                 "slot": f"s{j % REVIEWERS}", "summary": FINDING + f"(wave {n}, finding {j})",
                 "recommendation": RECOMMENDATION} for j in range(FINDINGS)]
    dispositions = [{"finding_id": f["finding_id"], "decision": "reject" if j else "defer",
                     "rationale": RATIONALE + f"(wave {n}, finding {j})"} for j, f in enumerate(findings)]
    outputs = []
    for j in range(REVIEWERS):
        seed = f"wave{n}-seat{j}-"
        outputs.append({"slot_id": f"s{j}", "model": f"provider/model-{j}", "route": {"provider": "p", "profile": f"acct{j}"},
                        "auth_route_receipt": receipt(seed + "auth", receipt_chars),
                        "profile_continuity_receipt": receipt(seed + "profile", receipt_chars),
                        "prompt_ref": {**ref(seed + "prompt", {"seed": seed}), "size": receipt_chars},
                        "response_ref": {**ref(seed + "response", {"seed": seed}), "size": receipt_chars},
                        "review_thread_receipt": receipt(seed + "thread", receipt_chars),
                        "text": f"Reviewer s{j} on wave {n}: " + "the argument stands as recorded. " * 40,
                        "request_source": address(source, f"reviewer_outputs[{j}]")})
    return {"cycle_index": n, "request_fingerprint": fingerprint, "spec_hash": format(n * 7, "064x"),
            "spec": {"goal": f"Ship revision {n}", "decisions": [{"id": "d1", "choice": "A", "why": "owner"}]},
            "plan_prose": f"Plan prose of wave {n}. " * 20, "aggregate": "REVISE_PLAN" if n < WAVES else "GREEN",
            "closed": True, "paid": True, "findings": findings, "dispositions": dispositions,
            "author_disposition": {"disposition": "revise", "rationale": RATIONALE + f"(author, wave {n})"},
            "closure_notes": [f"Closed after wave {n}."], "reviewed_at": f"2026-10-13T{n:02d}:00:00Z",
            "source": address(source), "spec_address": address(source, "spec"),
            "evidence": {"attached": [{"locator": f"decision-{n}.md", "text": ATTACHMENT}],
                         "files": [{"path": f"docs/plan-{n}.md", "sha256": "f" * 64}]},
            "evidence_source": address(source, "evidence_manifest_full"),
            "coverage_source": address(source, "actors / dialogue_delivery"),
            "reviewer_outputs": outputs,
            "reviewers": [{"slot_id": f"s{j}", "model": f"provider/model-{j}", "route": {"provider": "p"}, "ok": True,
                           "carried_findings": deepcopy(findings)} for j in range(REVIEWERS)],
            "historical_feedback": []}


def legacy_decisions(w):
    source = w["source"]["source_ref"]
    rows = []
    for finding in w["findings"]:
        answers = [d for d in w["dispositions"] if d["finding_id"] == finding["finding_id"]]
        rows.append({"decision_kind": "plan_finding", "cycle_index": w["cycle_index"], "request_fingerprint": w["request_fingerprint"],
                     "spec_hash": w["spec_hash"], "finding_id": finding["finding_id"], "remark": finding["summary"],
                     "status": {"reviewer_class": finding["class"], "aggregate": w["aggregate"], "closed": w["closed"],
                                "author_decisions": [d["decision"] for d in answers]},
                     "reason": {"reviewer_recommendation": finding["recommendation"],
                                "author_rationales": [d["rationale"] for d in answers]},
                     "history_role": "open" if answers and answers[0]["decision"] == "defer" else "historical",
                     "source": address(source, "findings / dispositions / reviewer_outputs")})
    rows.append({"decision_kind": "plan_author", "cycle_index": w["cycle_index"], "request_fingerprint": w["request_fingerprint"],
                 "remark": "Author disposition", "status": deepcopy(w["author_disposition"]), "reason": w["author_disposition"]["rationale"],
                 "history_role": "historical", "source": address(source, "author_disposition")})
    rows.append({"decision_kind": "plan_closure", "cycle_index": w["cycle_index"], "request_fingerprint": w["request_fingerprint"],
                 "remark": "Recorded closure notes", "status": {"aggregate": w["aggregate"], "closed": w["closed"]},
                 "reason": deepcopy(w["closure_notes"]), "history_role": "historical", "source": address(source, "closure_notes")})
    return rows


def ask(n):
    """The plan record's ask ``a<n>`` with retained replies (the organ producer's round shape)."""
    reviewers, replies = [], {}
    for j in range(REVIEWERS):
        reply = ref(f"review-ledger-rec-a{n}-s{j}-response", {"ask": n, "seat": j})
        reply_ref = {"role": "response", "part": "", "seat_id": f"s{j}", "chars": len(REPLY), "status": "retained",
                     "ref": reply, "task_id": TASK}
        replies[f"s{j}"] = reply_ref
        reviewers.append({"seat_id": f"s{j}", "model": f"provider/model-{j}", "status": "answered",
                          "response": {"text": REPLY + f"(ask {n}, seat {j})", "source": reply_ref}})
    return ({"plan_ask": f"a{n}", "revision": n, "ts": f"2026-10-16T{n:02d}:00:00Z", "message": LETTER,
             "review_record_id": f"rec-a{n}", "attached": [{"locator": "spec.md", "sha256": "a" * 64, "bytes": 4000}],
             "reviewers": reviewers}, replies)


def objection_rows(n, replies):
    return [{"decision_kind": "plan_objection", "plan_ask": f"a{n}", "seat_id": f"s{j}", "objection_id": f"o{n}-{j}",
             "remark": OBJECTION + f"(ask {n}, seat {j})",
             "status": {"open": j == 0, "holds": j == 0, "owner_marked": False, "not_adjudicated": False,
                        "last_restated_in": f"a{n}", "withdrawn_in": "" if j == 0 else f"a{n}"},
             "reason": "" if j == 0 else "withdrawn after the rollback step was added",
             "history_role": "open" if j == 0 else "historical", "source": replies[f"s{j}"]} for j in range(2)]


def incident_history(*, receipt_chars=600, waves=WAVES, asks=ASKS):
    """A plan history shaped like the incident's: earlier-schema waves (receipts, repeated readers,
    attachments), then the plan record's asks, through the producers' canonical projection."""
    rounds, decision_rows = [], []
    for n in range(1, waves + 1):
        w = wave(n, receipt_chars=receipt_chars)
        rounds.append(w)
        decision_rows.extend(legacy_decisions(w))
    for n in range(1, asks + 1):
        round_, replies = ask(n)
        rounds.append(round_)
        decision_rows.extend(objection_rows(n, replies))
    author = ref("plan-author-subject", {"author": True})
    history = {"status": "complete", "rule": "Recorded facts, never inferred agreement.", "rounds": rounds,
               "decision_rows": decision_rows, "gaps": [{"code": "RECORDED_GAP", "reason": "one superseded wave was unreadable"}],
               "author_selections": [{"kind": "plan_author_subject", "fingerprint": format(3, "064x"), "review_fingerprint": format(2, "064x"),
                                      "source": address(author), "author_disposition": {"disposition": "revise", "rationale": "earlier"},
                                      "spec": {"goal": "Earlier selection"}}],
               "current_author_plan": {"spec": {"goal": "Current author goal"}, "plan_prose": "Current prose", "source": address(author),
                                       "author_disposition": {"disposition": "revise", "rationale": RATIONALE}}}
    operative = {"kind": "plan_revision", "n": asks, "goal": "Ship the migration with a bounded cut-over",
                 "plan": "1. retain the old store; 2. migrate; 3. verify; 4. cut over within the window. " * 10,
                 "done_when": [{"text": "upgrade verified"}], "content_sha256": "c" * 64, "text_ref": ref("plan-revision-0003", {"n": asks})}
    return view.canonical_decision_projection(history), operative


def row_for(history, operative, *, family="plan", task_id=TASK):
    mandatory = view.split_review_history(history, operative_subject=operative)["mandatory"]
    row = view._index_message(mandatory, family, task_id=task_id)
    return mandatory, row, json.loads(row["content"].partition("\n")[2])["current"]


def test_row_keeps_every_decision_verbatim_with_receipts_behind_one_address_table():
    history, operative = incident_history()
    mandatory, row, current = row_for(history, operative)
    assert len(current["decision_rows"]) == len(history["decision_rows"]) == WAVES * (FINDINGS + 2) + ASKS * 2
    for shown, original in zip(current["decision_rows"], history["decision_rows"]):
        # Finding, status, reason, standing, typed ids and the producer's decision_ref: byte-identical.
        assert {k: v for k, v in shown.items() if k != "source"} == {k: v for k, v in original.items() if k != "source"}
        entry = current["addresses"][shown["source"]]
        assert entry["source_ref"] == view._decision_ref(original["source"])
        assert entry["read"]["tool"] == "read_file" and entry["read"]["arguments"]["path"] == entry["source_ref"]["path"]
    open_rows = [r for r in current["decision_rows"] if r["history_role"] == "open"]
    assert open_rows and all(OBJECTION in r["remark"] or FINDING in r["remark"] for r in open_rows)
    assert current["operative_subject"] == operative and current["gaps"] == history["gaps"]
    assert [a["item"]["text"] for a in current["attachments"]] == [ATTACHMENT] * WAVES
    text = row["content"]
    for receipt_key in ("auth_route_receipt", "profile_continuity_receipt", "review_thread_receipt", "prompt_ref", "response_ref",
                        "carried_findings", "coverage_source", "request_source", "/display/artifacts/"):
        assert receipt_key not in text, receipt_key
    assert LETTER not in text and REPLY not in text and "rounds" not in current
    # One entry per distinct source: every wave artifact names its reviewers; the plan record and each reply have a reader.
    waves = [e for e in current["addresses"].values() if e["what"].startswith("plan review wave")]
    assert len(waves) == WAVES and all(f"s{j} (provider/model-{j})" in e["what"] for e in waves for j in range(REVIEWERS))
    record = next(e for e in current["addresses"].values() if e["read"].get("field") == "plan_record")
    assert record["read"]["tool"] == "get_task_result" and record["read"]["arguments"] == {"task_id": TASK, "include_authority": True}
    assert sum(e["what"].startswith("reply of") for e in current["addresses"].values()) == ASKS * REVIEWERS
    assert all(set(e) == {"what", "source_ref", "read"} or set(e) == {"what", "read"} for e in current["addresses"].values())
    assert current["rule"] == history["rule"] and current["status"] == "complete"
    assert view.INDEX_RULE in text


def test_row_is_a_small_fraction_of_the_full_snapshot_and_its_bytes_ignore_receipt_size():
    history, operative = incident_history()
    mandatory, row, current = row_for(history, operative)
    full = json.dumps(mandatory, ensure_ascii=False, sort_keys=True)
    decision_text = sum(len(json.dumps([r["remark"], r["reason"], r["status"]], ensure_ascii=False)) for r in history["decision_rows"])
    assert len(row["content"]) < len(full) / 3, (len(row["content"]), len(full), decision_text)
    # Ten times larger receipts and manifests change nothing in the row.
    bigger, _ = incident_history(receipt_chars=6_000)
    _, big_row, _ = row_for(bigger, operative)
    assert big_row["content"] == row["content"]
    assert big_row[view.REVIEW_CONTEXT_INDEX_KEY] == row[view.REVIEW_CONTEXT_INDEX_KEY]
    # One more wave adds its decisions and one bounded address entry, not its receipts.
    longer, _ = incident_history(waves=WAVES + 1)
    _, long_row, long_current = row_for(longer, operative)
    added = {k: v for k, v in long_current["addresses"].items() if k not in current["addresses"]}
    assert len(added) == 1 and len(json.dumps(added, ensure_ascii=False)) < 700


def test_identity_ignores_address_and_receipt_churn_but_follows_every_decision_field():
    history, operative = incident_history()
    _, row, current = row_for(history, operative)
    churned = deepcopy(history)
    for w in churned["rounds"][:WAVES]:  # a re-retained artifact: new path, size and sha everywhere
        new = ref("rewritten-" + w["source"]["source_ref"]["path"].rsplit("/", 1)[1], {"rewritten": w["cycle_index"]})
        for key in ("source", "spec_address", "evidence_source", "coverage_source"):
            w[key]["source_ref"] = new
        for output in w["reviewer_outputs"]:
            output["request_source"]["source_ref"] = new
            output["prompt_ref"] = ref("new-prompt", {"n": w["cycle_index"]})
    _, churned_row, churned_current = row_for(churned, operative)
    assert churned_current["addresses"] != current["addresses"]
    assert churned_row[view.REVIEW_CONTEXT_INDEX_KEY]["sha256"] == row[view.REVIEW_CONTEXT_INDEX_KEY]["sha256"]
    for field, change in (("status", lambda r: r["status"].update(closed=False)), ("remark", lambda r: r.update(remark="changed")),
                          ("reason", lambda r: r.update(reason="changed")),
                          ("history_role", lambda r: r.update(history_role="historical" if r["history_role"] == "open" else "open"))):
        changed = deepcopy(history)
        change(changed["decision_rows"][0])
        assert view.review_index_identity(row_for(changed, operative)[2]) != view.review_index_identity(current), field
    assert view.review_index_identity(row_for(history, {**operative, "n": 9})[2]) != view.review_index_identity(current)


def test_updates_append_only_when_the_decisions_change_and_the_helper_names_only_older_copies(tmp_path, monkeypatch):
    history, operative = incident_history()
    state = {"history": history, "operative": operative}

    def producer(ctx, state=None, shared=state):
        return deepcopy(shared["history"]), deepcopy(shared["operative"])

    monkeypatch.setattr(view, "current_plan_history", producer)
    ctx = SimpleNamespace(task_id=TASK, drive_root=tmp_path, _pending_review_context={})
    messages = [{"role": "user", "content": "assignment"}]

    def update():
        updates = view.review_context_updates(ctx, families={"plan": ""}, messages=messages, selection=None)
        indexes = [u for u in updates if view.REVIEW_CONTEXT_INDEX_KEY in u]
        messages.extend(updates)
        newest = [m for m in messages if view.REVIEW_CONTEXT_INDEX_KEY in m][-1]
        return indexes, newest[view.REVIEW_CONTEXT_INDEX_KEY]["sha256"]

    first, identity = update()
    assert len(first) == 1 and resident.obsolete_review_index_positions(messages) == ()
    bodies = [m for m in messages if view.REVIEW_HISTORY_MESSAGE_KEY in m]
    assert bodies, "exact bodies travel as their own rows"
    # Receipts and addresses churn, decisions stand: nothing is appended (bodies already present are not repeated).
    for w in state["history"]["rounds"][:WAVES]:
        for output in w["reviewer_outputs"]:
            output["prompt_ref"] = ref("churned-prompt", {"n": w["cycle_index"], "s": output["slot_id"]})
            output["auth_route_receipt"] = receipt("churned", 900)
    again, same = update()
    assert again == [] and same == identity and len(messages) == 2 + len(bodies)
    # One objection withdrawn: exactly one new copy; the older copy is superseded, the newest never.
    state["history"]["decision_rows"][-2]["status"].update(open=False, holds=False, withdrawn_in="a4")
    state["history"]["decision_rows"][-2].update(reason="withdrawn in a4", history_role="historical")
    third, changed = update()
    assert len(third) == 1 and changed != identity
    positions = [i for i, m in enumerate(messages) if view.REVIEW_CONTEXT_INDEX_KEY in m]
    assert resident.obsolete_review_index_positions(messages) == (positions[0],)
    assert resident.obsolete_review_index_positions(messages[positions[-1]:]) == ()
    # Another family's copy is its own identity: a commit row never supersedes a plan row.
    messages.append(view._index_message({"decision_rows": []}, "commit", "/repo"))
    assert resident.obsolete_review_index_positions(messages) == (positions[0],)


def test_decision_refs_resolve_from_the_row_alone_when_no_inspection_was_pinned():
    history, operative = incident_history()
    _, row, current = row_for(history, operative)
    expected = {"decision:" + view._sha(e["bound_decision"]): e["bound_decision"] for e in view.decision_entries(history) if e["bound_decision"]}
    assert expected and set(expected) == {r["decision_ref"] for r in current["decision_rows"] if "decision_ref" in r}
    assert view._index_bindings(current) == expected
    notes = [{"bound_decision": ref_, "remark": "r", "reason": "x"} for ref_ in list(expected)[:3]] + [
        {"bound_decisions": list(expected)[3:5], "remark": "g", "reason": "y"}, {"bound_decision": "decision_1", "remark": "p", "reason": "q"}]
    resolved = view.resolve_observed_review_notes(notes, {"messages": [{"role": "user", "content": "x"}, row]})
    assert [n["bound_decision"] for n in resolved[:3]] == [expected[k] for k in list(expected)[:3]]
    assert resolved[3]["bound_decisions"] == [expected[k] for k in list(expected)[3:5]]
    assert resolved[4]["bound_decision"] == "decision_1"
    # A pinned inspection still wins over the row.
    pinned = {"review_decisions": {"entries": [{"bound_decision": expected[list(expected)[0]]}]}, "messages": [row]}
    assert view.resolve_observed_review_notes(notes[:1], pinned)[0]["bound_decision"] == expected[list(expected)[0]]
    # A partial pinned list (an older inspection) still resolves what it lacks from the verified resident row,
    # and a reference neither holds stays as written.
    partial = view.resolve_observed_review_notes(notes[1:2] + notes[4:], pinned)
    assert partial[0]["bound_decision"] == expected[list(expected)[1]] and partial[1]["bound_decision"] == "decision_1"


def test_attachment_stays_whole_until_transferred_then_only_its_marker_stays():
    history, operative = incident_history()
    operative = {**operative, "spec": {"goal": "current", "decisions": [{"id": "d1", "choice": "A", "why": "owner"}]}}
    mandatory = view.split_review_history(history, operative_subject=operative)["mandatory"]
    before = view.review_index_view(mandatory, "plan", task_id=TASK)
    assert all(a["item"]["text"] == ATTACHMENT for a in before["attachments"])
    first = view.attachment_bindings(mandatory)[0]["binding"]
    transfer = {"source": first, "operative_spec_sha256": view._sha(operative["spec"]), "decision_ids": ["d1"]}
    applied = view.apply_attachment_transfers(mandatory, [transfer], operative)
    assert len(applied) == 1
    after = view.review_index_view(mandatory, "plan", task_id=TASK)
    assert after["attachments"][0]["item"]["representation"] == "author_transferred_to_operative_spec"
    assert ATTACHMENT not in json.dumps(after["attachments"][0]) and all(a["item"]["text"] == ATTACHMENT for a in after["attachments"][1:])
    assert view.review_index_identity(after) == view.review_index_identity(before), "a transfer is applied in place at the fold, not a new copy"


def test_rounds_without_an_addressable_source_stay_whole_and_unknown_fields_stay():
    history, operative = incident_history(waves=1, asks=1)
    legacy = {"attempt": 3, "commit_message": "fix: parser", "subject": {"snapshot_hash": "s" * 64},
              "critical": [{"item": "parser", "reason": "OPEN LEGACY CRITIC REASON", "severity": "critical"}], "advisory": [],
              "author_decisions": [], "legacy_responses": [{"slot_id": "s1", "text": "legacy raw"}]}
    unbound = {**wave(2), "source": {"tool": "get_task_result", "arguments": {"task_id": "old"}}}
    for key in ("spec_address", "evidence_source", "coverage_source"):
        unbound.pop(key)
    for output in unbound["reviewer_outputs"]:
        output.pop("request_source")
    history["rounds"].extend([legacy, unbound])
    history["future_producer_field"] = {"keep": "whole"}
    _, _, current = row_for(history, operative)
    assert current["rounds"] == [legacy, unbound] and current["future_producer_field"] == {"keep": "whole"}
    assert "OPEN LEGACY CRITIC REASON" in json.dumps(current["rounds"])
    assert not any(e["what"].startswith("plan review wave 2") for e in current["addresses"].values())


def test_without_an_exact_subject_every_retained_spec_stays_and_none_is_guessed():
    history, operative = incident_history(waves=2, asks=0)
    _, _, current = row_for(history, operative)
    assert "subjects" not in current and current["operative_subject"] == operative
    mandatory = view.split_review_history(history)["mandatory"]  # no operative: specs stay mandatory
    bare = view.review_index_view(mandatory, "plan", task_id=TASK)
    assert bare.get("operative_subject") is None
    assert [s["spec"] for s in bare["subjects"]] == [w["spec"] for w in history["rounds"]]
    assert [s["plan_prose"] for s in bare["subjects"]] == [w["plan_prose"] for w in history["rounds"]]
    assert all(bare["addresses"][s["source"]]["source_ref"] == view._immutable_ref(w["source"]["source_ref"])
               for s, w in zip(bare["subjects"], history["rounds"]))
    assert view.review_index_identity(bare) != view.review_index_identity(current)


def test_organ_asks_without_a_task_id_stay_whole_rather_than_name_an_unresolvable_reader():
    history, operative = incident_history(waves=0, asks=1)
    _, _, current = row_for(history, operative, task_id="")
    assert len(current["rounds"]) == 1 and current["rounds"][0]["message"] == LETTER
    assert not any(e["read"].get("tool") == "get_task_result" for e in current["addresses"].values())
    assert sum(e["what"].startswith("reply of") for e in current["addresses"].values()) == REVIEWERS


def commit_history(prefix="rec"):
    """A change family's history of three records (``prefix``-1..3: another prefix, another checkout's sources)."""
    answer = lambda j: {"status": "responded", "verdict": "FAIL" if j == 0 else "PASS", "critical": 1 if j == 0 else 0,
                        "coverage": "complete", "findings": [{"item": "parser", "verdict": "FAIL" if j == 0 else "PASS",
                                                              "severity": "critical", "reason": "OPEN CRITIC REASON " * 20}]}
    rounds, decision_rows = [], []
    for n in range(1, 4):
        rid = f"{prefix}-{n}"
        seats = []
        for j in range(3):
            source = {"role": "response", "part": "change", "seat_id": f"seat{j}", "chars": 500, "status": "retained",
                      "ref": ref(f"review-ledger-{rid}-seat{j}-response", {"rid": rid, "j": j}), "task_id": TASK}
            seats.append({"seat_id": f"seat{j}", "requested": {"model": f"m{j}"}, "status": "responded",
                          "answers": {"change": answer(j)}, "response": {"text": "RAW CRITIC TEXT " * 100, "source": source}})
            decision_rows.append({"review_record_id": rid, "revision": 2, "decision_kind": "review_part", "seat_id": f"seat{j}",
                                  "part": "change", "history_role": "current" if n == 3 else "historical", "source": source,
                                  "remark": answer(j)["findings"], "status": {"recorded_verdict": answer(j)["verdict"], "response_status": "responded"},
                                  "reason": answer(j)})
        decision = {"disposition": "rejected", "rationale": "AUTHOR RATIONALE " * 30,
                    "source_ref": {"role": "author_decision", "status": "retained", "ref": ref(f"review-ledger-{rid}-author-author_decision", {"rid": rid}), "task_id": TASK}}
        decision_rows.append({"review_record_id": rid, "revision": 2, "decision_kind": "author_decision", "remark": "Explicit author decision",
                              "status": "rejected", "history_role": "historical", "reason": decision["rationale"], "source": decision["source_ref"]})
        rounds.append({"review_record_id": rid, "revision": 2, "surface": "change", "subject": {"root": "/repo", "snapshot_hash": "s" * 64},
                       "verdict": {"aggregate": "FAIL" if n == 1 else "PASS", "critical_findings": [{"item": "parser", "reason": "OPEN CRITIC REASON " * 20}]},
                       "commit_message": f"fix {n}", "state": "settled", "brief": {"goal": f"fix {n}", "scope": "parser"},
                       "critical": [], "advisory": [], "reviewers": seats, "author_decisions": [decision],
                       "author_rebuttal": {"text": "REBUTTAL " * 50, "source": {"role": "rebuttal", "status": "retained",
                                                                                "ref": ref(f"review-ledger-{rid}-author-rebuttal", {"r": rid})}}})
    return view.canonical_decision_projection({"kind": "review_dispute_history", "status": "complete", "rounds": rounds,
        "decision_rows": decision_rows, "gaps": [], "record_heads": [f"{prefix}-3"],
        "open_obligations": [{"obligation_id": "obl-1", "item": "parser", "severity": "critical", "reason": "OPEN OBLIGATION STILL NEEDS REPAIR"}]})


def test_commit_row_keeps_open_obligations_and_names_each_record_with_its_recorded_verdict():
    history = commit_history()
    mandatory, row, current = row_for(history, None, family="commit")
    assert current["open_obligations"] == history["open_obligations"] and "record_heads" not in current and "kind" not in current
    assert "OPEN CRITIC REASON" in row["content"] and "RAW CRITIC TEXT" not in row["content"] and "REBUTTAL" not in row["content"]
    records = {e["read"]["arguments"]["ids"][0]: e for e in current["addresses"].values() if e["read"].get("tool") == "query_data"}
    assert set(records) == {"rec-1", "rec-2", "rec-3"}
    assert all(e["read"]["arguments"] == {"op": "json", "kind": "review_ledger", "ids": [rid]} for rid, e in records.items())
    assert "aggregate verdict FAIL" in records["rec-1"]["what"] and "aggregate verdict PASS" in records["rec-3"]["what"]
    assert all(f"seat{j} (m{j})" in e["what"] for e in records.values() for j in range(3))
    assert sum(e["what"].startswith("answer of seat") for e in current["addresses"].values()) == 9
    assert sum(e["what"].startswith("author decision") for e in current["addresses"].values()) == 3
    assert sum(e["what"].startswith("author rebuttal") for e in current["addresses"].values()) == 3
    assert len(row["content"]) < len(json.dumps(mandatory, ensure_ascii=False, sort_keys=True)) * 0.7
    bindings = view._index_bindings(view._resident_view(row))
    assert bindings == {"decision:" + view._sha(e["bound_decision"]): e["bound_decision"] for e in view.decision_entries(history) if e["bound_decision"]}
    assert len(bindings) == 12


@pytest.mark.parametrize("family", ["plan", "commit"])
def test_a_resident_row_without_decisions_is_still_a_valid_bound_row(family):
    row = view._index_message({"status": "complete", "rule": "r", "decision_rows": [], "gaps": []}, family, "/repo" if family == "commit" else "")
    assert view._review_index_identity(row) == (family, "/repo" if family == "commit" else "")
    current = json.loads(row["content"].partition("\n")[2])["current"]
    assert current["decision_rows"] == [] and current["addresses"] == {} and current["attachments"] == []


def test_a_folds_refresh_leaves_every_index_before_its_note_and_retires_or_replaces_only_after_it(tmp_path, monkeypatch):
    """Both directions of the floor: no index copy before the fold's note (``floor``) is removed or replaced; a stale
    one there stays byte-identical and the current index is appended. A stale copy at or after the floor is still
    replaced in place, or retired beside the current one, as without a floor."""
    history, operative = incident_history()
    state = {"history": history, "operative": operative}
    monkeypatch.setattr(view, "current_plan_history", lambda ctx, state=None, shared=state: (
        deepcopy(shared["history"]), deepcopy(shared["operative"])))
    ctx = SimpleNamespace(task_id=TASK, drive_root=tmp_path, _pending_review_context={})
    messages = [{"role": "user", "content": "assignment"}]
    messages += view.review_context_updates(ctx, families={"plan": ""}, messages=messages)
    stale, = [m for m in messages if view.REVIEW_CONTEXT_INDEX_KEY in m]
    note = {"role": "assistant", "content": "The mind's note."}
    assert view.refresh_compacted_review_context(ctx, deepcopy([*messages, note]), floor=len(messages)) == [
        *messages, note]  # nothing changed, nothing moves
    state["history"]["decision_rows"][-2]["status"].update(open=False, holds=False, withdrawn_in="a4")
    state["history"]["decision_rows"][-2].update(reason="withdrawn in a4", history_role="historical")

    before = view.refresh_compacted_review_context(ctx, deepcopy([*messages, note]), floor=len(messages))
    current = before[-1]
    assert before[:-1] == [*messages, note] and view.REVIEW_CONTEXT_INDEX_KEY in current
    assert current[view.REVIEW_CONTEXT_INDEX_KEY] != stale[view.REVIEW_CONTEXT_INDEX_KEY]
    assert resident.obsolete_review_index_positions(before) == (messages.index(stale),)  # the stale copy is superseded

    after = [messages[0], note, *messages[1:]]  # the stale copy after the note: replaced in place
    replaced = view.refresh_compacted_review_context(ctx, deepcopy(after), floor=1)
    assert len(replaced) == len(after) and replaced[after.index(stale)] == current
    retired = view.refresh_compacted_review_context(ctx, deepcopy([*after, current]), floor=1)
    assert stale not in retired and retired.count(current) == 1 and retired[:2] == after[:2]
    assert view.refresh_compacted_review_context(ctx, deepcopy([*messages, note]))[messages.index(stale)] == current

    # The last copy of each identity ends current: [current, stale] before the note gets the current one appended,
    # which a departure's retirement of superseded copies then keeps; [stale, current] there gets nothing.
    rest = [m for m in messages if m is not stale]
    last_stale = [*rest, current, stale, note]
    appended = view.refresh_compacted_review_context(ctx, deepcopy(last_stale), floor=len(last_stale) - 1)
    assert appended == [*last_stale, current]
    assert resident.obsolete_review_index_positions(appended) == (len(rest), len(rest) + 1)  # the appended copy stays
    last_current = [*rest, stale, current, note]
    assert view.refresh_compacted_review_context(ctx, deepcopy(last_current), floor=len(last_current) - 1) == last_current


def _full_display(current):
    """The display a reader from before the display writes: the producer's view of a displayed one, no display keys."""
    return {key: value for key, value in resident._expanded_view(current).items() if key not in ("record_subjects", "display")}


def without_sources(rows):
    return [{k: v for k, v in r.items() if k != "source"} if isinstance(r, dict) else r for r in rows]


def bound(history):
    """``decision_ref`` -> binding of every bound decision, from the producer's own history (no display involved)."""
    return {"decision:" + view._sha(e["bound_decision"]): e["bound_decision"]
            for e in view.decision_entries(history) if e["bound_decision"]}


def rewritten(row, current=None, *, meta=None, **facts_update):
    """``row`` with its visible content (and, given ``meta``, its root's shape) changed, its 6A hash kept and the
    visible hash bound to the new content."""
    facts = json.loads(row["content"].partition("\n")[2])
    facts.update(current=facts["current"] if current is None else current, **facts_update)
    text = "[Current review decisions]\n" + json.dumps(facts, ensure_ascii=False, sort_keys=True)
    return {**row, "content": text, view.REVIEW_CONTEXT_INDEX_KEY: {
        **(row[view.REVIEW_CONTEXT_INDEX_KEY] if meta is None else meta),
        "sha256": row[view.REVIEW_CONTEXT_INDEX_KEY]["sha256"],
        "visible_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}}


def full_copy(row):
    """The row a reader from before the display wrote for the same decisions: the full display under its rule, its
    root named ``repo_root``."""
    meta = row[view.REVIEW_CONTEXT_INDEX_KEY]
    facts = json.loads(row["content"].partition("\n")[2])
    return rewritten(row, _full_display(facts["current"]), rule=view.INDEX_RULE, meta={
        "family": meta["family"], "repo_root": meta.get("checkout", meta.get("repo_root"))})


def test_commit_row_writes_each_repeated_delivery_once_and_reads_back_the_producers_rows_exactly():
    """BIBLE P1, repeated deliveries of one source: a review part's remark that is its reason's own field and a
    record's subject on every one of its decisions leave the display, the rows so named listed in the marker
    ``display``; the expansion restores the producer's rows byte for byte, so identity and bindings do not move. A
    remark that differs from every field, and a record whose decisions carry different subjects, stay whole. A row
    so shown names its root ``checkout`` (``display: 1``), not ``repo_root``."""
    history = commit_history()
    for row in history["decision_rows"]:
        row["subject"] = {"root": "/repo", "tree": "t" * 40, "record": row["review_record_id"]}
    rec2 = [r for r in history["decision_rows"] if r["review_record_id"] == "rec-2"]
    rec2[0]["subject"] = {"root": "/elsewhere"}
    own = next(r for r in history["decision_rows"] if r["review_record_id"] == "rec-3" and r["decision_kind"] == "review_part")
    own["remark"] = "The actor's own short remark."
    mandatory, row, current = row_for(history, None, family="commit")
    meta = row[view.REVIEW_CONTEXT_INDEX_KEY]
    assert meta["display"] == 1 and meta["checkout"] == "" and "repo_root" not in meta
    shown = current["decision_rows"]
    assert set(current["record_subjects"]) == {"rec-1", "rec-3"}
    assert all("subject" not in r for r in shown if r["review_record_id"] != "rec-2")
    assert all("subject" in r for r in shown if r["review_record_id"] == "rec-2")
    aliased = [r for r in shown if "remark_field" in r]
    assert len(aliased) == 8 and all(r["remark_field"] == "findings" and "remark" not in r for r in aliased)
    assert current["display"] == {"version": 1, "remark_rows": [i for i, r in enumerate(shown) if "remark_field" in r]}
    assert any(r.get("remark") == "The actor's own short remark." for r in shown)
    producer = view._resident_view(row)
    assert view._bytes(without_sources(producer["decision_rows"])) == view._bytes(without_sources(mandatory["decision_rows"]))
    assert view.review_index_identity(producer) == view.review_index_identity(_full_display(current)) == meta["sha256"]
    assert view._index_bindings(producer) == bound(history)
    facts = json.loads(row["content"].partition("\n")[2])
    full_text = "[Current review decisions]\n" + json.dumps({**facts, "current": _full_display(current)},
                                                            ensure_ascii=False, sort_keys=True)
    repeated = sum(len(json.dumps(r["reason"]["findings"], ensure_ascii=False, sort_keys=True)) for r in aliased)
    assert len(full_text) - len(row["content"]) >= repeated


def test_the_display_restores_only_what_it_named_so_every_shape_round_trips_and_binds_as_before():
    """The expansion is the exact inverse on every supported shape, compared as canonical JSON (as bindings compare):
    it restores a remark only at the rows the marker names and a subject only from ``record_subjects``, never by
    reading a producer's own field. Each case keeps its rows byte for byte and binds as the producer's history does:
    a review part with its own ``remark_field`` beside a separate remark, an unfamiliar kind with its own field,
    ``true`` beside ``1`` in a finding and in a subject, an object-valued legacy record id with a subject, and a
    producer view that already holds ``record_subjects`` or ``display`` (shown whole)."""
    base = commit_history()
    for row in base["decision_rows"]:
        row["subject"] = {"root": "/repo", "record": row["review_record_id"]}
    cases = ("repeats", "own remark_field", "unfamiliar kind", "true and 1 in a finding", "true and 1 in a subject",
             "object record id", "producer record_subjects", "producer display")
    for case in cases:
        history, extra = deepcopy(base), {}
        first = history["decision_rows"][0]
        if case == "own remark_field":
            first.update(remark_field="provider_annotation", remark="The author retained this contrast in full.")
        elif case == "unfamiliar kind":
            first.update(decision_kind="previous_schema_row", remark_field="summary", remark="My own exact words.",
                         reason={"summary": "A different summary."})
        elif case == "true and 1 in a finding":
            first.update(remark=[{"accepted": True}])
            first["reason"]["findings"] = [{"accepted": 1}]
        elif case == "true and 1 in a subject":  # rec-1's subjects equal as Python values, distinct as JSON
            for row in history["decision_rows"]:
                if row["review_record_id"] == "rec-1":
                    row["subject"]["verified"] = True if row is first else 1
        elif case == "object record id":
            first["review_record_id"] = {"case": "retained"}
        elif case == "producer record_subjects":
            extra["record_subjects"] = {"rec-1": {"root": "/producer"}}
            for row in history["decision_rows"]:
                if row["review_record_id"] == "rec-1":
                    del row["subject"]
        elif case == "producer display":
            extra["display"] = {"version": 1, "remark_rows": [0]}
        mandatory = {**view.split_review_history(history)["mandatory"], **extra}
        row = view._index_message(mandatory, "commit", "/repo", task_id=TASK)
        current, producer = json.loads(row["content"].partition("\n")[2])["current"], view._resident_view(row)
        assert view._bytes(without_sources(producer["decision_rows"])) == view._bytes(
            without_sources(mandatory["decision_rows"])), case
        assert view._index_bindings(producer) == bound(history), case
        assert all(current[key] == value for key, value in extra.items()), case  # a producer's own key, as written
        assert row[view.REVIEW_CONTEXT_INDEX_KEY]["sha256"] == view.review_index_identity(producer), case
        assert view._review_index_identity(row) == ("commit", "/repo"), case


def test_the_envelope_decides_how_a_row_is_read_and_only_the_integer_1_is_the_display_envelope():
    """The writer's envelope, never the content, says how a resident row is read. A row in the full shape is read
    verbatim even when its producer's own keys look like a display (a review part naming its own `remark_field`
    under a producer `display` marker; a producer subject table with no remark row): it binds as the producer's
    history does and as the reader before the display binds it, and its hash is the full view's. The same content
    in the display envelope is read as a display. Only the integer 1 is that envelope: a `true`, `1.0`, "1" or 2 tag
    is an unknown row, never recognized and never retired, but the integer 2 on a record's part, the decision list a
    physical cut writes (owner 1A), which is that record's standing copy."""
    history = commit_history()
    part = {key: value for key, value in history["decision_rows"][0].items() if key != "remark"}
    part["remark_field"] = "findings"  # its own field, no separate remark
    record = [{**deepcopy(r), "remark": "The author's own words."} for r in history["decision_rows"]
              if r["review_record_id"] == "rec-1"]
    subject = {"root": "/repo", "snapshot_hash": "s" * 64}
    for producer, extra in (({**history, "decision_rows": [part]}, {"display": {"version": 1, "remark_rows": [0]}}),
                            ({**history, "decision_rows": record}, {"record_subjects": {"rec-1": subject},
                                                                     "display": {"version": 1, "remark_rows": []}})):
        mandatory = {**view.split_review_history(producer)["mandatory"], **extra}
        full = view._index_message(mandatory, "commit", "/repo", task_id=TASK)
        current = json.loads(full["content"].partition("\n")[2])["current"]
        assert sorted(full[view.REVIEW_CONTEXT_INDEX_KEY]) == ["family", "repo_root", "sha256", "visible_sha256"]
        old = _old_index_bindings(current)  # what the reader before the display binds from this very row
        notes = [{"bound_decision": key, "remark": "r", "reason": "x"} for key in old]
        assert old == bound(producer) and [note["bound_decision"] for note in view.resolve_observed_review_notes(
            notes, {"messages": [full]})] == list(old.values())
        assert view._resident_view(full) == current and current["display"] == extra["display"]
        assert view.review_index_identity(current) == full[view.REVIEW_CONTEXT_INDEX_KEY]["sha256"]
        shown = rewritten(full, meta={"family": "commit", "checkout": "/repo", "display": 1})
        assert view._review_index_identity(shown) == ("commit", "/repo") and view._resident_view(shown) != current
    displayed = view._index_message(view.split_review_history(history)["mandatory"], "commit", "/repo", task_id=TASK)
    assert resident.obsolete_review_index_positions([displayed, displayed]) == (0,)
    for tag in (True, 1.0, "1", 2):
        tagged = {**displayed, view.REVIEW_CONTEXT_INDEX_KEY: {**displayed[view.REVIEW_CONTEXT_INDEX_KEY], "display": tag}}
        assert view._review_index_identity(tagged) is None, tag
        assert resident.obsolete_review_index_positions([tagged, displayed]) == (), tag
    assert view._review_index_identity(full) == ("commit", "/repo")  # the full shape: no tag at all
    for tag in (True, 1.0):  # a tag beside a full row's repo_root is unknown too and displaces no genuine row
        tagged = {**full, view.REVIEW_CONTEXT_INDEX_KEY: {**full[view.REVIEW_CONTEXT_INDEX_KEY], "display": tag}}
        assert view._review_index_identity(tagged) is None, tag
        assert resident.obsolete_review_index_positions([full, tagged]) == (), tag
    part = _parts(history)[0]  # a change part under a tag no writer emits is unknown too, never retired (Astra RA2)
    for tag in (True, 3):
        tagged = {**part, view.REVIEW_CONTEXT_INDEX_KEY: {**part[view.REVIEW_CONTEXT_INDEX_KEY], "display": tag}}
        assert view._review_index_identity(tagged) is None, tag
        assert resident.obsolete_review_index_positions([tagged, part]) == (), tag
    listed = {**part, view.REVIEW_CONTEXT_INDEX_KEY: {**part[view.REVIEW_CONTEXT_INDEX_KEY], "display": 2}}
    assert view._review_index_identity(listed) == view._review_index_identity(part) == ("commit", "record:rec-1")


def test_a_subject_leaves_its_rows_only_when_it_repeats():
    """A record's subject is written once in `record_subjects` only when two or more of its rows carry it: a record
    with one decision (one author decision, no seat) keeps its subject inline, and a row with nothing to leave out
    is written by the full writer exactly as the reader before the display wrote it, which binds its reference; two
    equal subjects are written once; two different subjects both stay inline."""
    history = commit_history()
    decision = next(r for r in history["decision_rows"] if r["review_record_id"] == "rec-1"
                    and r["decision_kind"] == "author_decision")
    subject = {"root": "/repo", "snapshot_hash": "s" * 64}
    second = {**deepcopy(decision), "source": {**decision["source"], "ref": ref("review-ledger-rec-1-author-2", {"n": 2})}}
    cases = {"one": [decision], "two equal": [decision, second],
             "two different": [decision, {**second, "subject": {**subject, "snapshot_hash": "t" * 64}}]}
    for case, rows in cases.items():
        one = view.canonical_decision_projection({**history, "rounds": history["rounds"][:1], "decision_rows": [
            {"subject": deepcopy(subject), **deepcopy(row)} for row in rows]})
        mandatory = view.split_review_history(one)["mandatory"]
        row = view._index_message(mandatory, "commit", "/repo", task_id=TASK)
        current = json.loads(row["content"].partition("\n")[2])["current"]
        if case == "two equal":
            assert current["record_subjects"] == {"rec-1": subject} and row[view.REVIEW_CONTEXT_INDEX_KEY]["display"] == 1
            assert all("subject" not in r for r in current["decision_rows"]), case
            continue
        assert row == _old_index_message(mandatory, "commit", "/repo", task_id=TASK), case
        assert "record_subjects" not in current and all("subject" in r for r in current["decision_rows"]), case
        assert _old_review_index_identity(row) == ("commit", "/repo"), case
        assert set(_old_index_bindings(current)) == {r["decision_ref"] for r in current["decision_rows"]}, case


def test_an_account_of_another_familys_decisions_is_no_gap_here_and_a_missing_member_here_still_is():
    """A task-wide selection meets every family. A group whose members are all the other family's kinds is that
    family's account, never an `unapplied_review_groups` gap repeated in every other row: plan objections beside a
    change review, change decisions beside the plan. Any other group is this family's and a gap when it does not
    apply, as the reader before the display states it: a member this family does not hold, decisions that all changed
    since the account was written, another checkout's change decisions, a record of this checkout unreadable now."""
    plan, _operative = incident_history()
    commit = commit_history()
    plan_member = next(e["bound_decision"] for e in view.decision_entries(plan) if e["bound_decision"])
    commit_member = next(e["bound_decision"] for e in view.decision_entries(commit)
                         if e["bound_decision"] and e["row"].get("history_role") == "historical")
    selected = ref("review-history-view-test", {"t": 1})
    foreign = {"bound_decisions": [plan_member], "remark": "plan account", "reason": "folded"}
    _shown, groups, gaps = view.project_decision_groups(commit, [foreign], source_history=commit, selected_source=selected)
    assert groups == [] and gaps == []
    bare = {**foreign, "bound_decisions": [{**plan_member, "field": plan_member["field"].removeprefix("decision:")}]}
    _shown, groups, gaps = view.project_decision_groups(commit, [bare], source_history=commit, selected_source=selected)
    assert groups == [] and len(gaps) == 1  # a bare kind name is no decision field: never proven foreign
    missing = {**commit_member, "content_sha256": "0" * 64}
    partial = {"bound_decisions": [commit_member, missing], "remark": "group", "reason": "folded"}
    _shown, groups, gaps = view.project_decision_groups(commit, [partial], source_history=commit, selected_source=selected)
    assert groups == [] and len(gaps) == 1
    members = [e for e in view.decision_entries(commit) if e["bound_decision"]
               and e["row"]["decision_kind"] == "review_part" and e["row"].get("history_role") == "historical"][:2]
    account = {"bound_decisions": [e["bound_decision"] for e in members], "remark": "group", "reason": "folded"}
    _shown, groups, gaps = view.project_decision_groups(commit, [account], source_history=commit, selected_source=selected)
    assert len(groups) == 1 and gaps == []  # the account as written applies
    changed = deepcopy(commit)
    for entry in members:  # each member's status moves; its immutable source stays
        changed["decision_rows"][entry["index"]]["status"]["verified_after"] = True
    _shown, groups, gaps = view.project_decision_groups(changed, [account], source_history=changed,
                                                        selected_source=selected)
    assert groups == [] and len(gaps) == 1 and gaps[0]["selection"] == account
    elsewhere = {**account, "bound_decisions": [e["bound_decision"] for e in view.decision_entries(commit_history("other"))
                                                if e["bound_decision"] and e["row"].get("history_role") == "historical"][:2]}
    _shown, groups, gaps = view.project_decision_groups(commit, [elsewhere], source_history=commit, selected_source=selected)
    assert groups == [] and len(gaps) == 1  # another checkout's change decisions: this family's, stated as before
    _shown, groups, gaps = view.project_decision_groups(plan, [elsewhere], source_history=plan, selected_source=selected)
    assert groups == [] and gaps == []  # change decisions beside the plan: the other family's account
    unreadable = {**commit, "rounds": [w for w in commit["rounds"] if w["review_record_id"] != "rec-1"],
                  "decision_rows": [r for r in commit["decision_rows"] if r["review_record_id"] != "rec-1"],
                  "gaps": [{"code": "REVIEW_RECORD_UNAVAILABLE", "source": {"record_id": "rec-1"}}]}
    _shown, groups, gaps = view.project_decision_groups(unreadable, [account], source_history=unreadable,
                                                        selected_source=selected)
    assert groups == [] and len(gaps) == 1  # its record unreadable now: still this family's account


def full_part(row):
    """The same part of the change dispute written in the full display: no display keys in its view and no
    ``display`` flag in its envelope, its 6A hash kept."""
    meta = {key: value for key, value in row[view.REVIEW_CONTEXT_INDEX_KEY].items() if key != "display"}
    return rewritten(row, _full_display(json.loads(row["content"].partition("\n")[2])["current"]), meta=meta)


def test_a_folds_refresh_never_resends_an_earlier_full_display_copy_of_the_same_decisions(tmp_path, monkeypatch):
    """A record's part written in the full display holds the same decisions as the current displayed part of that
    record: a fold never appends a second copy. Before the fold's floor it stays as it is; where its position may be
    rewritten (no floor, or at or after it) it takes the current, smaller display in place. Changed decisions still
    replace or follow it (the floor test above)."""
    from ouroboros import review_history

    monkeypatch.setattr(review_history, "review_dispute_history", lambda *a, **k: deepcopy(commit_history()))
    ctx = SimpleNamespace(task_id=TASK, drive_root=tmp_path, _pending_review_context={})
    messages = [{"role": "user", "content": "assignment"}]
    messages += view.review_context_updates(ctx, families={"commit": ""}, messages=messages)
    row = next(m for m in messages if m.get(view.REVIEW_CONTEXT_INDEX_KEY, {}).get("record") == "rec-3")
    earlier = full_part(row)
    assert view._review_index_identity(earlier) == view._review_index_identity(row) == ("commit", "record:rec-3")
    assert len(earlier["content"]) > len(row["content"]) and "display" not in earlier[view.REVIEW_CONTEXT_INDEX_KEY]
    note = {"role": "assistant", "content": "The mind's note."}
    transcript = [earlier if m is row else m for m in messages] + [note]
    at = transcript.index(earlier)
    assert view.refresh_compacted_review_context(ctx, deepcopy(transcript), floor=len(messages)) == transcript
    for floor in (None, at):
        assert view.refresh_compacted_review_context(ctx, deepcopy(transcript), floor=floor) == [
            row if m is earlier else m for m in transcript], floor
    assert view.review_context_updates(ctx, families={"commit": ""}, messages=transcript) == []


def test_a_folds_refresh_ignores_only_another_familys_gap_on_an_old_full_row(tmp_path, monkeypatch):
    """After an Update a running work holds the rows a reader from before wrote: in full, with the gap that reader
    stated in every family for an author group of another family's decisions (change decisions beside the plan),
    which the current reader no longer states. Such a plan row holds the same decisions as the current compact row,
    which supersedes it: before an ordinary fold's floor it stays and nothing is appended; where its position may be
    rewritten it takes the current display in place, smaller. A gap of this family's own group still differs:
    appended after it before the floor, replaced in place at or after it. (The change family's whole-checkout rows
    are not refreshed in place: they leave once the parts after them represent them.)"""
    plan, operative = incident_history()
    monkeypatch.setattr(view, "current_plan_history", lambda ctx, state=None: (deepcopy(plan), deepcopy(operative)))
    ctx = SimpleNamespace(task_id=TASK, drive_root=tmp_path, _pending_review_context={})
    messages = [{"role": "user", "content": "assignment"}]
    messages += view.review_context_updates(ctx, families={"plan": ""}, messages=messages)
    current = next(m for m in messages if view.REVIEW_CONTEXT_INDEX_KEY in m)

    def historical(history):
        return [e["bound_decision"] for e in view.decision_entries(history)
                if e["bound_decision"] and e["row"].get("history_role") == "historical"][:2]

    def with_gap(row, members):
        facts = json.loads(row["content"].partition("\n")[2])
        gap = {"selection": {"bound_decisions": members, "remark": "an account", "reason": "folded"}, "reason": "'0'"}
        return rewritten(row, {**facts["current"], "unapplied_review_groups": [gap]})

    stale = [{**member, "content_sha256": "0" * 64} for member in historical(plan)]
    note = {"role": "assistant", "content": "The mind's note."}
    for old, same in ((with_gap(full_copy(current), historical(commit_history())), True),
                      (with_gap(full_copy(current), stale), False)):
        assert view._review_index_identity(old) == view._review_index_identity(current) == ("plan", "")
        assert view._same_index(old, current) is same and len(old["content"]) > len(current["content"])
        before = [old if m is current else m for m in messages] + [note]
        assert resident.obsolete_review_index_positions([*before, current]) == (before.index(old),)
        kept = view.refresh_compacted_review_context(ctx, deepcopy(before), floor=len(before) - 1)
        assert kept == (before if same else [*before, current])
        after = [messages[0], note, *(old if m is current else m for m in messages[1:])]
        for floor in (None, 1):
            assert view.refresh_compacted_review_context(ctx, deepcopy(after), floor=floor) == [
                current if m is old else m for m in after], (same, floor)


# A rolled-back reader: frozen copies of the resident-row recognizer and binding reader as they stood before the
# display (f4cd41056), with what they call: what an older install applies to a newer transcript.
_OLD_BODY_KIND = "review_history_body"
_OLD_DECISION_KINDS = frozenset({"plan_objection", "plan_finding", "plan_author", "plan_closure", "review_part",
                                 "author_decision"})


def _old_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _old_hash(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= frozenset("0123456789abcdef")


def _old_immutable_ref(value):
    if not isinstance(value, Mapping) or not _old_hash(value.get("sha256")):
        return None
    if not isinstance(value.get("path"), str) or not value["path"]:
        return None
    size = value.get("size", value.get("bytes"))
    if type(size) is not int or size < 0:
        return None
    return {"kind": value.get("kind", "legacy_wave"), "root": value.get("root", ""),
            "path": value["path"], "size": size, "sha256": value["sha256"]}


def _old_body_binding(source, field, value):
    ref = _old_immutable_ref(source.get("source_ref", source)) if isinstance(source, Mapping) else None
    if ref is None or not isinstance(field, str) or not field:
        return None
    return {"kind": _OLD_BODY_KIND, "source_ref": ref, "field": field, "content_sha256": _old_sha(value)}


def _old_binding(value):
    if not isinstance(value, Mapping) or value.get("kind") != _OLD_BODY_KIND:
        raise ValueError("Invalid review body binding")
    ref = _old_immutable_ref(value.get("source_ref"))
    if ref is None or not isinstance(value.get("field"), str) or not value["field"] or not _old_hash(value.get("content_sha256")):
        raise ValueError("Incomplete review body source identity")
    return {"kind": _OLD_BODY_KIND, "source_ref": ref, "field": value["field"],
            "content_sha256": value["content_sha256"]}


def _old_index_bindings(current):
    bindings, addresses = {}, current.get("addresses") or {}
    for row in current.get("decision_rows") or []:
        if not isinstance(row, Mapping):
            continue
        authored = row.get("authored_view") if isinstance(row.get("authored_view"), Mapping) else {}
        try:
            if authored.get("bound_decision"):
                binding = _old_binding(authored["bound_decision"])
            else:
                kind, source = row.get("decision_kind"), addresses.get(row.get("source")) if isinstance(row.get("source"), str) else None
                ref = _old_immutable_ref((source or {}).get("source_ref"))
                if kind not in _OLD_DECISION_KINDS or ref is None:
                    continue
                binding = _old_body_binding({"source_ref": ref}, "decision:" + kind, {
                    key: value for key, value in row.items() if key not in {"source", "revision", "history_role", "decision_ref"}})
        except (ValueError, TypeError):
            continue
        bindings["decision:" + _old_sha(binding)] = binding
    return bindings


def _old_index_message(mandatory, family, repo="", *, task_id=""):
    """The resident row as the writer before the display wrote it, over the same full view and 6A hash."""
    facts = {"family": family, "current": view.review_index_view(mandatory, family, task_id=task_id), "rule": view.INDEX_RULE}
    text = "[Current review decisions]\n" + json.dumps(facts, ensure_ascii=False, sort_keys=True)
    return {"role": "user", "content": text, view.REVIEW_CONTEXT_INDEX_KEY: {
        "family": family, "repo_root": repo, "sha256": view.review_index_identity(facts["current"]),
        "visible_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}}


def _old_review_index_identity(row):
    meta, text = row.get(view.REVIEW_CONTEXT_INDEX_KEY), row.get("content")
    if (not isinstance(meta, dict) or meta.get("family") not in {"plan", "commit"}
            or not isinstance(meta.get("repo_root"), str) or not _old_hash(meta.get("sha256"))
            or not isinstance(text, str)
            or meta.get("visible_sha256") != hashlib.sha256(text.encode("utf-8")).hexdigest()):
        return None
    return meta["family"], meta["repo_root"]


def test_a_reader_from_before_the_display_ignores_a_compact_row_and_binds_every_decision_of_a_full_one():
    """Rollback: a row written with the display names ``checkout`` and ``display: 1``, never ``repo_root``, so the
    reader from before the display (frozen above), which rebuilds each binding from the visible decision, does not
    recognize it and binds nothing wrong from it; a row with nothing to leave out keeps the full shape, and that
    reader resolves every ``decision_ref`` its decisions carry. The current reader resolves both shapes as one
    identity (family, root), and the newer copy supersedes the older whatever their shapes."""
    changes = commit_history()
    for row in changes["decision_rows"]:  # each record's subject on each of its decisions, as the producer repeats it
        row["subject"] = {"root": "/repo", "record": row["review_record_id"]}
    changes = view.canonical_decision_projection(changes)
    plan, operative = incident_history()
    mandatory = view.split_review_history(changes)["mandatory"]
    compact = view._index_message(mandatory, "commit", "/repo", task_id=TASK)
    shown = json.loads(compact["content"].partition("\n")[2])["current"]
    assert _old_review_index_identity(compact) is None and view._review_index_identity(compact) == ("commit", "/repo")
    assert "display" in shown and "repo_root" not in compact[view.REVIEW_CONTEXT_INDEX_KEY]
    assert view._index_bindings(view._resident_view(compact)) == bound(changes)
    older = _old_index_message(mandatory, "commit", "/repo", task_id=TASK)
    assert full_copy(compact) == older  # the fold tests' old copy is the old writer's row
    for identity, history, row in ((("plan", ""), plan, row_for(plan, operative)[1]), (("commit", "/repo"), changes, older)):
        assert _old_review_index_identity(row) == view._review_index_identity(row) == identity
        current = json.loads(row["content"].partition("\n")[2])["current"]
        carried = {r["decision_ref"] for r in current["decision_rows"] if "decision_ref" in r}
        old = _old_index_bindings(current)
        assert carried and carried == set(old) and old == bound(history) == view._index_bindings(current), identity
    notes = [{"bound_decision": key, "remark": "r", "reason": "x"} for key in bound(changes)]
    resolved = view.resolve_observed_review_notes(notes, {"messages": [compact]})
    assert [note["bound_decision"] for note in resolved] == list(bound(changes).values())
    assert resident.obsolete_review_index_positions([older, compact]) == (0,)
    assert resident.obsolete_review_index_positions([compact, older]) == (0,)


# ------------------------------------------------- one dispute per task: per-record parts


def _display_review_index_identity(row):
    """The resident-row recognizer of the display (frozen as merged before parts): ``repo_root``, or ``checkout`` in
    the display envelope; any other tag unknown."""
    meta, text = row.get(view.REVIEW_CONTEXT_INDEX_KEY), row.get("content")
    if (not isinstance(meta, dict) or meta.get("family") not in {"plan", "commit"} or not _old_hash(meta.get("sha256"))
            or not isinstance(text, str)
            or meta.get("visible_sha256") != hashlib.sha256(text.encode("utf-8")).hexdigest()):
        return None
    if isinstance(meta, dict) and type(meta.get("display")) is int and meta["display"] == 1:
        root = meta.get("checkout")
    elif "display" not in meta:
        root = meta.get("repo_root")
    else:
        return None
    return (meta["family"], root) if isinstance(root, str) else None


def _dispute_updates(tmp_path, monkeypatch, state):
    from ouroboros import review_history

    monkeypatch.setattr(review_history, "review_dispute_history", lambda *a, **k: deepcopy(state["history"]))
    ctx = SimpleNamespace(task_id=TASK, drive_root=tmp_path, _pending_review_context={})
    messages = [{"role": "user", "content": "assignment"}]

    def update():
        rows = [u for u in view.review_context_updates(ctx, families={"commit": ""}, messages=messages)
                if view.REVIEW_CONTEXT_INDEX_KEY in u]
        messages.extend(rows)
        return [view._review_index_identity(row) for row in rows]
    return ctx, messages, update


def test_the_change_dispute_is_one_row_per_record_and_a_review_appends_only_what_changed(tmp_path, monkeypatch):
    """Both directions of the append rule, per contribution: the first capture writes one row per record and the
    task accounts row; a new record appends only its own row (and the row of the record it succeeds, whose standing
    moved); nothing unchanged is re-sent; a contribution that returns to an earlier state (A, B, A) is appended
    again, compared with the last copy of its identity, never with any earlier one."""
    state = {"history": commit_history()}
    _ctx, messages, update = _dispute_updates(tmp_path, monkeypatch, state)
    first = update()
    assert first == [("commit", "record:rec-1"), ("commit", "record:rec-2"), ("commit", "record:rec-3"),
                     ("commit", "accounts")]
    assert update() == []  # an unchanged dispute appends nothing
    rows = [m for m in messages if view.REVIEW_CONTEXT_INDEX_KEY in m]
    for rid, row in zip(("rec-1", "rec-2", "rec-3"), rows):
        current = json.loads(row["content"].partition("\n")[2])["current"]
        assert {r["review_record_id"] for r in current["decision_rows"]} == {rid}
        assert "status" not in current and "gaps" not in current  # task-wide facts live once, in the accounts row
    accounts = json.loads(rows[-1]["content"].partition("\n")[2])["current"]
    assert accounts["status"] == "complete" and accounts["open_obligations"] == state["history"]["open_obligations"]
    assert accounts["decision_rows"] == []

    # A fourth record from another checkout: only its row appears; the others stand.
    history = deepcopy(state["history"])
    newest = deepcopy(history["rounds"][-1])
    newest.update(review_record_id="rec-4", subject={"root": "/copy", "snapshot_hash": "c" * 64})
    history["rounds"].append(newest)
    history["decision_rows"] += [{**deepcopy(row), "review_record_id": "rec-4", "subject": newest["subject"]}
                                 for row in history["decision_rows"] if row["review_record_id"] == "rec-3"]
    state["history"] = history
    assert update() == [("commit", "record:rec-4")]

    # rec-3's standing changes (A -> B), then returns (B -> A): both are appended, the last copy is current.
    changed = deepcopy(history)
    for row in changed["decision_rows"]:
        if row["review_record_id"] == "rec-3":
            row["history_role"] = "historical"
    state["history"] = changed
    assert update() == [("commit", "record:rec-3")]
    state["history"] = history
    assert update() == [("commit", "record:rec-3")]
    positions = [i for i, m in enumerate(messages) if view._review_index_identity(m) == ("commit", "record:rec-3")]
    assert len(positions) == 3 and resident.obsolete_review_index_positions(messages) == tuple(sorted(positions[:2]))


def test_a_whole_checkout_row_retires_only_once_contributions_cover_every_record_it_holds(tmp_path, monkeypatch):
    """Migration from the per-checkout row a running work holds: it stays byte-identical and current until a
    contribution of each record it holds and the task accounts row stand after it; then it is superseded host
    state the next rewrite boundary retires. An unreadable old row is never retired by coverage."""
    old = view._index_message(view.split_review_history(commit_history())["mandatory"], "commit", "/repo", task_id=TASK)
    assert view._review_index_identity(old) == ("commit", "/repo")
    state = {"history": commit_history()}
    ctx, messages, update = _dispute_updates(tmp_path, monkeypatch, state)
    contributions = view.review_context_updates(ctx, families={"commit": ""}, messages=messages)
    messages.append(old)
    by_identity = {view._review_index_identity(row): row for row in contributions}
    partial = [*messages, by_identity[("commit", "record:rec-1")], by_identity[("commit", "record:rec-2")],
               by_identity[("commit", "accounts")]]
    assert resident.obsolete_review_index_positions(partial) == ()  # rec-3 is not covered yet: the old row stands
    whole = [*partial, by_identity[("commit", "record:rec-3")]]
    assert resident.obsolete_review_index_positions(whole) == (messages.index(old),)
    no_accounts = [m for m in whole if view._review_index_identity(m) != ("commit", "accounts")]
    assert resident.obsolete_review_index_positions(no_accounts) == ()
    # A contribution BEFORE it covers it only as the same facts (an older binary's row appended after parts, Astra
    # RA3): one that shows the record otherwise (a changed answer) covers nothing, whatever stands after the row.
    before = [*messages[:-1], by_identity[("commit", "record:rec-3")], old]
    assert resident.obsolete_review_index_positions([*before, *partial[len(messages):]]) == (before.index(old),)
    stale = next(r for r in _parts(_with_changed_author_decision(commit_history()))
                 if view._review_index_identity(r) == ("commit", "record:rec-3"))
    assert resident.obsolete_review_index_positions([*messages[:-1], stale, old, *partial[len(messages):]]) == ()
    opaque = {**old, "content": "[Current review decisions]\n{not json"}
    opaque[view.REVIEW_CONTEXT_INDEX_KEY] = {**old[view.REVIEW_CONTEXT_INDEX_KEY], "visible_sha256": hashlib.sha256(
        opaque["content"].encode("utf-8")).hexdigest()}
    assert resident.obsolete_review_index_positions([*messages[:-1], opaque, *whole[len(messages):]]) == ()
    # A fold retires the covered old row at or after its floor, writing its parts in the same candidate; before its
    # floor the old row stays and no part it already shows is sent beside it (no doubling), only exact bodies.
    assert old not in view.refresh_compacted_review_context(ctx, deepcopy(messages), floor=None)
    kept = view.refresh_compacted_review_context(ctx, deepcopy(messages), floor=len(messages))
    assert kept[:len(messages)] == messages and not [m for m in kept[len(messages):] if view.REVIEW_CONTEXT_INDEX_KEY in m]


def test_a_rolled_back_reader_recognizes_no_contribution_and_so_retires_none(tmp_path, monkeypatch):
    """Rollback safety: both readers from before parts (the one before the display, and the display's, frozen here)
    return None for a record's row and the accounts row (no ``repo_root``, no ``checkout``), so neither treats N
    records as copies of one checkout's row; the plan row stays recognized by all three."""
    _ctx, messages, update = _dispute_updates(tmp_path, monkeypatch, {"history": commit_history()})
    update()
    rows = [m for m in messages if view.REVIEW_CONTEXT_INDEX_KEY in m]
    assert len(rows) == 4 and any("display" in row[view.REVIEW_CONTEXT_INDEX_KEY] for row in rows)
    for reader in (_old_review_index_identity, _display_review_index_identity):
        assert all(reader(row) is None for row in rows), reader
    assert all({"repo_root", "checkout"}.isdisjoint(row[view.REVIEW_CONTEXT_INDEX_KEY]) for row in rows)
    plan = view._index_message({"decision_rows": []}, "plan")
    assert _old_review_index_identity(plan) == _display_review_index_identity(plan) == ("plan", "")
    assert view._review_index_identity(plan) == ("plan", "")


def test_the_reviewer_index_carries_each_repeated_delivery_once_over_twenty_waves():
    """A 20-record task-wide brief: a review part's remark equal to a field of its reason and a record's subject
    on each of its decisions are written once, so every finding's text appears once per seat that gave it and once
    in its record's verdict, however many waves the task ran; nothing is capped."""
    from ouroboros.review_history_brief import render_review_history

    history = commit_history()
    template = [r for r in history["rounds"] if r["review_record_id"] == "rec-3"][0]
    rows = [r for r in history["decision_rows"] if r["review_record_id"] == "rec-3"]
    rounds, decisions = [], []
    for n in range(20):
        rid = f"rl-wave-{n:02d}"
        wave = {**deepcopy(template), "review_record_id": rid, "subject": {"root": f"/copy-{n}", "tree_sha": f"{n:040d}"}}
        rounds.append(wave)
        decisions += [{**deepcopy(r), "review_record_id": rid, "subject": wave["subject"]} for r in rows]
    big = {**history, "rounds": rounds, "decision_rows": decisions}
    text = render_review_history(big, drive_root=None, repo_root=None)
    index = json.loads(text.split("### Recorded review dispute index", 1)[1].split("```json\n", 1)[1].split("\n```", 1)[0])
    assert all("remark" not in r and r["remark_field"] == "findings" for r in index["decision_rows"]
               if r["decision_kind"] == "review_part")
    assert all("subject" not in r for r in index["decision_rows"]) and len(index["record_subjects"]) == 20
    assert text.count('"root": "/copy-7"') == 2  # its round, and record_subjects once
    seats = sum(r["decision_kind"] == "review_part" for r in rows)
    assert text.count("OPEN CRITIC REASON " * 20) == 20 * (seats + 1)


def test_a_parts_identity_follows_every_operative_fact_and_ignores_custody(tmp_path, monkeypatch):
    """Both directions of a part's 6A identity (``content_identity``): a pending record with no decisions settling
    as FAIL, a gap appearing and then repaired, an obligation opened and then resolved each append the part that
    shows it; a revision and the seats' models churning alone (custody: the record's address entry and the
    decisions' revision) append nothing."""
    history = commit_history()
    pending = {"review_record_id": "rec-4", "revision": 1, "surface": "change", "state": "pending",
               "subject": {"root": "/copy", "snapshot_hash": "p" * 64}, "verdict": {"aggregate": "NOT_DISPATCHED"},
               "reviewers": [], "author_decisions": [], "critical": [], "advisory": []}
    history["rounds"].append(pending)
    state = {"history": history}
    _ctx, messages, update = _dispute_updates(tmp_path, monkeypatch, state)
    assert ("commit", "record:rec-4") in update()
    rec4 = [m for m in messages if view._review_index_identity(m) == ("commit", "record:rec-4")][-1]
    shown = json.loads(rec4["content"].partition("\n")[2])["current"]
    assert shown["decision_rows"] == [] and shown["review_record"] == {
        "review_record_id": "rec-4", "surface": "change", "revision": 1, "state": "pending",
        "aggregate": "NOT_DISPATCHED", "subject": pending["subject"]}  # its checkout inline, no decision says it

    def changed(mutate):
        state["history"] = deepcopy(state["history"])
        mutate(state["history"])
        return update()

    settled = changed(lambda h: h["rounds"][-1].update(state="settled", verdict={"aggregate": "FAIL"}))
    assert settled == [("commit", "record:rec-4")]
    gap = {"code": "REVIEW_HISTORY_SOURCE_UNAVAILABLE", "reason": "a source became unreadable", "source": {"record_id": "rec-2"}}
    assert changed(lambda h: h.update(gaps=[gap], status="source_unavailable")) == [("commit", "accounts")]
    assert changed(lambda h: h.update(gaps=[], status="complete")) == [("commit", "accounts")]
    obligation = {"obligation_id": "obl-2", "item": "tests", "severity": "critical", "reason": "NEW OBLIGATION"}
    assert changed(lambda h: h["open_obligations"].append(obligation)) == [("commit", "accounts")]
    assert changed(lambda h: h.update(open_obligations=h["open_obligations"][:1])) == [("commit", "accounts")]
    for key in ("display", "record_subjects"):  # a producer's own field of these names is a fact (Astra RA2)
        assert changed(lambda h: h.update({key: {"producer": 1}})) == [("commit", "accounts")], key
        assert changed(lambda h: h.update({key: {"producer": 2}})) == [("commit", "accounts")], key

    def churn(h):  # custody alone: every record's revision, and the seats' models its address entry names
        for wave in h["rounds"]:
            wave["revision"] = (wave.get("revision") or 0) + 5
            for seat in wave.get("reviewers") or []:
                seat["requested"] = {"model": "another/model"}
        for row in h["decision_rows"]:
            row["revision"] = row["revision"] + 5
    assert changed(churn) == []


def test_an_author_group_names_its_members_on_each_record_and_a_mixed_family_group_is_refused(tmp_path, monkeypatch):
    """Astra R8, both directions. A group of two clean PASS answers (no finding prose for a reference to name) from
    two records is one account in the task accounts row with its validated members, and each record's part names it
    in ``grouped_in``; a record none of whose decisions it holds names nothing. A group joining a plan objection and
    a change decision, each advertised as groupable, is refused at selection with its reason, so no receipt says it
    applied while no family shows it."""
    from ouroboros.review_resident_rows import change_parts

    history = commit_history()
    for row in history["decision_rows"]:
        if row["decision_kind"] == "review_part" and row["seat_id"] == "seat1":
            row["reason"]["findings"], row["remark"] = [], []  # a clean PASS: nothing for a prose walk to find
    history = view.canonical_decision_projection({**history, "decision_rows": [
        {k: v for k, v in row.items() if k != "decision_ref"} for row in history["decision_rows"]]})
    clean = [e for e in view.decision_entries(history) if e["bound_decision"] and e["row"]["decision_kind"] == "review_part"
             and e["row"]["seat_id"] == "seat1" and e["row"]["review_record_id"] in ("rec-1", "rec-2")]
    note = {"bound_decisions": [e["bound_decision"] for e in clean], "remark": "Closed parser passes.",
            "reason": "Both earlier PASS answers concern the parser the later record replaced."}
    shown, groups, gaps = view.project_decision_groups(history, [note], source_history=history,
                                                       selected_source=ref("selected-view", {"v": 1}))
    assert len(groups) == 1 and gaps == [] and groups[0]["covered_decisions"] == 2
    assert groups[0]["members"] == [{"review_record_id": e["row"]["review_record_id"],
                                     "decision_ref": "decision:" + view._sha(e["bound_decision"])} for e in clean]
    parts = dict(change_parts(shown))
    assert parts["rec-1"]["grouped_in"] == parts["rec-2"]["grouped_in"] == [groups[0]["group_ref"]]
    assert "grouped_in" not in parts["rec-3"]
    assert [r["group_ref"] for r in parts[""]["decision_rows"] if r["decision_kind"] == "actor_history_group"] == [
        groups[0]["group_ref"]]
    rows = {view._review_index_identity(row): row for row in view._change_rows(shown, TASK)}
    record = json.loads(rows[("commit", "record:rec-1")]["content"].partition("\n")[2])["current"]
    assert record["grouped_in"] == [groups[0]["group_ref"]]

    plan, _operative = incident_history()
    objection = next(e for e in view.decision_entries(plan) if e["bound_decision"]
                     and e["row"]["decision_kind"] == "plan_objection" and e["row"]["history_role"] == "historical")
    change = clean[0]
    options = {"entries": [{"bound_decision": e["bound_decision"], "groupable": True} for e in (objection, change)],
               "preserved_fields": []}
    monkeypatch.setattr(view, "review_note_options", lambda ctx: options)
    mixed = {"bound_decisions": [objection["bound_decision"], change["bound_decision"]], "remark": "Mixed.",
             "reason": "One account across the plan and a change review."}
    accepted, refused, _ = view._available_review_notes(SimpleNamespace(), [mixed], requested_from=0)
    assert accepted == [] and [gap["reason"] for gap in refused] == [
        "a group holds one family's decisions: plan and change decisions share no account"]
    one_family = {**mixed, "bound_decisions": [e["bound_decision"] for e in clean]}
    options["entries"] += [{"bound_decision": e["bound_decision"], "groupable": True} for e in clean[1:]]
    accepted, refused, _ = view._available_review_notes(SimpleNamespace(), [one_family], requested_from=0)
    assert len(accepted) == 1 and refused == []


def _old_row(history):
    """The whole-checkout change row a running work holds from before parts (the display's shape)."""
    return view._index_message(view.split_review_history(history)["mandatory"], "commit", "/repo", task_id=TASK)


def _parts(history, *, without=()):
    """The change dispute's parts of ``history`` (``_change_rows``), leaving out the identities in ``without``."""
    rows = view._change_rows(view.split_review_history(history)["mandatory"], TASK)
    return [row for row in rows if view._review_index_identity(row) not in without]


def test_a_whole_checkout_row_leaves_only_when_the_parts_after_it_represent_every_fact_it_holds(tmp_path, monkeypatch):
    """Astra R2 / Carbon F1, both directions at every rewrite boundary that reads standing (the superseded host rows a
    departure and a recovery pass retire, the renewal seed, the fold's refresh): an old row is retired only when the
    parts after it show each of its decision bindings (or an author group holding it), each review record it names
    (a record whose decisions it grouped, a pending record with no decision), each legacy round it kept whole (the
    task's naming its checkout aside), each producer field and gap it holds. A gap for the plan's group is the plan's
    fact. Twelve decisions are not represented by three records' empty parts. The accounts' own state (gaps, open
    obligations, unapplied author groups) is the latest reading's, as a newer accounts copy supersedes an older one:
    a gap repaired or a group applied since needs no item after the row (Carbon C2); an author group needs itself or
    every member held, a seat's answer its own revision or a later one in its place (Astra RA2), and a field the row
    holds, even empty, its key."""
    from ouroboros.context_renewal import renewal_seed
    from ouroboros.context_source_view import _obsolete_host_rows

    base = commit_history()
    members = [e["bound_decision"] for e in view.decision_entries(base) if e["bound_decision"]
               and e["row"]["review_record_id"] == "rec-1" and e["row"]["history_role"] == "historical"]
    grouped, groups, _gaps = view.project_decision_groups(base, [{"bound_decisions": members, "remark": "rec-1",
        "reason": "closed"}], source_history=base, selected_source=ref("selected-view", {"v": 1}))
    assert len(groups) == 1 and not [r for r in grouped["decision_rows"] if r.get("review_record_id") == "rec-1"
                                     and r["decision_kind"] != "actor_history_group"]
    pending = deepcopy(base)
    pending["rounds"].append({"review_record_id": "rec-4", "revision": 1, "surface": "change", "state": "pending",
                              "subject": {"root": "/repo"}, "verdict": {"aggregate": "NOT_DISPATCHED"}, "reviewers": []})
    legacy = deepcopy(base)
    legacy["rounds"].append({"attempt": 1, "commit_message": "legacy", "subject": {"snapshot_hash": "l" * 64},
                             "critical": [{"item": "x", "reason": "OPEN LEGACY FINDING"}], "advisory": []})
    named = deepcopy(legacy)  # the task's dispute names the legacy round's checkout
    named["rounds"][-1]["subject"]["checkout"] = "/repo"
    extra = {**deepcopy(base), "producer_note": {"kind": "unknown", "text": "KEEP ME"}}
    plan, _operative = incident_history()
    plan_members = [e["bound_decision"] for e in view.decision_entries(plan) if e["bound_decision"]
                    and e["row"].get("history_role") == "historical"][:2]
    plan_gap = {**deepcopy(base), "unapplied_review_groups": [
        {"selection": {"bound_decisions": plan_members, "remark": "plan", "reason": "folded"}, "reason": "'0'"}]}
    own_gap = {**deepcopy(base), "unapplied_review_groups": [
        {"selection": {"bound_decisions": [{**m, "content_sha256": "0" * 64} for m in members], "remark": "stale",
                       "reason": "folded"}, "reason": "current_or_unresolved_decision_stays_explicit"}]}
    empty = {**deepcopy(base), "decision_rows": []}
    more = [e["bound_decision"] for e in view.decision_entries(base) if e["bound_decision"]
            and e["row"]["review_record_id"] == "rec-2" and e["row"]["history_role"] == "historical"]
    wider, _groups, _gaps = view.project_decision_groups(base, [{"bound_decisions": members + more, "remark": "rec-1-2",
        "reason": "closed"}], source_history=base, selected_source=ref("selected-view", {"v": 2}))
    unheld = view.canonical_decision_projection({**deepcopy(base), "decision_rows": [
        {k: v for k, v in row.items() if k != "decision_ref"} for row in base["decision_rows"]
        if not (row["review_record_id"] == "rec-1" and row["history_role"] == "historical")]})
    repaired = {**deepcopy(base), "status": "source_unavailable", "gaps": [
        {"code": "REVIEW_HISTORY_SOURCE_UNAVAILABLE", "reason": "earlier missing source", "source": {"record_id": "rec-2"}}]}
    revised, later_answer = _with_changed_author_decision(base), _with_changed_author_decision(base)
    for history, revision in ((revised, 3), (later_answer, 12)):
        for row in history["decision_rows"]:
            if row["review_record_id"] == "rec-3" and row.get("seat_id") == "seat0":
                row["revision"] = revision
    blank = {**deepcopy(base), "producer_checks": []}
    settled_late = deepcopy(base)  # a zero-decision record the old row shows settled FAIL at revision 12
    settled_late["rounds"].append({"review_record_id": "rec-4", "revision": 12, "surface": "change", "state": "settled",
                                   "subject": {"root": "/repo"}, "verdict": {"aggregate": "FAIL"}, "reviewers": []})
    pending_early = deepcopy(base)  # ... and the part after it from revision 2, still pending (Astra RA3)
    pending_early["rounds"].append({"review_record_id": "rec-4", "revision": 2, "surface": "change", "state": "pending",
                                    "subject": {"root": "/repo"}, "verdict": {"aggregate": "NOT_PERFORMED"}, "reviewers": []})
    elsewhere = deepcopy(legacy)  # an equal attempt-1 gate of another checkout after it
    elsewhere["rounds"][-1]["subject"]["checkout"] = "/other"
    cases = {  # name: (the old row's history, the history of the parts after it, parts left out, retired?)
        "complete": (base, base, (), True),
        "twelve decisions, three empty records": (base, empty, (), False),
        "grouped record, its part missing": (grouped, grouped, [("commit", "record:rec-1")], False),
        "grouped record, its part present": (grouped, grouped, (), True),
        "pending record without decisions, no part": (pending, base, (), False),
        "pending record without decisions, its part": (pending, pending, (), True),
        "legacy round, not after it": (legacy, base, (), False),
        "legacy round, named by its checkout after it": (legacy, named, (), True),
        "extra producer field, not after it": (extra, base, (), False),
        "extra producer field, after it": (extra, extra, (), True),
        "a gap for the plan's group": (plan_gap, base, (), True),
        "a gap for this family's group, resolved since": (own_gap, base, (), True),
        "a source gap repaired since": (repaired, base, (), True),
        "an author group the newer selection dissolved, its members after it": (grouped, base, (), True),
        "an author group widened since, its members in the wider one": (grouped, wider, (), True),
        "an author group, neither it nor its members after it": (grouped, unheld, (), False),
        "a seat's answer, its later revision in its place after it": (base, revised, (), True),
        "a seat's answer of a later revision than the one after it": (later_answer, base, (), False),
        "an empty producer field, not after it": (blank, base, (), False),
        "an empty producer field, after it": (blank, blank, (), True),
        "no accounts after it": (base, base, [("commit", "accounts")], False),
        "a zero-decision record settled later than its part after it": (settled_late, pending_early, (), False),
        "a zero-decision record, the same revision after it": (settled_late, settled_late, (), True),
        "a legacy round of this checkout, an equal one of another checkout after it": (legacy, elsewhere, (), False),
    }
    head = [{"role": "system", "content": "core"}, {"role": "user", "content": "assignment"}]
    ctx = SimpleNamespace(task_id=TASK, drive_root=tmp_path, _pending_review_context={})
    for name, (old_history, after, without, retired) in cases.items():
        old = _old_row(old_history)
        transcript = [*head, old, {"role": "assistant", "content": "a reply"}, *_parts(after, without=without)]
        at = transcript.index(old)
        assert (at in resident.obsolete_review_index_positions(transcript)) is retired, name
        assert (at in _obsolete_host_rows(transcript)) is retired, name
        seed, _left = renewal_seed(transcript)
        assert (old not in seed) is retired, name
        if retired:  # the fold's refresh retires it in the same candidate
            monkeypatch.setattr("ouroboros.review_history.review_dispute_history", lambda *a, h=after, **k: deepcopy(h))
            refreshed = view.refresh_compacted_review_context(ctx, deepcopy(transcript), floor=None, selection=None)
            assert old not in refreshed, name
    # Astra RA3, the same cases in the other order: an older binary after a rollback appends its row AFTER the parts.
    # It is retired only where the standing parts show every fact it shows the same way; a fact it holds newer than
    # them (a gap, an author group, a later answer, a later settlement) keeps it.
    shown_the_same_way = {"complete", "grouped record, its part present", "pending record without decisions, its part",
                          "legacy round, named by its checkout after it", "extra producer field, after it",
                          "a gap for the plan's group", "an empty producer field, after it",
                          "a zero-decision record, the same revision after it"}
    for name, (old_history, before, without, _retired) in cases.items():
        old = _old_row(old_history)
        transcript = [*head, *_parts(before, without=without), {"role": "assistant", "content": "a reply"}, old]
        at, retired = transcript.index(old), name in shown_the_same_way
        assert (at in resident.obsolete_review_index_positions(transcript)) is retired, name
        assert (at in _obsolete_host_rows(transcript)) is retired, name
        seed, _left = renewal_seed(transcript)
        assert (old not in seed) is retired, name


def test_two_old_rows_of_equal_text_on_two_checkouts_are_each_covered_only_by_their_own_checkouts_parts():
    """Astra RA4D (G8), both directions and both orders: two whole-checkout rows from before parts whose text is
    identical but whose envelopes bind different checkouts hold different facts (a round without a checkout of its
    own belongs to the row's); the parts of one checkout cover that row alone, whichever row is read first."""
    legacy = commit_history()
    legacy["rounds"].append({"attempt": 1, "commit_message": "legacy", "subject": {"snapshot_hash": "l" * 64},
                             "critical": [{"item": "x", "reason": "OPEN LEGACY FINDING"}], "advisory": []})
    named = deepcopy(legacy)  # the parts name the legacy round's checkout: /repo
    named["rounds"][-1]["subject"]["checkout"] = "/repo"
    a = _old_row(legacy)
    b = {**deepcopy(a), view.REVIEW_CONTEXT_INDEX_KEY: {**a[view.REVIEW_CONTEXT_INDEX_KEY], "checkout": "/other"}}
    assert a["content"] == b["content"] and view._review_index_identity(b) == ("commit", "/other")
    head = [{"role": "system", "content": "core"}, {"role": "user", "content": "assignment"}]
    for first, second in ((a, b), (b, a)):
        resident._FACTS.clear()  # a process that reads them now
        transcript = [*head, first, second, {"role": "assistant", "content": "a reply"}, *_parts(named)]
        obsolete = resident.obsolete_review_index_positions(transcript)
        assert (transcript.index(a) in obsolete, transcript.index(b) in obsolete) == (True, False)


def test_an_ordinary_turn_sends_what_the_old_row_contradicts_and_a_fold_never_doubles_it(tmp_path, monkeypatch):
    """Astra RA2, repair 3 both ways. Beside a whole-checkout row from before parts, the first ordinary update sends
    the accounts when their own state differs from the row's (a gap repaired, an obligation resolved, a new gap) and
    a record's part when the record's account changed (its aggregate verdict); nothing that the row shows the same
    way. A fold hands the rows after its floor over all or nothing: a row a fact of which no part holds stays, and
    the parts it shows stay unsent beside it (the display is never doubled)."""
    from ouroboros import review_history

    ctx = SimpleNamespace(task_id=TASK, drive_root=tmp_path, _pending_review_context={})
    head = [{"role": "system", "content": "core"}, {"role": "user", "content": "assignment"}]
    base = commit_history()
    aggregate = deepcopy(base)
    aggregate["rounds"][-1]["verdict"]["aggregate"] = "NOT_PERFORMED"
    gap = {"code": "REVIEW_HISTORY_SOURCE_UNAVAILABLE", "reason": "missing source", "source": {"record_id": "rec-2"}}
    cases = {  # name: (the old row's history, the producer's history now, the parts sent)
        "nothing changed": (base, base, []),
        "a gap repaired": ({**base, "status": "source_unavailable", "gaps": [gap]}, base, [("commit", "accounts")]),
        "an obligation resolved": ({**base, "open_obligations": [*base["open_obligations"], {"obligation_id": "o2"}]},
                                   base, [("commit", "accounts")]),
        "a new gap": (base, {**base, "status": "source_unavailable", "gaps": [gap]}, [("commit", "accounts")]),
        "a record's aggregate verdict": (base, aggregate, [("commit", "record:rec-3")]),
    }
    for name, (old_history, now, sent) in cases.items():
        monkeypatch.setattr(review_history, "review_dispute_history", lambda *a, h=now, **k: deepcopy(h))
        updates = view.review_context_updates(ctx, families={"commit": ""}, messages=[*head, _old_row(old_history)])
        assert [view._review_index_identity(r) for r in updates if view.REVIEW_CONTEXT_INDEX_KEY in r] == sent, name
    opaque = _old_row({**base, "producer_checks": {"checked": False}})  # no part holds this field
    monkeypatch.setattr(review_history, "review_dispute_history", lambda *a, **k: deepcopy(base))
    folded = view.refresh_compacted_review_context(ctx, [*head, opaque, {"role": "assistant", "content": "note"}],
                                                   floor=2, selection=None)
    assert [view._review_index_identity(r) for r in folded if view.REVIEW_CONTEXT_INDEX_KEY in r] == [("commit", "/repo")]
    revised = deepcopy(base)  # custody alone (a record revision) before the floor: the same part, nothing appended
    revised["rounds"][0]["revision"] += 1
    monkeypatch.setattr(review_history, "review_dispute_history", lambda *a, **k: deepcopy(revised))
    prior = [*head, *_parts(base), {"role": "assistant", "content": "note"}]
    folded = view.refresh_compacted_review_context(ctx, prior, floor=len(prior) - 1, selection=None)
    assert [view._review_index_identity(r) for r in folded[len(prior):] if view.REVIEW_CONTEXT_INDEX_KEY in r] == []
    monkeypatch.setattr(review_history, "review_dispute_history", lambda *a, **k: deepcopy(base))
    plain = _old_row(base)  # the positive control: a represented row hands over in the same fold
    folded = view.refresh_compacted_review_context(ctx, [*head, plain, {"role": "assistant", "content": "note"}],
                                                   floor=2, selection=None)
    assert plain not in folded and ("commit", "accounts") in [view._review_index_identity(r) for r in folded]


def _with_changed_author_decision(history, record="rec-3"):
    """``history`` with one seat's answer on ``record`` revised (a late answer settling): the dispute's one changed
    decision, a new binding in the same place (record, seat, part)."""
    changed = deepcopy(history)
    for row in changed["decision_rows"]:
        if row["review_record_id"] == record and row["decision_kind"] == "review_part" and row["seat_id"] == "seat0":
            row["reason"] = {**row["reason"], "findings": [{**row["reason"]["findings"][0],
                                                           "reason": "REVISED AUTHOR DECISION " * 10}]}
            row["remark"] = row["reason"]["findings"]
    return view.canonical_decision_projection({**changed, "decision_rows": [
        {k: v for k, v in row.items() if k != "decision_ref"} for row in changed["decision_rows"]]})


def test_an_ordinary_turn_after_an_update_sends_only_what_changed_beside_the_old_row(tmp_path, monkeypatch):
    """Astra R5 through the real tool-result publisher: a running work holds its whole-checkout row from before parts;
    the window holds that row with the turn, and the parts alone, and not their union. The first producer update
    after the Update sends only the record whose decision changed (it reaches the author at once), counts every part
    the old row already shows as shown, rewrites nothing in place, delivers the tool result whole and clears the
    notification. A rewrite that admits the old row then hands it over in one candidate (the next test)."""
    from ouroboros import review_history
    from ouroboros.context_fit import estimate_context_prompt_tokens
    from ouroboros.loop_tool_execution import process_tool_results
    from ouroboros.tools.registry import ToolContext
    from tests._tool_result_delivery_shared import measured_fit

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    ctx = ToolContext(task_id=TASK, drive_root=tmp_path / "data", repo_dir=repo)
    history = commit_history()
    old = _old_row(history)
    changed = _with_changed_author_decision(history)
    monkeypatch.setattr(review_history, "review_dispute_history", lambda *a, **k: deepcopy(changed))
    monkeypatch.setattr(view, "_project_for_context", lambda c, h, o, s: view.project_review_history(h, operative_subject=o))
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "id": "review", "function": {"name": "review_change", "arguments": "{}"}}]}
    messages = [{"role": "system", "content": "Core"}, {"role": "user", "content": "Assignment"}, old, call]
    known = [m for m in view.review_context_updates(ctx, families={"commit": ""}, messages=[])
             if view.REVIEW_HISTORY_MESSAGE_KEY in m]  # every exact body the work already holds
    messages[3:3] = known  # the exact bodies the work already holds
    every = view._change_rows(view.split_review_history(changed)["mandatory"], TASK)
    rec3 = next(row for row in every if view._review_index_identity(row) == ("commit", "record:rec-3"))
    reply = {"role": "tool", "tool_call_id": "review", "content": "Stored."}
    alone = estimate_context_prompt_tokens([*messages, reply], [])
    parts_alone = estimate_context_prompt_tokens([*(m for m in messages if m is not old), reply, *every], [])
    union = estimate_context_prompt_tokens([*messages, reply, *every], [])
    window = estimate_context_prompt_tokens([*messages, reply, rec3], []) + 200
    assert alone < window and parts_alone < window < union  # each representation fits alone; their union does not
    view.queue_review_history_context(ctx, family="commit", repo_root=repo, record_id="rec-3")
    trace = {"tool_calls": []}
    process_tool_results([{"fn_name": "review_change", "is_error": False, "tool_call_id": "review", "result": "Stored.",
                           "args_for_log": {}, "trace_ref": {}}], messages, trace, lambda _text: None,
                         SimpleNamespace(_ctx=ctx), fit_candidate=measured_fit(window=window), tool_schemas=[])
    appended = [view._review_index_identity(m) for m in messages if view.REVIEW_CONTEXT_INDEX_KEY in m]
    assert appended == [("commit", "/repo"), ("commit", "record:rec-3")]  # the old row, then the changed record
    assert messages[2] is old and "REVISED AUTHOR DECISION" in messages[-1]["content"]
    assert not trace["tool_calls"][-1].get("result_partial") and messages[-2]["content"].startswith("Stored.")
    assert estimate_context_prompt_tokens(messages, []) <= window and ctx._pending_review_context == {}


@pytest.mark.parametrize("notice", ["named", "generic", "long result", "image"])
def test_an_ordinary_turn_whose_window_cannot_hold_the_old_row_beside_its_news_hands_it_over(tmp_path, monkeypatch,
                                                                                               notice):
    """Astra RA2 (critical, repair 3): through the real tool-result publisher, a window that holds the old row with
    the turn and the parts with the turn but not the old row with the changed record and the result. The envelope
    requires the rewrite: the old row hands over in this candidate (checkpointed, one host record), the changed
    decision reaches the author at once, the result is delivered whole and the published view fits (before: the
    9,521-token union published over an 8,426-token window as ``minimum_view_unfit``). A generic notice (the commit
    gate's ``family="commit"``, no record named) keeps the new letters the turn sends through the hand-over (Carbon
    RA3-F1: they were dropped). The decision is the publisher's own delivery (Astra RA3): a long result the ordinary
    projection fits beside the old row keeps the prefix whole and the old row in place. An image the same batch
    attaches is part of that request: the old row and the news fit without it, not with it, so the old row hands over
    (Astra RA4D: the decision preceded the attachment)."""
    from ouroboros import review_history
    from ouroboros.context_fit import estimate_context_prompt_tokens
    from ouroboros.loop_tool_execution import process_tool_results
    from ouroboros.tools.registry import ToolContext
    from tests._tool_result_delivery_shared import measured_fit

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    ctx = ToolContext(task_id=TASK, drive_root=tmp_path / "data", repo_dir=repo)
    history = commit_history()
    old, changed = _old_row(history), _with_changed_author_decision(history)
    monkeypatch.setattr(review_history, "review_dispute_history", lambda *a, **k: deepcopy(changed))
    monkeypatch.setattr(view, "_project_for_context", lambda c, h, o, s: view.project_review_history(h, operative_subject=o))
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "id": "review", "function": {"name": "review_change", "arguments": "{}"}}]}
    head = [{"role": "system", "content": "Core"}, {"role": "user", "content": "Assignment"}]
    messages = [*head, old, call]
    known = [m for m in view.review_context_updates(ctx, families={"commit": ""}, messages=[])
             if view.REVIEW_HISTORY_MESSAGE_KEY in m]  # every exact body the work already holds
    messages[2:2] = known
    reply = {"role": "tool", "tool_call_id": "review", "content": "Stored."}
    rec3 = next(row for row in _parts(changed) if view._review_index_identity(row) == ("commit", "record:rec-3"))
    measure = lambda rows: estimate_context_prompt_tokens(rows, [])
    window = max(measure([*messages, reply]), measure([*head, *known, *_parts(changed), call, reply])) + 400
    assert measure([*messages, reply, rec3]) > window  # the old row beside the news does not fit (the host
    # record naming what left is the 400 tokens' margin)
    fresh = [m for m in known if "review-ledger-rec-3-seat0-response" in json.dumps(  # the letter of the decision
        m[view.REVIEW_HISTORY_MESSAGE_KEY]["binding"])] if notice == "generic" else []  # whose words are new this turn
    messages[:] = [m for m in messages if m not in fresh]
    view.queue_review_history_context(ctx, family="commit", repo_root=repo,
                                      record_id="rec-3" if notice == "named" else "")
    trace = {"tool_calls": []}
    result = "Stored. " + "A LONG RESULT LINE\n" * 4000 if notice == "long result" else "Stored."
    window += 8000 if notice == "long result" else 0  # the old row and the news fit; the result is projected
    batch = [{"fn_name": "review_change", "is_error": False, "tool_call_id": "review", "result": result,
              "args_for_log": {}, "trace_ref": {}}]
    if notice == "image":  # the old row with the news fits by 100 tokens; the screenshot the batch attaches does not
        import ouroboros.tools.vision as vision

        window = measure([*messages, reply, rec3]) + 100
        monkeypatch.setattr(vision, "attach_local_image_to_context", lambda c, path, **_k: (c.messages.append(
            {"role": "user", "content": [{"type": "text", "text": "PIXELS " * 400}]}), (True, "attached"))[1])
        messages[-1]["tool_calls"].append({"type": "function", "id": "shot", "function": {"name": "ext_1_r_shot",
                                                                                         "arguments": "{}"}})
        batch.append({"fn_name": "ext_1_r_shot", "is_error": False, "tool_call_id": "shot", "args_for_log": {},
                      "trace_ref": {}, "result": json.dumps({"ok": True, "auto_attach_image": "/x/shot.png"})})
    process_tool_results(batch, messages, trace, lambda _text: None,
                         SimpleNamespace(_ctx=ctx), fit_candidate=measured_fit(window=window), tool_schemas=[])
    if notice == "image":
        assert old not in messages and "PIXELS" in str(messages) and measure(messages) <= window, measure(messages)
        assert not trace.get("tool_result_delivery") and ctx._pending_review_context == {}
        return
    if notice == "long result":
        assert old in messages and measure(messages) <= window  # the prefix is kept: the projection fits it
        return
    assert all(any(m.get(view.REVIEW_HISTORY_MESSAGE_KEY) == f[view.REVIEW_HISTORY_MESSAGE_KEY] for m in messages)
               for f in fresh)  # every new letter of the turn reaches the author
    assert old not in messages and measure(messages) <= window and ctx._pending_review_context == {}
    assert "REVISED AUTHOR DECISION" in str(messages)
    assert next(m for m in messages if m.get("role") == "tool")["content"].startswith("Stored.")
    assert not trace.get("tool_result_delivery")  # delivered whole, no unfit minimum view
    assert ("commit", "accounts") in [view._review_index_identity(m) for m in messages]


def test_a_rewrite_that_admits_the_old_row_hands_it_over_to_its_parts_in_one_candidate(tmp_path, monkeypatch):
    """Astra R5, the rewrite boundaries (a recovery pass, a renewal, a departure, a fold at or after its floor): the
    parts the old row and the rows after it do not yet show are written right after it, so it is superseded in this
    same candidate and leaves with the rewrite's superseded host rows (the recovery pass replaces it by one record,
    the parts stay). A rewrite that starts after the old row admits nothing; a producer that cannot be read, or one
    whose dispute no longer shows a record the old row holds, changes nothing (all or nothing). The recovery pass
    that hands over itself (``hand_over``, every driver's host_copies rung) retains the removed rows at their
    positions in the request it was given and prices that request, never the union with the parts (Astra RA2: a
    5,513-token request grew to 6,507 with a "saving")."""
    from ouroboros import review_history
    from ouroboros.context_source_view import _obsolete_host_rows, emergency_address_view
    from tests.test_context_reclaim_materializer import _request

    history = commit_history()
    changed = _with_changed_author_decision(history)
    state = {"history": changed}
    monkeypatch.setattr(review_history, "review_dispute_history", lambda *a, **k: deepcopy(state["history"]))
    monkeypatch.setattr(view, "_project_for_context", lambda c, h, o, s: view.project_review_history(h, operative_subject=o))
    ctx = SimpleNamespace(task_id=TASK, drive_root=tmp_path, _pending_review_context={})
    old = _old_row(history)
    rec3 = next(row for row in _parts(changed) if view._review_index_identity(row) == ("commit", "record:rec-3"))
    messages = [{"role": "system", "content": "Core"}, {"role": "user", "content": "Assignment"}, old,
                {"role": "assistant", "content": "A reply."}, rec3]  # the changed record went out at once
    handed = view.materialize_change_parts(ctx, deepcopy(messages))
    added = [view._review_index_identity(m) for m in handed[3:-2]]
    assert handed[:3] == messages[:3] and added == [("commit", "record:rec-1"), ("commit", "record:rec-2"),
                                                     ("commit", "accounts")]  # rec-3's newest copy already stands
    assert 2 in resident.obsolete_review_index_positions(handed) and 2 in _obsolete_host_rows(handed)
    rebuilt, receipt = emergency_address_view(handed, _request(handed, 1), rung="host_copies", drive_root=tmp_path,
                                              task_id=TASK)
    assert receipt.status == "applied" and old not in rebuilt
    assert {view._review_index_identity(m) for m in rebuilt if view.REVIEW_CONTEXT_INDEX_KEY in m} == {
        ("commit", "record:rec-1"), ("commit", "record:rec-2"), ("commit", "record:rec-3"), ("commit", "accounts")}
    from ouroboros import context_compaction
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.context_budget import bound_host_row
    from ouroboros.context_fit import estimate_context_prompt_tokens
    from ouroboros.loop_messages import CONTEXT_FACTS_NAME
    kept, persist = [], context_compaction._persist_reclaim_checkpoint
    monkeypatch.setattr(context_compaction, "_persist_reclaim_checkpoint",
                        lambda rows, *a, **k: kept.append(list(rows)) or persist(rows, *a, **k))
    measure = lambda rows: estimate_context_prompt_tokens(rows, [])
    # A fact superseded after the parts' place stands at 5 in the request and at 8 in the union with the parts.
    stale = bound_host_row(CONTEXT_FACTS_NAME, "Stale exact facts. " * 200)
    later = [*messages, stale, {"role": "assistant", "content": "Another reply."},
             bound_host_row(CONTEXT_FACTS_NAME, "Current facts.")]
    for given, positions, in_union in ((messages, [2], [2]), (later, [2, 5], [2, 8])):
        before, unions = deepcopy(given), []

        def hand_over(rows):
            unions.append(view.materialize_change_parts(ctx, rows))
            return unions[-1]

        rebuilt, receipt = emergency_address_view(given, _request(given, 1), rung="host_copies", drive_root=tmp_path,
                                                  task_id=TASK, measure_candidate=measure, hand_over=hand_over)
        assert receipt.status == "applied" and old not in rebuilt and given == before
        (union,) = unions
        assert [union.index(given[i]) for i in positions] == in_union
        source = json.loads(read_actor_source_bytes(tmp_path, TASK, receipt.checkpoint_ref))
        assert source["positions"] == positions and source["rows"] == [given[i] for i in positions]
        assert source["observed_view_revision"] == context_compaction.context_reclaim_transcript_sha256(given)
        assert "messages" not in source
        (card,) = [row for row in rebuilt if context_compaction._capsule_metadata(row)[1]]
        assert rebuilt == [*given[:2], card, *union[3:6],
                           *(row for i, row in enumerate(given) if i > 2 and i not in positions)]
        assert [view._review_index_identity(row) for row in union[3:6]] == added
        assert receipt.reclaimed_tokens == measure(given) - measure(rebuilt) > 0
    unchanged, declined = emergency_address_view(later, _request(later, 1), rung="host_copies", drive_root=tmp_path,
                                                 task_id=TASK, measure_candidate=lambda _rows: 1,
                                                 hand_over=lambda rows: view.materialize_change_parts(ctx, rows))
    assert unchanged is later and declined.status == "no_measurable_shrink" and declined.checkpoint_ref is None
    assert kept == []  # the removed rows are the whole source: no full checkpoint of any request
    from ouroboros.context_renewal import renewal_view
    seed, record = renewal_view(messages, observation=None, drive_root=tmp_path, task_id=TASK, measure=measure,
                                hand_over=lambda rows: view.materialize_change_parts(ctx, rows))
    raw = json.dumps(messages, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    assert record is not None and old not in seed and record["host_rows"] >= 1  # the hand-over is progress
    assert record["source"]["sha256"] == hashlib.sha256(raw).hexdigest()  # the record names the actual input
    assert view.materialize_change_parts(ctx, deepcopy(messages), start=3) == messages  # starts after it
    state["history"] = {**changed, "rounds": changed["rounds"][1:],  # rec-1 unreadable now: not representable
                        "decision_rows": [r for r in changed["decision_rows"] if r["review_record_id"] != "rec-1"]}
    assert view.materialize_change_parts(ctx, deepcopy(messages)) == messages
    monkeypatch.setattr(review_history, "review_dispute_history", lambda *a, **k: (_ for _ in ()).throw(OSError("x")))
    assert view.materialize_change_parts(ctx, deepcopy(messages)) == messages


@pytest.mark.parametrize("writer", ["late settlement", "author decision"])
def test_a_hand_over_writes_a_record_revised_again_after_its_last_copy_so_the_newest_stands(tmp_path, writer):
    """Astra RA2 (critical), with the real ledger writers: an ordinary turn already sent a record's part beside the
    old whole-checkout row; the record is revised again (a late seat settles it FAIL with a new critical finding, or
    the author replaces an acceptance with a deferral) before the next rewrite. The hand-over writes the newer copy
    after that earlier copy, so the renewal seed keeps the newest words, never the stale copy."""
    from ouroboros import review_ledger as ledger
    from ouroboros.context_renewal import renewal_seed
    from ouroboros.review_history import review_dispute_history
    from ouroboros.tools.registry import ToolContext
    from tests.test_review_ledger import _answer, _facts, _panel, _pending_panel_record, _raw

    repo, task = tmp_path / "repo", "task-1"
    (repo / ".git").mkdir(parents=True)
    ctx = ToolContext(task_id=task, repo_dir=repo, drive_root=tmp_path)
    rid = (_pending_panel_record(tmp_path) if writer == "late settlement" else ledger.write_record(
        tmp_path, ledger.build_wave_record(_facts(_panel()), surface="change", drive_root=tmp_path)))["record_id"]
    ledger.revise_record(tmp_path, rid, lambda r: {**r, "subject": {**r["subject"], "root": str(repo)},
                                                   "brief": {**r["brief"], "dispute_input": {"previous_records": [], "gaps": []}}})
    history = review_dispute_history(drive_root=tmp_path, repo_root=repo, task_id=task, previous_records=[rid])
    old = view._index_message(view.split_review_history(history)["mandatory"], "commit", str(repo), task_id=task)
    transcript = [{"role": "system", "content": "Core"}, {"role": "user", "content": "Assignment"}, old,
                  {"role": "assistant", "content": "The author continues."}]
    if writer == "late settlement":
        ledger.settle_from_collected(tmp_path, rid, [_raw("s2", "anthropic/claude-x")])
    else:
        ledger.note_author_decision(tmp_path, rid, {"disposition": "accepted", "rationale": "MY PROVISIONAL ANSWER"})
    transcript += view.review_context_updates(ctx, families={"record:" + rid: rid}, messages=transcript)
    assert ("commit", "record:" + rid) in [view._review_index_identity(r) for r in transcript[4:]]
    if writer == "late settlement":
        marker = "LATE SOURCE-BOUND REFUTATION"
        finding = {"item": "binding", "verdict": "FAIL", "severity": "critical", "reason": marker}
        ledger.settle_from_collected(tmp_path, rid, [_raw("s3", "google/gemini", raw_text=marker, answers={
            "change": _answer("change", "FAIL", findings=[finding])})])
    else:
        marker = "MY LATEST EXPLICIT DEFERRAL"
        ledger.note_author_decision(tmp_path, rid, {"disposition": "deferred", "rationale": marker})
    handed = view.materialize_change_parts(ctx, transcript)
    seed, _left = renewal_seed(handed)
    standing = [m for m in seed if view._review_index_identity(m) == ("commit", "record:" + rid)]
    assert old not in seed and len(standing) == 1 and marker in standing[0]["content"]


def test_a_body_a_cut_removed_comes_back_with_its_own_records_news_and_never_with_anothers(tmp_path, monkeypatch):
    """Astra R11 / RA2, both directions: after a recorded cut took every selectable body, a notification naming rec-3
    re-sends rec-3's own bodies and never rec-1's or rec-2's; a generic notification with nothing changed re-sends
    none; a standing that moved on rec-1 (a successor wave made it current) sends rec-1's part and no body, the exact
    body staying in custody; a decision whose words changed brings its body back with the part."""
    history = commit_history()
    state = {"history": history}
    ctx, messages, update = _dispute_updates(tmp_path, monkeypatch, state)
    update()  # the parts
    owners = {}
    for row in view.review_context_updates(ctx, families={"commit": ""}, messages=[]):
        if view.REVIEW_HISTORY_MESSAGE_KEY in row:
            path = row[view.REVIEW_HISTORY_MESSAGE_KEY]["binding"]["source_ref"]["path"]
            owners[path] = next(rid for rid in ("rec-1", "rec-2", "rec-3") if rid in path)
    assert set(owners.values()) == {"rec-1", "rec-2", "rec-3"}

    def bodies(families):
        rows = view.review_context_updates(ctx, families=families, messages=messages)
        return sorted(owners[r[view.REVIEW_HISTORY_MESSAGE_KEY]["binding"]["source_ref"]["path"]] for r in rows
                      if view.REVIEW_HISTORY_MESSAGE_KEY in r)
    about_rec3 = bodies({"commit": "", "record:rec-3": "rec-3"})
    assert about_rec3 and set(about_rec3) == {"rec-3"}  # its own bodies, never another record's
    assert bodies({"commit": ""}) == []  # a generic notification with nothing changed re-sends none
    changed = deepcopy(history)
    for row in changed["decision_rows"]:
        if row["review_record_id"] == "rec-1":
            row["history_role"] = "current"
    state["history"] = changed
    assert bodies({"commit": ""}) == [] and ("commit", "record:rec-1") in [view._review_index_identity(r) for r in
        view.review_context_updates(ctx, families={"commit": ""}, messages=messages)]  # the part, no body
    state["history"] = _with_changed_author_decision(changed, record="rec-1")
    assert set(bodies({"commit": ""})) == {"rec-1"}  # a decision with new words: its body with its part
    state["history"] = changed  # the same standing news beside an old whole row that showed rec-1 (Astra RA3)
    beside = view.review_context_updates(ctx, families={"commit": ""}, messages=[_old_row(history)])
    assert ("commit", "record:rec-1") in [view._review_index_identity(r) for r in beside]
    assert not [r for r in beside if view.REVIEW_HISTORY_MESSAGE_KEY in r]  # its cut letters stay cut



def test_a_new_author_or_reviewer_repeating_a_cut_letter_gets_its_own_attributed_body(tmp_path, monkeypatch):
    """Astra RA4D (G6), both directions: after a cut took the bodies, a new record whose seat repeats an earlier
    critic's letter byte for byte, and whose author quotes it as the rebuttal, is shown each under its own binding
    (the reading coalesced the equal bytes onto the cut letter): never the cut critic's body under the cut binding.
    While the earlier body is resident the shared words are in view and nothing is sent twice."""
    history = commit_history()
    state = {"history": history}
    ctx, messages, update = _dispute_updates(tmp_path, monkeypatch, state)
    update()  # the parts of rec-1..3; no body resident: a cut took them
    first = history["rounds"][0]["reviewers"][0]["response"]["source"]

    def own(name, role):  # this record's own retained address of the same bytes
        return {**first, "role": role, "ref": {**ref(name, {"own": name}), "sha256": first["ref"]["sha256"],
                                               "size": first["ref"]["size"]}}
    reply, rebuttal = own("review-ledger-rec-4-seat0-response", "response"), own("review-ledger-rec-4-rebuttal", "rebuttal")
    new = deepcopy(history["rounds"][2])
    new.update(review_record_id="rec-4", commit_message="fix 4", author_rebuttal={"source": rebuttal, "same_content_as": first})
    new["reviewers"][0]["response"] = {"source": reply, "same_content_as": first}
    rows = [{**deepcopy(row), "review_record_id": "rec-4", **({"source": reply} if row.get("seat_id") == "seat0" else {})}
            for row in history["decision_rows"] if row["review_record_id"] == "rec-3"]
    state["history"] = view.canonical_decision_projection({**deepcopy(history), "rounds": [*history["rounds"], new],
        "decision_rows": [{k: v for k, v in row.items() if k != "decision_ref"} for row in [*history["decision_rows"], *rows]]})

    def sent(resident):
        return [r[view.REVIEW_HISTORY_MESSAGE_KEY]["binding"]["source_ref"]["path"] for r in view.review_context_updates(
            ctx, families={"commit": "", "record:rec-4": "rec-4"}, messages=[*messages, *resident])
            if view.REVIEW_HISTORY_MESSAGE_KEY in r]
    paths = sent([])
    assert reply["ref"]["path"] in paths and rebuttal["ref"]["path"] in paths  # each in its own name
    assert first["ref"]["path"] not in paths  # the cut letter stays cut
    held = next(b for b in view.split_review_history(history)["bodies"]
                if b["binding"]["source_ref"]["path"] == first["ref"]["path"])
    paths = sent([view._body_message(held, TASK)])  # the earlier letter resident: its words are in view
    assert reply["ref"]["path"] not in paths and rebuttal["ref"]["path"] not in paths
    # Astra RA5F F8: rec-4 shown while its seat was pending; the seat's late answer repeats the cut letter, and the
    # next ordinary notice (naming nothing) brings that answer under rec-4's own binding, the cut one staying cut.
    pending = deepcopy(state["history"])
    pending["rounds"][-1]["reviewers"][0]["response"] = {"source": {**reply, "status": "pending"}}
    pending["decision_rows"] = [row for row in pending["decision_rows"]
                                if not (row["review_record_id"] == "rec-4" and row.get("seat_id") == "seat0")]
    late, state["history"] = state["history"], view.canonical_decision_projection({**pending, "decision_rows": [
        {k: v for k, v in row.items() if k != "decision_ref"} for row in pending["decision_rows"]]})
    update()  # rec-4's part while its seat is pending
    state["history"] = late
    paths = [r[view.REVIEW_HISTORY_MESSAGE_KEY]["binding"]["source_ref"]["path"] for r in view.review_context_updates(
        ctx, families={"commit": ""}, messages=messages) if view.REVIEW_HISTORY_MESSAGE_KEY in r]
    assert reply["ref"]["path"] in paths and first["ref"]["path"] not in paths, paths


def test_a_hand_over_reads_by_name_the_records_an_old_row_holds_that_no_attempt_binds(tmp_path):
    """Repair 3 at the real producer: a whole-checkout row from before parts holds records the ledger index found
    (no attempt row binds them, none is otherwise resident). The rewrite that admits it reads those records by name,
    so their parts stand after it and it leaves in the same candidate; nothing else is written."""
    from ouroboros import review_ledger as ledger
    from ouroboros.review_history import review_dispute_history
    from tests.test_review_ledger import BOTH, _facts, _raw

    rids = []
    for words in ("FIRST", "SECOND"):
        rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(
            _facts([_raw("s1", "m1", parts=BOTH, raw_text=words)], task_id=TASK), drive_root=tmp_path))["record_id"]
        ledger.revise_record(tmp_path, rid, lambda r: {**r, "surface": "change", "subject": {**r["subject"], "root": "/repo"}})
        rids.append(rid)
    history = review_dispute_history(drive_root=tmp_path, repo_root=None, task_id=TASK, previous_records=rids)
    old = view._index_message(view.selected_review_history(history, drive_root=tmp_path, task_id=TASK)["mandatory"],
                              "commit", "/repo", task_id=TASK)
    messages = [{"role": "system", "content": "Core"}, {"role": "user", "content": "Assignment"}, old,
                {"role": "assistant", "content": "A reply."}]
    ctx = SimpleNamespace(task_id=TASK, drive_root=tmp_path, _pending_review_context={})
    handed = view.materialize_change_parts(ctx, deepcopy(messages))
    added = [view._review_index_identity(m) for m in handed[3:-1]]
    assert sorted(added[:-1]) == sorted(("commit", "record:" + rid) for rid in rids) and added[-1] == ("commit", "accounts")
    assert resident.obsolete_review_index_positions(handed) == (2,)


def test_a_provable_checkout_hands_over_beside_one_that_must_stay(tmp_path, monkeypatch):
    """Astra RA3 (an opaque neighbour), both directions: two whole-checkout rows from before parts stand; one holds a
    producer field no part shows and must stay byte-exact, the other is provably covered. The covered one hands over
    in the same candidate (its parts written, it leaves with the rewrite), the opaque one stays as it was and the
    parts it shows stay unsent, so nothing is shown twice."""
    from ouroboros import review_history

    a, b = commit_history("a"), commit_history("b")
    task_wide = view.canonical_decision_projection({**deepcopy(a), "rounds": [*a["rounds"], *b["rounds"]],
        "decision_rows": [{k: v for k, v in r.items() if k != "decision_ref"} for r in [*a["decision_rows"], *b["decision_rows"]]],
        "record_heads": [*a["record_heads"], *b["record_heads"]]})
    monkeypatch.setattr(review_history, "review_dispute_history", lambda *a_, **k: deepcopy(task_wide))
    monkeypatch.setattr(view, "_project_for_context", lambda c, h, o, s: view.project_review_history(h, operative_subject=o))
    ctx = SimpleNamespace(task_id=TASK, drive_root=tmp_path, _pending_review_context={})
    row_a = view._index_message(view.split_review_history(a)["mandatory"], "commit", "/a", task_id=TASK)
    opaque = view._index_message(view.split_review_history({**b, "producer_checks": {"checked": False}})["mandatory"],
                                 "commit", "/b", task_id=TASK)
    messages = [{"role": "system", "content": "Core"}, {"role": "user", "content": "Assignment"}, row_a, opaque,
                {"role": "assistant", "content": "A reply."}]
    handed = view.materialize_change_parts(ctx, deepcopy(messages))
    obsolete = set(resident.obsolete_review_index_positions(handed))
    assert 2 in obsolete and opaque in handed and handed.index(opaque) not in obsolete  # A leaves, B stays exactly
    written = [view._review_index_identity(m) for m in handed[3:] if m is not opaque and view.REVIEW_CONTEXT_INDEX_KEY in m]
    assert ("commit", "record:a-1") in written and not any(i[1].startswith("record:b-") for i in written)


ENDED = {"by": "merge_receipt", "pr": 7, "receipt_id": "receipt-7", "merged_at": "2026-11-25T17:29:28Z"}


def concluded_history(*, noted=True, scale=30):
    """Two change records of one checkout, rec-1's change ended (a merged receipt names it; the accounts say so) and
    rec-2 still in work. rec-1 holds a FAIL answer with two findings (one carrying an obligation), a clean PASS, an
    answer the mind noted, an unanswered part (open) and an author decision; rec-2 one FAIL answer. Returns the
    producer's history and the mandatory part the resident rows are written from (the note applied, as a selection
    applies it); ``scale`` sizes the critic's words."""
    rounds, rows = [], []
    finding = lambda item, severity, words, **extra: {"item": item, "verdict": "FAIL", "severity": severity,  # noqa: E731
                                                      "reason": words * scale, "model": "m0", "slot_id": "seat0", **extra}
    answers = {"rec-1": [
        {"status": "responded", "verdict": "FAIL", "critical": 1, "coverage": "n/a", "findings": [
            finding("code_quality", "critical", "CRITIC WORDS ONE ", obligation_id="obl-1"),
            finding("tests_affected", "advisory", "CRITIC WORDS TWO ")]},
        {"status": "responded", "verdict": "PASS", "critical": 0, "coverage": "n/a", "findings": []},
        {"status": "responded", "verdict": "PASS", "critical": 0, "coverage": "n/a",
         "findings": [finding("architecture_doc", "advisory", "CRITIC WORDS THREE ")]},
        {"status": "unanswered", "verdict": "", "critical": 0, "coverage": "missing", "findings": [],
         "error": "coupling_block_missing"}],
        "rec-2": [{"status": "responded", "verdict": "FAIL", "critical": 1, "coverage": "n/a",
                   "findings": [finding("code_quality", "critical", "LIVE CRITIC WORDS ")]}]}
    for n, (rid, seats_answers) in enumerate(answers.items(), 1):
        subject, seats = {"root": "/repo", "kind": "index", "tree_sha": f"{n}" * 40}, []
        for j, answer in enumerate(seats_answers):
            source = {"role": "response", "part": "change", "seat_id": f"seat{j}", "chars": 500, "status": "retained",
                      "ref": ref(f"review-ledger-{rid}-seat{j}-response", {"rid": rid, "j": j}), "task_id": TASK}
            seats.append({"seat_id": f"seat{j}", "status": "responded", "answers": {"change": answer},
                          "response": {"text": "RAW CRITIC TEXT", "source": source}})
            rows.append({"review_record_id": rid, "revision": 3, "subject": subject, "decision_kind": "review_part",
                         "seat_id": f"seat{j}", "part": "change", "source": source, "remark": answer["findings"],
                         "history_role": "current" if answer["status"] == "responded" else "open",
                         "status": {"recorded_verdict": answer["verdict"], "response_status": answer["status"]},
                         "reason": deepcopy(answer)})
        decisions = []
        if rid == "rec-1":
            decision = {"disposition": "rejected", "rationale": "AUTHOR RATIONALE stands. " * 5,
                        "source_ref": {"role": "author_decision", "status": "retained", "task_id": TASK,
                                       "ref": ref(f"review-ledger-{rid}-author-author_decision", {"rid": rid})}}
            decisions.append(decision)
            rows.append({"review_record_id": rid, "revision": 3, "subject": subject, "decision_kind": "author_decision",
                         "remark": "Explicit author decision", "status": "rejected", "history_role": "current",
                         "reason": decision["rationale"], "source": decision["source_ref"]})
        rounds.append({"review_record_id": rid, "revision": 3, "surface": "change", "subject": subject, "state": "settled",
                       "verdict": {"aggregate": "FAIL"}, "commit_message": f"change {n}", "brief": {"goal": f"change {n}"},
                       "critical": [], "advisory": [], "reviewers": seats, "author_decisions": decisions})
    history = view.canonical_decision_projection({"kind": "review_dispute_history", "status": "complete",
        "rounds": rounds, "decision_rows": rows, "gaps": [], "record_heads": ["rec-1", "rec-2"],
        "concluded": {"rec-1": dict(ENDED)}})
    mandatory = view.split_review_history(history)["mandatory"]
    if noted:
        entry = next(e for e in view.decision_entries(history) if e["row"].get("seat_id") == "seat2"
                     and e["row"]["review_record_id"] == "rec-1")
        mandatory, applied, _ = view.project_decision_notes(mandatory, [{
            "bound_decision": entry["bound_decision"], "remark": "MY NOTE: the doc row was updated",
            "reason": "MY NOTE: settled by the next commit"}], source_history=history)
        assert len(applied) == 1
    return history, mandatory


def _record_part(parts, rid):
    return next(part for part in parts if view._review_index_identity(part) == ("commit", "record:" + rid))


def test_a_concluded_records_list_keeps_each_decisions_typed_facts_and_every_reader():
    """Owner 1A (28.11), the list of 09.10: a concluded record's decision list keeps every decision by its
    ``decision_ref``, each settled seat answer by seat, part, standing and status with, per finding, exactly its item,
    verdict and severity (and obligation), the reviewer's words behind the address of its answer; the mind's note,
    the author decision and the open answer stay byte-identical; the address table, the record once, how the change
    ended and the whole earlier row's checkpoint position are there. No host-written reason line: the critic's words
    leave the list whole. The envelope keeps the part's identity, standing and full ``sha256``; notes bind only from
    the decisions kept whole, never from a listed one."""
    history, mandatory = concluded_history()
    parts = view._change_rows(mandatory, TASK)
    accounts = parts[-1]
    assert view._review_index_identity(accounts) == ("commit", "accounts")
    assert accounts[view.REVIEW_CONTEXT_INDEX_KEY]["concluded"] == ["rec-1"]
    assert view._resident_view(accounts)["concluded"] == {"rec-1": ENDED}
    part = _record_part(parts, "rec-1")
    checkpoint = ref("checkpoint-of-the-cut", {"rows": 9})
    listed = resident.decision_list_row(part, source=checkpoint, position=7, concluded=ENDED)
    full, current, meta = view._resident_view(part), view._resident_view(listed), listed[view.REVIEW_CONTEXT_INDEX_KEY]
    assert meta["display"] == 2 and {key: meta[key] for key in ("family", "contribution", "record", "standing", "sha256")} == {
        key: part[view.REVIEW_CONTEXT_INDEX_KEY][key] for key in ("family", "contribution", "record", "standing", "sha256")}
    assert view._review_index_identity(listed) == ("commit", "record:rec-1")
    assert listed["content"].startswith(resident.LIST_HEADING + "\n") and len(listed["content"]) < len(part["content"])
    assert "CRITIC WORDS" not in listed["content"] and "CRITIC WORDS ONE" in part["content"]
    assert [row["decision_ref"] for row in current["decision_rows"]] == [row["decision_ref"] for row in full["decision_rows"]]
    originals = {row["decision_ref"]: row for row in full["decision_rows"]}
    whole = []
    for row in current["decision_rows"]:
        original = originals[row["decision_ref"]]
        if "text" in row:
            assert set(row) == {"decision_ref", "decision_kind", "seat_id", "part", "history_role", "status", "remark", "text"}
            assert row["remark"] == [{key: f[key] for key in ("item", "verdict", "severity", "obligation_id") if key in f}
                                     for f in original["reason"]["findings"]]
            assert row["status"] == original["status"] and row["text"] == original["source"] in current["addresses"]
        else:
            assert row == original
            whole.append(original)
    assert sorted(row.get("seat_id") or row["decision_kind"] for row in whole) == ["author_decision", "seat2", "seat3"]
    assert [row["remark"] for row in current["decision_rows"] if "text" in row] == [
        [{"item": "code_quality", "verdict": "FAIL", "severity": "critical", "obligation_id": "obl-1"},
         {"item": "tests_affected", "verdict": "FAIL", "severity": "advisory"}], []]  # a clean PASS: no finding
    assert "MY NOTE" in listed["content"] and current["addresses"] == full["addresses"]
    assert current["review_record"]["subject"] == history["rounds"][0]["subject"]
    assert current["whole_row"] == {"checkpoint": checkpoint, "position": 7} and current["concluded"] == ENDED
    bindings, full_bindings = view._index_bindings(current), view._index_bindings(full)
    assert set(bindings) == {row["decision_ref"] for row in whole} and all(bindings[k] == full_bindings[k] for k in bindings)
    assert resident.decision_list_row(listed, source=checkpoint, position=7) is None  # a list is never listed again
    assert resident.decision_list_row(accounts, source=checkpoint, position=9) is None  # nor the accounts


def _parts_review_index_identity(row):
    """The resident-row recognizer as merged with parts (#4566), frozen: any display tag but the integer 1 unknown."""
    meta, text = row.get(view.REVIEW_CONTEXT_INDEX_KEY), row.get("content")
    if (not isinstance(meta, dict) or meta.get("family") not in {"plan", "commit"} or not _old_hash(meta.get("sha256"))
            or not isinstance(text, str)
            or meta.get("visible_sha256") != hashlib.sha256(text.encode("utf-8")).hexdigest()):
        return None
    if "display" in meta and not (type(meta.get("display")) is int and meta["display"] == 1):
        return None
    part = meta.get("contribution")
    if part is not None:
        record = meta.get("record")
        if meta["family"] == "commit" and part == "record" and isinstance(record, str) and record:
            return "commit", "record:" + record
        return ("commit", "accounts") if meta["family"] == "commit" and part == "accounts" else None
    root = meta.get("checkout") if type(meta.get("display")) is int and meta.get("display") == 1 else meta.get("repo_root")
    return (meta["family"], root) if isinstance(root, str) else None


def test_every_reader_before_the_list_holds_it_as_an_unknown_row_it_never_retires():
    """Rollback: the three readers before the list (before the display, the display's, the parts') recognize the list
    as no row of theirs, so none retires it as a copy, every cut of theirs protects it (a resident row no reader names
    obsolete) and their seed keeps it; the full part beside it stays theirs."""
    _history, mandatory = concluded_history()
    part = _record_part(view._change_rows(mandatory, TASK), "rec-1")
    listed = resident.decision_list_row(part, source=ref("cut", {"rows": 1}), position=3, concluded=ENDED)
    for reader in (_old_review_index_identity, _display_review_index_identity, _parts_review_index_identity):
        assert reader(listed) is None, reader
    assert _parts_review_index_identity(part) == ("commit", "record:rec-1")


def test_a_listed_record_is_not_sent_again_until_one_of_its_decisions_changes(tmp_path, monkeypatch):
    """No bounce (Fable D12, Astra R11): once a cut lists rec-1, an ordinary turn's update and a fold's refresh keep the
    list as rec-1's standing copy (nothing appended, nothing replaced), another record's news appends that record
    alone, and a changed decision of rec-1 appends its whole part, which supersedes the list."""
    history, _mandatory = concluded_history(noted=False)
    state = {"history": history}
    ctx, messages, update = _dispute_updates(tmp_path, monkeypatch, state)
    assert update() == [("commit", "record:rec-1"), ("commit", "record:rec-2"), ("commit", "accounts")]
    at = next(i for i, m in enumerate(messages) if view._review_index_identity(m) == ("commit", "record:rec-1"))
    listed = resident.decision_list_row(messages[at], source=ref("cut", {"rows": len(messages)}), position=at,
                                        concluded=ENDED)
    messages[at] = listed
    assert update() == []
    refreshed = view.refresh_compacted_review_context(ctx, deepcopy(messages), floor=None, selection=None)
    assert [row for row in refreshed if view._review_index_identity(row) == ("commit", "record:rec-1")] == [listed]
    changed = deepcopy(history)
    next(r for r in changed["decision_rows"] if r["review_record_id"] == "rec-2")["history_role"] = "historical"
    state["history"] = changed
    assert update() == [("commit", "record:rec-2")]
    reopened = deepcopy(changed)
    next(r for r in reopened["decision_rows"] if r["review_record_id"] == "rec-1")["history_role"] = "historical"
    state["history"] = reopened
    assert update() == [("commit", "record:rec-1")]
    assert at in resident.obsolete_review_index_positions(messages)


def test_a_list_whose_change_is_in_work_again_is_shown_whole_at_the_next_update(tmp_path, monkeypatch):
    """1A RQ1 (Astra F2, Carbon F2), both directions: two records are listed, rec-2 by inheritance from rec-1. The
    producer no longer names rec-1 concluded (its author's word of work) while rec-2 stays concluded by its own fact:
    the next update appends rec-1's whole part (superseding its list) and the accounts, never a body a cut removed,
    and rec-2 keeps its list; once rec-2 is no longer concluded either, its whole part follows. A fold's refresh
    shows a list whose change is in work again whole in place where it may rewrite, and appends it after its floor."""
    history, _mandatory = concluded_history(noted=False)
    history["concluded"]["rec-2"] = {"by": "earlier_round_of", "record_id": "rec-1"}
    state = {"history": history}
    ctx, messages, update = _dispute_updates(tmp_path, monkeypatch, state)
    assert update() == [("commit", "record:rec-1"), ("commit", "record:rec-2"), ("commit", "accounts")]
    at = {rid: next(i for i, m in enumerate(messages) if view._review_index_identity(m) == ("commit", "record:" + rid))
          for rid in ("rec-1", "rec-2")}
    for rid, i in at.items():
        messages[i] = resident.decision_list_row(messages[i], source=ref("cut", {"rows": len(messages)}), position=i,
                                                 concluded=history["concluded"][rid])
    listed = deepcopy(messages)
    assert update() == []
    state["history"] = deepcopy(history)
    state["history"]["concluded"] = {"rec-2": {"by": "author", "state": "abandoned"}}
    sent = view.review_context_updates(ctx, families={"commit": ""}, messages=messages)
    assert [view._review_index_identity(row) for row in sent] == [("commit", "record:rec-1"), ("commit", "accounts")]
    assert not resident._listed_envelope(sent[0][view.REVIEW_CONTEXT_INDEX_KEY]) and "CRITIC WORDS ONE" in sent[0]["content"]
    messages.extend(sent)
    assert at["rec-1"] in resident.obsolete_review_index_positions(messages)
    assert at["rec-2"] not in resident.obsolete_review_index_positions(messages) and update() == []
    state["history"]["concluded"] = {}
    assert update() == [("commit", "record:rec-2"), ("commit", "accounts")]
    refreshed = view.refresh_compacted_review_context(ctx, deepcopy(listed), floor=None, selection=None)
    rows = {view._review_index_identity(row): i for i, row in enumerate(refreshed) if view.REVIEW_CONTEXT_INDEX_KEY in row}
    assert all(not resident._listed_envelope(refreshed[rows[("commit", "record:" + rid)]][view.REVIEW_CONTEXT_INDEX_KEY])
               and rows[("commit", "record:" + rid)] == i for rid, i in at.items())
    kept = view.refresh_compacted_review_context(ctx, deepcopy(listed), floor=len(listed), selection=None)
    assert kept[:len(listed)] == listed and [view._review_index_identity(row) for row in kept[len(listed):]
                                             if view.REVIEW_CONTEXT_INDEX_KEY in row] == [
        ("commit", "record:rec-1"), ("commit", "record:rec-2"), ("commit", "accounts")]


def test_the_authors_words_for_a_conclusion_stay_once_in_the_task_accounts():
    """RQ1D (Astra D11), both directions: a list shows how its change ended without a second copy of the author's
    rationale (the task accounts' ``concluded`` holds it, and the list says so), so the words never make the list
    dearer; a receipt's fact is shown whole."""
    _history, mandatory = concluded_history()
    part = _record_part(view._change_rows(mandatory, TASK), "rec-1")
    words = "We dropped this variant for the simpler design. " * 20
    said = {"by": "author", "state": "abandoned", "rationale": words, "recorded_at": "2026-11-30T10:00:00+00:00"}
    listed = resident.decision_list_row(part, source=ref("cut", {"rows": 1}), position=3, concluded=said)
    assert words not in listed["content"] and view._resident_view(listed)["concluded"] == {
        "by": "author", "state": "abandoned", "recorded_at": "2026-11-30T10:00:00+00:00",
        "rationale_at": "the task accounts' concluded"}
    receipt = resident.decision_list_row(part, source=ref("cut", {"rows": 1}), position=3, concluded=dict(ENDED))
    assert view._resident_view(receipt)["concluded"] == ENDED
