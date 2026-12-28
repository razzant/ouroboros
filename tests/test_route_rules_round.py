"""A work whose routing rules chose its lead, over the real round loop of ``tests/_native_model_testing`` (its scripted
engine; the rules' policy is the only other fake). The lead runs on the approval it was chosen under (its route to that
confirmed recipient). When that consent is lost (a recipient the rules need unconfirmed, the rules unreadable, turned
off, the lead's option removed, or its recipient replaced, even confirmed again), no model of the round is asked any
more: nothing further is uploaded or created, the configured fallbacks included, the round ends on the host's typed
veto, and my human reads why. An ordinary failure of the lead while its approval stands walks to the fallback as
before, an edit of the rules since notwithstanding.

The stand's primary sends on Main's role, so the lead's own pin (``routing_policy.lead_dispatch``) is not entered here;
``tests/test_route_rules.py`` holds it, the recipient met where the pinned lead leaves among it. The last tests settle
the decision itself at a reached limit, and keep its approval in the copy a Continue reads."""
from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest

from ouroboros import llm_attempt, route_choice, route_rules
from ouroboros.loop_llm_call import HOST_DISPATCH_WITHHELD
from tests._native_model_testing import A, B, C, MODEL, SIBLING, THIRD, _BAD, _says, _scripted_round
from tests._native_model_testing import live_wait as live_wait, main_call as main_call, setup as setup  # noqa: F401 -- the shared scripted engine and its fixtures

LEAD, APPROVAL = route_choice.LEAD_KEY, route_rules.APPROVAL_KEY
POLICY = {"router": "pick:router", "rules": "Long questions go to the exact model.", "default": "exact",
          "evaluator": {"model": "acme/evaluator", "use_local": False}, "reads": ["conversation"],
          "options": [{"id": "exact", "name": "Exact", "model": MODEL, "use_local": False}]}
LOST = {  # what happened to the rules' consent, and what my human reads of it
    "consent": ({"state": "recipient_unconfirmed"}, "is not confirmed now"),
    "unread": ({"state": "unreadable"}, "could not be read now"),
    "off": ({"state": "off", "revision": ""}, "are off now"),  # ``policy: null``: their grants are gone too
    "removed": ({"permitted": False}, "routing rules changed"),  # the lead's option and its grant removed
    # The same model on a replaced recipient, which my human confirmed again (a new policy revision): another approval.
    "replaced": ({"approval": "a2", "revision": "r2"}, "routing rules changed"),
}
STEPS = {A: [_says("lead")], B: [_says("spare")], C: [_says("third")]}
ORDINARY = {"source": "room", "model": "acme/ordinary", "use_local": False}


def _ruled() -> dict:
    """The carriers of a work the rules routed to ``MODEL`` (``route_rules.decide``): revision r1, approval a1."""
    return {LEAD: {"source": "rules", "model": MODEL, "use_local": False},
            route_rules.INTENT_KEY: {"revision": "r1", "room": "", "decided": "selected"},
            route_rules.REVISION_KEY: "r1", APPROVAL: "a1"}


@pytest.fixture
def rules(monkeypatch):
    """The saved, confirmed rules, as ``routing_policy`` reads them now (a test changes them mid-round)."""
    from ouroboros import routing_policy

    state = {"state": "active", "revision": "r1", "permitted": True, "approval": "a1"}
    monkeypatch.setattr(routing_policy, "active_profile", lambda settings=None: (
        state["state"], POLICY if state["state"] == "active" else None))
    monkeypatch.setattr(routing_policy, "policy_revision", lambda settings=None: state["revision"])
    monkeypatch.setattr(routing_policy, "lead_approval", lambda route, settings=None: (  # none without rules or grant
        state["approval"] if state["permitted"] and state["state"] not in ("off", "unreadable") else ""))
    monkeypatch.setattr(routing_policy, "lead_dispatch", lambda *_a: nullcontext(), raising=False)  # the pin: unused
    return state


def _uploaded(run) -> list:
    return [payload["model"] for payload, _key in run.uploads]


def _withheld(run, model, kind):
    """The round ended on the host's veto at ``model``'s send, which was not asked. My human reads why in the host's
    terminal notice, the row delivery shows (``task_finalization.prepare_terminal_send_event``); the loop's own text
    stays the transcript's salvage."""
    words = LOST[kind][1]
    vetoes = [row for row in run.usage["llm_call_refs"] if row.get("failure_code") == HOST_DISPATCH_WITHHELD]
    assert [(row["model"], row["provider_code"]) for row in vetoes] == [(model, llm_attempt.ROUTING_WITHHELD)], vetoes
    assert vetoes[0]["provider_not_dispatched"] is True and words in vetoes[0]["presend_guidance"]
    notice = run.usage.get("terminal_provider_notice") or ""
    assert "was not asked" in notice and words in notice, notice
    assert "check any work already done, then choose a model by name and start a separate task." in notice
    assert "Any files written so far are preserved in the workspace." in notice
    assert run.source == "same_route_refusal_no_resend"


@pytest.mark.parametrize("kind", sorted(LOST))
def test_a_work_whose_rules_lost_their_consent_asks_no_model_at_all(main_call, monkeypatch, rules, kind):
    rules.update(LOST[kind][0])
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], STEPS, metadata=_ruled())
    assert _uploaded(run) == [] and run.models == [], (run.models, _uploaded(run))
    _withheld(run, MODEL, kind)


@pytest.mark.parametrize("kind", ["consent", "off", "removed", "replaced"])
def test_consent_lost_while_the_lead_failed_reaches_no_fallback(main_call, monkeypatch, rules, kind):
    def failed():  # the lead's ordinary refusal, while my human changes the rules
        rules.update(LOST[kind][0])
        return _BAD

    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], {**STEPS, A: [failed]}, metadata=_ruled())
    assert _uploaded(run) == [A] and run.models == [A], (run.models, _uploaded(run))
    _withheld(run, SIBLING, kind)


def test_consent_lost_while_the_fallbacks_request_goes_up_starts_no_generation(main_call, monkeypatch, rules):
    gateway = main_call[1]
    upload = gateway.upload_model_request

    def uploading(payload, **kwargs):
        if json.loads(payload)["model"] == B:  # the engine's own gates ask the rules again before its create
            rules.update(LOST["consent"][0])
        return upload(payload, **kwargs)

    monkeypatch.setattr(gateway, "upload_model_request", uploading)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], {**STEPS, A: [_BAD]}, metadata=_ruled())
    assert _uploaded(run) == [A, B] and run.models == [A] and len(gateway.creates) == 1, (run.models, gateway.creates)
    _withheld(run, SIBLING, "consent")


@pytest.mark.parametrize("edited", [False, True], ids=["standing", "rules edited"])
def test_an_ordinary_failure_of_the_ruled_lead_walks_to_its_fallback(main_call, monkeypatch, rules, edited):
    def failed():  # an edit of the rules leaves the lead's approval, and the fallback keeps its own authorization
        if edited:
            rules["revision"] = "r2"
        return _BAD

    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], {**STEPS, A: [failed]}, metadata=_ruled())
    assert run.text == "spare" and run.models == [A, B] and _uploaded(run) == [A, B], (run.models, run.text)


# --- the decision at a reached limit, and the copy of it a Continue reads ---------------------------------------------


def _abstained(monkeypatch, tmp_path, *, paid, approval, reaches_limit=False):
    """``route_rules.decide`` of a work admitted on ``ORDINARY`` whose router abstains. The default either already
    pays, always fits, or pays only when the router has consumed the remaining budget."""
    from ouroboros import extension_routing, routing_policy, task_store, usage_admission, work_sources

    metadata = {LEAD: dict(ORDINARY), route_rules.INTENT_KEY: {"revision": "r1", "room": ""}}
    store = {"row": {"id": "t1", "metadata": dict(metadata)}}

    def patch(root, task_id, mutate):
        updated = mutate(dict(store["row"]))
        if updated is not None:
            store["row"] = {**updated, "task_id": task_id}
        return dict(store["row"])

    asked, priced = [], []
    monkeypatch.setattr(task_store, "patch_document", patch)
    monkeypatch.setattr(routing_policy, "active_profile", lambda settings=None: ("active", POLICY))
    monkeypatch.setattr(routing_policy, "policy_revision", lambda settings=None: "r1")
    monkeypatch.setattr(routing_policy, "ask_binding", lambda skill, router=False, settings=None: (
        {**POLICY["evaluator"], "reads": POLICY["reads"]} if router else None))
    exact = bool(approval)  # the default option stands while its agreement does
    monkeypatch.setattr(routing_policy, "option_availability", lambda revision, settings=None: {"exact": exact})
    monkeypatch.setattr(routing_policy, "lead_approval", lambda route, settings=None: approval)
    monkeypatch.setattr(route_rules, "saved_local_only", lambda settings: False)
    monkeypatch.setattr(usage_admission, "needs_paid_admission", lambda work, root=None: False)
    monkeypatch.setattr(usage_admission, "task_route", lambda work: (work["metadata"][LEAD]["model"], False, "", False))

    def refusals(works, **_k):
        priced.append((bool(asked), tuple(works)))
        return {key: paid or (reaches_limit and bool(asked)) for key in works}

    monkeypatch.setattr(usage_admission, "global_limit_refusals", refusals)
    monkeypatch.setattr(route_rules, "_opening", lambda task, metadata: (ORDINARY["model"], False))
    monkeypatch.setattr(route_rules, "_window", lambda evaluator: None)
    monkeypatch.setattr(route_rules, "_time_left", lambda ctx, task: None)
    monkeypatch.setattr(work_sources, "open_work_sources", lambda task, *, ctx, reads: SimpleNamespace(request={}))
    monkeypatch.setattr(extension_routing, "model_router_publication", lambda router: {"permissions": frozenset()})
    monkeypatch.setattr(extension_routing, "dispatch_model_router",
                        lambda ctx, router, request, *, sources, deadline, publication: asked.append(request))
    ctx = SimpleNamespace(task_id="t1", task_attempt=1, task_metadata=metadata, task_depth=0, drive_root=str(tmp_path))
    halt = route_rules.decide(ctx, {"id": "t1", "metadata": dict(metadata)}, metadata)
    return halt, ctx, metadata, store["row"], asked, priced


@pytest.mark.parametrize("paid,reaches_limit", [(False, False), (True, False), (False, True)],
                         ids=["free default", "paid default", "router spends remaining budget"])
def test_a_router_abstaining_at_a_reached_limit_never_makes_a_paid_default_the_lead(
        monkeypatch, tmp_path, paid, reaches_limit):
    halt, ctx, metadata, row, asked, priced = _abstained(monkeypatch, tmp_path, paid=paid, approval="a1",
                                                        reaches_limit=reaches_limit)
    assert priced == [(False, ("exact",)), (True, ("exact",))]
    offered = asked[0]["options"][0]
    assert halt is None and (offered["available"], offered["reason"]) == (
        (False, route_rules._PAID) if paid else (True, ""))
    if paid or reaches_limit:  # the admitted ordinary carrier runs on its own authorization, and my human reads why
        assert ctx.model_routing_result == {"status": "unavailable", "model": ORDINARY["model"],
                                            "reason": route_rules._WORDS["paid_default"]}
        assert metadata[LEAD] == row["metadata"][LEAD] == ORDINARY
        assert APPROVAL not in metadata and APPROVAL not in row["metadata"]
    else:
        assert ctx.model_routing_result == {"status": "default", "model": MODEL,
                                            "reason": route_rules._WORDS["abstained"]}
        assert metadata[LEAD] == row["metadata"][LEAD] == {"source": "rules", "model": MODEL, "use_local": False}
        assert metadata[APPROVAL] == row["metadata"][APPROVAL] == "a1"


def test_the_router_and_my_human_read_which_limit_is_spent(monkeypatch, tmp_path):
    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", tmp_path / "settings.json")
    for settings, limit in (("{}", "total budget is spent"), ('{"OUROBOROS_MONTHLY_BUDGET_USD": 20}', "monthly limit is reached")):
        (tmp_path / "settings.json").write_text(settings, encoding="utf-8")
        _halt, ctx, _metadata, _row, asked, _priced = _abstained(monkeypatch, tmp_path, paid=True, approval="a1")
        assert asked[0]["options"][0]["reason"] == f"The {limit}, and this option's model would be paid."
        assert ctx.model_routing_result["reason"] == (f"The router chose no option; the {limit}, and the default "
                                                      "option's model would be paid.")


def test_a_default_whose_agreement_fell_halts_even_where_it_would_be_paid(monkeypatch, tmp_path):
    halt, ctx, metadata, row, _asked, priced = _abstained(monkeypatch, tmp_path, paid=True, approval="")
    assert priced == [(False, ("exact",))]  # consent is decided before rechecking the tariff
    assert (halt["kind"], halt["detail"]) == ("consent", "lead")  # lost consent: no ordinary carrier in its place
    assert metadata[LEAD] == ORDINARY and APPROVAL not in metadata and APPROVAL not in row["metadata"]


def test_a_stored_copy_keeps_the_approval_with_the_documents_rules_lead_alone():
    """A worker's older copy of its task written over the document (``owner_model.preserve_carrier``: its result, a
    saved record) carries the approval the document's rules lead runs on, never its own: the Continue reads it there
    (``route_rules.carried``), and my human's own choice of the model leaves none."""
    from ouroboros.owner_model import preserve_carrier

    ruled = {"source": "rules", "model": MODEL, "use_local": False}
    document = {"metadata": _ruled(), route_rules.RESULT_KEY: {"status": "selected", "model": MODEL, "reason": "long"}}
    older = {"metadata": {LEAD: dict(ORDINARY), route_rules.INTENT_KEY: {"revision": "r1", "room": ""}}}
    stored = preserve_carrier(document, older)
    assert stored["metadata"][LEAD] == ruled and stored["metadata"][APPROVAL] == "a1"
    assert route_rules.carried({**document, **stored})[APPROVAL] == "a1"
    stale = {"metadata": {**older["metadata"], APPROVAL: "a0"}}  # a copy's own proof
    assert preserve_carrier(document, stale)["metadata"][APPROVAL] == "a1"
    unproven = {**document, "metadata": {key: value for key, value in _ruled().items() if key != APPROVAL}}
    assert APPROVAL not in preserve_carrier(unproven, stale)["metadata"]
    mine = {"source": "owner", "model": "acme/mine", "use_local": False}
    chosen = {**document, "metadata": {**_ruled(), LEAD: mine},  # the document still holds the approval beside it
              "owner_model": {"request_id": "rq-1", "action": "set", "receipts": {"rq-1": {"ok": True}}}}
    kept = preserve_carrier(chosen, stale)
    assert kept["metadata"][LEAD] == mine and APPROVAL not in kept["metadata"]
    assert kept["owner_model"] == chosen["owner_model"] and route_rules.carried({**chosen, **kept}) == {}
    assert preserve_carrier(document, {"status": "completed"}) == {"status": "completed"}  # nothing it does not write
