"""What an unfinished helper has spent itself, on its own card: honest while a session is open, two reads a tree."""
from __future__ import annotations

import pytest

from ouroboros import delegate_custody as custody, store, usage_accounting as ua, usage_store
from ouroboros.gateway import member_usage as mu, work_projection as wp
from ouroboros.task_results import write_task_result

ENGINE_TOKENS = {"prompt_tokens": 1000, "completion_tokens": 200}


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setenv("TOTAL_BUDGET", "0")
    wp._RESULTS.clear()
    usage_store.migrate_from_journal(tmp_path)
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    yield tmp_path
    wp._RESULTS.clear()


def call(root, task_id="kid", *, cost=0.5, usage=ENGINE_TOKENS, settle=True):
    attempt = ua.reserve_attempt(ua.AttemptRequest(model="openai/test", provider="openai", reservation_usd=1.0,
                                                   drive_root=root, task_id=task_id, root_task_id="root"))
    ua.mark_dispatched(attempt)
    if settle:
        ua.settle_attempt(attempt, usage, cost_usd=cost, cost_final=True)


def session(root, task_id="kid", *, run_id="", settled=False, billed=False, tokens=700):
    run_id = run_id or f"run-{task_id}"
    assert custody.record_started(root, custody.RunCustody(
        run_id=run_id, task_id=task_id, root_task_id="root", parent_task_id="root", route_id="claude"))
    if billed:
        ua.record_subscription_session(run_id, drive_root=root, route="claude", model="m", task_id=task_id, spend_usd=2.0,
                                       root_task_id="root", input_token_usage={"total_tokens": tokens, "cache_read_tokens": None,
                                                                              "cache_write_tokens": None}, completion_tokens=50)
    if settled:
        assert custody.emit(root, custody.SETTLED, {"run_id": run_id, "task_id": task_id, "root_task_id": "root",
                                                    "state": "succeeded", "ledger_recorded": billed})


def states(root, *names, publication=None, raw=None):
    rows = [{"activity_id": "root", "phase": "working", "kind": "managed_task", "chat_id": 1, "started_at": 1.0}]
    rows += [{**rows[0], "activity_id": name, "parent_task_id": parent, "root_task_id": "root"}
             for name, _, parent in (item.partition("<") for item in names) for parent in [parent or "root"]]
    [work] = wp.works_snapshot(root, rows, raw or {}, publication=publication)["works"]
    return work["members"]["states"]


def carrier(amount, *, final=True, unpriced=False, still_open=False, rows=True):
    return {"scope": "own", "tracked_amount": amount, "has_unpriced": unpriced, "tracked_final": final,
            "accounting_open": still_open, "has_rows": rows}


CASES = {
    "nothing-yet": (lambda r: None, {"cost_presentation": carrier(None, final=False, rows=False)}),
    "settled-calls": (lambda r: (call(r), call(r)), {"total_tokens": 2400, "cost_presentation": carrier(1.0)}),
    # A call on its way is a ceiling of the price, on this card as on every other; the tokens are those already spent.
    "a-call-on-its-way": (lambda r: (call(r), call(r, settle=False)),
                          {"total_tokens": 1200, "cost_presentation": carrier(1.5, final=False, still_open=True)}),
    # A session of Claude Code or Codex books nothing before it ends: the amount is a tracked part (``has_unpriced``),
    # never "up to" it, and no token count stands for the whole.
    "open-session": (lambda r: (call(r), session(r)), {"cost_presentation": carrier(0.5, unpriced=True, still_open=True)}),
    "open-session-alone": (session, {"cost_presentation": carrier(None, final=False, unpriced=True, still_open=True, rows=False)}),
    "open-session-and-call": (lambda r: (session(r), call(r, settle=False)),
                              {"cost_presentation": carrier(1.0, final=False, unpriced=True, still_open=True)}),
    "one-billed-one-open": (lambda r: (session(r, settled=True, billed=True), session(r, run_id="next")),
                            {"cost_presentation": carrier(2.0, unpriced=True, still_open=True)}),
    "closed-without-a-bill": (lambda r: (call(r), session(r, settled=True)), {"cost_presentation": carrier(0.5, unpriced=True)}),
    "billed-session": (lambda r: (call(r), session(r, settled=True, billed=True)),
                       {"total_tokens": 1950, "cost_presentation": carrier(2.5)}),
    "a-session-that-gave-half": (lambda r: (call(r), session(r, settled=True, billed=True, tokens=None)),
                                 {"cost_presentation": carrier(2.5)}),
    "a-call-that-gave-none": (lambda r: (call(r), call(r, usage={})), {"cost_presentation": carrier(1.0)}),
}


@pytest.mark.parametrize("spend, expected", CASES.values(), ids=CASES)
def test_a_helpers_usage_is_whole_or_says_what_is_missing(root, spend, expected):
    spend(root)
    publication = {}
    found = states(root, "kid", publication=publication)
    assert found["kid"]["usage"] == expected
    assert "usage" not in found["root"], "a root's own accounting is its card's"
    assert publication["reusable"] is True


def test_a_leads_usage_is_its_own_without_its_helpers(root):
    call(root, "lead")
    call(root, "deep", cost=3.0)
    session(root, "deep")
    found = states(root, "lead", "deep<lead")
    assert found["lead"]["usage"] == {"total_tokens": 1200, "cost_presentation": carrier(0.5)}
    assert found["deep"]["usage"] == {"cost_presentation": carrier(3.0, unpriced=True, still_open=True)}


def test_fifty_three_helpers_cost_one_read_of_the_sessions_and_one_of_the_ledger(root, monkeypatch):
    names = [f"kid{index}" for index in range(53)]
    for name in names[:4]:
        call(root, name)
    session(root, names[0])
    opened, made = [], store.Txn.__init__
    read, made_ledger = [], usage_store.Txn.__init__
    inside, measured = [], mu.member_usage

    def counted(*args):
        monkeypatch.setattr(store.Txn, "__init__", lambda self, *a, **k: opened.append(1) or made(self, *a, **k))
        monkeypatch.setattr(usage_store.Txn, "__init__", lambda self, *a, **k: read.append(1) or made_ledger(self, *a, **k))
        inside.append(usage := measured(*args))
        monkeypatch.setattr(store.Txn, "__init__", made)
        monkeypatch.setattr(usage_store.Txn, "__init__", made_ledger)
        return usage

    monkeypatch.setattr(wp, "member_usage", counted)
    found = states(root, *names)
    assert (len(opened), len(read)) == (1, 1)
    assert sum("total_tokens" in found[name]["usage"] for name in names) == 3 and len(inside[0]) == 53
    states(root)
    assert (len(opened), len(read)) == (1, 1), "a task without helpers reads nothing for them"


@pytest.mark.parametrize("fault", ["ledger", "sessions", "no-ledger"])
def test_a_failed_read_spoils_neither_the_state_nor_the_truth(root, monkeypatch, fault):
    call(root)
    publication = {}
    if fault == "ledger":
        def busy(*_a, **_k):
            raise ua.UsageLockUnavailable("busy", reason="contention")
        monkeypatch.setattr(usage_store, "read", busy)
    elif fault == "sessions":
        def busy(*_a, **_k):
            raise store.StoreBusy("busy", reason="contention")
        monkeypatch.setattr("ouroboros.delegate_custody_current.task_snapshot", busy)
    else:
        usage_store.forget(root)
        for path in (root / usage_store.STORE_REL).parent.glob(f"{usage_store.STORE_REL.name}*"):
            path.unlink()
    kid = states(root, "kid", publication=publication)["kid"]
    assert kid["activity"] == "working" and [entry["action"] for entry in kid["controls"]] == ["wrap_up", "stop"]
    if fault == "sessions":  # the ledger answered: an unread session may still bring money, so nothing reads whole
        assert kid["usage"] == {"cost_presentation": carrier(0.5, unpriced=True, still_open=True)}
    else:
        assert "usage" not in kid
    assert publication["reusable"] is (fault == "no-ledger"), "a failed read is made again; an absent ledger is known"
    assert not (root / usage_store.STORE_REL).exists() or fault != "no-ledger", "a display creates no ledger"


def test_a_helper_paid_by_another_store_is_read_there_and_a_foreign_one_nowhere(root, monkeypatch):
    from ouroboros import install_identity

    other, foreign = root / "other", root.parent / "foreign"
    other.mkdir()
    usage_store.migrate_from_journal(other)
    write_task_result(other, "root", "running", root_task_id="root")
    call(root, "kid", cost=9.0)
    call(other, "kid")
    with install_identity.acting_as(foreign):
        install_identity.initialize_install()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    publication = {}
    found = states(root, "kid", "near", "copied", publication=publication, raw={
        "kid": {"model_payer_root": str(other)}, "copied": {"budget_drive_root": str(foreign)}})
    assert found["kid"]["usage"] == {"total_tokens": 1200, "cost_presentation": carrier(0.5)}
    assert found["near"]["usage"] == {"cost_presentation": carrier(None, final=False, rows=False)}
    assert "usage" not in found["copied"]
    assert publication["roots"] == [str(other)], "its ledger moves the state's revision too"
    assert publication["reusable"] is True, "a foreign ledger stays foreign: asking again tells nothing"
