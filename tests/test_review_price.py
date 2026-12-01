"""What one review by one reviewer row costs, measured from the usage ledger.

A review is every attempt of one seat in one wave — a reading reviewer's turns and the light
verdict-extraction call summed — so the price of a row is the median of its recent waves on its
model, with their count and range. No history is "cost unknown", never a one-call estimate;
Settings → Agents prints the same words.
"""
from __future__ import annotations

import json
import os
import stat
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import review_price as rp, usage_store
from ouroboros.contracts.schema_versions import SCHEMA_VERSION_KEY
from ouroboros.review_price import PLAN_USAGE_CATEGORY, REVIEW_USAGE_CATEGORY, review_price, review_price_text
from tests._usage_store_testing import ledger_rows, root, write_journal  # noqa: F401 -- the fixture

REPO = Path(__file__).resolve().parents[1]
MODEL, LIGHT = "openrouter/fake-reviewer", "openrouter/fake-light"


def _attempt(index, *, wave, row, model, cost, priced=True, category=REVIEW_USAGE_CATEGORY, settled=True, **closing):
    """One attempt's journal records. ``priced`` is the reservation's fact (did the catalog know a price before the
    send); ``cost`` is what its settlement recorded (``None``: closed without a sum); ``settled=False`` leaves it open."""
    base = dict(attempt_id=f"a-{index}", root_task_id="r", task_id="t", **({"kind": kind} if (
                    kind := closing.pop("kind", "attempt")) else {}),
                provider=closing.pop("provider", "openrouter"), model=model, category=category, review_wave_id=wave,
                review_slot_id=row, reservation_upper_bound_usd=5.0, pricing_known=priced, ts=f"2026-10-17T10:{index:02d}:00Z")
    closed = {**base, "state": "settled", "cost_usd": None if cost is None else float(cost), "cost_final": True, **closing}
    return [{**base, "state": "reserved"}, {**base, "state": "dispatched"}, *([closed] if settled else [])]


def _seed(data_root):
    write_journal(data_root, _history())
    ledger_rows(data_root)  # the server's one-time import; a display read never imports


def _history():
    rows, index = [], 0
    for wave, (first, second, extraction) in enumerate([(0.10, 0.20, 0.01), (0.50, 0.40, 0.01), (1.00, 1.50, 0.02)]):
        # The last wave ran on a model the catalog had no price for before the send: its exact sums are the bill.
        for model, cost in ((MODEL, first), (MODEL, second), (LIGHT, extraction)):  # two turns + the extraction call
            rows += _attempt(index, wave=f"w{wave}", row="critic", model=model, cost=cost, priced=wave != 2)
            index += 1
    rows += _attempt(index, wave="w-old", row="critic", model="openrouter/previous-model", cost=9.0)  # another model
    rows += _attempt(index + 1, wave="w-plan", row="critic", model=MODEL, cost=7.0, category="plan_review_review")
    # A subscription call inside a review (its verdict read by a Light model on a subscription) closes without a
    # sum: a seat and time, no API money, so the wave keeps its measured API cost.
    rows += _attempt(index + 2, wave="w-subscription", row="critic", model=MODEL, cost=0.91)
    rows += _attempt(index + 3, wave="w-subscription", row="critic", model="claudexor::codex=light", cost=None,
                     provider="claudexor")
    # Seats with a paid call whose sum is not all there stay unmeasured, whatever the catalog knew beforehand:
    # still open, closed without a sum (also in a record that names no ``kind``, which reads as an attempt), a known
    # subtotal with an unpriced remainder, an estimate, a subscription call closed administratively.
    abandoned = dict(cost=None, provider="claudexor", cost_final=False, settle_reason="abandoned")
    for offset, (wave, unsure) in enumerate((("w-open", dict(settled=False)), ("w-no-sum", dict(cost=None)),
                                             ("w-no-kind", dict(cost=None, kind=None)),
                                             ("w-partial", dict(cost_partial=True)), ("w-abandoned", abandoned),
                                             ("w-estimated", dict(cost_final=False, cost_estimated=True)))):
        rows += _attempt(index + 4 + 2 * offset, wave=wave, row="critic", model=MODEL, cost=40.0)
        rows += _attempt(index + 5 + 2 * offset, wave=wave, row="critic", model=MODEL, **{"cost": 40.0, **unsure})
    # A row whose every call runs on a subscription: its review cost no API money. A seat that sent nothing has no cost.
    rows += _attempt(index + 20, wave="w-seat-only", row="seated", model=MODEL, cost=None, provider="claudexor")
    rows += [record for record in _attempt(index + 21, wave="w-unsent", row="idle", model=MODEL, cost=None)
             if record["state"] == "reserved"] + [dict(attempt_id=f"a-{index + 21}", kind="attempt", root_task_id="r",
             task_id="t", provider="openrouter", model=MODEL, category=REVIEW_USAGE_CATEGORY, review_wave_id="w-unsent",
             review_slot_id="idle", reservation_upper_bound_usd=5.0, pricing_known=True, state="released",
             ts="2026-10-17T10:59:00Z")]
    # A released reservation on another model beside this seat's settled call: only the
    # model whose send was witnessed enters the seat's `models`.
    rows += _attempt(index + 22, wave="w-mixed", row="mixed", model=MODEL, cost=0.60)
    rows += [dict(attempt_id=f"a-{index + 23}", kind="attempt", root_task_id="r", task_id="t",
             provider="openrouter", model="openrouter/reserved-only", category=REVIEW_USAGE_CATEGORY,
             review_wave_id="w-mixed", review_slot_id="mixed", reservation_upper_bound_usd=5.0,
             pricing_known=True, state="released", ts="2026-10-17T11:00:00Z")]
    return rows


def test_one_review_costs_the_median_of_its_measured_waves(root):  # noqa: F811
    from ouroboros._usage_rows import summary_delta
    from ouroboros.usage_ledger import is_abandoned_settlement

    _seed(root)

    price = review_price(root, "critic", MODEL)

    assert price is not None and price.reviews == 4, (
        "a wave is measured by its recorded sums (a price unknown before the send is still a bill, a subscription "
        "call is no API money); another model, other surfaces and a wave with an open, sum-less or partial paid "
        "call are not this price")
    assert (round(price.usd, 2), round(price.low, 2), round(price.high, 2)) == (0.91, 0.31, 2.52)
    assert review_price_text(price) == "≈$0.91 per review (median of 4 measured, $0.31–$2.52)"
    assert review_price(root, "critic", "openrouter/never-used") is None
    assert review_price(root, "stranger", MODEL) is None
    assert review_price_text(None) == "cost unknown"
    # «Priced» for this view is stricter than landed spend: it accepts only final, non-partial sums and
    # subscription calls that settled without a sum. The accounting ledger still books estimates.
    with usage_store.read(root) as txn:
        seat_rows = txn.review_seat_costs(REVIEW_USAGE_CATEGORY, limit=50)
    seats = {seat["wave_id"]: bool(seat["priced"]) for seat in seat_rows}
    mixed = next(seat for seat in seat_rows if seat["wave_id"] == "w-mixed")
    by_wave: dict = {}
    for row in ledger_rows(root):
        if row.get("category") == REVIEW_USAGE_CATEGORY and row.get("state") != "released":
            delta = summary_delta(row)
            by_wave.setdefault(row["review_wave_id"], []).append(row["state"] == "settled" and (
                (row.get("provider") == "claudexor" and not is_abandoned_settlement(row))
                or (bool(delta.priced) and not delta.unknown and row.get("cost_final") is True)))
    assert {wave: measured for wave, measured in seats.items() if wave != "w-unsent"} == {
        wave: all(flags) for wave, flags in by_wave.items()}
    assert {wave for wave, measured in seats.items() if not measured} == {
        "w-open", "w-no-sum", "w-no-kind", "w-partial", "w-abandoned", "w-estimated"}
    # A review made only of subscription calls cost no API money; a seat that sent nothing is not a review.
    assert review_price_text(review_price(root, "seated", MODEL)) == "no API cost per review"
    assert review_price(root, "idle", MODEL) is None
    # A released reservation beside this seat's settled call: the send was never witnessed, so the
    # seat's `models` names only the model that ran, and only that one carries the seat's price.
    assert mixed["models"] == MODEL and mixed["priced"]
    assert review_price(root, "mixed", "openrouter/reserved-only") is None
    assert review_price(root, "mixed", MODEL).reviews == 1


def test_a_plan_ask_has_its_own_price_and_never_moves_a_reviews(root):  # noqa: F811
    _seed(root)

    plan = review_price(root, "critic", MODEL, category=PLAN_USAGE_CATEGORY)

    assert plan is not None and (plan.reviews, plan.usd) == (1, 7.0)
    assert review_price_text(plan, "plan ask") == "≈$7.00 per plan ask (1 measured)"
    assert review_price(root, "critic", MODEL).reviews == 4, "the plan wave never enters a review's median"
    assert review_price(root, "critic", LIGHT, category=PLAN_USAGE_CATEGORY) is None


def test_settings_prints_the_same_words(root, monkeypatch):  # noqa: F811
    from ouroboros.gateway import settings as settings_mod
    from ouroboros.review_price import ReviewPrice

    _seed(root)
    monkeypatch.setattr(settings_mod, "DATA_DIR", root)
    rows = [{"subagent_id": "critic", "review_eligible": True, "route": {"kind": "api_model", "target_id": MODEL}},
            {"subagent_id": "newcomer", "review_eligible": True, "route": {"kind": "api_model", "target_id": MODEL}}]
    costs = settings_mod._review_pool_costs(rows)
    assert costs["critic"]["basis"] == "observed_reviews" and costs["critic"]["reviews"] == 4
    assert costs["newcomer"] == {"usd_per_review": None, "basis": "unknown"}
    # Above the toFixed threshold the page and Python must agree, including the endpoints of a range.
    huge = ReviewPrice(usd=1e26, reviews=1, low=1e26, high=1e26)
    spread = ReviewPrice(usd=2.5e21, reviews=2, low=1e21, high=3e21)
    rows += [{"subagent_id": row, "review_eligible": True, "route": {"kind": "api_model", "target_id": MODEL}}
             for row in ("huge", "spread")]
    costs.update({"huge": huge.as_cost(), "spread": spread.as_cost()})
    script = ("import fs from 'node:fs'; import { reviewCostText } from './web/modules/subagent_status_primitives.js';"
              "const { rows, costs } = JSON.parse(fs.readFileSync(0, 'utf8'));"
              "console.log(JSON.stringify(rows.map((row) => reviewCostText(row, costs[row.subagent_id] || null))));")
    shown = json.loads(subprocess.run(["node", "--input-type=module", "-e", script], cwd=REPO, check=True,
                                      capture_output=True, text=True, encoding="utf-8",
                                      input=json.dumps({"rows": rows, "costs": costs})).stdout)
    assert shown == [review_price_text(review_price(root, "critic", MODEL)), "cost unknown",
                     review_price_text(huge), review_price_text(spread)]
    assert shown[2:] == ["≈$1e+26 per review (1 measured)",
                         "≈$2.5e+21 per review (median of 2 measured, $1e+21–$3e+21)"]


def test_a_charge_below_the_printed_precision_is_never_a_zero():
    from ouroboros.review_price import ReviewPrice

    tiny = ReviewPrice(usd=0.00003, reviews=1, low=0.00003, high=0.00003)
    assert review_price_text(tiny, "first call") == "<$0.0001 per first call (1 measured)"
    spread = ReviewPrice(usd=0.02, reviews=3, low=0.00003, high=0.05)
    assert review_price_text(spread) == "≈$0.02 per review (median of 3 measured, <$0.0001–$0.05)"
    assert review_price_text(ReviewPrice(usd=0.0, reviews=2, low=0.0, high=0.0)) == "no API cost per review"


def _published(data_root, category=REVIEW_USAGE_CATEGORY):
    return data_root / "state" / f"review_price_table.{category}.json"


def _ledger_reads(monkeypatch):
    reads, real_read = [], usage_store.read

    def counting(*args, **kwargs):
        reads.append(1)
        return real_read(*args, **kwargs)

    monkeypatch.setattr(usage_store, "read", counting)
    return reads


def _clock(monkeypatch):
    """The price module's clock, moved by hand."""
    now = [time.time()]
    monkeypatch.setattr(rp, "time", SimpleNamespace(time=lambda: now[0]))
    return now


def _another_process():
    rp._tables.clear()  # nothing held in memory: only the publication and the ledger are left


def _reviews(row, model, waves, *, day, unpriced=()):
    """``waves`` reviews by ``row``, one a minute: a reviewer call of (wave+1) cents, then a 0.1-cent extraction."""
    records = []
    for wave in range(waves):
        for call, (name, cost) in enumerate(((model, (wave + 1) / 100), (LIGHT, 0.001))):
            cost = None if wave in unpriced and not call else cost
            records += [{**record, "attempt_id": f"{row}-{wave}-{call}", "ts": f"2026-10-{day:02d}T10:{wave:02d}:00Z"}
                        for record in _attempt(0, wave=f"{row}-wave-{wave}", row=row, model=name, cost=cost)]
    return records


def test_the_publication_holds_only_each_pairs_answer_for_common_and_quiet_rows(root, monkeypatch):  # noqa: F811
    rare = "openrouter/rare-reviewer"
    write_journal(root, [*_reviews("quiet", rare, 1, day=1), *_reviews("busy", MODEL, 45, day=17, unpriced=(30, 44))])
    ledger_rows(root)
    assert review_price(root, "busy", MODEL) is not None
    _another_process()
    reads = _ledger_reads(monkeypatch)
    busy = review_price(root, "busy", MODEL)
    assert not reads, "the publication itself answers"
    # The 20 newest priced waves (23-43 without the unpriced 30; 44 is unpriced too), each the whole seat's sum.
    assert (busy.reviews, busy.low, busy.usd, busy.high) == (20, *map(pytest.approx, (0.241, 0.346, 0.441)))
    quiet = review_price(root, "quiet", rare)
    assert (quiet.reviews, quiet.usd) == (1, pytest.approx(0.011)), "older than every busy wave, still answered"

    with usage_store.read(root) as txn:
        seats = txn.review_seat_costs(REVIEW_USAGE_CATEGORY, limit=rp._SCAN_LIMIT)
    pairs = {(seat["row_id"], model) for seat in seats for model in seat["models"].split(",")}
    assert len(seats) == 46 and len(pairs) == 4
    for row, model in pairs:  # the historical answer, read pair by pair from the selection itself
        costs = [seat["usd"] for seat in seats if seat["row_id"] == row and seat["priced"]
                 and seat["usd"] is not None and model in seat["models"].split(",")][:rp.RECENT_REVIEWS]
        assert review_price(root, row, model) == rp.ReviewPrice(
            statistics.median(costs), len(costs), min(costs), max(costs)), (row, model)
    stored = _published(root).read_text(encoding="utf-8")
    payload = json.loads(stored)
    assert set(payload) == {SCHEMA_VERSION_KEY, "category", "published_at", "prices"}
    assert sorted((row, model) for row, model, *_ in payload["prices"]) == sorted(pairs)
    assert all(len(entry) == 6 for entry in payload["prices"]) and "wave" not in stored and len(stored) < 600


def test_a_publication_serves_another_process_for_half_an_hour_from_its_computation(root, monkeypatch):  # noqa: F811
    _seed(root)
    now, reads = _clock(monkeypatch), _ledger_reads(monkeypatch)

    def both():
        return [review_price(root, "critic", MODEL, category=category)
                for category in (REVIEW_USAGE_CATEGORY, PLAN_USAGE_CATEGORY)]

    first = both()
    assert len(reads) == 2 and first[0] != first[1], "each category computes and publishes its own table"
    now[0] += 29 * 60
    _another_process()
    assert both() == first and len(reads) == 2
    now[0] += 2 * 60  # minute 31: the warm read at minute 29 renewed nothing
    assert both() == first and len(reads) == 4


def test_a_successful_empty_read_is_published_and_a_refused_one_keeps_nothing(root, monkeypatch):  # noqa: F811
    write_journal(root, _history())  # not imported yet: the store refuses a display read
    reads, empty = _ledger_reads(monkeypatch), root / "other-store"
    assert review_price(root, "critic", MODEL) is None and review_price(root, "critic", MODEL) is None
    assert len(reads) == 2 and not _published(root).exists()
    assert review_price(empty, "critic", MODEL) is None
    _another_process()
    assert review_price(empty, "critic", MODEL) is None and len(reads) == 3
    assert json.loads(_published(empty).read_text(encoding="utf-8"))["prices"] == []
    ledger_rows(root)  # the import lands, and the very next lookup has the price
    assert review_price(root, "critic", MODEL).reviews == 4


def test_a_refusal_after_expiry_reads_cost_unknown_until_a_later_lookup_succeeds(root, monkeypatch):  # noqa: F811
    _seed(root)
    now = _clock(monkeypatch)
    good = review_price(root, "critic", MODEL)
    stored = _published(root).read_bytes()
    now[0] += 31 * 60  # the held table and the published one are both expired
    real_read, refused = usage_store.read, []

    def refusing(*args, **kwargs):
        refused.append(1)
        raise usage_store.UsageLockUnavailable("the ledger is busy", reason="contention")

    monkeypatch.setattr(usage_store, "read", refusing)
    for _ in range(2):
        assert review_price_text(review_price(root, "critic", MODEL)) == "cost unknown"
    assert len(refused) == 2 and _published(root).read_bytes() == stored
    monkeypatch.setattr(usage_store, "read", real_read)
    assert review_price(root, "critic", MODEL) == good
    assert json.loads(_published(root).read_text(encoding="utf-8"))["published_at"] == now[0]


def _entry(usd=9.0, reviews=1, low=9.0, high=9.0):
    return ["critic", MODEL, usd, reviews, low, high]


@pytest.mark.parametrize("spoil", [
    lambda table: "{",
    lambda table: "[]",
    lambda table: {**table, SCHEMA_VERSION_KEY: 2},
    lambda table: {**table, "category": PLAN_USAGE_CATEGORY},
    lambda table: {key: value for key, value in table.items() if key != "prices"} | {"rows": []},
    lambda table: {**table, "prices": {}},
    lambda table: {**table, "prices": ["not a price"]},
    lambda table: {**table, "prices": [_entry(usd="9.0")]},
    lambda table: {**table, "prices": [_entry(usd=float("nan"))]},
    lambda table: {**table, "prices": [_entry(reviews=0)]},
    lambda table: {**table, "prices": [_entry(reviews=rp.RECENT_REVIEWS + 1)]},
    lambda table: {**table, "prices": [_entry(low=-1.0)]},
    lambda table: {**table, "prices": [_entry(low=9.5, high=10.0)]},
    lambda table: {**table, "prices": [_entry(low=8.0, high=8.5)]},
    lambda table: {**table, "prices": [_entry(), _entry()]},
    lambda table: {**table, "published_at": None},
    lambda table: {**table, "published_at": float("nan"), "prices": []},
    lambda table: {**table, "published_at": table["published_at"] + 60, "prices": []},
])
def test_a_broken_foreign_or_future_publication_is_replaced_from_the_ledger(root, spoil):  # noqa: F811
    _seed(root)
    good = review_price(root, "critic", MODEL)
    path = _published(root)
    spoiled = spoil(json.loads(path.read_text(encoding="utf-8")))
    path.write_text(spoiled if isinstance(spoiled, str) else json.dumps(spoiled), encoding="utf-8")
    _another_process()
    assert review_price(root, "critic", MODEL) == good
    landed = json.loads(path.read_text(encoding="utf-8"))
    assert (landed[SCHEMA_VERSION_KEY], landed["category"]) == (1, REVIEW_USAGE_CATEGORY) and landed["prices"]
    assert landed["published_at"] <= time.time()


@pytest.mark.parametrize("amount", [1e26, sys.float_info.max / 2])
def test_a_huge_amount_in_a_well_formed_publication_still_prints(root, amount):  # noqa: F811
    _seed(root)
    assert review_price(root, "critic", MODEL) is not None
    path = _published(root)
    table = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**table, "prices": [_entry(amount, 2, amount, amount)]}), encoding="utf-8")
    _another_process()
    price = review_price(root, "critic", MODEL)
    assert price.usd == amount, "no cap: a well-formed amount is read as it stands"
    assert review_price_text(price) == f"≈${amount!r} per review (median of 2 measured, ${amount!r}–${amount!r})"


def test_an_unusual_category_is_queried_as_written_and_stays_one_file_name(root, monkeypatch):  # noqa: F811
    odd = "x/../../escape\\y"  # even read as a path it would stay inside this synthetic root
    write_journal(root, _attempt(0, wave="w-odd", row="critic", model=MODEL, cost=0.5, category=odd))
    ledger_rows(root)
    reads = _ledger_reads(monkeypatch)
    price = review_price(root, "critic", MODEL, category=odd)
    _another_process()
    assert price.usd == 0.5 and review_price(root, "critic", MODEL, category=odd) == price and len(reads) == 1
    assert list(root.rglob("*review_price_table*")) == [
        root / "state" / "review_price_table.x_.._.._escape_y.json"]
    assert not list(root.rglob("*escape\\y*"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits")
def test_the_publication_is_owner_only_even_over_a_wider_file(root):  # noqa: F811
    _seed(root)
    path = _published(root)
    assert review_price(root, "critic", MODEL) is not None
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    path.write_text("{", encoding="utf-8")
    path.chmod(0o644)
    _another_process()
    assert review_price(root, "critic", MODEL) is not None
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and json.loads(path.read_text(encoding="utf-8"))["prices"]


def test_a_publication_that_cannot_land_costs_the_consumer_nothing(root):  # noqa: F811
    _seed(root)
    _published(root).mkdir(parents=True)
    assert review_price(root, "critic", MODEL).reviews == 4


def _pool_get(monkeypatch, data_root, *targets):
    """``row_costs`` of the real ``GET /api/review-pool`` payload for one marked row per ``(row id, target)``."""
    from ouroboros.gateway import settings as settings_mod

    monkeypatch.setattr(settings_mod, "DATA_DIR", data_root)
    items = [{"subagent_id": row_id, "recommended_use": "Reviews diffs.", "review_eligible": True,
              "route": {"kind": "api_model", "target_id": target}} for row_id, target in targets]
    payload = settings_mod.review_pool_payload({"OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": items})})
    assert not payload["config_error"] and [row["cost"] for row in payload["pool"]] == [
        payload["row_costs"][row_id] for row_id, _target in targets]
    return payload["row_costs"]


PAID_ROWS = (("critic", MODEL), ("mixed", MODEL), ("newcomer", MODEL))


@pytest.mark.parametrize("stored", [None, "empty", "{"])
def test_the_pool_get_prices_from_the_ledger_without_writing_the_publication(root, monkeypatch, stored):  # noqa: F811
    _seed(root)
    path = _published(root)
    if stored == "empty":  # a well-formed but long expired empty table
        stored = json.dumps({SCHEMA_VERSION_KEY: 1, "category": REVIEW_USAGE_CATEGORY, "published_at": 0.0, "prices": []})
    if stored is not None:
        path.write_text(stored, encoding="utf-8")

    def untouched():
        return not path.exists() if stored is None else path.read_bytes() == stored.encode("utf-8")

    reads = _ledger_reads(monkeypatch)
    costs = _pool_get(monkeypatch, root, *PAID_ROWS)
    assert (costs["critic"]["reviews"], round(costs["critic"]["usd_per_review"], 2)) == (4, 0.91)
    assert costs["mixed"]["reviews"] == 1 and costs["newcomer"]["basis"] == "unknown"
    assert len(reads) == 1 and untouched()
    assert _pool_get(monkeypatch, root, *PAID_ROWS) == costs and len(reads) == 1 and untouched()
    _another_process()  # a new worker, with nothing in memory, computes and publishes
    assert review_price(root, "critic", MODEL).as_cost() == costs["critic"] and len(reads) == 2
    published = path.read_bytes()
    assert json.loads(published)["prices"]
    _another_process()  # and a GET with nothing in memory reads that publication as it stands
    assert _pool_get(monkeypatch, root, *PAID_ROWS) == costs and len(reads) == 2 and path.read_bytes() == published


@pytest.mark.parametrize("shared_first", [False, True])
def test_a_passive_sample_publishes_once_at_its_own_clock_and_a_fresh_file_stands(root, monkeypatch, shared_first):  # noqa: F811
    _seed(root)
    path = _published(root)
    now, ledger_reads = _clock(monkeypatch), _ledger_reads(monkeypatch)
    shared_reads, read_shared = [], rp._read_shared

    def observe(*args):
        shared_reads.append(1)
        return read_shared(*args)

    monkeypatch.setattr(rp, "_read_shared", observe)
    costs = _pool_get(monkeypatch, root, *PAID_ROWS)
    computed = now[0]
    assert len(ledger_reads) == len(shared_reads) == 1 and not path.exists()
    now[0] += 30
    if shared_first:  # a different process published after this one computed its passive sample
        path.write_text(json.dumps({SCHEMA_VERSION_KEY: 1, "category": REVIEW_USAGE_CATEGORY,
                                    "published_at": now[0], "prices": [_entry()]}), encoding="utf-8")
        existing = path.read_bytes()
    active = review_price(root, "critic", MODEL)
    published = path.read_bytes()
    if shared_first:
        assert published == existing and active.usd == 9.0
    else:
        assert active.as_cost() == costs["critic"] and json.loads(published)["published_at"] == computed
    assert review_price(root, "critic", MODEL) == active
    assert len(ledger_reads) == 1 and len(shared_reads) == 2, "a held active hit touches neither disk nor ledger"
    _another_process()
    assert review_price(root, "critic", MODEL) == active and len(ledger_reads) == 1


def test_a_passive_read_takes_a_fresh_file_over_its_pending_sample(root, monkeypatch):  # noqa: F811
    _seed(root)
    now, reads = _clock(monkeypatch), _ledger_reads(monkeypatch)
    path = _published(root)
    costs = _pool_get(monkeypatch, root, *PAID_ROWS)
    assert len(reads) == 1 and not path.exists()
    assert _pool_get(monkeypatch, root, *PAID_ROWS) == costs and len(reads) == 1 and not path.exists()
    now[0] += 60
    path.write_text(json.dumps({SCHEMA_VERSION_KEY: 1, "category": REVIEW_USAGE_CATEGORY,
                                "published_at": now[0], "prices": [_entry()]}), encoding="utf-8")
    worker = path.read_bytes()
    taken = _pool_get(monkeypatch, root, *PAID_ROWS)
    assert taken["critic"] == rp.ReviewPrice(usd=9.0, reviews=1, low=9.0, high=9.0).as_cost()
    assert taken["mixed"]["basis"] == taken["newcomer"]["basis"] == "unknown"
    assert path.read_bytes() == worker and len(reads) == 1
    assert review_price(root, "critic", MODEL).usd == 9.0 and len(reads) == 1
    assert path.read_bytes() == worker


@pytest.mark.parametrize("publish", [False, True], ids=["passive", "active"])
@pytest.mark.parametrize("refused", [False, True], ids=["new-measurement", "refused"])
def test_a_sample_that_expires_during_the_file_read_is_never_kept(root, monkeypatch, publish, refused):  # noqa: F811
    from ouroboros import usage_store

    _seed(root)
    now, reads = _clock(monkeypatch), _ledger_reads(monkeypatch)
    costs = _pool_get(monkeypatch, root, *PAID_ROWS)
    assert len(reads) == 1 and not _published(root).exists()
    if refused:
        def refuse(*_args, **_kwargs):
            reads.append("refused")
            raise usage_store.UsageLockUnavailable("the ledger is busy", reason="contention")

        monkeypatch.setattr(usage_store, "read", refuse)
    read_shared = rp._read_shared

    def slow_read(*args):
        now[0] += 31 * 60
        return read_shared(*args)

    monkeypatch.setattr(rp, "_read_shared", slow_read)
    if publish:
        price = review_price(root, "critic", MODEL)
        assert (None if price is None else price.as_cost()) == (None if refused else costs["critic"])
    else:
        price = _pool_get(monkeypatch, root, *PAID_ROWS)["critic"]
        assert price["basis"] == "unknown" if refused else price == costs["critic"]
    assert len(reads) == 2, "the expired sample is discarded and the ledger tried again"
    path = _published(root)
    if refused or not publish:
        assert not path.exists()
    else:
        assert json.loads(path.read_text(encoding="utf-8"))["published_at"] == now[0]


def test_a_refused_ledger_is_read_once_per_pool_get_and_the_next_get_recovers(root, monkeypatch):  # noqa: F811
    write_journal(root, _history())  # not imported yet: the store refuses a display read
    reads = _ledger_reads(monkeypatch)
    for attempt in (1, 2):
        costs = _pool_get(monkeypatch, root, *PAID_ROWS)
        assert [cost["basis"] for cost in costs.values()] == ["unknown"] * 3 and len(reads) == attempt
    ledger_rows(root)  # the import lands
    reads.clear()
    assert _pool_get(monkeypatch, root, *PAID_ROWS)["critic"]["reviews"] == 4 and len(reads) == 1
    assert not _published(root).exists()


def test_a_pool_without_a_paid_api_row_never_reads_the_ledger(root, monkeypatch):  # noqa: F811
    _seed(root)
    reads = _ledger_reads(monkeypatch)
    costs = _pool_get(monkeypatch, root, ("critic", "qwen-coder (local)"), ("mixed", "claudexor::codex-models=gpt"))
    assert [cost["basis"] for cost in costs.values()] == ["local_route", "subscription_seat"]
    assert not reads and not _published(root).exists()
