"""The review pool's owner-facing facts in a real browser, at phone and desktop widths (IMPL_SPEC §5).

A ledger record made by the real builder, carrying the facts the strictness-keyed composer
records, reaches the task card through the real projection; the card's Reviews detail says
them in words. Settings › Agents says, on an agent's page, what the Reviewer mark means under the
SAVED strictness: the saved choice repaints the line the next time the page is shown. Every fact
asserted is visible text, nothing depends on hover, and neither width scrolls sideways.
"""
from __future__ import annotations

import os
import pathlib
import re
from types import SimpleNamespace

import pytest

from ouroboros import review_ledger as rl
from ouroboros.agent_task_pipeline import _store_task_result
from ouroboros.post_task_synthesis import _record_task_facts
from tests.settings_browser_helpers import open_settings
from tests.test_review_record_card_projection import _answer, _pool_record
from tests.test_ui_smoke_playwright import _browser_missing, _open_review_checkpoint
from tests.ui_chat_viewport_smoke import wait_drawer_closed

pytest_plugins = ("tests.test_ui_smoke_playwright",)
pytestmark = [pytest.mark.ui_browser]

WIDTHS = {"phone": {"width": 390, "height": 844}, "desktop": {"width": 1280, "height": 900}}
TASK_ID = "pool-card"
CARD_LINES = (
    "Panel: chosen by Ouroboros · 2 of 3 ticked reviewers · 1 adviser, not counted",
    "Why these reviewers: two engines are enough for a docs fix",
    "Not reached: critic (engine refused token ***REDACTED***)",
    "Wave total: $0.42 for the priced seats · 1 seat on a subscription · 1 seat cost unknown",
)
TICK = {
    "advisory": "Counts when chosen: for each check Ouroboros asks one, several or all reviewers"
                " and writes why; it never skips a check that is owed.",
}
NO_SIDEWAYS = "el => el.scrollWidth <= el.clientWidth + 1"


def _seed_card(fixture, record: rl.ReviewLedgerRecord) -> None:
    """While the server is stopped: the record in the ledger, then the task's real terminal write and
    host task-facts row in Main, both projecting that record (the producers a finished task runs)."""
    root = fixture["data_dir"]
    fixture["stop_server"]()
    rl.write_record(root, record)
    env, task = SimpleNamespace(drive_root=root, repo_dir=root), {"id": record.task_id, "type": "task", "chat_id": 1}
    _store_task_result(env, task, "done", {"rounds": 1, "cost": 0}, {"tool_calls": []})
    _record_task_facts(env, task, {"rounds": 1}, {"tool_calls": []}, root / "logs")
    fixture["start_server"]()


def _open_record_facts(page, url, task_id):
    page.goto(url, wait_until="domcontentloaded", timeout=30_000)
    card = page.locator(f'.chat-live-card[data-task-id="{task_id}"]')
    card.wait_for(state="attached", timeout=30_000)
    _open_review_checkpoint(card)
    detail = card.locator("[data-review-attempt-detail]").first
    detail.wait_for(state="visible", timeout=10_000)
    return card, detail


def _go(page, place: str) -> None:
    """Open a place the way an owner does: from the drawer on a phone, from the column on a desktop."""
    phone = page.viewport_size["width"] < 720
    if phone:
        page.locator("[data-mobile-nav-toggle]:visible").first.click()
        page.wait_for_function("() => document.body.classList.contains('nav-drawer-open')", timeout=10_000)
    page.click(f'[data-nav-page="{place}"]')
    if phone:  # choosing a place closes the drawer; nothing is read until the room has settled back over it
        wait_drawer_closed(page, timeout=10_000)


def _reviewer_caption(page, url: str | None = None):
    """The Reviewer row of an agent's page (a new agent's: it needs no roster), where the mark's meaning is said."""
    if url:
        page.goto(url, wait_until="domcontentloaded", timeout=30_000)
        _go(page, "settings")
    level = open_settings(page, "agents/new", timeout=30_000)
    caption = level.locator('.agent-use:has([data-subagent-field="review_eligible"]) .ui-row-meta')
    caption.wait_for(state="visible", timeout=30_000)
    return caption


def _assert_contained(page, element, width: int) -> None:
    assert element.evaluate(NO_SIDEWAYS), "the element scrolls sideways"
    assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1"), "the page scrolls sideways"
    box = element.bounding_box()
    assert box and box["x"] >= 0 and box["x"] + box["width"] <= width + 1, box


def test_review_pool_card_and_reviewer_caption_at_phone_and_desktop_widths(direct_server_with_data, tmp_path):
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    url = direct_server_with_data["url"]
    evidence = pathlib.Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR") or tmp_path / "evidence")
    evidence.mkdir(parents=True, exist_ok=True)
    _seed_card(direct_server_with_data, _pool_record(TASK_ID))
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            try:
                for name, viewport in WIDTHS.items():
                    page = browser.new_page(viewport=viewport)
                    card, detail = _open_record_facts(page, url, TASK_ID)
                    # Record facts is a definition list: each visible label/value pair still
                    # reconstructs the exact sentence the old plain-text detail printed.
                    shown = detail.locator('dl').evaluate("""dl => [...dl.querySelectorAll('dd')].map(dd => {
                        const label = dd.previousElementSibling;
                        return (label?.tagName === 'DT' ? label.textContent + ': ' : '') + dd.textContent;
                    })""")
                    for line in CARD_LINES:
                        assert line in shown, (name, line, shown)
                    assert any(line.startswith("Reviewer critic: adviser, not counted · cost unknown") for line in shown)
                    _assert_contained(page, detail, viewport["width"])
                    # Record facts keeps its values readable at every width: a long label never squeezes the value
                    # column below the label column (a phone once read the record id two characters a line).
                    columns = detail.locator('dl').evaluate("""dl => { const dt = dl.querySelector('dt');
                        const dd = dt?.nextElementSibling; return dt && dd ? [dt.getBoundingClientRect().width,
                        dd.getBoundingClientRect().width] : null; }""")
                    assert columns and columns[1] >= columns[0], (name, columns)
                    detail.scroll_into_view_if_needed()
                    card.screenshot(path=str(evidence / f"review-pool-card-{name}.png"))
                    page.close()

                # Desktop: the caption of the saved Access (outside Cyber Pro).
                page = browser.new_page(viewport=WIDTHS["desktop"])
                caption = _reviewer_caption(page, url)
                assert caption.inner_text() == TICK["advisory"]
                _assert_contained(page, caption, WIDTHS["desktop"]["width"])
                caption.scroll_into_view_if_needed()
                page.screenshot(path=str(evidence / "reviewer-caption-desktop.png"))
                page.close()

                # Phone: a fresh page reads the same caption and the line wraps inside the row.
                page = browser.new_page(viewport=WIDTHS["phone"])
                caption = _reviewer_caption(page, url)
                assert caption.inner_text() == TICK["advisory"]
                assert "each of them reviews every change" not in page.locator("#page-settings").inner_text()
                _assert_contained(page, caption, WIDTHS["phone"]["width"])
                caption.scroll_into_view_if_needed()
                page.screenshot(path=str(evidence / "reviewer-caption-phone.png"))
                page.close()
            finally:
                browser.close()
    except PlaywrightError as exc:
        if _browser_missing(exc):
            pytest.skip(str(exc))
        raise


def test_continued_review_card_shows_partial_wave_total(direct_server_with_data, tmp_path, record_property):
    """The owner sees both the known subtotal and the remaining cost gap for one continued seat."""
    api = pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    engine = os.environ.get("OUROBOROS_UI_BROWSER_ENGINE", "chromium")
    record = rl.build_commit_gate_record({
        "task_id": "continued-review", "root_task_id": "continued-review",
        "review_wave_id": "continued-wave", "goal": "Review an example change", "enforcement": "advisory",
        "structured": {"rows": [{"slot_id": "astra", "model": "codex=astra", "route": "agent_session",
                                  "parts": ["change", "coupling"], "retrieves": True}]},
        "triad_raw": [{"slot_id": "astra", "status": "responded", "operation_id": "successor", "cost_usd": 0.42,
                       "answers": {part: _answer(part, "PASS") for part in ("change", "coupling")}}],
        "slot_executions": {"astra": {"effective": {"route": "agent_session:codex", "model": "codex=astra",
                                                    "physical_dispatch_observed": True}}},
    })
    record.panel.update(strictness="advisory", pool=["astra"])
    (seat,) = record.rows  # No other priced seat can make the old subtotal path pass.
    seat["prior_operations"] = [{"operation_id": "predecessor", "status": "error", "operation_state": "settled",
                                 "cost_kind": "unknown", "cost_usd": None, "usd": None}]
    record.cost = rl.record_cost(record.rows)
    _seed_card(direct_server_with_data, record)

    evidence = pathlib.Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR") or tmp_path / "evidence")
    evidence.mkdir(parents=True, exist_ok=True)
    with api.sync_playwright() as pw:
        try:
            browser = getattr(pw, engine).launch(headless=True)
        except api.Error as exc:
            if _browser_missing(exc):
                pytest.skip(f"{engine}: {exc}")
            raise
        try:
            record_property("browser_engine", browser.browser_type.name)
            for name, theme in (("phone", "dark"), ("desktop", "light")):
                viewport = WIDTHS[name]
                page = browser.new_page(viewport=viewport, color_scheme=theme)
                _, detail = _open_record_facts(page, direct_server_with_data["url"], record.task_id)
                api.expect(page.locator("html")).to_have_attribute("data-theme", theme)
                total = detail.locator('dt:text-is("Wave total") + dd')
                api.expect(total).to_have_text("$0.42 in known charges · 1 seat cost unknown")
                api.expect(detail.locator('dt:text-is("Reviewer astra") + dd')).to_contain_text("counted · $0.42 ·")
                detail.scroll_into_view_if_needed()
                _show_review_cost_for_frame(total)
                api.expect(total).to_be_in_viewport(ratio=1)
                for element in (page.locator("#chat-messages"), detail, total):
                    _assert_contained(page, element, viewport["width"])
                page.screenshot(path=str(evidence / f'review-wave-partial-{name}-{theme}-{viewport["width"]}.png'), scale="css")
                page.close()
        finally:
            browser.close()


def _mixed_codex_record():
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_records import ReviewActorRecord, ReviewSlot
    from ouroboros.review_session_usage import session_usage_chain
    from ouroboros.reviewer_slot_config import reviewer_slot_execution_rows
    from tests.test_review_cost_knowledge import _through_actor
    from tests.test_review_ledger import _facts

    observed = {"harness_id": "codex", "model": "gpt-6.3-astra"}
    admission = {"client": "review", "harnessId": "codex", "profileId": "profile", "payerId": "payer"}
    # Codex supplies an unpriced zero placeholder for the included seat, not a $0 bill.
    attempts = (
        ("included", None, True, {"usageCost": {"cashKnowledge": "unknown", "cashUsd": 0}}),
        ("credits", 0.37, False, {"usageCost": {"cashKnowledge": "exact", "cashUsd": 0.37},
                                  "creditAdmissions": [admission]}),
    )
    slots, actors, plans, results = {}, [], [], []
    for seat_id, spend, estimated, attempt in attempts:
        slot = ReviewSlot(seat_id, "codex=gpt-6.3-astra", route=ReviewRouteKind.AGENT_SESSION)
        usage = session_usage_chain(
            f"run-{seat_id}", requested_route=slot.model, observed_attempt=observed,
            summary={"state": "succeeded", "spendUsd": spend, "spendEstimated": estimated},
            attempt_execution=[{"attemptId": "a01", **attempt}], previous=[], ledger_recorded=True,
        )
        slots[seat_id] = slot
        actors.append(ReviewActorRecord(seat_id, slot.model, "ok", usage=usage, operation_state="settled"))
        plans.append({"slot_id": seat_id, "model": slot.model, "route": slot.route.value, "parts": ["change"]})
        results.append({**_through_actor("responded", "settled", usage), "slot_id": seat_id})
    return rl.build_commit_gate_record(_facts(
        results, rows=plans, task_id="mixed-codex-review", goal="Review an example change",
        slot_executions=reviewer_slot_execution_rows("commit_gate", actors, slots),
        panel={"strictness": "advisory", "pool": list(slots)},
    ))


def _show_review_cost_for_frame(element):
    # Record facts has its own scroll box and a translucent edge. Keep the
    # first line below that edge without changing any card markup or styles.
    element.evaluate("""el => {
        const box = el.closest('[data-review-attempt-detail]');
        const inset = parseFloat(getComputedStyle(box).getPropertyValue('--edge-length'));
        box.scrollTop += el.getBoundingClientRect().top - box.getBoundingClientRect().top - inset;
    }""")


def test_mixed_codex_review_card_distinguishes_included_from_credits(direct_server_with_data, tmp_path, record_property):
    """Same Codex route: one included seat and one exact charge, with no unknown remainder."""
    api = pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    engine = os.environ.get("OUROBOROS_UI_BROWSER_ENGINE", "chromium")
    record = _mixed_codex_record()
    _seed_card(direct_server_with_data, record)

    evidence = pathlib.Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR") or tmp_path / "evidence")
    evidence.mkdir(parents=True, exist_ok=True)
    with api.sync_playwright() as pw:
        try:
            browser = getattr(pw, engine).launch(headless=True)
        except api.Error as exc:
            if _browser_missing(exc):
                pytest.skip(f"{engine}: {exc}")
            raise
        try:
            record_property("browser_engine", browser.browser_type.name)
            for name, theme in (("phone", "dark"), ("desktop", "light")):
                viewport = WIDTHS[name]
                page = browser.new_page(viewport=viewport, color_scheme=theme)
                _, detail = _open_record_facts(page, direct_server_with_data["url"], record.task_id)
                api.expect(page.locator("html")).to_have_attribute("data-theme", theme)
                total = detail.locator('dt:text-is("Wave total") + dd')
                included = detail.locator('dt:text-is("Reviewer included") + dd')
                credits = detail.locator('dt:text-is("Reviewer credits") + dd')
                api.expect(total).to_have_text("$0.37 · 1 seat on a subscription")
                api.expect(included).to_have_text(re.compile(r"^counted · subscription ·"))
                api.expect(credits).to_have_text(re.compile(r"^counted · \$0\.37 ·"))
                for reviewer in (included, credits):
                    api.expect(reviewer).to_contain_text(" · provider=claudexor · model=gpt-6.3-astra · ")
                for element in (page.locator("#chat-messages"), detail, total, included, credits):
                    _assert_contained(page, element, viewport["width"])

                frame = f'review-codex-mixed-{engine}-{name}-{theme}-{viewport["width"]}'
                detail.scroll_into_view_if_needed()
                _show_review_cost_for_frame(total)
                api.expect(total).to_be_in_viewport(ratio=1)
                page.screenshot(path=str(evidence / f"{frame}-total.png"), scale="css")

                _show_review_cost_for_frame(included)
                api.expect(included).to_be_in_viewport(ratio=1)
                api.expect(credits).to_be_in_viewport(ratio=1)
                page.screenshot(path=str(evidence / f"{frame}-seats.png"), scale="css")
                page.close()
        finally:
            browser.close()
