"""The update pill and Updates panel name a checkout's own content, not its commit count (#1718).

The real SPA from the real candidate server, light and dark, wide and narrow; only the
status reply is synthetic, one per content state the server reports, of the channel the
server's own settings hold.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

pytest_plugins = ("tests.test_ui_smoke_playwright",)

_BASE = {
    "managed": True, "check_ok": True, "available": True, "warnings": [], "update_tx": {"active": False},
    "official_repo_url": "https://github.com/razzant/ouroboros", "target_ref": "managed/ouroboros",
    "update_channel": "development", "current_version": "7.6.0", "latest_version": "7.6.1",
    "current_sha": "a" * 40, "current_short_sha": "aaaaaaaa", "latest_sha": "b" * 40,
    "latest_short_sha": "bbbbbbbb", "latest_message": "Official release", "behind": 1, "ahead": 45,
    "dirty": False, "dirty_count": 0,
}
STATES = {
    "absent": ({"local_changes": "absent", "local_changes_base": "c" * 40, "safe_to_apply": True}, "none", ""),
    "present": ({"ahead": 2, "local_changes": "present", "local_changes_base": "d" * 40, "safe_to_apply": False},
                "present since dddddddd", "This checkout changed since its last shared commit"),
    "unknown": ({"local_changes": "unknown", "local_changes_base": "", "local_changes_reason": "several_bases",
                 "safe_to_apply": False}, "unknown", "Could not compare this checkout"),
    "dirty": ({"ahead": 0, "local_changes": "absent", "local_changes_base": "a" * 40, "dirty": True,
               "dirty_count": 3, "safe_to_apply": False}, "none", "Git stashes uncommitted changes"),
}


def _seed_channel(data_dir):
    # The server's own settings hold the channel the status reports, as one server's two reads agree (#5210). A status
    # of another channel reads to the Updates page as a choice saved elsewhere: it drops the record's facts, reads the
    # status again and keeps the settings' choice marked.
    path = data_dir / "settings.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")),
                                "OUROBOROS_UPDATE_CHANNEL": _BASE["update_channel"]}), encoding="utf-8")


@pytest.mark.ui_browser
@pytest.mark.parametrize("direct_server_with_data, engine", [(_seed_channel, "chromium"), (_seed_channel, "webkit")],
                         indirect=["direct_server_with_data"], ids=["chromium", "webkit"])
def test_update_pill_and_panel_name_local_content_not_commit_counts(direct_server_with_data, engine):
    from playwright.sync_api import expect, sync_playwright

    server = direct_server_with_data
    evidence = Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", str(server["data_dir"].parent)))
    evidence.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            for theme, width in (("dark", 1280), ("light", 1280), ("light", 390)):
                for name, (fields, local_chip, hint) in STATES.items():
                    status = {**_BASE, **fields}
                    page = browser.new_page(viewport={"width": width, "height": 900}, has_touch=width < 980)
                    errors = []
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    page.add_init_script(f"localStorage.setItem('ouroboros.theme', '{theme}')")
                    page.route("**/api/update/status*", lambda route: route.fulfill(json=status))
                    page.goto(server["url"], wait_until="domcontentloaded")
                    pill = page.locator("#update-pill")
                    page.wait_for_function("() => document.getElementById('update-pill')?.hidden === false",
                                           timeout=30_000)
                    assert pill.text_content() == "Update"  # the word alone; the identity is its title (owner Q6=A, 21.11)
                    assert pill.get_attribute("title") == "Update 7.6.0 → 7.6.1"
                    assert ("has-local" in (pill.get_attribute("class") or "").split()) == (name != "absent")
                    if width < 980:
                        page.evaluate("document.getElementById('update-pill').click()")
                    else:
                        pill.click()
                    summary = page.locator("#updates-summary")
                    # Nothing is read off the panel before both its reads are in (#5210): the settings' choice is
                    # marked, and the headline, its channel and the Details then hold that channel's record.
                    chosen = page.locator('[data-updates-settings] [data-setting-value][aria-pressed="true"]')
                    expect(chosen).to_have_attribute("data-setting-value", status["update_channel"], timeout=30_000)
                    expect(summary).to_contain_text("Update available", timeout=30_000)
                    expect(page.locator("#updates-meta")).to_contain_text(f"{status['update_channel']} channel")
                    expect(page.locator("#updates-facts-more")).to_be_visible()
                    # The record's facts are the card's Details (label, value); the headline keeps one mark.
                    chips = page.evaluate("() => Object.fromEntries([...document.querySelectorAll('#updates-facts dt')]"
                                          ".map((dt) => [dt.textContent, dt.nextElementSibling.textContent]))")
                    commits = "1 incoming" if fields.get("ahead") == 0 else f"1 incoming / {status['ahead']} local"
                    assert chips.get("Target") == status["target_ref"], chips
                    assert chips.get("Commits") == commits and chips.get("Local changes") == local_chip, chips
                    assert (chips.get("Uncommitted") == "3 file(s)") == (name == "dirty")
                    dot = page.locator(".updates-mark").get_attribute("data-hue")
                    hint_node = page.locator("#updates-hint")
                    if hint:
                        expect(hint_node).to_contain_text(hint)
                        assert dot == "owner", (name, dot)  # amber: the owner's move before an unsafe update
                    else:
                        assert hint_node.is_hidden() and dot == "ok", (name, dot)
                    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
                    page.locator("#updates-status-card").screenshot(
                        path=str(evidence / f"updates-{name}-{theme}-{width}-{engine}.png"))
                    if width >= 980:
                        page.locator("#update-pill").screenshot(
                            path=str(evidence / f"update-pill-{name}-{theme}-{engine}.png"))
                    if name == "dirty" and width >= 980:
                        # The apply confirmation names uncommitted files, the panel's own word; nothing applies.
                        page.route("**/api/update/preflight*", lambda route: route.fulfill(json={"merge_plan": {
                            "available": True, "kind": "clean", "base_sha": "a" * 40, "target_sha": "b" * 40,
                            "local_dirty_count": 3}}))
                        page.route("**/api/update/apply*", lambda route: errors.append("apply was sent"))
                        page.locator("#btn-update-primary").click()
                        dialog = page.locator(".confirm-dialog")
                        expect(dialog).to_contain_text("Git stashes 3 uncommitted file(s). Restoring them after restart may cause conflicts.", timeout=30_000)
                        dialog.screenshot(path=str(evidence / f"updates-confirm-{name}-{theme}-{engine}.png"))
                        dialog.locator("[data-confirm-cancel]").last.click()
                        expect(dialog).to_have_count(0)
                    assert errors == [], errors
                    page.close()
        finally:
            browser.close()
