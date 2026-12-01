"""EPHEMERAL (not for commit): Main card -> Turn into project -> Light has no usable connection (409
project_naming_route_unavailable) -> translated/actionable toast, card and button stay -> owner repoints Light
to the loopback stub -> explicit second press succeeds. Real server (keyless, loopback model), real SPA, Playwright
Chromium. Synthetic fixtures only; no provider credential exists in this lane."""
import json
from threading import Event

import pytest

from tests._shared import producer_evidence_dir
from tests._browser_candidate import wait_clone as wait_clone  # noqa: F401
from tests.system_e2e.harness import (
    MOCK_SLUG,
    ArtifactOracle,
    KeylessIsolatedServer,
    ScriptedStubModel,
    keyless_settings,
    message_text,
    wait_durable_result,
    wait_until,
    write_settings_file,
)

pytestmark = [pytest.mark.ui_browser]


def _turn_ids(oracle):
    rows = oracle.queue_snapshot().get("running") or []
    return [row["id"] for row in rows if (row.get("task") or {}).get("_is_direct_chat")]


def test_naming_route_refusal_toast_keeps_card_and_button_then_explicit_retry_succeeds(wait_clone, tmp_path):
    from playwright.sync_api import expect, sync_playwright

    from ouroboros.project_placement import NAMING_REFUSALS

    sentence = NAMING_REFUSALS["project_naming_route_unavailable"]
    original = "Plot the northern streams and label the reservoir."
    answer = "The reservoir is marked in the sketch."
    title = "Northern stream map"
    accept_title = Event()

    class NamingStub(ScriptedStubModel):
        def _answer(self, body, seq):
            if any(message_text(item).startswith("Name this project from the owner's request")
                   for item in body.get("messages", [])):
                return "naming", {"role": "assistant", "content": title if accept_title.is_set() else '""'}
            return super()._answer(body, seq)

    evidence = producer_evidence_dir(tmp_path / "evidence", "naming-route-journey",
                                     env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    facts = {"sentence": sentence, "original": original, "title": title, "browser": "playwright chromium (pinned)",
             "boundary": "keyless candidate server, loopback stub model, no provider credential, no network egress",
             "light_before": "anthropic::fictional-light (no ANTHROPIC key exists in this lane)", "steps": []}
    with NamingStub([{"tool": "read_file", "arguments": {"root": "system_repo", "path": "VERSION"}}],
                    final_answer=answer) as stub:
        root = tmp_path / "instance" / "data"
        root.mkdir(parents=True)
        settings = root / "settings.json"
        write_settings_file(settings, keyless_settings(stub, OUROBOROS_MAX_WORKERS=1,
                                                       OUROBOROS_MODEL_LIGHT="anthropic::fictional-light",
                                                       OUROBOROS_MODEL_SAFETY=MOCK_SLUG))  # Safety pinned: a Light edit stays an ordinary write
        server = KeylessIsolatedServer(wait_clone, root, settings)
        oracle = ArtifactOracle(root)
        server.start(ready_timeout=180)
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                errors = []
                try:
                    page = browser.new_page(viewport={"width": 1100, "height": 750}, reduced_motion="reduce")
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    page.goto(server.base_url, wait_until="domcontentloaded")
                    page.locator("#chat-input").fill(original)
                    page.locator("#chat-send").click()
                    expect(page.locator(".chat-bubble", has_text=answer).first).to_be_visible(timeout=70_000)
                    card = page.locator('#chat-messages .chat-live-card[data-task-id]').last
                    tid = card.get_attribute("data-task-id")
                    result = wait_durable_result(oracle, tid, timeout=45)
                    assert result["status"] == "completed" and result.get("origin_message_ref")
                    assert wait_until(lambda: tid not in _turn_ids(oracle), 30)
                    facts["task_id"] = tid
                    facts["steps"].append("Main turn finished; Light has no connection so no naming model call exists yet")
                    assert stub.kinds().count("naming") == 0, stub.kinds()
                    page.reload(wait_until="domcontentloaded")
                    card = page.locator(f'#chat-messages .chat-live-card[data-task-id="{tid}"]')
                    button = card.locator("[data-turn-into-project]")
                    expect(button).to_be_visible(timeout=30_000)
                    expect(button).to_have_text("Turn into project")
                    page.screenshot(path=str(evidence / "1-before.png"), full_page=True, animations="disabled")

                    # --- the owner's first press: Light's own connection refuses before anything is sent
                    with page.expect_response(lambda r: r.url.endswith("/api/projects/from-task")) as refused:
                        button.click()
                    assert refused.value.status == 409
                    body = refused.value.json()
                    facts["refusal_body"] = body
                    assert body["reason_code"] == "project_naming_route_unavailable", body
                    assert body["error"] == sentence, body
                    toast = page.get_by_text(sentence, exact=True)
                    expect(toast).to_be_visible()
                    facts["toast_text"] = toast.first.inner_text()
                    expect(page.get_by_text("Project conversion not confirmed")).to_have_count(0)
                    # the card is the same node, its existing button is back and enabled, nothing was created
                    assert page.locator(f'#chat-messages .chat-live-card[data-task-id="{tid}"]').count() == 1
                    expect(button).to_be_enabled()
                    expect(button).to_have_text("Turn into project")
                    assert not page.request.get(f"{server.base_url}/api/projects").json()["projects"]
                    assert stub.kinds().count("naming") == 0, "route refusal sent nothing to any model"
                    facts["steps"].append("409 project_naming_route_unavailable; toast shown; card+button stayed; "
                                          "no project; no model call")
                    page.screenshot(path=str(evidence / "2-refused.png"), full_page=True, animations="disabled")

                    # --- the owner fixes Light (points it at the loopback stub), then presses the same button again
                    accept_title.set()
                    fix = page.request.post(f"{server.base_url}/api/settings", data={"OUROBOROS_MODEL_LIGHT": MOCK_SLUG})
                    facts["settings_post"] = {"status": fix.status}
                    assert fix.status == 200, fix.text()
                    page.get_by_role("button", name="Dismiss notice").click()
                    with page.expect_response(lambda r: r.url.endswith("/api/projects/from-task")) as created:
                        button.click()
                    assert created.value.status == 200, created.value.text()
                    project = created.value.json()["project"]
                    facts["project"] = {k: project.get(k) for k in ("id", "name", "chat_id")}
                    assert project["name"] == title
                    assert stub.kinds().count("naming") == 1, stub.kinds()
                    expect(card.locator(".chat-live-project-name")).to_have_text(title)
                    projects = page.request.get(f"{server.base_url}/api/projects").json()["projects"]
                    assert len(projects) == 1
                    for cid in (1, project["chat_id"]):
                        rows = page.request.get(f"{server.base_url}/api/chat/history?chat_id={cid}").json()["messages"]
                        assert sum(r.get("role") == "user" and r.get("text") == original for r in rows) == 1
                    sent = [data for kind, data in stub.calls if kind == "naming"]
                    assert original in message_text(sent[-1]["messages"][-1])
                    facts["steps"].append("explicit retry: 200, project named by the loopback stub from the whole request; one room")
                    page.screenshot(path=str(evidence / "3-after.png"), full_page=True, animations="disabled")
                    page.reload(wait_until="domcontentloaded")
                    expect(card.locator(".chat-live-project-name")).to_have_text(title)
                    assert stub.kinds().count("naming") == 1
                    page.screenshot(path=str(evidence / "4-after-reload.png"), full_page=True, animations="disabled")
                    assert not errors, errors
                    facts["passed"] = True
                except Exception:
                    page.screenshot(path=str(evidence / "failure.png"), full_page=True, animations="disabled")
                    raise
                finally:
                    facts["page_errors"] = errors
                    facts["model_calls"] = stub.kinds()
                    browser.close()
        finally:
            server.stop()
            (evidence / "facts.json").write_text(json.dumps(facts, indent=2, default=str), encoding="utf-8")
    assert server.proc.poll() is not None
