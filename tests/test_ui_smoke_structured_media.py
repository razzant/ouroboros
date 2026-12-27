"""Browser smoke test for structured media, files, links, and copy controls.

Lives in its own module (not test_ui_smoke_playwright.py) so the giant smoke
module remains byte-identical to its size-ratchet baseline. Reuses its server fixture.
"""

from __future__ import annotations

import base64
import os
import traceback
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401 - pytest fixture import


@pytest.mark.ui_browser
def test_ui_smoke_structured_media_files_links_and_copy(direct_server_with_data):  # noqa: F811
    from tests.ui_media_delivery_smoke import run_media_delivery_smoke

    run_media_delivery_smoke(direct_server_with_data)


@pytest.mark.ui_browser
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_attachment_coverage_stays_with_the_answer_live_and_after_reload(direct_server_with_data, engine):  # noqa: F811
    """Use real chat assets and history, a synthetic settled response, and a fresh browser context each time."""
    from ouroboros.chat_uploads import store_upload
    from ouroboros.dialogue_store import append
    from supervisor.message_ingress import _chat_record
    from tests.ui_chat_viewport_smoke import _CAPTURE_TEST_SOCKET, _TEST_SOCKET_OPEN, _emit_ws_frame

    sync_api = pytest.importorskip("playwright.sync_api")
    origin, data = direct_server_with_data["url"], direct_server_with_data["data_dir"]
    receipt = [
        {"n": 1, "name": "Night crossing–the flash behind the glass.mp4", "kind": "video", "access": "sample",
         "by": "mock-model", "part": {"pieces": [{"frames": 1, "times_sec": [4.416667]},
                                                  {"from_sec": 4, "to_sec": 4.25, "sound": True}]}},
        {"n": 2, "name": "Director’s voice.wav", "kind": "audio", "access": "original", "by": "mock-model"},
        {"n": 3, "name": "Continuity notes.pdf", "kind": "pdf", "access": "read", "by": "vision-test", "other": True,
         "part": {"pages": "3,5-6", "of": 20}},
        {"n": 4, "name": "Alternate camera angle.mp4", "kind": "video", "access": "unknown"},
        {"n": 5, "name": "Archived test tone.wav", "kind": "audio", "access": "unknown",
         "why": "earlier_delivery", "by": "earlier-model"},
    ]
    wav = base64.b64decode("UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=")
    fixtures = [b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom", wav, b"%PDF-1.4\n%%EOF\n", b"alternate", wav]
    refs = [store_upload(content, row["name"], data_dir=data)[1] for row, content in zip(receipt, fixtures)]
    root, incoming = _chat_record("in", 1, 7, "What happens just as the tone plays? Check the continuity notes too.",
                                  drive_root=data, message_meta={"attachments": refs})
    append(root, "chat", incoming)
    evidence = Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", str(data.parent)))
    evidence.mkdir(parents=True, exist_ok=True)
    reply = "The flash starts at 4.416667 seconds. The notes identify the window in that shot."
    with sync_api.sync_playwright() as pw:
        try:
            browser = getattr(pw, engine).launch(headless=True)
        except sync_api.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip(str(exc))
            raise
        try:
            for device, width, height in (("desktop", 1149, 813), ("phone", 390, 844)):
                for theme in ("light", "dark"):
                    prefix = f"coverage-{engine}-{device}-{theme}"
                    context = browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=1,
                                                  color_scheme=theme, has_touch=device == "phone")
                    try:
                        # A network-free fixture: use the same local server for every asset, never visit an external URL.
                        context.route("**/*", lambda route: route.continue_() if urlsplit(route.request.url).netloc ==
                                      urlsplit(origin).netloc else route.abort())
                        p = context.new_page()
                        p.set_default_timeout(10_000)
                        p.add_init_script(script=f"({_CAPTURE_TEST_SOCKET})()")
                        p.goto(origin, wait_until="domcontentloaded", timeout=30_000)
                        p.wait_for_function(_TEST_SOCKET_OPEN, timeout=20_000)
                        p.locator(f'html[data-theme="{theme}"]').wait_for()
                        p.get_by_text("What happens just as the tone plays?", exact=False).first.wait_for(state="attached")
                        root, record = _chat_record("out", 1, 0, reply, drive_root=data,
                                                    message_meta={"attachment_access": receipt, "row_client_message_id": prefix})
                        append(root, "chat", record)
                        _emit_ws_frame(p, {"type": "chat", "role": "assistant", "chat_id": 1, "content": reply,
                                           "ts": record["ts"], "row_client_message_id": prefix,
                                           "attachment_access": record["attachment_access"]})
                        check = p.locator(f'#chat-messages .chat-bubble.assistant[data-client-message-id="{prefix}"]',
                                          has_text=reply)
                        for phase in ("live", "reopened"):
                            if phase == "reopened":
                                p.reload(wait_until="domcontentloaded")
                            note = check.locator(".msg-attachment-access")
                            gaps = note.locator(".msg-attachment-gaps > div")
                            gaps.first.wait_for(state="visible", timeout=10_000)
                            names = gaps.all_inner_texts()
                            assert len(names) == 4, names
                            assert "frame at 0:04.42; sound only, 0:04–0:04.25" in names[0], names
                            assert "pages 3, 5–6 of 20" in names[1] and "vision-test" in names[1]
                            assert "delivery not confirmed. Ask what the model could access" in names[2]
                            assert names[3].endswith("earlier by earlier-model; delivery for this reply is unconfirmed"), names
                            details = note.locator("details")
                            summary = details.locator("summary")
                            contents = details.locator(":scope > div")
                            assert summary.inner_text() == "Files received in full (1)"
                            assert details.get_attribute("open") is None
                            floor = note.evaluate("el => parseFloat(getComputedStyle(el).getPropertyValue('--touch-target-min'))")
                            if phase == "live":  # before any screenshot: Chromium's can reset the touch emulation
                                assert floor == (44 if device == "phone" else 36), floor
                            assert note.evaluate("""(el, floor) => {
                                const boxes = [...el.querySelectorAll('.msg-attachment-gaps > div')].map(n => n.getBoundingClientRect());
                                const door = el.querySelector('summary').getBoundingClientRect();
                                return boxes.slice(1).every((box, at) => box.top > boxes[at].bottom)
                                    && door.height >= floor && door.width < el.getBoundingClientRect().width;
                            }""", floor), "the lines stand apart; the disclosure takes a finger and its focus hugs its words"
                            if device == "phone":
                                summary.tap()
                            else:
                                summary.press("Enter")
                            assert details.get_attribute("open") is not None
                            assert "Director’s voice.wav: original received by mock-model" == contents.inner_text()
                            note.scroll_into_view_if_needed()
                            assert note.evaluate("el => el.scrollWidth <= el.clientWidth + 1"), names
                            assert "/private/" not in note.inner_text()
                            p.screenshot(path=str(evidence / f"{prefix}-{phase}.png"), animations="disabled", scale="css")
                    except Exception:
                        (evidence / f"{prefix}-error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                        raise
                    finally:
                        context.close()
        finally:
            browser.close()
