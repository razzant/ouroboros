"""The real chat page of a served candidate, opened for a browser test, and where its evidence goes.

A shared fixture module, never a test (docs/development/02-naming-and-boundaries.md).
"""
from __future__ import annotations

import os
import pathlib

CONTROL = "#page-chat .chat-effort-range"  # the composer's effort capsule


def _evidence_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    target = pathlib.Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", str(tmp_path)))
    target.mkdir(parents=True, exist_ok=True)
    return target


def _open_chat(page, url: str, *, width: int, height: int = 900, theme: str = "dark") -> None:
    page.add_init_script(f"try {{ localStorage.setItem('ouroboros.theme', '{theme}'); }} catch (e) {{}}")
    page.set_viewport_size({"width": width, "height": height})
    page.goto(url, wait_until="domcontentloaded", timeout=30_000)
    page.wait_for_selector("#chat-input", timeout=30_000)
    # The control paints the one global value once /api/state answered.
    page.wait_for_function(f"() => document.querySelector('{CONTROL}')?.dataset.known === 'true'", timeout=30_000)
