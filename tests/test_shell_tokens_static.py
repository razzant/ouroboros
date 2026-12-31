"""The shell's stacking order is a token scale in ui.css and the shell's hover rules live under
`@media (hover: hover)` (docs/DESIGN.md "Shell", plan P9): a sticky hover tint on a phone after a tap was the
live card's defect, and twenty magic z-index numbers were the shell's."""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
Z_TOKENS = ("--z-page-header", "--z-sidebar", "--z-room", "--z-resize-handle", "--z-project-scrim", "--z-project-panel",
            "--z-project-layer", "--z-place-scrim", "--z-place", "--z-drawer-scrim", "--z-popover")
SHELL_RULES = {
    "web/style.css": ("#primary-sidebar {", ".resize-handle {", ".chat-page-header {",
                      'html[data-layout="stack"] .nav-drawer-backdrop {', 'html[data-layout="stack"] #primary-sidebar {',
                      'html[data-layout="stack"] #content {',
                      ".project-panel {", ".project-panel-backdrop {", 'html[data-layout="stack"] .project-panel {',
                      ".place-scrim {", ".place-window {"),
    "web/ui.css": (".ui-popup {",),
}
def _read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _rule_bodies(css: str, selector: str) -> list[str]:
    """Every rule whose whole selector is `selector`. A longer selector that merely ends in the same words (a
    right-to-left or window-chrome variant that sets something else) is another rule and is not read."""
    head = selector.removesuffix("{").rstrip()
    return [match.group(1) for match in re.finditer(rf"(?m)^{re.escape(head)}\s*\{{([^}}]*)\}}", css)]


def test_shell_rules_read_the_z_tokens_and_the_scale_stays_ordered():
    ui = _read("web/ui.css")
    values = {name: int(re.search(rf"{re.escape(name)}: (\d+);", ui).group(1)) for name in Z_TOKENS}
    assert list(values.values()) == sorted(values.values()), values
    assert values["--z-project-scrim"] < values["--z-project-panel"]
    # On a phone the drawer lies under the room it pushes aside (a Project open over Main is that room), and the clear
    # scrim that brings the room back lies over all of them. An open place covers every room, a Project over Main too.
    assert values["--z-sidebar"] < values["--z-room"] < values["--z-project-layer"] < values["--z-place-scrim"], values
    assert values["--z-place-scrim"] < values["--z-place"] < values["--z-popover"], values
    for rel, selectors in SHELL_RULES.items():
        css = _read(rel)
        for selector in selectors:
            levels = [z.strip() for body in _rule_bodies(css, selector) for z in re.findall(r"z-index:\s*([^;]+);", body)]
            assert levels and all(z.startswith("var(--z-") for z in levels), (
                f"{rel} {selector} {levels or 'has no z-index'}")
