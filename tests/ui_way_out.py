"""A sheet's or a dialog's way out as the owner meets it in a browser (docs/DESIGN.md "Layers and dismissal"; #4373
item 7). Found by its producer's action hook, it is the button its computed accessible name finds; its tooltip is that
name, it shows no words, and the shared × (page_icons.js SHELL_ICONS.close) is all it holds, in its round capsule."""
from __future__ import annotations

# The shared × as the page itself holds it: the shell's own part, read from the module the app serves, so the
# expectation is the part the producers draw, whatever the spelling of its source.
_SHARED_CLOSE = """async () => {
    const {SHELL_ICONS} = await import('/static/modules/page_icons.js');
    const holder = document.createElement('template');
    holder.innerHTML = SHELL_ICONS.close;
    return holder.content.querySelector('path')?.getAttribute('d') ?? null;
}"""

_READ ="""(button) => {
    const kids = [...button.children];
    const svg = kids.length === 1 && kids[0].localName === 'svg' ? kids[0] : null;
    return {tip: button.getAttribute('title'), words: button.textContent.trim(), round: button.classList.contains('btn-glyph'),
        glyph: svg ? svg.querySelector('path')?.getAttribute('d') ?? null : kids.map((kid) => kid.localName).join(' ')};
}"""


def assert_shared_close(scope, hook: str, name: str) -> None:
    """The way out under ``scope`` marked by ``hook`` (a selector) is the shared × alone, named ``name``."""
    found = scope.get_by_role("button", name=name, exact=True).evaluate_all(
        "(nodes, hook) => nodes.some((node) => node.matches(hook))", hook)
    assert found, f"{hook}: no button whose computed name is {name!r}"
    dismiss = getattr(scope, "page", scope).evaluate(_SHARED_CLOSE)
    assert dismiss, "the shell's shared × has no path"
    state = scope.locator(hook).evaluate(_READ)
    assert state == {"tip": name, "words": "", "round": True, "glyph": dismiss}, (hook, state)
