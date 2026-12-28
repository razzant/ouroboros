"""Reading a helper in the browser tests: a helper stands on its root's subagent map and its own card is read in place of
the root's words once picked there (docs/DESIGN.md §5 "The subagent map"). Shared by every browser test that reads or presses
inside a helper's card.

The reader's way is physical: a row of the fork, else the list of the whole team, opened by the fork's last row (`More`)
or by the root's `Team N` door (All widens a lead's own list), each pressed where it stands. While another helper is
read, that door waits behind the fork's centre, which brings the root back. A settled tree whose
root is closed waits behind that door alone. The map is the one on screen (a page may hold the same task in a closed
room too), and the pick succeeds only once that root shows the helper's card."""
from __future__ import annotations

# A map's members are painted a measure after its root opens or a card joins the team.
_FRAMES = "() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))"

# The root whose team holds the helper and whose map or door is on screen (its container takes no room until one is read).
_ROOT = """([id, within]) => {
    const scope = within ? document.querySelector(within) : document;
    for (const card of scope?.querySelectorAll(`.chat-live-card.subagent[data-task-id="${CSS.escape(id)}"]`) || []) {
        const box = card.closest('.chat-subagents[data-map]'), root = box?.dataset.subagentsFor;
        if (!root || !card.dataset.mapPlace) continue;
        const ways = box.parentElement.querySelectorAll(`[data-team="${CSS.escape(root)}"], .task-map[data-map-for="${CSS.escape(root)}"]`);
        if ([...ways].some((way) => way.getClientRects().length)) return root;
    }
    return '';
}"""


def read_root(card) -> None:
    """Brings a root's own words back on its card (a locator) while a helper is read there, by the fork's centre."""
    if card.get_attribute("data-reading-helper"):
        card.locator(".task-map-hub").first.click()
        card.locator(":scope > .chat-live-summary-button").wait_for()


def pick_on_map(page, task_id: str, within: str | None = None) -> None:
    """Picks the helper `task_id` on its root's map and returns once its card is visible, read there.
    A helper the fork does not draw is reached by the list of the root's whole team (All from a lead's own).
    `within` names the room (a CSS selector)."""
    member = f'.chat-live-card.subagent[data-task-id="{task_id}"]'
    room = page.locator(within) if within else page
    root = page.wait_for_function(_ROOT, arg=[task_id, within or ""]).json_value()
    read = room.locator(f'{member}[data-map-place="plate"]:visible')
    page.evaluate(_FRAMES)   # the map redraws a frame after its root opens: a door that frame moves is not pressed
    if read.count():
        return
    the_map = room.locator(f'.task-map[data-map-for="{root}"]')
    row = the_map.locator(f'.task-map-row[data-member="{task_id}"]:visible')
    if row.count():
        row.click()
    else:
        door, home = room.locator(f'[data-team="{root}"]:visible'), the_map.locator(f'.task-map-hub[data-member="{root}"]:visible')
        if home.count():   # another helper is read: the centre brings the root and its door back
            home.click()
        if door.get_attribute("aria-expanded") != "true":
            door.click()
        roster = the_map.locator(".task-map-roster:visible")
        roster.wait_for()
        whole = roster.locator("[data-all]:visible")
        if whole.count():
            whole.click()
        listed = roster.locator(f'.task-map-member[data-member="{task_id}"]')
        try:
            listed.wait_for(state="attached", timeout=5000)
        except Exception as error:   # Playwright's timeout: the list never named it
            raise AssertionError(f"{task_id} has no way in on its map") from error
        listed.click()
    read.wait_for()
