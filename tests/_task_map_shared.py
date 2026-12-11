"""Reading a helper in the browser tests: a helper stands on its root's subagent map and its own card is read under the
map once picked there (docs/DESIGN.md §5 "The subagent map"). A settled map waits behind its team capsule, which opens
it first. Shared by every browser test that reads or presses inside a helper's card.

The reader's way is physical: the capsule, then a member's token, bead, pip or its row in the team's list are pressed
where they are drawn. The team is the one on screen (a page may hold the same task in a closed room too), and the pick
succeeds only once that team shows the helper's card."""
from __future__ import annotations

# A map's members are painted a measure after its canvas opens or a card joins the team.
_FRAMES = "() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))"


def pick_on_map(page, task_id: str, within: str | None = None) -> None:
    """Picks the helper `task_id` on its root's map and returns once its card is visible, read under that map. A member
    the map does not draw is reached the way a reader goes: through its coordinator (the root's own token for a direct
    helper), whose team the map then shows and its Team list names. `within` names the room (a CSS selector)."""
    member = f'.chat-live-card.subagent[data-task-id="{task_id}"]'
    room = page.locator(within) if within else page
    team = room.locator(".chat-subagents[data-map]:visible").filter(has=page.locator(member))
    team.wait_for()
    team.locator(f"{member}[data-map-place]").wait_for(state="attached")
    read = team.locator(f'{member}[data-map-place="plate"]')
    if read.is_visible():
        return
    map_ = team.locator(":scope > .task-map")
    capsule = map_.locator('button.task-map-team[aria-expanded="false"]')
    page.evaluate(_FRAMES)   # the map redraws a frame after its root opens: a capsule opened by that is not clicked
    if capsule.count():
        capsule.click()   # a settled team waits behind its capsule
    map_.locator(".task-map-node:not(.ghost)").first.wait_for()
    page.evaluate(_FRAMES)
    if read.is_visible():   # the capsule opened on the member picked before
        return
    way = map_.locator(f'.task-map-node[data-id="{task_id}"]:not(.ghost) .task-map-token, '
                       f'.task-map-bead[data-go="{task_id}"]:not(.ghost), .task-map-pip[data-new="{task_id}"]')
    if not way.count():
        up = team.locator(member).evaluate("el => el.parentElement.closest('.chat-live-card.subagent')?.dataset.taskId || ''")
        if up:
            pick_on_map(page, up, within)
        else:
            root = team.get_attribute("data-subagents-for")
            map_.locator(f'.task-map-node[data-id="{root}"]:not(.ghost) .task-map-token').click()
        page.evaluate(_FRAMES)
    if way.count():
        way.first.click()
    else:
        map_.locator(".task-map-door").click()
        # a list just closed leaves its picture a moment (data-leaving): the one that serves is the one that stays
        page.locator(".task-map-list:not([data-leaving])").wait_for()
        row = page.locator(f'.task-map-list:not([data-leaving]) .task-map-row[data-id="{task_id}"]')
        if not row.count():
            raise AssertionError(f"{task_id} has no way in on its map")
        row.click()
    read.wait_for()
