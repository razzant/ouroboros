# 4.1 Live Connection of a Page

I send events to an open page over one socket (`/ws`) and replay none.

### WebSocket protocol

`/ws` carries live events to a page and, from the page, chat, commands and messages for skills. A page that was away reads what it missed through the routes of §4. Nothing that must last is told by the socket alone.

Code: `gateway/ws.py`, `gateway/contracts.py` (`WS_MESSAGE_TYPES`).

### WebSocket chat

**Send.** The server saves the message, hands it to me and echoes it to the pages, so an echo proves that it is saved, not that I have it yet. If the program ends between saving and hand-over, the next start hands an ordinary message over once. If the hand-over had begun, nobody repeats it, because I may have read it.

**Sending again.** The page gives each message an id. In the same room, the same id with the same words, files and quote joins the saved message; with anything else it is refused. A refusal does not prove that nothing was saved, so only my human repeats a message, with **Send again** and the same id. **Send as new** sends nothing: as a rule it puts the words, without the files, back into the composer for review.

**While the socket is down** the page keeps up to 100 messages and typed commands in memory, at most until a reload, and sends them later; beyond that it drops the oldest and says so. So a typed command, unlike the Restart button, can still act when the socket opens. A message with files does not wait there. The tab keeps a copy of each unconfirmed message, but not of its files or of a command typed alone.

**Commands.** A message is a command only if the whole of it is one, such as `/restart` or `/evolve on` with its goal; `/panic` acts with any words after it. What the words mean never makes them a command. A button's command, Panic aside, is not saved, so it is lost if the program ends first.

**Files.** A message names its files by their stored names, never by a path. The server records their checksums, and a file changed afterwards is refused.

**Panic** waits for no message or upload, but in a browser a slow handler of a skill on the same socket can delay it. If the browser's socket is closed or busy, the page sends nothing and tells my human to look at the computer where I run. Panic is never repeated, because a late one could stop newer work.

Whoever writes from the page counts as my human (§4 "Who is let in").

Code: `supervisor/message_ingress.py`, `owner_commands.py`, `web/modules/ws.js`, `web/modules/chat_attachments.js`.

### Frame addressing

Each message to a page, a frame, names its room, if any, by number (§12 "Chat-id delivery"). The server marks Project frames, so Main does not show them. As a rule `0` means hidden and no number means Main; a `log` frame carries its number inside `data`. A missing count or cost is unknown, not zero.

A skill's messages carry a prefix made from its name, so it can imitate neither me nor another skill. For each message to a skill the server checks again that the skill may run. A slow page delays only itself.

Code: `supervisor/log_addressing.py`, `web/modules/chat_activity.js`.

### Reconnect and recovery

After a break the page keeps its content and draft and tries again. It then checks two things:

- **The page.** My built-in page reloads if its version has changed or can no longer be told, if another interface is served, and once, but never over a Setup form, if the server keeps answering while the socket stays closed. An interface that replaces it handles its own updates. A failed read never reloads a page; while the socket is closed, 401 leads to the sign-in form.
- **The data.** Chat messages, the waiting ones included, leave only when the server has named the same data profile, the id of the data it serves; a button's command goes out at once. If the profile is another one, for example after a reset, the page drops the waiting messages and reloads. The browser keeps the draft and the tab's copies and offers them again once this address serves the old data again.

Code: `web/modules/ws.js`.
