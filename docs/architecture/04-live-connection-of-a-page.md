# 4.1 The Live Connection of a Page

This chapter describes the socket between me and an open page: messages, events and what follows a break.

### WebSocket protocol

`/ws` carries live events to a page and messages from it. It has no replay: a page that was away reads `GET /api/state`, the history of its rooms and the routes of its tasks (CLIENT_CONTRACT §5).

`ouroboros/gateway/ws.py` takes JSON objects of three kinds: `chat` with words or files, `command` with a command, and messages for skills, under the skills' own names.

A page attaches all its listeners before it first opens the socket, and it does not wait for a read of the state. Until that read tells the page which Projects exist, the field `project_thread` keeps the rows of Projects out of Main. The server puts it on a **frame**, which is one message from the server to a page. The page passes every accepted frame to its own listeners twice, first as `message` and then under its own type; the same holds for a frame for a widget.

### WebSocket chat

**From Send to saved.** My human presses Send. In one step the server saves the message as a row of the conversation and notes that it still has to be handed to me. Then the server hands the message to me, and after that it sends the message back to the pages as an echo. So a message from the page that comes back as an echo is always saved; the field `ingress_accepted` says so. If the program ends between saving and handing over, nothing is lost, because the next start hands the message over once. If the hand-over had already begun, nobody repeats it, because I may have read the message, and a second delivery would be a second request. In two cases the echo comes before the hand-over: for a typed `/restart`, since a restart can close the socket, and for the opening of a voice call. `supervisor/message_ingress.py` owns all of this, and every entry into the chat uses the same `LocalChatBridge.enqueue_local_message`.

For a message marked `ingress_accepted` the echo and the history also say how far it has come:
- `ingress_pending`: it is saved, and handing it over is still owed. The next start or a repeated send does it once.
- `ingress_dispatched`: the currently running program has put it into its queue for me. This does not say that I have read it or begun work.
- Neither: an earlier run of the program took it, and its outcome is unknown.

**Order.** The messages of one socket are accepted one after another, as they came. This happens outside the loop that reads the socket, so Panic and the Restart button get through while a message waits for a slow disk (§5 "Bridge intake"). When a page disconnects, what has already arrived from it is still saved and handed over.

**Sending again.** The page gives each message an id, `client_message_id`. The same id with the same words, the same files in the same order and the same quote joins the message that is already saved. The same id with anything else in that room is refused, because otherwise the new words would pass for the message that is already saved and would be lost. If the history cannot be read, no file is attached and nothing is saved. A refusal comes back as a System frame `initialization_notice`. It names the message and the reason: its id, its quote, a busy store, a model or a room that has changed meanwhile, another data profile, or that I am still starting. Any other failure also says that I am still starting. The notice does not prove that nothing was saved, so the page repeats the message under the same id.

**While the socket is down.** The page keeps up to 100 frames in its memory and sends them when the socket opens (`web/modules/ws.js`). If there are more, the oldest is dropped and its bubble says so. A reload empties this queue, but the tab's own copies of the messages (next paragraph) stay and are offered again. A message with files is not queued there (`queue: false`). If it cannot be sent, the page asks the server to delete the files it had just uploaded. Files that the server has already claimed for a message stay, even if saving that message then failed.

**When the outcome is unknown.** For each message that is not confirmed the tab keeps a copy with its id, its quote and the names of its files, not their bytes (`web/modules/chat_attachments.js`). A command typed alone is not kept this way and is never offered again. It can still wait in the queue above and act when the socket opens; only Panic and the Restart button never wait there. The copy is deleted once the message is known to be handed over. After a broken connection, a refusal or a reload the bubble offers **Send again**, which repeats the same id, and **Discard**, which deletes the copy. A message that an earlier run of the program took offers only **Send as new**; a message that quotes a selected passage or part of a letter offers it as well. **Send as new** puts the words, but not the files, back into the composer, under anything already typed there. The quote comes back with them only into an empty composer, and a file or a reply that already waits in the composer stops both. My human can then review the words and decide whether to send them.

**Files of a message.** A message names its files by their stored names in `data/uploads`, never by a path. A file that is not there does not stop the message: it is saved and shows the file as unavailable. If none of its files can be used, no work starts. The server records each file's size and SHA-256 when it accepts the message, and a worker compares both again before it uses the file, so bytes that were swapped in between are refused. A model sees pictures only from copies checked this way.

**Who speaks, and where the answer goes.** A message from the page is always my human's. `chat_id` selects a room, never a different person. The server notes on which kind of screen it was written (`client_surface.normalize_client_surface`) and when it arrived (`received_at`), and both stay with the message when it starts a task or corrects a running one. Where the answer goes depends on the chat's `transport`, the return address that a messenger skill such as Telegram's leaves with the last message, and not on the screen.

**Commands.** A `command` is what a button sends, for example Restart or the switch of my own wakes. It goes straight to `enqueue_local_message`: it is not saved first, it is not echoed, and it does not wait for the messages before it. If the program ends before the command is handled, the command is lost. Its own handler, not `ws.py`, decides what it does and how it ends (§5). A command that my human types comes as `chat`, so it is saved and echoed like any message. While I am still starting, the startup code itself carries out the Restart button; a typed `/restart` works only once messages can be saved.

**Panic** waits for no confirmation, no upload and no message that is still being saved. Only a slow handler of a skill on the same socket can delay it ("Messages for skills"). The desktop app sends it once through its launcher, the program that holds the window, and a browser once over the open socket, past the queue of waiting messages. If the socket is closed or still has data to send, the page sends nothing and tells my human to check Ouroboros on the host computer. A Panic is neither kept nor repeated, because a late one could stop work that was started after it (§9).

**Which words are a command.** A message counts as a command only if the whole of it is one, such as `/restart` or `/bg stop`. `/evolve on` takes the words after it as its goal, and `/review` takes the id of a reviewer. `/panic` also acts when more text follows it, as in `/panic now`, but not as part of a name or a path, as in `/panic.md` (`ouroboros/owner_commands.py`). What the words mean never makes them a command (BIBLE P5).

### Frame addressing

`WS_MESSAGE_TYPES` in `ouroboros/gateway/contracts.py` lists the types of frames; the server sends all of them except `command`, and `GET /api/contract` gives their fields. Progress frames (`ChatOutbound`) may carry extra fields, and a missing one means "unknown", not "no".

**Which room shows it.** A room shows a frame that has its number in `chat_id` or in `also_rooms`, so one row can appear in two rooms and is still one message. `projects_changed` tells a page the number of a new Project before the page has read the list of Projects. Whether a chat belongs to a Project is looked up in the registry and stamped on the frame as `project_thread`. It is never guessed from the size of the number, because an outside chat, for example in Telegram, can have any number. A frame of an outside chat carries no stamp. What my human writes on the web in a room other than Main is stamped `room_echo`, which keeps the words from also appearing in Main. The stamp affects only what is shown, not where the message goes (`mainThreadAccepts` in `web/modules/chat_activity.js`).

A task's events get their audience when they are created (`supervisor/log_addressing.py`), so the audience is still right if the task has ended before they are sent. Room `0` means hidden. A missing number means that nobody said where the event belongs.

**Frames that add to something already shown:**
- `chat_row_saved` (`ChatRowSavedOutbound`) gives the row's address to a bubble that was shown before its row was saved, so that it can be quoted. It is not a second message.
- `message_annotation` puts a receipt on a bubble, for example where a message was routed. It is saved in a separate journal and joined to the row when history is read.
- `task_named` gives a card its name, even before the card is there, and creates no card (CLIENT_CONTRACT §5).
- `update_progress_changed` tells a page to read the state of an update again. It does not prove that the new version has finished starting.

**Messages for skills.** Their types begin with a prefix derived from the skill's name (`extension_loader.extension_surface_name()`), so a skill can imitate neither my messages nor another skill's. For every message the server looks the skill up again and checks that it may run (it is switched on, reviewed and granted) and that it is loaded, because each of these can change while a page stays open. A skill that runs in its own process handles the message there. Among handlers in my process a synchronous one runs in a thread, and only a trusted skill's asynchronous handler runs on the server's own loop. A failed handler answers with a `log` frame and never closes the socket. The socket does wait for the handler, though, so a slow one also delays what the same page sends next over this socket, a Panic included.

**A slow page delays only itself.** Each socket has one queue and one writer for the frames that go to all pages (`ws._Connection`). If a send fails, that socket is given up and `broadcast_partial_failure` is written to the log outside the loop. No record is lost, since whoever produced the event has saved what must last. Direct replies on a socket, such as a refusal, a skill's reply or the receipt of a Panic, do not go through this queue.

### Reconnect and recovery

When the connection drops, the page keeps what is on it, a draft included, and tries again at growing intervals. It also gives up a connection on which nothing has arrived for 45 seconds, because a dead one can look open; the server sends a heartbeat every 15 seconds.

**Is this still the right page?** After a reconnect, and while the socket stays closed, the page reads the state, and one rule decides whether it reloads (`decideServedPage` in `web/modules/ws.js`, CLIENT_CONTRACT §2, §5):
- My built-in page, while the built-in interface is served, compares the commit of its files (`served_ui.revision`, or `sha` if the server does not send it) with the one it knew. It reloads if the commit has changed or can no longer be determined. If there is none and never was, as in an installation without Git, it stays, although its files may be old.
- My built-in page reloads once if a restart switched to a directory or to no interface.
- A page I do not own only reconnects, because it handles its own updates.
- Under an older server that sends no `served_ui`, every page compares `sha` as the first rule describes.

A failed read proves nothing and never reloads the page. If the state can be read four times in a row while the socket stays closed, a page that was connected before reloads once in that outage, because the browser's own connection may be stuck. A page that never connected does not, or it would reload forever.

**Is this still the same data?** After a reset, or with another installation behind the same address, the code can be the same and the data different. The server therefore names the data it serves with an id, the data profile. A page that knows its profile waits until the new connection has named the same one (`connection_profile`). Only then does it send the messages that waited. If the profile is different, it drops them, says so (`outbound_dropped`) and reloads, even if the code has not changed (`_adoptServingScope`).

**Catching up.** Once connected, a visible room reads its history again and merges it with the rows it already shows; a room that is not visible at the moment does so when it is shown. The server reads in a separate thread, and a reconnect adds no row to the conversation. While the socket is closed, the page withdraws what it showed about being online and about current spend, because it can no longer know.

No frame is the only record of anything. Chat rows, results of tasks, the queue, Projects, reviews, costs and the state of skills are all saved, and each can be read again.
