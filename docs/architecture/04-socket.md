# 4.1 Live Connection of a Page

I send events to an open page over one socket (`/ws`) and replay none.

### WebSocket protocol

`/ws` carries live events to a page and messages from it. It has no replay: a page that was away reads `GET /api/state`, the history of its rooms and the state of its tasks through the routes of §4 (CLIENT_CONTRACT §5).

`ouroboros/gateway/ws.py` takes JSON objects of three kinds: `chat` with words or files, `command` with a command, and messages for skills, under the skills' own names. A `chat` object may also name `sender_session_id`, `client_message_id`, `chat_id`, `project_id`, `reply_to` (a row, a work or a part of a letter), `reply_excerpt` and `client_surface`.

A page attaches all its listeners before it first opens the socket, and it does not wait for a read of the state. A **frame** is one message on the socket. The server marks each Project frame with `project_thread`, so the page keeps Project rows out of Main even before it knows the Projects. The page hands every frame that it accepts to its own listeners twice, first as `message` and then under the frame's own type. This holds for frames for widgets too.

### WebSocket chat

**From Send to saved.** In one step the server saves the message as a row of the conversation and notes that it still has to be handed to me. It then hands the message over and sends it back to the pages as an echo. So an echoed message from the page is always saved; the field `ingress_accepted` says so. If the program ends between saving and the hand-over, the next start hands an ordinary message over once. If the hand-over had already begun, nobody repeats it, because I may have read the message, and a second delivery would be a second request. In two cases the echo comes before the hand-over: for a typed `/restart`, since a restart can close the socket, and for the line that opens a voice call. `supervisor/message_ingress.py` owns all of this. Every entry into the chat hands an ordinary message over through the same `LocalChatBridge.enqueue_local_message`.

For a message marked `ingress_accepted` the echo and the history also say how far it has come:
- `ingress_pending`: it is saved, and handing it over is still owed. The next start or a repeated send does it once.
- `ingress_dispatched`: the currently running program has begun to hand it over. This does not prove that it is in my queue, that I have read it or that work has begun.
- Neither: what became of it is unknown here. An earlier run of the program may have taken it, or no hand-over was owed.

**Order.** The messages of one socket are accepted one after another, as they came. This happens outside the loop that reads the socket, so Panic and the Restart button get through while a message waits for a slow disk (§5 "Bridge intake"). When a page disconnects, the server still finishes accepting the messages that have already arrived from it.

**Sending again.** The page gives each message an id, `client_message_id`. The same id with the same words, the same files in the same order and the same quoted message joins the message that is already saved. In the room of the saved message, the same id with anything else is refused. If the history cannot be read, the server refuses the message, attaches no file and saves nothing. A refusal comes back as a System frame `initialization_notice`, which names the message by its id and gives the reason: an id conflict, an unusable quote, a busy store, a changed model or room, or another data profile. If my start waits for my human, after an interrupted Reset or because the settings cannot be read, the notice says so. For any other failure, such as a full disk, it names the cause in the words of the system or the database, or else the kind of error, and the log keeps the whole of it. The notice does not prove that nothing was saved, so a repeat, which only my human starts (**Send again**), uses the same id.

**While the socket is down.** The page keeps up to 100 frames in memory and sends them in order once the socket is open and the server has proved whose data it serves (`web/modules/ws.js`, "Reconnect and recovery"); beyond that it drops the oldest and says so. A reload empties this queue, but the tab's copies of messages (below) are offered again. A message with files is not queued there (`queue: false`). If such a message cannot be sent, the page asks the server to delete the files that the page had just uploaded. Files that the server has already tied to a message stay, even if saving that message then failed.

**When the outcome is unknown.** For each message that is not confirmed the tab keeps a copy with its id, its quote and the names of its files, not their bytes (`web/modules/chat_attachments.js`). A command typed alone is not kept this way and is never offered again. It can still wait in the queue above and act when the socket opens; only Panic and the Restart button never wait there. The copy is deleted once the message is known to be handed over. After a broken connection, a refusal or a reload its bubble offers buttons:

| The message | Buttons |
|---|---|
| is not confirmed | **Send again**, which repeats the same id, and **Discard**, which deletes the copy |
| is not confirmed and quotes a selected passage, or a part of a letter from another installation | the same two and **Send as new** |
| was taken by an earlier run of the program | only **Send as new** |

**Send as new** sends nothing: it puts the words, but not the files, back into the composer, under anything typed there, for my human to review. A quote returns only to an empty composer. If the composer holds a file or a reply, nothing is put back.

**Files of a message.** A message names its files by their stored names in `data/uploads`, never by a path. A file that is not there does not stop the message: the message is saved and shows the file as unavailable. If none of its files can be used, no work starts. On acceptance the server records each file's `size` and `sha256`; a worker checks both before use, so bytes swapped in between are refused. A model sees pictures only from copies checked this way.

**Who speaks, and where the answer goes.** Whoever writes from the page counts as my human; `chat_id` selects a room, never a different person. The server notes the kind of screen (`client_surface.normalize_client_surface`) and the arrival time (`received_at`), and both stay with a task or a correction. The answer's route depends not on the screen but on the chat's `transport`, a messenger skill's return address.

**Commands.** A `command` is what a button sends. It goes straight to `enqueue_local_message`: it is not saved first, not echoed and not held behind earlier messages. If the program ends before the command is handled, the command is lost. Its own handler, not `ws.py`, decides what it does and how it ends (§5). Except for Panic, a command that my human types comes as `chat`, so it is saved and echoed like any message. While I am still starting, the startup code itself carries out a press of the Restart button; a typed `/restart` works only once messages can be saved.

**Panic** waits for no confirmation, no upload and no message that is still being saved. From a browser it can still be delayed by a slow handler of a skill on the same socket ("Messages for skills") or by code that blocks the server's loop (§13 "What blocks what"). The desktop app sends it once through its launcher, a browser once over the open socket, past the queue. If the socket is closed or still has data to send, the page sends nothing and tells my human to check Ouroboros on the computer where it runs. A Panic is neither kept nor repeated, because a late one could stop work that was started after it (§9).

**Which words are a command.** A message counts as a command only if the whole of it is one, such as `/restart` or `/bg stop`. `/evolve on` takes the words after it as its goal, and `/review` takes the id of a reviewer. `/panic` also acts when more text follows it, as in `/panic now`, but not as part of a name or a path, as in `/panic.md` (`ouroboros/owner_commands.py`). What the words mean never makes them a command (BIBLE P5).

### Frame addressing

`WS_MESSAGE_TYPES` in `ouroboros/gateway/contracts.py` lists the types of frames; the server sends all of them except `command`, and `GET /api/contract` gives their fields. A `chat` frame (`ChatOutbound`) carries a message or a line of progress, and many of its fields are optional. If a count, a cost or a result is missing, it is unknown, not zero and not "no".

**Which room shows it.** Every room has a number (§12 "Chat-id delivery"). A Project's room shows a frame that has the room's number in `chat_id` or `also_rooms`. A row shown in two rooms is still one message. Main shows every frame with a number above zero that does not belong to a Project. `projects_changed` tells a page the number of a new Project before the page has read the list of Projects. To learn whether a chat belongs to a Project, the server looks it up in the registry instead of guessing from the number, and stamps `project_thread` accordingly. A frame of an outside chat, for example in Telegram, carries no stamp. What my human writes on the web in the room of a Project is saved with the mark `room_echo`. The mark keeps the words out of Main even without `project_thread`, and it changes only what is shown (`mainThreadAccepts` in `web/modules/chat_activity.js`).

Every event of a turn in the chat carries its room from the moment it is created, and so do the usage and log events of all other tasks (`supervisor/log_addressing.py`). If the task belongs to a Project by the time they are sent, even after it has ended, the Project's room wins. Room `0` means hidden. A frame without a number is not hidden: the page shows it in Main. A `log` frame is an exception: the number inside its `data` decides the room, and if `data` has none, an outer `0` means Main, not hidden.

**Frames that are not messages of their own:**
- `chat_row_saved` (`ChatRowSavedOutbound`) gives the row's address to a bubble that was shown before its row was saved, so that it can be quoted. It is not a second message.
- `message_annotation` puts a receipt on a bubble, for example one that says where a message was routed. It is saved in a separate journal and joined to the row when history is read.
- `task_named` gives a card its name, even before the card is there, and creates no card (CLIENT_CONTRACT §5).
- `update_progress_changed` tells a page to read the state of an update again. It does not prove that the new version has finished starting.

**Messages for skills.** Their types begin with a prefix derived from the skill's name (`extension_loader.extension_surface_name()`), so a skill can imitate neither my messages nor another skill's. For every message the server looks the skill up again and checks that it may run (§13), because that can change while a page stays open. If the skill is not loaded or has changed, the server loads it first; if it may no longer run, the server unloads it. A skill with its own packages or native modules handles each message in a new child process (§13), so its memory does not last between messages. All other handlers run in my own process (§13 "What blocks what"). A failed handler answers with a `log` frame and never closes the socket. The socket does wait for the handler, though, so a slow one also delays what the same page sends next over this socket, a Panic included.

**A slow page delays only itself.** Each socket has one queue and one writer for the frames that go to all pages (`ws._Connection`). If a send fails, the server gives up that socket, and a separate thread writes `broadcast_partial_failure` to the log. No record is lost, since whoever produced the event has saved what must last.

### Reconnect and recovery

When the connection drops, the page keeps what is on it, a draft included, and tries again at growing intervals. It also gives up a connection that has been silent for 45 seconds; the server sends a heartbeat every 15 seconds.

**Is this still the right page?** After a reconnect, and while the socket stays closed, the page reads the state, and one rule decides whether it reloads (`decideServedPage` in `web/modules/ws.js`, CLIENT_CONTRACT §2, §5):
- My built-in page, while the built-in interface is served, compares the commit of its files (`served_ui.revision`, or `sha` if the server does not send it) with the one it knew. It reloads if the commit has changed or can no longer be determined. If there is no commit and never was one, as in an installation without Git, the page stays, although its files may be old.
- My built-in page reloads once if, after a restart, the server serves another interface from a directory or none at all.
- An interface that my human put in place of the built-in one does not reload because of a changed commit, since it handles its own updates. If it uses my `ws.js`, the other reasons for a reload, named below, hold for it too.
- Under an older server that sends no `served_ui`, every page, also one of such a replaced interface, compares `sha` as the first rule describes.

A read without an answer, or with an error, proves nothing and never reloads the page. Only the answer 401, while the socket is closed, takes the page to the sign-in form. After a reconnect an answer that cannot be parsed counts as an unknown commit. If the state can be read four times in a row while the socket stays closed, a page that was connected before reloads once in that outage. Meanwhile the status of the room says that the server answers but live updates cannot connect, and it names no cause (`serverAnswersWhileDown`, DESIGN "Room work status").

**Is this still the same data?** The code can be the same while the data differs, for example after a reset, so the server names its data with an id, the data profile. A page that knows its profile waits until the new connection has named the same one (`connection_profile`). Only then does it send chat messages, those that waited included; a button's command goes out over an open socket at once. If the profile is different, the page drops what waited (`outbound_dropped`) and reloads, even if the code has not changed (`_adoptServingScope`). The page then shows neither those messages nor the old draft. The browser keeps the draft and the tab's copies of messages under the old profile until this address serves the old data again.

**Catching up.** Once connected, a visible room reads its history again and merges it with the rows it already shows; a room that is not visible at the moment does so when it is shown. A child process prepares this history, so that the server's loop stays free (§3.1), and a reconnect adds no row to the conversation. While the socket is closed, the page does not claim to be online, and it hides the current spend until it can read the state over HTTP.

Nothing that must last is told by a frame alone. Chat rows, results of tasks, the queue, Projects, reviews, costs and the state of skills are all saved, and each can be read again.
