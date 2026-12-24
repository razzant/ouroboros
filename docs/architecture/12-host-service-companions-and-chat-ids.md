# 12. Host Service, Companion Processes, and Chat IDs

Skills reach me through a local server, and every message goes to one chat.

That chat is Main, a Project, an outside conversation, the hidden chat or a chat between agents ("Chat-id delivery" below).

### Host Service boundary

A skill that runs in a process of its own asks the running app for things through the **Host Service** (`ouroboros/gateway/host_service.py`). It is a second HTTP server for programs that listens only on this computer, at `OUROBOROS_HOST_SERVICE_PORT`, and §4 lists its routes. No route lets a program act as my human in general: each one that acts for them needs their permission, a **grant**, or, for access tokens, their sign-in for that skill. A **connector** is a skill that brings me conversations from an outside service, and each conversation is a **place** (§12.1). §10 explains turn, work, room and Panic.

**Who is calling.** Each request carries the skill's token in `x-skill-token` (`ouroboros/skill_token.py`); the socket `/events` also takes it as the subprotocol `ouroboros.host.events.v1.<token>`. At every request the host checks that the skill is switched on, has the needed grant, may run its files after a review or in another accepted way (§13), and is trusted where the deployment requires that (DEPLOYMENT). Editing any of the skill's files invalidates the token. The token contains none of my human's secrets, and the object that holds it hides its value when it is printed.

**Notices.** `POST /notify` (`host_notify.py`) puts one short line with the skill's name (`skill_notice`) into my human's recorded chat (`owner_chat_id`), or else into Main; the Telegram bridge also shows it on the phone. `POST /project-notice` (`host_project_notice.py`) puts one into an open Project, or into this installation's Main if the request asks for Main explicitly. Neither starts a turn of mine. The grant for a project notice is checked right before the line is written, and a repeat with the same `delivery_key`, which the skill chooses, returns the line that was written first. A project notice stays inside the app and is not repeated in outside chats. While a project notice waits to be written, it delays no other request. What a skill's author must know about notices is in CREATING_SKILLS.

**Sign-ins.** `host_sign_in.py` gives a skill access tokens for its own sign-ins and no others (§13). During a scheduled read (§13) the host gives the skill's handler a token for that read, kept in memory (`WatchSignIn`) and accepted only on `/identity`, `/sign-in/accounts` and `/sign-in/token`. Before handing out an access token, the host checks again that the account, connection, consent and scopes are those the schedule was set up with; a normal renewal keeps that binding. The token stops working when the read ends.

**Whose words they are.** A notice from a skill and a note that a program leaves through `POST /api/command` (`agent_note.py`) are never taken for my human's words. The saved message keeps the words of a note or project notice in `agent_note_text`, which the pages and I are shown. The message's field `text` holds only a neutral receipt, so older versions of me do not mistake those words for my human's or for instructions. If my human replies to a project notice, the reply stores the address of the line and none of the program's words; a reply to a note also keeps a short preview, marked as words that are not theirs. Quoted or forwarded text is never attributed to the person who quoted or forwarded it (`dialogue_provenance`).

**Commands from outside.** A reviewed skill that carries my human's own messages, such as the Telegram bridge, may deliver their words and their commands. Of all outside accounts I record exactly one, in one chat, as my human's (`supervisor/state.py`), and a slash command from outside runs only when it comes from there. If none is recorded yet, the host records the first sender of a command other than Panic, provided the skill names who the sender is, and asks that sender to send the command again. Who can get that far is decided by the skill, for Telegram by pairing (§13.1). Using the web app records nobody. Panic is handled before every limit and queue. From outside it is accepted from the recorded account, or from any named sender as long as it is certain that no account is recorded; a record that cannot be read gives no such certainty (`server_control.PanicIngress`). A command that a button composed is marked `ui_control`, so the host does not take it for words my human wrote (CLIENT_CONTRACT).

**Waiting for an answer.** `/chat/inject`, the route by which a skill delivers a message to me, can wait for my answer within the same call (`wait_for_response`) only in chats between agents.

**Limits.** Messages from a skill to its own widgets and pages (`/ui/ws-message`) are limited by a token bucket, an allowance that refills steadily. The refusals in one burst are logged only once, as `host_service_ws_relay_dropped` in `logs/events.jsonl`. Other limited routes use a sliding window (`host_service._RateLimiter`). In a skill's own process `send_ws_message` is best effort and returns nothing. A skill loaded into my process sends to its widgets directly, without this rate limit.

**Files.** A file that a skill's message names by its path is copied into `data/uploads`, the store that browser uploads use as well (`chat_uploads.store_upload`, `/api/chat/upload`), and the skill keeps its original. The copy is completed even if the request is aborted, and no file is refused for its size. How many files one message may carry is a limit of its own (`_INJECT_ATTACHMENT_MAX`) and has nothing to do with what the Files page allows. If copying fails, or the request is refused before the host tries to save the message, the host deletes the copies made for this request. Once the host has begun to save the message, the copies stay even if saving fails, because the message may already be saved. So a copy that stayed does not prove that the message was accepted.

### Operation correlation

A skill can give its message an id, `client_message_id`. Once the message is accepted, the response carries `operation_ref`, which is `<chat_id>:<client_message_id>`, with status 202, 200 or 504 alike. With this reference the skill can later ask about the message or cancel it, even if the connection broke.

`accept_local_message` (`supervisor/message_ingress.py`) finds the message that a reply refers to, saves the new one and only then queues it. The same message sent again under the same id is not saved or queued a second time. A different text, source, reply target or file under the same id gets 409. Files are compared in order by bytes and sender's name (`[sha256, name]`), not by stored name (`chat_uploads.same_message`). If the Telegram bridge could not get a file, the refusal of that file is compared in its place, and I see the refusal as a note from the host.

A picture inside the request over 50 MiB (`_INLINE_IMAGE_MAX`) is refused with 413 before decoding. Otherwise it is saved once in `data/uploads`, and a model sees its original pixels. Bytes that are not a picture are handled as a file, whatever the transport calls them (CREATING_SKILLS `inject_chat`).

**After a crash.** The message can be handed to me by the request that brought it, by the recovery at the next start or by a repeat of the same message. The first of the three to claim the message hands it over, and the claim is saved before the message is queued. If the app ends after the claim and no answer is found anywhere, the operation reads `lost`. That is no reason for the skill to send the message again, because the work that the message started may already have acted.

**Asking and cancelling.** The state of an operation is read from the saved message (`dialogue_store.accepted_row`) and from the work it started, which carries the message's complete address (`origin_message_ref`). The host looks in the queue, in the saved tasks (`task_store.origin_documents`), among the turns that run in the server (`DirectActivityRegistry`), among the workers that hold a conversation, and in the dialogue through its origin index. Records of older tasks, saved without this address, are read whole until a background pass (`hot_facts`) has added it. The host never infers the outcome from the room's history or the notes on its rows. If the record of the work cannot be read, or older dialogue is still being imported, the operation stays `pending` with that reason; if the store itself cannot be read, the question is answered with 500. If a task was retried, a waiting caller gets the result of the retry.

A cancel is saved before anyone acts on it (§5). If this process does not own the installation's data folder, or nothing that the message started can be addressed, the answer is `cancel_unsupported` and nothing is written. The answer is `cancelled` only when the work has ended as cancelled, `already_terminal` when the work had ended before the cancel, or ended after it but not as cancelled, and `unresolved` when its end could not be confirmed. A message that I have not begun to handle has started nothing that could be cancelled: the answer is `cancel_unsupported`, and I will still handle the message.

**An answer that comes late.** For an answer that arrives after the tool call has ended, a reviewed skill's tool declares `late_result: true`. The host then gives its call a private reference, `ctx.call_ref`, tied to the asking work's room (`ouroboros/extension_late_result.py`). Only two kinds of tools may do this: those of a connector, for a connected place, and those of a skill that was loaded from the unmodified release that came with the app (`skill_builtin.app_release`, §13). The skill sends the answer to `POST /late_result`. `host_late_result.py` checks the following: the connector needs the grant `presence`, the other skill the proof of its release, and the files of either must still be the ones for which the token was issued. Then it checks the saved receipt of the call; an answer that is sent again gets the result of the one that was accepted first.

The answer goes to the work that asked, as long as that work still takes messages. If that work has already ended normally, the answer starts one turn in its room instead. The only tool of this turn is `finish_task`, with `action=finish` and either `answer` or `silent=true`. If the work was stopped or cancelled, or failed, or if its time has run out or its Project is closed, nothing is started, and only the skill itself still has the answer. `handed_off` means that the answer was delivered to the work, not that I have read it. Right before a model is called with the answer, the host checks once more that the work, its room, its time and its allowance still permit it; if not, the answer only stays readable in the room. Who may use late results, the limits and the handling of repeats are in CREATING_SKILLS "Returning a later answer".

### Companion processes

A **companion** is a long-running process that a reviewed skill declares (CREATING_SKILLS "Declaring a companion process"). Only the server, the app's main process, starts and stops companions, so that my many workers do not each start a copy. After every change of a skill and at each start, the server compares the companions that run with those that should run. A companion stops when its skill is switched off or unloaded, and on Panic.

Workers load the skills only when they start and would miss later changes, so the server writes a fingerprint of the set of skills that are live now into `state/extension_generation.json`. A worker compares it with its own when a task begins, when it does not find a tool by its name and when a call is refused because the worker's record of the tool is out of date. A skill that is switched on in the middle of a task therefore works in that task. The tool's time limit, its handler, the checks before it runs and the Safety check all read the same record of the tool, the worker's. A call into a skill's process with an outdated record fails instead of running the old version.

In the other direction, a worker that changes a skill leaves a request in `state/extension_reconcile/`. The server works through these requests in passes, once per skill in each pass. Every result of such a change has a field `process` that says whether the server or a worker produced it. `last_known_good`, the last state in which everything ran, is updated only if no companion failed to start and none is missing.

A worker knows only whether it has itself loaded the skill, and it cannot see the companions. So every list of skills (`list_skills`) and every result of a worker's change to a skill adds the companions' failures from the skill's `health.json`; the history of these failures is in `events.jsonl`. Only the server's lists show a companion told to stop but not yet seen to end (`retained_companions`). Such a companion appears under the skill from whose installed folder it was started.

`refresh_companion_process` gives a companion changed settings (`env_from_settings`) by restarting it. Before it starts the new process, it waits until the old one is seen to have ended and the settings have been read without error. An intended stop also cancels any planned restart after a crash, and the history of exits is kept.

### Chat-id delivery

Every message has one destination, given as a number, or it has none and is not sent (`ouroboros/contracts/chat_id_policy.py`, §11.1):

| Number | Destination |
|---|---|
| `1` | Main |
| `0` (`HIDDEN_CHAT_ID`) | The hidden chat: Skill Review, and work that was started through the API or the command line without a registered Project |
| A Project's number | The room of that Project, found in the registry and not by the size of the number |
| A place's number | One outside conversation. The number is computed from its address and stays the same after a restart. |
| Below zero | Messages between agents (A2A), which no view for people shows |
| `None` | No destination |

`0` is a destination and `None` is not, so code must ask whether the number is `None` and never whether it is zero or empty; otherwise hidden notices would go to Main (`message_bus.notification_chat_route`). The hidden chat has two surprises. A request for its history does not return the hidden rows; it returns Main's history instead. A notice that cannot be delivered there is dropped without a message in any chat, but the incident stays on record.

Work that belongs to a Project reports in the room of the Project, and so do its helpers. When `terminal_delivery` runs out of attempts to send a final message, the chat gets a notice that delivery is not confirmed (§5). Only positive proof that this message reached this destination leaves the notice out; the same id alone or a missing receipt is no proof.

**How my memory names rooms.** My memory names a room by its id, using one snapshot of the registry for each stretch of history it writes about. An id that is missing or has two owners is shown as unresolved, never assigned to Main. A place is named only if its number, computed again from its address, equals the stored one. The name grants nothing.

### What a connector may rely on

§12.1 covers how places work inside me. For the author of a connector five rules follow from it:

- **It reports and does not judge.** It passes on every event, except my own messages that I sent through it, with what it observed. The host wakes me if my human's list for the place contains this kind of event, and whether to answer is my judgment. So an event that the connector leaves out as unimportant is lost to me.
- **My human decides who may speak for them.** A connector cannot make an account on the service count as my human's. It must mark every sender whose identity the service does not confirm, such as the From line of a mail, because a sender without such a mark counts as confirmed. `GET /identity` tells it what the host can do and permits nothing.
- **An answer to its request is not yet an answer to the person.** The reply to `POST /presence/turn` may hold my words, say that the event was taken in without an answer, ask for the same event again, refuse it for good, or name a work whose result can be read later. A repeat of an event gets the answer of the turn it started.
- **It sends what I chose, once.** With a sending tool it sends what I pass to that tool; without one it sends the text of my answer, which `output_ref` names, so that a repeat is recognised. If it does not know whether a message went out, it reports the uncertainty and does not send again.
- **A closed place holds my words back.** While a place is Silent or Paused, every call of a tool of the connector that does more than read there is refused, and so is a call that does not say where it goes.

The formats and all states are in CREATING_SKILLS "Places and focus transport ingress".
