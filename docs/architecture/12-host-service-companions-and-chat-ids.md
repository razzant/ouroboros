# 12. Host Service, Companion Processes, and Chat IDs

Skills and the processes they run reach me here, through the local Host Service. A message goes to one chat: Main, a Project, an outside conversation, the hidden chat or one between agents.

### Host Service boundary

A skill that runs in a process of its own sometimes needs something from the running app: to deliver a message to me, to ask what became of it, to get a token for its sign-in. It asks the **Host Service** (`ouroboros/gateway/host_service.py`), a second HTTP server that listens only on this computer, at `OUROBOROS_HOST_SERVICE_PORT`. Its routes are listed in §4. It is separate from the interface's server because its callers are programs: none of its routes lets a program act as my human in general, and the few that act for them each need a grant. General words such as turn, work, room and Panic are explained in §10.

**Who is calling.** Each request carries the skill's token in `x-skill-token` (`ouroboros/skill_token.py`). At every request the host looks up the skill that the token names. It checks that the skill is switched on, that its review or its trusted source lets it run (§13), that it has the needed grant, and that its files are still the ones for which the token was issued. An edit therefore invalidates the token. The token contains none of my human's secrets, and the object that holds it hides its value when it is printed.

**Notices.** `POST /notify` (`host_notify.py`) puts one short signed line (`skill_notice`) into my human's main chat. `POST /project-notice` (`host_project_notice.py`) puts one into an open Project, or into this installation's Main if the request asks for Main explicitly. Neither starts a turn of mine. The grants for a project notice are checked again just before it is written, and a repeat with the same key returns the line that was written first. The notice stays inside the app and is not passed on to outside chats. While the request waits for its turn to write, it occupies none of the shared threads, so it blocks nobody else. What an author must know is in CREATING_SKILLS.

**Sign-ins.** `host_sign_in.py` gives a skill access tokens for its own sign-ins and no others (§13). When a schedule polls a skill for news (§13), the host gives the skill's handler a token for just that read, kept in memory (`WatchSignIn`). That token is accepted only on `/identity`, `/sign-in/accounts` and `/sign-in/token`. Before the host hands out an access token it checks again that the account, its connection, the consent and the scopes are the ones the schedule was set up with; an ordinary refresh does not break that binding. When the read ends, the token stops working.

**Whose words they are.** What a program writes is never taken for my human's words. A skill's notice and a program's note (`POST /api/command`, `agent_note.py`) are stored in two fields: the line people see (`text`) and the program's own words (`agent_note_text`). If my human replies to such a line, the reply stores only a reference to it. Quoted or forwarded text is never attributed to the person who replied or forwarded it (`dialogue_provenance`).

A reviewed transport that is bound to my human, such as the Telegram bridge, may deliver their words and their commands. I record one outside account as my human's (`supervisor/state.py`), and a slash command from outside runs only for that account. If none is recorded yet, the first identified sender of an ordinary command is recorded and asked to send it again. An unidentified sender is never recorded, and using the web app records nobody. Panic, the emergency stop, is handled before all this and before every limit and queue, so it works even when no account is recorded. A command that a button composed is marked `ui_control`, so the host does not take it for words my human wrote (CLIENT_CONTRACT).

**Waiting for an answer.** `/chat/inject` can wait for the answer within the same call (`wait_for_response`) only in chats between agents. In a chat with a person the next message may belong to other work. A review that needs a decision posts a question and takes the answer to that question as the decision (`pending_action`). If what was reviewed or who asked has changed, or nobody is waiting any more, the answer is refused with 409. The reviewers' verdict by itself permits neither the work nor the skill to continue (§6).

**Limits.** Messages from a skill to its own widgets and pages (`/ui/ws-message`) draw on an allowance that refills steadily, because with a limit per minute one burst would silence a widget for the rest of the minute. The refused messages of one burst are logged once, as `host_service_ws_relay_dropped` in `logs/events.jsonl`. The other limited routes count requests in a sliding window (`host_service._RateLimiter`). In a skill's own process `send_ws_message` is best effort and returns nothing. A skill loaded into my process is not limited in this way.

**Files.** A file that comes with a skill's message is copied into `data/uploads`, the store that browser uploads use as well (`chat_uploads.store_upload`, `/api/chat/upload`), and the skill keeps its original. The copy is completed even if the request is aborted, and no file is refused for its size. How many files one message may carry (`_INJECT_ATTACHMENT_MAX`) and what the Files page allows are separate limits. If copying fails, or the request is refused before the host tries to save the message, the host deletes the copies made for this request. After that attempt the copies stay, because the message may already be saved. So a copy that stayed does not prove that the message was accepted.

### Operation correlation

A skill that delivers a message may want to know later what became of it, even if the connection broke. So it gives the message an id of its own, `client_message_id`. Every answer, be it 202, 200 or 504, carries `operation_ref`, which is `<chat_id>:<client_message_id>`. With this reference the skill can ask about the message or cancel it later.

`accept_local_message` (`supervisor/message_ingress.py`) finds the saved message that a reply refers to, saves the new message together with a note that it still has to be handed to me, and only then queues it. The same message sent again joins the first one. If the text, the files, the source or the reply differ under the same id, the answer is 409. Files are compared in order by their bytes and names (`[sha256, name]`), never by the names under which they are stored (`chat_uploads.same_message`). If Telegram refused to hand out a file, the refusal is compared in its place and is shown to me as a note from the host.

A picture sent inside the request is checked for size before it is decoded (`_INLINE_IMAGE_MAX`), saved once in `data/uploads` and read from there, so a model sees the original pixels. Bytes that are not a picture are handled as a file, whatever the transport calls them (CREATING_SKILLS `inject_chat`).

**After a crash.** The message can be handed to me by the request that brought it, by the recovery at the next start or by a repeat of the same message. Whichever claims it first does so, and the claim is saved before the message is queued. If the program ends after the claim and no answer is found anywhere, the operation reads `lost`. That does not permit sending it again, because the work may already have acted.

**Asking and cancelling.** The state of an operation is read from the saved message (`dialogue_store.accepted_row`) and from the work it started, which carries the message's complete address (`origin_message_ref`). The host looks in the queue, in the saved tasks (`task_store.origin_documents`; older records without that field are searched whole until `hot_facts` has filled it), among the turns that run in the server (`DirectActivityRegistry`), among the conversation workers, and in the dialogue through its origin index. It never reads the room's history or the notes on its rows, because they may hold the answer to another message. If something cannot be read, the operation stays `pending`. If a task was retried, a waiting caller gets the result of the retry.

A cancel is saved before anyone acts on it (§5). If this process does not own the installation's data folder, or nothing that the message started can be addressed, the answer is `cancel_unsupported` and nothing is written. The answer is `cancelled` only when the work has ended, and `unresolved` when its end could not be confirmed.

**An answer that comes late.** A tool can write to somebody who answers only after the call has ended. For this a reviewed tool declares `late_result: true`, and the host gives its call a private reference, `ctx.call_ref`, tied to the room of the work that asked (`ouroboros/extension_late_result.py`). This is open to a connector's tools for a connected place, and to any other skill only if it was loaded from the unmodified release that came with the app (`skill_builtin.app_release`, §13). The skill sends the answer to `POST /late_result`. `host_late_result.py` requires the grant `presence`, or else the proof that the skill is that unmodified release, and in both cases exactly the files for which the token was issued. Then it checks the saved receipt of the call; a repeat joins the answer that was accepted first.

The answer goes to the work that asked, as long as that work still takes messages. Otherwise it starts one turn in the room of that work. This turn can only answer or stay silent (`action=finish`, `answer`, `silent`), because a program's message must not gain access to my tools. `handed_off` means that the answer was delivered to the work, not that I have read it. Whether I may still reply is checked again when my reply is sent. Who may use this, the limits and the repeats are in CREATING_SKILLS "Returning a later answer".

### Companion processes

A **companion** is a long-running process that a reviewed skill declares, for example the listener of a messenger (CREATING_SKILLS "Declaring a companion process"). Only the server starts and stops companions, because my tasks run in many workers and each would start a copy of its own. The server compares what runs with what should run after every change of a skill and at each start. A companion stops when its skill is switched off or unloaded, and on Panic.

Workers load the skills when they start, so the server writes the live set into `state/extension_generation.json`. A worker compares it when a task begins, when it does not find a tool by its name and when it finds that its description of a tool is out of date. A skill that is switched on in the middle of a task therefore works in that task. A tool's time limit, handler, guards and Safety check all use the same description. A call into a skill's process with an outdated description fails instead of running the old version.

In the other direction, a worker that changes a skill leaves a request in `state/extension_reconcile/`. The server works through these requests in passes, once per skill in each pass, and its receipt names the process that did it. `last_known_good`, the last state in which everything ran, is updated only if no companion failed to start and none is missing.

A worker can only say that it loaded the skill itself. `list_skills` therefore adds the failures on record. Lists and receipts read them from the skill's `health.json`, and the history is in `events.jsonl`. If a companion has exited and the server has not dealt with that yet, only the server's own lists show it, under the name of the skill's folder.

`refresh_companion_process` gives a companion changed settings (`env_from_settings`) by restarting it. It first waits until the old process is seen to have ended and the settings have been read without error. An intended stop also cancels the restart that the monitor had planned, and the exit history is kept.

### Chat-id delivery

Every message has one destination, a typed number, or none at all (`ouroboros/contracts/chat_id_policy.py`, §11.1):

| Number | Destination |
|---|---|
| `1` | Main |
| `0` (`HIDDEN_CHAT_ID`) | The hidden chat: Skill Review, and work of programs that belongs to no room |
| A Project's number | The room of that Project, found in the registry and not by the size of the number |
| A place's number | One outside conversation. The number is computed from its address and stays the same after a restart. |
| Below zero | Messages between agents (A2A), which no view for people shows |
| `None` | No destination |

`0` is a destination and `None` is not, so code never tests whether a chat id is truthy; such a test would send hidden notices to Main (`message_bus.notification_chat_route`). The hidden chat has two surprises. A request for its history returns Main's, without the hidden rows. A notice that cannot be delivered there is dropped without a message in any chat, but the incident stays on record.

Work that belongs to a Project reports in the room of the Project, and so do its helpers. `terminal_delivery` repeats a final message until it is recorded as sent or its attempts are used up (§5). It omits a notice only with positive proof that this very message reached this very destination. The same id alone, or a missing receipt, is no such proof, because a second notice does less harm than a lost answer.

My memory names a room by its id, using one snapshot of the registry for each stretch of history it writes about. A renamed Project stays one room, and an id that is missing or has two owners is shown as unresolved instead of being assigned to Main, which would mix two conversations. A place is named in memory only if its number, computed again from the transport's facts, is the same. The name says where words came from and grants nothing.

### What a connector may rely on

A **connector** is a skill that brings me conversations from a messenger or another service. A conversation it brings is a **place**. §12.1 covers how places work inside me; these are the rules that a connector has to keep and can rely on.

- **It reports and does not judge.** It passes on every event with what it observed: who wrote, in which thread, whether I was mentioned, under which account I write there. The host compares the kind it reports with the list my human chose for the place to decide whether to wake me, and whether to answer is my judgment. So an event that the connector leaves out as unimportant is lost to me.
- **My human decides who may speak for them.** A connector cannot make an account count as my human's. `/identity` lists what the host can do and permits nothing. A sender it marks as unverified is never taken for my human.
- **An answer to its request is not yet an answer to the person.** The reply to `POST /presence/turn` may say that the event was only heard, which is final, may ask to try the same event again, or may give the reference of a work whose result is read later. A repeat of the same event joins it and never starts a second turn.
- **It sends what I chose, once.** The reference `output_ref` names the words, and by it the connector recognises a repeat. If it does not know whether a message went out, it does not send it again; it reports that. A receipt proves that the provider took the words, not that anybody read them.
- **A closed place holds my words back.** While a place is set to Silent or Paused, every sending tool of the connector is refused for it, whichever work of mine makes the call.

The formats and all states are in CREATING_SKILLS "Places and focus transport ingress".
