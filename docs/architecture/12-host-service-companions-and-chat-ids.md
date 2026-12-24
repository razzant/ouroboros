# 12. Host Service, Companion Processes, and Chat IDs

Programs beside me reach me here: my skills and the processes they run, through the local Host Service. Each message goes to one chat: Main, a Project, a conversation outside, the hidden one or one between agents.

### Host Service boundary

A skill that runs in a process of its own sometimes needs something from the running app: to bring me a message, to ask what became of it, to get a token for its sign-in. It asks the **Host Service** (`ouroboros/gateway/host_service.py`), a second HTTP server that listens only on this computer, at `OUROBOROS_HOST_SERVICE_PORT`. Its routes stand in §4. It is separate from the server of the interface because its callers are programs: it has no route by which one could act as the owner of the installation in general, only the few that a grant opens.

**Who is calling.** Each request carries the skill's token in `x-skill-token` (`ouroboros/skill_token.py`). The host looks up the skill it names and checks every time that the skill is switched on, that its review lets it run, that its trust and the needed grant stand, and that its files are still the ones the token was made for. An edit therefore ends the token. The token holds no secret of my human's, and it does not show itself when a program prints it.

**A line without a turn.** `POST /notify` (`host_notify.py`) puts one short signed line (`skill_notice`) into my human's main chat. `POST /project-notice` (`host_project_notice.py`) puts one into an open Project or, only if it asks for that, into Main of this installation. Neither begins a turn of mine. A project notice checks its grants again just before it writes, finds its first line when it is repeated with the same key, and stays inside the app instead of being passed on to outside chats. It waits for its turn to write apart from the shared threads, so that it holds up nobody else. What an author must know is in CREATING_SKILLS.

**Sign-ins.** `host_sign_in.py` gives a skill access tokens for its own sign-ins and no others (§13). While a schedule reads through a skill, the host gives the handler a token for just that read, kept in memory (`WatchSignIn`). It opens only `/identity`, `/sign-in/accounts` and `/sign-in/token`. Before the host hands out an access token it checks again that the account, its connection, the consent and the scopes are the ones the schedule was set up with; an ordinary refresh does not loosen that tie. When the read is over, the token is worth nothing.

**Whose words they are.** What a program writes is never taken for my human's words. A notice of a skill and a note that a program leaves through `POST /api/command` (`agent_note.py`) are stored in two fields: the line people see (`text`) and the program's own words (`agent_note_text`). If my human replies to such a line, the reply keeps only the address of the line. Nothing of the reply's surroundings counts as a quote by the person who wrote it (`dialogue_provenance`).

A reviewed transport that is tied to my human, such as the Telegram bridge, may bring me their words and their commands. A slash command from outside runs only for the one outside owner on record (`supervisor/state.py`). If nobody is on record, the first identified sender of an ordinary command becomes that owner and is asked to send it once more. A sender without an identity never becomes it, and my human's use of the web app does not take the place. Panic is looked at before all this and before every limit and queue, so it works even while nobody is on record. If a button composed the command, it is marked `ui_control`, and the host does not take it for words my human wrote (CLIENT_CONTRACT).

**Waiting for an answer.** `/chat/inject` can wait for the answer within the same call (`wait_for_response`) only in chats between agents. In a chat with a person the next message may belong to other work. A review that waits for a decision gets it through the question it put (`pending_action`). If the revision or the asker has changed, or nobody waits any more, the answer is refused with 409. A verdict of reviewers gives neither the work nor the skill a right to go on (§6).

**Limits.** What a skill sends to its own part of the interface (`/ui/ws-message`) draws on a reserve that refills steadily, because a limit per minute would let one burst silence a widget for the rest of the minute. Of one burst the refused messages are written once, as `host_service_ws_relay_dropped` in `logs/events.jsonl`. Other routes that have a limit count requests in a sliding window (`host_service._RateLimiter`). In a skill's own process `send_ws_message` is an attempt that returns nothing; a skill loaded into my process has no such limit.

**Files.** A file that comes with a skill's message is copied into `data/uploads`, the store that the browser's uploads use as well (`chat_uploads.store_upload`, `/api/chat/upload`), and the skill keeps its original. The copying is finished even if the request is broken off, and no file is refused for its size. How many files one message may carry (`_INJECT_ATTACHMENT_MAX`) and what the Files page allows are separate limits. If the copying fails or the message is refused, the host deletes the copies made for this request. Once it has tried to accept the message, the copies stay, because the message may be saved already. That a copy stayed is no proof that the message was accepted.

### Operation correlation

A skill brings a message and wants to know later what became of it, also after a broken connection. So it names the message with an id of its own, `client_message_id`. The answer carries `operation_ref`, that is `<chat_id>:<client_message_id>`, whether it is 202, 200 or 504, and with this reference the skill can ask or cancel later.

`accept_local_message` (`supervisor/message_ingress.py`) finds the row a reply refers to, saves the message with the duty to hand it over, and only then queues it. The same message sent again joins the first. If the words, the files, the source or the reply differ under the same id, the answer is 409. Files are compared in order by their bytes and names (`[sha256, name]`) or by Telegram's refusal to let them be downloaded, never by the names under which they are stored (`chat_uploads.same_message`). Such a refusal is shown to me as a remark of the host.

A picture inside the request is measured before it is decoded (`_INLINE_IMAGE_MAX`), saved once in `data/uploads` and taken from there, so a model sees the pixels of the original. Bytes that are no picture travel as a file, whatever the transport calls them (CREATING_SKILLS `inject_chat`).

**After a crash.** Three can hand the message over: the request that brought it, the recovery at the next start and a repeat of the same message. Whoever claims it first does it, and the claim is saved before the message is queued. If the program ends after the claim and no answer is found anywhere, the operation reads `lost`. That is no permission to send it again, because the work may have acted already.

**Asking and cancelling.** The state of an operation is read from the accepted row (`dialogue_store.accepted_row`) and from the work itself, which carries the complete address of the message it came from (`origin_message_ref`). The host looks in the queue, in the saved tasks (`task_store.origin_documents`; older records without that field are searched whole until `hot_facts` has filled it), among the direct turns (`DirectActivityRegistry`), among the workers that hold conversations and in the dialogue by its index of origins. It never reads the history of the room or the notes on its rows, where the answer to another message might stand. What cannot be read leaves the operation `pending`. A caller that waits gets the result that counts after retries.

A cancel is saved before anyone acts on it (§5). If the server does not own the data of the installation, or nothing that this message began can be addressed, the answer is `cancel_unsupported` and nothing is written. `cancelled` is said only when the work has ended. `unresolved` means that its end could not be confirmed.

**An answer that comes late.** A tool can write to somebody whose answer comes after the call has ended. A reviewed tool declares `late_result: true` for this, and the host gives its call a private reference, `ctx.call_ref`, tied to the room of the work that asked (`ouroboros/extension_late_result.py`). It is open to tools of a connected place, and to a skill without a place only if it was loaded from the unmodified release that came with the app (`skill_builtin.app_release`, §13). The skill brings the answer to `POST /late_result`. `host_late_result.py` asks for the grant `presence` or for that proof, for exactly the files the token names. Then it checks the saved receipt of the call, or joins the message it accepted for it before.

The answer goes to the work that asked, as long as that work still reads. Otherwise it opens one turn in the local room, and that turn can only finish, with an answer or in silence (`action=finish`, `answer`, `silent`), because a letter from a program must not gain the use of my tools. `handed_off` means that the answer was put before the work, not that I have read it. The right to answer is checked again when it is sent. Who may use this, the limits and the repeats are in CREATING_SKILLS "Returning a later answer".

### Companion processes

A **companion** is a long-running process that a reviewed skill declares, for example the listener of a messenger (CREATING_SKILLS "Declaring a companion process"). Only the server starts and stops companions, because my tasks run in many workers and each would start a copy of its own. The server compares what runs with what should run after every change of a skill and at each start. A companion stops when its skill is switched off or unloaded, and on Panic.

Workers load the skills when they start, so the server writes the live set into `state/extension_generation.json`. A worker compares it when a task begins, when it does not find a tool by its name and when its description of a tool is out of date. A skill that is switched on in the middle of a task therefore works in that task. The time limit, the handler, the guards and the Safety check of a tool all use one description. A call into the skill's process by an outdated description fails instead of running the old one.

In the other direction, a worker that changes a skill leaves a request in `state/extension_reconcile/`. The server carries it out, once per skill in each pass, and its receipt names the process that did it. The mark of the last good state (`last_known_good`) moves only if no companion failed to start and none is missing.

A worker can only say that the skill was loaded in it. `list_skills` therefore adds the failures on record. Lists and receipts read them from the skill's `health.json`, and the history is in `events.jsonl`. An exit the server has seen and not yet settled appears only in the server's own lists, by the skill's directory.

`refresh_companion_process` gives a companion changed settings (`env_from_settings`) by restarting it. It waits until the old process has been seen to end and the settings have been read without error. A stop that was meant also withdraws the restart which the monitor had planned, and the history of exits stays.

### Chat-id delivery

Every message has one destination, a typed number, or none at all (`ouroboros/contracts/chat_id_policy.py`, §11.1):

| Number | Destination |
|---|---|
| `1` | Main |
| `0` (`HIDDEN_CHAT_ID`) | The hidden chat: Skill Review, and work of programs that belongs to no room |
| Of a Project | The room of that Project, found in the registry and not by the size of the number |
| Of a place | One outside conversation; the number is made from its address and stays the same after a restart |
| Below zero | Messages between agents (A2A), which no view for people shows |
| `None` | No destination |

`0` is a destination and `None` is not, so a chat id is never tested for being "true"; such a test would send hidden notices to Main (`message_bus.notification_chat_route`). Two things about the hidden chat surprise. A request for its history answers with Main's, without the hidden rows. A notice for it that cannot be delivered is given up without a visible line, and the incident stays on record.

Work that belongs to a Project reports in the room of the Project, and so do its helpers. `terminal_delivery` repeats a final message until it is recorded as sent or its attempts are used up (§5). It leaves a notice out only on positive proof that this very message reached this very destination. The same id alone, or a missing receipt, is no such proof, because a second notice does less harm than a lost answer.

My memory names a room by its id, from one snapshot for each window it writes about. A renamed Project stays one room, and an id that is missing or has two owners is shown as unresolved instead of being counted to Main, which would mix two conversations. A place gets its name in memory only if the facts of the transport lead to the same number again. The name tells where words came from and gives no right.

### What a connector may rely on

A **connector** is a skill that brings me conversations from a messenger or another service. A conversation it brings is a **place**, and a turn of mine in it is a **focus**. How places work inside me is told in §12.1; these are the rules that the connector itself has to keep and may count on.

- **It reports and does not judge.** It passes on every event with what it observed: who wrote, in which thread, whether I was mentioned, under which account I write there. Whether to wake me is matched from the kinds it reports, and whether to answer is my judgment, so an event it leaves out as unimportant is lost to me.
- **My human decides who may speak for them.** A connector cannot make an account count as my human's, and what `/identity` offers is a list of abilities and no permission. A sender it marks as unverified is never taken for my human.
- **An answer to its request is not yet an answer to the person.** `POST /presence/turn` can be answered as heard only, which is final, with a request to try the same event again, or with the reference of a work whose result is read later. A repeat of the same event joins it and never starts a second turn.
- **It sends what I chose, once.** The reference `output_ref` names the words, and by it the connector recognises a repeat. If it does not know whether a message went out, it does not send it again; it reports that. A receipt proves that the provider took the words, not that anybody read them.
- **A closed place holds my words back.** In a place that is Silent or Paused every sending tool of the connector is refused, from whatever work of mine the call comes.

The formats and all states are in CREATING_SKILLS "Places and focus transport ingress".
