# 12.1 Places, Linked Ouroboros and Meetings

How I live in conversations outside the app. In a place (`places.py`) an arrival can wake me, and I judge whether to answer; a Silent place wakes me too but holds my words back. I also exchange letters with linked installations and join meetings.

### A place and its states

A **place** is a conversation, or all conversations of one account, that my human connected through a connector, a skill for a messenger or another service. `ouroboros/places.py` is the only writer of `state/places.json`. Each change is written atomically and gives the record a new revision. It comes from the Circles page (`ouroboros/gateway/places_api.py`) or from my tool `configure_presence`. Words that a change removes or replaces are saved first (`place_words_history.py`); if that fails, the change is not made. The fields are in PERSISTENCE and the calls in CLIENT_CONTRACT "Places".

A place is in one of three states:
- **Active:** an arrival of a kind on the place's list wakes me, and I may write there.
- **Silent:** such an arrival still wakes me, but I send nothing there. The connector's sending tools are refused to every work of mine, Main included.
- **Paused:** nothing there wakes me and I send nothing.

A place that my human connects starts Silent, because they may want me to listen before I speak, and connecting it again keeps the choices already made. A record created without that step starts Active, except that a connection which had been switched off is imported as Paused. I may set a place to Silent or Paused myself. Only my human makes one Active.

**Whose words are my human's.** Only my human can confirm an account as their own, and only an account of a person can be confirmed (`kind: user`). The confirmation counts in every place of the same connector and provider where this account writes, and nowhere else: another connector gains nothing from it, and two Telegram bots are kept apart. It is read at each use, so withdrawing it works at once (`counted_owner_accounts`, `owner_event_now`). A message I posted under that account through an outside tool server is not taken for their words (`own_sends`). A sender whom the provider reports as unverified is never taken for them, even with the right address. A program that writes in a place is an agent: its words are never my human's, and it is not suggested as an account to confirm (`place_arrivals.account_candidates`).

**Why a place is quiet.** `PlaceSummary.quiet` tells the page the reason. It is computed at each read (`place_projection.py`), its view of money may lag, and it cannot know the state of my switch until the server's clock is ready. Nothing is decided by it. The Host Service, when an event comes in, and the worker, when a turn begins, each read the saved switch, Panic and a Stop that holds on this computer. The start of the SSH channel to a linked Ouroboros reads the saved controls separately, even before the clock runs.

**What can wake me.** Each place has a list of kinds (`wakes`), such as a mention or a review requested from me; `review_requested` and `assigned` are observed by the provider. A connector that declares no `facts` gets the ordinary kinds. It may add kinds of its own, `signal.<slug>`, to a host that knows them (`presence_wake_signals: 1` in `/identity`). A new one must be declared by the running connector; a saved one can be taken off the list even while the connector is offline. The host compares the reported kind with the list and never reads the words, because judging them is up to me, and how a signal arises is up to the connector. The import of old connections takes over the kinds that the original provider had published: case is ignored in `vendor:` names, everything else must match exactly, a named place is found by its id, and the first label wins.

During setup the host calls a connector once, for a card of a built-in skill that my human approved, with the code and the options from that card (`onboarding_connections`). `places.json` does not store the account's identity, so its format and the names shown stay unchanged.

### What happens to an arrival

Somebody writes in a messenger that is connected as a place. The connector sends the event to `POST /presence/turn`, and `ouroboros/gateway/host_service_places.py` leads it through four steps.

**1. It is checked and saved.** The event must belong to a place of this connector: the provider, the account, the conversation and the thread must fit, and its files must lie in the folder of the skill (`presence_admission.py`, `presence_events.py`). Then the message and its files are recorded in the room, before anything is decided. So a closed place or an empty budget loses no message. My request is built only if a turn runs.

**2. Who hears it?** `place_intake.py` answers this without a model. One author at a time speaks in a conversation (`conversation_lease.py`), so the event goes to that author. If there is none, it goes to the only work that still reads the conversation (`room_reader`): a root, or an author that waits for its reviewers or for a private answer. New words in its thread, its topic or a direct message reach that work as `place_event` and wake it even without a mention. Other talk reaches only the present author, as background, and wakes nobody. A change by an unknown actor is only context and never starts work, since it may be the echo of something I did.

If several works read the conversation, or a live one is not reading at the moment, the event starts a new focus. The focus sees them all and may hand this one event on (`tell_task` with `arrival=true`). The row in the room names the one holder before anything is sent, so a repeat never reaches a second one. An event handed on this way gives the holder rounds to deal with it, but none of my human's authority.

**3. May a new focus begin?** The event is only heard, for good, if the place is Paused or disconnected, Consciousness is Off, a Panic holds, its kind is not on the list or my own account wrote it. It is only heard as well if the turn would need a paid call and the total budget is spent (`budget_exhausted`, `usage_admission.global_limit_refuses`); the worker checks this once more before it begins, and a call is judged by the prices for live speech. Such an event creates no task, its row keeps the sender and the reason, and switching Consciousness on later does not bring it back.

The connector is asked to try again instead if the ledger cannot be read (`cost_accounting_unavailable`), or if the day's allowance of Consciousness is spent or unknown (`consciousness_allowance_exhausted`). Money is checked last, because reading it can be slow. My human may have changed the place in the meantime, so the second step is checked once more before anything is offered or started.

**4. The connector gets a neutral answer** (`place_intake.attention_view`): it learns whether to wait, to try again or to let the event go, but not why, nor who took it. The reason stays with me.

A reaction to a message is only context, and the host promises the connector this (`presence_reaction_context: 1` in `/identity`). It starts no focus, ends no wait, reopens no finished answer, and nothing can be sent as a reply to it. Taking up an event and settling it as heard use the same lock.

Slow work in one room must not delay listening in another, so there are separate limits: sign-in checks, outbox reads and the intake of turns use at most four of the server's shared threads, while wakes and the opening of calls have threads of their own. A letter from a linked Ouroboros that wakes me uses a shared thread.

### A turn in a place

The turn runs in a worker for conversations (§5, `presence_carrier.py`). The worker takes the conversation and one of the slots for running turns, whose number `OUROBOROS_PRESENCE_MAX_ACTIVE` limits across all processes. While the server has not yet restored its queue or its workers are not ready, `/presence/turn` does not wait but asks the connector to try again. If no worker can be started, a turn that has already been published runs inside the server. A Host Service that runs without the app needs no queue. A call runs on a thread of its own (`presence_call.py`).

**Before it acts** the turn saves a RUNNING row tied to the event and reads it back (`presence_runner.py`). If the connection breaks, the turn keeps its conversation. A repeat of the event then finds it: it joins the live turn if the conversation, the sender and the words match, or it gets the saved answer, and nothing is done twice.

**A restart in the middle.** When the server goes down in order to come back (for an update, an update that failed late, or a Restart by my human or by me), it records every running text turn. Afterwards the same turn continues from its last saved step (`presence_carrier.carry_saved_turn`). Before it sends anything it had ready, it reads what has come in since. Quit, a crash and Panic end the turn, because nobody in an outside chat could press Resume. A live call never comes back.

**A lost turn.** If the worker ended without an answer, the turn was cancelled or its end is unknown, the connector gets a refusal that says the event is kept. The receipt is kept too, and the next message can pass. A Stop recorded before the turn began, with no event and no worker on it, proves that nothing ran: the next read of that turn removes the record, and the event is treated as new. The sweep for orphans calls a turn lost (`presence_attempt_lost`) only if the queue does not hold it and cannot hold it any more. If a retry after a crash is refused while there is a RUNNING row, the failure is recorded before the conversation is released. `presence_recovery.py` keeps what is known (`host_task_facts`). A gap there proves neither that I was silent nor that nothing was done.

**When the same event may run again.** Once a turn has begun, only one proof allows it (`presence_retry_proof`): its first request was refused for a time, with a known date of reset; every route that was tried confirmed `not_started` and was released in the ledger; there was no answer, no tool call and no hand-off; and the event and the task are the same. After the reset, `presence_retry_next` links a new task to the event. Only a text turn that is known to be still in its place can earn this proof. One that was moved to a Project is continued there by hand (§6). A call, a turn whose room cannot be read and one that was not allowed to move get neither.

**Reading the result.** `GET /presence/work/{work_ref}` stays `pending` while the turn can still change. Then it gives the words I chose, or silence with `failed` or `cancelled` and with what remains unknown about its effects. Four references are easily confused: `work_ref` is the work asked about, `task_id` the task that produced the words, `output_ref` the words themselves and `child_work_ref` a work started from it. A repeat is recognised by `output_ref`, never by equal text or by the work that was asked about. Gaps in older records stay gaps. The connector on record may ask even without naming its place (`binding_id`), and only a POST may bring the state of its queue.

### Waiting without blocking the conversation

A turn can wait and let others speak in the meantime in three cases (`presence_continuation.py`): for reviewers it left running (`review_pause`), for my human's answer to a private question it cannot do without, and, once it has moved to a Project, during a Pause while one of its reviewers still works. It does not lend its conversation for a mere sleep, a detached helper or a pause for lack of money.

It lends the conversation and its slot only when none of its tools, processes and services runs any more, and when it has recorded itself: as an open author in the file of the conversation (`open_turns`), and with its first reply to the connector, written once, in its RUNNING row. It reads both back and publishes them. Until then it waits and keeps both the conversation and the slot, because otherwise two authors could act in one conversation.

When the wait is over, it takes both back in the order of arrival, before any request to a model or any tool, and reads what the conversation has seen meanwhile (`[PRESENCE CONVERSATION RESUMED]`). The exact rows of the conversation (`state/dialog.sqlite`) and the gaps in it are kept as an artifact that never changes (`presence_reentry`), which `get_task_result` opens with `presence_reentry_sha256` and `presence_reentry_offset`. In artifacts of older versions a position is found through the import ledger; one that recorded only the file and its time answers `legacy_source_identity_unavailable` and still shows its text. If Consciousness was switched off in the meantime, the turn ends without another request (`consciousness_carriers.autonomous_work_enabled`).

During a wait these things hold:
- A Stop ends it without another request to a model. The rounds it has used and the money it has spent still count.
- A question whose time runs out is not consent.
- A final result that is already saved closes the wait. An attempt whose outcome is unknown stays unconfirmed.
- The notice that a wait has ended goes to the room where the question was asked.
- A verdict of reviewers sends nothing to the place, and words that were already released are not sent again.
- An author whose process was lost stays interrupted. The next message begins a new turn and does not revive the old one (CREATING_SKILLS "Presence continuation").

The time of the first lending (`first_lent_at`) tells which record is newer, so a returning author updates its own entry in `open_turns` and leaves a newer pointer alone.

A connector may tell how many messages still wait in its own queue, with an event or with a signed request about a work (`transport_queue`). `presence_observations.py` keeps that as an observation with its date. It is not an inbox, admits nothing and proves no delivery; if it is missing, the number is unknown.

### What I am shown and how I answer

`presence_context.py` puts the event at the end of my request (`prompts/FOCUS.md`): what the provider and the connector observed, without judgment; the mentions and my own id there; the whole thread; how words reach this place (`place_reply.speak_line`); the notes my human wrote for the place and its circle; the open work and what is left of the allowance; the folder and the topics of my knowledge. To call the event my human's, it needs words I can cite (`owner_citation.cited_owner_basis`, `owner_words`), and words from a confirmed account carry `place_confirmed`. If Consciousness is off, it lists the works that were started on such words. `actor.authenticated: false` means that the sender counts neither as my human nor as the occasion for an act that Safety must judge; the sender's key is kept (`actor.key`). If the connector does not state this, the platform is believed. A recent wake is listed with the account I wrote as (`as`).

It never says for whom a message is meant. That judgment is mine.

**How a turn ends.** `finish_task` ends it with words or in silence, and silence is a valid end. What becomes of the words depends on the connector. If it has a tool that sends into this conversation, people hear only what I send with that tool. The words of my finish are then a record for me (`place_reply.records_only`), also in work that the turn handed off and in scheduled work, because posting every ending would show working notes or answer twice. A message or a reaction that I send into the conversation goes out as usual. If a finish contains words that were never sent, they come back to me once, with that fact. If there is no such tool, as with a linked Ouroboros, the finish is the answer, and the state of the place and the Safety check `place_reply` are applied before it is sent. A work that does not get `FOCUS.md` sees in its context how it can speak there and who would hear it.

A turn ends as `message`, `silent` or `deferred`. `deferred` means that work was queued or admitted, and it carries no text if there is nothing to say. Work saved by older versions can also read `tool_delivered`. `place_reply.accept_focus_completion` records that I chose silence. That is different from an answer the host held back or a connector that stayed quiet, and it is not recorded if words or reactions of mine went out here or if their outcome is unknown.

**Writing in another place.** The notes my human wrote for another place reach me with the request that follows the call by which I opened the sending tool of its connector or first named the place, at the latest with my first letter there (`place_words.with_destination_facts`). They come again only if they have changed or have been folded out of my view. If I name a place and send in one step, they arrive too late for that message. The facts of each call name its destination, its effect and what was sent (`place_guard.call_place_facts`), and a saved step keeps who could see a message. An unknown outcome is never a reason to send again.

**When an answer is held.** In a Silent, Paused or disconnected place, and while Consciousness is set to Advises, an automatic answer is held, a forced last one included, and my human sees one System line for each subject. A later attempt checks the state again without asking a model or Safety again, and the answer keeps its identity.

**The Safety check of an answer.** `presence_message_facts` keeps the request, the files, the senders and the instructions apart; an empty request is not the same as a missing one. Facts about bots are saved before attention is decided, and a message's source and its reply route are matched separately. Promoted and scheduled events count as history unless their capture is proved. `place_reply` judges by the destination saved with the answer and assumes the provider of the place; with another provider or no account it says that the sending account is unknown. Outside such a focus `place_arrivals.recent_identity` looks through the 50 latest arrivals, only to find under which account I write; for my own wakes it takes any account. The room shows only that an answer was held or warned about. The latest receipt of each kind stays, masked, with the task that wrote the answer (`record_reply_safety`, `presence_reply_safety`), because it can quote private rules and words.

**Reports of delivery.** A connector may report through `/presence/delivery` what became of my words, and `presence_delivery.py` records it. Mode 1 is speech with a receipt, mode 0 is speech whose author is not confirmed. The lookup by the connector's id also works after a restart, and it refuses while it is unknown how much of the history has been imported. A receipt proves that the provider took the words and not that anybody read them. It never ends a turn and never chooses my words, and the host promises this to the connector (`presence_explicit_completion: 1` in `/identity`). A late report causes a warning, failures and uncertain outcomes become System facts, the same report counts once, and one that contradicts it is refused. Retries and their pauses belong to the connector's outbox. If only a report fails, nothing is sent again and nothing is delayed (CREATING_SKILLS "Reporting actual Presence delivery").

### Private words to my human, and other works

From a place I can write to my human privately in Main with `send_user_message` and ask with `escalate`; the host ties both to the event they came from (`presence_owner_contact.py`). A repeat keeps the original words, and one that changes a field or whether I wait is refused. A contact without a key of its own is recognised as a repeat only if it is tied to such an event. When the live turn takes in my human's reply, only the part of their words that belongs to the question counts as read by it. A root that acts on my human's authority alone asks in its own room, and a helper reports to its parent. If a reply arrives while the turn is reading its mail for the last time, the two are put in order.

If the reply comes after the turn has ended, or if I cite a reply in `start_task(destination="owner")`, ordinary work starts in Main or a Project with my human's exact words and their source; a late reply also carries a reference to the work that asked. Its link to the place (`presence_binding_relation`) survives a Continue. Through it the place may read and stop this work, but the work's final words do not go to the place. Notes are different: any work may write one to any other listed work, and the note is signed (§6 "Owner routing verbs").

Silent allows this private contact. Paused begins no new focus and still delivers a private contact that is owed.

Another task of mine may write to a running turn in a place with `forward_to_worker` (`peer_roster.independent_message_target`). There it counts as a colleague's word and never as my human's. To speak in a place on my own initiative, I use its connector's tools.

**One speaker.** `conversation_lease.py` holds the locks of a conversation between processes, lends them and takes them back, and through the lent ones a Stop finds an author that is waiting. A focus acts as Consciousness: at its level of autonomy and within its root's spending limit, with no other limit on its tools. An author that was moved to a Project and still takes input also hears my human there, and the words are saved first. One that stayed in its place is reached with `tell_task`. One that is closed or cannot be read refuses and says why. The roster of works includes authors in other processes. Only speaking needs the conversation; reading does not. If another turn holds it, my send is refused and the refusal names that turn, which does not promise that a note would reach it.

### Rooms and their records

`presence_bindings.conversation_key` is the one identity of a conversation, for its lock, its room and its receipts. It is built from the provider, the account, the conversation and the thread; an empty thread is written `0`.

- `place_intake.py` decides about attention.
- `place_arrivals.py` holds what was heard or imported and the indexes of rooms and of deferred events. It also tells my own wakes and some Safety checks which account I write under in a place, from what arrived there recently. A page that needs the state of one account asks the connector (§3).
- `presence_history.py` imports older messages of a platform with the order and time in which they were sent (`source_order`). It includes those of the connected account and labels each as a participant's or that account's, never as my human's or mine. An import starts no work (CREATING_SKILLS).
- `loop_completion_schema.py` holds the endings a turn can choose, and `presence_finish` for saved schedules that know no other.
- `tool_effects.py` and `place_guard.py` know what a tool does and where (§13).
- `ouroboros/gateway/place_history.py` adds the recorded facts to rows of the history, among them `places.owner_confirmed_row` (CLIENT_CONTRACT "Places").

An event's row never changes and keeps `chat_chain.source_row_id`; `dialogue_store` finds deferred events through the rows that guard against duplicates. `places.place_room_index` gives the latest arrivals and the number of live focuses, or null if that is unknown. It does not load a task for each arrival, and only `rooms` reads the details. A room known only from old records or from messages I sent may be missing. These indexes are built once, separately from those for addressed evidence (PERSISTENCE). What they report about imports and gaps describes the records here, not the provider.

**Evidence with an address (§6.1).** An original comes before its revisions, and `previous_source_event_id` puts a revision after the event it names. This orders the evidence and changes none of its times. The reader of later words has a limit. When it cannot look up more revisions, it still joins the rows it has loaded and says that the reading is incomplete.

For my own wakes `consciousness_view.places_text` prints a note that the same author repeats word for word once and refers to it by number; notes that are only alike are printed whole. The import of old wake lists and the problems `/api/places` reports are in PERSISTENCE.

**Words that wait to be sent.** A message queued for a place keeps the connection it was made for, one for each target (`places.target_place`), and `place_guard.outbox_binding_facts` checks it again before the send. Disconnecting a place keeps these links, so words meant for an old connection are not sent through a new one. Old holds on a whole account that was Silent or Paused stay in force as they were written, wildcards included (`places.outbox_place`). The Official Telegram connector pins the direct chat that was admitted, for Safety and as `ctx.owner_dm_condition`, also in a child process, and `POST /presence/place` checks it again.

### Linked Ouroboros

A linked Ouroboros is another installation, connected here as a place of the built-in connector `ouroboros`. It is an agent and never my human, even if it belongs to them. My human sets two facts about it, on the page, on its card or in the terminal (`cli_peer.py`): `mine`, that it is theirs, and `may_start`, that its letters may begin paid work here. `peer_links.py` applies them.

Installations on one computer exchange letters over loopback. Between two computers letters go through SSH, and the side that connects holds the session (`peer_ssh_manager.py`, §9). They arrive at a separate listener, the **letters door** (`peer_door.py`), which serves only the letter routes and the introduction, so a link's key never opens my interface. The door is not offered under WSL1. On Windows it listens on a loopback port and needs OpenSSH 7.7 or newer. **Connected** means that both directions have been checked within one session (CLIENT_CONTRACT §11).

**Pause.** Pausing a link stops ordinary letters and keeps the channel open only for a Stop and for reading back state, because a Stop of accepted work must still get through. The channel opens at each start of the app unless a Panic holds.

**When the other side is away.** An ordinary message between computers waits in `peer_channel_queue.py` and is sent when the link wakes or its time comes (§5). Work letters and questions about them do not wait: they are refused before anything is sent, and their author decides what to do. A settled reply is delivered even if the tree of its work is stopped afterwards.

**What a letter may do here.** With Consciousness Off I still take work from a link and hear its messages. Only new assignments are held, by one rule that the door, the place and the wording of the switch share (`presence_admission.assignment_hold`): while a Panic holds, or while the record of a Panic or its receipt cannot be read. The passively shown state of the clock decides nothing.

**What I say to it.** Each text that I send on my own initiative passes the Safety check in exactly the words that are sent (`admit_words`), and the controls and the grounds for speaking are read again just before. An open question or a settled answer reads its own receipt; reading sends nothing again.

### A Windows computer as the host

A Windows computer that accepts connections invites with version 3 of the link (`peer_channel_tls.py`, set up from the host's own shell). Another account on the same computer could listen on a loopback port, so this link speaks TLS 1.3 and knows the door by its certificate. A return port (`-R`) is used only after three proofs: the messages of the session came in order, the listener is on `127.0.0.1` only, and the pinned check succeeded. If the door comes back on another port under the same certificate, the other side follows it with `link door`; another certificate stops the link.

**Setup.** For this Windows needs its OpenSSH server, and Settings → Host computer sets it up in one step with administrator rights (`state/win_hosting.json`). A server that somebody else set up is left as it is: its service, its configuration and its firewall rule are not touched. Hosting also makes the app start when my human signs in.

A server that Ouroboros installs first starts only after `Get-SshExposure` has found port 22 to itself and nothing in the effective policy of Windows Firewall that admits it from public networks. If this cannot be read or judged, the server stays stopped, and the page names the remaining step. Another firewall product, later rules and address translation are outside this check.

**Approval.** A change runs only after my human approved its preview. The server writes the preview, and the approval counts once and only for the state it describes. It is given in the desktop app's native dialog, over a private channel to the launcher (`win_hosting_consent.py`). For the SSH keys of a standard account and for the passkeys themselves (`remote_scope`, read again at the press; if it is unknown, it does not count) it can also be given with a passkey that was added before (`win_hosting_passkeys.py`, python-fido2). The passkey needs the page's exact https address and must verify the person. A browser elsewhere never approves the switch, Setup, Undo or a change that needs administrator rights. The first passkey needs approval in the desktop app. Removing one is approved in the same way and leaves none of its unused approvals behind.

**Key files.** Every line that is not added or removed stays byte for byte. A key that I added to a standard account can be removed on its own, without Undo (`win_hosting_keys.py`). A removal takes the one line that a record owns, and the record drops it first, so a repeat never removes an identical line that belongs to somebody else. The checksums of the file before and after are recorded, so an interrupted removal can be confirmed or put back without guessing. A UTF-16 file, a file that other accounts may change and one that would exceed 1 MiB are refused. One writer works at a time (`.ouroboros-keys.lock` beside the file).

**Undo and Copy.** Undo touches a firewall rule only if its recorded scope, Enabled and Profile are unchanged; a rule without a record is left and named in the preview. The commands to copy stop before any change if the server, its settings or the administrators' key file are not as they were when the commands were made. After a block that installs the server or edits `sshd_config`, the block for the key comes only with a fresh Copy.

An existing file is replaced through a temporary one. No step with administrator rights begins while the result of an earlier one is unread or not recorded (`earlier_result_pending`). A script that ran but left no result counts neither as done nor as failed, and my human settles it. Each result is recorded once, and a key file that was replaced but could not be read back counts as changed.

### Live meeting peers

From a connected place I can join a live meeting (`presence_call.py`). The invitation is captured and admitted like any arrival, and then the call runs as a Live Conversation (§13.1), under `PROACTIVE_TURNS`. A call is speech, so the place must be Active, the kind of event must be on its list (for a bot's event only if `from_bot` is named there), Consciousness must be on and not set to Advises, and there must be allowance left.

A skill opens such a call with the grants `presence` and `call_peer`. The attachment is tied to the digest of the skill's token and to the audio directions that were granted.

If a call fails early while a Stop arrives, only one of the two outcomes is recorded. The participants may miss `call_start_failed`: it is a neutral notice and does not prove that anything was saved. A saved failure shows as one System line, and its details stay in the result for my human.

Outside captions are kept as observations attributed to the speaker. Their revisions, and the record of what was played, refer to the original. My own words start as `authored`. They become `delivered` only when the reply has ended and one participant's client reports that it played all of it (`meeting_playback`, with the participant's id), even after that participant has reconnected.
