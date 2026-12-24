# 12.1 Places, Linked Ouroboros and Meetings

Here I keep how I live in conversations outside the app. In a place (`places.py`) an arrival can wake me, and I judge whether to answer; a Silent place wakes me too but holds my words back. I also exchange letters with linked installations and join meetings.

### A place and its states

A **place** is a conversation, or all conversations of one account, that my human connected through a connector, a skill for a messenger or another service. `ouroboros/places.py` is the only writer of `state/places.json`. Each change is written whole and gives the record a new revision, and it comes from the Circles page (`ouroboros/gateway/places_api.py`) or from my tool `configure_presence`. Words that a change removes or replaces are saved first (`place_words_history.py`), and without that the change is not made. The fields are in PERSISTENCE and the calls in CLIENT_CONTRACT "Places".

A place is in one of three states:
- **Active:** an arrival of a kind the place lists wakes me, and I may write there.
- **Silent:** such an arrival still wakes me, but nothing of mine goes out there. The connector's sending tools are refused from any work of mine, Main included.
- **Paused:** nothing there wakes me and nothing of mine goes out.

A place that my human connects starts Silent, because they may want me to listen before I speak, and connecting it again keeps the choices already made. A record created without that step starts Active, except that a connection which had been switched off is imported as Paused. I may set a place to Silent or Paused myself. Only my human makes one Active.

**Whose words are my human's.** Only my human can confirm an account as their own, and only an account of a person can be confirmed (`kind: user`). The confirmation counts in all places of the same connector and provider in which this account writes, and nowhere beyond: another connector gains nothing by it, and two Telegram bots are kept apart. It is read at each use, so taking it back works at once (`counted_owner_accounts`, `owner_event_now`). A message I posted under that account through an outside tool server is not taken for their words (`own_sends`). A sender whom the provider reports as unverified is never taken for them, even with the right address. A program that writes in a place is an agent: its words are never my human's, and it is not offered as an account to confirm (`place_arrivals.account_candidates`).

**Why a place is quiet.** `PlaceSummary.quiet` tells the page the reason. It is worked out at each read (`place_projection.py`), its view of money may lag, and until the server has its clock the state of my switch is unknown there. Nobody decides by it. The Host when an event comes in, and the worker when a turn begins, read for themselves the saved switch, Panic and a Stop that holds on this computer. The start of the SSH channel to a linked Ouroboros reads the saved controls in its own way, also before the clock runs.

**What can wake me.** Each place has a list of kinds (`wakes`), such as a mention or a review requested from me; `review_requested` and `assigned` are observed by the provider. A connector that declares no `facts` gets the ordinary kinds. It may add kinds of its own, `signal.<slug>`, to a host that knows them (`presence_wake_signals: 1` in `/identity`). A new one has to be declared by the running connector; one that is saved can be taken off the list even while the connector is away. The host compares the reported kind with the list and never reads the words, because judging them is mine, and how a signal comes about is the connector's affair. The import of old connections takes over the kinds which the original provider had published: case does not matter in `vendor:` names, all else must be equal, a named place is found by its id, and the first label wins.

During setup the host calls a connector once, for a card of a built-in skill that my human approved, with the code and the options from that card (`onboarding_connections`). `places.json` does not store who the account turned out to be, so that its format and the names shown stay as they were.

### What happens to an arrival

Somebody writes in a messenger that is connected as a place. The connector sends the event to `POST /presence/turn`, and `ouroboros/gateway/host_service_places.py` leads it through four steps.

**1. It is checked and saved.** The event must belong to a place of this connector: the provider, the account, the conversation and the thread must fit, and its files must lie in the folder of the skill (`presence_admission.py`, `presence_events.py`). Then the message and its files are recorded in the room, before anything is decided. A closed place or an empty budget therefore loses no message. The material for my request is gathered only if a turn runs.

**2. Who hears it?** `place_intake.py` answers this without a model. One author at a time speaks in a conversation (`conversation_lease.py`), so the event goes to that author. If there is none, it goes to the only work that still reads the conversation (`room_reader`): a root, or an author that waits for its reviewers or for a private answer. New words in its thread, its topic or a direct message reach that work as `place_event` and wake it even without a mention. Other talk reaches only the present author, as background, and wakes nobody. A change by an unknown actor is context and never begins work, since it may be the echo of something I did.

If several works read the conversation, or one that is alive does not read at the moment, the event begins a new focus. The focus sees them all and may hand this one event on (`tell_task` with `arrival=true`). The row in the room names the one holder before anything is sent, so a repeat never reaches a second. What is handed on this way gives the holder rounds to deal with it and none of my human's authority.

**3. May a new focus begin?** The event is only heard, for good, if the place is Paused or disconnected, Consciousness is Off, a Panic holds, its kind is not on the list or my own account wrote it. It is only heard as well if the turn would need a paid call and the total budget is spent (`budget_exhausted`, `usage_admission.global_limit_refuses`); the worker checks this once more before it begins, and a call is judged by the prices for live speech. Such an event makes no task, its row keeps the sender and the reason, and switching me On later does not bring it back.

The connector is asked to try again instead if the ledger cannot be read (`cost_accounting_unavailable`), or if the day's allowance of Consciousness is spent or unknown (`consciousness_allowance_exhausted`). Money is asked about last, because reading it can be slow. My human may have changed the place meanwhile, so the second step is looked at once more before anything is offered or begun.

**4. The connector gets a neutral answer** (`place_intake.attention_view`): it learns whether to wait, to try again or to let go, and not why or who took the event. The reason stays with me.

A reaction to a message is only context, and the host promises the connector this (`presence_reaction_context: 1` in `/identity`). It begins no focus, ends no wait, reopens no finished answer, and no reply can be tied to it. Taking up an event and settling it as heard use the same lock.

Slow work in one room must not delay the hearing in another, so there are separate limits: at most four of the threads that the server shares serve sign-in checks, reads of the outbox and the intake of turns, while wakes and the opening of calls have threads of their own. A letter from a linked Ouroboros that wakes me takes a shared thread.

### A turn in a place

The turn runs in a worker for conversations (§5, `presence_carrier.py`). The worker takes the conversation and one of the places for running turns, whose number `OUROBOROS_PRESENCE_MAX_ACTIVE` limits for all processes together. While the server has not yet restored its queue or its workers are not ready, `/presence/turn` does not wait but asks the connector to try again. If workers cannot be started at all, a turn that has already been published runs inside the server. A Host Service that runs without the app needs no queue. A call runs on a thread of its own (`presence_call.py`).

**Before it acts** the turn saves a RUNNING row tied to the event and reads it back (`presence_runner.py`). When the connection breaks, the turn keeps its conversation. A repeat of the event then finds it: it joins the living turn if the conversation, the sender and the words agree, or it gets the saved answer, and nothing is done twice.

**A restart in the middle.** If the server goes down in order to come back, after an update, after an update that failed late, after a Restart by my human or by me, it notes every running text turn. Afterwards the same turn goes on from its last saved step (`presence_carrier.carry_saved_turn`). Before anything it had ready goes out, it reads what has come in since. Quit, a crash and Panic end the turn, because nobody in an outside chat could press Resume. A live call never comes back.

**A lost turn.** If the worker ended without an answer, the turn was cancelled or its end is unknown, the connector gets a refusal that says the event is kept. It keeps the receipt and lets the next message pass. A Stop recorded before the turn began, with no event and no worker on it, proves that nothing ran: the next look at that turn removes the record, and the event is met as new. The sweep for orphans calls a turn lost (`presence_attempt_lost`) only if the queue does not hold it and cannot hold it any more. If a retry after a crash is refused while there is a RUNNING row, the failure is recorded before the conversation is given free. `presence_recovery.py` keeps what is known (`host_task_facts`). A gap there proves neither that I was silent nor that nothing was done.

**When the same event may run again.** Once a turn has begun, only one proof allows it (`presence_retry_proof`): its first request was refused for a time, with a known date of reset; every route that was tried confirmed `not_started` and was released in the ledger; there was no answer, no tool call and no handing on; and the event and the task are the same. After the reset, `presence_retry_next` links a new task to the event. Only a text turn that is known to be still in its place can earn this proof. One that was moved to a Project is continued there by hand (§6.2). A call, a turn whose room cannot be read and one that was not allowed to move get neither.

**Reading the result.** `GET /presence/work/{work_ref}` stays `pending` while the turn can still change. Then it gives the words I chose, or silence with `failed` or `cancelled` and with what remains unknown about its effects. Four references are easily confused: `work_ref` is the work asked about, `task_id` the task that produced the words, `output_ref` the words themselves and `child_work_ref` a work begun from it. A repeat is recognised by `output_ref`, never by equal text or by the work that was asked about. Gaps in older records stay gaps. The connector on record may ask even without naming its place (`binding_id`), and only a POST may bring the state of its queue.

### Waiting without blocking the conversation

A turn can wait for three things and let others speak meanwhile (`presence_continuation.py`): for reviewers it left running (`review_pause`), for my human's answer to a private question it cannot do without, or, once it has moved to a Project, through a Pause while a reviewer of it still works. It does not lend its conversation for a mere sleep, a helper it let go or a pause for lack of money.

It lends the conversation and its slot only when none of its tools, processes and services runs any more, and when it has recorded itself: as an open author in the file of the conversation (`open_turns`), and with its first answer, written once, in its RUNNING row. It reads both back and publishes them. Until then it waits and keeps both, because otherwise two authors could act in one conversation.

When the wait is over, it takes both back in the order of arrival, before any request to a model or any tool, and reads what the conversation has seen meanwhile (`[PRESENCE CONVERSATION RESUMED]`). The exact rows of the conversation (`state/dialog.sqlite`) and the gaps in it are kept as an artifact that never changes (`presence_reentry`), which `get_task_result` opens with `presence_reentry_sha256` and `presence_reentry_offset`. In artifacts of older versions a position is found through the ledger of the import; one that knew only the file and its time answers `legacy_source_identity_unavailable` and still shows its text. If Consciousness, which the turn belongs to, was switched off meanwhile, the turn ends without another request (`consciousness_carriers.autonomous_work_enabled`).

During a wait these things hold:
- A Stop ends it without another request to a model. The rounds it has used and the money it has spent still count.
- A question whose time runs out is not a consent.
- A final result that is already saved closes the wait. An attempt whose outcome is unknown stays unconfirmed.
- The notice that a wait has ended goes to the room in which the question was put.
- A verdict of reviewers sends nothing to the place, and words that were already released are not sent again.
- An author whose process was lost stays interrupted. The next message begins a new turn and does not revive the old one (CREATING_SKILLS "Presence continuation").

The time of the first lending (`first_lent_at`) tells which record is newer, so a returning author updates its own entry in `open_turns` and leaves a newer pointer alone.

A connector may tell how many messages still wait in its own queue, with an event or with a signed request about a work (`transport_queue`). `presence_observations.py` keeps that as an observation with its date. It is no inbox, admits nothing and proves no delivery, and if it is missing, the number is unknown.

### What I am shown and how I answer

`presence_context.py` puts the event at the end of my request (`prompts/FOCUS.md`): what the provider and the connector observed, unjudged; the mentions and my own id there; the whole thread; how words reach this place (`place_reply.speak_line`); the notes my human wrote for the place and its circle; the open work and what is left of the allowance; the folder and the topics of my knowledge. To say that the event is my human's, it needs words I can cite (`owner_citation.cited_owner_basis`, `owner_words`), and words from a confirmed account carry `place_confirmed`. If Consciousness is off, it lists the works that were begun on such words. `actor.authenticated: false` means that the sender counts neither as my human nor as the occasion for an act that Safety must judge; the key of the sender is kept (`actor.key`). If the connector says nothing about this, the platform is believed. A recent wake is listed with the account I wrote as (`as`).

Nowhere does it say for whom a message is meant. That judgment is mine.

**How a turn ends.** `finish_task` ends it with words or in silence, and silence is a valid end. What becomes of the words depends on the connector. If it has a tool that sends into this conversation, people hear only what I send with it. The words of my finish are then a record for me (`place_reply.records_only`), also in work that the turn handed on and in scheduled work, because posting every ending would show working notes or answer twice. A message or a reaction that I send into the conversation goes out as usual, and words in a finish that never went out come back to me once, with that fact. If there is no such tool, as with a linked Ouroboros, the finish is the answer, and before it is sent, the state of the place and the Safety check `place_reply` are looked at. A work that does not get `FOCUS.md` sees in its context which ways out there are and who would hear.

A turn ends as `message`, `silent` or `deferred`; the last means that work was queued or taken up, and it is empty if nothing is to be said. Work saved by older versions can also read `tool_delivered`. `place_reply.accept_focus_completion` records that I chose silence. An answer the host holds back or a connector that is quiet is not that, and neither is silence after words or reactions that went out here or whose outcome is unknown.

**Writing in another place.** The notes my human wrote for another place reach me with the request that follows the call by which I opened the sending tool of its connector or first named the place, at the latest with my first letter there (`place_words.with_destination_facts`). They come again only if they have changed or have been folded out of my view. If I name a place and send in one step, they come too late for that message. The facts of each call name where it goes, what it does and what was sent (`place_guard.call_place_facts`), and a saved step keeps who could see a message. If the outcome of a send is unknown, that is never a reason to send again.

**When an answer is held.** In a Silent, Paused or disconnected place, and while Consciousness is set to Advises, an automatic answer is held, a forced last one included, and my human sees one System line for each subject. A later look checks the state anew without asking a model or Safety again, and the answer keeps its identity.

**The Safety check of an answer.** `presence_message_facts` keeps apart what was asked, the files, the senders and the instructions; an empty request is not a missing one. What is known about bots is saved before attention is decided, and the source of a message and the way back are matched apart. Events that were promoted or come from a schedule count as history unless their capture is proved. `place_reply` judges by the destination saved with the answer and assumes the provider of the place; with another provider or no account it says that the sending account is unknown. Outside such a focus `place_arrivals.recent_identity` looks through the 50 latest arrivals, only to find under which account I write; for my own wakes it takes any account. The room shows only that an answer was held or warned about. The latest receipt of each kind stays, masked, with the task that wrote the answer (`record_reply_safety`, `presence_reply_safety`), because it can quote private rules and words.

**Reports of delivery.** A connector may report through `/presence/delivery` what became of my words, and `presence_delivery.py` records it. Mode 1 is speech with a receipt, mode 0 speech whose author is not confirmed. The lookup by the connector's id works after a restart too, and refuses while it is unknown how much of the history has been imported. A receipt proves that the provider took the words and not that anybody read them. It never ends a turn and never chooses my words, and the host promises this to the connector (`presence_explicit_completion: 1` in `/identity`). A late report brings a warning, failures and uncertain ends become System facts, the same report counts once, and one that contradicts it is refused. Trying again, and the pauses between, belong to the connector's outbox. If only a report fails, nothing is sent again and nothing is held up (CREATING_SKILLS "Reporting actual Presence delivery").

### Private words to my human, and other works

From a place I can write to my human privately in Main with `send_user_message` and ask with `escalate`; the host ties both to the event they came from (`presence_owner_contact.py`). A repeat keeps the words as they were, and one that changes a field or whether I wait is refused. Without a key of its own a contact is recognised as a repeat only if it is tied to such an event. When the living turn takes up my human's reply, only the part of their words that belongs to the question counts as read by it. A root that acts on my human's authority alone asks in its own room, and a helper reports to its parent. A reply that comes while the turn makes its last look at its mail is put in order with that look.

If the reply comes after the turn has ended, or if I cite a reply in `start_task(destination="owner")`, ordinary work begins in Main or a Project with my human's exact words and their source; a late reply also carries a reference to the work that asked. Its tie to the place (`presence_binding_relation`) survives a Continue. By it the place may read and stop this work, but the final words do not go to the place. A note is another matter: any work may write one to any other that is listed, and the note is signed (§6.1 "Owner routing verbs").

Silent allows this private contact. Paused begins no new focus and still delivers a private contact that is owed.

Another task of mine may write to a running turn in a place with `forward_to_worker` (`peer_roster.independent_message_target`). There it is the word of a colleague and never my human's. If I want to speak in a place by myself, I use the tools of its connector.

**One speaker.** `conversation_lease.py` holds the locks of a conversation between processes, lends them and takes them back, and through the lent ones a Stop finds an author that waits. A focus acts as Consciousness: at its level of autonomy and within the money limit of its root, with no other limit on its tools. An author that was moved to a Project and still takes input also hears my human there, and the words are saved first. One that stayed in its place is reached with `tell_task`. One that is closed or cannot be read refuses and says why. The roster of works includes authors in other processes. Only words need the conversation; reading does not. If another turn holds it, my send is refused and names that turn, which is no promise that a note would reach it.

### Rooms and their records

`presence_bindings.conversation_key` is the one identity of a conversation, for its lock, its room and its receipts. It is made of the provider, the account, the conversation and the thread, and an empty thread is written `0`.

- `place_intake.py` decides about attention.
- `place_arrivals.py` holds what was heard or imported and the indexes of rooms and of deferred events. It also tells my own wakes and some Safety checks under which account I write in a place, from what arrived there lately. A page that wants the state of one account asks the connector (§3).
- `presence_history.py` imports older messages of a platform with the order and time in which they were sent (`source_order`). It includes those of the connected account and labels each as a participant's or that account's, never as my human's or mine. An import begins no work (CREATING_SKILLS).
- `loop_completion_schema.py` holds the ends a turn can choose, and `presence_finish` for saved schedules that know no other.
- `tool_effects.py` and `place_guard.py` know what a tool does and where (§13).
- `ouroboros/gateway/place_history.py` adds the recorded facts to rows of the history, among them `places.owner_confirmed_row` (CLIENT_CONTRACT "Places").

The row of an event never changes and keeps `chat_chain.source_row_id`; `dialogue_store` finds deferred events by the rows that guard against duplicates. `places.place_room_index` gives the latest arrivals and how many focuses live, or null if that is unknown. It loads no task for each arrival, and only `rooms` reads the details. A room known only from old records or from messages I sent may be missing. These indexes are built once, apart from those for evidence with an address (PERSISTENCE). What they say about imports and gaps is about the records here and not about the provider.

**Evidence with an address (§6.1).** An original stands before its revisions, and `previous_source_event_id` puts a revision after the event it names. This orders the evidence and changes none of its times. The reader of later words has a limit. When it cannot look up more revisions, it still joins the rows it has loaded and says that the reading is incomplete.

For my own wakes `consciousness_view.places_text` prints a note that the same author repeats word for word once and refers to it by number; notes that are only alike are printed whole. The import of old wake lists and the problems `/api/places` reports are in PERSISTENCE.

**Words that wait to be sent.** A message queued for a place keeps the connection it was made for, one for each target (`places.target_place`), and `place_guard.outbox_binding_facts` checks it again before the send. Disconnecting a place keeps these ties, so words meant for an old connection do not go out by a new one. Old holds on a whole account that was Silent or Paused stay in force as they were written, wildcards included (`places.outbox_place`). The Official Telegram connector fixes the direct chat that was admitted, for Safety and as `ctx.owner_dm_condition`, also in a child process, and `POST /presence/place` checks it again.

### Linked Ouroboros

A linked Ouroboros is another installation, connected here as a place of the built-in connector `ouroboros`. It is an agent and never my human, also if it belongs to them. My human sets two facts about it, on the page, on its card or in the terminal (`cli_peer.py`): `mine`, that it is theirs, and `may_start`, that its letters may begin paid work here. `peer_links.py` applies them.

Installations on one computer exchange letters over loopback. Between two computers letters go through SSH, and the side that connects holds the session (`peer_ssh_manager.py`, §9). They arrive at a listener of their own, the **letters door** (`peer_door.py`), which knows only the letter routes and the introduction, so the key of a link never opens my interface. The door is not offered under WSL1. On Windows it listens on a loopback port and needs OpenSSH 7.7 or newer. **Connected** means that both ways have been checked within one session (CLIENT_CONTRACT §11).

**Pause.** Pausing a link stops ordinary letters and keeps the channel open, for a Stop and for reading back the state alone, because a Stop of work that was accepted must still get through. The channel opens at each start of the app unless a Panic holds.

**When the other side is away.** An ordinary message between computers waits in `peer_channel_queue.py` and is sent when the link wakes or its time comes (§5). Work letters and questions about them do not wait: they are refused before anything is sent, and their author decides anew. A reply that was settled is delivered even if the tree of its work is stopped afterwards.

**What a letter may do here.** With Consciousness Off I still take work from a link and hear its messages. Only new assignments are held, by one rule that the door, the place and the wording of the switch share (`presence_admission.assignment_hold`): while a Panic holds, or while the record of a Panic or its receipt cannot be read. The state a clock shows in passing decides nothing.

**What I say to it.** Each text that goes out by my own choice passes the Safety check in exactly the words that leave (`admit_words`), and the controls and the grounds for speaking are read again just before. An open question or a settled answer reads its own receipt, and reading sends nothing again.

### A Windows computer as the host

A Windows computer that takes connections invites with version 3 of the link (`peer_channel_tls.py`, set up from the host's own shell). Another account on the same computer could listen on a loopback port, so this link speaks TLS 1.3 and knows the door by its certificate. A return port (`-R`) is used only after three proofs: the messages of the session came in order, the listener is on `127.0.0.1` alone, and the pinned check succeeded. If the door comes back on another port under the same certificate, the other side follows it with `link door`; another certificate stops the link.

**Setup.** For this Windows needs its OpenSSH server, and Settings → Host computer sets it up in one step with administrator rights (`state/win_hosting.json`). A server that somebody else set up is left as it is: its service, its configuration and its firewall rule are not touched. Hosting also makes the app start when my human signs in.

A server that Ouroboros installs first starts only after `Get-SshExposure` has found port 22 to itself and nothing in the effective policy of Windows Firewall that lets it in from public networks. If this cannot be read or judged, the server stays stopped, and the page names the step that is left. Another firewall product, later rules and address translation are outside this check.

**Approval.** A change runs only after my human approved its preview. The server writes the preview, and the approval counts once and only for the state it describes. It is given in the native dialog of the desktop app, over a private channel to the launcher (`win_hosting_consent.py`). For the SSH keys of an ordinary account and for the passkeys themselves (`remote_scope`, read again at the press; if it is unknown, it does not count) it can also be given with a passkey that has been added before (`win_hosting_passkeys.py`, python-fido2). The passkey needs the exact https address of the page and has to check the person. A browser elsewhere never approves the switch, Setup, Undo or a change that needs administrator rights. The first passkey needs the approval of the desktop app. Removing one is approved in the same way and leaves none of its unused approvals behind.

**Key files.** Every line that is not added or removed stays byte for byte. A key that I added to an ordinary account can be removed alone, without Undo (`win_hosting_keys.py`). A removal takes the one line that a record owns, and the record forgets it first, so a repeat never takes an equal line of somebody else. The checksums of the file before and after are noted, so a removal that broke off can be confirmed or put back and is never guessed. A UTF-16 file, a file that other accounts may change and one that would exceed 1 MiB are refused. One writer works at a time (`.ouroboros-keys.lock` beside the file).

**Undo and Copy.** Undo touches a firewall rule only if its recorded scope, Enabled and Profile are unchanged; a rule without a record is left and named in the preview. The commands to copy stop before any change if the server, its settings or the administrators' key file are not as they were when the commands were made. After a block that installs the server or edits `sshd_config`, the block for the key comes only with a fresh Copy.

An existing file is replaced through a temporary one. No step with administrator rights begins while the result of an earlier one is unread or not recorded (`earlier_result_pending`). A script that ran and left no result counts neither as done nor as failed, and my human settles it. Each result is recorded once, and a key file that was replaced but could not be read back counts as changed.

### Live meeting peers

From a connected place I can join a live meeting (`presence_call.py`). The invitation is captured and admitted like any arrival, and then the call runs as a Live Conversation (§13), under `PROACTIVE_TURNS`. A call is speech, so the place must be Active, the kind of event must be on its list (for a bot's event only if `from_bot` is named there), Consciousness must be on and not set to Advises, and there must be allowance left.

A skill opens such a call with the grants `presence` and `call_peer`. The attachment is tied to the digest of the skill's token and to the directions of sound that were granted.

If a call fails early, the outcome is settled against a Stop that came at the same time. The participants may miss `call_start_failed`: it is a neutral notice and no proof that something was saved. A failure that was saved shows as one System line, and its details stay in the result for my human.

Captions from outside are kept as observations of the one who spoke, with their corrections, and what was played refers to the original. My own words begin as `authored`. They become `delivered` only when the reply has ended and one participant's client reports that it played the whole of it (`meeting_playback`, with the participant's id), also after that participant came back.
