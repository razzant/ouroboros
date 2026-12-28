# 12.1 Places, Linked Ouroboros and Meetings

My human connects me to outside chats, called places (`places.py`), by letters to other Ouroboros, and to live meetings. A connector reports what happened and who spoke; I judge. A Silent place can wake me too, but I send nothing there. Only an account that my human confirmed speaks for them.

What is unknown is recorded as unknown. As a rule it is neither silence nor consent, and it is no reason to send something again.

### A place and its states

A **place** is a conversation, or all conversations of one account, connected through a connector, a skill for a messenger or another service. My human changes places on the Circles page, I with `configure_presence`.

| State | An event of a kind on its list | What I send there | Who sets it |
|---|---|---|---|
| **Active** | can wake me | what I choose | only my human: on the page, in Main, or by words of theirs that I cite |
| **Silent** | can wake me | nothing | my human or I |
| **Paused** | does not wake me | nothing | my human or I |

A place connected in the app or by me starts Silent, because my human may want me to listen first. One imported from an older version starts Active, or Paused if it was switched off, and the place of a linked Ouroboros starts Paused until my human confirms the link. In a Silent or Paused place the host refuses every connector call that would write, react or change something, whichever work of mine makes it, and such calls to an unknown place that may be this one. It cannot refuse what goes around the connector, such as a script or a browser. Disconnecting removes my human's choices for the place and keeps the history of its room.

**Whose words are my human's.** Only my human can confirm an account as their own. As a rule this counts in every place of the same connector and connected account, and withdrawing it works at once, also for earlier messages, except in a turn that has read them. What I post under their account through an outside tool server can still read as theirs. A sender whom the provider reports as unverified never counts as them, nor does a program that its connector marks as one (`origin: machine`). If the connector does not say whether a sender is verified, the sender counts as verified. Nothing an unverified sender writes can be cited as my human's order, and the Safety check is told who asks.

**What can wake me** is a list of kinds of event for each place, such as `review_requested`. A kind is a fact that the connector reports. The host never reads the words; judging them is up to me.

Code: `places.py`, `gateway/places_api.py`, `places_migration.py`, `place_projection.py` (why a place is quiet), `place_words_history.py` (replaced notes), `own_sends.py`.

### What happens to an arrival

1. **It is checked and saved.** The message and its files are recorded in the room before anything is decided, so a Paused place or an empty budget loses no message. An event for a place that is not connected, or with a file from outside the skill's own state folder, is refused and not recorded. A connector whose people wait for room can have their messages saved first and ask for the turns later. So nobody waits unseen by my human or by my other work, and the turn that begins at last can start by reading what its person has written meanwhile.
2. **Four cases end here.** The event is only recorded, reaches no running work and does not come back later, if the place is Paused, Consciousness is Off (work letters of a linked Ouroboros are an exception), a Panic is in force, or it came from the account I write under, unless that is my human's own.
3. **Work that is already there may take it.** One **author** at a time speaks in a conversation, and a new event goes to that author, or else as a rule to the one unfinished work that still reads this conversation. It arrives as a message, without my human's authority unless it is theirs. The host gives no event to two receivers.
4. **Otherwise a new turn may begin,** but not if it needs paid requests and the total budget is spent or, as a rule, if the kind is not on the list. If the day's allowance is spent or the ledger cannot be read, the connector is asked to send it again later.
5. **The connector gets a neutral answer:** wait, try again or let the event go.

A reaction to a message is only context and starts nothing.

Code: `gateway/host_service_places.py`, `presence_admission.py`, `presence_events.py`, `place_intake.py`, `conversation_lease.py`.

### A turn in a place

As a rule the turn runs in a worker for conversations, and `OUROBOROS_PRESENCE_MAX_ACTIVE` limits how many run at once. It has the autonomy level of Consciousness and all my usual tools, and may spend what is left of the day's allowance, at most the limit of one task. If another turn holds the conversation, my words there are refused.

**A busy store does not end a turn.** If another writer holds it when a model call is about to leave, the turn waits, because nobody in the outside chat could press Resume. Stop, Pause and the turn's deadlines still end it. A turn that meets it before its running record is written leaves the event as it was, to come again.

**Nothing is done twice.** A turn records its event before acting. A resend joins the turn or gets its saved outcome. I reject it if the final record cannot identify the event. Once started, a turn may run again only on proof that no model was reached and nothing was done. A route with an API key never gives that proof.

**After a restart on purpose** a text turn goes on from its last saved step and reads what has come in since. Quit, a crash and Panic end it, because nobody in the outside chat could press Resume; a turn that my human moved to a Project waits there for Resume. A call never comes back. If a turn is lost, its record names what is unknown, and a gap there proves neither silence nor that nothing was done.

Code: `presence_carrier.py`, `presence_runner.py`, `presence_recovery.py`, `conversation_lease.py`, `gateway/host_service_places.py` (`GET /presence/work/{work_ref}`).

### Waiting without blocking the conversation

While a turn waits for its reviewers or for my human's private answer, it can lend the conversation to others, if none of its tools, processes or services still runs. When the wait is over, it takes the conversation back and reads what was said meanwhile. If Consciousness was switched off, it ends without another request. A Stop ends the wait at once. Silence on a question is not consent. A turn cannot sleep or go to the background. One moved to a Project can pause for lack of money, and after my human's Resume it spends the Project's budget.

Code: `presence_continuation.py`, `presence_carrier.py`, `presence_observations.py` (messages that a connector still holds).

### What I am shown and how I answer

Among other things I see what the connector observed, the thread, the notes of the place and of its circle (a group of places on the Circles page) with their authors, the open work and how my words reach this place.

**Work for my human.** A work or schedule that I begin from a place counts as my human's only if I cite their exact words, the button they pressed or their message (`owner_words`). Otherwise it is my own. When Consciousness goes off, work begun on their words goes on, and Main names it with those words.

**Ending a turn.** `finish_task` ends it with words or in silence.

- If the connector declares a tool that sends into one conversation only, people hear only what I send with it. The text of `finish_task` is then a record for my human and me, so that a report to them never lands in somebody's thread.
- Without such a tool the text of `finish_task` is the turn's answer; a scheduled run never answers this way. The Safety check sees it first, and an objection brings it back to me.

The answer is held back if the place is disconnected, if it or another one reached is Silent or Paused, or if the turn began while Consciousness was set to Advises. My human sees one line about it in the room, and it is not sent later, even if the place becomes Active.

**Writing in another place.** The notes for that place come with my first call that names it. If that call already sends, they come too late.

**Delivery.** A connector may report what became of my words. A receipt proves that the provider took them, not that anybody read them. Before a queued message leaves, the connector has the host check its place and the connection it was written for, so that it never goes through a new one.

Code: `presence_context.py`, `prompts/FOCUS.md`, `place_reply.py`, `presence_delivery.py`, `place_guard.py`, `tool_effects.py`, `owner_citation.py`.

### Private words to my human, and other works

From a place I write to my human privately with `send_user_message(destination="main")` and ask with `escalate`. This is allowed from a Silent place too. If the reply comes after the turn has ended, ordinary work starts from it in Main or a Project, and its final words do not go to the place. Another work of mine can write to the turn as a colleague (`forward_to_worker`), never as my human.

Code: `presence_owner_contact.py`.

### Rooms and their records

Provider, account, conversation and thread together identify a room. An event's row is never rewritten; later decisions about it are kept beside it. Imported older messages start no work and never count as my human's or mine.

Code: `presence_bindings.py`, `place_arrivals.py`, `presence_history.py`, `loop_completion_schema.py`, `gateway/place_history.py`.

### Linked Ouroboros

A linked Ouroboros is another installation, connected as a place. It is an agent and never my human, even if it belongs to them. My human decides two things about it: `mine`, set with the link, without which nothing new it sends is accepted here, and `may_start`, which lets its letters start paid work here; an ordinary message can wake me without it. No letter passes here until my human has confirmed the code of the link.

**Letters** are messages, orders for work and answers. On one computer they travel over loopback, between two through SSH. Those from another computer arrive at the **letters door**, a separate listener that serves only letters and introductions, so a link's key never opens my interface.

With `may_start` a work letter starts work even with Consciousness Off; a message is then only recorded. A Panic, or a record of one that cannot be read, holds the work letter back, and so does a place that is not Active. The Safety check, if on, reads every text for the other side in exactly the words sent. While the other side is away, ordinary messages wait (on one computer I send them again, `retry_of`); a work letter, or an answer to a question about one, is refused at once. Pausing a link stops ordinary letters, but a Stop and reading the state still pass.

On Windows the letters door without encryption is a port that another account could take over to receive my letters. So its listener closes only after every `ssh.exe` that delivers to it has provably ended; a change must keep this order.

Code: `peer_links.py`, `cli_peer.py`, `peer_ssh_manager.py`, `peer_door.py`, `peer_channel_queue.py`.

### A Windows computer that accepts connections

Another account on such a computer could listen on a loopback port. So a link to such a computer speaks TLS 1.3 and knows its letters door by the certificate; another certificate stops the link. §3.2 "Host computer" tells how Windows is set up and who approves a change.

Code: `peer_channel_tls.py`, `peer_remote_cli.py`.

### Live meeting peers

From a connected place I can join a live meeting as a Live Conversation (§13.1). A call is speech, so the place must be Active, and Consciousness on and not set to Advises. The invitation must be of a kind on the place's list (from a bot, `from_bot`), allowance must be left, Calls (beta) must be on, and the conversation and a slot must be free. The skill needs the grants `presence` and `call_peer`. Each utterance of mine counts as delivered only when nothing interrupted it and the meeting's client reports that it played the whole of it.

Code: `presence_call.py`, `call_peers.py`.
