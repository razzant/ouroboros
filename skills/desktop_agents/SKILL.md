---
name: desktop_agents
description: "Find the person's Claude Code, Codex, Cursor and Antigravity chats, read them, write a signed message into one of them and bring its answer back to the work that asked."
version: 1.1.7
type: extension
entry: plugin.py
plugin_api: "2.6"
runtime: python3
os: any
permissions: [tool, subprocess, net, fs, supervised_task, notify_owner, project_notice]
tools:
  - name: desktop_agents_list
    effect: read
  - name: desktop_agent_read
    effect: read
  - name: desktop_agent_send
    effect: message
    target: [program, session_id]
    text: message
    late_result: true
    description: "Puts one signed letter from Ouroboros into a chat the person already has in their own Claude Code, Codex, Cursor or Antigravity on this computer. For any other session_id it sends nothing."
    touches:
      - {conversation: cursor_send_now_for, effect: write, match: exact}   # the running turn a letter interrupts
  - name: desktop_agent_connect
    effect: write
    description: "Turns on, turns off or checks, on this computer, the Cursor hook or Antigravity sidecar that lets a letter reach the person's chats there."
when_to_use: "When the person asks Ouroboros to talk to or check on one of their own desktop agent chats, or to answer a note such a chat sent with `ouroboros chat send --from-agent`."
model_experience:
  what_model_sees: "Four tools: list chats, read a chat or a send, send a signed message (typed status, correlation_id, the reply when it came in time), and manage two optional connections."
  token_effect: "About 4,500 characters for all four tool descriptions and schemas when loaded. A history page shows whole turns and adds no earlier one past 12,000 characters of turn text; its latest turn shows whole however long."
---

# Desktop agents

A channel between Ouroboros and the agent chats the person already has open on this computer.
Every message starts with a visible header, `[Message from Ouroboros · room: … · ref: … · hop: …]`,
and a line saying it was not typed by the person (the owner chose a signature, not a permission
prompt). Answers come back as agent notes, never as the person's words. The host lists each tool
under a longer callable name that ends in the name used here; a result that tells you to call a
tool spells that callable name. For `ok: false`, read `status`, `detail` and any `settings_changed`:
an unconfirmed send may still have arrived, and a partial setup may already have changed a file.

- **Pick the chat exactly.** Use `desktop_agents_list` with the folder if known. Its per-program
  pages carry routing facts only (`installed`, `bridge_status`, per chat `send_capable` and
  `next_turn_capable`) — never a promise that a reply will come. For a program with `next`,
  continue with `next.after` and that same program and folder (`next.call` gives the call); even
  an empty page may have a continuation when the search reached its bound. Use the full
  `session_id`, never a name or prefix. Claude Code refuses a first message if that ID belongs to
  two profiles, even if only one is running and the other has only history; its list entry then
  says `send_unavailable: session_in_two_profiles`. If the target is ambiguous, ask the person.
  `sent_unconfirmed` means the letter may still arrive, even if the chat no longer shows it.
  Read by `correlation_id`; do not resend or switch transports.
- **Read earlier turns.** `desktop_agent_read` shows a page of masked turns, each whole, from the end.
  Follow `earlier.next` with `before` to read further back, to the chat's first message. Unreadable records
  can appear as `gap`. Tool work is not shown. A question card the chat put to its person is one `card`
  turn where it was answered: its questions, options with their ids, and the answer as recorded (none while it
  is open or was dismissed). An earlier page that holds only the question says its answer may be on a later one.
  A Codex card shows its call id; the person's reply naming it is their next input.
  Claude Code input, also given while a turn ran, carries its recorded author: the person is `user`, another
  session's letter `peer` (with `from`), input with no author `unattributed`, and the program's own inserted
  rows (no author) `system`. Cursor's own messages in the user role are `system`, and an input it
  steered into a running turn has `steer`. Cursor's records carry no separate time (`at`): its input shows the
  program's own `<timestamp>` in its text.
  For a running Cursor chat see `running_turn_id` on a fresh read or listing.
- **Redirect work now.** Send while the agent can still change what it does. `delivery` defaults to
  `now`. In Cursor, if authorized to interrupt, include the fresh `running_turn_id` as
  `cursor_send_now_for` on the first call. Do not wait for the person to push a button. An idle
  Claude Code, Cursor or Antigravity chat can start a turn. Codex `now` needs a registered
  running turn. Choose `delivery: next_turn` only with prior authorization to defer (Codex queue
  or Cursor hook). Never use it as a retry for a failed `now` or merely because a chat looks idle.
  `current_turn_only: true` additionally rules out starting or interrupting a turn. The skill
  refuses it on a route that cannot bind the exact running turn.
- **Check what happened.** A transport receipt, `letter_taken`, `turn_effect` and `reply_status`
  answer different questions. `delivered_steered` confirms a handoff to the running turn. It does
  not prove the model acted on it. No individual reply is attributed to a shared turn. `unknown`
  is not proof of a take or of a failure. For a missed or uncertain correction, tell the person
  immediately what was or was not confirmed. For Claude Code and Antigravity, transport
  acceptance without a confirmed take by the end of the wait is `missed_now`, with
  `placement_status: sent_unconfirmed`. This does not prove deferral. A later take or answer
  changes the observed placement, not that earlier timing result. For Claude, a `separate`
  input after an observed busy turn also missed that turn, even if it gets its own answer.
  Watch the existing reference, never send another copy.
- **Answers.** `wait_sec` controls the reply wait after sending (default 25 s, within the
  tool's 120 s). Zero skips waiting for a reply, not the transport itself.
  An answer inside the wait returns in `late_answer.text` with a host reference, otherwise in
  `reply_text`. With a reference, the watcher checks that the host saved the report (`tool_result`);
  confirmation does not start another turn. The report holds up to 8,000 characters. Follow
  `reply_part.next` to read on, or use `desktop_agent_read` with `correlation_id` and `reply_offset`
  to page through the complete masked answer. Only the originating room can read it; work without
  a local room keeps its own letters. `reply_ambiguous` means attribution failed. A turn ending
  without text supplies no answer; a reply the skill cannot mask is withheld. Claude Code gives
  no separate answer to a letter absorbed into ongoing work. For a turn of its own, the watcher
  follows the letter through compaction and tool results. Several blocks can each say `end_turn`.
  A clean Stop hook report linked to the last block of a complete, numbered message can confirm
  the end even in a quiet chat (format observed with Claude Code 2.1.358, December 2026). Otherwise
  any answer with a message ID needs a distinct, linked next input. Closing the chat or a
  `last-prompt` record alone won't do. The watch expires after 24 hours. A watch started before 1.1.7
  may lack the link to a tool call and end as ambiguous after upgrade. If the last 4 MB before
  sending omit the earlier input and show no clear end, the watcher can also withhold the reply.
  History and previews withhold incomplete text to mask all its parts together. The watcher assumes
  an append-only log. It rechecks
  answer text and the read boundary, not every earlier link. Without a confirmed end, even history
  can show a gap until the next question in that chat. If timing matters, say which answer is
  unconfirmed; the text may already be visible in Claude Code. Recheck the same reference after
  the next turn starts. Never resend the letter.
- **Later answers.** With a reference the host's `POST /late_result` returns the answer to the work
  still reading, or after its ordinary end to a local reply turn in that room. If the host refuses
  the return or there was no reference, the watcher keeps the answer for reading and tries to leave
  one passive pointer in the same open Project or local Main. The pointer starts no turn and is not
  mirrored. `watched_until` gives the watch window. Its last look can still pick up a reply recorded
  while Ouroboros was asleep. The record says what that look could establish; a take observed after
  the watch ended does not change its outcome or renew it.
  Until that look, a Cursor chat holding a hook letter takes no new one.
- **Return address.** The signature gives the chat a command for a note it starts later. The note
  goes to the room that asked, whatever folder the chat works in: Main, or that Project by its id,
  even one with no folder or with a folder it shares. A closed or deleted Project refuses the note,
  which never moves to Main instead. A letter from any other room carries no command, since no note
  can reach that work: the chat still answers it in its own turn. The command names the installed
  CLI and the data folder that sent the letter, and uses that folder's verified local server,
  ignoring the receiving shell's defaults; if verification fails, nothing is sent. On Windows it
  carries that folder as UTF-8 hex and reads the message on standard input (`--text-file -`), even
  with an older packaged wrapper that does not pass along the caller's folder. The note names the
  program, its whole session id, the ref and hop it answers as its own claim; send back to that
  exact `session_id` with `reply_to_correlation_id`. The result's `reply_to.basis` says what backs
  that ref: `our_letter` (ours, to this chat), `other_chat` (ours, elsewhere) or `declared` (the
  note's claim, without verified delivery). A Claude Code follow-up uses only the canonical profile
  of the exact letter it answers, not the last letter to that ID. If that profile is unproven or its
  chat no longer runs, nothing is sent to a different profile. Without a matching record of ours, a
  claimed address is looked up like a first contact. A bare acknowledgement needs no answer.
- **First contact.** A chat that never got a letter, or got one without a command, can still write
  first, on its own initiative, with its own return address: `ouroboros chat send --from-agent
  "Build agent" --origin-program codex --origin-session "$SESSION_ID" --workspace "$PWD" -- "The
  checks passed."` (`--origin-program` is `claude_code`, `codex`, `cursor` or `antigravity`;
  `$SESSION_ID` is that chat's whole id). The note lands by folder, not as an automatic private
  reply: it goes to the open Project whose folder holds that workspace, else Main, and answers no
  letter. Its address is the chat's own claim: answer it only where `desktop_agents_list` shows a
  chat under that exact id.

## How each program is reached

| Program | Send now (default) | Explicit `next_turn` | Reads |
|---|---|---|---|
| Claude Code 2.1.321+ (Team/Enterprise 2.1.326+) | one `claude -p` in the session's own profile with the bundled one-shot mod `claude_mod/` (`--plugin-dir`, never installed), `--restricted`, only `SendMessage`, `dontAsk`, no session kept. It first asks `initialize` and submits the hidden command only if that lists it and the call was not stopped meanwhile, so a mod that did not load (mods turned off included) gets no input and no turn (`transport_unverified`); the hook answers the command itself with one `$.session.send` to the exact running session id, no model request. Claude Code documents that the receiving session reads such a message between tool calls during an active turn and starts a new turn with it when idle; `isDelivered: true` still means accepted at the recipient's queue (it may hold the message for its person), and only the transcript can prove absorption into running work (`delivered_steered`) or a separate reply — with no fixed time for any return until the turn's parts all confirm finished. A refusal is final (a `SendMessage` the session's own rules deny or ask about included), anything else uncertain and never resent; the chat's own sign-in failure is `auth_required`, never another account. An older CLI is `transport_unverified` (`claude_mods_unavailable`) | not offered | the session transcript |
| Codex | Offer to the registered running turn between tools. Without one, refuse immediately, including on idle. | `codex queue` once. Archived threads, finished `codex exec` runs and interrupted threads are refused. Windows requires native `codex.exe` because a `.cmd` wrapper cuts a multiline letter. | the thread rollout |
| Cursor 3.33+ | Same-user agent-host socket. Use Send Now on the exact busy turn when authorized to interrupt; omit the turn on idle. Windows has no socket route. | the Cursor hook; with a working socket the hook must already be connected | the selected chat's store, read-only, and the daemon's status |
| Antigravity | the `antigravity_sidecar` connection (added on first need by default, below) runs `agentapi send-message` once as an agent message, never `--as-user`: through Antigravity's own executable (`ANTIGRAVITY_AGENTAPI_EXE agentapi …`), else the `agentapi` wrapper on PATH or in Antigravity's folder. On Windows a `.cmd`/`.bat` wrapper would re-read the letter as commands: one on PATH gives way to the bundled `agentapi.exe`, a named one is `unsupported`. Only a confirmed receipt naming the exact chat and the whole letter is accepted; any other end after launch is `sent_unconfirmed`, and details carry codes, never the program's output. Only the `agentapi` launch carries this installation's process marker, from the watcher's grant, so Panic ends it; where Panic cannot read the marker (Windows, some macOS processes), it only refuses the next grant and a running launch ends at its own timeout. An update does not restart Antigravity. With the connection on, `status` and `verify` without a `session_id` report `reopen` for an older process or `busy` when the port accepted a connection but did not answer in time; a send or chat-specific check stops there, without changing settings. For `reopen`, follow the advice to refresh the copy with `enable` if needed, then ask the person to reopen Antigravity; for `busy`, check again later without reconnecting. A send goes only to the sidecar launch proven when its chat was chosen. The connection's `verify` with a `session_id` asks that launch, on the watcher's grant and only while the call may still act, whether the chat is a root chat: a proven root returns a `verification_ref` (no metadata), metadata naming a parent, another root or a depth is `not_a_root_chat`, anything else `root_unconfirmed`; a send carrying that reference is refused once Antigravity restarted the sidecar. A busy or unreadable pre-send state, or work appearing between the send position and our letter, leaves only a shared answer: the send can still report `letter_taken` with `turn_effect: unknown` and no reply attributed. The letter is ours only as the chat's `system` record of its exact text, and the answer is all the model's finished text after it, up to anyone else's input or, once the chat is idle, the end of the transcript, which is read whole within a bound. An empty chat is `session_not_started` | not offered | conversation summaries and transcript |

**Claude Code delivery.** The recipient's [inbound controls](https://code.claude.com/docs/en/cross-session-messaging#control-inbound-messages)
apply. By default a session that bypasses permission prompts holds messages from a sender such as
this one that does not. Desktop cannot show the approval dialog; a default-held message can expire
unread. Explicit holds and refusals stand. Never alter either session's permissions to deliver a letter.

**Antigravity replies.** A long letter can lose its middle in the short transcript. The watcher checks
the same step and time in that chat's full log, including the exact cut and the whole letter's digest.
If the full row is missing, receipt stays unconfirmed. Never resend on that evidence. Only the short
transcript orders inputs and answers. In a chat idle after a finished response, the watcher recognizes one
exact restart notice immediately after the signed letter (the format recorded by Antigravity 2.41.1). It
requires consecutive steps from that previous response through the reply. Other inputs end the reply window.
If the transcript rotates before the letter, an ordinary answer can still come back when the new file starts
with the exact letter at the expected step. A gap during a read rules out a separate answer.
Antigravity publishes its idle status separately from the transcript. A completed fragment can look like the
end of a turn if the status lags or a restart interrupts the turn. For a consequential reply, check the chat
history for later text or resumed work.

**Cursor delivery.** Use the full chat ID. The socket path uses no client identity, attachment or window.

- If the chat became busy after the lookup, `session_busy` means **nothing sent**. When authorized,
  use the returned `running_turn_id` or get the exact turn from a fresh read and send immediately.
  If no single turn can be identified, report that the correction did not go out.
  If `queued_turns` is present, Send Now is unavailable while those other turns are queued;
  report the blocked correction rather than adding another item to the queue.
  `held_by_recipient` means Cursor awaits input or holds earlier work it could resume with this
  letter. An archived chat is closed.
- **Only if authorized to interrupt this chat**, pass the fresh ID as `cursor_send_now_for`. This
  asks for Send Now, not delivery inside that turn. Cursor can stop commands midway. The check
  that the same turn still runs alone is local: if the turn changes right after it, Cursor could
  stop its successor. If that risk is unacceptable, do not use this option. Do not combine it with
  `current_turn_only` or `next_turn`. Report a confirmed interruption and any missed urgent
  correction immediately. If the outcome is unclear, say so and check by reference; never try a
  second route.
- An open letter normally blocks a second one. Send Now can address the exact running turn named
  by an earlier ordinary `QUEUE` receipt or the confirmed running successor of a previous
  interruption. An unknown result does not qualify. Neither route advances an old queue entry. If Cursor stops a
  turn, it can carry its input into a later one; wait for evidence that the old input was carried
  or superseded. If evidence stays incomplete, a letter can hold the chat for the 24-hour watch,
  until its final check. A sender lost mid-send leaves an `unknown` record instead; that hold
  lasts to the original deadline. Neither expiry permits a resend.
- The socket repeats the saved model choice (`modelId`, `maxMode`, parameter IDs and values);
  omitting it can reset the choice. `model_default: true` means there was no saved choice and
  Cursor picks its default. Unsent picker changes and the key Cursor will use are not visible.
- The receipt (`delivered_as`) records **how Cursor accepted the request**. `INTERRUPTED` concerns
  the previous work. `STEERED` combines the input with ongoing work; a shared answer is withheld
  (`delivered_steered`). `QUEUE` alone does not mean the letter still waits. A fresh read looks
  for the exact running or queued turn, held input and the signed letter itself. If no evidence
  remains, the outcome is unconfirmed, even if the chat reports a failure. `letter_taken` does not
  prove completion. `queued_held` can mean the chat took the letter and now needs input; the send
  then reports `missed_now` when nothing proves the letter reached a turn. Check `observed`,
  `observed_why` and `last_error`. `expired` ends observation; it does not establish failure. A
  timeout an older version called a failure keeps that label as `historical_status`, not a current
  verdict. Only a completed run on the letter alone can supply an answer; older answers without
  this proof stay in history but are not returned or announced. Look at the latest turn for
  context, including any other inputs. For a long Cursor reply the watcher checks up to 1,024
  new prompt records per look. It rechecks the saved range before continuing. If that requires
  more than 4,096 records or 32 MiB of message bodies, attribution can end as `reply_ambiguous`.
  The last look at expiry is also bounded. Read the chat for context; do not resend the letter.
- An OS or daemon access refusal ends the attempt. A socket proven absent, an interface this daemon lacks
  (schema mismatch, `unimplemented`, `invalid_argument` or a bare HTTP 404) or Windows (its daemon listens
  on a named pipe) means a `now` letter cannot use the socket and nothing is sent; only an explicit
  `next_turn` goes with the Cursor hook. No send switches roads by itself. Send Now has no hook fallback.

**Codex delivery.** On macOS and Linux with a privately controlled data path, the person can
[configure a local receiver and review its two hooks and tool](codex_receiver/README.md).
Ouroboros does not change Codex settings. Without a signal from `PreModelRequest` in the
selected turn, the watcher refuses the offer. This signal alone does not establish that
`PostToolUse` and `read_letter` are available. After a supported tool completes, the hook can
announce an offer to that turn. The notice contains no letter text and grants no authority.
Only a separate `read_letter` by the addressed turn consumes the offer. The receiver acknowledges
writing its tool result, not the model's reading or response. Codex may retain that result
as context. Its own approval and memory settings apply. An offer can outlast the sender's
`wait_sec`. `offered_current_turn` means that the watcher is still offering the letter to
that turn, not that Codex took it. Check the same reference; no manual advance is needed.
The watcher keeps the text in memory only, up to `watched_until` (24 hours). It rechecks
the original turn and permissions before release. A stopped origin, a new turn, Off, Panic
or a watcher restart prevents an unclaimed release. Loss of an acknowledgment after a
possible release leaves the outcome unknown. A later receipt can leave a passive timing
notice in the sending room; it contains no letter text or answer. If the sender exits between
acknowledging that notice inline and the host saving the result, the room can miss both.
The outbox retains the outcome. Never infer that the letter was unsent from a missing notice.
An offer cannot interrupt a command or reach a turn without another supported tool boundary.
Never move the letter to a later turn. An unconfirmed handoff is not a reason to resend.

An idle rollout cannot tell whether the app still has the thread loaded or will accept the next
letter first. `now` never calls `codex queue`. Report a missed correction right away. Do not
ask the person to advance a queue entry, delete it, or send another copy.

`transport: codex_queue` in the listing describes `delivery: next_turn` only. If still queued,
tell the person immediately which chat is waiting. The CLI receipt reports
`native_message_id` and `initial_thread_state`: busy (a turn was running), idle (the person may
still have to open the thread), or unknown at the check before sending. These facts remain in the
result if the letter is taken during the wait. Nothing here observes which thread a running Codex
holds, so `queued_next_turn` may wait until the person opens the thread and no time is promised;
this queue never puts a letter into a turn already running.

While a possibly queued letter is retained, a second queue submission fails, even from another
room. A confirmed queue entry allows a correction to an exact active turn only if the stored
body digest proves the text differs. Older queue receipts may not have that digest.
Conversely, while a live offer is still unclaimed, a separate letter with different text can
be explicitly deferred. Neither exception applies to an in-flight handoff. If a one-use handoff
ends without an acknowledgment, different text can pass once the addressed turn is proved
complete, a different turn is verified, or the offer expires. Do not repeat the uncertain message.
Check its reference in its sending room.
For a native queue entry, a missing receipt, Stop or the end of the watch does not clear the hold.
The rollout's native record of the exact input clears
it, even if the person steered it into another turn. Each send makes only a bounded check for a
take, resuming from the position already checked; that check never reopens the search for an
answer. See **State** for retention.

Only return the final text of a turn started on that letter alone. The rollout must show a
matching start and end, a queue trigger when given, and the exact input (Desktop `UserMessage` or
CLI `user_message`). A copy in model history alone is insufficient. A concurrent offer of another
letter to the same turn leaves `attribution_pending` until its outcome is known. A possible take,
mixed input, missing proof or a gap in that turn gives `reply_ambiguous`. The send and the sending room's read report
`letter_taken: true` when the rollout proves the letter was taken, even if no answer can be tied
to it. After an ambiguous, interrupted or expired watch, an ordinary read in that room checks up
to one more rollout window from a confirmed position for the take alone: it does not save progress
or look for an answer. `check_reply: false` skips this check and shows only saved correlation
facts. Do not resend the letter. Older attributed answers without proof stay in the record's
history; this version does not return them as replies or announce them.

Never used: `claude --resume`, `codex exec resume`, `agy /resume`, Cursor's desktop bridge (it
clears the composer draft), screen control of any app, or writes into the person's repositories.
Codex queued input and Cursor letters use the chat's ordinary input: the chat keeps its own
sandbox, tools and approvals, and the letter grants nothing. Windows runs the same portable code
(the Cursor hook through PowerShell); it has not been tried live there.

## Connections to other programs' settings

`cursor_hooks` adds this installation's `stop` entry to `~/.cursor/hooks.json`;
`antigravity_sidecar` registers `~/.gemini/config/sidecars/ouroboros-bridge/` and enables it in
`~/.gemini/config/config.json`. Both run copies of the hooks kept in the skill's state directory,
so an update never strands them, with this host's own Python (the packaged runtime or a
development venv; on Windows its console `python.exe`) started isolated (`-I`); that interpreter
is checked to start and import what the hooks need before any other program's file is written,
else the connection is declined. A Cursor `now` send never changes settings. The Antigravity
sidecar can be added on first need. The Cursor hook can be added on first use only for explicit
`next_turn` on Windows or when the socket is proven absent. Both require
the owner's `auto_connect` setting. With a responding socket, even an incompatible one, use `desktop_agent_connect` to enable
the hook only at the person's request. The same tool can disconnect either. Only this installation's own
entry is written, a file changed meanwhile or reached through a symbolic link is left alone, and
the first change keeps a private byte copy (`*.ouroboros-backup`, never overwritten). A
replacement keeps permission bits, not extended ACLs. An edit by another program between the last
comparison and replacement can still be lost. A change is announced once in the asking Project or
Main; its key and room are recorded with the change and the file's bytes before and after it,
right before the file is replaced, so a change whose notice a stopped process never wrote down is
announced at the next start only if the file shows it was made; one that cannot be read then
stays owed until it can. For work without a local room, Main gets only the settings notice. It
says what changed and how to disconnect. File and copy details stay in the send result's
`settings_changed` or the connection result's `changes`. If the host cannot confirm a notice or
an answer pointer, the watcher tries that same line and key again in the original room; it
neither changes the setting again nor sends a new letter, even after restarting. A closed or
reopened Project does not get the old notice, and the line does not move to Main.
`desktop_agent_connect` shows, enables, disables or verifies each (`status`/`verify` only read);
`disable` removes only this installation's unchanged entries, withdraws the letters still waiting
for that connection (a hook letter no hook took, a sidecar letter not granted), refuses every
later grant and stays the person's choice until `enable`. While `settings.json` cannot be read,
nothing connects by itself and no new choice replaces it. Disabling the Cursor hook leaves the
socket available. Turning the skill Off leaves its entries unused. While another program may
still run the skill's script, Skills refuses uninstall or delete and Settings refuses Reset all
data. Ask Ouroboros to disconnect that program while the skill is on, or remove its entry from
the named settings file, then retry. A connection made after Reset was confirmed stops Reset
before clearing data. While Reset is interrupted the skill cannot run: remove the entry by hand
and confirm Reset again. If the refusal names another home, start Ouroboros with that home to
check and disconnect the entry.

The Cursor hook hands a waiting letter over as the follow-up of a completed turn and then keeps
only that follow-up's stop, never words of any turn; the watcher takes an answer only when that
stop shows the follow-up completed and the chat's own store shows the turn whose input is exactly
the letter, not recorded as failed or interrupted, and then only its final words. On either path
a temporarily unreadable store is checked again, as is a running turn. Otherwise it stays
`reply_ambiguous`, and the chat can still answer by the command in the letter, if it has one.
A Cursor hook or Antigravity sidecar waits three seconds for an answer. From connection acceptance
the watcher has 2.5 seconds to check a grant and start committing it. In the last half second it
can still refuse, but can say yes only to a recorded Antigravity send after checking the sending
work, registration and skill again. It checks Panic before every yes. A sidecar refusal before
launch means nothing was sent, even if the watcher recorded a grant but its reply was lost.
A sidecar grant cannot be reused.
At grant time the originating work must still take its answer, as for `POST /late_result`:
Pause or an unreadable work keeps a Cursor letter waiting (a sidecar send ends unsent);
Stop, failure, a passed deadline, Panic or a closed room withdraw it; an ordinarily finished work
still gets it. A chat holds one
waiting letter at a time: a second send to it fails until the first is taken or withdrawn (one
whose work is gone is withdrawn first). Hook and sidecar hand a letter over only after the
running watcher grants it for the current epoch (a loopback port and per-epoch secret in the
owner-only `authority.json`; each side proves the secret without sending it, and the sidecar
proves its own the same way before a letter reaches it); Panic, Off, unload or a restart closes
the epoch and withdraws its pending handovers (a Codex queue entry already accepted is not
recalled). A cancelled watcher grants nothing further and cleanup withdraws only letters from its
own epoch.

## State

In the skill's state directory: `correlations.sqlite` (what was sent where, its delivery mode and
its answer; a send interrupted mid-transport becomes `unknown` and is never resent),
`pending.flag`, `cursor_inbox/`, `codex-inbox/` (temporary sockets, no stored letters),
`entry/` (the hook copies), `registrations.json` (this
installation's entries), `connect.lock` (connection changes one at a time), `authority.json`,
`settings.json` and `antigravity_bridge.json` (the running sidecar's port, secret and protocol
version).

Terminal records are eligible for cleanup 30 days after their last change. A Codex reply still
under observation retains possible steer evidence for the thread. Looking for a take does
not renew that time. The Codex queue hold lasts until the rollout proves the take or cleanup
removes the record; cleanup does not cancel a message or show that Codex dropped it.
