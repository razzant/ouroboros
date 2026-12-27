---
name: live_conversation
description: Talk with Ouroboros using this room's ordinary memory, tools and controls.
version: 0.1.66
type: extension
runtime: python3
entry: plugin.py
plugin_api:
  version: "2.2"
  capabilities: [register_live_conversation, register_route, register_settings_section]
permissions: [live_conversation, route, widget, page_module]
contributes:
  - id: call
    provides: conversation
    runtime: client
    label: Live Conversation
    destination: host
    render: {kind: host, entry: ui/index.js}
---

Calls (beta) are off by default. First-run setup ticks a recommended voice engine
only when its matching API key is configured; you can change the tick yourself.
If an engine is missing, search for its provider (Gemini, Grok or OpenAI) in
Extensions → Browse and install its voice skill. Enable it in Extensions → Skills,
allowing the skill's requested keys and permissions if auto-grant is off. Add the
matching API key in Settings → Accounts and keys. Open Calls (beta) in
Settings → Voice and calls, choose the engine, then turn on Calls (beta).

Gemini Live and OpenAI Realtime are not available in Russia or Belarus. Having a
key does not turn on calls; an unavailable selection is never replaced. The
selected catalog supplies models, voices, supported controls, privacy and
memory-window facts. Call instructions and engine choices apply to the next call.
Microphone, speaker, camera and echo/noise/gain choices stay on this client and apply live.
On a slow upload the voice comes first: a shown screen or camera reaches the voice smaller, or pauses, so speech does not wait behind it. The call says "Screen reduced · slow upload" or "Screen paused · slow upload", the voice is told, and the full picture returns when the line allows.
Leaving the settings form ends a short device test. It does not end a call.

Talk occupies Send while the composer is empty. Text or a file restores Send;
empty Enter never starts a call. Dictation is hidden during the call. Keyboard
returns to the same draft. Hidden rooms and documents keep the call where the
platform allows. End, ordinary Stop, Panic, feature/provider unload, pagehide,
device loss and confirmed Calls-off end it. End also withdraws a replacement
that has not started serving; accounting can finish after its socket closes.
Failed config reads keep the call.

The model reasons over the ordinary selected context and calls ordinary tools.
The host owns memory, canonical roles and history, authority, money and device
leases. Each engine owns its physical wire layout, captions, usage and renewal.
The ordinary shared spending limit is the only money limit; there is no call
time cap or per-call reserve. The driver uses only LiveHost, greets once through
Respond, and renews at a quiet boundary. Its call-local tools remember BCP-47
recognition languages per owner/Presence binding and end after goodbye playback.
A session that offers `update_languages` takes a newly recorded list in place
and its tool result says what recognition took (on OpenAI a code the transcriber
refuses is answered once with detection, which the result says too); one whose
setup could not take the list it opened with names what recognition holds instead
in `recognition_held` (`()` for detection), which the call records beside the
unchanged list (any fresh connection would answer it the same, so the list waits
for none); one that declares
`languages_take_effect = "next_connection"` gets no renewal for it: the list waits
for its next fresh connection or call, and a native resume keeps the recognition
its session holds. Otherwise, or when the engine refuses an update or it
is withdrawn unsent, a renewal at the next quiet moment applies the list; an
update written and never acknowledged switches to a fresh connection at once
(the withheld-result refit), since everything behind it waits on that socket.
Later calls start with the recorded list.
The engine-neutral Live calls instructions belong to this feature and precede
the owner's call instructions on every connection. In an owner call, the voice
can start ordinary work on the room's configured local model without a helper
row, or choose an exact executor from Available subagents. Speech stays on the
selected voice engine.
Long work on that model can take minutes; the voice gives no fixed wait.

With providers declaring silent context updates, fresh renewals prepare the next
fitted connection while this one keeps listening; older providers renew sequentially.
At a quiet moment the call switches with new canonical facts intact and no second
greeting. A transport loss without a native handle continues from a fresh fit;
provider refusals still end typed, and repeated unanswered drops remain bounded.

An unopened replacement uses one ordinary direct-turn wait for proven spending
contention, even across refits. Expiry admits no open and keeps only a freshly
checked serving line. A promised tool catalog or language list can try again
after the next answer. An opened successor buffers events and meters time at its
captured tariff into the shared limit without a new time bound. The switch checks
current options and account scope. A failed candidate does not force a switch;
room mail keeps its answer opportunity, and an interrupted or completed answer
proves the connection.

Fresh candidates use the shared transcript remedies before the final physical window cut: oldest whole rows of any kind move to exact checkpoint addresses; core, assignment, notes, newest owner turn and current tail stay. A failed speculative fit keeps the serving connection, which then takes what is owed: a result too large for its room as its saved range view, else whole; an earlier connection's batch as one host fact. The host's estimate never ends a call; the engine's refusal of a write does. Another fit is asked after that release, only when a successor could be smaller (an authored view, a newly cuttable exchange, fewer declarations, a larger window). In the fresh call projection, owner Nano batches more than four images to two; Max/Low keep the ten-to-five batch. Canonical call images stay intact during preparation; adoption and call end apply the same floor only to images with exact saved paths. Pixels already in the fitted prefix are not sent twice. Earlier same-source frames are captioned by the fresh engine projection; canonical originals remain readable.

Held notes and linked words reach a call like any other host context: a fresh opening prices them in
its own fit, and a delayed context delivery first asks the host which of them still stand
(`LiveHost.standing_context_rows`), so a row no engine took whose link is no longer heard is never written.
Spoken output counts as heard only on a positive, duration-bound playback report from the owner's peer, or the
meeting peer of a call a skill opened; the caption names the one peer whose own reports covered the whole audio
(`played_by`, `played_peer`: that peer's own report at the item's exact length, or its page's rendered
`played_samples` equal to every sample the hub sent that connection for the item from its first chunk, unflushed
and bound to it; a report floored short of it, or the greatest of several peers', only paces the call and leaves
the words unconfirmed) only once the answer's terminal receipt proved it completed whole; a call a skill opened
holds a played caption until that receipt.
Proof that comes after the caption was written (a reconnect wrote it unconfirmed, the receipt or the meeting
reported later) follows once, on any connection. That proof or a recognition correction is a later version
beside the first row, never a new owner message. A corrected meeting caption keeps the recorded speaker.
A continued, cut-short or interrupted answer is never confirmed, and a report says the audio played, not that
anyone understood it. A write whose fate is unknown is never repeated: a native resume after it asks once for an
answer still owed, without claiming what that conversation holds.
