---
name: grok_realtime
description: xAI Grok Voice provider for Live Conversation.
version: 0.1.24
type: extension
runtime: python3
entry: plugin.py
plugin_api:
  version: "2.1"
  capabilities: [register_realtime_provider]
permissions: [realtime_provider, net, read_settings]
env_from_settings: [XAI_API_KEY]
secret_fields:
  apiKey: XAI_API_KEY
---

Registers `grok_realtime:grok` for ordinary host-selected context and tools.
Grok Voice 3.0 declares a conversation window of
80,000 tokens in Ouroboros's own estimate (characters / 4), under the spoken-turn
limit operator probes measured (2026-10-21, 2026-11-27) with memory-shaped and
neutral text: last pass 98,276, first failure 99,700 o200k tokens of whole setup.
o200k stands in for Grok's own count, which the wire does not report; a smaller
effect of text shape is not excluded. The 231,828 o200k-token accepted input is separate evidence,
not a fit target. This package never selects or cuts memory. Host facts keep their roles;
`Respond` opens the greeting only after setup acknowledgements. Call instructions
follow host system text. One recorded tag is the session's
`audio.input.transcription.language_hint` and a recognition sentence names it; with
several there is no hint, the engine detects each utterance, and the sentence says
so (recognition takes one language at a time). A call that records new
languages changes the hint in place (`update_languages`): its own session.update,
alone on the wire until echoed; the echo confirms it only with positive evidence,
the transcription object carrying the hint or, for automatic detection, the cleared
object (xAI echoes a null hint as {}), and an echo without them confirms nothing.
Every other audio field keeps the exact setup echo check. xAI refuses with an error and then a trailing
session.updated, and the gate stays closed until that echo is consumed; a refusal
or a disagreeing echo leaves the session as it
was and reports nothing applied (probes 2026-11-28); a written update that is never
answered keeps holding the wire (`language_update_unanswered`) until the call
replaces the connection. Silent tool outputs do not request
another response.
Selected history containing tool calls is carried as ordered, quoted JSON in
instructions, preserving arguments and results without reissuing those calls.

The provider reports modality usage when present, final response status, and
cumulative connected seconds. Idle samples and the closing tail reach the host
through the `observe("usage", ...)` callback; the host prices only growth within
one physical connection. Provider usage remains raw evidence beside those axes.
Server VAD decides pauses and interruptions; an answer it starts gets no host read
first. Before an owed tool-result answer the host may add its held context
(`before_answer_context`), and the answer is written only if its conditions still hold. There is no image input; Show is
unavailable. The feature owns playback, UI and call renewal; the host owns tools,
history, shared spending and Stop. Credentials are read only on an admitted
connection. Installing or granting this provider does not enable Calls (beta).

Catalog checked 2026-10-21: thinking follows `reasoning.effort` (`none`/`high`);
`eve` is documented and `xai_ara` was observed as the server default on 2026-10-20.
The empty voice choice leaves the provider default in effect.

This provider declares silent context updates: fitted catch-up history with
`respond=False` does not open an answer, allowing the host to prepare a successor.

Host-only bookkeeping is absent from the structured wire projection; content strings stay exact. A held-note source row the host marked is read by the host again inside the write of its item and recorded only after its own last write (`checks_rows_at_write`); on a host without those session methods every row is written as handed. Delivered setup and update rows become exposure evidence only at a usable response, before queued updates are released. Host fitting owns the shared remedies and exact physical-cut checkpoints; the provider does not choose a memory horizon.

A metered read preserves cancellation when its native result arrives at teardown; the connection reader always joins its pending read.
