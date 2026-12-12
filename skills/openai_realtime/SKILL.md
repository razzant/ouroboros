---
name: openai_realtime
description: OpenAI native Realtime audio, images and tools over the host's ordinary selected context.
version: 0.1.21
type: extension
runtime: python3
entry: plugin.py
plugin_api:
  version: "2.1"
  capabilities: [register_realtime_provider]
permissions: [realtime_provider, net, read_settings]
env_from_settings: [OPENAI_API_KEY]
---

Registers `openai_realtime:openai` for `gpt-realtime-2.1`. The host selects
memory, roles, tools and output allowance. The provider owns wire layout,
acknowledgements, captions, usage axes and its catalog. The route's window is
290,666 input tokens, measured on one account on 2026-11-27: whole spoken calls kept
the spoken fact and the late recall there (2 of 2 near 290k, 3 of 3 near 231k). The
vendor documents a 128,000 context, which that account did not enforce; 493,554 was
accepted over three turns and is recorded as accepted input, a lower bound. First
answers on a large room wait for the uncached prefill: about 18-19 s at 290k, timed
from the end of the probe's sent audio (which included about 1.5 s of trailing
silence); later answers typically 1-3 s.
Automatic truncation is disabled.
Text fields preserve every character and role across the observed 256000-character
item limit. Images remain native input. Unsupported content fails explicitly.

Call instructions follow host system text. One recorded language tag becomes the
ISO-639-1 transcription language; with several, transcription gets none and detects
each utterance itself (2026-11-28: a pinned code that was not the one spoken
translated the speech into it), and an instruction line says so. A call that
records new languages changes transcription in place (`update_languages`): its own
session.update, alone on the wire until echoed; instructions, tools and history are
not rewritten, so the cached prefix stays cached (measured 2026-11-28). A code the
transcriber refuses (invalid_value naming our event id on the transcription language,
recorded 2026-11-28) is asked once more with no code -- at the opening setup the whole
setup once, at a change only the transcription setting -- and once the echo confirms
the model and auto-detection, recognition detects each utterance and the session says
so (the change answers `()`, the setup sets `recognition_held`); the recorded list
itself is never rewritten by a refusal. Any other refusal or a
disagreeing echo leaves the session as it was and reports nothing applied; a
request withdrawn before its write is never sent, and a written one that is never
answered keeps holding the wire (`language_update_unanswered`) until the call
replaces the connection. Pause maps
to server-VAD silence duration (300/500/1000 ms); interruptions follow the owner's
option. Responses remain host-driven, after setup and context/tool ACKs. `Respond`
opens the greeting; silent tool outputs request no answer.

The native per-response limit encodes allowances up to 4096 directly; larger
allowances use `"inf"` (the model maximum). An unknown model maximum stays unknown.
Usage reports text/audio/image/cache input and text/audio output independently,
with raw usage and completion status, including interrupted or failed responses.
Reasoning stays in raw usage and is already included in text output, never charged
again as separate thinking tokens. Video has zero usage; frames are billed as images.
There is no diagnostic probe or per-connection reservation in this package.

Renewal opens a fresh host-refitted session; there is no resumption. Native
transcription, response and tool/ACK work must finish first (`renewal_ready`);
the feature also waits for playback and durable caption writes. Before an answer
it writes to a tool result or committed speech the host may add its held context (`before_answer_context`);
the answer is written only if its own conditions still hold after that read. The host owns
history, tools, shared spending and Stop. Credentials are read only while opening
an admitted connection. Granting a key does not enable Calls (beta).

Catalog checked 2026-10-21: thinking follows `reasoning.effort` (minimal through
xhigh); the ten built-in voices remain available.

This provider declares silent context updates: fitted catch-up history with
`respond=False` does not open an answer, allowing the host to prepare a successor.

Host-only bookkeeping is absent from the structured wire projection; content strings stay exact. A held-note source row the host marked is read by the host again inside the write of each item that carries it (text past 256,000 characters is several items: one withdrawn there stays unwritten, its row unrecorded) and recorded only after its own last write (`checks_rows_at_write`); on a host without those session methods every row is written as handed. Delivered setup and update rows become exposure evidence only at a usable response, before queued updates are released. Host fitting owns the shared remedies and exact physical-cut checkpoints; the provider does not choose a memory horizon.
