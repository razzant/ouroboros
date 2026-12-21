---
name: gemini_live
description: Gemini native Live audio and image provider for Live Conversation.
version: 0.1.29
type: extension
runtime: python3
entry: plugin.py
plugin_api:
  version: "2.1"
  capabilities: [register_realtime_provider]
permissions: [realtime_provider, net, read_settings]
env_from_settings: [GEMINI_API_KEY]
secret_fields:
  apiKey: GEMINI_API_KEY
---

Registers `gemini_live:gemini`. It reuses the preserved Gemini Live transport
mechanisms: native audio, function responses, caption accumulation and explicit
fresh-context renewal. The full ordinary selected history is an ordered role
archive in Gemini's system layout; this is provider packaging, not a separate
memory or summary. An unexplained drop in the speech Gemini retains (its usage
shows earlier audio gone without a compression that explains it), or a
tool-catalog change, asks the host for a fresh refit after pending work
finishes. The latest unexplained drop is the learned span; there is no fixed
span. Context-window compression is on as a provider safety net above the declared
window: its trigger (128,000, measured 2026-11-27) and sliding target (118,000, the
trigger minus the reserve: a choice, not a measurement) are this adapter's own wire
constants. The host also owns usage-driven
total-window renewals; both use the same quiet boundary. Idle time alone does
not renew. GoAway asks for server-side resumption. On a fresh stream, Gemini's
voice activity offsets locate the utterance on the sent PCM timeline.
Session resumption is enabled; handle updates reach the feature, and transport
loss is marked resumable only while a valid handle exists; otherwise the shared
feature can continue through a fresh fitted session. Provider refusals remain terminal.
A close 1007 read after setupComplete and before any model output, turn boundary
(turnComplete, generationComplete) or usage (recognised owner words and voice
activity are not output; a native resume carries what was generated) is the engine
refusing its setup's input: a reader types it `input_refused`; if that ends the call,
no retry, no window learned (1007 is Google's generic invalid-argument code). A write
meeting the close (setup image, prepared catch-up, serving write) raises the ordinary
close. A replacement using
that handle restores in-process caption, tool, held-context and usage state.
Completed response ids, timestamped transcripts and function-call ids prevent
identified replays from being counted twice; identical words without native
identity are never guessed to be a replay. The opened replacement alone claims
reconnecting state; wire sizing leaves it untouched. It expires with Google's
two-hour handle lifetime and is never written to disk.
The feature must retain playback acknowledgements and defer partial-caption and
response settlement across a resumed connection; Stop still finalizes them.
Native VAD and input transcription open input work; sent PCM (including silence)
does not. Unfinished captions and unanswered tools keep renewal pending.
Late output captions retain their audio item's identity; generation completion
alone cannot release that caption barrier. Extended thinking finalizes received
text at turnComplete/IDLE; later transcription tails emit a full replacement
final for the same item, including across resumption. A local schema change wakes the
receiver without cancelling its socket read. At an announced expiry, pending work
keeps the old connection until a quiet moment or the engine's own close (then resumed
from its handle); Stop retains any known unfinished text as a partial transcript.
Call instructions follow the host system text. Language hints, voice, pauses,
interruptions and optional Google search follow LiveOptions. Recognition
languages (`languageCodes`) are set only in a fresh session's setup: a list
recorded during a call waits for the next fresh connection or call
(`languages_take_effect`), with no renewal for it, and a resume keeps the list
its session was created with (no document says a resumed session accepts a
changed setup; read 2026-11-28). Extended thinking
uses the selected level (low by default); the ordinary model has interleaved
reasoning without a level control. Respond opens a host-labelled greeting fact.
Silent tool results use native SILENT scheduling on the ordinary model; the
extended-thinking model does not support scheduling, so the feature must finish
hangup locally. Tool-schema changes coalesce into one pending fresh renewal.
The catalog offers both models and 30 prebuilt voices. Both declare a 118,000
provider-token window with a 10,000 reserve (setups to about 108,000), under the
128,000 trigger: one five-minute call kept the spoken fact from 105k to 115k, setups
at 118.8-120.6k kept it in two of three calls, and the extended-thinking numbers
stand on two sessions (2026-11-27). 129,060 is recorded as accepted input; the
documented 131,072 provider-token input limit is a separate quantity.
Before a route's first comparable usable receipt the host does not know this engine's
tokens per estimated token (about 1.19 for the initial whole mature prompt and about 1.17
for the text witness that calibrates it on the mature recall calls; 1.21 to 1.29 for
whole prompts of memory-shaped text), so a first start is admitted by the ordinary
estimate at 1.0 against the declared window. A post-setup refusal was measured once: one
generic 1007 near an estimated 142,000 provider tokens, with no usage receipt; it ends as
the typed `input_refused` and teaches nothing, so the same room can meet the same
refusal; a receipt with usable text counts of comparable size teaches the route. A
start whose real size passes the eviction trigger may lose turns of its first
exchange: a usable first receipt asks for a fresh fit once held input passes 108,000
(window less reserve), and the handoff waits for a quiet boundary. If
the room cannot shed to the window at the learned density, that fit is refused, the
call stays on its first connection, and a later call whose view still does not fit at
a usable, comparable density is refused before connecting, with the measured need.
Every completed response reports modality usage, cached input and thinking units
where Gemini supplies them, with raw evidence and status. Sparse modality lists
prove omitted zeroes when their counts cover the reported total, or for an input
modality never submitted to this session. Selected images and retained media
across resumed connections count as submitted; an unknown resume has no such
absence evidence. Missing lists, unaccounted modalities and missing cache or
thinking counts stay unknown. Reported thinking tokens are billed in addition
to response modalities; an explicitly empty cache list proves zero cached tokens.
The provider accepts inline images and sends 16 kHz mono PCM input / 24 kHz output.
Installing or granting it does not enable the Live Conversation beta.

Wire reference: https://ai.google.dev/api/live (updated 2026-10-09 UTC), model
pages and capabilities guide (read 2026-10-21). Live-provider probes remain
necessary to verify the deployed dialect and the measured retention limits.

This provider declares silent context updates: fitted catch-up history with
`respond=False` does not open an answer, allowing the host to prepare a successor.

Host-only bookkeeping is absent from the structured wire projection; content strings stay exact. A held-note source row the host marked is read by the host again inside the one write that carries its update or setup and recorded only after its own last write (`checks_rows_at_write`); on a host without those session methods every row is written as handed. Delivered setup and update rows become exposure evidence only at a usable response, before queued updates are released. Host fitting owns the shared remedies and exact physical-cut checkpoints; the provider does not choose a memory horizon.
