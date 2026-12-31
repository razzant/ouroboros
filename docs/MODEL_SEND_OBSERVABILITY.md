# Model-send observability: `model-visible ⟺ logged`

The physical-send observability contract is implemented in
`ouroboros/model_send_seal.py`, wired at
`llm_attempt._candidate_before_dispatch` and swept by the session-custodied
history child `ouroboros/startup_historical_audit.py` (explicit owner-started
audit, never launched by boot);
`tests/test_model_send_seal.py` verifies it. The claim is deliberately narrow:
a reconstruction mismatch is an observability fact, not a dispatch gate.

## Local request inspection

From a **separate matching source checkout** without an adoption pointer, run `python -m ouroboros.context_attempt_reader --data-root DATA TASK` to list a task's physical attempts, newest first, with their states and times; a delegated session, an unmetered dispatch or imported history is not one request, and selecting it says so (`not_one_attempt`). `TASK` is the task's own full ID. Dashboard › Logs shows it: open the task's entry, then one of its events; the record under the event names it as `subagent_task_id` when the event has one, else as `task_id`. The ID beside a Logs entry is cut to eight characters, and a Context Lens chart is named by a hash; neither is the full ID. Do not use the serving checkout: Python imports its startup hook before even `--help`, and may finish a pending body adoption. Pass the original installation's data root explicitly; one without `state/usage.sqlite` is named as such. Add `--attempt ID` to print the selected redacted body to standard output and its ledger state, exclusions and file trace to standard error; the recorded times, route and a failure's type come only with `--report`. The tool uses local OS file access; it is not an HTTP or extension API. The body is private even after default redaction, so keep it out of shared terminals and logs. To ask a recorded call again, with the same words and with others, use `devtools/reask.py` (`devtools/README.md`).

If the selected body exceeds the 16 MiB default, or its sealed record (manifest) 2 MiB, the reader reports that size (the body also its redacted reference, the path relative to DATA) without printing a partial body. `--attempt ID --max-bytes N` only raises bounds: the request's to N, the record's too above 2 MiB. `over_limit` names the one N that admits both; `manifest_over_limit` can name only the record's size, so that run opens the record and learns the request's, and a request larger than the record then names its own N. Integrity verification still comes before output. A recorded candidate can have been released without dispatch. The reader never replaces a missing selection with a subsequent attempt and never reads the raw blob. A file trace names the captured `prompts/SYSTEM.md` SHA-256 when the leading system message still carries its exact normalized text. When the same prepared text carries the captured `BIBLE.md` at its governance boundary, its digest and location are recorded too. Witnesses travel beside physical context and are not ledger fields: only the manifest keeps validated `file_trace` rows. New rows give character ranges in the prepared text before redaction; older rows need not give a range. Unsupported layouts (including native top-level `system`), unmatched content and missing witnesses leave a gap; an unopened seal reports `not_read`. Digests describe the files at capture, not today's files. There are no offsets in the redacted JSON and no provider input receipt.

An attempt without a ledger-bound capture reference reports `not_linked` (trace `not_read`), even if failed preparation left a manifest on disk; a usage-reported row (a live conversation's), `receipt_only` (trace `not_recorded`). Inspection declines an export-marked usage store without completing its handoff. SQLite may use its ordinary sidecars and locks. The [evidence reader](PERSISTENCE.md#shared-idioms-the-vocabulary-the-rows-use) tries call containers first and leaves index repair to maintenance. `evidence_unavailable` means placement cannot be established now. Inspection leaves the recorded request and accounting rows unchanged. Diagnostics and the redacted body may still contain private text or paths.

The optional bundled **Beautiful Context** skill (off by default; enable in Extensions → Browse) opens a locally selected report in an isolated widget frame on Widgets, not from a server archive route. On a supported Windows WebView2 shell, Dashboard › Logs also offers **Open recent requests**: a separate offline window finds attempts in the bounded recent Main or Project dialogue and usage indexes, then reads the selected sealed copy. The opener gets only status. There is no background indexer, raw-body selector, HTTP route or file export on that path. To open a report in a browser, generate one with the retained reader in a separate source checkout containing it, from a private local shell:

```sh
python -m ouroboros.context_attempt_reader --data-root LOCAL_DATA TASK_ID --attempt ATTEMPT_ID --report > "/path/to/private-directory/ATTEMPT_ID.json"
```

Use a byte-preserving shell (binary-safe stdout redirection, e.g. a POSIX shell or `cmd.exe`), a new file for each attempt in a private, non-synced directory outside both the checkout and Files, and discard failed exports. Reports can contain private text even after redaction and are not meant to be forwarded automatically. Open the JSON with **Beautiful Context → Open local report**; the frame neither uploads nor persists its selection; the bundled skill's own page (`skills/beautiful_context/SKILL.md`) says what leaving Widgets, the card's Stop and disabling the skill each do to the open report. A report belongs to one attempt: it carries that attempt's IDs, ledger state and what the ledger recorded of its times, route and a failure's type (never its words), so two attempts that sent the same body stay two reports. The page lists the request's messages and tools as rows that open into their whole text, and keeps the retained redacted host JSON literal and whole beside the recorded file versions. It is the host's historical copy, not a receipt of provider input, and a ledger state is accounting of the attempt's record, never proof of delivery or of a final price. A gap stays a gap: a report without a body (`not_linked`, `not_recorded`, `unavailable`, any reason above) is still written, the terminal names the gap, and the page says which one it is instead of showing an earlier result; an empty or cut file is refused as such. A request whose report would exceed the page's 48 MiB is `over_page_limit`: a bounded report of the attempt with a failure's type and its file trace, the request's size and the report's (a floor when the request alone exceeds the page, whose report is never built), and the reader's command that writes the request to a file without `--report`, which still writes the exact stored JSON bytes.

The report's **How this request was built** view uses the selected attempt's
ledger facts even when its body is unavailable. It shows the recorded context
mode and sizing basis, such as recent route usage or a cold estimate, and any
mode-change cause the host observed. The host's prefix comparison describes
the logical view within the task, which a retry can inherit; it is neither a
physical byte diff between two requests nor a provider cache verdict. The separate ledger token counters may contain normalized zeros; a displayed
zero does not prove the provider reported that counter. File versions come from the sealed file
trace, not the files currently on disk; it is not a complete block-to-source map.

**Compare with another report** opens a second locally selected attempt without
altering the first. It compares the UTF-8 text of the stored redacted copies,
including order and whitespace, and lists top-level fields whose recorded value
text changed. Changed ordered message, input and tool lists also show the first
locatable item difference in their stored text. The two files together must fit the page's 48 MiB bound. The
comparison reports each attempt's ledger counters separately. An identical
redacted copy does not establish identical unmasked or provider inputs, and
neither a common prefix nor a cache counter identifies a cache donor. The
second file and its comparison do not leave the frame; replacing the first
report clears them.

## 1. Scope of the claim

The invariant binds exactly one object: **`model_send` — the physical
candidate payload at the last host-controlled pre-transport seam**. That seam
already exists and is singular:
`ouroboros/llm_attempt.py::_candidate_before_dispatch` — the closure that runs
after the cache-marker finalizer produced the final send copy
(`_physical_candidate`) and before the transport's `send`. A funded realtime setup
attempt has no such candidate: its pre-dispatch callback (`realtime_turn.py`) seals
the exact provider wire plan through the same `persist_physical_candidate` owner and
returns the same manifest reference, so both directions below apply to it unchanged.

- **Forward (`sent ⟹ logged`)**: every physical attempt persists a sealed
  durable record of its exact send copy BEFORE dispatch.
- **Reverse (`logged ⟹ accounted`)**: every sealed `model_send` record joins
  exactly one accounting attempt (dispatched, refused, or released). It is
  asserted only for `model_send` records, not for any other log plane (events,
  chat, progress are narrations, not send truth).
- **`logged` means sealed before dispatch**. A deadline can release an attempt before its
  first send or after a GigaChat 401, before a repeat. `request_written`
  ([Send facts](USAGE_STORE.md#3-writes)) confirms only that the local network stack
  took the whole request, not that the provider received it.
- **Everything else is out of the byte domain by typed exclusion, never by
  silence** (§4).

"Model-visible" means *what the host hands over for the provider's model*, i.e.
the send payload (`system`/`messages`/`tools`/params). It does not mean UI
rendering, and it does not mean the response side: what the model "sees" of
its own previous answers is whatever the host replays into the NEXT send, so
response-assembly truth is covered transitively by the next round's
`model_send` record (§5.2).

## 2. Shared mechanisms

| Existing mechanism | Where | Role in the invariant |
|---|---|---|
| Canonical digest of the exact send copy (`canonical_json_v1`: sort_keys, compact separators, `ensure_ascii=False`, `allow_nan=False`, `default=str`) | `llm_attempt._attempt_request` / `_canonical_candidate_bytes` | The canonical form and its versioned basis (`candidate_measurement_kind`) |
| Pre-dispatch identity re-check: digests re-derived from the closed-over candidate and compared with the reservation's expected identity; drift refuses dispatch (`PhysicalAttemptPreparationFailed: physical candidate changed before dispatch`) | `llm_attempt._candidate_before_dispatch` | Exact raw/context comparison without rebuilding token, clock or image observations; Claudexor uploads the validated canonical bytes with their measured hash and length |
| Durable candidate manifest + redacted CAS blob, written before dispatch, with two labelled digest domains (`canonical_json_v1_pre_redaction` facts vs `observability_json_v1_post_default_redaction_cas` blob); the request view deduplicates message and tool-schema parts; readers splice them into its skeleton to recover the exact whole whose digest and size the CAS names (`shared_values`, PERSISTENCE) | `observability.persist_physical_candidate` / `persist_call` | The sealed record carrier |
| Attempt lifecycle `reserved → dispatched → settled|unresolved` / `reserved → released`, short-lock append + sequence replay | `usage_accounting` | The join target for the reverse direction |
| Anthropic native custody projection (opaque provider-native content replaced before persistence; disclosed as `anthropic_native_custody_projected`) | `anthropic_native_custody.physical_custody_projection` | Prototype of a typed exclusion |
| Secret redaction with per-hit `RedactionRecord`s, worked out once per part of a request view and reused by the task's other records (`redaction.part_fact`) | `redaction._redact_text` + rules | Prototype of a typed exclusion |

An identity gate that compares only two **in-memory** serializations cannot
establish whether the durable record matches either copy.
`model_send_seal.verify_sealed_candidate` checks that separate question by
**reconstructing from the durable record** and byte-comparing that
reconstruction against an original candidate when one is supplied, emitting a
**typed durable fact** on any inequality (§3.2 — a fact, not a refusal).

### Claudexor

The pre-dispatch gate compares exact raw/context identities without repeating token, clock or image measurement. Claudexor uploads those validated canonical bytes with their measured hash and length; the defensive send copy remains, and mutation after measurement refuses dispatch. Claudexor acceptance merges the operation identity and capture facts into its existing operational request manifest without rereading or serializing the payload. Raw/projection references and prior metadata survive; the separate pre-dispatch physical manifest and send seal remain immutable. A completed stateless Auto operation records the task, role and engine scope on its call row. `observed_route` names the actual login; `preferred_profile` on the next request records a hint the engine may override. Only a usable reply can supply that hint.

A Claudexor attempt whose daemon was silent or replaced before the create is `released` and no send: no operation exists and the model got nothing. `llm_claudexor.daemon_not_delivered` knows it by `ClaudexorModelNotDispatched`, provider `claudexor`, an empty operation ID and a code of `DAEMON_UNANSWERED_CODES`. That is no model failure: the primary is asked again within `max_retries`, then by the round's wait, and no configured route is (owner wait-first, ARCHITECTURE §6.12). Other models' answers that the round discarded stay counted (`llm_substitution.SubstitutionBudget`) and are told even when another model answers the round; once they reach the limit, or a pinned account gave one, only an account my human has chosen since is asked, and once: one pinned that gave none of them, or one named again with Switch on a waiting card. A call without a turn counts them over its waits and ends as that `model_substituted` instead. After a wait for access an error still names every attempt made before it (`ledger_attempt_ids`); only one whose receiver was abandoned names just what may still run, and `call_attempt_ids` keeps every attempt of its last sending for the round's usage. An open transport wait or held unknown-repeat record still prevents a new burst. Direct-API connect failures, undated credential-pool refusals and local slot refusals retain one attempt; a lost create reply remains unknown and rejoins the same invocation.

## 3. The contract

### 3.1 Sealed record (`model_send` seal, v1)

The existing physical-candidate manifest carries a
`model_send_seal` block:

- `seal_version: 1`
- `canonical_basis: "canonical_json_v1"` — serializer identity. Any change to
  the serializer is a NEW basis string; a reader never re-interprets bytes
  under a different basis.
- `pre_redaction_sha256` / `size_bytes` — digest of the canonical bytes of the
  exact wire payload (`candidate_raw_sha256`).
- `exclusions: [...]` — every applied exclusion instance: `{class, path,
  opaque_sha256?}` (§4). An empty list is an explicit claim that the CAS blob
  reconstructs the wire bytes exactly (modulo nothing).
- `attempt_id` — the accounting join key.

### 3.2 Durable capture and explicit forward audit

The send seam holds one frozen request representation, verifies its in-memory
identity and persists one durable pre-send record. It never calls
`verify_sealed_candidate` or reads that record back. Persistence remains a
precondition of dispatch. Its redaction scans only parts the task has not met:
`redaction.part_fact` keeps each part's result by its bytes, in their key order,
and its parent's flags (`observability.task_parts`, shared with the logical request,
the Claudexor request and the working checkpoint), re-roots its records where the
part stands, and the stored bytes and exclusion rows equal the whole walk's.

The explicit audit compares the manifest's raw digest and size with the
attempt's recorded digest and size, checks serializer/exclusion metadata and
reads the CAS bytes to verify their digest. If an original candidate is supplied
to `verify_sealed_candidate`, it also compares the exclusion-aware projection
byte for byte. Without those original bytes, secret redaction and provider-native
custody are not reversible; the audit reports only what the retained evidence
can prove. It never fabricates a wire copy. Mismatches become typed durable
facts; they do not gate a later model call.

### 3.3 Reverse direction (audit, `model_send` only)

Run `python -m ouroboros.startup_historical_audit --data-root <root>` explicitly,
or `python -m ouroboros.startup_migrations --data-root <root>` to rebuild current
obligations and then audit. Neither job stamps an audit watermark. Both join directions stay:

- every `model_send` seal ⟶ exactly one attempt row in the usage-accounting
  replay (any terminal state, including refused-before-dispatch);
- every dispatched attempt row ⟶ exactly one seal.

An orphan on either side is a typed durable fact (§3.4), never a repair: the
sweep does not delete seals and does not fabricate attempts.

### 3.4 Mismatch = typed durable fact

One record shape for all three failure surfaces, appended to `events.jsonl`
AND written beside the seal (so it survives log rotation with its subject):

```
{type: "model_send_invariant_violation",
 kind: content_divergence | reconstruction_divergence | orphan_seal | unlogged_attempt,
 attempt_id, task_id,
 expected: {basis, sha256, size}, observed: {basis, sha256, size},
 divergence_class: §5-class, first_divergent_offset?: int}
```

No secret bytes ever enter the fact — digests and offsets only.

### Built-in Context reader

The direct local **Dashboard › Logs › Library › Context** view is separate from the optional widget and the Windows offline window. It searches this installation's usage ledger, newest insertions first, across all categories. It does not import historical ledgers or recover folded attempt IDs. Only the selected attempt's sealed redacted request is opened (64 MiB limit; for larger requests use the local command above). A receipt without input, a missing body and an unsupported shape are gaps. Source is the text projection, including role labels and rendered tool definitions, not a byte export: private reasoning, media and unrecognized parts are withheld. The list is a snapshot. A settled ledger row is not a successful-generation claim: the route observer distinguishes a known failure from a lost stream. Tool references, where retained, connect parallel calls to their results. A replay can lose the display marker that distinguished a literal example from leading private text. The reader withholds ambiguous preambles and marks the omission. See CLIENT_CONTRACT §5 for access.

### Beautiful Context source map

The retained attempt can carry `assembly_source_map` from the chosen context
render: logical sections, selected forms, bounded source addresses and captured
book-file identities. A carrier digest binds a block to one supported placement;
changed or ambiguous carriers keep their selected groups but no physical range.
A send laid out for explicit cache marks records the sent blocks holding each
canonical one (`system_parts`); a block is looked for only there, and one sent in
two parts gets two ranges (`prepared_text`, `continued_text`). A send that keeps
each stable block as a leading system item and cuts B at its declared head gets
the same two ranges in two neighbouring items, bound by the block's digest; C is
then the notice beside the task or the last leading item.
On a local route, and for Gemini on OpenRouter, only the send's insertion fact
in the sealed manifest (`local_notice`) attests the host's notice: a block whose
head ends the system item and whose rest sits inside the notice gets the same two
ranges, and the first turn the notice opened is located by that fact alone, never
by text that reads like a notice. Gemini's notice is a row of its own after the
host's closing turn (`message: 3`), so its first turn keeps its own row, and the
turn's two rows locate none (`joined_turns`). The person's own server, the built-in model, native
Ollama, GigaChat and direct DeepSeek are sent the system item as one string
(a native Ollama system message that carries a non-text part is not sent as
one string and records no ranges);
the ranges its sender gave each block in it, each
with the block's role (`system_spans`: A, D, B or C, kept in that manifest),
locate each block at its own range and only in its own role (a range with no
recorded role locates nothing), and the stable blocks that fact counts before C
(`stable_blocks`) make C's head the range after them, at the end of the string.
A route whose server refused the ordinary turn order is sent the copy whose
turns alternate (`usage.wire_layout.alternating_turns`: its merges, and the
indices of its joined turns, its one-space bridges and the notes it keeps turns
of their own, `apart`, before the send's clock line joins or follows its last
turn). The places that copy made, the clock
line's included (`joined_turns`, kept beside the notice fact), locate no row,
even where their bytes read like one (`position_unverified`); every other row is
located at its own place in the copy.
Ranges use Python Unicode positions before masking. They do not index the redacted
body. Chapter identities attest the navigation's inputs, not delivery of whole
chapter text. Conversation address samples are not a list of members or evidence
that a captured archive window had no gaps.

`prepared_inventory` separately counts prepared input and tool fields, regardless
of whether the reader can open the stored body. An item with a located origin
may also contain other material. Selection not recorded, position unverified,
and text withheld are different facts; legacy manifests do not gain retroactive
coverage. Neither map rereads current sources, changes the send, nor claims
provider-side provenance. The local report keeps these facts visible when the
saved request body is unavailable.

`late_contributions` observes typed rows and selected schemas at Main's send
boundary. In-process producer receipts on owner input, task mail, Presence
reentry, result allocation and registry materialization stay off transcript and
schemas. If still available, they identify the decision and safe source address
or count. Attachment staging observes the files listed and composed as images;
the image route binds caption, refusal or unavailable pixels to its actual
replacement part beside the send copy. A unique comparable physical representation locates the containing
row (not every part), or the exact schema. Changed, duplicate, unsupported or
unobserved forms stay unverified. Limits are recorded; older attempts and cold
restores lacking those receipts gain no historical attribution. None of the
facts stores image bytes, caption text, schema bodies or underlying words.
The report is private: source addresses and exact saved request previews are
not anonymized, even when the existing request redactor masks credentials.

`provider_token_receipt` is optional response evidence from the HTTP parser,
separate from accounting. Chat and native Messages SSE resolve aliases in each
actual usage object and keep the latest usable counters in arrival order,
including on an unresolved attempt. An envelope price alone does not imply a
usage object. The receipt holds no text, projected ledger zeros or counters from
a neighboring attempt. Missing counters stay unknown; an empty receipt means an
observed usage object supplied no usable count. The native input field keeps its
provider-specific meaning. Legacy rows and engine-only paths without a parser
witness have no receipt.

## 4. Typed exclusions (closed set)

Anything not in this enum is IN the byte domain. Each exclusion instance is
disclosed in the seal; an undisclosed transformation is by definition a
violation.

| class | what | why excluded | disclosure |
|---|---|---|---|
| `secret_redaction` | Secret VALUES masked in the CAS blob by the observability redaction rules; a tool schema's parameter names and shapes are not values (under a credential-named parameter all but its notes are) | The durable copy must not carry live credentials; equality is digest-anchored instead (pre-redaction sha256) | existing `RedactionRecord`s → `{class, path}` rows |
| `provider_native_custody` | Provider-owned opaque content (e.g. encrypted reasoning replay items) projected before persistence | Bytes are provider property; replay semantics are server-side | existing `anthropic_native_custody_projected` flag → per-item `{class, path, opaque_sha256}` |
| `transport_envelope` | HTTP headers, auth, SDK-added transport fields (user-agent, idempotency keys, `stream` flag where the SDK owns it) | Below the seam by construction; carries secrets and transport identity, not model-visible content | class-level row (no per-call enumeration) |
| `provider_side_transform` | Server-side effects the host cannot observe pre-flight: prompt-cache application, provider truncation/normalization | Not host-controlled; the seam is the LAST host-controlled point, not the last point | class-level row |

Delegated model calls lack wire evidence (`model_send_seal: unobserved`). The seal hashes in order, before
redaction, what the final candidate shows: each assistant turn with its calls and bound results in the wire's own
form (call IDs, the serial function lane's names and JSON results, or Responses items); on direct Anthropic its
role/block stream, where adjacent roles coalesce and their blocks do not. Counts in older manifests prove no
order: the reader checks their own retained projection, leaving masked rows and blocks unknown.
Complete shown text, calls and every result prove a unit. A typed or bare part that says only its text is text;
any other shown part is content. A route-only part neither proves nor withholds a unit: a reasoning carrier
(native Ollama `thinking` counts as canonical `reasoning`; a flat copy of ordered OpenRouter text details is no
carrier of its own), a known reasoning block or thought part, a consumed native turn's exact form. Inspect and
an applied fold name one `replay_field` of a shown unit whose part was `omitted` from the send, `unbound` (an
identical part of another row binds the sent copy to no one row) or `unknown` (the record counted none, or
counted a text-bearing part under an older encoding). Units with identical shown parts prove together or not at
all, and one sent copy that may be either a shown part or a route-only one of the same bytes proves neither.
A consumed native reply is proven by its exact replay, or by its text and calls when they hold all it showed in
its order: a server block, a citation, another filled field or text shown after a call exists only in the
replay, and no identical row borrows that flat copy. A route change discards the replay but not this verdict: a
host mark stays on the working row through a save, a restore and a return. An intact incomplete reply can prove
the words actually kept, never an unfinished call or its missing ending. A host display can match its shown
text or its exact intact container. An active native tool turn stays raw, yet claims its own sent copy beside
an identical unit.
When an adopted working view discards a bound native search receipt, `context_renewal._lost_native_source` saves
supported result, source and citation fields in order as redacted, one-line JSON in its task's artifact store.
This is an internal actor-readable projection, not a public, complete or unredacted copy of the provider reply.
The working row keeps its source or a typed gap. `compact_context(inspect=true)` lists it beside its paged units,
offering `read_file` only when the actual admitted arguments can reach the projection. An open cursor can page
through the same line. A fixed zero cursor can request the whole file once; it cannot advance if delivery clips it.
The file's positions precede the scrub; inspection locates the row in the observed view. Opaque content, replay IDs,
signatures, queries and reasoning stay out. Unknown shapes and partial entries are disclosed, not reconstructed.
Saving or listing the projection proves neither exposure nor replay and does not change folding or model sends.
Restored older physical observations re-check the same attempt under its task ID;
only verified working recovery can name the predecessor. Live delivery evidence
already proves its own rows and is not replaced by an earlier send. An unproved
explicit fold or note replacement leaves the view unchanged. A legacy queued keep
list that might represent a tail fold requires the same complete tool evidence
unless a unique acknowledged choice after the saved prefix proves it was ordinary; inspection alone selects nothing.

## 5. Divergence classes and their canonicalization contract

### 5.1 Redaction (non-invertible)

Reconstruction can never reproduce secret bytes. Contract: equality is split
into the two existing labelled domains — byte equality on the redacted
projection, digest equality on the pre-redaction canonical bytes — and the
seal records where redaction fired. A supplied original whose digest agrees but
whose fresh projection differs from an intact stored one is a
`reconstruction_divergence` of class `redaction` (the rules changed since),
distinct from `content_divergence`. The owner-started audit has no original to
supply, so it never reports that class.

### 5.2 Streaming (response side)

Request bytes are fixed before transport, so streaming does not touch the
seal itself. The stream-assembly hazard is upstream: the assistant turn
assembled from chunks (including `finish_reason=null` partials) is replayed
into the NEXT round's messages. Contract: **single-assembly rule** — the
object persisted as the round's response record and the object appended to the
transcript must be the same object (one assembly, two consumers). Then the
next round's `model_send` byte compare transitively pins the assembly, and no
separate response-canonicalization machinery is needed. An implementation
that assembles twice (once for the log, once for the transcript) cannot
satisfy the invariant and is rejected at design level.

### 5.3 Retries and the recovery ladder

The ladder legitimately mutates payloads between attempts (dropped params,
stripped replayed reasoning, rerouted endpoint). Contract: the invariant is
**per physical attempt** — each rung's product is a NEW candidate with its own
seal and its own attempt id; identity across rungs is a logical-call concern
the invariant deliberately does not claim. Corollary: every ladder transform
must run ABOVE the seam; no comparison here sees what a transport changes
after the seal (§5.5).

### 5.4 Serialization nondeterminism

Dict order, unicode escapes, float text, `default=str` coercions. Contract:
`canonical_json_v1` is the ONLY equality basis; both sides of every compare
are produced by the same versioned serializer, and the basis string travels in
the seal. A serializer change requires a new basis value and dual-reading is
per-record (`basis` names the rules), never heuristic.

### 5.5 In-place payload mutation below the host (SDK)

An SDK can change the dict it was handed (adding `stream: true`, coercing
types) after the seal. That is below the seam (`transport_envelope`, §4) and
nothing here observes it. The pre-dispatch re-check refuses a candidate changed
between its measurement and the seal. The audit's `content_divergence` (class
`sdk_mutation`) compares the seal's digest with the attempt's, both taken before
the send: it finds records that disagree, never a changed wire.

## 6. Non-goals

- No byte claim for response objects, UI rendering, events/chat/progress
  narration planes (they remain projections; reverse-⟺ is `model_send` only).
- No logical-call identity across retry rungs (§5.3).
- No global "every log line reconstructs" framework — one seam, one record
  kind, one sweep.
- No new persistence plane: the seal extends the existing physical-candidate
  manifest; facts ride `events.jsonl` + the seal's own directory.

## 7. Implementation owners

- `llm_attempt.py` owns the pre-dispatch seam and its candidate identity gate;
  `realtime_turn.py` seals its funded wire plan through the same owner.
- `model_send_seal.py` stamps the physical-candidate manifest, reads back the
  durable projection, writes typed mismatch facts and reconciles both join
  directions. The seal is an additive key under the existing manifest schema.
- `startup_historical_audit.py` runs the bounded reconciliation as one
  owner-started job or the rebuild job's audit step, never an automatic boot child. Unknown accounting evidence does not become an orphan claim;
  the sweep records facts without deleting records or fabricating attempts.
- `tests/test_model_send_seal.py` covers reconstruction, typed divergence,
  non-blocking dispatch and reverse joins. History folded before the usage store
  existed is resolved through the retained evidence described in
  [Usage store](USAGE_STORE.md#8-explicit-history-audit).

## 8. Round receipt

Each round's `llm_round` carries what the host did to prepare its request
(`llm_observability.round_window` around the model call; `round_starts` marks
the batch's end). When the round's own call fails, its recovery (a configured
fallback, an owner-wait resend) runs in a window of its own: the answer's row
carries the recovery's facts from its start, without `round_top`, its
`model_call` step including the choice and fit of the route. Facts for the log
only; nothing decides by them.

- `work` (`context_timing.counted`): `secret_scan`, bytes of request-view parts
  the redaction worked out (once per part per task, §3.2); `new_parts`, bytes
  of shared parts the CAS stored for the first time (`observability.write_parts`);
  `packed_reads`, blob reads an evidence pack answered (`evidence_packs.blob_bytes`),
  none where the loose file did.
  R1 (`tests/test_cost_round.py`): round 2 scans exactly the bytes it adds, at
  any start size. A scan is keyed by the part's own key order and the CAS by its
  sorted bytes, so a part met in two orders is scanned twice and stored once.
- `host_steps.steps`: `[wall ms, thread CPU ms]` between marks: `round_top`
  (the batch's end to the model call), `model_call` (to the first record),
  `request_record`, `physical_candidate`, `daemon_upload`, `create_operation`
  (CPU null: it ends on the model sender's thread).
- `host_steps.sections_ms`: wall ms of each record's `redact`, `blobs` and
  `manifest_write` (no manifest lock); `context_facts`;
  `daemon.gateway|operations|upload|create`; `event_put`; `total` (the window).
  Each `*.blobs` includes its share of four cross-record totals: `blobs.lock`
  (container acquisition), `blobs.sql` (open and writes), `blobs.commit`
  (COMMIT) and `blobs.loose` (gzip fallback, when used). Do not add them twice.
  The receipt carries the earlier `prologue` and `prologue.*` spans once: restore,
  route rebind and tools, post-batch `delivery_evidence` reads and
  `source_retention` for an authored view's receipt transfer.
- `host_steps.rusage`: the process's voluntary and involuntary context
  switches, major faults and block writes since the batch's end; absent on
  Windows.

About a kilobyte a round lands in the events archive kept for good (~14 MB a
day at the 14,000 rounds a busy install made on 09.11).

## 9. What a request did to its route's cached start

A provider keeps one cache per model and reads it in the wire order tools, system
blocks, messages. A cache mark closes a reuse scope: the shared blocks (the tools, A, D and
B of ARCHITECTURE §6.12 "Prompt caching") are reused across captures and so are bytes of
their sources alone; C and the transcript are reused within one captured view
(DEVELOPMENT "Cache-friendliness invariant"). B is two scopes: its head follows the state
of memory, the mode and the forms the host gave its sections, while my story after it is
one text only until a work has it narrowed for its window. On Anthropic routes B goes as
those two texts. A whole story keeps the mark at its end; a narrowed one goes after C's
common opening, and `departs` below places the mark other works can use
(`llm_messages._cache_declared_system_context`). The
order and the cuts are the transport's: the canonical messages, and with them the
comparison below, do not see them; `sent` records them. Before
a Main candidate is dispatched, the host compares it with
the last ANSWERED request of the same route in this task and writes the result on
the attempt's ledger row (`transcript_prefix.attempt_prefix_fact` →
`PhysicalAttemptContext.prefix` → `attempts.extra.physical_context.prefix`). It is an
observation of the authored prefix by `message_digest`'s identity (cache markers,
reasoning, outer whitespace and image detail are not in it), never the provider's
verdict: the row's measured `cached_tokens` and `cache_write_tokens` are that fact,
and an `append` beside a large write is not a contradiction this record resolves.

- `departs`: `first` (no answered request on the slot yet), `route` (answered
  requests, none on this route), `tools`, `system` (with `index`, `of` and `block`,
  the block's name as the round facts name it), `messages` (with `index`, `of`),
  `append` (the candidate only extends that request) or `unrecorded` (a slot
  restored from before the record, or a route whose full record was let go: the
  slot keeps four, in memory and in a checkpoint alike, and an older route keeps
  its name alone).
- `origins`: every seam that rewrote the view since the last answered request, in
  order (compaction, a restored continuation, a route or tool change, …).
- `from_route`: the route of the last answered request when it was another one.
- `base_at`: when this route's last answered request was answered (epoch seconds).
  Its start was earlier, so the time from `base_at` to an attempt's own dispatch is at
  most the time between the two starts (a cache lifetime runs from a request's start).
- `start_lease`: after a work's own cold sleep, until a request is answered: `kept` (the
  answered start went out again) or why it was captured anew (`too_late`,
  `resumed_by_hand`, `changed: <parts>`, …; `start_lease.py`).
- `sent` (every send with cache marks that has an attempt context: each request of a task's
  own loop, a helper task's included, and a call outside it, as a review seat, vision or a
  safety check, on an API route whose window is known; such a call takes a helper context,
  `view_kind` `helper`, and its `prefix` is `sent` alone. A call
  without a context, as on a subscription engine's native lane, a Settings provider test or a
  route whose window is unknown, records no `prefix`): `marks`, the element each mark closes,
  in wire order (`tools.<i>`, `system.<block>`, `messages.<i>` for a mark on a message itself,
  `messages.<i>.<block>` on one of its blocks, `messages.<i>.<block>.<k>` inside a result
  block, as one of several parallel results in a turn); `system`,
  for each sent system block a digest of the request up to its end, the tool list
  first; `parts`, the sent blocks holding each canonical one. Two requests of one model
  repeat each other as far as these digests agree, whichever works sent them, so the
  first unequal one is where the later departed, and an entry it could read is one an
  earlier request marked at an equal digest. Some 200 bytes a row.

A candidate becomes its route's base when an answer of that route that read its
input arrives (`note_prefix_answer`, where the response arrives: input tokens
reported or output generated, no provider error; a body error read nothing): the accepted answer (it must
start with the candidate that waited for it; a send adds its own later rows, as its
clock line), or an answer the loop did not accept (an empty or output-limited reply was
still written and charged), counted as the round goes on (`count_processed_send`) or at
the next measurement; the waiting candidate and the answer ride a continuation
checkpoint. Unanswered candidates move no base. Another route's answer or an
unmeasured send ends the wait. After a reply, an in-call retry extends that request
(`refresh_attempt_prefix`). Main shows no change beside a same-route `append`,
even without counts. After failure the retry keeps the call's fact. Later seams
stay for the next request.
A context without a measured candidate's fact carries `sent` alone; the forced final takes
its fact from the input it measured. A route's base also keeps what its sender made of the
tool list beyond the schemas (`sender`: the order GigaChat and a person's own server keep,
OpenRouter's own search tool; none for a private-address server, which decides it per send),
which a cold return compares (`start_lease.rebind_kept`). The routes'
records ride the continuation checkpoint with the observer's other state (`OBSERVER_STATE_ATTRS`).

One reader names the class (`transcript_prefix.prefix_class`), in the provider's
own order: `first_request`, `entered_model`, `tools_changed` (a reworded tool
description or parameter rewrites every running task's start once), `system_changed`
(which block), `history_rewritten` (origins); then, for pure extensions, `paused`
(from `base_at` to the row's own `ts_dispatched` is longer than the lifetime the
row's `prompt_cache_ttl` names, so the previous start was longer ago still:
arithmetic over recorded facts, said as time, never as "expired", and never derived
for `default`, an absent lifetime or an undispatched row), `returned_to_model`,
`append`; without comparison, `not_recorded`. Two facts place
marks without changing content: `departs` puts the shared mark at memory's head (`first`,
`route`) or the common opening (later; without a route record, with an answer in view).
`bare_retry`, never Claude Code's, keeps the marked requests' row shape after a size refusal
leaves no room for another round. It omits the rolling row and system-tail marks; an
Anthropic builder can use a spare mark to end a narrowed story (ARCHITECTURE §6.12).

The Costs page's period view (`gateway/cost_period.py`,
`GET /api/cost-breakdown?period=24h|7d|30d`) reads the calls reserved in a period
(membership by the reservation instant; the slices are found by position,
`usage_store.Txn.period_bounds`, in point reads; each slice is one short read, and the
tariffs are looked up outside it) and shares
each call's RECORDED cost among cache writes, cache reads, output and uncached
input by what the route's tariff charges for that call's own tokens. Only price
ratios enter; the parts and the cost that could not be shared (no tariff, a token
count the row does not have, a write whose lifetime neither the row nor the
provider's split names) add up to the recorded cost. Input is classed only for calls
that reported both cache counts; the others are counted apart (`uncounted_calls`,
`uncounted_input_tokens`), never as uncached. A money figure and the tokens beside it are of
the same calls: `tokens_shared` are the tokens of the calls whose cost was shared (`tokens`
counts every call), the cost no tariff or count could share is its own part with
`unshared_calls`, and a cause row's `write_cost` is of its `shared_write_tokens`. A model
none of whose calls has a recorded price has `cost: null`. `write_price_lifetime` names the lifetime with the
most written tokens, using the provider's split when it accounts for every write. `write_price_in_reads` divides
that lifetime's base write rate by the base read rate. A missing rate or a zero read rate gives `null`.
A zero write rate and a positive read rate give `0`.
Delegated subscription sessions and unmetered dispatches carry no reservation time
and are not in a period.
A consciousness wake reads the 24-hour view once and carries its cache writes as one
fact row of its message (`consciousness_view.cache_writes_text`): the calls that wrote,
their tokens, the writes' share of recorded cost and every class in this view's order,
without its detail. Dollars appear where the install holds a price list for the call's
route (`pricing.display_tariffs`, or the `OUROBOROS_MANUAL_PRICING` tariff the call pinned,
`manual_pricing.py`); any other call is counted as unsplit, and a route
that reports no write count leaves no row. It is a fact for the mind's own judgment;
nothing decides by it.
The tariff is read without a fetch: what the process holds, else the install's
dated catalogue record (`state/openrouter_models.json`), whose date the view
names. Cache writes are listed by `prefix_class`. Nothing is stored and no
verdict, threshold or signal is derived.
