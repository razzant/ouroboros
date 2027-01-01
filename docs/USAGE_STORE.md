# Usage store: the monetary authority

`state/usage.sqlite` owns money (`usage_store.py`; policy: `usage_accounting.py`).
Each physical attempt's transaction maintains its row and summaries.
Ordinary reads use current/addressed facts, never history. Custody owns
execution coverage, not amounts. The public `usage_accounting` / `usage_admission`
names, monetary shapes and exceptions retain the journal-era contract; scoped
coverage is an opt-in projection. Storage rules import no pricing/budget policy:
changing that policy cannot redefine valid storage, and locking or repair cannot
change what an attempt costs.

## 1. Schema

The shared store core defaults to `journal_mode=PERSIST`, `synchronous=FULL`
and a 64 MiB idle journal size limit. A retained rollback journal avoids file
creation/deletion on every commit; DELETE-mode older writers can interleave
only in turns: on Windows a live PERSIST connection keeps the journal open, so
a DELETE-mode commit beside it fails (SQLITE_IOERR_DELETE) and the next reader
rolls it back. Every connection that may write opens through `store.connect`;
the `query_data` SQL child's read-only reader never commits.
WAL keeps FULL and requires all three facts: SQLite >= 3.51.3 (or the 3.50
branch >= 3.50.7 / 3.44 branch >= 3.44.6, which carry the WAL-reset fix: a race
between two connections, in threads or processes, writing or checkpointing the
same WAL file at once, sqlite.org/wal.html §11), enforced locks, and a proven
local filesystem. Darwin/FreeBSD use `statfs` (apfs/hfs/ufs); Linux uses mountinfo
and known local filesystem types, with every overlay backing directory
verified; Windows requires `GetDriveTypeW` = DRIVE_FIXED for the containing
volume. Unknown or remote filesystems keep PERSIST. A working lock probe alone
does not prove WAL shared-memory support. The gate is a fact about the opening
runtime, not evidence that a file was damaged.

Lifecycle owners choose the journal (`ouroboros/store_journal.py`): private
builds publish their chosen header; lifespan boot calls explicit
`initialize_journal=True` for current facts, money and dialogue before producers.
`body_sha` and the repair CLI grant no journal authority. Boot checks existing
child headers through the custody directory walk, without SQL on compatible
children or creating absent stores; incompatible WAL leaves before lazy access.
A whole walk is marked in `state/migrations.json` with the root's lock tier and
the archive unpacker's text. Where this runtime may share WAL it is not repeated
while both are the same; any other runtime walks at every start
(`prepare_children_once`).
Export, switch and retier leave DELETE (`prepare_handoff`); a new tier is
published only after conversion under the former protocol.
Ordinary opens keep the WAL/rollback boundary: local PERSIST on rollback, WAL
unchanged, incompatible WAL refused typed. `write=False` is still `mode=rw` and
may write SQLite bookkeeping. Boot promotion is optional: an early lease defers
it with a warning while rollback keeps serving. Required demotion retries only
contention within one `wait_sec` budget; exhaustion is retryable `StoreBusy`,
other failures propagate. Opens keep refusing incompatible WAL until a lifecycle
owner succeeds; no failure authorizes unsafe WAL continuation.

| table | holds |
|---|---|
| `attempts` | one row per attempt id, UPDATEd on every transition; `revision` counts its transitions (the old `expected_seq` role). Typed columns for ids, state, attribution, timestamps (`ts_reserved`, `ts_dispatched`, `ts_final`, `ts_last`), money as canonical decimal text, tokens (NULL = not reported), caps, review/route attribution, local-answer owner; `weight` (1, or the folded attempt count of an imported aggregate); every other field verbatim in `extra`, so a row decodes to exactly what was written. Indexes: root, `(root, ts_last)`, group, task, the open set (partial: reserved/dispatched/unresolved and abandoned settlements), `(category, ts_last)`, review wave, route. |
| `summaries` | `(scope, key)` → the full bucket the readers render: the cash 5-tuple as decimal text, state counts, unknown/priced/open/non-final counters, sessions and windows, processing summary, token sums with presence counts, physical calls, cache TTLs and the cap multiset; `accounted_num` (REAL) orders the costliest tasks and is never read as an amount. |
| `bindings` | the earliest root/group cap binding (`BindingIndex` semantics: carried, `legacy_live`, `legacy_default`, explicit unlimited `None`); scope `root_cap` materializes each root task's earliest confirmed sourced root cap (finite or proven unlimited `None`) — or an ambiguous older root-cap record — apart from group-only first rows; scope `work_cap` is the one row a later write replaces: a started work's whole cap, by its group (§3). |
| `dirty_owners` | task/root projection debt, indexed by its dirty revision; one entry per owner, removed with acknowledged debt. |
| `one_shots` | the identity of single-row kinds (external dispatch, subscription session, legacy rows). |
| `meta` | `schema_version`, `lock_tier`, the import provenance, the publication marker and what the day sums cover (`days`, §11). |

Scopes: `global`; `root` and `group` (with the cap multiset); `task`; `kind`;
`model`/`provider`/`category` with `unattributed` for empty values (legacy
metadata/delta rows always unattributed); inside an address `root_<axis>`,
`root_task`, `root_delegated` and `task_<axis>`, `task_root`, `task_delegated`
(key `"<id>|<value>"`). A breakdown of one root or task is assembled from those
rows; a pair of addresses with no scope of its own aggregates only that root's
attempts. `day` holds the money of one local calendar day and is reduced more
narrowly (§11).

## 2. One reducer

`_usage_rows.summary_delta(row)` is the contribution of ONE current row to
every counter of a bucket, built from the same rules `_summary` and
`_breakdown_bucket` always used (`cash_contribution`, the per-state branches,
`_physical_call_count`, `_processing_summary`). A transition subtracts the old
row's delta from the old keys and adds the new row's delta to the new keys, in
Python `Decimal` arithmetic on the decimal text; money is exact, and six-place
rounding happens only when a bucket is rendered or admission compares (the
`_usage_money` rule, unchanged). Counts and presence multiply by `weight`;
cash and tokens of an aggregate are already sums. The cap multiset adds and
removes the row's cap literal (the bucket's cap is the minimum present);
subscription windows keep the maximum reset per route. The property tests
compare every stored bucket with a frozen copy of the journal-era list fold.

## 3. Writes

Each write uses `BEGIN IMMEDIATE`: check and write the addressed attempt,
apply summary deltas, upsert task/root debt, bind first rows (`INSERT OR IGNORE`),
advance the marker, and COMMIT before notifying changed owners. UPDATE omits
task, root, kind and review columns only when the same row's stored values and
types match its encoding. No network work runs in the transaction.

- Transition table (`usage_ledger.validate_transition`, shared with the
  import): `reserved → dispatched | released`; `dispatched → settled |
  unresolved`, or `released` only with a `before_dispatch_failed:` reason;
  `unresolved` and an abandoned settlement accept ONE late receipt
  (`settle_reason="late_receipt"`) or a typed never-started release (a living
  sender applies its own proof only to the row it dispatched). Ordinary
  terminal rows are immutable; an identical repeat returns the stored row, a
  conflicting one is refused. A session booked at an estimate can only become
  unknown (§9). A bound exact-attempt provider-price receipt can
  finalize a nonfinal `settled` price, including after an error reply with a
  malformed bill. It cannot release the attempt or replace a final price, and
  leaves open-set/continuation ownership unchanged.
- An accepted pending `ProviderJob` ([video generation](VIDEO_GENERATION.md))
  stays `unresolved` without a physical failure. `local_response_ended` tells
  the writer census that the local reply arrived, including when the
  first write of a terminal job bill fails or a complete rejected Z.ai tool
  reply has a disputed bill. The response ended while accounting stays open.
  A finished unbound video send can also keep this fact when exception evidence
  could not be written; the tool owns its work until it returns. Job settlement
  records the observed terminal `provider_job_status` and any failure. A later
  bill refines the same attempt.
  A documented OpenRouter create rejection with matching error code and
  no conflicting job or usage evidence settles at $0 (`video_create_rejected`).
- `mark_dispatched` re-checks known spend against the global, root and group
  limits and the owner Pause/admission fences in the same transaction. Reserve
  records a request's independent root maximum apart from the original root
  binding; both phases apply the minimum of that maximum and the then-current
  root cap, when both exist. New reservations distinguish no request maximum
  (`request_root_limit_usd: null`) from an older row with no such field;
  dispatch does not widen an older row's ambiguous recorded root maximum.
  A reached global limit refuses only paid
  admission (`usage_accounting.paid_admission`): the evidence that a
  subscription route or a known $0 tariff bills is its own `model` summary's
  settled cash, read in that transaction only when it could decide (a door
  reads the same evidence, ARCHITECTURE §6.2).
- Recovery that raced a settlement passes `expected_revision`; the UPDATE
  matches it in its WHERE, and zero rows updated leaves the settlement
  authoritative.
- `Txn.record_recovery` updates only custody metadata and the row revision; money
  and late-receipt rights stay unchanged.
- `Txn.set_work_cap` writes one absolute whole-work cap from the checked conversational tool.
  The owner can fix the amount, optionally naming a larger finite `delegated_max_usd` for
  later Cyber Pro choices. With `choose_limit`, Cyber Pro chooses the current amount within
  the cited owner's finite maximum. The effective amount and rationale are the integrator's
  decision; `owner_decision` keeps the cited authority without an owner-chosen amount.
  A newer confirmation of the same amount can replace the owner decision; replay returns the actual basis without a write.
  The conversational binding checks both the addressed work's room and its canonical payer's
  room before reading their owner directions. Main may address both; a Project may address
  only its own room. Active and retained mail use the same routing normalization: legacy
  mail without a recorded kind stays visible with unknown authorship, never as authorization.
  If applicable directions are new to the deciding mind, the call returns them without a write,
  even with Safety Off. The mind reads them and can cite `instructions_sha256` with its next
  decision. That digest identifies the read, not authority; exact directions already held
  need no added turn and the owner need not confirm again. The writer rechecks the rooms
  and instructions and compares the same group inside its money transaction. Before the first attempt it can use the
  frozen task or accepted pooled receipt, but a schedule occurrence awaiting dispatch can
  still be republished and is not a target. Its published dispatch binding survives later
  changes to the template. The cap adds no attempt, changes no original binding and resumes nothing.
  Admission and money readings apply it on eligible configured root and group axes in one
  transaction. Read-side decisions retain unrounded cap and remaining room. An ordinary tie
  can point to work-cap control; a reached independent fence (including a request maximum)
  keeps its remedy even if another observed margin is smaller. An exhausted original cap with
  an unverified exported decision calls for verifying that record, not another raise.
- `Txn.record_evidence` checks the revision and saves failure, transport, credit
  selection and opaque provider bindings in `extra` without changing money. Release
  permits filling gaps in failure or credit evidence. On `dispatched`,
  `interruption_cause` records cancellation, Restart or host timeout. Late bills retain
  `unresolved_reason`. Closure proves no cause, reply or bill. On caller exit or failed
  retention, pricing or settlement, `Txn.keep_model_response` preserves a known Claudexor outcome.
  Private CAS keeps failures (even HTTP 200) before retry. Late receipts keep
  `duration_ms`/`ttft_ms` from bound host timings alone (`physical_timing_fields`).
- **Send facts** (`net_transport.send_facts_scope`) say how far the attempt's last HTTP
  request got, as this computer saw it. Any end writes them, a release and a late one too;
  a process that died first leaves none. They change no wait, retry, state or price and hold
  no text or address. An absent key means "not observed", never "no":
  - `queue_ms`: time in our own model queue (ARCHITECTURE §6.16), also when the wait was
    refused, apart from `duration_ms`; no queue, no key.
  - `request_written`: the whole request was handed to this computer's network stack, not
    received by the provider.
  - `response_started`: response headers arrived, perhaps before any model output.
  - `network_error`: only the symbol of a socket, name lookup or TLS error (`ECONNRESET`), also of a
    write the client went on from or a reset after a complete answer; a timeout it measured has none.

  The OpenAI SDK, Anthropic search over HTTPX, the built-in model, GigaChat, Ollama and media
  creation can report both write completion and response headers. Image creation, Responses and
  DeepSeek search bypass our queue. A proxy may answer for the provider. Its `CONNECT`, token
  requests, status checks and downloads do not count as model requests, though a GigaChat token
  error can end the attempt. Direct Anthropic chat and its Test lack `request_written` and ignore
  headers of followed redirects. Claudexor calls record none: their engine sends them.
- One-shot kinds compare identity, not payload (`extra.run_id` names new subscription sessions): a later
  observation replays the stored row. New partial session receipts retain known
  cash and `cost_partial`, with no reservation bound; an exact subtotal remains
  exact while `unknown_unmetered` counts its unpriced remainder once per row. A review's failed ledger write leaves the
  run held. Custody retries against that run's verified terminal source before opening its engine, apart from any
  answer, verdict or delivery acknowledgement. A missing bill does not itself call for a new engine read.
- Nonfinite money is refused before anything is written.

## 4. Reads

`query_data` money SQL uses guarded direct `mode=ro` reads by default, so a small
aggregate does not copy the whole ledger. Explicit `snapshot=true` makes a checked
disposable copy, with no fallback after failure. One `timeout_sec` budget covers
acquisition (including cold preparation), copy, check and SQL; expiry names its
phase, while corruption/I/O and unowned interrupts remain failures. The optional
`remaining_sec` also narrows the inode wait after a name lock, never refilling it.
The parent owns scratch and passes the whole request by file. It bounds startup
separately; after expiry it allows 0.5 s while a source may be held, 2 s after
release for the typed answer, then reaps noninterruptible work and removes scratch.

Money and displays share rows. For a published store, `allow_stale` shares its
250 ms lock allowance across cold readiness, the metadata read and transaction
entry, then reports contention as unavailable. `read_usage_records` serves audit/export only;
`test_bulk_readers_are_called_only_by_the_audit_and_the_export` in
`tests/test_usage_store.py` pins its call sites. Consciousness discovers roots
by `(category, ts_last_epoch)` and reads their 24-hour rows by `(root_task_id,
ts_last_epoch)` in bounded groups to reduce statement count. Attribution
uses the stored binding, else the first root attempt or, failing that, the
first tree attempt. An oversized capture splits within the same transaction;
an unreadable single root still fails the read. After release, decode in root
then sequence order for the same money reduction. The open-set indexes
(`_usage_open_sets.py`) distinguish:

- Recovery's working index excludes non-attempts, review custody, `system:*`
  scopes without task results, and abandoned engine rows with current terminal/gone
  evidence. Import and writes stamp the revision hint; boot refreshes it from open
  engine rows. Older writes invalidate it by advancing revision. Without it or the
  index, use the recovery record. The hint stays local and changes no amount,
  late-receipt right or task custody.
- `raw_credit_review_recovery` lists review attempt IDs before approval freezes.
  After task settlement and release, `terminal_cost_reconciliation` reads
  them without scanning history or changing verdicts or ACKs. The manifest
  keeps the first selection and operation ID before download. Even after a
  miss, project the selection separately from money by revision.
  Key probes back off from 1 min to 1 h. Unsupported lookup waits for a new
  descriptor. Only `Retry-After` delays a bound ID. Recovery never creates work.
  A missing key can still appear after the task ends. Keep checking hourly.
- In live tasks check interrupted Claudexor sends with `physical_failure.cancel_pending`
  true or legacy timeouts lacking the flag. Vision marks its `dispatched` child.
  Cancel only pending work by ID on the verified original store. System and review
  calls use `meta` (`expired_model:*`) for these checks and proven local releases.
- For an ended owner's video order, the same maintenance pass consults its
  fixed receipt records before closing open spend. `video_price_recovery`
  addresses an order before a new receipt or billing mode can make a bill
  complete, even while the row is open: another reader may settle without a
  price. `video_order_receipts` uses the same attempt and payer evidence as
  `recover_video`, including a retained raised-create failure with no job ID.
  The first qualifying split can arrive before the BYOK marker; both stay
  addressable even if the terminal receipt came first. The first complete
  bill and its basis stand. Conflicting evidence within a receipt or
  an incomplete bill leaves the price unknown. The pass does no provider
  request, media read, or settled-history scan.
- A partial root index seeks possible handoffs (dispatched or unresolved),
  falling back to the old open index. Paused cards batch sends per owned
  payer (queue row, else metadata, else local). A display reads only published
  auxiliary ledgers. The attempt and member reads for one payer share a lock
  deadline, including splits to isolate bad rows. Keep completed selections
  and report gaps. Retry transient failures on the next poll; a foreign root
  or a malformed stored send need not force a rebuild at the same revision.
  Admission also reads open member links, including reserved and abandoned
  rows tying damaged records to the tree; sleep needs only links.
- Receiver repair: addressed by PID at worker exit, by root on Continue, or
  across possible receivers at boot. Abandonment does not retire a bound receiver.
- Remote stops: both partitions of the same index, without the cost filter or
  upgrade work. Open Claudexor attempts still resolve their manifests after a
  connection is removed.
Display/finality opt into `usage_breakdown(include_custody=True)`; amount-only
admission, wave fit and pacing skip custody. `delegate_custody_usage` reads
addressed custody, then joins each receipt once in the money read. Own/tree/sibling
scopes and split execution/ledger roots stay distinct. Custody roots share one
display wait; money has its own; contention is unavailable (debug). Pending/live,
uncollected or unreadable custody stays open. Closed runs without a price receipt
and exact claim refusals/turn seals (`closed_unpriced_invocation_ids`) leave an
unknown amount, not pending accounting. Task/tree and skill-wave reads select
closures by address ([PERSISTENCE](PERSISTENCE.md)) without loading request bodies,
adding attempts or scheduling collection. Proven empty-slot closure adds no gap.
Cleanup holds change neither axis. Counts are ledger-derived; this join does not
fence later starts. Partial cash keeps its confirmed/estimated basis and unpriced
remainder, with no bound.

Custody changes owe task/root `cost_revision` in `delegated_runs`. No debt means
no monetary read/write/emit: refreshed evidence keeps its cost; one ledger read
answers an unread cost, another settled count or a due first block. Either payer
states the cost, its count and that block before it acknowledges; deferred debt
keeps both. No write replaces a reading restated since unless its own counts more
runs, nor, without one, a newer unread mark, which holds the receipt. Refresh
checks ownership at the addressed root and pays only the observed revision, its
projection published or matching; newer changes and failed or unavailable reads
keep debt. An absent optional carrier emits nothing. Missing/nonterminal owners
await their terminal write. Fold/import/rebuild derive debt only for open monetary
custody: no burst over closed history, no new poller.

Continue checks the effective group ceiling and its known spend in one money
read. Review wave admission prices seats outside the store lock, then compares
global, root and group in one read, disclosing holds separately; `binding_source`
and `billing_group_id` identify the effective fence. A wave admission does not
reserve money or substitute for the per-seat send checks.
After confirmed absence, an advancing ledger revision in the same epoch with
unchanged result arrivals selects newer dirty revisions plus still-present owners.
A clean full pass (no task owners, rests or diagnostic owed) lets exact repeats
skip selection; changed inputs or restart require a new full pass.
`Txn.dirty_owners()` seeks a non-review attempt or aggregate, or a corrected
session (§9), by task or root: with the partial indexes, up to four probes per
dirty key, whatever that key's history.
A batched presence query precedes ownership reads. A successful or equal projection
acknowledges the selected revision; failures, newer receipts, live owners and
missing results retain debt for retry, including after copyback or quarantine
restore without another receipt.
`review_price.py` prices one review by one reviewer row from the same rows:
`review_seat_costs` groups the review category's attempts by
`(review_wave_id, review_slot_id)` through the `(category, ts_last)` index,
summing every physical attempt of a seat in one wave (a new `review_change` panel
purchase is its record id, a system report its inherited or minted wave id; a
legacy `review:` retry key, which may join a round's repeats, is not priced).
The panel result shows the purchase's `wave_cost` beside this call's `cost`.
A pure join is free. A continuation counts the starts it first handed off;
a re-post with an uncertain outcome leaves the amount unknown. For a delegated
answer the call observes Light dispatch and proven release separately from the
engine start: the parser's verdict method is no send receipt. Amounts missing
from the seat records leave a subtotal with `unknown` set.

The `models` list names only attempts whose send was witnessed (dispatched,
settled or unresolved): only a reservation released before its send, or proven
unsent, never ran, so its model
cannot be charged the seat's money; an abandoned or unknown outcome does not prove
no send. A wave is measured by
its bills, not by what the catalog knew before the send: every attempt was
released unsent, settled with a final non-partial sum, or settled on a subscription
without a sum, `cost_unsettled`, credit selection or paid service basis. An open
attempt or missing required bill leaves the seat out. The median of a row's
recent measured waves on its current model is shown with its count and range, no
history reads `cost unknown`. The grouped selection (at most 5,000 newest seats of
the category) is reduced to one answer per `(row, model)`, without wave IDs. Active
readers publish the answers to `state/review_price_table.<category>.json`, a hint the
installation can reuse for half an hour from computation. The ledger owns the money.
Review cards show the current operation's cost on its seat. Wave totals add exact charges of a
seat's distinct superseded `prior_operations`, not as new seats. A seat with known and unpriced
operations adds its known charges; its total is unknown. Included usage adds no cash or
unknown charge; only `exact` or `unknown` `cashKnowledge` lets a zero count as included. A booked session's
own row decides: `cost_unsettled` (no known part, §6.3), credit selection or
`processingCostBasis.kind` of `cash` or `paid_credits` keeps a missing price unknown. So does Codex
without a chosen speed; its older unmarked rows count as included. Neither basis nor `unknownUsd`
proves a debit. An unbooked attach-only receipt keeps disclosed cash for retry, without price or
finality. Costs keeps a known subtotal apart from its unpriced remainder.
`GET /api/review-pool` never writes the hint. A reader with an unpublished sample
adopts a fresh shared file if one exists; otherwise it rechecks the sample's age
after the file read. Only an active reader can publish a still-fresh sample, with
its original timestamp. Ordinary in-process hits need neither disk nor SQL.
Without a fresh table, a build tries the ledger once per category, with the short
display wait for its lock. On refusal it shows `cost unknown`; the next build can
try again. A successful empty selection is reusable. Whole-file replacement does
not serialize publishers: simultaneous cold processes may each scan, and an older
still-fresh sample can replace a newer one. `published_at` can move backward; its
half-hour validity is always counted from the original computation.

For installation spend, read `settled`, `confirmed`, `estimated` and separately
`unknown_unmetered` from `summaries WHERE scope='global' AND key=''`. Attempts
overlap across scopes; summing `attempts.cost_usd` also misses imported
`usage_baseline_group` string amounts in `extra` where that column is NULL.

`[SUBTASK_OUTCOME].swarm_receipt` lists tree attempts in `cost.attempts[]`
(released sends omit `accounted_upper_bound_usd`) and own `physical_context.round_id`
in `supervisor_context_pressure[]`. Money SQL (`query_data`) exposes `attempts`:
state, release `reason`, API `connection` (`"default"` or named), round,
`candidate_manifest_ref` and `physical_failure` (redacted `words`/`upstream`,
whole private source via `evidence_ref` and `query_data(op="blob", sha256=...)`).
`llm_api_error` joins loop classifications via `physical_attempt_id` and
`ledger_attempt_ids`. The installation copy and ledger/CAS outlive the task drive
(PERSISTENCE).

Claudexor's per-attempt `extra.model_response` holds `outcome` (`accepted`,
`failed`, `unknown`), optional closed `cause` (including `model_substituted` and
`response_rejected`) and integer HTTP `status` on refusals when reported.
Specific typed causes take precedence over recognized engine or vendor codes.
Usable incomplete chat counts as accepted; blank text needs a tool call.
Substitutions and rejected replies (including missing or invalid images) count
as failed. Recovery preserves `physical_failure` and defers if the request,
response and attempt disagree on chat versus image. Even with an open bill,
a proven reply counts under its outcome instead of `open_calls`. Reports read
only the ledger: opening a manifest per call costs time and engine completion
cannot prove host acceptance. Unconfirmed legacy outcomes stay unresolved.
Live duration spans create to reply, including outages and rejoining that
operation. Separate reconciliation adds no timing; if it settles first, the
untimed receipt stands. Claudexor supplies no TTFT samples.

Proof of non-delivery on first create, including a failed approval save,
records the attempt ID in `physical_failure`. Terminal recovery verifies the
request and absence of contrary receipts, then retries only the local release
by revision. Only confirmed release allows fresh included-only preparation.
A missing lookup alone proves nothing.

A bound public OpenRouter Chat HTTP 400 with a complete refusal records
`transport_outcome="http_refused"` for the context report at once. This ends the
HTTP exchange, not receiver custody or an unknown bill: bounds and late receipts
stay. Infer $0 only with router `attempt: 0` (integer), no contrary routing, work
or billing facts in any supported carrier, no BYOK, and a sealed text tariff
bound without extras.

## 5. Lock tiers

One configuration per installation, decided by the import with
`platform_layer.kernel_file_locks_enforced` on the lock directory, recorded in
`meta.lock_tier` and in the database header's `application_id`, so every
process chooses the protocol before it opens the file. On POSIX closing any
descriptor of a SQLite file releases every lock the process holds on it, an
open transaction's on another thread included. So `store.connect` counts its
connections per inode, and every raw read in a process that may hold a store
(the header probe, the Files panel, the read tools, artifact capture:
`store.open_for_read`, `iter_file_bytes`, `read_file_bytes`, `copy_file_bytes`)
borrows one shared descriptor per inode that closes only when no counted
connection has the file open, as SQLite's unix VFS defers its own closes. Under
WAL every open connection also holds locks on the `-shm` index, so these readers
refuse a WAL index, told on every OS by its name and identity (the regular file
the volume resolves a SQLite database's name plus `-shm` to), before opening it
(`store.is_wal_index`, `WalIndexRefused`; the Files panel answers 403); the folder
copies, captures, delegated snapshots and artifact listings built on them leave
it out as an excluded member, tracked or not, never read and with no content
baseline (a copy rebuilds its own from the copied `-wal`, which carries no lock),
and search skips SQLite's journal and WAL files. The rule assumes this process's
own databases never end in `-shm`. Under WAL a byte copy of a live store (a
download, a file or folder copy) can hold an older state (newer commits stay in
its `-wal`), be torn by a checkpoint running meanwhile, or fail to open when a
folder copy pairs the file with a `-wal` taken at another moment; an exact copy
comes from a stopped Ouroboros, whose last close checkpoints the log into the
file. `store.py` supplies connection, tier, identity and transaction mechanics.
A busy usage lease entry confirms non-entry (`UsageLockUnavailable`). A handoff
refusal after COMMIT never confirms rollback; failed writes keep their error.

Per-thread cached leases (`store_connections`) open with full durability, a
512 KiB page cache (`SHARED_CACHE_SIZE_KIB`) with a 500-page spill threshold
(`SHARED_CACHE_SPILL_PAGES`), and roll back on return; a nested lease opens its
own connection with SQLite's defaults. On a published store,
a cold usage hold shares one allowance across
readiness (process lock and metadata), any name sidecar, inode close, setup and
transaction entry. Warm leases get their own requested allowance. Name-tier
SQLite waits zero; enforced writers keep a separate COMMIT allowance.
A native stat refusal other than ENOENT is unavailable, not lock contention or damage.
These bounds do not interrupt filesystem syscalls. Eviction and retiering reserve before closing
off-lock. Moves refuse active or closing handles; cleanup leaves closes to
their owner. POSIX opens reserve the inode before waiting for raw closes,
so later batches cannot overtake them. Fork outside transactions waits for both closes.
Export/retire closes all idle handles and leaves DELETE mode
after checkpointing, before a rename; an active lease refuses handoff with the
usual busy outcome. Any switch that retains a store while changing to an older
SQLite runtime must also call `store.prepare_handoff` after quiescing writers.
This includes switches whose target still contains the store module.
Private builds checkpoint and close their sole connection before publication:
a WAL build keeps its header and leaves no log or index under the temporary
name, a rollback build no journal. A refused switch (`forget_handoffs`) keeps its
stores in the rollback journal until the next boot chooses again.
Caller-owned raw connections must also close before rename on every platform.
At normal interpreter exit the pool closes before Python clears the inode registry
and its locks; thread exit closes that thread's connections earlier.

- `enforced`: SQLite locks. Reservations and local claims probe `hold` immediately;
  `_usage_wait.retry_presend` paces rolled-back contention off locks until the work's own controls end it,
  whatever opened the work. Unsent Live replacements (§13) read published money under a window of
  their own. Open sockets do not. Delivery claims commit without waiting.
  Release an unsent attempt once. The ordinary COMMIT can wait for readers,
  delaying Stop. A failed release may leave cost unknown (ARCHITECTURE §6.12). Maintenance keeps its own wait.
  A paid answer cannot be requested again. Retry settlement once with the same numbers
  (`_usage_wait.once_more`) or the next admission sees no bill in the unresolved row.
- `name` (the probe's name tier: Drive, FUSE, NFS without kernel locks):
  SQLite opens with `unix-none`/`win32-none` (no locking of its own) and EVERY
  access, reads included, runs inside the existing name-protocol money lock
  (`usage_ledger._named_lock`, owner-aware stale handling). On Windows a stale
  file open elsewhere, or a probe refused during a deletion or persistently (an
  unreadable lock file or directory), counts as contention: an owned pre-send
  wait continues until the task's own controls end it, an unowned one raises
  after its bound.

The probe's refusals that mean the filesystem takes no kernel locks at all
are exactly `EOPNOTSUPP`/`ENOTSUP`/`ENOSYS` (on Windows `ERROR_INVALID_FUNCTION`
and `ERROR_NOT_SUPPORTED`, mapped onto them). The refusals of an enforced lock
that mean it is held by someone, so the acquirer stands down and re-contends,
are exactly `EAGAIN`/`EWOULDBLOCK` (on Windows `ERROR_LOCK_VIOLATION`); every
other refusal, `EACCES` included, fails closed. `ENOLCK` selects the name tier,
which the money lock refuses: on such an install every money access fails
typed until `state/` moves to a filesystem that locks. A store file that
cannot be read is `UsageLedgerCorrupt` for every caller and is never replaced.

## 6. One-time import

Lifespan `migrate_from_journal(initialize_journal=True)` selects the journal (§1)
and checks read indexes before workers, even without a provider. Each missing index scans its table and commits
separately; shutdown can interrupt CREATE and defer checks to next boot. Selection
is unchanged without the projection indexes. The working index derives initial
hints via the old open index; definitions need no JSON. Supervisor
`startup:usage_store` reuses the published store and its journal. `/api/state`'s
global totals and Evolution fallback inspect published usage within one display
allowance. Other displays may create an empty store without pending history;
non-display reads can import, and joining an import uses the caller's budget.

1. Decide the tier; build the schema in a sibling file.
2. Read `state/usage_attempts.jsonl` once with the validated journal reader
   (`usage_journal`): a torn final row is quarantined exactly as before, damage
   before it refuses the import. For every attempt id the LAST row is stored
   (open rows included); compacted `usage_baseline_group` rows become weighted
   aggregates; bindings are the `BindingIndex` fold of every row; summaries
   are the reducer over the imported rows; `dirty_owners` holds owners of a corrected session or of a stored cost that is
   missing or differs from the imported summaries; one-shot identities are stored.
3. An install whose pre-ledger import never completed imports its `llm_usage`
   events and `state.json` totals in the same job (source hashes, archived
   copies under `archive/usage_import/`, the watermark). Ambiguity is disclosed;
   no log is rewritten and no attempt invented.
4. Publish the store by atomic rename; record the header's epoch/sequence, the
   source size, hash and counts in `meta.import`; continue the marker at the
   journal's `[epoch, last seq]` so the `state.json` projection never sees a
   lower one. The journal stays in place: an older release (an in-app
   Rollback, or an automatic rollback after a failed boot of this one) still
   reads its own history up to the import.

A completed store is never imported again; later starts compare only the
journal's size with the imported one (no hashing) and report a journal an
older release appended to after a rollback as `changed_after_import`: those
rows are not merged (the export below keeps money exact across a downgrade).
An already-completed store created by an intermediate SQLite release without
`meta.import.work_caps_export` reconciles any exported work caps once during
`migrate_from_journal` (§7), leaving spending and newer decisions intact and
adding nothing to ordinary reads.
An existing completed store without `meta.import.root_caps` runs a once-only
`root_cap` backfill during `migrate_from_journal` under the store write lock
(preserving original root/group bindings, spend, unknowns and one-request
maxima, preventing preemption by later writes, and recording ambiguous older
root-cap records rather than widening them); before that upgrade completes,
ordinary reads never scan `attempts` and hold only a root whose `root` binding
lacks a root cap while its summary records a finite root cap.
An unpublished build is discarded and redone. Timing and counts go to
`logs/supervisor.jsonl` (`usage_store_migration`). The journal and
`archive/usage_ledger/` stay as evidence; nothing ordinary reads them, and
nothing writes the archive any more.

## 7. Downgrade export

A git revert alone is not a data rollback. Before checking out an older
release, stop the server and run `python scripts/export_usage_journal.py
<data_root>`: it writes `state/usage_attempts.jsonl` as a journal the older
validator accepts (a minimal legal chain per attempt, aggregates under a
`usage_baseline` header carrying the stored provenance, dense `seq`), restores
the legacy-import watermark, aligns the `state.json` marker with the journal's
own, and renames the store `usage.sqlite.exported-<UTC>`. A later upgrade
imports that journal again, including what the older release added. The
journal the import kept is set aside as `usage_attempts.jsonl.pre-export-<UTC>`;
a journal that changed after the import (its sha256 is neither the imported nor
the exported one), or one without a store, is never overwritten: move it aside
by hand to export (the rows an older release added after the import are not in
the store). Keep `state/usage_import_watermark.json` with the journal: its
`exported_work_caps` carries amended group ceilings even without attempts (and
keeps pending `unverified_caps` separate from active `caps`). The watermark
binds the exact export prefix (a bare 0-byte export matches only a present empty
journal or an intermediate store's corresponding recorded import of an empty
journal, never an arbitrary nonempty changed journal or an archived empty
predecessor, since validated baseline headers require a nonempty source); a cold
re-import can also prove a nonempty prefix through earlier whole journals named
by validated baseline headers (plain or packed `.xz`, checked by original byte
size and hash). Fold the live monetary rows once, then restore the decisions
separately.
If an intermediate SQLite release already imported that journal without
applying `exported_work_caps`, the first updated `migrate_from_journal` boot
reconciles it once (skipping an exporting store) from `meta.import`: an exact
`source` match (`present`, `size`, `sha256`), the kept journal's verified
imported prefix matching `meta.import.source` and a nonempty export prefix, or
the recorded `meta.import.header` baseline archive chain (plain or `.xz`). It
inserts only missing `work_cap` bindings, preserves later spend and any newer
real SQLite `work_cap` decision, and stamps `meta.import.work_caps_export`
(including `null` when no exported caps exist) so later starts are no-ops
without re-reading the watermark or journal. On an already-complete store, a
legacy watermark read failure or a missing watermark after export does not break
established money: `migrate_from_journal` records `meta.import.work_caps_export`
as pending, discloses `work_caps_reconcile`, and leaves regular usage under
proved original limits without scanning files. While reconciliation is pending
(or has not run on an intermediate import), read-only target checks and work-cap
writers never trigger recovery or read export files and refuse new amendments
that would overwrite an unpopulated group binding (`work_cap_reconcile_pending`),
and export refuses a missing post-export watermark; `migrate_from_journal` is
the only recovery owner and reconciles the store and clears the pending marker
once the watermark is readable again.
If a valid journal or imported store cannot prove its relation to a readable
export watermark, its money stays available. Missing listed groups retain the
unverified amendment (`unverified_export`), and may spend only under a verified
finite cap no wider than their original; otherwise admission for that group
reports `work_cap_original_unavailable`. A subsequent export carries those
pending `unverified_export` records separately (`unverified_caps`), preserving
their original payload and inactive state across export, import and boot without
upgrading them merely because the new journal digest matches (a newer real
SQLite decision still wins). Losing `state/usage_import_watermark.json` before
the updated boot, or an intermediate release re-exporting a mutated store into a
journal that no longer shares the export prefix, is unsupported (the latter
degrades conservatively to `unverified_export`). `export_refusal` (switch
preflight) and `export_journal` enforce the same watermark and work-cap
prerequisites before freezing, with a transaction-time recheck under the write
lock.

The export is one plan committed before any file moves. Under the write lock it
computes the journal bytes and commits an export mark (`meta.export`: the
journal's size, sha256 and row count, the names it will retire and set aside,
the `state.json` marker it replaces, and any watermark change) in the store itself. While that mark
stands every write hold is refused typed (`UsageExportInProgress`; reads still
serve), so a late writer cannot land a row the journal does not carry. Only then does it set the
kept journal aside, write the new one, persist the watermark, align the marker and rename the store.
An interrupted export is resumed from the mark (the journal bytes are
recomputed and must match the recorded digest; a partial own journal is told
from a foreign one by the mark's set-aside record, never by size; a retired
store is recognised by the digest in its own mark) or abandoned by the in-app switch
(`usage_store.abandon_export`): the store comes back first, then the journal,
then the marker, and the mark is cleared last, so a crash inside the
abandonment resumes it instead of leaving two authorities. Residual: a process
that was not holding the lock when the export began sees the store gone only
on its next access, where the import path brings the exported journal back in
— the quiescence census the switch runs first is what keeps that path cold.

## 8. Explicit history audit

The startup seal audit (`model_send_seal.reconcile_model_send_seals`, run in
its own interpreter) joins seals with the store and, for ids the store does
not hold (attempts folded before the store existed), with the retained
evidence: the imported journal and the archive segments, a plain id scan
without chain verification. Evidence that cannot be read is unknown, never an
orphan accusation.

## 9. Explicit price corrections

### OpenRouter price reconciliation

From a source checkout with its dependencies installed:

```bash
python scripts/reconcile_openrouter_cost.py --attempt-id ID [--fetch] [--apply]
```

Repeat `--attempt-id` for several attempts. `--data-root PATH` replaces the
configured data root. Inspect, the default, makes no request and changes no
money. `--fetch` permits one GET per selected attempt without a retained
price (5-second connect / 15-second read allowance, no redirect, retry or sleep).
`--apply` permits applying a retained validated receipt; combine both to fetch
and apply. Output is JSON; exit 1 means an attempt could not complete the action.

`openrouter_cost.py` owns generation metadata parsing and private receipt CAS.
New sends bind the original endpoint and credential SHA-256, then the first
observed generation ID as soon as headers or body expose it, so a later stream
failure does not lose the price lookup identity; contradictory IDs record a conflict.
On a non-stream HTTP error to the original Chat POST, headers precede the body
and the ID or conflict is stored with the physical failure.
Ordinary generation makes no `GET /generation`; `--fetch` requires the recorded
SDK API base (repeated separators kept) and exact key fingerprint. One settings
read including launch choices supplies each enabled key. Its original spelling
can match a pre-trim fingerprint. Only after binding verification does the GET
strip outer whitespace from a nonblank key. Receipts keep the original binding.
Legacy bindings stripped all trailing slashes, even on public records. They do
not establish a new GET's path. For one nonfinal attempt with no retained price,
inspection or an unconfirmed fetch can show `legacy_endpoint_candidate`: the full
GET address without a query, if exactly one configured recipient matches the old
projection and original key fingerprint. Check that address against the original
connection, then copy it exactly for that attempt:

```bash
python scripts/reconcile_openrouter_cost.py --attempt-id ID --fetch \
  --confirm-legacy-endpoint 'https://router.example/api/v1//generation'
```

Confirmation authorizes only that invocation's GET and cannot set its destination.
The legacy binding stays as recorded; the actual recipient and the confirmation are
kept separately, even without a price, and another GET needs a new confirmation.
Existing valid prices/receipts require no key or confirmation. Missing, incompatible or ambiguous
bindings are not guessed. The built-in base is source-editable; named connections stay public.
`openai-compatible` connections bind no OpenRouter receipt.

A bill counts even on failure or without token counts. For `is_byok: true` the ledger, loop and receipt add
`upstream_inference_cost` to the gateway charge (`_usage_response.consumed_cost_value`,
`cost_basis: byok_gateway_plus_upstream`). A missing share leaves the sum unknown. Retail keeps its own charge
since the upstream field repeats it. Settled history stands. Invalid cash (`_usage_response.provider_cost_value`)
blocks estimates. The loop, Safety and settlement use `cost_invalid`. Unresolved rows may lack that flag.

Chat Completions, Responses and Messages use `usage.cost_usd` as a retail fallback (JSON, SDK and SSE).
On success a usable `usage.cost`, total or route price anywhere in the reply wins. The fallback supplies
neither BYOK share. New output or higher counts invalidate earlier zeros. Without a revision, `cost_final`
can reflect a preliminary charge the server left unmarked.

AI/ML API uses only reported prices. Standard amounts outrank `meta.usage.usd_spent`. Its bounded
`meta.provider` can reach `response_provider` even on failure.

Only a valid `usage.cost` prices the exact OpenCode Go Chat route. `usage.opencode.estimated`
marks an estimate. List price, plan allowance and billed-token split use different units.

On raised HTTP, returned body or SSE errors, conflicting final prices (including `cost` vs `cost_usd`) stay
unresolved. Read envelope and nested error together. Routing metadata only bounds the bill. Partial charges
keep the right to a late receipt. Video creates and jobs need retail proof or both BYOK shares. A BYOK label
alone shows no work. On refusal, routing or work evidence rules out a bare zero in either cost field. An
explicit total (envelope `total_cost_usd`, usage `total_cost` or `total_cost_usd`) or a complete wallet pair
can still establish zero. An attributed, fully read typed refusal can support a wire repair. An empty 401
proves only access refusal.
The failure reader exposes structural facts and an evidence address. It keeps failure bodies privately, without
turning a usable response into a failure; `_response_failed` and `body_usability` classify the body. A raised response
marks `stream_rejected` when its stream ended whole and was judged unusable, whatever it cost. If private retention
fails, the evidence gap stays visible.
Settlement prepares evidence outside the write transaction. Admission cannot veto recording provider spend that already occurred.
Absent cash permits nonfinal text-token estimates, never media pricing;
OpenRouter's sealed `unpriced_add_on` needs a reported total even after reconciliation.
`provider_reported_cost_only` (non-public namespaces, compatible or relocated endpoints) bars public rates for
reserves, estimates and Costs ratios. Where a catalog cannot price, `OUROBOROS_MANUAL_PRICING` can pin a live owner
tariff per candidate (`manual_pricing.attempt_fields`) for all three purposes; a missing write rate or a non-finite
amount does not bound a request. No manual price for Cloud.ru or DeepSeek (relocated too), AI/ML API, public
OpenRouter, OpenCode Go Chat or Z.ai Coding Plan. Settlement's `cost_evidence.tariff_pricing` rules out pricing by text counts that cannot
carry the bill: an asked or reported server tool, media, special or conflicting mode, partial bill, absent or
inconsistent total, or cache reads and writes beyond the prompt.
The client returns the last top-level `service_tier` of a Chat stream, including an explicit null.
On success without a usable manual tariff (`manual_pricing.pinned`), that field alone supplies the tier.
With a usable tariff or on failure (including an error finish), `StreamTiers` also contributes frame reports;
conflicting tiers give `mixed`. For example, on OpenAI with a usable tariff, a billed `priority` followed by
null leaves `priority` in the ledger and `fast` in both `processing` receipts. The public `service_tier` stays null.
Cloud.ru `/models` quotes bind the public recipient and key revision (rechecked on fetch) and captured FX.
A reservation may fetch once without FX even with budget left; other admission checks do so only at the limit.
An empty result defers refetches for 30 s; a later reservation can wait on `/models` again.
Only `is_billable: false` proves free. The cache bounds idle revisions per connection. Binding estimates need
fresh quotes; passive reviews may use expired ones offline. Without FX, Settings uses only a fresh cached free
row; Test can fetch for an unchanged saved binding, never a changed draft or private address.
Reserve pins rates, not keys, for settlement and Costs. Provider bills win; paid rates exclude Vision.
An absent or unknown provider cannot select a catalog for Costs, nor can an unpinned Cloud.ru attempt or a
non-public OpenRouter endpoint. A requested model's spelling is not evidence of who answered; history is not relabelled.

When a multimodal bill has no applicable class weights, the period
keeps the recorded amount whole. A reported count is a nonnegative integer, absent, or malformed (negative,
fractional, not a number). Absent and malformed counts are stored unknown, never
as zero or a truncated number; a malformed one also prices nothing
(`cost_coverage` `partial`), while its reply and a reported price stay. The loop
and ledger use the same cache-read resolver: an explicit `cached_tokens: 0` in
the details block outranks a conflicting top-level alias. DeepSeek
tariffs read the counts as reported, exact integers only. A native Messages
prompt is fresh input plus cache reads and writes: without a reported
`input_tokens` it is unknown and measures neither a window nor a density. A body
error with zero text counts can settle free only without evidence of a partial
price, non-text usage or server-tool work, such as a nonzero web search count.
A paid `web_search` leg's `llm_usage` event mirrors its own settled attempt's
amount (including an explicit zero), finality, estimate and `cost_invalid` flags,
and four token counts (`_usage_settlement.attempt_money_fact`). The display
read is bounded independently of the money wait. Without a readable settled
row, the event has no amount or counts; it computes neither.
Generation 404, 401, 403, 429, mismatched ID and absent/invalid money are distinct
non-price outcomes. `Retry-After` is retained for an operator's next invocation;
the command never schedules another lookup. A valid retained price needs no
current key. It is read from the deterministic
`physical_<attempt>_openrouter_price` call manifest before any GET, with source
hash/identity verification. Non-price observations use the companion `lookup`
manifest; a later failed lookup cannot displace a retained price.

`openrouter_cost.apply_retained_receipt` validates the retained provider bytes
and submits a neutral exact-attempt price fact with an opaque binding. Shared
ledger/store rules compare that binding without interpreting provider IDs,
endpoints or credential grammar.
`usage_accounting.apply_provider_price_receipt` owns the revision-checked
price-only transition and returns `applied`, `duplicate`, `stale`, `conflict`
or `ineligible`. It preserves token, cache, processing, attribution and failure
facts, and names the row it priced in `provider_price_receipt.prior` (its state and
settle reason): money settles, while an answer the send never recorded stays unrecorded.
A different final price is a conflict, never last-write-wins. Receipt
retention precedes application; repeating `--apply` recovers an interrupted run.
Existing dirty-owner maintenance refreshes terminal task/root projections after
the ledger write, including after restart. Completed review attribution permits
price recovery; live review operations (including a review wave that settles after
the author's task ends), live owners and post-task work remain protected. Price
uncertainty grants no continuation rights. A price applied to an unresolved attempt closes its monetary row and that row's
model-handoff blocker; live ownership checks and incomplete-response facts remain.
Refining a settled nonfinal row opens no attempt.

The standalone command reads ownership from the selected data root's current queue
snapshot, where every live focus, a direct turn included, is a row. A missing or
stale snapshot proves no stack ended and refuses task-backed mutation. Explicit `system:<source>` accounting
scopes from one-shot provider/capability probes are not task-backed review
owners; real review task IDs still require review-operation custody. The final
ownership recheck and monetary revision CAS cannot atomically fence a task
restart in another process; that cross-process race remains.

An exact price received before a later read, close, rejection or cancellation
error settles without proving completion. Billing keeps ordered reports across Responses, Chat and Messages.
On direct Z.ai Chat the bill on a frame and the bill in its error share the same wire position.
A Messages start count alone establishes no bill. A malformed amount needs a valid final total to confirm zero.
A later bill can settle. Conflicts retain the hold.
`stream_incomplete` keeps turns' shared unknown-response recovery (Presence included), revoked-control
no-resend and diagnostic response outcomes independent of monetary capture state.
The low-level paid transport-death repeat is retired. Saved `_transport_deaths`
records keep their original shape for older readers; their count is neither
physical-send nor cost evidence. The exact Resume stores a physical-attempt
claim before dispatch. Only a proven release of that row leaves a new send
available; a claim, a missing row or a zero price never proves non-dispatch.
Diagnostic events carry `stream_incomplete`
beside monetary custody state; typed terminal local rejection keeps its existing
provider-error policy. A failed first-generation binding can recover from the
stream receipt using the explicit attempt reservation after ambient accounting
context is cleared.
Generation binding, written after dispatch, waits for the money lock up to 45
seconds, and Stop/cancellation can wait as long.

### Sessions booked at an estimate

`python scripts/correct_estimated_sessions.py --manifest FILE --count N [--apply]`
makes listed settled sessions, whose amount was only an engine estimate, unknown
(`session_cost_correction.py`). The list holds `owner_choice`,
`total_original_cost_usd` and `rows` (`attempt_id`, `run_id`, `task_id`,
`expected_revision`, `expected_ts_last`, `original_cost_usd`, `cost_final: false`,
`corrected_cost_usd: null`, `evidence` with `path` and `sha256`). Without `--apply`
it only reports. One mismatch, a final, zero, unknown or partly paid row, a partly
applied list or another list over corrected rows refuses all; otherwise one
transaction writes all, and the same list again answers `already_applied`. The
evidence hash is recorded, not checked against the file.

Only the cost fields change, to those of a session booked without a price, and
`cost_correction` keeps the original amount and revision, evidence, reason and
list hash; the row keeps its time, so past periods lose the amount too. Custody
events and saved engine answers still name it. The cost pass restates the task
results and Wrap up receipts that copied it; the running server must know this
correction before it is applied.

Only the operator's separately authorized action on live history fetches a
generation, applies a price or corrects a session.

## 10. Residuals

- A subscription session's input axes are its harness's normalized split from
  2026-10-27 (unknown where the split is), the harness's own counters kept in
  `extra.harness_tokens`; older session rows hold those counters (Claude Code:
  the uncached rest), so token sums spanning the change mix the two. A sum no
  row reported stays null in the ledger, task totals, `/status` and Logs; the
  `/api/cost-breakdown` compatibility token fields, typed as integers, show 0.
- Boot index `attempts_provider_model_time` on `(provider, model, julianday(ts_reserved), attempt_id)`
  serves bounded single-route `inspect_route` reads (querying the exact qualified `provider@conn::model`
  key alone on named connections); `period_settled_calls` includes settled zero-write implicit-cache rows
  with `response_provider` and `physical_context.prefix`; `usage_period_reads.py` reads it in chunks
  for Costs and also selects credit evidence (raw calls by reservation, sessions by collection).
- `X-Claudexor-Account-Credits: 1` requests evidence, not permission. From typed raw `dispatch.creditAdmission`,
  `credit_admission_evidence.py` binds `extra.credit_admissions` to `extra.credit_operation_id`; session
  evidence stays under `extra.attempt_execution[].creditAdmissions`, also on attach-only review settlement.
  Costs counts selections in `[since, until)` by those stamps, not dispatches or bills. No session subtotal or
  estimate is attributed to the credit payer. Unpriced records can include sessions without a physical-call row.

- Durability on a name-tier mount is best effort, as it was for the journal:
  the store relies on the mount's own write and rename semantics.
- Two hosts sharing one data directory are not a supported configuration (the
  name lock is per host).
- Result-only edits do not dirty money: ordinary receipts maintain projection debt;
  a result-only accounting repair belongs to explicit repair/import.
- Absent owners keep `dirty_owners` debt. Successful absence rests until arrival,
  their own money change, repair or restart; a changed ledger epoch reselects all.
  Only a successful projection or explicit repair retires debt.

## 11. Local days and the month a limit counts

`usage_days.py` keeps one sum more: scope `day`, key `"2026-12|26"`, one row per
local calendar day. The transaction that writes a call moves its day by the same
signed difference as every other summary. A day carries the cash and the counts of
`_usage_rows.spend_delta`, no tokens, tariffs or windows. One row with the empty key
holds the money outside the days: calls from before the first month kept, folded
and pre-ledger history, rows without a readable time. All `day` rows together equal
`global` in rows and in the five cash sums (`usage_days.agree`).

- **Whose day.** The local day the call was reserved; without that stamp the day it
  was dispatched; for a one-time record (a session, an external dispatch) the day it
  was recorded. The month that admitted a call pays for it: a December estimate of $8
  that becomes $3 in January takes $5 off its December day and leaves January alone,
  and a call reserved at 23:59:59 and sent two seconds later belongs to the old month.
- **Without a price.** `unknown_unmetered` of a day counts only calls somebody is
  billed for. Sessions, the subscription engine and the local lane settle without a
  price by their nature and are left out (`day_delta`); `global` counts them all.
- **`meta.days`** is `{zone, since, counted}`: the IANA zone whose midnights cut the
  days (the one frozen with the monthly sum; before there is one, the computer's), the
  first month kept, and when a count last landed (null while the first one is owed).
- **A month** is the sum of its at most 31 rows (`Txn.month_bucket`), which leave the store as
  one: every open page asks for them again and again. The clock names it
  at each question, so on the first the sum is empty and nothing had to run or be
  written. While a monthly sum is set (`settings_setup_contract.monthly_budget`),
  whatever the store answers about the limit in force is that month's money:
  `Txn.totals()`, `summary()` and `exceeds_limit()` without an address, the global
  `usage_projection` and the writer's `_usage_projection`, both naming the month in
  `period`. `resolve_total_budget_usd` is the other half of the pair, so a gate that
  asks both knows nothing of months. A reader of all the money asks
  `bucket("global")` by name: breakdowns, the persisted totals, the audit of §9.
  With no monthly sum every answer is all-time and names no `period`.
- **The count** (`usage_days.recount`). A ledger that an older version wrote keeps no
  days, or days that no longer `agree`. The boot step `usage_days` then counts on a
  thread of its own (`start_count`), so no start waits for it. One short write opens the
  days, and from then on every writer moves them. One read takes the calls from the
  first of the previous month on, together with the stored day rows; if an older version
  wrote for longer than that, it begins with the month of the newest stored day. One
  short write adds to each day what the calls say minus what was stored, and gives the
  empty key the rest of `global`. So a writer in between loses nothing and is counted
  once, and of two counts at a time only one lands. Older days stay as they are unless the
  zone changes: then every kept month is read, for each of its midnights has moved.
  `since` never moves forward. A count that fails or is cut short changes nothing that
  was counted and is owed to the save of a first monthly sum or to the next start. The
  page says "Counting" only while one runs in the server's process (`count_runs`).
- **Before it lands.** The save of a first monthly sum counts the days before it is
  written (`sum_zone`). After a return from an older version the gates go on with the
  days as they stand. A month nobody counted, as in another data root an older version
  wrote, or whose days are cut in another zone than the sum's, is answered from its calls:
  slower, never "nothing spent".
- **What it costs.** 300,000 calls (a 700 MB ledger) take about three seconds of
  processor time, once, nearly all of it inside SQLite with the interpreter free, and
  8 MB of memory. In WAL writers go on meanwhile; with a rollback journal (§1) a COMMIT
  waits for that one read. A write carries one summary row more.
- **One day by work** (`gateway/cost_month.py`, the Costs page) is read from that day's calls
  alone, in short reads by their place in the ledger, under the same rule of whose day it
  is; so its rows add up to the stored day. 10,000 calls of 300,000 take under a second.
- **An older version** does not read the scope and leaves its rows alone. The journal of
  §7 does not carry them; the import that follows counts its days as it builds the
  store, so a new ledger is counted from its birth.
