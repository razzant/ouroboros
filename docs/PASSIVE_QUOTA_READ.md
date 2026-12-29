# Passive quota, resources and actor inspection

`GET /api/claudexor/status?view=quota` selects the passive projection before
`api_claudexor_status` calls the full Accounts builder. It takes precedence over
`include=models`; other status selectors keep their existing behavior.

`gateway/claudexor_passive.py` coalesces concurrent same-process callers per
`(owned_config_dir, model, request_kind, account_read_revision)` onto one
in-flight `Future` (`await_quota_payload` registers that keyed `Future` on the
event loop before dispatching worker I/O so simultaneous HTTP requests share the
first flight; shielded against client disconnect, never cached past completion,
independent copy per caller; `_quota_payload(join=False)` starts a fresh read),
discovers that home's loopback descriptor and issues exactly two concurrent
reads, with bearer/protocol headers kept server-side:

- `GET /v2/credential-profiles` for the account roster, asking for typed status
  reasons (`X-Claudexor-Profile-Reasons: 1`; an older engine ignores it).
- `GET /v2/quota?view=resources_freshness&requestKind=text` for one quota/resource
  envelope with per-constraint freshness and an explicit availability scope.

No handshake, catalog, doctor, status builder, provider refresh, runtime preparation,
daemon start or write. Full Accounts, delegated health and primary-route observation
share `claudexor_observations.read_quota`. Only dispatch preflight can consider
credits (§6.2); balances and consent never turn exhausted quota into available quota.
Full Accounts retains its existing operations read and diagnostics. If that catalog
advertises resources, an HTTP 400 or an ignored rich selector (neither resources nor scope)
uses one `GET /v2/quota?view=resources`; the complete fallback replaces the first
epoch. Missing advertised resources fails the facet, never authoritative empty.

Passive/inspection reads require no catalog discovery. An explicit HTTP 400 permits
view-only `constraint_freshness` (older engines reject model/kind keys); only its
explicit 400 permits plain `GET /v2/quota`. Transport failure, 5xx or malformed
success never repeats. Return one whole epoch, preserving each window's freshness.
Legacy facts do not prove honored model/kind filters: missing or mismatched
`availability_scope` never becomes exact availability, regardless of engine version.

## Response contract

`ClaudexorQuotaResponse` / `ClaudexorPassiveReadError` live in
`gateway/claudexor_contracts.py` and are re-exported by `contracts.py`.

| Field | Meaning |
| --- | --- |
| `view` | Always `quota`; an older core may ignore the selector and return full status. |
| `profiles` | Complete unchanged credential-profile envelope on success; `{}` otherwise. |
| `quota` | That quota response's `snapshots`, unchanged, or `[]` on failure. |
| `quota_absences` | Same response's `absences`; legacy omission means `[]`. |
| `resources` | Optional unchanged resource observations, never an admission balance. |
| `availability_scope` | Optional engine echo `{model: string\|null, requestKind: 'text'\|'image', basis: 'quota_block'}` of the exact requested binding, not a literal model-name matching policy. A sent selector alone proves nothing. Full status carries the same optional field. |
| `unified_accounts` | `reads.accounts` is `ok`: the roster is the unified model. False also covers unread/failed roster. |
| `reads.catalog` | Always `not_read`; no harness catalog or manifest filtering. |
| `reads.accounts`, `reads.quota` | `ok`: structurally usable (including empty); `failed`: attempted but unusable; `not_read`: discovery/client creation prevented it. |
| `read_errors` | Failed discovery/accounts/quota phases only; safe code and optional HTTP 400–599 status, never upstream text or credentials. |
| `timings_ms` | Nonnegative discovery, attempted facet and total milliseconds, saturated at 2,147,483,647. Concurrent times do not add. |

Read failures still return HTTP 200 with independent facet verdicts. HTTP success,
empty lists and missing fields are not proof that accounts or quota are absent.
`claudexor_passive.roster_error` decides the roster for this read and full Accounts:
object-list `profiles` (rows need `profile.harness_id` / `profile.profile_id`, any
`enabled` boolean) and object-list `accountPools` (3.6.0+); `harnessAccounts` is
unread. Its rows without `accountPools`: `account_model_unsupported`, not malformed.
An unread roster is never authoritative removal or an empty account set.

Full Accounts adds `profiles.login_capable_harnesses`: login-eligible IDs (the
catalog's `setupLogin`, or the manifests when the catalog is not current evidence),
or `null` for its unread fail-open. That list is the capability and nothing else:
a saved subscription account does NOT make its harness login-eligible, so an
api_key profile of the same harness gains no sign-in from its neighbour. A saved
subscription keeps its OWN row (the engine's `credential_kind`), whether its
program is missing or the roster read failed. The shared browser retains this
policy when projecting raw passive rows, independently of catalog membership and
read completion order. Before the first full policy, raw rows wait; legacy full
answers retain fail-open behavior. The passive endpoint's envelope stays unchanged.

Confirmed account PATCH/DELETE orders the engine call and its local confirmation
under one mutation lock. Reads never take that lock or run network work under the
status-memory lock. A read crossing confirmation omits its old account answer
(`reads.accounts=not_read`, `unified_accounts=false`), without discarding quota.
Full status may serve its corrected held roster as stale; passive status keeps
its existing empty/unread shape. A sign-in job seen settled (its snapshot, input,
cancel, reconcile or create answer) moves the same revision without editing the
held roster: nothing was written, yet the engine's word on that account may have
changed (Google refusing it where it runs, Claudexor #793). A read asked after it,
from any window, never joins an earlier flight. Unlike a confirmed write it asks no
census pass: a census read it crosses is discarded, claiming no sign-in or access,
and the census waits for its cadence or another request, as after a failed read.
The fence runs after shared-Future consumption
and again after the HTTP handler's thread await. Its ordering counters are private
to the serving process: no browser revision persists across a server restart.

Full status remembers each successful facet under its own observation time and
request order, with catalog memory separate for the models variant. A later
completion from an earlier read cannot replace a newer held facet. Its stamp is
the facet's completion, not the slowest diagnostic's completion. These are host
read times; engine quota/resource observation timestamps remain unchanged.
Optional `resources` keep their own request order, in this memory and in the browser
merge alike. An explicit list (empty too) observes them, and so does the absence
negotiated from a read operations catalog; an answered quota read whose operations
catalog was unread could not negotiate them and observed none, so it neither erases
the last observed list nor outranks an earlier read's own. Beside rows served as
`reads.quota=not_read` the list comes from a read at least as new as the answering
one (the browser owns it in ticket order); beside a failed read it is the last one, stale.

Quota requires object-list `snapshots`; present `absences` and `resources` must
also be object lists. Constraint freshness is all-or-none: if any constraint has
`freshness`, every snapshot has an object-list `constraints` and every constraint
has `fresh`, `stale` or `unknown`. Malformed membership or partial freshness fails
the facet. Resources preserve scope, usage kind, period, fee inclusion, units and
source fields without reinterpreting team resources as personal reserves.
Resources bind `target.{harness,profile_id}` (AccountTarget), unlike quota's
nullable `subject.{harness,subject_id}`.

Safe errors: `daemon_not_discovered`, `daemon_descriptor_unreadable`,
`daemon_descriptor_incomplete`, `daemon_token_unreadable`,
`daemon_endpoint_not_loopback`, `daemon_unreachable`, `malformed_response`,
`account_model_unsupported`, `protocol_incompatible`, `daemon_recovery_only`,
`observation_read_timeout`, `read_refused`, `read_failed`. A `claudexor_passive_quota_read` record logs
only verdicts, safe errors and timings, not exception text, paths or bodies: at INFO when the verdicts or
errors change and otherwise once a minute (the dated sample `engine_facts` reads), at DEBUG for the polls between.

## Exact configured actor

`inspect_route(route, subagent_id, role, period='24h', refresh_catalog=False)` (with
passive hidden alias `inspect_subagent(subagent_id, request_kind='text'|'image')`) resolves
the CURRENT TASK settings snapshot, not today's edited Settings. It returns configured
route/model/account/access/enablement, what an ordinary start gets (`start`,
`remote_placement.row_runs_on`) and independently dated cached observations
apart. Disabled configuration is not unknown live health; positive quota
availability is not permission, authentication, capability or execution success.
Direct API routes without a managed engine, and a start on another computer (its
last passive observation only; this Mac's quota never answers for it), have
unknown availability.
The tool works without any quota skill and never selects or starts an actor.
Resolution uses the offered catalog's reachable Main fallback, retaining disabled
saved rows; model-named effort is reported by the same owner as dispatch.

A local native session served by a deployment's work engine has unknown availability
(`work_engine_unobserved`): the service engine cannot speak for it even if both
have the same account ID. After settings load, a policy error while checking
the execution domain also leaves availability unknown. A failure to load
settings can stop inspection earlier. For owned routes, inspection sends the literal model/kind to
its passive reader and filters subjects locally. A strict account pin, `<harness>-default` included, matches only
its exact subject: never a healthy sibling or an unprofiled null window, which Auto
still sees. Only the engine judges applicability, freshness and `quota_block`;
the host matches no model aliases and infers no verdict from ratios or money.
Group rows and absences by (harness, credential route, subject id). A future
engine exhausted/cooldown reset wins even on a stale row, or beside free or
absent rows. Invalid (Feb 30, 24:00, +05:60) or passed resets do not block.
Undated exhaustion in exact text scope requires a fresh named Codex subscription
row with `exhausted` and `resets_at: null`: `blocking_constraints` names either
`codex:ordinary_usage_denied` or one id matching that same row's fresh, applicable
general 100% window without a live reset or cooldown. Join by id, not window
order: Claudexor can name `codex:primary` or `codex:secondary`. The 100% window
alone contradicts an older `available` verdict, even beside a lower counter for
that subject. Availability stays unknown; counters and dates are unchanged.
Otherwise available needs all rows fresh and engine-available, no absence, and a
finite window for the requested kind and every model (no model ids or prefixes).
In Auto one available subject suffices; one unknown prevents all-blocked. If all
are blocked, an undated refusal gives exhaustion without a timer or approval;
otherwise the earliest reset is a recheck. The engine owns admission.
`tests/fixtures/quota_subject_matrix` (engine-computed rows) binds the Python and
card readers. Migration: legacy engines without scope no longer
certify host-side quota exhaustion from raw ratios; the guard proceeds as unknown
to engine start admission. The engine POST still owns monetary admission. Neither
inspection nor this compatibility behavior guarantees a later start will succeed.
Available-subagent cards likewise use only exact echoed text scope and engine
verdicts. A generic full Accounts echo cannot certify a particular actor; account
and catalog facts (including a base-only `[1m]` qualifier) stay visible with
`Not checked`. Only while the engine's pool offers no account does a card judge by
that echo: live blocks on every subscription account in rotation are a limit (for
some models, where a window has models of its own); any other cause is the engine's
`reason`, quoted where it gives one and never read. Resource merges bind scope to
quota: retained rows keep their scope; unproven or mixed-scope replacement clears
it. No new request is made.

## Subscription census

`subscription_census.py` reads this passive path (`_quota_payload(join=False)` so a pass triggered by a refresh request
never consumes a read begun before that request: the roster and one quota epoch, no handshake
or refresh) from its own maintenance duty: every 600 s while a task runs or a direct actor works (a pending-only queue
reads nothing), or at the next tick after a refresh request, never sooner than 15 s after its previous pass. Any
process leaves one when the engine refuses or settles a run, a review thread turn, a reviewer seat (a plan fan-out
seat included) or a model call (its create included) on a spent window or quota pool (a structural pool excepted; a
plain rate limit asks nothing), or Settings confirms an account created, enabled, disabled or removed. Each dispatched pass removes the
request it answers, failed read or not, so an engine that does not answer is asked again only at the 600 s cadence
or on a newer request, never in a 15 s loop (on 21.11 the managed engine stalled under load with a full accept
queue), and a restart never answers an answered request again; an engine never provisioned is never asked. Per
family it counts the enabled named profiles of a subscription credential kind
(`gateway/onboarding._SUBSCRIPTION_CREDENTIAL_KINDS`), each judged by the shared `quota_availability` on its
subscription-route rows and absences alone (`vendor_native`; a paid key's rows of the same id stay out):
verification failed first (the engine's verification read literally: neither `passed` nor `not_run`, so it never
counts with room; it is not the Accounts page's sign-in rule, which shows an account Google refuses where it runs,
Claudexor #793, as signed in and warns), then the engine's at-limit and with-room verdicts, then its unknowns
by cause (no measured general window, no quota source, not freshly read). Profiles with room add each window
length's highest fresh measured share (least and greatest over profiles, cut to two decimals, with their coverage,
or that no fresh window measured them); model-scoped blocks still ahead count once per profile and model list (the
engine's prefixes when it names any), with the earliest reset to the nearest minute and, when that block's row is
stale, the time it was seen. The census adds no availability interpretation: the rules above stand. Its dated result
is `state/subscription_census.json` (PERSISTENCE): rewritten when what it states changes, its `since` (shown to the
second) moving only with the counts, resets and blocks; share ranges, their read time and a stale block's `seen` are
refreshed but never make the part due (the owner's 1A). A roster that names no subscription account is a stored
`none` whatever the quota read says. The round's facts row reads only that file (ARCHITECTURE §6) and is rebuilt,
not reused, when a part is due. A failed read, a missing descriptor or a text scope the engine no longer certifies
included, is recorded once a failed streak has lasted 600 s and keeps the values; its text names the last confirmed
read and the code beside the counts epoch and the shares' read time. Only an accepted read that is stored (or already
was) confirms. The part goes to the foci that may choose an executor (`subscription_census.chooses_executors`): every
integrating focus, a Presence task whose ceiling grants an executor or reviewer tool, and a delegated focus with an
acting profile or the delegation right and an entry it opens (the scheduler or a direct start), a tool its contract
withholds granting nothing. Disclosed: after an idle period the file is as old as that period until the duty's first
read lands; after a restart `confirmed_at` is the stored one; a duty that stops silently cannot say so; a request
whose read failed waits for the cadence or a newer request (a pending file stays pending that long); two value epochs
inside one second compare equal; an owner's quote that spells a whole quota part can stand in for one.

## Primary-route observation

While a fallback acts, `primary_route_observation.observe_primary_route` asks
`claudexor_observations.quota_observation` about a Claudexor primary's exact
model, `requestKind=text` and pin or Auto, before its catalog check. One deadline,
the observation's shared 3 s budget less caller bounds, covers
`read_owned_gateway` and every legacy view (`read_quota(timeout_sec=)`;
`quota_state(timeout_sec=)`); no roster is read.
The catalog gets the remainder, and a spent budget reads nothing more. The row
carries the unchanged `quota_availability` verdict (`scope: quota_only`) beside
every scoped snapshot and absence row, none dropped: subject, source, `observed_at`,
freshness, fresh/total windows and the engine's own state and reset, never plan
labels, ratios, money, roster contents or absence prose. `read: failed` (safe code), `not_read`
(`observation_deadline_elapsed`) and an empty `ok` stay distinct. Auto rows cover
every engine subject of the harness, enabled or not. A stale same-subject source
keeps the aggregate unknown unless a live dated block remains. A newer `observed_at`
alone is not a changed fact; ageing into unknown is. Nothing refreshes, starts,
selects or generates; `tests/test_primary_quota_observation.py` drives the loop.

For an unchanged primary binding, checks are at least 120 s apart. A changed
fact re-emits the whole set into context, including unchanged rows. The
recorded 43-row sample was about 9.4 kB per emission. The interval bounds
cadence, not cumulative context cost. Actual emission frequency is unknown;
token price was not measured.

## Limits and checks

`POST /api/claudexor/quota/refresh` is an owner act: the engine refreshes ordinary
limits itself, so no client asks providers in the background. A request joins an
identical one still in flight for the same owned home and exact target (body-less
full included) and never reuses a completed attempt or failure. `refresh_attempt`
carries the host attempt's original `started_at`/`completed_at` and per-response
`reused` (joined). A joined attempt began earlier: it never fences newer passive
reads or retires failed reset readback; full and exact replies merge per-subject
observation clocks and resource-facet clocks. Full and exact-target requests remain
separate: an older engine's full success cannot satisfy its unsupported
exact-target operation. Reset/receipt operations are never cached or retried here.
A reset's readback closes only on a new attempt begun after its receipt with fresh windows and
`resets` for that account: an authoritative absence keeps `Reset requested · usage not updated`
and its stored request (display only).

The browser keeps two orders apart (`claudexor_observation_reads.js`). A row write and a
Refresh's or receipt's own reading fence the status reads begun before them; only an answered
read dates a facet, so a write, refused or confirmed, never turns a lost status request's
last-known roster current. One account's reading speaks for that account, from its completion
until a quota answer or a lost status request begun after it; a status request lost earlier
retires nothing, and a joined attempt neither adds nor removes a reading. A Refresh of every
account also dates the quota facet, never the roster.

Accounts and quota reads are independent, not one atomic engine snapshot.
Successful transport does not refresh observations. Display each constraint's
freshness; legacy aggregate freshness does not prove independent freshness.
Preserve the last dated roster/value on read failure, not an invented zero.

The roster producer still calls `readHarnesses` through a config-versioned cache;
a cold/config-changed cache may run `statusAllForAccounts`. This core path removes
unrelated diagnostics, not that engine-internal latency. The absent `daemon`
field is not a daemon-down observation. Engines without `resources_freshness`
(including 4.2.0) refuse it with 400, so each quota read pays one extra
GET, older engines up to two; the negotiated view is deliberately not cached.

`test_claudexor_quota_passive.py` drives the real handler and synthetic gateway,
including exact selectors, single-flight coalescing, no lifecycle work, concurrent facets, catalog barrier,
malformed/legacy/freshness cases, safe diagnostics and the shared roster decision.
`test_subagent_inspection.py` covers configured snapshots, strict subjects and the public registry;
route/review tests preserve dispatch and account-pin behavior.
