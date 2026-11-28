# 6.4 Agent Core — Self-Modification & Review Stack

This part gives me safe self-change and my immune system. `prepare_self_change` gives me an isolated candidate worktree of my body (Cyber Pro may choose `in_place` explicitly); commits pass the Git and preflight gates; `review_change` sends one frozen change (index, worktree or a base..head range) to the review pool, which scores it under installed governance, and a result to its result review; its system surface (`/review`) runs one row (by default the direct Main row) that reads the whole system and writes a report asking no verdict; skills go to `skill_review` and plans to `plan_task`. Paid review cycles share `OUROBOROS_REVIEW_MAX_CYCLES`, and read coverage is diagnostic, never a veto.

### Review delivery

`review_execution.py`: `api_chat`/`agent_session` are kinds, vendor/harness the target. `session_route_for_review_slot` freezes preparation, health and dispatch before send, with no fallback (`ReviewRouteUnavailable`). Packets allow two sends (transport/empty-output recovery or format repair), never after unknown dispatch. Hosted seats use one instructed Claudexor session with pointers and tools, not an API pack; delegated transport owns custody, cancel, recovery and settlement. `review_execution_projection.review_actor_progress_text` reports route, answer, observed harness/model/account or refusal: $0 means unsent; a requested effort/model proves no observation. `review_session_reads.session_read_facts` yields `harness_observed` ranges, diagnostics only (The coupling question).

**Rights.** `ReviewSlot.session_access`: `full` default, `workspace_write`, `readonly` (explicit or absent). `review_checking.py` freezes writable Git/skill copies after trust checks; folders stay live. Unknown starts retain copies (PERSISTENCE); native recovery checks the frozen tree and keeps named evidence. `review_thread_continuity` keeps turn geometry; engines without it refuse. Generic product capture refuses reviewers.

#### Native tool-round episode

`review_native_episode.py::NativeToolRoundReviewExecutor` serves native API and deep self-review rows: reads stay on canonical roots under `local_readonly_subagent` with network off. `review_native_images.py` stages `view_image` pixels by hash (docstring). Commit/change/preflight use two-part briefs; assignment and source manifest share one cache marker.

P13 permits no round or character cap; deadlines, timeouts, ledger and provider limits still bound sends, and layout hints choose inline versus paged sources, never execution. `native_context` records serialized characters, window evidence, previous usage and output allowance, never free tokens. Image receipts separate source hash, delivered pixels and unavailable input; attachment or captions prove no inspection. `compact_context` keeps authored views. Receipts record `ctx.last_read_view` / `display_map` ranges, not coverage (§6 The coupling question).

Unavailable schemas are `not_dispatched` at $0. Unsupported image routes or window refusals leave named gaps and originals, and the episode continues with text; text-only overflow fails. Episodes leave custody and usage; a paid send is never relabelled unstarted; historical failures stay readable. `triad_review.default_output_contract` supplies the default surface shape.

#### Late completion and typed refusals

Before CAS, `review_seat_outcome` applies the declared contract: any assigned FAIL fails the seat; PASS needs all assigned parts. Gates, records, cards and late collectors share the outcome id; rows without it parse their saved contract without paid extraction. The manifest binds task/slot/operation/subject/contract/roster/attempt. Pending, unreadable, mismatched or unknown outcomes keep custody; all use `custody_root`. `delegated_start_unrequested` proves a $0 refusal. Plan/Skill collection cannot revive tasks or enable skills. One `review_model_error` emitter reports losses; detach and Pause stay pending; restart may lose a seat (`review_run_cancelled`, `interrupted`).

Paired texts stay separate (`review_verdict_extraction`). Only a complete final all-clear under the sent contract stands on its own. Light can extract the pair once live, keeping proven final blockers; without a valid reading only those count. A transient gap defers an undecided seat; explicit collection retries without model calls or reopening verdicts. Plans and reports use the final.

The run owns custody. `review_custody._rejoin_window` keeps its original window (`requested_at` for unbound starts; floor `NESTED_SETTLEMENT_MARGIN_SEC`); `recorded_review_assignment` pins request/slot. Attach-only reads never send. With retained invocation and exact request, a live author's unbound start holds the wave pending for same-key rejoin. Lost seats keep their cause; only settlement names the author's end (`review_pause`). Poll observation failures to terminal or deadline: unreadable expiry stays `in_flight` (`ReviewPollUnavailable`), never resent; deadline-observed success is `late_success_accepted`. Released custody stays unresolved; notices and cancellation preserve model text, authorship and hash.

An empty pool (`pool_empty`) reviews on Main alone as one native seat `main` (`review_pool_slots`; §7 Review pool: malformed catalogs refuse Save and review; naming an off/unknown row refuses, never rerouted). Technical failure and commit permission are separate facts: producers keep a failure's origin beside the original status and findings, and what Access permits is the protocol's rule (DEVELOPMENT "Review & Commit Protocol"); neither changes quorum.

### Own-body candidates

Body authors (queued roots, owner turns, evolution cycles) write a task-owned worktree `candidate/<task>` of serving HEAD in the isolated worktree root, so unfinished edits never enter serving imports; a `kind=body_candidate` row rebinds it across retry, Resume or new worker. `prepare_self_change` provisions it; body writes, `git_pr.BODY_WORKTREE_TOOLS` and acting `self_worktree` children enter `body_candidate.authoring_seam`; earlier reads stay on serving. Light mode, capped trees, subagents and the managed-update resolver get none (an acting subagent's call, offered only in Cyber Pro, answers with the folder its parent chose; `resume=` refuses); Cyber Pro may pick `in_place`; Git-confirmed non-Git bodies edit in place; Git bodies off a worktree root and failed probes (Git's reason or error class) refuse `CANDIDATE_UNAVAILABLE`. First binds and explicit receipts list open neighbours' changed paths.

Binding points `repo_dir`, `system_repo_dir` and `branch_dev` at the candidate as one body identity, never an external workspace; explicit workspace/room folders stay the planning base, and `serving_repo_dir` owns governance, restart markers and rollback. Candidate and admitted body-child processes run in `<candidate>.env` (`test_environment.isolated_environment`: private HOME/data, venv pip, no credentials or global Git config; push/provider calls need another cwd); setup failure refuses `CANDIDATE_ENVIRONMENT_UNAVAILABLE` rather than borrowing the serving environment.

The root owns the candidate; validated continuation or `prepare_self_change(resume=…)` transfers it only from a terminal owner with settled ledgered processes, never by room, name or date. Attribution uses original/prior basis or creation `base_sha`, not today's files: proven late capture is superseded with history intact, other observations keep uncertain dirt. `commit_reviewed` retries missing attachment, never auto-pushes, and writes neutral (carriers unchanged, no tag), numbered (all synced, tagged) or development-marker (all but links and history, no tag) commits, never a partial bump. Copies without unique work expire by last use; unique work pins to `refs/ouroboros/candidates/<id>` before removal under `body_candidate.verdict_holds`, and a nested `OUROBOROS_RETAINED.txt` keeps checkout and environment.

Adoption is deliberate and restart-bound (`body_adoption.py`; re-verification and arming: its docstring): `request_restart(adopt_commit=<sha>)` (caller's claimed reason) or an evolution restart authorizes one exact reviewed commit on serving HEAD (`authorize_row`; Cyber Pro logs a gate exception; constitutional changes require a numbered release outside Cyber Pro). The old generation never writes the tree, the candidate's engine pin decides the owned daemon first (§9), and owner Restart/Panic never arm or wait so stuck stops never hold the owner hostage. Switch and recovery live in §2; `settle_on_boot` marks `adopted` only for a bootstrapped, supervisor-ready generation that attested the switched tree before its imports, attaching outcomes (`body_adoptions`, card row, `official_relation`, and running commits landed over review FAIL/no verdict via `review_overrides.py`) to the authorizing task.

### Git and commit review

`mutation_attribution.py` records root baselines (`capture_root_baseline`) and adopted predecessor changes (DEVELOPMENT "Mutation Attribution Rule"). A stale/ambiguous baseline blocks automatic staging for review to weigh; in a candidate an explicit selection may name uncertain paths or pass an overlapping moved base (never re-anchored), its facts reaching brief, handback and next epoch. `commit_reviewed` stages only attributed paths (explicit subset, `GIT_NO_ATTRIBUTED_CHANGES` if empty, reviewed paths if omitted in continuation), while managed updates keep whole-tree authority. Terminal dirty-only counts (including `attribution_uncertain`) ride execution facts to live/history cards with paths/HEAD in Details; failed scans stay unknown, clean commits stay silent, and outcomes stay apart from adoption.

Commit prep preserves native merge state (the current branch is never checked out again, no switch runs during a pending merge or after a failed state read, and path-only unstaging keeps `MERGE_HEAD/MODE/MSG`). One staged fingerprint binds tree, ordered parents, VERSION, expected/existing tag and binary diff and is rechecked after commit before success or push; release tags are never silently accepted or retargeted. Seats inspect that snapshot and mutation stales its binding; the early look changes neither tests nor binding. Managed resolution reviews M0→S (`tools/review_subject.py`) while binding S to the index; `release_sync.sync_release_metadata` projects carriers (`VERSION_CARRIER_SPANS` / `substitute_carrier_spans`). BIBLE owns authority, CHECKLISTS criteria, DEVELOPMENT procedure; GitHub child commands append existing `platform_layer.common_tool_directories` to PATH, and process bootstrap prepends them once without shadowing selected Git.

Outcomes return whole with `review_reference` before Git; `shown_outcomes` names what was rendered, and an unshown later outcome refuses continuation until collected free (Cyber Pro states gaps). Author continuation (`author_disposition`, own or recorded-Continue) binds current candidate, discloses drift and reruns preflight/tests/Git checks without critics (`reviewed/review_only`, pending `reviewing/late_wait`; evicted free rows read settled records); evolution receipts keep actual `triad_scope_status`, never an inferred PASS.

`owner_pause.run_operation` guards commit, tag, post-commit tests and push: Pause after review refuses an unsubmitted commit, while a handed-off commit succeeds with later steps marked not started; after Resume they are the author's explicit work, never a new commit. Managed merges keep `postcommit_resume` so `commit_reviewed` rechecks HEAD/clean tree and finishes tests/smoke under the receipt's review without a new commit or rollback (`git_managed_postcommit.py`).

`pr_merge` reads gh comments and a same-PR GraphQL snapshot before new intent; early read refusals show sanitized gh diagnostics. `merge_receipts.py` records intent before one exact-head REST merge as the selected gh identity. `review_record_id` binds via `base..head` or an exact-merged-SHA `commit_landings` row for index/worktree. `checks` records runs/failures/omissions (missing stays unknown); merge/squash carry `update_qualification`. Declarations do not prove PASS; reviews do not veto. Unknown/queued only observe until `NO_EFFECT`, merged readback or a Resume naming settled unknown frees custody (`continue_receipt_id` gates one new request; links survive trimming; `github_read` reads status); shell/web merges lack receipts.

`github_read` runs read-bound (read-only children too) GET/query paging with disclosed cuts, needs no checkout for `repo` reads except `{branch}`, and keeps logs/artifacts unextracted with bytes, size and sha256. `github_write` records actor/readback receipts (Hub shares `github_pr_identity.py`): PR methods need expect.head_sha (base_sha to `create_pr` or retarget); `update(kind="pr",target=N)` edits title/body/base by one REST PATCH at the read PR's URL (no read:org) or toggles draft separately. Nonatomic precheck → one send → readback; unanswered sends are looked up, never resent; failed/lost sends stay unknown, but a PATCH 4xx with every sent field read back unchanged is not applied.

#### Commit review evidence

`review_evidence.capture_commit_review_evidence` freezes selected browser/vision calls and same-round attachments (including unavailable-image gaps) once per attempt, after free admission and before look and wave, into one canonical handle: native seats read canonical ranges, sessions get identical bytes in ignored `.review-drive/<task>/<sha>.txt`, and packet seats get a bounded disclosed partial view. The trace keeps exact redacted arguments and the next visible response of the same execution; adjacency never attests visual inspection. Pending rejoins restore the handle and cleanup waits for physical custody.

#### Hermetic preflight proof

Only `preflight_runner.py` mints `ctx._preflight_test_proof` after green lanes and teardown: HEAD/tree/index, pass specs, isolated env, Python and Node. `test_selection.py` selects tests (release-only text normalizes EOLs); `preflight_inventory.py` reconciles executed IDs. Pinned `preflight_reading.py` summarizes a blocked pre-commit pass from its own artifacts without retry. Each seat gets frozen `preflight_execution`: `status` alone claims proof; `observed` carries other runs, checks and whole credential-redacted diagnoses.

`preflight_qualification.py` uses exact-commit evidence for adoption/evolution publication. Complete runs (all lanes, two workers or the one admitted) write shared unsigned `state/preflight_receipts/<key>.json`; schema 2 records exact-commit selections, never full runs. Identity binds Git, Python metadata and loaded source, not evidence paths; forgery, other executables and unrecorded package edits are outside trust. Tiers: DEVELOPMENT §14.

#### Commit preflight

`preflight_review(deterministic_only=True, source="worktree" | "index")` returns free diagnostics before sync, staging, review-state access, provider checks, tests or fingerprints: `commit_admission.release_metadata_diagnostics` checks VERSION, carriers and P9 (managed integration keeps the official version; index diagnostics and review-only cycles admit contributions), reporting source, status (`clean`, `blocked`, `unavailable`, `not_applicable`) and findings without state writes; `book_balance` labels worktree bytes (`reference_books.py`) without blocking locally. Syntax and critic review are separate.

An optional early look — `commit_reviewed(preflight_reviewer="<row>")` via `commit_gate.run_commit_preflight`, or standalone without tests or release-metadata sync as `preflight_review(reviewer=…)` (`tools/preflight_review.py`; `advisory_review` alias) — runs `review_change(subject=worktree, surface=preflight, reviewers=[row])` on the system repository with one enabled catalog row (by id or handle, pool member or not), after the free checks and tests and before the wave. It informs without gating, spends the code-review allowance (inline, never the wave a new panel needs), holds no commit custody, and carries `surface=preflight` so it never answers the commit panel; commit `preflight` records `performed` (record, row, aggregate), `not_performed` (never an audited bypass) or `skipped` (`skip_advisory_review=True`).

`commit_gate.deterministic_preflight` runs on every commit (even skips): size headroom, `review.diff_pulse` and readiness as information (readiness lines go to owner progress and the events log), then blocking staged release-metadata and `.py` syntax checks. The diff pulse (metrics since `reference_books.contribution_base`, books' balance and one question; a staged pulse sizes modules and books from the index; no threshold; docstring lists each fact) ends every system-repository edit result and heads each non-managed body subject's brief. Tests run unless `skip_tests` (always on managed resolutions). `git_review_cycle` checks authorization/unresolved work before staging, binds the candidate before admission and revalidates before the wave; nothing projects `repo_commit_ready`.

### Review stack

`review_cycles.py` owns the shared paid-cycle cap `OUROBOROS_REVIEW_MAX_CYCLES` (a positive integer or `unlimited`; anything else fails closed to the shipped default, §7) across three pools: per root task, paid `review_result` waves, counted independently of the mind's responses, plus free rewording reminders, and paid skill waves (manual lane: per content version); and paid code-review waves (`paid_review_pool`: `review_change` and the commit gate share one allowance per tree and repository, Continue included), counted from attempt rows at dispatch so the cap counts money. What consumes capacity is DEVELOPMENT §5's. The last wave permits author reaction, and `unlimited` lifts only the count, not ordinary task rails (§10 invariant 17).

Review waiting has six independent axes:

| axis | bound |
|---|---|
| transport | dead-socket read bound |
| operation | typed active-operation lease |
| logical | slot/task deadline |
| policy | budget / cancellation |
| absolute | task ceiling |
| aftermath | late-result custody |

#### Physical custody

`review_custody` owns workers and operation IDs across all axes; permits belong to physical workers until durable settlement, never drains or free rejoins, and `review_wave` shares the first detach so consumed mail strands no sibling. Pause fences unsent starts even after Resume, wait-only exits never (`review_pause.left_wait_only`). Outer failures persist before readiness; progress says "answered" only for parsed answers; seats publish execution at settlement.

Capture state proves custody: `dispatched|unresolved` without terminal HTTP status is custody-lost and never resent; only explicit `__cause__` or typed metadata proves pre-dispatch. Answers and terminal errors settle even when empty; socket death stays `provider_outcome_unknown`, never another paid route. Transport defaults never cap reasoning; windows narrow to the owner deadline minus finalization reserve (spent windows refuse at $0; commits have no outer cutoff), `review_live_join` keeps remaining window and Pause/Stop controls.

#### Paid stamp and owner custody

`review_dispatch.py` stamps `paid` write-ahead at each delivery's physical dispatch via one once-only, idempotent `ReviewPaidStamp` per wave (packet row, native paid send or replayable session `START_REQUESTED`); assembly, pre-send refusals, replays and rejoins skip that seam, so $0 attempts never spend cycles, and neither a worker outliving its caller nor a crash after dispatch loses the fact. Concurrent seats await the write; commit review and `review_change` (result and skill waves too) fail closed on write error while others stay fail-open.

Before the wave, one locked write records the reserved roster and operation IDs in the attempt row, bound to server session and pid (`review_owner_custody.py`); the first send sets `paid=True`. Delegated seats patch `pending_invocation_id` before POST; missing/mismatched operations on resume are `custody_lost` on every install. Owner loss is proven by pid death, never elapsed time, because a TTL would turn waiting into resend authority.

Delivery is a catalog-row property (`reviewer_slot_config.review_pool_slots`, §7). `OUROBOROS_REVIEW_SESSION_ROUTE` (`review_execution.REVIEW_SESSION_ROUTE_ENV`) sets one shared `harness[=model][:effort]` session target (defaulting to `OUROBOROS_SUBAGENT_HARNESS` when unset, so one delegated route is configured once); unparseable values disable review sessions with a warning instead of re-routing.

#### Surfaces and money admission

The review surfaces:

- Change review (`tools/review.py`) applies the layered Change Review Checklist (Body Layer joins the universal core on the body; `review_helpers.load_checklist_layers`) under `config.adaptive_quorum`: one wave, two questions, one quorum (§6 The coupling question).
- Parallel orchestration (`tools/parallel_review.py`) builds/fits every brief before dispatch so assembly blocks cost $0. `tools/review_admission.py` discloses estimates by actual send; `review_wave_budget_gate(surface="commit_gate")` passively prechecks known spend against `TOTAL_BUDGET`, root and group (refusals record `$0 not_dispatched` per seat and `review_wave_budget_insufficient` with `binding_axis`; per-seat reservations enforce mid-wave; exceptions fail open with `review_wave_admission_unavailable`; session seats ride the owner's subscription, neither priced nor awaited).

A $0 refusal stays a typed `not_dispatched` fact (`operation_state='not_dispatched'` in the denominator), never a synthetic actor or DEGRADED panel. Result (§6) and skill (§13) waves share quorum and transports with one question each; the result record binds to the task's delivered answer, the skill record projects into the skill's run gate.

One pool, many subjects — who calls the wave and what each seat is asked:

| subject | caller | questions |
|---|---|---|
| the body's staged index (a commit) | `commit_reviewed` — the gate | pool seats (reason when narrowed; Cyber Pro composes); change + coupling on retrieving seats |
| the body's live worktree before a commit | `commit_reviewed(preflight_reviewer=…)` / `preflight_review(reviewer=…)` — the author | one enabled catalog row, same two parts by delivery; informs, never gates |
| any root's `index` / `worktree` / `base..head` | `review_change` — the mind, by judgment | same two parts under root's layer; `coupling_only` critics answer `[coupling]` (`review_ledger.seat_parts`) outside quorum |
| an intention | `plan_task` | Plan Review Checklist; `ask='council'` (full pool) or `ask=[ids]`; body plan first ask names a marked row (reason when narrowed) |
| a skill payload | `skill_review` | Skill Review Checklist; pool or named rows with reason |
| a task result | `review_change(subject="result")` (mind, or host at Required delivery) | one result question (Required narrows with reason, host floor `chosen_by=host`); no coupling |
| the running system | `/review` — `review_change(subject=system, surface=system)` | deep self-review report from one enabled row (default Main); no verdict |

**One organ per subject.** Plans use `plan_task` (§6 Plan construction and review), where nobody votes; staged changes and task results are frozen subjects: no vote erases a finding and there is no consensus round. A blind-first cross-check (only the raising seat withdraws) reopens only on recorded evidence of lone-critical churn, dialogue-only defects or dominant false-critical cost. Scheduled children never sit; helper checks record `review_replaced_by_subagents`, never a verdict.

**`## Review`.** Semi-stable snapshot block after `## Available subagents` (`subagent_runtime.review_facts_block`, never last execution): `source` (`structured`; `empty`, a readable catalog with no marked row, with `pool_empty: true` and `main_self_review: true`; `error`, a malformed catalog or refused migration; `unknown`, an unreadable document with no frozen catalog), `mode`, `rule`, per-seat `seat_id`/`subagent_id`/`model`/`effort`/`delivery`, `surfaces`, persistent `coupling_unanswerable: true` (when no seat retrieves, commit-gate reviews end `NOT_PERFORMED`), `pool_without_credentials`/`no_pool_row_has_credentials` (matching `GET /api/review-pool` and Settings → Agents) and `migration_snapshot`. Dynamic `## Review seat activity` and bounded `## Review records` (`omitted.records`) ride in the changing part.

#### Subject operation

`ReviewSubjectSpec` (`tools/review_subject.py`) names root (`system_repo`/`active_workspace`), kind (`index`, `worktree`, `base..head` with ancestral base), surface and layer; `freeze_subject` pins `FrozenSubject` (`diff_sha`, both trees) once. Reads use subject root while governance always uses serving checkout (`governance_root`), so candidates supply subjects, never rules.

Only a synchronous gate reads live system index against HEAD (`is_gate_subject`, `capture_staged_diff`); other subjects and receptive waves use `isolated_checkout` (a detached parent worktree with the frozen patch staged) at `state/review_checkouts/<token>/` per task round (`checkout_token` holds open custody for rejoin); packets, briefs, rungs, manifests and retrieving seats read it. Non-body subjects skip release preflight.

Identities separate reuse (subject/panel/contract/round, excluding governance), round (intent + `since_review`) and retry (physical custody). New intent spends its pool's allowance; rejoins restore paid roster, exhibit and dispute input before catalog lookup.

Reference-only `review_change` (`tools/review_collection.py`) collects masked answers at $0 without subject/brief/panel, tests or cycle; a busy attempt-row write can be collected again. `continue_seats` continues the offered seat's request and window, re-owning its copy before POST. Undisposed `commit_reviewed` resumes only this task's exact uncompacted staged gate. A verified Continue collects a predecessor's attempt on its retained drive, continues only seats it selects or decides on its feedback, and owns its wait's notices/cursor; the old gate stays closed.

Panel asks accept explicit-ID `wake_on={senders,tasks,runs,reviewers,wake_at}` (`review_waiting.py`; default and pinning: its docstring). `model_sleep.terminal_readiness` wakes on canonical answers/unavailability (not raw/pending/extra seats); Pause/Stop/owner input/child questions win. Peeks never ACK (transcript stages cursors, checkpoint saves) and mail ACK releases no room duty; prose reparks on recheck; record/attempt persist before subscribing. API loss stays loss, remote live/unknown stays pending, and system reports stay synchronous.

#### Change review on any root

`review_change` runs an optional wave on active, system or admitted workspaces, writes the ledger and never commits (unattached tests stay `NOT_RUN`; bad args, missing repositories or empty diffs refuse at $0). Acting children review only their write root (no whole-system review, self-approval or commit), readonly children gain none, parent integration stays independent, and rejoins may compose a panel only to choose a retry key while the recorded roster stays authoritative.

`body_fact` picks checklist/composition (`treat_as_body` raises only unknown). `compose_review_panel` enforces marked rows outside Cyber Pro (unexplained narrowing refuses at $0; omission = `full_pool`) and allows free composition in Cyber Pro (`reason_missing`); marked seats count, added critics do not (Cyber Pro alone: `no_counted_reviewers`, own retry key). `commit_reviewed` shares `commit_gate.compose_commit_panel` via context-local `composed_review_pool` because gate readers take no argument path; waves keep separate pools. Effort orders the wave, author questions reach brief/record, FAIL is advice, and body lands via `commit_reviewed`/`vcs_commit_reviewed(root=system_repo)`; other roots use Git.

`review_change_custody.review_state_root` owns attempts canonically (moving only re-entering task child-drive rows); late readers follow it. Paid rows pin `review_budget_repo_key` from copy provenance so a copy, its source and a parent's preflight look spend one pool while physical identities stay distinct; commit-gate rows stay on the committing drive, an own drive's paid waves noted canonically (`note_paid_code_wave`), history reads both, the cap is read at admission without concurrent reservation, and exhaustion records `NOT_DISPATCHED/review_cycles_exhausted` only for new waves.

#### Review ledger record

`review_ledger.py` (index/retention: PERSISTENCE) owns `state/review_ledger/<record_id>.json`: subject/brief, seats, requested/observed routes, answers, decisions, `commit_landings`, tests/cost (`review_reference` selects; wave/record IDs bind paid actors and attempts/slots; `load_record` separates absent/unreadable). Preflight reads checkout heads and incomplete history stays unknown. Unknown models add no diversity, pending/free refusals stay `NOT_PERFORMED`/`NOT_DISPATCHED`, seat `usd` survives failure (absent/estimated is null), wave costs retain gaps, author continuation is no verdict (`evidence_at_decision`, `landing` after Git), locked settlement keeps terminal facts/provenance/choices and distinct findings over pending without duplicate replay or cost, and the ledger never gates.

`artifacts.store_actor_source_bytes` retains texts before indexing and unresolved rows keep bodies (`prompt`, `response`/`failure`, `historical_source_refs`, `pending`, read via `seat_text_source`; host-stopped waves write `wave_failures`; §10.1). `review_projection` isolates gaps; `gateway/task_reviews.py` serves owner-resolved pages and exact reads (Plan ignores retry aliases; skills: `/api/tasks/`) with hashed safe bytes and full causes before display bounds, implying no retry or verdict.

`review_history.py`, `plan_review_artifacts.py` and `plan_record.record_history` project decisions once via mirrors, keeping unknown fields/paid artifacts; `review_history.subject_comparison` freezes inter-review deltas into `dispute_input`. `review_history_view.py` maintains one 6A `[Current review decisions]` row (contents, append rule: its docstring), and `compact_context.review_notes` shortens or groups selected history (references bind observed versions) without altering closure/verdicts. Selections stay independent across cold context, packets and Continue, keeping missing sources as gaps with no automatic author/read gate.

#### Session identity

`gateways.claudexor.final_attempt_facts` binds model/harness/profile strictly to one final-attempt row in `final/telemetry.yaml`, never backfilling from echoes or earlier attempts. Live/late facts preserve absence and raw labels; same-spawn catalog proof verifies exact IDs (falling back to prior checks without proof). Identity changes neither quorum nor routing; custody and billing remain authoritative.

#### Structural gates

Structural gates enforce code size (BIBLE P3) over `ouroboros/review.py::iter_gated_modules` (excluding tests; shared by smoke, `codebase_health`, census and byte gate). `ouroboros/size_ratchet_manifest.py` is the generated, data-only debt register (DEVELOPMENT "Module Size & Complexity"); `validate_size_ratchet` checks live/staged exactness, shrink-only transitions against `HEAD` or parent without history replay, and rationales for touched 1001–1600-line modules (`touched_band_errors`; also pairwise); readable absence alone bootstraps so forks inherit no topology debt, and an unreadable authority or staged tree keeps live findings plus `partial:`, never a clean pass. Official CI blocks in `size_ratchet` while local surfaces warn; without branch protection a red lane is a signal, not a merge stop.

`context_runtime_facts.storage_fact`/`vitals_fact` and `context_first_hour.py` supply dated non-gating disk, body and setup facts (absent sources omit keys or are named). `test_generated_inventories.py` checks §11.1, layout paths and facade bindings at source; only UI control text retains a byte-pinned inventory.

#### Prompt size, density and windows

`review_helpers.REVIEW_PROMPT_TOKEN_BUDGET` sizes packet reviews, `review_native_transcript_bound` hints initial layout for retrieving/deep seats (tools still reach exact sources above it), and `reviewer_window.window_scaled_reserves` scales reply reserves to usable window and output max.

`usage_accounting.execute_physical_attempt` stores only settled density in `capability_evidence.json`; auxiliary/uncached calls teach none. Main precedence: recovering refusal > route anchor (`context_anchor.py`) > exact route/account/view witness within 2× size > another account's newest Claudexor witness (`fresh_model_usage`) > cold. Review uses the densest fresh exact-model witness or `COLD_START_TOKEN_DENSITY`, with `review_admission.density_probe_before_size_refusal` probing a bounded slice once before refusing irreducible cold packets.

`reviewer_window.resolve_reviewer_window` shares precedence, refusal caps, account scope and kind (`scope_window` names provenance); stale evidence still sizes layouts with provenance, and without evidence API routes assume full window and raw subscriptions use assembler budget. Layout grants no capacity or authority, and failed sends supply no verdict.

#### The coupling question (Part 2 of the brief)

The commit gate runs one wave, one seat role and one quorum over ASSIGNED seats (`tools/parallel_review.py`), assigning briefs by `parts`: packet seats `[change]` (contract A, `triad_review.REVIEW_JSON_ARRAY_CONTRACT`), retrieving seats (native API or session in every mode) `[change, coupling]` (contract B, `REVIEW_TWO_PART_OBJECT_CONTRACT`: `{change, change_clean, coupling}`), and `review_change` `coupling_only` critics `[coupling]` outside quorum. Part 2, the coupling question (`tools/review_brief_coupling.py`), asks every retrieving seat of the wave repo-wide intent, scope and coupling, with no separate scope role; Part 1 (line errors) and Part 2 (cross-module contracts) run on one seat over one snapshot (managed updates: M0→S), so neither answer hides the other. `config.adaptive_quorum` counts responding seats once, and `review_ledger.reduce_verdict` (also `ParsedTriadReview.quorum_met`) forbids `PASS` if coupling is unperformed. Native API seats keep configured route/account/effort while the surface picks inspection delivery.

`review_admission.build_two_part_brief` renders Part 1 (intent, rebuttal, history, checklist, task evidence, staged change) and Part 2 (coupling questions, governance tiers, repo index, required-source manifest), placing stable governance first for cache reuse. Diffs inline up to `native_first_send_chars` (`SESSION_INLINE_DIFF_CEILING_CHARS` for sessions) and otherwise page from the artifact store (`.review-drive` for sessions; skill payloads page hash-bound copies). Native size never refuses a brief; prep faults emit `review_brief_preparation_failed` and block as `infra_failure` at $0.

`scope_required_sources.py` defines the change-relative reading minimum: touched protected runtime, prompts, frozen contracts, their families (`GIT_OPS_FAMILY_PATHS`, tool-dispatch leaves) and declared value twins (browser limits and release carrier, §11.1). Other files are reachable beyond the complete diff. Rows pin `source_revision` and `complete_sha256`/`complete_chars`; `required_sources_ref` and `SCOPE_REQUIRED_SOURCES_POLICY` enter `commit_gate.commit_review_contract_fingerprint` so replay never survives a contract change.

Coverage is diagnostic (DEVELOPMENT §5): `complete`, `incomplete`, `declared_empty`, `unobserved` (`source_gap` for changed sources); plan seats pair `room_delivery` and `room_read_coverage`. Inline delivery cannot prove understanding. `review_context_atlas.repository_index` orients (no bodies, spend or read limits). Critical findings reach the author. Invalid `coupling` leaves Part 2 unanswered (CHECKLISTS "Coupling questions"); oversize, route and binding faults never yield `PASS`. Split changes that do not fit rather than weaken review.

#### Governance delivery

`tools/governance_context.py` supplies CODE/coupling briefs, preflight and deep review. Native inspection binds `system_repo` to the installation, `active_workspace`/default to the candidate, even outside HOME. Tier 1 inlines BIBLE, CHECKLISTS_ARCHIVE, installed §10 and executing CHECKLISTS surface/`Shared Contract Ownership` sections. Tier 2 budgets review protocol, DESIGN and DEVELOPMENT chapters naming touched files; tier 3 adds ARCHITECTURE maps/relevant packet sections within `runtime_limits.REVIEW_GOVERNANCE_INLINE_SHARE`. DESIGN's map names the excerpt actually inlined or its absence; a missing source stays explicit. Core review gets its universal checklist, body books `not_applicable`, `subject_root` navigation and no body-required sources. Retrieving seats can read sources; packets disclose undelivered text.
`review_words.py` adds bounded word changes before change diffs and to Result Review.

**The body predicate.** `review_body_fact.body_fact` returns `BodyFact(body ∈ {true, false, unknown}, how, detail)` from Git/manifest facts only — never branch, directory or remote-name patterns (P5) — and `layer_for` selects body iff true. `treat_as_body` raises only unknown (recorded in `detail`) and never lowers a recognized body; plans qualify by declared `affected_paths`, copies included. `review_checklist.checklist_fingerprint(layer)` pins layered sha256 and `rules_source`.

#### Guaranteed-fit ladder

`review_admission.fit_triad_prompt` runs a one-pass fit ladder for packets (optional cold-density probe, evidence projection, touched-path note, `-U0`) keeping every file/hunk identity and changed line. Briefs and packets share span-only release-carrier cuts, packets omit duplicate inline governance (managed subjects keep full text), omissions are named, and irreducible packets refuse typed; retrieving seats page exact subjects instead, and plan asks size attachments per participant while keeping the body constitutional pack.
