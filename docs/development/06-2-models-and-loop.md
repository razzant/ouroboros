# Model calls, lost answers, waits, the loop, result review

Read this before you add or change a model call, its price or its repeats, what happens to an answer that is cut off, lost or late, a wait, a time limit or the pool of workers, the loop that ends a task, the review of a result, or the code that records reviews and reads their answers.

### LLM call rules

The mechanism is in ARCHITECTURE §6.2 (subscriptions, accounts, the usage ledger), §6.8 (waits) and §6.12 (forms, cache, repeats). A change of a provider also follows chapter 02, "Provider Independence".

#### Sending a request

**There is one entry point.** Send every new model call of the core through `LLMClient`, never over HTTP or a provider's SDK of your own, or the call escapes the accounting and the repairs made there. Pictures, video and web search have senders of their own. The `plugin.py` of a skill or an extension may call its provider directly.

**Every call says whose it is.** Pass `model_role`, and for a reviewer or a helper, a task that another task started, also the account captured for it. Two roles can use one model through different accounts, so a call without its role loses the account that the owner pinned. What is known of one account or model, such as its quota, is never used for another. A context window that the owner confirmed holds for exactly that route.

**Add to a request only before it is measured,** because the price, the hash and the dispatch must read the same bytes. What an answered request held, apart from its route's own form, becomes history exactly as it was sent, so that the next request only extends it.

**The history has one shape.** Messages and tools are stored in the function form. A provider's dialect exists only in the outgoing copy and in the reading of the reply, and gets no history or shortening of its own. Only reasoning that is signed, encrypted or of an unknown form ties a work to its endpoint, unless its family is listed as portable. Readable reasoning may go elsewhere, except that of Kimi and Z.ai.

**A hint may be dropped, an explicit option may not.** An option passed as a hint, such as `default_temperature`, is left out where the route does not take it. An explicit one that a route cannot carry must be refused before the send, so that no wish of a caller is ignored in silence; a repeat as a rule leaves it out only if the provider refused the field. Gaps are open, for example: the local, the native Anthropic and the GigaChat routes ignore `response_format`.

**What was asked and what was applied are two facts.** Record both, and read a missing or malformed report of the provider as unknown. For a delegated run, the session of an outside agent, take them from its final attempt (`final_attempt_facts`), because a summary may borrow from earlier ones. A difference in effort is shown to the owner and stops nothing.

**A reviewer's brief is never shortened on its way.** If one is too large for a request, a reviewer that can read files gets the address of the whole text, and one that cannot is not asked (chapter 04, "Invariant: Full availability in reasoning flows").

Code: `llm.py`, `llm_attempt.py`, `send_clock.py` (the time at the end of a request), `request_wire_custom_validation.py`, `reasoning_artifacts.py`, `density_identity.py`, `effort_evidence.py`, `gateways/image_api.py`, `gateways/video_api.py`, `tools/search.py`; `tests/test_request_wire_contract.py`, `tests/test_llm_provider_routing.py`.

#### A call on a subscription

The host, the program around the mind, hands the request to the engine, Claudexor. The engine sends it through one of the owner's accounts, and the host collects the answer by the id of the operation.

- **The transport adds nothing.** The host names an account and never holds its credential. It adds no tools, shortens nothing and never asks for a second answer without recording it. Only Claude Code's own program may repeat a request within one launch.
- **Rejoin an operation, never start it twice.** When a reply of the engine is lost, ask for the same operation by its id or, while none has come, by the same idempotency key, because a second generation can be charged twice.
- **Only the engine says that another model has answered** (`modelMismatch`). Never compare names in the host: a dated or shortened name would look like another model. The engine also orders its levels of effort, so never rank them again.
- **The account changes only on a typed fact, and a pinned one never.** Without a pin, the engine may grant one retry on another account. Or the host sends a new request that names no account, at once only after a spent quota, an answer from another model or, if another account is known to be healthy, a passing failure; after another refusal that speaks of the account, the next request leaves the choice to the engine. A reply that the host itself finds unusable moves nothing. The budget binds a last answer to the very request it admitted, but only at the first attempt.
- **The token of a live turn belongs to the transport.** The engine may give one with an answer, and the next request of the turn to the same engine brings it back in one slot, `ModelTurnState`. Ask for it only if the engine that answers now has proved in its handshake that it knows tokens. Never work it out from messages, copy it to another slot, save it with the work's state or show it in usage, events or cards.
- **A cache option of Claude Code goes only to the build whose catalog lists it,** because an engine refuses the whole request for an option it does not know. If another build is known to answer, send nothing and build the request again for it (`refuse_replaced_engine`). To an engine that cannot prove its build a new request carries no cache option, however fresh the last list; one already built may go with the older two, never with `cacheSystemMessages`. A list over five minutes old is asked for again, and only an answer changes it: while the engine is silent, what the last whole list of the same build offered, less what a row read since has withdrawn, stands, because a request without the options writes its whole conversation anew. No request is refused for an old list of the same build: at each launch of Claude Code the engine looks at the installed version and leaves out a cache boundary which that version cannot take, and the lifetime is only a variable in the program's environment.

**When quota or access is refused, try the configured routes first, then wait inside the live call,** where Stop, deadlines and a new choice of the owner already reach it. If the mind or the owner chose to wait for the work's own model, the wait comes first. A call that is bound to one model waits at once, and some callers never wait (ARCHITECTURE §6.8 "Quota and auth waits"). Never sleep until the announced reset, because that date is a forecast. After a wait, build the request again from the stored messages for the route that will answer, and never repeat a finished tool or review. Add no second way to park an unfinished round.

Code: `llm_claudexor.py`, `claudexor_model_source.py` (Claude Code), `llm_substitution.py` (accounts), `failure_classification.py`, `model_wait.py`, `model_concurrency.py` (the installation's own queue), `claudexor_daemon.py`, `gateways/claudexor_identity.py`; `tests/test_llm_claudexor.py`, `tests/test_claude_cache_transport.py`, `tests/test_quota_rotation_fallback.py`.

#### What a call costs

**A send is booked before it leaves.** `usage_accounting.execute_physical_attempt` enters the send and its highest price, if known, in the usage ledger, marks it as it leaves, and then settles it or leaves it unresolved, so that no call spends unrecorded. Use it for every new send of the core. Two senders write to the ledger by hand: OpenAI's web search and a voice call.

**Unknown is never zero.** A lost send keeps an unknown price. Neither the reserved amount nor zero becomes its cost, so the total stays provisional, even after the work has ended, until a receipt corrects it. A failed read of the ledger is unknown too, and a token count of `None` means that nobody reported it. Take `cost_final` from `usage_breakdown(include_custody=True)`, never from the sum or `non_final_rows` alone, because a zero can hide a call without a price or an open run.

**Whether a request left is read from the explicit cause.** Wrap a transport error of the send with `raise … from error`, but a later failure to read its operation with `from None`. Python's own `__context__` can tie a timeout to an earlier provider's failed connection, so that a sent request looks unsent and is paid for again. A timeout that does not prove whether the request left stays unresolved.

**A money transaction only checks and records.** Every other send waits for its lock, so look up prices and use the network before it begins, never inside it, and let no read or write wait for the store while a send is being admitted. If the store is busy, the host may repeat this transaction, but only for a send that has certainly not left, and never the send itself. The last look at Stop, Pause and deadlines before a send waits for the store in the same way (`_usage_wait.awaited_control_reason`), for a call that belongs to running work.

**Limits are read live.** Take the global limit from `resolve_total_budget_usd`, never from a copy in the task, because the owner can change it while the work runs. Neither an entered send nor the limit of one tree of tasks sets money aside, so sends at one moment can pass a limit. The loop states and enforces its early stop by one object, `CostCeiling`; keep it one, and price the last request as the ledger does, cache included.

**There is one ledger.** Add no second one and no model call that reconciles amounts. Record a delegated run with `usage_accounting.record_subscription_session`. `record_unmetered_external_dispatch` is only for what a skill or an extension may send by itself, because it drops the session and its quota and turns a missing token count into zero.

Code: `usage_accounting.py`, `transport_custody.py` (did it leave), `_usage_wait.py` and `store_access.py` (a busy store), `live_usage.py` (voice), `post_task_synthesis.py`, `post_task_checkpoint.py`, `docs/USAGE_STORE.md`; `tests/test_usage_accounting.py`, `tests/test_transport_custody.py`, `tests/test_usage_abandoned_ledger.py`, `tests/test_network_budget_wallet.py`, `tests/test_admission_contention.py`, `tests/test_delegated_run_accounting.py`.

#### Cache-friendliness invariant

A provider reuses what it has read only up to the first change. The rest is read anew, often at a higher price. So rules and contracts stand before everything that changes, and clocks, hashes, counters, ids, estimates and paths of one actor stay out of the beginning that works share. A notice of the host after the first turn is a user message under a heading such as `[SYSTEM NOTICE]`, never a new `role=system` row, because strict chat templates take system rows only at the start (ARCHITECTURE §6.12 "Prompt caching"). It follows that:

- **The list of tools stays the same while a text work runs,** because it stands first in the request. A new built-in tool or a tool of a skill is therefore on demand: the prompt names it, `call_tool` runs it and `enable_tools` shows its schema as text. A new place in the fixed set (`STANDARD_STANDING_SEED`, `NANO_STANDING_SEED`) needs a stated reason (CHECKLISTS item 13). The list can still change at a restore, at a move to another route and in the context mode Nano. A voice call and an actor without `call_tool` load schemas into it.
- **The map of tools in the prompt is not cut to one actor.** It is built from the tools this kind of actor sees (`registry.schemas()`) and what the owner pinned, never from what one may call at the moment, so that Main and a turn that Ouroboros starts by itself read the same bytes.
- **Only the transport sets cache marks.** The builder of a prompt only declares its stable part (`cache_control`, for Main also `_stable_prefix_blocks`), and `ouroboros/llm_messages.py` arranges it for each provider. Declare at most four marks in a request: a review prompt with more fails, and not every route drops the surplus. Never count a route to a family because its name looks alike.
- **The last, forced request looks like the ones before it.** It keeps the schemas, the search flag and `tool_choice`, and gives its instruction as text; only native Ollama may leave the tools out, for a model that takes none. Put an option for Main's loop into `task_pacing.main_loop_wire_options`, which the send and its price both read, or the closing request is at first refused.
- **The start of a work, its tools and system row, is written again only for a reason,** such as a route that has no copy of it, a restore, a request that no longer fits, or an act of Ouroboros itself. What the catalog of Claude Code offers later is no such reason: after the first accepted answer the changing part of the context stays where it stood (`system_placement`). When a work returns from a cold sleep, in which it gave up its worker, any change of a new part of the prompt rewrites the start too, until you name that part in `ouroboros/start_lease.py` as an observation or as memory.
- **Sent history changes only at declared places:** a fold, which puts a shorter telling in place of old rows, recovery from a refusal over size, output or returned reasoning, the eviction of a batch of images, an attached original that becomes a note, a change of route or tools, a restore. `ouroboros/transcript_prefix.py` counts each change with its origin.

Build no general framework for caches or retries. The rules are pinned by `tests/test_cache_optimization.py`, `tests/test_memory_view_layout.py`, `tests/test_tool_residency_policy.py` and `tests/test_wrapup_real_send_parity.py`. CHECKLISTS item 24 asks about them.

### Transport and late-result custody

Custody means that somebody stays responsible for a call that may cost money until its outcome is on record. ARCHITECTURE §6.12 "When a model call fails" describes the cases, and its table "Who may send a request again" names who repeats what and how often. Add no repeat on top of one that already runs.

**Classify a failure before you repeat a request.** Decide from the typed status or code of the provider's answer, or from a number it cites that equals a limit declared for the route. Never add a phrase to a list of recognised words, because each provider words its refusals differently. The one exception is `ouroboros/kimi_code.py`, since Kimi documents how two of them begin. Other words go, cleared of private content, to the mind that meets the failure, and only the owner may set a separate model to read them.

**A refusal is not repeated unchanged,** whether it came for quota, access, billing, form or size. The subscription transport has the repairs described above, and one new operation when the engine proves that the sign-in changed before anything left, or when Claude Code lost a whole reply on the way. Keep `subscription_window_exhausted`, which passes with time or on another route, apart from `quota_exhausted`, a refusal for money that lasts until the owner acts, or a work that only has to wait would end.

**A lost answer stays unknown.** A request that left and brought no final reply is neither a failure nor free, because the provider may still finish and charge it. The loop of a task never sends it again. Only work that returns from its saved state after a Pause or a crash asks again from there, and the owner may then pay twice. A reply that did come is an outcome, even an empty one, one without a usable message (`stream_rejected`) or a price, or a typed 408, 429 or 5xx.

**After a loss the work may go on with a new request.** It must carry something the lost request did not have, usually the host's notice about the loss. It goes to the same route only once a check that generates nothing finds that route reachable again, or to another configured one (`new_generation_after_unknown`). Add no scheduler, no counter and no paid probe.

**A cut stream is no answer.** What arrived is kept as private evidence, and a reported cost counts, except a zero sent too early. Silence, or the rhythm of keep-alive pings, never allows another send. A request is repaired only when the provider has refused its form, not when an answer is missing.

**A late review is collected, never bought again.** Take its whole answer from the store of saved calls and book its payment once. If that record is missing, incomplete or belongs to another request, the review stays open and nothing is sent. A retry whose start the records do not prove is refused (`review_custody_legacy_gap`, `review_custody_lost`); only a skill review may start anew, if no start of it is recorded at all.

**A started delegated run is looked up, not started again.** One that has an id is never posted a second time. The age of a record proves neither that the process behind it is dead nor that the run may be sent again, and a failed read does not show that the run failed. Only the server reads the journal of an unfinished run, so that its words are published once.

A fake provider in a test proves nothing about a live one.

Code: `loop_transport.py` (what may follow a loss), `loop_llm_call.py`, `failure_classification.py`, `context_budget.py`, `llm_stream.py`, `llm_ollama_wire.py`, `request_wire_recovery.py`, `review_custody.py`, `delegate_hold.py`, `delegate_feed.py`; `tests/test_transport_unknown_continuation.py`, `tests/test_provider_failure_reporting.py`, `tests/test_output_exhaustion_recovery.py`, `tests/test_review_late_cas_recovery.py`.

### Timeout & Wait Control

The mechanism is in ARCHITECTURE §5.1 (waits, limits, the return after a crash), §6.8 (sleep) and §5 (the pool).

#### Waits

**A task that waits for the owner keeps its worker but does not count among the tasks that act,** so that another can start. Stop, its deadline, its lifetime and the budget still bind it. Afterwards it repeats nothing it has done. A new process may load the saved wait only if a planned restart handed it over and it is still the current one. If the worker crashes meanwhile, the task ends unless a saved Pause can bring it back, because a retry would repeat finished actions.

**An event ends a wait for a delegated run, the run's progress never does.** The nanny, the helper that watches the run, sleeps until something needs it, such as the end or a question of the run, mail, a Stop or its deadline. Add no repeating timer and no detector of standstill, because whether a run stands still is for the model to judge (BIBLE P5).

**Save first, acknowledge after.** What woke the nanny is acknowledged only when the nanny has received all of it and the transcript that holds it has been saved, so a crash repeats news instead of losing it. One wait acknowledges earlier, the one after a lost model answer, because the model would otherwise get the record twice.

**A delegated run always has somebody who answers for it.** Before a task gives up its worker for a cold sleep, the server must have accepted exactly its open runs; until then the worker stays. That acceptance never permits the task to resume.

**A wait may end before reviewers start.** Track their requests, ask nobody else and check local reviews before closing sends for sleep (§6.8). Give each review a `retry_key` naming material and round to rejoin it after a crash. Without one, a changed prompt buys a new review.

**Unsent and unanswered.** A reviewer's `not_dispatched` request is proven unsent (§6.9) and costs nothing. At `pending_dispatch` that is not proven: work and charges may continue. Neither counts as a verdict or an answer. For result review only `_unsent` in `ouroboros/tools/review_result.py` proves non-dispatch, never `NOT_DISPATCHED` alone.

**Silence ends nothing.** A task that reports no progress is not ended or repeated for it, because quiet work is often alive. The host only tells the task itself and one task above it that waits for it. A call that can go on after its wait has to report its start and its end as `cognitive_operation` events, or a healthy task would be called silent. These reports postpone no deadline, no budget and no Stop.

**Wrap up is not a deadline.** The owner's Wrap up, the Stop that allows one last answer, has the reason `owner_requested_finalization`, which an immediate Stop of a chat turn shares. Some tasks get no such answer.

Code: `delegate_supervision.py`, `delegate_hold.py`, `sleep_custody.py` (cold sleep), `tools/plan_ask.py`, `review_pause.py`, `late_review_marks.py`, `reply_wait.py` (notes about waiting), `loop_round_limits.py`, `supervisor/silence_attention.py`; `tests/test_owner_wait_*.py`, `tests/test_cold_external_custody.py`, `tests/test_silence_attention.py`, `tests/test_reply_wait.py`.

#### Time limits

**Limits of different kinds are not interchangeable.** The transport timeout is for a dead connection, so do not use it to limit thinking or to conclude that work stands still. `LLMClient.chat` takes its limits from the caller: `caller_deadline_ts` ends new sends and the wait for an answer, `caller_dispatch_deadline_ts` only new sends (alone, it also shortens the reading), and `caller_execution_deadline` limits the running time without the waits for quota. The caller subtracts the time reserved for finishing once, and nothing below it does so again. Give a reviewer from the review pool no short limit of its own for thinking.

**The inner limit ends first.** Let the provider's request end before the child process that sends it, and the child before the tool call around it, with `NESTED_SETTLEMENT_MARGIN_SEC` between them, so that the inner step can still report how it ended.

**Where a limit is declared.** A new configurable limit gets a key in `SETTINGS_DEFAULTS`, a getter in `ouroboros/runtime_limits.py` that clamps it to bounds and never reads malformed input as "no limit", and a row in ARCHITECTURE §7 "Default settings". A new fixed limit that several modules share is a constant in that file only. One that is read only from the environment needs the row too, and an entry in `SETTINGS_TABLE_ENV_ONLY_ROWS`. Never read it with a bare `int()` while a module loads, because a typo would then stop the program's start.

Code: `runtime_limits.py`, `settings_defaults.py`, `deadline_utils.py` (a reviewer's window); `tests/test_unbounded_operation_clocks.py`, `tests/test_command_timeout_contract.py`, `tests/test_preflight_timeout_envelope.py`, `tests/test_timeout_policy.py`, `tests/test_light_call_deadlines.py`, `tests/test_docs_sync.py`.

#### The pool of workers

The computer's memory and, if set, the owner's cap decide whether a new worker for project work starts. A change of the pool keeps the following:

- The tasks that act are counted apart from the workers that exist, and a start counts until its worker is ready or certainly dead. A task that kept its worker while it waited goes on without asking for a place.
- The one spare worker belongs to conversations, so that a person does not wait behind project work.
- The code that chooses a task asks the same gates as the launch, or it would choose a refused task again on every pass.
- An idle worker is retired only after it has confirmed that no tool call, review or paid request of its own is open. If it cannot tell, it stays.
- A pool that a stop has closed is not filled up again. While an update holds new work back, a worker starts only for a task the update lets through.
- Slow work, such as reading memory or the stores and starting or stopping workers, stays outside the lock every queue change takes (`Q`), because every answer and every Stop waits for it. ARCHITECTURE §5 "Tick and locks" names the places that do not keep this yet.

Code: `supervisor/worker_pool_lifecycle.py` (counts and starts), `supervisor/dispatch_choice.py` (the choice), `supervisor/worker_process.py` (retiring); `tests/test_pool_admission.py`, `tests/test_dispatch_choice.py`, `tests/test_worker_demand*.py`, `tests/test_worker_*_quiescence.py`.

#### Tool calls that are still running

**The end of a wait does not end the work.** The host keeps track of a paid call that outlasts its wait, and its late answer settles the original attempt. The call is never sent again blindly. If a task ends for good without having decided to, through a crash or a lost provider, the delegated runs it paid for go on. Its own decision to end asks them to stop, except a reviewer's run; ARCHITECTURE §6.9 "Ending a run" has the whole table.

**One record answers for a task's tool call until it has really ended.** If the caller may leave before the call ends, or the call does something whose end the host cannot see, such as starting a process, the open call is saved with the task first, or Pause and Stop would miss it. If that save fails, the effect does not start, and a caller that wanted to leave stays. An outside effect has ended only when its own receipt says so, not when the tool has returned.

**The owner's controls and the deadline are read afresh just before a tool starts,** because both can change while the call is prepared.

**Tools that write are waited for, and threads are never killed.** The file editors and `submit_skill_to_hub` (`FOREGROUND_MUTATIVE_TOOLS`) and the reviewed commits (`REVIEWED_MUTATIVE_TOOLS`) are waited for even past their limit, until they end or their worker is killed. Otherwise a later call could change the same bytes, or nobody would know whether something was published. Other writers, such as `vcs_restore`, may outlast their limit. Panic waits for none of this.

Code: `tool_custody.py`; `tests/test_invocation_ownership.py`, `tests/test_late_tool_result_*.py`.

### Loop and result-review state machines

The author here is the model that works on the task, and the root is the task that started all others of the same work. The mechanism is in ARCHITECTURE §6.1 and §6.7.

#### Loop / State-Machine Changes

**Test a state where it is read.** A state can look right where it is written and lose the work later. So let a test drive the code that writes it and then the real code that reads it, also with a missing or malformed fact, a Stop during the wait and a replay after a crash. If you add a model round for an audit or a progress check, its reply must not end the task unless a test covers that and this chapter says so.

**Every ordinary finish passes the same checks,** in `_no_tool_final_answer`, also after another model has taken over. Send a new way to finish through that function, because a second path would skip checks it does not know (ARCHITECTURE §6.1 "Finishing: which answer goes out"). The author's `stop`, which needs a reason, delivers unfinished work and approves nothing, is the exception: it skips these checks, but not the limits, new words of the owner, the rules of an outside chat or Safety, the model that judges calls. Every request to finish or stop has one form, which `checked_completion_request` checks.

**The chosen answer is kept whole.** Before the checks begin, the full text of the answer is saved, and after a hold or an interruption the author can choose it again by its hash, `answer_sha256`. Once a hold has asked the author for an explicit choice, plain text no longer ends the task, except at a forced ending, because a reply meant as a choice could go out as the answer.

**The host's words stay out of the answer.** Selection, review and delivery hash the answer's own bytes, so a notice of the host has a field of its own, such as `terminal_host_notice`. A kept answer must not hide that a wait ended the task or that the fate of a request is unknown, or somebody will repeat the work blindly.

**Never hold an answer until changed files are committed or reverted,** since a file or a diff may be what was asked for. A change of the body, Ouroboros's own code, still lands through `commit_reviewed`, where a failed or missing review is recorded but is no veto (chapter 05).

**Forced resolution is pure: a forced ending runs no tool.** When the deadline, the budget, the round limit or a Wrap up ends the loop, the host may ask for one last reply, or a second for newer words of the owner, and reads each once. It buys no second call to repair a broken reply. Instead the answer kept before goes out or, if there is none, the plain words the reply holds beside its request, or a notice of the host. If the answer that goes out is older than the owner's latest words, the host says so.

**Having read the owner's words approves nothing.** The host notes which words each request showed and credits the answer with exactly those, so `finish_task` has no field for that; its `told` names those the `summary` settles. Words or files that came later hold the answer for one more round. Helpers and reviewers give evidence; the answer and the decision are the author's own (BIBLE P0).

**How a run ended, what failed in it and what its result is worth are three facts.** The result keeps the first in `execution` and the last in `objective`, and the number of failed calls alone changes neither, because the author may have got past a failure. Failures that nothing made good stay on record beside the result.

**The host writes no verdict on a result.** The `objective` comes from the review bound to the delivered answer, from the author's acceptance or from the author's stop. `normalize_outcome_axes` resets every source it does not list to `not_evaluated`, and the card could then show Done for a failure. So add a new source to that list in one change with the words for its cause, `TASK_CAUSE_PHRASES` in `ouroboros/project_dialogue.py` and its twin in `web/modules/task_reason_words.js`, and with a case in `web/tests/fixtures/outcome_phase_parity.json`. Keep its older sources, because stored results use them.

Code: `loop.py`, `loop_*.py`, `loop_delivery.py`, `loop_forced_finalization.py`, `delivery_seal.py` (no new helper after a stop), `tools/control_runtime.py`, `outcomes.py`, `_outcome_tool_errors.py`; `tests/test_completion_selection.py`, `tests/test_authoring_handover_loop.py`, `tests/test_terminal_custody_notice.py`, `tests/test_outcome_tool_error_axes.py`, `tests/test_review_operation_source_closure.py`.

#### Plans and helpers' results

**Only its raiser withdraws an objection to a plan.** What a later reply of that reviewer does not mention stays open. No vote, no other reviewer, no reply of the author and no answer of the owner to a question closes it. Open objections are worked out each time from the stored replies, so never store a verdict on a plan. They are advice and never hold the final answer.

**A plan reaches only those the author asks.** Writing it sends nothing; the paid question goes to the participants that `ask` names, and the host adds nobody. Pass `reviewer_effort` as an argument of `plan_review_slots`, never in a context variable, or other reviews would lose the efforts the owner configured.

**A decision about a helper's result is one row,** bound to the SHA-256 of the exact result the parent read, so that nobody can claim a result that changed afterwards. The disposition fields of a task result are derived from it at every full read, so never write them. `deferred` says that the result is still owed and marks a clean finish as `degraded`. `cancel_requested` only asks for the stop and settles nothing.

**Collecting a delegated run decides nothing.** When a run ends, the host keeps its whole output, captures its changes and books its cost, but accepts and applies nothing; edits made in place are already there. Runs without a decision are listed beside the result, as a warning and never as the verdict.

Code: `plan_record.py`, `reviewer_slot_config.py`, `tools/join_ledger.py` (decisions), `delegate_collection.py`; `tests/test_plan_record.py`, `tests/test_plan_task_tool.py`, `tests/test_child_result_disposition.py`, `tests/test_delegate_body_collection.py`.

#### Result review

ARCHITECTURE §6.7 "Result review" describes what reviewers see, when a review starts and what the author is shown. A change keeps the following:

- **One frozen subject.** The review judges the request with the owner's words, the claims, the reply, what the task produced and the receipts of its checks. The work trace, the inputs and saved states of the work stay out, because reviewers judge the result and not the way to it. The SHA-256 of the subject's text identifies it for reuse and payment, so add no second hash and no second allowance, and never compute it anew for a running review.
- **An old verdict is shown as an old one.** A changed request, claim, reply, file, effect or receipt makes a new subject, and the earlier review stays beside the answer, marked as earlier. One gap is open: the task's `constraints` and `context` are not in the subject, so when only they change, the old verdict stands.
- **The whole review pool judges unless the author names a panel** (chapter 05, "Review pool and paid cycles"). A helper gets no smaller one, and a pool that cannot be read is refused with its error. A PASS on a result never counts for a commit.
- **What it may cost.** `OUROBOROS_REVIEW_MAX_CYCLES` limits the result reviews that a root and its helpers may buy together. An answer in the wrong form buys no second review; only a reviewer with tools at a model API is asked once for the same in the form (ARCHITECTURE §6.10). The host itself buys a review only when `OUROBOROS_TASK_REVIEW_MODE` is `required`, and as a rule one for a root that produced something, though the author may ask for more. `off` refuses only new reviews of results and leaves the reviews of changes alone.
- **Reviewers advise, and the author decides.** A review holds an answer only until its outcome has reached the author whole, and never holds one written directly in an outside chat. After that no reviewer can forbid the finish or stop the task. A finish before the reviewers have answered needs a reason and covers only the findings the author has seen. A new revision after a review that did not pass is held once more, without a new review, unless the author gives a reason or this has happened as often as `OUROBOROS_REVIEW_MAX_CYCLES` allows. The author's acceptance is stored beside the review and leaves its criticism as it was. No counter and no keyword decides in the author's place (BIBLE P5).
- **`DEGRADED` says that no verdict formed.** Never fold it into PASS or FAIL. When a review has ended with enough counted answers, the FAIL of one fails the result, unless its findings are only advice. An adviser and a reviewer without a usable answer have no vote.

Code: `tools/review_result.py`, `result_material.py` (the subject), `review_ledger.py` (`reduce_verdict`); `tests/test_result_review.py`, `tests/test_result_review_*.py`, `tests/test_review_operation_collection.py`.

#### When you change the review code

**The first cause is kept.** If the host's own id for a reviewer's run cannot be saved before the request leaves, nothing is sent. The refusal is an `authority_error`, a fault of the host and not of the provider, and a failed cleanup is only added to it.

**Reading an answer proves no success.** Readable JSON does not show that the review ended well, so a reviewer's record keeps `transport`, `parse` and `verdict` apart. Keep in the tests a whole raw answer, an ordinary PASS and a clean review that is only an empty list, or a clean review could count as unreadable, or a refusal as clean.

**One form of answer.** The prompt, the schema of a session and the parser must expect the same form. Sessions ask `request_output_shape`; match the prompt for a model API and the parser to it by hand.

**The review contract.** An old verdict must stop answering when the reviewers' instructions change. So the key of a saved verdict includes the seats with their routes, efforts, rights and questions, and every text that Ouroboros writes into a request. Render a new text in a function that `commit_review_contract_material` reads. The data of the request, results of tools and texts that every delegated run gets stay out. So do the guides, on purpose: `BIBLE.md`, `docs/CHECKLISTS.md`, both books and `docs/DESIGN.md`, or every edit of a manual would make each recorded review payable again. The price is that an old verdict can return after its guide has changed; its record names the rules it was judged by.

Code: `triad_review.py` (the form), `tools/commit_gate.py` (the contract), `review_seat_outcome.py`; `tests/test_review_checkpoint_cause.py`, `tests/test_review_contract_completeness.py`, `tests/test_review_reuse_identity.py`.

#### What stays after a task

**A failed save is repeated, the model's work is not.** The answer and, if they can be saved, the produced files and the receipts are brought into the main data folder before the task counts as done. Once the answer is on record, a failed disk or a lost event repeats only the save, because the model's work may be paid for already. Each step after a crash has one owner, so add no second one (ARCHITECTURE §5.1 "When a worker dies").

**Freeze what later readers need before the task's folder is cleaned.** `capture_task_inputs` copies who started the run, the owner's words and the answers that reached the task, and the receipts of checks. Put a new fact there, because live state moves on. In these copies an exit code of zero is evidence, and a missing receipt proves nothing. The inputs that the author worked from are kept as evidence, never as instructions, and a lost one is named as a gap, never rebuilt from today's room. No reviewer reads these inputs now, but keep them readable.

**Saved history is copied, never rewritten.** A task with a data folder of its own has its calls and their sources copied to the main one, and its folder may be deleted only when every saved call has been copied, also one that no result mentions. What a timed-out call writes later can still be lost. Readers find an old checkpoint by its hash, so never change an address inside one. The audit of money skips a copied call, marked `promoted_call_manifest`, because its payment is booked in the task's own ledger. Where both folders share one store, set no such mark, or the audit would pass over a payment that was never booked.

**A call's card has an address, not always a file.** A finished task's cards can lie in its call container, so code opens, lists and looks for a card only through `call_cards.py`: a path that is not there proves no absence. A card somebody decides by (money, a review, a stop, whether a message of a skill arrived) stays a file: name a new family in `call_record_fold.CARD_FAMILIES` only if it is evidence alone and written once.

**Hash first, record whole, shorten last.** Freeze and hash what is judged before you fit it to a reviewer's window, so that all judge the same. The review's own costs, times and decision stay outside the hash. Save the complete record before you publish a short view of it (chapter 03, "Invariant: Source-complete decision pipeline"). Take no lock of a task result inside the lock of the artifact list, because a caller may already hold one.

**A missing fact stays missing.** Do not fill a start time, an attempt or a price that an old record lacks from another field. A start that names no attempt never by itself allows a task to resume.

**The host writes no lessons.** Notes, the scratchpad and the backlog are written by the mind, because a lesson is its own understanding. The owner approved one exception, a note on a new installation, signed `host_seed`. While background consciousness is off or its state unknown, the Light model may draft a page of memory, signed as a helper's, but it writes nothing into these three.

**A shorter text must not cost the memory what it stands for.** Keep the sources and who wrote them, people's words, outcomes, decisions and pending corrections until a later text has taken them in and names the exact version it took. That a text leaves something out does not prove that it was understood (chapter 04, "Making room in running work"). Publishing an account, a text about one room or several, claims none of its sources and hides nothing. Only selecting it puts it in place of the sources it is told to replace, and a source that changed later must stay visible.

Code: `headless.py` (`prepare_terminal_task_files`), `supervisor/worker_health.py` (decides after a crash), `supervisor/task_reaper.py` (carries it out), `post_task_synthesis.py`, `context_input_selection.py`, `source_retention.py`, `artifacts.py`, `own_time_seed.py`; `tests/test_checkpoint_promotion_scaling.py`, `tests/test_deferred_history_retention.py`, `tests/test_historical_input*.py`, `tests/test_authored_memory.py`, `tests/test_common_story.py`.
