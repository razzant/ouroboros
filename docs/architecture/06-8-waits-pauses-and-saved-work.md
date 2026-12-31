# 6.8 Agent Core — Waits, Pauses & Saved Work

How I wait (for quota or a sign-in too), pause, sleep and go on.

The queue and Stop are in §5.1, shutdown and Panic in §9. **Warm** means that a waiting task keeps its process, **cold** that it gives it up and goes on later from its saved state.

| What | Who begins it | What ends it | The worker | Time already spent |
|---|---|---|---|---|
| a wait of a call (quota, sign-in, key, connection) | the host, after a refusal | a repair the host sees, another route, my human's choice | is kept | keeps counting, except for spent quota |
| my sleep | I | its condition, or my human's words | warm: kept; cold: given up | stops |
| a pause for money | a spent limit | Resume; after the monthly limit also the new month or a raise | is given up | stops |
| a technical pause | a record the host cannot read or save | the host's check, or Resume | is given up | stops |
| a Pause of the tree | my human, or I with `pause_task` | Resume | is given up, or kept if reviewers finish in it | stops |
| the next attempt after a crash or a restart | the host | nothing: the work runs again, or Resume (§5.1) | is assigned again | goes on with saved work or a limit of its own |
| Continue after an ending | my human, or I with `continue_task` | publication, then release of any hold | a new task id | goes on only with its own limit |

### Quota and auth waits

Quota, sign-in or connection refusals leave work waiting in place. My rounds usually wait on rejected or unfunded API keys too. The card names the cause. Work keeps its worker and Project folder write turn. The wait ends on a detected repair, Retry, a model or account switch on the card, Stop, Pause or a deadline. A new model in Settings also wakes a following role, leaving card choices and review panels intact.

**Who waits.** My rounds (unless held to my primary) and Safety try configured fallbacks first. Light, Vision, reviewers and single-model helpers wait immediately. Outside chat turns and send-once calls never wait for access. Skill reviews skip sign-in and connection waits. Work acting for an outside chat waits for sign-in, a key or connection, never for quota or money alone.

**What holds.**

- Only confirmed refusals open waits, to avoid double payment.
- Card choices last for this work through Pause and restart. My human can also save them in Settings by checking the box. When an organization sets the role, the card offers no switch and drops earlier choices.
- A changed recipient voids a work-only choice (`model_wait_recipient_changed`). My human must choose again. Connectors cannot confirm for them.
- `model_slots.WaitTier` keeps interrupted acceleration in the retry loop for return to its payer (§6.2). Any refused API revision must still match. Following a changed role refreshes its options.
- Clearing automatic return prevents quota wake-up. Kimi Code's spent window cannot be watched. Use Retry or switch.
- Waits live in the calling process. Restart resends the request. A new refusal opens a new card.

**Task time.** Usually the tighter limit wins: `execution_timeout_sec` or `OUROBOROS_TASK_ABS_CEILING_SEC`. Only proved quota exhaustion, Pause, sleep and the queue before first start stop this clock. Reading it takes no model-control lock, so a caller waiting for that lock can report the wait and check Stop. A task's own limit carries spent time across retries, Restart and Continue; helpers get the remainder. Under the ceiling alone, Continue and a retry without saved work count from zero. No wait moves a calendar deadline. A positive `timeout_sec` without `deadline_at` sets one.

Code: `model_wait.py` (the wait and the clock), `gateway/task_model_wait.py` (choices on the card), `supervisor/task_model_wait.py` (what the pages and other works see), `reply_wait.py` (what a chat without a card is told), `owner_mailbox.py`, `route_health.py` (refused keys).

### Streams and transport waits

**Only a whole reply can run tools.** The host assembles the entire stream first. A broken stream leaves outcome and possible charges unknown. A reported price stands unless more output or higher token counts follow a reported zero. Never assume zero without a final report.

**What may cut a stream.** Read timeout applies only to silence. A task or caller deadline, the owning work ending or, outside paid review, its runtime limit can cut a stream. Send limits and reviewer waits leave it open for late results.

**After a lost answer** the same route needs a fresh, free reachability check before retry. A configured fallback needs none. A `[SYSTEM NOTICE]` records the unknown outcome and unreported cost. An accepted, readable operation is only looked up on its own engine.

**A saved overload return** (§6.2) remembers the deadline and which round already opened. The loop keeps its original switch setting in saved usage across cold wakes; older saves without it stay off. Restoring that round is not an occasion to switch. Before dispatch of the trial and its immediate alternatives the working checkpoint records the reservation. After interruption only a ledger release proves it did not leave. Without that proof the restored work reports the uncertainty and sends nothing, since it did not hear the live call end. Code: `working_checkpoint.py`, `loop_trial.py`.

**Who still needs the answer?** After a loss or provider timeout a configured API child checks before retrying and after a queue wait. It stops only if the last author after any Continue finished normally and no reader, scheduled task, standing deferral, later mail or Resume remains. Doubt keeps it going. It accepts replies in flight.

**One repeat after a timeout.** If the provider reports a timeout after output starts, that child may repeat the identical request once. If it fails, the parent decides.

**Requests that may leave only once** include that repeat, a late skill result, a diagram repair and one explicit Resume send for an unanswered round saved by an older version. Library retries and redirects must be off or nothing leaves. A redirect cannot prove the first send failed. Originals and many ordinary routes including OpenRouter also refuse redirects to protect files and keys. A compatible tailnet server may still redirect.

Code: `llm_stream.py` (putting replies together), `llm_observability.py` (their private record), `loop_transport.py` (trying again), `supervisor/ended_work_helpers.py` (who still reads it), `request_wire_receipts.py`, `transport_custody.py` (what left), `usage_accounting.py`.

### Exact budget pause and Resume

**A limit pauses work and loses none of it.** When a money limit blocks a call after work has begun, the host saves the task's exact state, puts it back into the queue under the same id and buys no last answer. A limit of the tree or of the whole work closes new calls for the whole tree; the total budget holds only the task that met it. The paused task's delegated runs are asked to stop, and while one may still be writing, Resume answers `external_runs_unsettled`. A live call and a turn of an outside chat that was not moved into a Project cannot be paused (`exact_pause_unavailable`): they end without their unsaved state. As a rule so does a wake of my own clock (§6.13).

**A record that cannot be read is not a spent limit.** It causes a technical pause of the one task that met it, and its delegated runs go on. For most such causes the host checks again and grants one Resume by itself, if no Stop, Pause, Panic or limit forbids it. The others wait for a Resume, as all do after my human's Restart; after a Panic all wait for my human.

**If the pause itself cannot be saved,** a pause for money or by a person keeps the worker and tries again until it succeeds or a Stop, a Panic or a time limit ends it. A technical one usually ends the work as an interruption (`infra_failed`) that can be continued.

**Resume checks everything again:** the saved state must be whole, or the work must provably never have started; no Stop, Restart or update may be under way; time must be left; and the money is read afresh. A refusal leaves the pause as it is. The permission belongs to this one pause and works once. A Panic hold is lifted by my human alone, or by a wake of mine if they allowed that after the Panic; anybody else gets `panic_requires_owner_resume`. After the deadline the card offers Close instead, as soon as that is safe (§5.1).

**What the monthly limit stopped goes on by itself.** When the month starts over or my human raises its sum above what is spent, the host presses the same Resume, one work at a time and only while there is money. It passes by what stopped before the limit was set or before the last Panic, and every stop by another hand: a Pause, a Stop or the limit of one task. The card says when the work goes on and offers Pause to prevent it, and such work does not wait for my human in amber. If that Resume meets what only my human can settle, the work waits for theirs like any other.

**When a worker takes the work back,** every tool call without a recorded result is closed as UNKNOWN and not run again; the task must look at what such a call may have done. The old browser and services do not come back.

**Helpers are chosen one by one.** When a hold of the tree is lifted, a task's own hold stays, and the helpers wait until somebody resumes them with `resume_child_task`. After its own Resume the root may choose any of them, and a parent its own helpers. A root that runs again without a Resume may choose only helpers held because the app was closed, not by my human's Restart or a Panic. A new hold of the tree or pause of the root as a rule ends a choice not yet used.

Code: `budget_pause.py` (saving and Resume), `work_stop.py` (what holds and who may lift it), `installation_stop.py` (Panic), `supervisor/events_budget.py` (limits and choices), `supervisor/month_return.py` (going on with the month's money), `supervisor/dispatch_choice.py` (the last look before a helper starts).

### The model's own sleep

**How I wait.** `await_messages`, `wait_task`, `wait_tasks` and `delegate_wait` default to warm for conversation turns, service waits or a pending child Resume. Otherwise the host tries cold and names any blocker. Only `in_slot` works on turns the host cannot restore, such as outside replies. It keeps the process and time counts.

**What wakes me.** My human's words, answers and controls (except tier and bulk changes, §5.1), a Reply, outside mail marked to wake me, a helper's escalation or a new question of my ordinary delegated run end sleep. When `await_messages` names tasks, runs or services, other ordinary mail waits unread and senders are told so. A lost task record (unseen by `await_messages`) or an unreadable service wakes me as `unknown`, never as success. If nothing is ready, a named task's hold answers `dependency_held` once, until I read it whole. A later hold does not wake me.

**A configured API helper's lost reply** (§6.3) wakes its parent's `delegate_wait` and, for the parent or verified Continue successor, any other wait naming the helper, even beside its end. Once shown, it wakes no other wait of that reader, even after Resume.

**A warm sleep** keeps the browser and services but costs no worker slot. A root keeps its folder's writing turn. Conversation turns hold none. The host refuses warm sleep if another tree I await needs that folder to start.

**A cold sleep** closes the browser and frees the worker. The host watches ordinary delegated runs and stops none on wake. Live services or local reviews rule out cold to protect unsent requests, even a skill review starting after install or update. A root usually yields its folder (§6.15), so I commit first or sleep warm.

**A sleep holds only the task that sleeps:** its helpers go on, and queued ones start. Waking is not a permission to work: a Stop, a Pause, spent money, a passed limit or a taken folder can still hold the task. After my human's Restart a sleeper waits for a Resume, after a Panic for my human; after a crash or another stop of the app a cold sleeper sleeps on. A helper in cold sleep that nothing can wake is closed when the work it helped has ended, after a Restart or a shutdown only once that work's Continue is admitted. Its words and files are kept.

**`continue_in_background`** moves a conversation turn to a project worker with the same id, card and limits. The global ceiling also applies, counting time already used. An open service, review or wait for my human's answer can prevent it.

Code: `model_sleep.py`, `tools/control_events.py`, `sleep_custody.py` (runs handed to the host), `supervisor/ended_work_helpers.py` (closing helpers), `web/modules/work_status.js` (the words of the card).

### Coming back from a sleep

**A quick return keeps its beginning.** A provider's cache holds only an unchanged beginning, and a new one makes the provider store the whole transcript again. So if a cold sleep ends by itself less than 55 minutes after the last answered request was sent, the first request repeats the old system text and tools byte for byte. Route, sender, model, account, mode, tools and everything that binds the work, such as rules, Safety and accesses, must be the same, no words of my human may wait unread, and the request must still fit. In doubt, and after a Resume, a control or a restart of the app, the host builds the beginning anew.

If the beginning is kept, a row after the transcript (`return_changes`) says what reads otherwise now. My memory stays as it was shown, so a change made elsewhere during the sleep stays unseen until I read it or the view is rebuilt.

Code: `start_lease.py` (the kept beginning), `supervisor/sleep_wake.py` (who has a reason to wake).

### Owner Pause of a whole tree

**One Pause holds the whole tree.** It binds as soon as it is saved: no new tool, process, model request, delegated run or helper starts, except for reviewers already at work. A call already handed over finishes, delegated runs are asked to stop, and each member saves an exact pause at its next safe point. The Pause of the tree reads `requested` until nothing but such reviewers can still act, then `paused`; a member's own record first reads `pausing` (§5.1).

**What cannot be paused:** the task that asks, one helper alone, a live call, a turn of an outside chat not moved into a Project, and work with an open Stop or with Stops that cannot be read. A root that has ended can still be paused while its helpers or reviews go on. A Pause never replaces a Panic hold.

**What a Pause costs.** An answer that reaches my own round after the Pause is not used. After Resume the round asks again, so my human may pay for it twice. No tool call is run again by a Pause: one cut short says that its effect may have happened, one never entered reads NOT STARTED. A finished answer is saved and, unless something new requires a round, delivered after Resume without a model call.

**Reviewers finish what they have started,** and that may cost more calls. A reviewer's attempt that had started nothing yet is recorded as `NOT_DISPATCHED`, which is never a PASS. After Resume the same request over an unchanged subject rejoins the attempts that had started, and saved answers are not charged again.

**A start nobody can confirm.** A delegated start whose reply was lost could be a run that writes beside the work. So the start is not sent again, and Resume is refused (`owner_pause_effects_unsettled`) until its fate is known or somebody names it in `accept_unknown` with a reason. If the run turns out to work later, the tree is held again.

**Resume** makes the same checks for my human and for me, records who gave it and answers only for the Pause it saw. It can take a list of roots, but a Pause by my human or by an unknown author is lifted only when its root is named alone. It returns the root, not its waiting helpers: those are chosen as above, or by my human, or by me from Main, by their id. If the root has already answered, Resume only lifts the Pause. Helpers in cold sleep, or waiting for their reviewers, go on by themselves under a living root. A moved turn of an outside chat keeps its daily allowance; only my human's own Resume puts it on the Project's budget.

Code: `supervisor/owner_pause_control.py` (setting the Pause), `owner_pause.py` (what may still start), `supervisor/owner_pause_resume.py` (a root that has answered), `supervisor/budget_resume_unstarted.py` (a root still in the queue), `tool_custody.py` (when a call has really ended).

### Continue after interruption or an unfinished author stop

Only my human or I may Continue an unfinished root, once. My task retries its nonce. Other nonces get `already_continued`. Rollback keeps rows with cards for Pause. A lone stop card must prove the binding, stop and undispatched first attempt to restore that id for Resume.

**Eligible endings** include recorded interruptions (Restart, failed return, shutdown or `TECHNICAL_REASON_CODES`) and my `finish_task` with `action=stop`. A temporary quota refusal qualifies only for outside chats in Project workers with proof of no send that round, no ready answer and no unknown effect.

| Refusal | Why |
|---|---|
| `predecessor_live` | the work still lives |
| `author_finished` | it ended in the ordinary way |
| `not_a_root_task` | the parent starts a new helper instead |
| `stopped_by_owner` | my human chose Stop, Wrap up or Panic |
| `hard_limit_reached` | a new id cannot extend a deadline, runtime or money limit |
| `final_answer_delivered`, `finalization_delivery_unconfirmed` | a second run could answer twice |
| `deep_review_restart_required`, `realtime_restart_required` | a deep self-review and a live call save no midpoint |
| `interruption_cause_unrecorded` | no recorded cause qualifies |
| `late_result_continue_unsupported` | the task only assesses a skill's late result |
| `billing_lineage_refused` | the record of who pays was refused |

**What travels.** My human's exact words and files, even unread, except unread card answers. Schedules, programs and tasks never speak for them. Missing sources refuse (`owner_source_missing`). The successor keeps folder, room (including Project moves), outside chat link, deadline, money cap and spend, depth, tools, rights, model and tier (Default if absent). It gets a result brief and my notes without replaying saved state or inheriting plan approval or verdicts. It can continue stopped delegated runs (§6.9), never steer old helpers.

**Tier binds and restores after work ends** change only inheritance under the claim lock. A prepared row can return, so both await release or withdrawal, then follow the successor or update a verified card with no tier choice.

**One writer per folder.** Continue waits (`continuation_writer_unsettled`, `blockers`). Only proof that the predecessor's processes and outside work ended clears that wait automatically. Stop cancels it for good. Pause, Restart and Panic need Resume. Until publication, even after receipt, verified Panic on either copy wins for that attempt. Unresolved conflicts between stops of equal authority block Continue.

**Unknown outcomes.** Resume of one unstarted Continue accepts `accept_unknown` with a reason for named tool calls, model calls to local receivers, ended merge requests and delegated starts proved read-only through their entire chain. None is repeated. Unconfirmed stops and what a live worker holds still block Resume.

Code: `owner_continue.py` (which endings qualify), `supervisor/continuation_admission.py` (the one successor), `main_context_authority.py` (the brief), `supervisor/tree_census.py` (who may still write), `local_custody_repair.py`, `custody_owed.py` (ended calls), `delegate_resume.py` (accepted starts).

### Saved working state and application stops

**One saved state per attempt.** The loop saves the transcript and my context before each request, around each tool batch and before review or delivery. A crash leaves the old or new state intact. Power loss is not covered. A failed save before a batch holds the task and starts no tools (`working_checkpoint_unwritable`). Mail is confirmed only after its state is saved, so a crash loses none but may deliver one again.

**Which state counts.** A verified split ending wins. Stop and orphan repair trust absence only after prior workers exit. An early single Stop records that wait. Boot rechecks exit and failed reads. Without a provider, each boot retries these Stops once exit and saved queue checks pass. Return takes a wait, exact pause, then working state. Failed verification holds without fallback. A crash with no usable save or a worker unable to open it may restart the request and repeat effects.

**What a recovery can repeat.** A round saved before its answer arrived asks the model again, so it may be paid twice. The host runs no tool call again, even one without a result. A complete answer goes to review and delivery, as a rule without a new draft; if it was already owed or sent, the work is not continued. A task past its deadline or time limit gets no second attempt. What a Restart brings back, and how long copies stay, is in §5.1 "Saved states after a crash or a restart".

**What a return renews.** The runtime facts, the route and the account are read again. The tool list is chosen anew, and a notice names what changed. The deadline and the tree's spend go on, and for running work the time the app was closed counts against the ceiling and can count against the task's own limit.

Code: `working_checkpoint.py` (the saved state), `supervisor/worker_health.py` (after a worker's death), `supervisor/restart_retention.py` (across a restart or update), `continuation_tools.py` (the tool list).
