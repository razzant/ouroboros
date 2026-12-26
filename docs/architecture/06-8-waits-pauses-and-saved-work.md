# 6.8 Agent Core — Waits, Pauses & Saved Work

How I wait (for quota or a sign-in too), pause, sleep and go on.

The queue and Stop are in §5.1, shutdown and Panic in §9. **Warm** means that a waiting task keeps its process, **cold** that it gives it up and goes on later from its saved state.

| What | Who begins it | What ends it | The worker | Time already spent |
|---|---|---|---|---|
| a wait of a call (quota, sign-in, key, connection) | the host, after a refusal | a repair the host sees, another route, my human's choice | is kept | keeps counting, except for spent quota |
| my sleep | I | its condition, or my human's words | warm: kept; cold: given up | stops |
| a pause for money | a spent limit | Resume | is given up | stops |
| a technical pause | a record the host cannot read or save | the host's check, or Resume | is given up | stops |
| a Pause of the tree | my human, or I with `pause_task` | Resume | is given up, except while reviewers finish in it | stops |
| the next attempt after a crash or a restart | the host | nothing: the work runs again | is assigned again | goes on with saved work or a limit of its own |
| Continue after an ending | my human, or I with `continue_task` | nothing: the successor runs | a new task with a new id | goes on only with a limit of its own |

### Quota and auth waits

When a model refuses because quota is spent, a sign-in is needed or a connection is missing, the work does not fail. In my own rounds the same holds, as a rule, for an API key that was refused or has no money. The work waits where it stands, keeps its worker and its turn in a Project's folder, and its card says what is missing. The wait ends when the host sees the cause repaired, when my human presses Retry or chooses another model or account on the card, when the role gets another model in Settings (a reviewer's panel stays as chosen), or with a Stop, a Pause or a deadline.

**Who waits.** My own rounds and the Safety check first try the fallbacks my human set and wait when those fail, unless I chose to stay with my primary. Light, Vision, a reviewer and a helper bound to one model wait at once. A turn of an outside chat and a request that may leave only once never wait for access. A task that acts for such a chat waits for a sign-in, a key or a connection, but not for quota or money alone. A skill's review gets a refused sign-in or a missing connection back at once.

**What holds.**

- A wait opens only on a confirmed refusal, so nothing is paid twice.
- A choice on the card serves this work alone, also after a Pause or a restart, and reaches Settings only if my human ticks the box for it. If their organization sets the role, the card offers no such choice and an earlier one is dropped.
- If a choice for this work alone would send the text to another recipient than the one my human confirmed, it is withdrawn (`model_wait_recipient_changed`) and they choose again. A connector cannot confirm a recipient for them.
- Without the tick for automatic return, restored quota does not wake the role. A spent window of Kimi Code cannot be watched, so my human presses Retry or switches.
- The wait lives in the process that made the call. After a restart the work sends its request again, and a new refusal opens a new card.

**The clock of a task.** The narrower of the task's own limit (`execution_timeout_sec`) and the global ceiling (`OUROBOROS_TASK_ABS_CEILING_SEC`) applies; the ceiling does not bind a turn in the conversation lane. Four things stop this clock: quota proved spent, a Pause, a sleep and the queue before the first start. Tools and all other waits count. Time spent under a limit of its own never comes back: a retry, a Restart and a Continue carry it on, and a helper gets what is left. Under the ceiling alone, a Continue and a retry without saved work count from zero. No wait moves a calendar deadline, and a `timeout_sec` without `deadline_at` sets one.

Code: `model_wait.py` (the wait and the clock), `gateway/task_model_wait.py` (choices on the card), `supervisor/task_model_wait.py` (what the pages show), `reply_wait.py` (what a chat without a card is told), `owner_mailbox.py`, `route_health.py` (refused keys).

### Streams and transport waits

**A reply counts only when it is whole.** The host puts a stream together before any of its tool calls can run, and partial output is never an answer. A stream that breaks off has an unknown outcome: the provider may still charge, so the host does not send the request again as if it had failed. A reported price stands, but a zero followed by new output or higher token counts is unknown again, and without a final report the host never assumes zero.

**What may cut a stream.** The read timeout ends only a connection on which nothing arrives. A stream that has begun is cut by the deadline of the task or the caller, by the end of the work that owns it or, outside a paid review, by that work's limit on running time. The time allowed for sending and a reviewer's own wait do not cut it, so a late result can still be recorded.

**After a lost answer** the host first gets fresh evidence that the provider can be reached, without generating anything, and only then tries the round again on the same route. A `[SYSTEM NOTICE]` tells me that the outcome and any unreported cost of the first attempt stay unknown. A configured fallback may be asked without this evidence. An operation the engine has accepted and can still read is never replaced: the host looks it up again, never on another engine.

**One repeat after a timeout.** If a provider itself reports a timeout after the answer has begun, a helper bound to one API model may repeat the same request to that model once; if that fails, its parent decides.

**Requests that may leave only once** are this repeat, a send with a skill's late result, the repair of a diagram, and the unanswered round of a pause saved by an older version, to which an explicit Resume gives one new send. For them the host turns off the retries and redirects of the providers' libraries, because a redirect does not prove that nothing was sent. If it cannot, nothing is sent. Every send with an original file and many ordinary routes, OpenRouter among them, refuse redirects too, so that no key or file reaches another address. A compatible server in a tailnet may redirect, and so may some routes whose library cannot refuse it.

Code: `llm_stream.py` (putting replies together), `llm_observability.py` (their private record), `loop_transport.py` (trying again), `request_wire_receipts.py`, `transport_custody.py` (what left), `usage_accounting.py`.

### Exact budget pause and Resume

**A limit pauses work and loses none of it.** When a limit is reached after work has begun, the host saves the task's exact state, puts it back into the queue under the same id and buys no last answer. A limit of the tree or of the whole work closes new calls for the whole tree; the total budget holds only the task that met it. The paused task's delegated runs are asked to stop, and while one may still be writing, Resume answers `external_runs_unsettled`. A live call and a turn of an outside chat that was not moved into a Project cannot be paused (`exact_pause_unavailable`): they end without their unsaved state. As a rule so does a wake of my own clock (§6.13).

**A record that cannot be read is not a spent limit.** It causes a technical pause of the one task that met it, and its delegated runs go on. For most such causes the host checks again and grants one Resume by itself, if no Stop, Pause, Panic or limit forbids it. The others wait for a Resume, and after a Restart by my human or a Panic all wait for my human.

**If the pause itself cannot be saved,** a pause for money or by a person keeps the worker and tries again until it succeeds or a Stop, a Panic or a time limit ends it. A technical one usually ends the work as an interruption (`infra_failed`) that can be continued.

**Resume checks everything again:** the saved state must be whole or the work provably never started, no Stop, Restart or update under way, time left, and the money is read afresh. A refusal leaves the pause as it is. The permission belongs to this one pause and works once. A Panic hold is lifted by my human alone, or by a wake of mine if they confirmed after that Panic that my wakes may choose; anybody else gets `panic_requires_owner_resume`. After the deadline the card offers Close instead, once the work can safely be closed (§5.1).

**When a worker takes the work back,** every tool call without a recorded result is closed as UNKNOWN and not run again; the task must look at what it may have done. The old browser and services do not come back.

**Helpers are chosen one by one.** When a hold of the tree is lifted, a task's own hold stays, and the helpers wait until somebody resumes them with `resume_child_task`. After its own Resume the root may choose any of them, and a parent its own. Without that Resume the running root may choose only helpers held because the app was closed, not by my human's Restart or a Panic. A new hold of the tree or pause of the root ends a choice not yet used.

Code: `budget_pause.py` (saving and Resume), `work_stop.py` (what holds and who may lift it), `installation_stop.py` (Panic), `supervisor/events_budget.py` (limits and choices), `supervisor/dispatch_choice.py` (the last look before a helper starts).

### The model's own sleep

**How I wait.** `await_messages`, `wait_task`, `wait_tasks` and `delegate_wait` can put the work to sleep instead of polling. If I name no mode, the host tries a cold sleep and falls back to a warm one, for example for a conversation turn. With `in_slot` the call waits inside its process, and the time counts. A turn that nobody could restore, such as an answer in an outside chat, can only wait so.

**What wakes me.** My human's words, answers and controls end every sleep, and so do a Reply to the work, an outside message marked to wake me, a question a helper escalates and a question of my ordinary delegated run. If `await_messages` names tasks, runs or services, ordinary letters of others stay unread until I wake, and their senders are told so. A lost task record or a service that cannot be checked wakes me as `unknown`, never as success. If nothing is ready and a named task is itself held, the wait answers at once with `dependency_held`; the same request made again sleeps, and a hold that begins later does not wake me.

**A warm sleep** keeps the browser, the services and a root's turn in the folder, but not that of a conversation turn, and does not count against the worker cap. It is refused if queued work of another tree that I wait for needs that folder, because neither could go on.

**A cold sleep** frees the worker. It closes the browser, is refused while a service of the task runs, and hands my ordinary delegated runs to the host, which watches them and stops none when I wake. A root as a rule loses its turn in the folder (§6.15), and another work may write there before it wakes. So I commit first or sleep warm.

**A sleep holds only the task that sleeps:** its helpers go on, and queued ones start. Waking is not a permission to work: a Stop, a Pause, spent money, a passed limit or a taken folder still hold the task. After my human's Restart a sleeper waits for a Resume, after a Panic for my human; after a crash or any other stop a cold sleeper sleeps on. A helper in cold sleep that nothing can wake is closed when the work it helped has ended, after a Restart or a shutdown only once that work's Continue is admitted; its words and files are kept.

**`continue_in_background`** moves a conversation turn to a project worker under the same id, card and limits. An open service, reviewer's run or question to my human, among others, prevents it.

Code: `model_sleep.py`, `tools/control_events.py`, `sleep_custody.py` (runs handed to the host), `supervisor/ended_work_helpers.py` (closing helpers), `web/modules/work_status.js` (the words of the card).

### Coming back from a sleep

**A quick return keeps its beginning.** A provider's cache holds only an unchanged beginning, and a new one makes the provider store the whole transcript again. So if a cold sleep ends by itself less than 55 minutes after the last answered request was sent, the first request repeats the old system text and tools byte for byte. Route, sender, model, account, mode, tools and everything that binds the work, such as rules, Safety, accesses and unread words of my human, must be the same, and the request must still fit. Any doubt, a Resume, a control or a restart of the app builds the beginning anew.

One row after the transcript (`return_changes`) then says what reads otherwise now. My memory stays as it was shown, so a change made elsewhere during the sleep stays unseen until I read it or the view is rebuilt.

Code: `start_lease.py` (the kept beginning), `supervisor/sleep_wake.py` (who has a reason to wake).

### Owner Pause of a whole tree

**One Pause holds the whole tree.** It binds as soon as it is saved: no new tool, process, model request, delegated run or helper starts, except for reviewers already at work. A call already handed over finishes, delegated runs are asked to stop, and each member saves an exact pause at its next safe point. The Pause reads `requested` until nothing but such reviewers can still act, then `paused`.

**What cannot be paused:** the task that asks, one helper alone, a live call, a turn of an outside chat not moved into a Project, and work with an open Stop or with Stops that cannot be read. A root that has ended can still be paused while its helpers or reviews go on. A Pause never replaces a Panic hold.

**What a Pause costs.** My own round leaves an answer already requested unused if it comes late. After Resume it asks again, so my human may pay for it twice. No tool call is run again by a Pause: one cut short says that its effect may have happened, one never entered reads NOT STARTED. A finished answer is saved and, unless something new requires a round, delivered after Resume without a model call.

**Reviewers finish what they have started,** and that may cost more calls. An attempt that had handed nothing to its executor is recorded as `NOT_DISPATCHED`, which is never a PASS. After Resume the same request over an unchanged subject rejoins the attempts that had started, and saved answers are not charged again.

**A start nobody can confirm.** A delegated start whose reply was lost could be a run that writes beside the work. So it is not sent again, and Resume is refused (`owner_pause_effects_unsettled`) until its fate is known or somebody names it in `accept_unknown` with a reason. If the run turns out to work later, the tree is held again.

**Resume** makes the same checks for my human and for me, records who gave it and answers only for the Pause it saw. With a list of roots it keeps every Pause of my human or of an unknown author until that root is named alone. It returns the root, not its waiting helpers: those are chosen as above, or by my human, or by me from Main, by their id. If the root has already answered, it only lifts the Pause. Helpers in cold sleep, or waiting for their reviewers, go on by themselves under a living root. A moved turn of an outside chat keeps its daily allowance; only my human's own Resume puts it on the Project's budget.

Code: `supervisor/owner_pause_control.py` (setting the Pause), `owner_pause.py` (what may still start), `supervisor/owner_pause_resume.py` (a root that has answered), `supervisor/budget_resume_unstarted.py` (a root still in the queue), `tool_custody.py` (when a call has really ended).

### Continue after interruption or an unfinished author stop

Continue turns a root that ended unfinished into exactly one new root. The same request sent again, with its nonce, leads to the same successor; another gets `already_continued`. My human starts it, or I do; the host never does. The successor starts from the old result, notes and folder and never from the old saved state, so nothing is replayed. It keeps the room, or the Project the work was moved into, and its tie to an outside chat. It may continue a stopped delegated run (§6.9), but cannot steer the old helpers.

**Which endings qualify:** a recorded technical interruption (a Restart, a failed return after one, a shutdown or a code in `TECHNICAL_REASON_CODES`), my own `finish_task` with `action=stop`, and, for the work of an outside chat in a Project's worker, a temporary refusal for quota where the records prove that nothing was sent, no answer is ready and no effect is unknown. Everything else is refused, among others:

| Refusal | Why |
|---|---|
| `predecessor_live` | the work still lives |
| `author_finished` | it ended in the ordinary way |
| `not_a_root_task` | only a root can be continued; a parent starts a new helper |
| `stopped_by_owner` | my human chose the end: Stop, Wrap up or Panic |
| `hard_limit_reached` | a new id must not extend a deadline, a money limit or the task's own time limit |
| `final_answer_delivered`, `finalization_delivery_unconfirmed` | a second run could answer twice |
| `deep_review_restart_required`, `realtime_restart_required` | a deep self-review and a live call save no midpoint |
| `interruption_cause_unrecorded` | no recorded cause qualifies |
| `late_result_continue_unsupported` | the task only assesses a skill's late result |
| `billing_lineage_refused` | the record of who pays was refused |

**What travels.** My human's words, read or not, go along word for word with their files, but an answer to a card only if the old work had read it. What a schedule, a program or another task wrote never counts as theirs. If a source of their words is missing, Continue is refused (`owner_source_missing`). The successor has the same deadline, money cap with the spend so far, depth, tools, rights and chosen model. It gets a brief of the old result and my notes, but no approved plan or verdict.

**Two writers never share a folder.** If anything of the old work could still write, the successor is held (`continuation_writer_unsettled`, with `blockers`) and starts by itself once that has settled, never by a time limit. A call counts as ended when its process provably has, never because of its age, and what it started outside holds the successor until that is confirmed. A Stop cancels a held Continue for good; after a Pause, a Restart or a Panic it waits for a Resume.

**Going past what nobody can confirm.** For a Continue that never started, a Resume of this one task may accept delegated starts proved read-only, tool calls, model calls with a local receiver and settled merges, all of unknown outcome, named with their ids in `accept_unknown` with a reason. None of them is run again. A start is read-only only if every run it continued was. A run whose stop is unconfirmed and anything a living worker holds cannot be passed.

Code: `owner_continue.py` (which endings qualify), `supervisor/continuation_admission.py` (the one successor), `main_context_authority.py` (the brief), `supervisor/tree_census.py` (who may still write), `local_custody_repair.py`, `custody_owed.py` (ended calls), `delegate_resume.py` (accepted starts).

### Saved working state and application stops

**One saved state for each attempt.** While a task runs, its loop saves the transcript and both views of my context before the next request, around each batch of tools and before review or delivery. A crash leaves the old state or the new one whole; a power failure is not covered. If the save before a batch fails, none of its tools starts and the task is held (`working_checkpoint_unwritable`). Mail is confirmed only after the state that holds it is saved, so a crash loses none but may deliver one again.

**Which state counts.** A returning task takes the state of its wait first, then of its exact pause, then its working state. If that one cannot be verified, no older state takes its place, and the task is held. Two cases start again from the original request, and earlier effects may then exist: a crash left neither a usable state nor an earlier copy, or the worker cannot open the working state.

**What a recovery can repeat.** A round saved before its answer arrived asks the model again, so it may be paid twice. A tool call without a result is UNKNOWN and not run again. A complete answer goes to review and delivery, as a rule without a new draft; if it was already owed or sent, the work is not continued. A task past its deadline or time limit gets no second attempt. What a Restart brings back, and how long copies stay, is in §5.1 "Saved states after a crash or a restart".

**What a return renews.** The runtime facts, the route and the account are read again, except in a quick return. The tool list is chosen anew, and a notice names what changed. The deadline and the tree's spend go on, and the time the app was closed counts against the ceiling and can count against a limit of its own.

Code: `working_checkpoint.py` (the saved state), `supervisor/worker_health.py` (after a worker's death), `supervisor/restart_retention.py` (across a restart or update), `continuation_tools.py` (the tool list).
