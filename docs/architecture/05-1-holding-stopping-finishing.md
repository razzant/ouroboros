# 5.1 Holding, Stopping & Finishing Work

How my work waits, ends and is stopped (`cancel_task`). A saved Stop proves neither the work's end nor its cost.

The words are explained in §10 "Words used here". **Warm** means that a waiting task keeps its process, **cold** that it gives it up. I choose this for a sleep; a Pause is as a rule warm only if reviewers of the task were at work when it began.

| State | Where the task is | What moves it on |
|---|---|---|
| queued (`PENDING`) | in the queue, without a worker | a free worker, once nothing holds it |
| running (`RUNNING`) | with a worker or server thread, or a turn awaiting one | dispatch, completion, Pause, Stop, a limit or process death |
| waiting in place, sleeping warm or under a warm Pause | still RUNNING; its process is kept | what it waits for, Resume, a Stop or a limit |
| under any other Pause, or sleeping cold | in the queue with its saved work | Resume, the condition of its sleep, a Stop, or Close once its deadline has passed |
| ended | a stored result (`completed`, `failed`, `cancelled`); `interrupted` marks a broken attempt that may still go on | nothing; Continue starts a successor |

### The saved queue

The queue lives in the server's memory, and after a change one thread as a rule writes it to `state/queue_snapshot.json`. A missing or unreadable file does not tell a reader that the queue is empty. Code reads it through `queue_observation.py`, because plain JSON shows only an address in place of a long text that rows share.

**What may spend.** `state/queue_dispatch.json` tells every sender of a model call which trees a limit has stopped (§6.2 "Monetary authority and projections"). A change that only stops more is written before the queue, one that allows more after it, so nobody spends on a permission whose queue was never saved. While this file is missing beside a saved queue or cannot be read, no task sends a model call.

**What a start restores.** Queued and paused work comes back, however old the Pause is. A Stop or a finished result outranks everything restored. As a rule a root that was cut off unsaved is cancelled, and so are its helpers, which would otherwise work for nobody. This spares only a helper that was itself paused at a saved point. A parent whose work was saved keeps its helpers, with one gap: if any running helper was cut off unsaved, those that had not started can be cancelled too. A damaged file is copied aside and named in a warning in Main.

If a task that shall come back cannot be read, it may still exist, so as a rule the start stops with "The saved task queue is whole, so do not replace it": the server shows its pages, assigns nothing, and only a Restart tries again.

Code: `supervisor/queue_publication.py`, `supervisor/queue_snapshot.py`, `queue_observation.py` (reading), `supervisor/restart_returns.py`, `supervisor/workspace_preparation.py` (helpers whose start was cut off).

### Waiting, holds and Resume

**Waiting in place.** Warm sleepers and tasks awaiting my human, a linked Ouroboros or a review keep their process, page, services and sessions to avoid repeating work. A saved wait frees a worker slot. Returning can briefly exceed the cap.

**What ends a wait.** A message or explicit model switch usually ends a wait for my human. Until they answer on the card, the question stays open and I can do only what needs no answer. For sleep see §6.8.

**Bulk model and tier writes** check the root's recorded attempt and both choices without waiting for Q. They skip unconfirmed starts, holds, waits, seals and ending attempts. Passive tier binds and restores reach sleepers and verified returns before dispatch, including direct retries. Bulk mail ends no wait (`owner_model.py`, CLIENT_CONTRACT §5).

**A pause** goes from `pausing` to `paused` once saved in the queue and, for my human's Pause, once the task's own runs end. Reviewers may still be working.

**Resume answers one Pause.** A later Pause wins. A Stop, restart or update in progress, exhausted time or funds, unreadable saved work or unsettled delegated runs can block Resume. A failed save restores the pause.

**A restart or a crash during a wait.** A planned restart closes the browser and services. A wait for an answer or review usually continues under the same id. My sleep continues automatically after an update or a restart I requested. After my human's manual Restart, sleep needs Resume. So does a saved wait after a server crash. A worker crash after waiting in place rules out retry because it could repeat actions. Unless a saved Pause restores the task, it fails and my human can choose Continue. Sleep and Pause stop the running clock. Waiting for an answer or review leaves it running.

Code: `owner_wait.py`, `supervisor/park_confirmation.py`, `pause_notices.py`.

### Keeping the computer awake

While something acts, the host asks the computer not to fall asleep, on battery too, for example a work or a live call. If nothing acts but something will come by itself, such as a wake time, a schedule or the reset of a limit, the host asks only on confirmed mains power. What waits without a time limit for a person, a watch and the ordinary rhythm of my wakes do not keep it awake. Whether a time I name keeps the computer awake is as a rule my choice (`keep_awake`); if I say nothing, a recurring schedule does not and most others do. The request ends after about 100 quiet seconds. Only macOS, Windows and a GNOME session can be asked.

Code: `supervisor/unfinished_work.py`, `stay_awake.py`.

### Time limits and silence

**Silence stops nothing.** If neither a task nor its helpers make progress for `OUROBOROS_TASK_IDLE_TIMEOUT_SEC` (900 seconds by default) and no open model call, tool or known wait explains it, the task and the nearest one above that waits for it get a notice, and the card reads `No recorded progress since …`.

**Two limits end running work.** One is its deadline, a calendar time. The other, on running time, is the narrower of its own limit and `OUROBOROS_TASK_ABS_CEILING_SEC` and ends no root that already has its result. That ceiling is off by default and does not bind a turn in the conversation lane. At a limit the task is asked once for its final answer and gets 120 seconds for it (`OUROBOROS_FINALIZATION_GRACE_SEC`; 0 leaves out both), after a deadline without a new model call. Then its worker is killed, unless the limit was raised meanwhile. A result or an answer already saved wins; otherwise the task fails as `deadline` or `absolute_ceiling` and is never tried again. If the exit of the worker cannot be confirmed, the task gets no result and no retry, because a process that lives can still act and spend, and my human hears that a Restart is the next step. One gap: the repair of stale records can later write `failed` while that process still lives. In the queue only the deadline counts.

**A pause can outlive its deadline.** Work that waits in the queue and was paused after it had run, or by my human, stays when its deadline passes. It can no longer resume, but only a Stop or a Close ends it, because a clock has no right to throw saved work away. My human or the parent task can choose Close, which keeps the saved material.

Code: `supervisor/queue_timeouts.py`, `supervisor/task_reaper.py` (the kill), `supervisor/expired_park_close.py`, `parked_deadline.py`.

### From a step to the chat

**Working steps** are saved by one thread, so a slow disk does not stop the loop. A step not saved yet is shown already but cannot be answered. Unsaved rows wait in memory, where room is limited: an ordinary stop tries to save them, a crash or Panic as a rule loses them.

**An answer is owed before it is sent.** The host saves the text and room in `state/terminal_deliveries.json`. If saving fails, it usually still sends, but a crash could lose the answer. After earlier steps are saved or given up, a named final, even in a direct chat, checks the Project's registered room (§6.15) unless pinned to a room. A failed lookup keeps it owed. A receipt records the room reached, even after a later move. A Stop cannot retire a notice whose room it cannot verify.

**What a failed send means.** The host usually retries for about an hour, then keeps the text and marks delivery unconfirmed. If the first send failed with unknown effect, it skips retries because the message may already be in the chat, and the card says so. A crash can hide that a send began; then a retry can deliver twice.

Code: `supervisor/progress_writer.py` and `dialogue_retry.py` (steps), `supervisor/terminal_delivery.py` (the outbox), `supervisor/progress_delivery.py` (the order).

### From the final answer to Done

**The answer goes first.** The final answer of a root is registered in the outbox and sent before the cost, the evidence for reviews and the result are stored, because my human should not wait for bookkeeping. A helper, a turn that an outside request waits for and a few other cases wait for the stored result. If my human's Pause came before an answer that I chose with `finish_task`, nothing is sent; after Resume new words give me another round, and without them the same answer is delivered.

**The files come next.** Unless the work was cancelled, the card stays open and the worker stays taken until a helper's result is taken over from its own folder and owed changes in a workspace are saved. If that saving failed, the card reads Done with warnings, and nobody can apply the changes. Then `task_done` frees the worker, and Done is shown; a parent's answer waits until the endings of its finished helpers are seen.

**If a worker dies after its answer was registered** and before the result is stored, the task ends as failed with that answer and does not run again. An outbox that cannot be read counts as registered, because a second run could answer twice. An answer that was never registered and is lost is not sent again, and the card says that delivery is unconfirmed.

On an exception the first write records the ending and its Project duty (§6.15). Only that attempt can complete the same failure report, without replacing a Stop or reopening synthesis. Orphan repair also records the duty with the ending. Publication waits for the files; a missing start can leave the time unknown.

Code: `agent_task_pipeline.py`, `headless.py` (files), `task_status.py` (repair), `supervisor/events_task_done.py`.

### Cancellation

**A Stop is a saved request** in `state/cancel_intents.json`, apart from the status of the task, because a request kept in the status could be read back as a result (§10 invariants 14 and 15). If it cannot be saved, as a rule nothing is stopped, nothing tries again later, and the work goes on costing money. My tool then answers `CANCEL_INTENT_WRITE_FAILED`, or `CANCEL_INTENT_PROJECTION_CORRUPT` if the file is damaged, and the API 503. Repair the cause before you stop the work again. A Restart that can save its own record ends the workers all the same, and Panic needs no request.

**One task or its whole tree.** Stop in the app and my `cancel_task` cover everything below the task too, because nobody would read what its helpers still work out. Running work is ended first. A request can be widened and never narrowed, and a stopping tree takes no new helper.

**How running work is ended.** One handler claims the request, kills the worker and waits until its exit is confirmed; a worker that survives leaves the request open. A running turn in an outside chat is not killed but ends itself at its next check. A turn inside the server has no process to kill. Stop now tries to end the command it runs, and ends the turn itself at its next step, without another model call.

**Which ending stays.** An ending that the work reached by itself stays, with its answer. The Stop still puts the related follow-ups of the work on hold until my human or I restore them.

**What is saved before `cancelled`:** the last text of the task and the changes in its folder. Its delegated runs are told to end first, because a folder read while somebody writes in it would give half an edit. As a rule a failure to save does not hold the Stop up.

**What `cancelled` says, and what it does not.** `delegated_runs_unreconciled` lists runs that did not stop or could not be checked, so they may still cost money. `workspace_capture_gap: not_saved_at_stop` says that edits are not in the result; they may still be in the folder. As a rule my human gets one closing message, which a crash can repeat. The cost comes from the ledger or stays unknown. `cancel_origin` proves the way a Stop came and not which person sent it, even where it says `owner`.

**When a Stop hangs,** read the `cancel_intent` rows of `logs/supervisor.jsonl`: `waiting_for` names what the Stop still waits for. The host tries open requests again every 20 seconds. While a Stop is open, new messages to the task are refused and it never starts; while the file of requests cannot be read, no task is assigned.

Code: `cancel_intents.py`, `supervisor/task_lifecycle.py`, `supervisor/inline_carrier.py` (turns inside the server), `cancel_stop_observation.py` (a call under way), `supervisor/ended_work_helpers.py` (what is saved), `terminal_projection.py`.

### Stop policy and hurry

**At once, or after a last turn.** A running root ends at once, or with Wrap up (`finalize_then_cancel`) after one last turn. A Wrap up of the tree first ends the helpers, without a last turn. Then the root gets one model turn, without tools, to sum up what there is. No model is called if time is up, if the provider is out of reach or if a finished answer already exists that nothing newer has overtaken. A root that waits in the queue or under a Pause is ended at once, and Panic gives nobody a last turn.

The last turn has the same 120 seconds as at a time limit, from the moment the root has received the request, and it ends at the root's own limits or ten minutes after the Stop at the latest. For a tree the host lists for my human what each helper and run had saved. Stop now, chosen meanwhile, ends the work at once, and no later Wrap up changes that.

**Hurry** is my human's wish that a work finish sooner. It ends a sleep and a wait for my human or for reviewers, answers no question and leaves out no review and no Safety check; it only lets me answer without first reading reviews that have just arrived. It changes no setting and lasts for one attempt.

Code: `owner_stop_receipt.py` (the list), `owner_hurry.py`, `gateway/task_hurry.py`.

### When a worker dies

The host asks in this order whether the attempt left a saved ending, was paused, or had its final answer in the outbox, and the first yes decides; a task whose pause or sleep was saved stays so. If one of these cannot be read, the case waits, as a rule without a time limit.

**One retry.** A death may be followed by one retry; a Restart or a Resume uses up none. The retry keeps the id and goes on from the last working state the dead attempt saved, else from the one it had started with. If that state is damaged or there is none, the retry as a rule starts from the original request. Without a retry a cycle of Evolution that was switched off meanwhile ends as `cancelled`, any other task as `failed` with `infra_failed` and the reason: `worker_crash_retry_exhausted`, `worker_crash_owner_wait` (it had waited in place), `worker_crash_budget_pausing` (its state from a Pause or Resume is lost) or `worker_crash_retry_admission_blocked` (the queue refused it).

**What the dead attempt had started outside.** After an ordinary exit the retry takes over the task's own delegated runs. After a death by a signal the host first asks for their cancellation. Without a retry they go on as a rule, because a crash is not a decision to stop paid work.

Code: `supervisor/worker_health.py`, `supervisor/task_reaper.py`.

### Saved states after a crash or a restart

What a saved state holds is in §6.8 "Saved working state and application stops". If the archive cannot give it now, the next attempt waits in the queue, and the host tries again every 20 seconds. If the state proves lost only then, the task is as a rule held (`saved_work_unverified`) and does not start from its request.

**A Restart or an update names the work that is to return** before anything is stopped (§9). An update that cannot save this list stops nothing. A Restart goes on without it: after a Restart that I asked for, the work waits for Resume, while my human's Restart cancels running work that it could not name. A turn of my human that was cut before its first save starts again if the ledger proves that no call had been made and the outbox proves that no answer is registered. A deep self-review and a live call do not go on.

**Keep** is my human's protection of a task from cleanup. When it is lifted, copies that nothing can load any more are removed after `OUROBOROS_GC_RETENTION_DAYS`, as a rule counted from the end of the task, so perhaps at once.

Code: `working_checkpoint.py`, `supervisor/restart_retention.py`, `supervisor/worker_health.py`.
