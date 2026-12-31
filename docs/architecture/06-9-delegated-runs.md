# 6.9 Agent Core — Delegated Runs

I start an outside agent with `delegate_start` and steer, continue and end its run, here or on another computer.

### Nanny, transport and custody

What the engine and a nanny are: §6.3. The host talks to an engine on this computer only over a loopback address and never through a proxy, because the token it sends opens the whole engine.

If no engine of mine runs, the host starts the build that belongs to my release, or a newer one that has already served my data (§9). `OUROBOROS_CLAUDEXOR_BIN` names another program to start, `OUROBOROS_CLAUDEXOR_ATTACH_HOME` the engine of another installation of mine; the host then only joins that one, starts none and never turns to one that my human runs for themselves. A run stays with the engine that started it: every later look, answer, continuation and Stop goes there or fails.

The server sweeps **custody**, the host's record of its runs, every ten minutes.

Code: `gateways/claudexor.py` (finding and starting the engine), `gateways/claudexor_observation.py` (reading runs), `execution_domain.py` (which engine holds a run).

### Runs on another computer

A run can work on a Linux server whose engine my human has connected and trusts. A model can be asked there too (`claudexor@<engine>::<source>=<model>`). The task, its card and the record of its cost stay here; the run uses an account there. Choice of the computer and consent: CLIENT_CONTRACT §13. The host never moves a start to another computer. If a start is refused at the last moment, its files may already be there. After the trust is withdrawn, work already there goes on and is still collected and stopped on request, unless the connection now leads elsewhere (`remote_engine_changed`).

**What leaves this computer.** The host copies the chosen folder or the run's private copy, and the named input files. From a Git project it takes what Git does not ignore, from any other folder every file; nested Git projects stay here. A reviewer's copy also carries the evidence the host laid into it. **Nobody searches them for secrets.** An ignored file such as `.env` goes only if the start names it in `input_files`, which only a run that reads or investigates may do. Settings, sign-ins and my data folder as a whole are never copied.

**What comes back.** A run may write there in a Git project, and its changes return as a patch into the private copy here, where I apply or reject them. It may also write in a folder of that computer which the connection names (`workspaces`): such a run works in the folder itself, and its changes stay there. The investigation of a Project without a folder returns its files as evidence. Files over a limit (1 GiB for a whole run) wait there. The copy there stays at least until every file that is to return is here and checked or my human lets the rest go.

**If the connection is lost,** the run goes on and may spend. While connected, the host renews the run's time every five minutes. If no renewal arrives for the silence period (15 minutes, or the 1, 2 or 4 hours my human chose before the start), the engine there ends the run, unless my human set it a finish time. No renewal goes past the limit of the start, the task or the review, and none is sent after a recorded Stop or Panic, but one already on its way can still arrive. A Stop counts only when that engine confirms it; until then the run may still work. The test in Settings is a real small run and uses quota.

Code: `remote_workspace.py`, `remote_directory.py` (sending), `remote_collector.py`, `remote_returns.py` (bringing back), `remote_retirement.py` (deleting the copy), `remote_session_policy.py`, `remote_deadline.py`, `remote_deadline_protocol.py` (how long it may work).

### The records of starts and runs

Run changes reach `state/current.sqlite` before `logs/events.jsonl`. An unreadable store means unknown: new starts fail (`replacement_custody_unknown`); my context warns `CUSTODY UNAVAILABLE`.

**After a lost answer** the host asks the engine whether it accepted the start. A miss leaves outcome and cost unknown: a paid run may be working, beyond Stop until found. A repeat could start a second run. Only the proven receiving store may get the same ordinary request under its key (`retry_of` or sweep); on an engine naming no store, only `retry_of` may repeat it. A review may repeat its own continuation. Never repeat a claimed start, one asking for credits, one accepted at Resume despite its unknown outcome or one sent to another computer.

Age never closes a start. A first unclaimed local create that cannot connect or times out writing (`WriteTimeout`) cannot start a run: the engine needs the whole request. A recorded repeat or acceptance bars this proof. If only the ended sender's receipt shows the failure, the sweep also needs a temporary scope, because a registered path may now name another project; a journal without a later run or repeat, even a refused one, because a build before 7.11 could repeat a start unmarked; and a refusal from the same store, which keeps it 30 days by default. An unrecorded repeat to another engine or a since-replaced store stays unseen.

An **incident** notes that a run may still work although it should not. A confirmed Stop removes it, age never does; if the run ended by itself, my `delegate_cancel` clears it. An unconfirmed Stop of a Panic on another computer is sent again when its engine answers.

Code: `delegate_custody_current.py` (the store), `delegate_invocation.py` (one record for each start), `delegate_accepted.py` (tying a run to its start), `delegate_pending.py` (repeats), `delegate_unsent_start.py` (closing old starts).

### Claimed starts

A **claim** lets the engine decide one exact request. Issuing it starts nothing. One create can use it. After a lost answer even `retry_of` asks for the decision instead of sending again. The decision can bar a late create, so the host waits until the sender has finished. Panic, Pause and money limits normally prevent that decision; under a Pause my human's Resume of the root may ask because it needs to know which starts became runs. A review normally recovers its own starts (§6.10).

A claimed start without a run closes on proof its request never left (no cost) or on final refusal (cost unknown). The host can also ask for a decision after an unclaimed create: for the old starts above, or for a review once it ends or in "Reset all data".

Code: `delegate_accepted.py`.

### Collecting results

The server collects replies, costs and changed files even while the starter sleeps. Reviews collect their own. If saving a reply fails, the host books the cost once. A recorded duty to retry keeps the registration until saved or the owning store confirms absence. A Stop receipt cannot replace a saved reply. Each attempt names the final it read.

The collector asks runs exceeding their grant to stop. It starts no runs, answers no questions and applies no changes. It closes only results needing no decision. I decide on changes.

My context shows `DELEGATED RESULT AVAILABLE` until the judging task gets the full answer, or `DELEGATED RESULT NEVER READ` if it got only part or its attempt ended.

Code: `delegate_collection.py`, `delegate_capture_job.py`, `delegate_capture_attempt.py`, `delegate_named_evidence.py` (`.review-evidence/`).

### Ending a run

A deliberate end asks the task's runs to stop. An accident that ends the task for good spares healthy, paid runs.

| What happened | The task's own runs | Its reviewers' runs |
|---|---|---|
| The task finished, also with a stored failure | Asked to stop, as a rule within ten minutes | Go on; the review ends them |
| The task was cancelled, or a money limit was reached | Asked to stop | Asked to stop |
| My human stopped the work | Asked to stop in the whole tree | Asked to stop |
| My human pressed Pause | Asked to stop | Finish |
| A signal killed a worker with a retry left, my human's Restart, a server fault | Asked to stop; one not reached in time goes on | Go on, unless a restart ends them (§6.10 "Reading, leaving and resuming a review") |
| A worker with a retry left ended with an exit code, or a planned restart | Handed to the retry or the returning work, unless the restart replaces the engine | Go on, unless a restart ends them |
| Nobody decided: a lost provider, a final crash, a deadline at which the host ended the task, an unreadable result, a sleep, a technical hold | Go on | Go on |

**To cancel is to ask.** `delegate_cancel` answers `confirmed` (the engine shows the end, or its store has no such run), `requested` (accepted, no end seen yet), `failed` (no end proved) or `containment_fault_run_may_still_be_live`. The last two leave an incident. Only `confirmed` closes the run, without proving that all its processes are gone.

**A run found after a Resume.** If my human resumed a task although one of its starts was lost, and the run is later found at work, it goes on as the task's run, but the work is paused again (§6.8). `started_uncustodied` means that the engine accepted a start the host could not record, so I stay with that run to its end.

Code: `delegate_resume.py` (a run found late), `delegate_workspace_hold.py` (one lock for registering and releasing folders).

### Nanny verbs and continuation

A task steers the runs it started with `delegate_start`, `delegate_wait`, `delegate_cancel`, `delegate_answer` and `delegate_message`. Every start asks for a new run, even with the same text, unless `retry_of` names one recorded start of unknown outcome. If the first start for a nanny provably ran nothing and cost nothing, the helper as a rule ends without a model call. After any other failure it wakes, because a paid run may be at work.

**Words into a running turn.** `delivered` means that the agent took the message in, not that it obeys; `accepted` does not prove even the first. Only after `delivery_unknown` do I send the same `message_id` again. A route without live input answers `unsupported`. A continuation does not repeat my message.

**Who may write to a run:** any task of its starter's tree. Only the starter may answer or cancel it. If somebody writes to a reviewer's run, the card and the verdict say so.

`delegate_to_ouroboros` gives work to a linked Ouroboros, whose installation pays for it (§12.1); it brings no patch.

Code: `tools/delegate.py`, `tools/peer_delegate.py`, `tools/peer_letter.py`, `owner_wait.py`, `subagent_bootstrap.py` (the first start), `delegate_message_store.py`, `delegate_progress.py`, `delegate_reply.py` (messages and answers).

### My human's words in a run

As a rule what my human writes to a work goes at once to its unfinished helpers and open runs, but not to reviewers' runs or work given to a linked Ouroboros. A route without live input cannot take the words, and then only a later start or continuation brings them, so I continue a run that ended without words it needed. A running review keeps its subject; the next reviewer reads the words. The answer to a question card may wait until the work that asked reads its mail.

A start and a continuation bring all my human's messages for the work, whole and as a rule with the message each one answers. A note that could not leave, or whose outcome is unknown, is sent later while the run is open.

Code: `owner_relay.py` (to helpers), `delegate_interactions.py` (to runs), `delegated_owner_projection.py` (what a request prints), `delegate_feed.py` (what was missed).

### Continuing, planning and work orders

**A continuation is new work.** `continue_from` starts a new run that goes on from an ended one, but a step that was cut off may have taken effect and be done again. So I first look at what has left the folder, such as a mail or an upload, and say in the `prompt` what is done. If the earlier changes in a Git copy still wait for my decision, a run that writes goes on in that copy, and its patch holds both.

A continuation is refused if the earlier run is not mine, was a review's or cannot be read, is not seen ended, already has a continuation, or has an apply of unknown outcome; if the new run would get more access or, when it writes, another target; if a run with Persistent reasoning would change its mode, agent or model; and if the earlier work cannot be handed over. The engine goes on with the old session if it can; if not, or with `continue_carrier="packet"`, it briefs a new one from its evidence.

**Plan runs only read** and end with questions and, as a rule, a plan file. Then `delegate_answer` starts the next turn as a new run. `continue_from` with `mode="agent"` carries the plan out if the saved plan matches the engine's and no question is open; `override_plan_readiness` goes past open questions but replaces no missing plan. Only this step may give more access, only for the task that started the plan, while its rights and target are the same as then, and never beyond the limit recorded at the first start.

Code: `delegate_continuation.py`, `delegate_plan.py`.

### The work order a run receives

A scheduled helper's whole assignment stands in the `prompt`. For a run that I start directly my text stands there, and the contract with my human's words in `instructions`; a continuation brings those words in the `prompt`, because an old session may keep to its first `instructions`. The host adds, among other things, my human's standing rules, a list of the enabled and reviewed skills that are written instructions, some in full (`always_in_context`), and, for work on my body, the core of DESIGN and the address of BIBLE. If a knowledge note that applies to this work links another conversation to its room (§6.15), the messages written there since come whole, as far as this work may read them, but none under `declared` inputs. They stand only in the `prompt`: other people's words are context, not orders.

None of this widens what a run may do or lets it change my rules, skills or memory. The host never cuts an order; one that is too long is refused. If an order arrived only in part, its patch cannot be applied until the rest is delivered and checked.

Code: `subagent_work_order.py`, `delegate_source_coverage.py` (orders that arrived in part).

### Supervision, activity and recovery

**Waiting for a run is a sleep** (§6.8 "The model's own sleep"). `delegate_wait` wakes me when a chosen run ends or its linked Ouroboros is lost, when any of my runs asks something, when a helper I started ends or needs attention, for mail, a word of my human, a cancel or my deadline, and for one look I may plan ahead (`checkpoint_after_sec`). Progress is shown on the card and wakes nobody.

**What a run says** reaches the card as the agent's words and proves nothing. On a helper's card its newest message is also the helper's line (§3.1).

**When a run asks something,** I answer with `delegate_answer`, or pass the question up with `escalate`: from a helper to the nearest living task above it, from a root to my human. A question with a `timeout_at` lapses at that time, and the run goes on without an answer. An agent that cannot ask while it works is told to go on with an assumption; if it ends with `input_required`, I answer with a continuation.

**Coming back to a run.** A new attempt gets back only the runs and open starts that are proved to be its own. After a Panic, a signal, a passed deadline, a cancel or my human's Restart it gets no live run but may continue a finished one. If a question to my human returns after a Restart without its runs, I first wait with `delegate_wait` for the end of each old run, or two agents could write to the same files.

**A warm sleep that a stop of the server saved** (§9), even by a signal, keeps its attempt and can go back to its runs still open: by itself after an update (§5.1), otherwise on an explicit Resume. The host must watch each session and prove this attempt started or adopted it under the same authority. On automatic return the sender keeps its letter to a linked Ouroboros by the recorded link and attempt. Losing sight of the letter alone does not hold the sender or restore the link. After an unproved start, an unconfirmed stop, a letter to a linked Ouroboros, a Panic or my human's Restart, Resume answers `external_runs_unsettled` until those runs have ended. A Pause, or a Panic still in force, gives its own refusal (§6.8). A review that cannot change the work stays with its controller and bars nothing. A run already asked to stop, as after a fault, may still end.

Code: `delegate_supervision.py` (the wait), `nanny_pacing.py`, `delegate_activity.py` (the card), `delegate_feed.py`, `delegate_recovery.py`, `delegate_recovery_holders.py`, `delegate_hold.py` (coming back), `sleep_custody.py` (to a saved sleep's runs), `delegate_custody_reconcile.py` (the sweep), `delegate_bootstrap_identity.py`, `delegate_supervision_state.py`.
