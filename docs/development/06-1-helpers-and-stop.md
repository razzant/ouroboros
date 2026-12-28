# Helpers, delegated runs, Stop, Settings

Read this before you change how a helper or a delegated run is started, watched, recorded and taken over, how a task is stopped and its status read, or what setup and Settings save.

### Live subagents

A helper is a task started by another task, its parent. Its work is done by its own model or by a delegated run, a session of an outside agent such as Codex in the engine, Claudexor. The helper's own model is then called the nanny: it watches the run and judges what comes back. See ARCHITECTURE §6.3 and CHECKLISTS items 16 (`subagent_isolation`) and 19 (`delegated_transport`).

#### Starting a helper and its run

**Only the tool `schedule_subagent` creates a helper.** The task API and the CLI refuse it, because the helper would have no parent to take its limits from. A new parameter goes into `ouroboros/tools/control_subagent_spec.py`. A new ability goes into `required_capabilities`, because the host, the program around the mind, reads no prose.

**The parent chooses who does the work.** `subagent_id` names one enabled row of the owner's list `OUROBOROS_SUBAGENTS`: a route, which is a model or an outside agent, with its account and effort. An empty list offers Main as `main`. The helper runs on the copy of the row taken at scheduling, not on later Settings. Add no second way to select, no ranking and no substitute. If the row cannot run, the host says why and the parent chooses again, because a substitute could spend API money where the parent chose a subscription.

**A restart must not buy the same run twice.** Only fresh work starts its delegated run by itself. After a restart the host first restores the nanny's saved state, if any. It repeats a start that got no answer only under its first key, so that the engine can return a run it already has. With saved state it does so only once no task answers for the start. No other model takes over (`ouroboros/delegate_recovery.py`, `tests/test_delegate_recovery.py`).

**Unknown never becomes "nothing ran",** or a live run that costs money is hidden. Add a reason to `_DEFINITE_UNRUN_REASONS` (`ouroboros/subagent_bootstrap.py`) only if it proves that no run exists; a refusal with the id of a start never does. Unreadable run records are `evidence_read_failed`, not an empty list, and a nanny that ends without a successful run on the chosen route is `incomplete` or `unknown`, never complete.

**The work order.** A delegated run receives the whole assignment and the authority the host derived, each once. Do not cut them or make the run fetch them. State its access once, from the typed value (`ouroboros/delegate_start_instructions.py`), never from the parent's words, and add no ban, because it can keep the run from its inputs. A single call may ask for less access than the row gives, never more.

**Messages to a live run.** The engine's catalog says whether a run takes them (its operations and `liveInput`), never the vendor's name. Use a `message_id` again only after `delivery_unknown` and with the same text, so that nothing is delivered twice. The owner's later words go the same way, marked `owner_words`, but not into a review or a run on a linked Ouroboros, another installation (`ouroboros/delegate_interactions.py`, `ouroboros/delegate_message_store.py`).

**Quota and spend.** Read route health through `ouroboros/subagent_route_health.py` and quota through `ouroboros/claudexor_observations.py`. Quota refuses a start only while the engine reports a block and names the time to look again. Paid credits that the owner has approved may lift such a block for Codex, but never a cooldown ([Passive quota read](../PASSIVE_QUOTA_READ.md#exact-configured-actor)). Read what was spent with `usage_accounting.usage_breakdown` (`include_custody=True`), which fails rather than answer zero; the sum is complete only with `cost_final`.

#### What a helper may do

**A helper gets no more authority than its parent.** Its deadline can only move earlier, and its right to start its own helpers can only shrink. A global depth of zero stops every new helper, but not the runs a task starts itself. In `task_constraint`, the record of a helper's limits, `"false"` means false. A helper without a valid constraint gets the read-only profile (`ouroboros/tool_access_roots.py`), one scheduled as read-only stays so, and a live helper cannot share its parent's data folder.

**An acting helper,** one that may write, can ask reviewers about its work with `review_change`, which approves, commits and integrates nothing (`tests/test_review_change_child.py`). Outside Cyber Pro it cannot commit to the body, Ouroboros's own code: each direct parent takes the result with `integrate_subagent_patch`, up to one that may land it through `commit_reviewed`. The task that the owner's Continue creates may take over what a finished direct helper did in `self_worktree` or `external_workspace`, but gains no Stop, Resume or `discard_child_result` over it (`tests/test_continue_successor_integration.py`).

#### Where its work lands

**The edits of a delegated run** go into a private copy when it works in a Git tree or on a skill payload, and only `integrate_delegated_patch` brings them to the target. The run edits the target itself in a Git tree with `workspace="in_place"`; as a rule in the private copy of the helper that starts it; in an ordinary folder with `direct`, the default there; and in a declared folder on another computer (`tests/test_delegated_in_place.py`, `ouroboros/remote_workspace.py`). When a copy is applied, the rights of the applying task are checked anew on the target recorded for the copy (`ouroboros/workspace_copies.py`, `tests/test_orphan_apply_authority.py`).

**Ordinary folders.** Without Git the engine returns files instead of a patch. Keep the parent's choice of `direct` or `copy`, never run `git init` to get a diff, and hand over whole files and the names of deleted ones, because an empty diff proves nothing. Never say of direct edits that they are still to be applied or that a discard has undone them (`ouroboros/delegate_directory.py`, `ouroboros/delegate_folder_delivery.py`).

**Investigations.** The changes of a run that may not change the product are kept as evidence and never applied. Ask `candidate_apply_possible` whether something could be applied, and `independent_review_without_apply` whether Continue may pass over a run that still lives (`ouroboros/delegate_registration_policy.py`); never guess either from a path (`tests/test_investigation_custody.py`).

**Copies.** Whoever adds or changes a mechanism that copies a project, workspace or store names its job, the fault it prevents, its size on a small installation and what removes it (CHECKLISTS item 29 `copy_mechanism`).

#### Whose run it is and how it goes on

**A review's run belongs to the review.** It stays when the author, the task whose work is judged, finishes. Only cancelling the author's task, Panic, the review's own time limit or a blocking question that will not expire in time stops it. The run of a deep self-review is the task's own. Code for money, access checks and folder registrations covers every run, whoever started it. Add a new reader of a task's own runs to `tests/test_custody_owner_kinds.py`.

**Continuing a run.** `continue_from` refuses only for a condition in `ouroboros/delegate_continuation.py` or `ouroboros/delegate_plan.py`. The new run goes to the earlier one's computer; every other fact about that run is advice in the new prompt, because a resumed session may keep its first `instructions`.

A pushed event only wakes whoever waits for a helper; its effective status decides whether it has ended.

The other tests are `tests/test_acting_subagents.py`, `tests/test_nested_rights_depth.py`, `tests/test_delegated_directory.py`, `tests/test_delegate_*.py` and `tests/test_review_session_ephemeral_scope.py`.

### Records of delegated runs

**Order comes from the place in the store** (`event_ordinal` in `ouroboros/delegate_invocation.py`), never from the time or the id of a run. If old records cannot prove an answer, it is `legacy_gap` and never "no such run". The explicit rebuild (`python -m ouroboros.startup_migrations --data-root DIR`) may run only while nothing else writes to that data folder (`tests/test_custody_*.py`).

**Registrations.** The engine registers, as a rule, the folder a run works in, and runs can share a registration (ARCHITECTURE §10 invariant 18). A change in `ouroboros/delegate_registration_policy.py` keeps these rules:

- Unless the engine reports whether it has just created a registration, look it up and create it under one lock of that folder, or two starts create two. Check its id again before the start is recorded.
- Never hold the lock of a registration or of an engine while a start copies its inputs.
- A registration stays while any start or run registered there still needs it; whoever finishes last may release it. Other projects' work in the folder does not hold it here: the engine refuses the release while that work runs. One that is not proven to be this host's own is never released, nor is the owner's own project. A release archives the runs, so ask first whether an answer is still to be read or a reviewer's run may go on (`review_use`; `answer_unread` for an ordinary run); the release would lose both (`tests/test_delegate_registration_lifetime.py`).

Neither shutdown nor Panic waits for the threads that collect results (`ouroboros/delegate_collection.py`, `tests/test_server_capture_exit.py`).

### Cancellation and effective status

See ARCHITECTURE §5.1 "Cancellation" and "Stop policy and hurry" and §10 invariants 14 and 15. Code: `ouroboros/cancel_intents.py`, `supervisor/task_lifecycle.py`, `supervisor/cancel_publication.py`, `supervisor/owner_stop.py` (Wrap up, which allows one last answer), `supervisor/queue_transitions.py`.

#### Whether a task is over

**One module says whether a task is over.** `ouroboros/task_status.py` joins the stored result, the copy in a helper's own folder and the live queue into one effective status. Ask it and compare against `SETTLED_STATUSES`. Some modules still write the final ones out by hand, so whoever adds one searches for `rejected_duplicate` in lower and upper case. Decide from typed facts, never from words in a text, and read the queue through `queue_observation.load_queue_document`. An old heartbeat does not prove that a worker is gone, so a cancel assumes that it lives.

**An old copy must not overwrite a later cancellation.** `project_replica_task_result_fields` in `ouroboros/post_task_checkpoint.py` decides which fields of a helper's own copy may change the main record (`ouroboros/headless.py`).

**A wait looks into the mailbox and takes nothing.** Only the loop delivers messages and acknowledges them once the state that holds them is saved. A mailbox is remembered as empty only if all of it could be read (`ouroboros/tools/control_task_results.py`, `ouroboros/owner_mailbox.py`).

An ending also ends the wait for an answer to each of the task's questions (`ouroboros/owner_quiz.py`). Rounds and tokens that a failed loop could not record are unknown, never zero.

#### Stopping a task

**A Stop is a request, never a status.** Whoever cancels a task or its tree first saves the request with `request_cancel`, and if it cannot be saved, stops nothing and tells the caller. Only two such stops may go ahead even so: that of a helper whom the root's request covers, and the owner's Restart. Panic, shutdown and a hard deadline need none. Switching off background consciousness, the thinking that Ouroboros starts by itself, still breaks this rule.

A stored result does not prove that the worker is gone, so ask also: `task_has_live_ownership` in the server, `task_has_live_queue_ownership` in a worker. A saved request may widen from one task to its tree and harden from Wrap up to Stop now, but never go back. If a Close of an expired wait is refused, send no Stop instead, because the task may have gone on since. `task_done` counts only if the stored result is final or `interrupted` (`supervisor/events_task_done.py`).

**Say who asked, and only what is known.** The door a request came through does not prove that the owner sent it. Only the typed `request_origin` names an actor; without it the actor stays unknown. Keep `cancel_origin`, the recorded cause with its whole reason, in the result, the history, the cards and every read of the result. A new `source` needs a phrase in both `CANCEL_SOURCE_PHRASES` tables, in `supervisor/cancel_publication.py` and `web/modules/cancel_presentation.js`.

**An unconfirmed send is reported as unconfirmed.** As a rule the host sends the chat a notice, unless a receipt proves the same delivery in the same chat (`supervisor/terminal_delivery.py`, `tests/test_cancel_pending_outbox.py`).

**Hurry belongs to one attempt.** It is the owner's wish to finish sooner. Write its record only through `ouroboros/owner_hurry.py`, never through `write_task_result`. A new attempt under the same id must not inherit it (`owner_hurry.retry_reset`). The buttons are in `web/modules/task_control_menu.js`.

**No recovery pass waits for another:** each has its own lock (`HOST_DUTIES` in `ouroboros/server_maintenance.py`), so a slow one holds up no Stop (`tests/test_terminal_maintenance_independence.py`, `tests/test_cancel_event_dispatch.py`).

Add a new writer of a final status or a new caller that closes a request to `tests/test_cancel_protocol_inventory_s6.py`. The other tests are `tests/test_cancel_*.py` and `web/tests/cancel_origin.test.js`.

### Onboarding and Settings surfaces

See ARCHITECTURE §2 and §3.2 "Settings and onboarding".

#### What a save reaches

**A save does not change running work** in context mode, effort, review settings and the list of agents, because a task copies them at its start (`TaskSettingsSnapshot` in `ouroboros/settings_integrity.py`). After a Resume it reads the last two anew. The models and accounts of roles, provider keys and the room's switch for helpers are read anew at every use (ARCHITECTURE §7.1 "When a change takes effect", `tests/test_project_cognition_runtime.py`).

**Never put a room's choice into the server's or a worker's environment,** or one room would decide for all tasks of that process. Code that writes settings or passes one by name to a process or a skill reads the document on disk, or a key that the owner cleared would come back from an old copy.

**What the mind may save.** Below the access mode Cyber Pro a general save, `POST /api/settings`, skips the settings that only the owner may change, such as Access, Context and Safety, whoever sends it; the owner saves them through the endpoints in `OWNER_SETTING_WRITERS`. In Cyber Pro it takes them too. The Access in force decides this, not the one saved for the next start.

**One setting, one control, one writer.** List each setting's control in `web/modules/settings_rows.js` and save through `web/modules/settings_controls.js`, which only a few old forms still bypass. Add its endpoint to `WRITES` in `web/tests/settings_one_writer.test.js`.

On the server these saves end in `ouroboros/gateway/owner_settings.py`. Refuse an invalid value before the bytes are on disk, with `unsaved_error`, which answers `saved: false`; if a step fails after that, say that the settings were saved.

**Facts that the environment may not supply,** such as the time setup was finished, are in `config.ENDPOINT_AUTHORED_SETTINGS`. Only their own endpoint sets them, or an inherited variable could end setup before the owner has seen it (`tests/test_settings_env_on_disk.py`). One that other processes need goes into `_DISK_AUTHORED_SETTINGS` instead, like Safety, or, if the environment may supply it until it is saved, into `ENDPOINT_WRITTEN_SETTINGS`, like the language.

**Saved, proposed and observed are three facts.** A status or a catalog that cannot be read never empties a row. A list of agents that the host has proposed is saved only when somebody edits it, when setup ends or when Colab starts (`ouroboros/server_runtime.py`). A late proposal never replaces what the owner is editing. Save an empty choice that has a meaning as a word, such as `auto` (`EXPLICIT_EMPTY_CHOICES`), or as a marked blank (`EXPLICIT_BLANK_KEYS`), or the launch environment decides.

#### Setup

**Setup is one page and one transaction.** `GET /onboarding` serves every installation (`ouroboros/gateway/onboarding_host.py`, `web/modules/onboarding_overlay.js`). A client accepts the answer of `POST /api/onboarding/complete` only with `ok`, `runtime_mode` and `restart_required`. For the Main model setup never offers an account that can only run agents. "Without an API key" must not read as "free", because the subscription's limits still apply.

**First agents and models.** Use only listed preferences and successors from `ouroboros/subscription_install_presets.py`. Only a current account and program read can identify a failing program. Only the owner may leave it out. Exclude its suggestions by `credentialHarness` too. Preview changes the draft, Start saves it as shown (ARCHITECTURE §2, `tests/test_onboarding_left_out_programs.py`).

#### Agents, models and accounts

**Choosing a model and an account.** `web/modules/model_chooser.js` only suggests. A saved model, source or account stays selected when the catalog cannot be read or does not list it, and an empty account means the engine's rotation. `credentialHarness` says which program's accounts serve a source, never the source's name. In the row of an outside agent an effort that contradicts the one in the model's name is refused; for an API model the name wins (`web/modules/route_editor_primitives.js`, `ouroboros/route_spec.py`).

**One list of agents.** Helpers and reviewers are rows of `OUROBOROS_SUBAGENTS`, so build no second editor for reviewers (`web/modules/subagents_settings.js`). Name a row by its route, never by a stored label or its place in the list. A change of an API model or of its account never sets `delivery` to `packet` (chapter 05, "Review pool and paid cycles"; `ouroboros/review_native_episode.py`).

**Vendor programs.** How an account signs in, which updates are possible and where a list of models came from is read from the engine's typed fields, never from the vendor's name, except in the sign-in of Codex (`loginFlow`; `ouroboros/gateway/claudexor_accounts.py`, `ouroboros/claudexor_daemon.py`). Never run a task again because of an update (`tests/test_harness_*.py`).

**A control the owner cannot use is worse than none.** Without an agent subscription, show the API and local agents that are set up and never invent a route. A saved row for an outside agent that is not available stays visible, and its start is refused. It never becomes a paid API call. On these pages write "agent", never "coding agent".

The other tests are `tests/test_owner_settings_write_seam.py`, `web/tests/settings_rows.test.js`, `tests/test_model_chooser_browser.py` and `tests/test_onboarding_*.py`.
