# Managed Update Rule

Read this before you change how an official version is applied, how an earlier one is restored, or how boot recovers from either.

Only the owner starts **Update** or **Replace**. Update merges the official version into the work branch. Replace sets that branch to the official version. **Restore** returns to an earlier commit and can also start through `vcs_rollback`. A Git tool such as `vcs_pull_ff` can move the checkout without these safeguards (ARCHITECTURE §9 "The update door").

Code: `gateway/control.py`, `update_channels.py` and, in `supervisor/`, `update_merge.py`, `update_merge_plan.py`, `update_candidate.py`, `update_recovery.py`.

### Before anything changes

**Record intent for crash recovery.** `write_update_tx` saves both commits before Update or Replace touches work and the resolver's identity before staging conflicts. Restore saves HEAD and local work and moves the files without a transaction. Restore and Replace to older store formats wait for Restart to export the data.

**The owner decides even with missing or failed checks.** Show both commits and refuse if either moves. Explain known and unknown effects on Claudexor, its data and running work.

**Before stopping work**, check the Git index lock and, for conflicts, the resolver's queue. After the stop, refuse resolution if the budget is unreadable or the global limit reached and the resolver or reviewers may charge. Return edits and tasks on refusal, not services.

Code: `supervisor/update_merge.py`, `update_qualification.py`; `tests/test_update_qualification.py`.

### Stopping work and giving it back

**Keep the order in `_stop_repo_writers`.** Close the gate, drain server turns and maintenance children. Refuse on timeout, a conversation awaiting handoff (under Q), or while the store still lacks a wait the supervisor took or the outcome of a Resume it began (`worker_owner_wait.park_owed`). Otherwise record returns, stop workers, name waits saved meanwhile, stop services and check for survivors. Such a late wait is handed over only once the receipt holds its name, and no older step stands in for it. Panic returns nothing.

**Exit 42 proves only an exit.** A sleep an update stopped beside open sessions goes on once each is proved its own and observed, and the next boot's finalizer confirms `applied`: for that very update, with the supervisor ready and the server started from its commit. An older version's receipt owes the same word. An update given up in its own process, or a merge still being resolved, can send no such word: there the sessions alone decide, until an owner Restart begins. A return in the very process that stopped the work checks its original Project as boot does and lends a later boot nothing. No wait starts over a worker whose own drive has yet to say how it ended: ticks ask again, and an exit nobody proved is left to the next boot. Other waits return as after any restart (`supervisor/restart_returns.py`, `tests/test_warm_restart_retention.py`, `tests/test_retry_resume.py`).

**One lock keeps two changes of the files apart.** Update, Replace, Restore, the factory Reset, saving a recovery point, Restart and Evolution's cleanup take `acquire_update_lock`, and refuse while a transaction is open; only the Restart that lands the change may pass.

**While files may change, no turn starts.** Written words wait in the saved queue; a live call is refused. While the resolver works, conversations go on, and Main can steer it with `tell_task`. But other tasks are refused every code tool, except in Cyber Pro. Even there only the resolver can commit with `commit_reviewed`, because another would take in its half-resolved merge.

Code: `supervisor/evolution_cleanup.py`; `tests/test_update_abort_retention.py`, `tests/test_update_apply_routing.py`, `tests/test_update_owner_conversation.py`.

### Local work

**Keep uncommitted work out of the merge.** Preflight and Apply both merge HEAD with the target. The preview records edits and untracked files separately in `local_snapshot`. Update stashes them before merging and tries to restore them uncommitted after a healthy start, refusal or rollback. Never drop the stash. Its `rescue-local-*` branch stays until the owner removes it. Replace and Restore leave edits in a rescue copy. Ignored files have no copy. Refuse moves that could overwrite or track them, except during failed-update recovery.

**Return the edits once.** Log intent before `git stash apply`, then its outcome. Close only with the edits back or safe in the stash. After interruption, boot only verifies the stash and reports uncertainty. A second apply or reset could destroy later edits.

**An older version must not touch an unfinished return,** or its recovery could erase the files just returned. So while the edits return the transaction has schema 2, which an older version refuses. A rollback with stashed work sets it before the older code is checked out.

Code: `supervisor/update_candidate.py`, `tests/test_update_merge_plan.py`, `tests/test_update_stash_recovery.py`.

### The resolver and its merge

**Only the owner's `assisted` choice permits a resolver.** Check before stopping work and again after stashing. If Git and the official carrier spans (chapter 14) settle every conflict, apply directly. Otherwise compare histories at preflight and at resolver start, saving the latter for resume. Patch or unique title and author time matches are leads. Check new files and whole files against the target for stale code outside markers.

**Load the code while the files are clean.** The server and the resolver's workers run from the very files that will receive conflict markers, so the server imports its code before the merge is staged, and so do the workers if Git finds the files still clean. A process started on a half-merged tree may mix two versions (issue #2988).

**Review the resolution against the staged merge** because the official side has shipped. Whatever `paths` names, `commit_reviewed` binds the full tree and both parents.

**Test before review and again on commit** regardless of `skip_tests` or `OUROBOROS_PRE_PUSH_TESTS`. Regressions stop the commit or roll it back. In Cyber Pro the author decides (chapter 14, “The tiered commit and CI gates”). A clean merge gets only a load check.

**The resolver owes three things:** the merge commit, its tests and the load check. `request_restart` then lands the update. If it is stopped or ends before the load check begins, the update is rolled back, because an open merge blocks every other commit; the attempt is kept on a branch `failed-update-*` if Git can write it. This never resets a HEAD that has moved on without the merge. Pause keeps the work instead.

Code: `supervisor/update_merge_policy.py`, `supervisor/update_merge_plan.py`, `supervisor/update_carriers.py`; `tests/test_update_merge_policy.py`, `tests/test_update_duplicate_detection.py`, `tests/test_update_merge_assisted.py`.

### After a crash

**Unknown is not absent.** If boot cannot read HEAD, the branch, the merge marker, the status, the conflicts, or whether the resolver was stopped or paused, it holds: it rolls nothing back, stages nothing and spends no attempt. An interrupted Replace is as a rule still rolled back. A resolver the owner has paused stays paused (ARCHITECTURE §2 "An update that is still open at boot"). `rollback_handoff` only permits verification of an already restored checkout. A pre-link observation is diagnostic: never bind an older Update to the first profile that happens to open the checkout.

**Before you destroy, prove that Git acts on this very checkout, and save what is there.** Ask `boot_checkout_refusal` before a rollback or a clean-up, and take a fresh rescue copy before a rollback or a new staging, because the first copy is older than the resolver's edits. If the copy fails, go on and log it, because broken code must stay removable (BIBLE P9).

Code: `supervisor/git_ops_updates.py`; `tests/test_git_bootstrap_receipt.py`.

### Reads, Restore and what the owner is told

**Looking must not block or download.** Read Git with `git_observation.host_git_env`, which takes no optional lock. Reads for status and recovery also run under `local_git_objects`, which downloads nothing. When Git refuses, keep its stderr, and say "not applied", not "rolled back", if no file was changed.

**Restore** stops work as an update does, but promises none of it a return, and first withdraws the promises of an earlier restart. It keeps the old HEAD on a branch and pushes nothing. It may bring back an older `BIBLE.md`, and no code records yet, as BIBLE P9 asks, whether that text was ever reviewed. The action Save recovery point and the tool `promote_to_stable` move only the local `ouroboros-stable`; the tool may push it to the owner's own copy, never to the official feed of the same name.

**An older engine is a warning, never a refusal.** An engine cannot open data that a newer one has used, but going back stays the owner's choice. If the check itself fails, `vcs_rollback` says nothing, so its silence proves nothing. Measurements from before and after an update never go to a chat.

Code: `engine_pin_policy.py`, `update_impact.py`, `tools/git_rollback.py`; `tests/test_update_effects.py`, `tests/test_update_generation_facts.py`.

### Native hosts

A native host such as Android adds no updater of its own. Its launcher runs the host's hook, which installs or verifies the app that belongs to this source, and starts the core even if that fails; boot rolls an update back if the installed app does not match.
