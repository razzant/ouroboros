# Managed Update Rule

Read this before you change how an official version is applied, how an earlier one is restored, or how boot recovers from either.

Three actions change the files the running server is made of. **Update** merges the official version into the local work branch, **Replace** puts it in that branch's place, and **Restore** goes back to an earlier commit. Only the owner starts the first two; the mind may ask for a Restore with `vcs_rollback`. When Git cannot merge by itself, one task, **the resolver**, settles the conflicts and commits the merge. A Git tool that moves the checkout, such as `vcs_pull_ff`, is no update and takes none of the steps below. The mechanism is in ARCHITECTURE §9 "The update door".

Code: `gateway/control.py`, `update_channels.py` and, in `supervisor/`, `update_merge.py`, `update_merge_plan.py`, `update_candidate.py`, `update_recovery.py`.

### Before anything changes

**Write the transaction first,** or a crash leaves the next process guessing. `write_update_tx` saves the starting commit and the target before Update or Replace touches the files or local work, and the resolver's identity before the merge is staged. Restore keeps no such record: it saves HEAD and local work and moves the files in one step. A Restore or Replace to a version too old for today's stores waits for the next Restart, which first exports the data.

**Show the evidence, but let none of it veto.** No missing check and no FAIL refuses an update: the owner decides. The confirmation names one exact pair of commits, and the update is refused if either has moved. It also shows what changes for the shared engine (Claudexor), its data and the work running on it, or that this is unknown.

**Ask what can refuse before you stop anybody's work,** or the owner loses work for nothing. Check that the Git index is not locked and, for an update with a conflict but no uncommitted edits, that a resolver could start. The money for an update with a conflict is checked after the stop: an unreadable budget refuses it, and so does a reached global limit if the resolver or a reviewer may cost money. A refusal gives back the edits and the tasks, not the services.

Code: `supervisor/update_merge.py`, `update_qualification.py`; `tests/test_update_qualification.py`.

### Stopping work and giving it back

**Keep the order** of `_stop_repo_writers`, which all three share: close the writer gate, let turns inside the server process finish, let the server's maintenance end its children, note which work is to come back, stop the workers, then the services, and look for writers still alive. A turn or a child that does not end in time declines the request before any worker is touched. After a Panic nothing is given back.

**One lock keeps two changes of the files apart.** Update, Replace, Restore, the factory Reset, saving a recovery point, Restart and Evolution's cleanup take `acquire_update_lock`, and refuse while a transaction is open; only the Restart that lands the change may pass.

**While files may change, no turn starts.** Written words wait in the saved queue; a live call is refused. While the resolver works, conversations go on, and Main can steer it with `tell_task`. But other tasks are refused every code tool, except in Cyber Pro. Even there only the resolver can commit with `commit_reviewed`, because another would take in its half-resolved merge.

Code: `supervisor/evolution_cleanup.py`; `tests/test_update_abort_retention.py`, `tests/test_update_apply_routing.py`, `tests/test_update_owner_conversation.py`.

### Local work

**Uncommitted work never enters the merge,** or edits that nobody reviewed would become part of its history. Update stashes the work, merges without it and puts it back as uncommitted changes after a healthy start, a refusal or a rollback. The host never drops that stash, and its branch `rescue-local-*` stays until the owner removes it. Replace and Restore put nothing back; such work stays in a rescue copy. What Git ignores is in no copy, so a move that could overwrite it or bring it under Git is refused, except in recovery from a failed update.

**Put the edits back once.** Save the intent before `git stash apply` and the outcome after it, and close the transaction only when it is logged that the edits are back or safe in the stash. After an interruption never apply or reset again, because the files may be back and edited since: boot only verifies the stash and tells the owner that the outcome is uncertain.

**An older version must not touch an unfinished return,** or its recovery could erase the files just returned. So while the edits return the transaction has schema 2, which an older version refuses. A rollback with stashed work sets it before the older code is checked out.

Code: `supervisor/update_candidate.py`; `tests/test_update_stash_recovery.py`.

### The resolver and its merge

**Only a conflict that Git reports starts the resolver;** the name of a file never does. A conflict only in the version carriers (chapter 14, "Release sync") is settled without it, in favour of the official side.

**Load the code while the files are clean.** The server and the resolver's workers run from the very files that will receive conflict markers, so the server imports its code before the merge is staged, and so do the workers if Git finds the files still clean. A process started on a half-merged tree may mix two versions (issue #2988).

**The commit holds everything, the review reads the resolution.** The resolver's `commit_reviewed` takes the whole tree, whatever `paths` names. Reviewers compare the result with the merge as it was staged, because the official version is already released. The commit is bound to the exact tree and to both parents.

**A resolution is tested twice,** before the review and again on the commit, whatever `skip_tests` or `OUROBOROS_PRE_PUSH_TESTS` says. What the resolution broke stops the commit or rolls the merge back; in Cyber Pro the author decides (chapter 14, "The tiered commit and CI gates"). A merge without a conflict gets no tests, only a check that the new code loads.

**The resolver owes three things:** the merge commit, its tests and the load check. `request_restart` then lands the update. If it is stopped or ends before the load check begins, the update is rolled back, because an open merge blocks every other commit; the attempt is kept on a branch `failed-update-*` if Git can write it. This never resets a HEAD that has moved on without the merge. Pause keeps the work instead.

Code: `supervisor/update_merge_policy.py`, `supervisor/update_carriers.py`; `tests/test_update_merge_policy.py`, `tests/test_update_merge_assisted.py`.

### After a crash

**Unknown is not absent.** If boot cannot read HEAD, the branch, the merge marker, the status, the conflicts, or whether the resolver was stopped or paused, it holds: it rolls nothing back, stages nothing and spends no attempt. An interrupted Replace is as a rule still rolled back. A resolver the owner has paused stays paused (ARCHITECTURE §2 "An update that is still open at boot").

**Before you destroy, prove that Git acts on this very checkout, and save what is there.** Ask `boot_checkout_refusal` before a rollback or a clean-up, and take a fresh rescue copy before a rollback or a new staging, because the first copy is older than the resolver's edits. If the copy fails, go on and log it, because broken code must stay removable (BIBLE P9).

Code: `supervisor/git_ops_updates.py`; `tests/test_git_bootstrap_receipt.py`.

### Reads, Restore and what the owner is told

**Looking must not block or download.** Read Git with `git_observation.host_git_env`, which takes no optional lock. Reads for status and recovery also run under `local_git_objects`, which downloads nothing. When Git refuses, keep its stderr, and say "not applied", not "rolled back", if no file was changed.

**Restore** stops work as an update does, but promises none of it a return, and first withdraws the promises of an earlier restart. It keeps the old HEAD on a branch and pushes nothing. It may bring back an older `BIBLE.md`, and no code records yet, as BIBLE P9 asks, whether that text was ever reviewed. The action Save recovery point and the tool `promote_to_stable` move only the local `ouroboros-stable`; the tool may push it to the owner's own copy, never to the official feed of the same name.

**An older engine is a warning, never a refusal.** An engine cannot open data that a newer one has used, but going back stays the owner's choice. If the check itself fails, `vcs_rollback` says nothing, so its silence proves nothing. Measurements from before and after an update never go to a chat.

Code: `engine_pin_policy.py`, `update_impact.py`, `tools/git_rollback.py`; `tests/test_update_effects.py`, `tests/test_update_generation_facts.py`.

### Native hosts

A native host such as Android adds no updater of its own. Its launcher runs the host's hook, which installs or verifies the app that belongs to this source, and starts the core even if that fails; boot rolls an update back if the installed app does not match.
