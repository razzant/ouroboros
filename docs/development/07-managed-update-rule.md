# Managed Update Rule

Read this before you change how an official version is applied, how an earlier one is restored, or how boot recovers from either.

Three actions change the files the running server is made of, while work may be going on. **Update** merges the official version into the local work branch, **Replace** puts it in that branch's place, and **Restore** goes back to an earlier commit. Only the owner starts the first two; the mind may ask for a Restore with `vcs_rollback`. A task without a body candidate can move that checkout with a Git tool too, for example `vcs_pull_ff`; that is no update and takes none of the steps below. The local branch and the official feed stay apart (`ouroboros/update_channels.py`; ARCHITECTURE §8). When Git cannot merge the two by itself, one task, **the resolver**, settles the conflicts and commits the merge. The code is `ouroboros/gateway/control.py` and, in `supervisor/`, `update_merge.py`, `update_merge_plan.py`, `update_candidate.py` and `update_recovery.py`; CLIENT_CONTRACT §15 says what clients are told.

### Before anything changes

**Write the transaction first,** so that a crash in the middle does not leave the next process guessing. `write_update_tx` (`supervisor/update_merge.py`) saves the starting commit and the target before Update or Replace touches the files or local work, and the resolver's identity before the merge is staged. While the transaction exists, the next server process admits no other writer until boot has finished the update or undone it. Restore keeps no such record: it saves HEAD and local work and then moves the files in one step. If the target is too old to read today's stores, Restore and Replace only note the switch (`state/switch_intent.json`), and the files move at the next Restart, after the data is exported.

**Show the evidence, but let none of it veto.** The confirmation shows Main's description, written with `record_update_description`, and the recorded checks and reviews, all for one exact pair of commits (`ouroboros/update_qualification.py`, `tests/test_update_qualification.py`). No missing check and no FAIL refuses anything, because the owner decides. The request to apply names the same pair and is refused if either commit has moved, before any work is stopped and once more afterwards.

**Ask what can refuse before you stop anybody's work,** or the owner loses work for nothing. Update, Replace and Restore first look for a lock on the Git index this checkout really uses, and refuse if it is held or cannot be checked. An update with a conflict also needs the saved queue restored and a live loop that assigns tasks, or its resolver would never start. With uncommitted edits the conflict may vanish once they are stashed, so this question then waits for the stop and the stash. What such an update may cost is always asked that late: an unreadable budget refuses it, and so does a reached global limit if the resolver or a reviewer may cost money. A refusal gives back the edits and the work.

### Stopping work and giving it back

**Keep the order** of `_stop_repo_writers`, which all three share. Close the writer gate, so that no new task or turn is admitted. Let the turns that run inside the server process, such as a live call, finish. Then ask the server's own maintenance to end its children; it starts no others while this server's gate is closed. Each of these two waits lasts at most one `REPO_WRITER_DRAIN_SEC`, and whatever has not ended by then declines the request before any worker is touched. After that note which work is to come back, stop the workers, then the services, and look in the process records for writers still alive. Last, Update and Replace plan the change again, because the gate does not stop a person who edits files on the host.

**When the gate opens again:**

- at once after such a decline, which needs no Restart;
- after a healthy restart;
- when an update that was refused before its first change, or rolled back, has closed its transaction;
- when this attempt has ended all its workers but not a service, because a living service forbids changing the files, not running tasks. The same process then gives the saved tasks back (`tests/test_update_abort_retention.py`).

Nothing is given back over a Panic. ARCHITECTURE §9 "The update door" lists what else keeps the gate closed, and when a refused stop asks for a Restart (`tests/test_update_apply_routing.py`).

Boot starts the first pool of workers once it has restored the saved queue. So a failed update restarts the pool only if boot had already started it, even before the supervisor's first tick (`BOOT_POOL_STARTED`).

**One lock keeps two changes of the files apart.** Update and Replace share `acquire_update_lock` with Restore, the factory Reset, both ways to save a recovery point, the Restart inside the app and Evolution's cleanup. They also refuse while a transaction is open, because it outlives the request that began it; only the Restart that lands the change may pass. Evolution's cleanup also respects the closed gate (`supervisor/evolution_cleanup.py`).

**While files may change, no turn starts.** Written words and late answers to a question wait in the saved queue (ARCHITECTURE §5 "Bridge intake", §9 "The update door"); a live call cannot wait and is refused. While the resolver works, in the phases `assisted_resolution` and `committing_assisted`, nobody else moves the files, so conversations go on and Main can steer it with `tell_task` (`worker_chat_lane.conversation_admitted_during_update`). Talking gives no right to write: other tasks are refused every code tool, except in Cyber Pro, where the call runs and is recorded. Even there only the resolver can commit with `commit_reviewed`, because the owner's Update is still open and another commit would take in its half-resolved merge (`tests/test_update_owner_conversation.py`). One gap: the guard goes by the tool and not by its target, so it also refuses `vcs_read` and an edit in another repository.

### Local work

**Uncommitted work never enters the merge,** or edits that nobody reviewed would become part of its history. Update saves a raw copy, stashes the work, merges without it and puts it back as uncommitted changes after a healthy start, a refusal or a rollback. The host never drops that stash, not even after success, and the branch `rescue-local-*` keeps Git from collecting it until the owner removes it. Replace and Restore put nothing back; such work stays in a rescue copy. What Git ignores is in no copy, so a move that could overwrite it or bring it under Git is refused, except in recovery from a failed update.

**Put the edits back once.** Save the intent before `git stash apply` and the outcome after it. Close the transaction only when it is logged that the edits are back or safe in the stash. A stash that cannot be verified keeps it open, and so does a failed write. After an interruption never apply or reset again, because the files may be back already and edited since. Boot only verifies the stash and tells the owner that the outcome is uncertain (`restore_stash_with_marker`, `tests/test_update_stash_recovery.py`).

**An older version must not touch an unfinished return.** The transaction has schema 2 instead of 1 while the edits are being put back, and in a rollback with stashed work from before the older code is checked out. A version that knows only schema 1 refuses it and resets nothing, or its recovery could erase the files just returned. `stash_restored` says that a return succeeded, never that one was meant. Only a boot settles an unfinished return, so start the desktop app, the container or service, or the server process again, not just the page. The Restart inside the app could reset the files first and is refused.

### The resolver and its merge

**Only a conflict that Git reports starts the resolver;** the name of a file never does (`supervisor/update_merge_policy.py`, `tests/test_update_merge_policy.py`). A conflict only in the version carriers, the places that hold the version number (chapter 14, "Release sync"), is settled without it, in favour of the official side (`supervisor/update_carriers.py`).

**Load the code while the files are clean.** The server and the resolver's workers run from the very files that will receive conflict markers, so a module first imported later fails or mixes two versions. The server therefore imports its own code before the merge is staged. Workers started for the resolver, by Update or by a boot that continues one, try the same before they report `worker_ready`, but only if Git confirms that the files are exactly the expected clean version; the report says what was skipped or failed. One gap: a process started on a half-merged tree can still mix the versions (issue #2988).

**The commit holds everything, the review reads the resolution.** The host stages the merge, and the resolver's `commit_reviewed` takes the whole tree, binary files included, whatever `paths` names. Reviewers compare the result with the merge as it was staged, before the resolver's first edit, because the official version is already released; if that could not be saved, the transaction must say why (`m0_missing_reason`), and they compare with HEAD and are told so. The commit is bound to the exact tree and to both parents, and a text file with both an opening and a closing conflict marker refuses it. A reviewer without tools sees a binary file as its Git mode, object and size; if these cannot be read, the file is named as left out, which alone blocks nothing. A resolution that keeps every local file changes nothing against HEAD, yet with both parents confirmed it is committed and reviewed like any other.

**A resolution is tested twice,** on the exact files before the review and again on the commit, whatever `skip_tests` or `OUROBOROS_PRE_PUSH_TESTS` says. It needs the tests chosen by what this installation has apart from the official version. A test that is red the same way on HEAD or in the official version is named and does not count. What the resolution itself broke stops the commit, or rolls the merge back if it is found afterwards; in Cyber Pro the author decides (chapter 14, "The tiered commit and CI gates"). A merge without a conflict gets no tests, only a check that the new code loads (`update_restart_smoke`).

**The resolver owes three things:** the merge commit, its tests and the load check. If it is stopped or ends before all three are done, the update is rolled back, because an open merge blocks every other commit. The attempt is kept on a branch `failed-update-*` if Git can write it. Pause keeps the work instead: the staged merge, or the exact commit with the checks it still owes (`postcommit_resume`). If HEAD has moved to a later commit, nothing is reset (`tests/test_update_merge_assisted.py`).

### After a crash

**Unknown is not absent.** If boot cannot read HEAD, the branch, the merge marker, the status, the conflicts, or whether the owner stopped or paused the resolver, it holds: it rolls nothing back, stages nothing and spends no attempt, and the resolver's choices stay in the index. The same goes for conflicts it cannot read while it sets `VERSION`, and for a resolver paused before its commit if the merge marker is missing (ARCHITECTURE §2 "Rescue and dependency sync").

**Boot waits until a task can really start** before it counts an attempt or changes the merge, and it uses the supervisor's pool (ARCHITECTURE §2 "An update that is still open at boot"). A resolver the owner has paused stays paused. The resolver is given work, or resumed, only if this run of the server has itself verified this very transaction.

**Before you destroy, prove that Git acts on this very checkout, and save what is there.** A rollback and the clean-up after a dead resolver ask `boot_checkout_refusal` before they write to Git or to the transaction, even if no file has to change. Before a rollback, and before boot stages the merge anew, take a fresh rescue copy, because the first one is older than the resolver's edits. If it fails, go on, because broken code must stay removable (BIBLE P9), and write the failure to `logs/supervisor.jsonl`.

**Reuse a start check only for the same thing.** Boot skips its reset and its import check if `state/git_bootstrap.json` names exactly this clean checkout and these dependencies. A checkout or a rollback deletes the record, and only a check that passes writes it again. Test both sides: an unchanged boot does neither, a change or an open transaction voids the record but orders no reset (`tests/test_git_bootstrap_receipt.py`).

### Git reads and honest outcomes

Read Git with the environment of `git_observation.host_git_env`. It takes no optional lock and refreshes no index, so that looking cannot block an update. Reads for the Updates page and for recovery also run under `local_git_objects`, so that showing a status downloads nothing. Commands that write keep their locks, and only they may repair a damaged index. When Git refuses, keep its stderr, and say "not applied" if no file was changed; "rolled back" would make the owner look for damage that never happened.

### Restore and the recovery point

Restore stops work as an update does, but promises none of it a return. It keeps the old HEAD on a branch and pushes nothing. An older version may bring an older `BIBLE.md` with it, and the constitution asks to record beforehand whether that text was ever reviewed (BIBLE P9); no code does this yet. It could also still honour a promise that an earlier restart made, so Restore withdraws those before it changes the files (ARCHITECTURE §9 "Restart and retention").

Save recovery point and `promote_to_stable` read the development commit once and move the local `ouroboros-stable` to it; the second may also push that same commit, but only to the owner's own copy. Neither moves the official QA feed, whose branch has the same name (`promote_branch_exact`; ARCHITECTURE §8).

### What the owner is told

**Before the move** the confirmation of Update and Replace names the change of the shared engine, Claudexor, and the work running on it, the installed Python and SQLite beside those of the target's bundle, and that engine data only moves forward. What could not be read is called unknown.

**An older engine is a warning, never a refusal.** Such an engine cannot open data that a newer one has used, but going back stays the owner's choice. `ouroboros/engine_pin_policy.py` holds the rule and its words for Update, Replace, Restore, `vcs_rollback` and Restart; the first four show the warning or say that the effect could not be checked (`ouroboros/update_impact.py`, `tests/test_update_effects.py`). Only when the check itself fails with an error does `vcs_rollback` say nothing (`_engine_impact` in `ouroboros/tools/git_rollback.py`), so its silence proves nothing. The warning asks three sources in turn which engine served the data: the engine itself, if it is serving and not just recovering; the record of the newest release that served; and this version's pin, which makes the warning conditional. What starts after a stop is up to the target's code: only a version that keeps copies of engines starts the newer one again.

**After the move** Accounts and the mind's own facts say where the engine stands, from `claudexor_served_runtime.engine_standing`. The preview of Restart Claudexor says it only when this version pins an older engine than the one that is serving, and an older release uses words of its own. Measurements from before and after an update go to the Updates page and to the mind, never to a chat (`tests/test_update_generation_facts.py`). The host itself writes to the owner when boot has rolled an update back or dealt with stashed work, and when Main cannot answer because its engine refuses newer data (`engine_floor_notice`).

### Native hosts

A native host such as Android adds no updater of its own. Its launcher runs the host's hook before the core starts, to install or verify the app that belongs to this source, and passes the result on; if that fails, the core starts all the same. Before boot calls an update finished, it has the hook only check the installed app (`--check`) and rolls back if that does not match (`external_host_restart_smoke`). A worker that verifies its own restart needs the launcher's result as well, even when the core's commit matches.
