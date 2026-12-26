# Mutation Attribution Rule: edits a commit takes

Read before changing how `commit_reviewed` selects and stages files, how tasks distinguish their edits from others’ or how the host attributes a stale early look.

Several writers can share a checkout. The host attributes paths clean at task start (the **baseline**) and changed since. It reserves nothing: another writer’s later edits look like yours, so check the list. See `ouroboros/mutation_attribution.py`, `ouroboros/tools/git.py` and ARCHITECTURE §6.4 "Git and commit review".

### The baseline and what it decides

**The evidence belongs to the result.** `capture_root_baseline` records the commit (or empty tree), changed paths and fingerprints at root start, also for helpers. The terminal snapshot adds changes since. Leave unclear authorship to review; add no ledger, reservation service or guesses from command text.

**No look waits for one file.** For cloud files, stalled disks and hanging filters, `ouroboros/tree_reading.py` bounds probes of files Git might open (changed dates or as new as the index). One `git status` covers the rest. Retry if HEAD or index moves: concurrent staging can hide edits. Attribution records silent files and changes in doubt for unread rules as **unread**, including timeouts reading large results in full. Name them, block commits and credit nobody for this task. A failed listing or Git launch with `.git` present leaves `unlisted`: no attribution, commit or later replacement baseline. Project reads get `OBSERVE_SEC`, body reads longer because commits depend on them. Above 4,096 changes record the count: no usable start (`baseline_dirty_overflow`) or handoff (`terminal_changes_overflow`; `tests/test_unread_files.py`).

**Attribution never decides task success.** Report changed prior edits, missing or stale baselines, unread files and failed scans (`tests/test_mutation_attribution.py`).

**Read where you write.** Results can use the shared folder even for tasks with their own. Prefer `budget_drive_root`, then the task folder, in `ouroboros/agent.py`, `agent_task_pipeline.py`, `result_material.py` and `tools/git.py`. A wrong folder looks empty.

### Which files a commit takes

**Without `paths`** a call that starts a review takes the attributed paths and those adopted from a predecessor (see below). A continuation, the call that lands a change after its review, takes the reviewed paths instead, and any staged version that the review replaced and gave back, as far as they still differ from HEAD.

**With `paths`** you choose among the attributed and adopted paths only. In a continuation this can add a path nobody reviewed; the host names the difference and asks no reviewer again (`ouroboros/tools/review_collection.py`). A foreign change, one known to be older than the task, is refused even by name. Names are literal, without patterns, and an empty list is an error, never everything. Only in a body candidate may you also name paths whose attribution is uncertain (see below).

**Unclear evidence stops the whole call** with `GIT_ATTRIBUTION_BLOCKED`, and nothing is staged, even if `paths` names only other files. That happens if, say, Git or a possibly changed file cannot be read, a new commit has touched files changed now, or a file already changed at the start has changed again. A commit on top that touches none of the changed files does no harm: the baseline moves on to it (`try_reanchor_stale_baseline`), as it does to the task's own commit, and what is left uncommitted stays the task's.

**Without a baseline of this repository** nothing is attributed. That is so in a conversation, which gets one only for its own project folder, in a call outside any task, and when nothing was recorded at the start. `unlisted` is a record, and an unreadable task record may hold one (`attribution_task_id`), so both stop the call. Without `paths` a call without a baseline takes everything already staged and every other changed file, except compiled ones such as `.so` and `.whl`. In the server's own checkout that can be others' work, so name the files.

**Nothing else may be staged.** The review and the commit take the whole index. If that already stages a path outside the selection, the call stops with `GIT_INDEX_OUTSIDE_SELECTION_BLOCKED` (`git_review_cycle.py`) and stages nothing, because it may neither commit that path nor undo others' staging. By then it may have switched to the development branch or moved that branch to a detached HEAD. Only two kinds of path pass anyway: the other files that show the version when you select `VERSION`, unless their changes are foreign or uncertain, and more of this task's own changes when the call collects an open review.

**In `commit_reviewed` only the task that resolves an official update stages the whole tree** with `git add -A`, whatever `paths` says (chapter 07), and the rules about the index do not apply to it. The release sync, which copies the number from `VERSION` to the version carriers in other files (chapter 14, "Release sync"), stages by name just the files it rewrites. Elsewhere `stage_adaptations` stages everything on a branch `integrate/pr-*`, and SWE-bench Pro's `capture_patch.sh` in the benchmark's own folder. The host takes a whole tree in two more places, neither a task's change: the first commit of a source archive at boot (`supervisor/git_ops_updates.py`) and the snapshots that `supervisor/update_candidate.py` builds in a private index. Give no other commit of Ouroboros's code this right.

`tests/test_commit_index.py` holds the rules of this section and the next two.

### What the index already holds

**Keep what is there.** Somebody may have staged one version of a file on purpose and gone on editing. So `_stage_own` in `ouroboros/tools/git_plumbing.py` leaves alone a staged version and a file marked `skip-worktree` or `assume-unchanged`. A file only announced with `git add -N` stays as it is too, and therefore out of the commit. An unresolved conflict stops the call. The neighbours of a kept entry count as well, because Git replaces a file by a folder of the same name, and the other way round. If the release sync or `stage_working_files` would displace it like that, the call refuses before it writes anything. Any other path that would do so is left out.

**Four kinds of entry give way:**

- a staged deletion, if the file exists again and is selected
- the version text that the release sync rewrites
- what you hand over with `stage_working_files=true`
- what this task staged for a review that is still open, unless somebody has changed the entry since, or that flag had put it over an earlier staged version

**While a review is open, its staging stays,** and a call that joins it with exactly the same staged files stages nothing. Open means that the attempt runs or waits for a late answer (`late_wait`).

**A call that ends without a commit and leaves no review open cleans up.** It gives back each entry it has changed that still holds what the call left there. It gives nothing back once HEAD has moved, nor where somebody has since staged an entry above or below that name. Comparing and writing are separate Git commands, so a change in between can be lost.

**The staging of a review is given back once,** by the call that collects the finished review while the reviewed files are still staged. That call marks the attempt (`staging_handback_consumed`) before it touches Git, so that no later call can repeat the undo over somebody's newer choice, even if the file that records the staging could not be deleted.

For the staging of a helper's patch see ARCHITECTURE §6.3 "Snapshots, capture and disposition".

### When a working file differs from its staged version

Reviewers and commit read the index, the tests the working files. So if a staged file has been edited since, you have to say which version counts. Two differences are ignored: version text that the release sync will write anyway, and files marked `skip-worktree` or `assume-unchanged`, which Git does not compare.

- **Without the flag `stage_working_files=true` a new review or a continuation stops** at $0, before anything is synced or staged. `GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED` names these files, and for information the other selected changes that are not staged. A request already under review is collected instead.
- **To collect the review,** call `commit_reviewed(review_reference=…)` without `author_disposition`, `stage_working_files` or `continue_seats`, which lets a stopped reviewer go on (ARCHITECTURE §6.10 "Reading, leaving and resuming a review"). This starts no new round, commits nothing, names the files that differ and may give the index back as above. A saved verdict costs $0 to read, but a request that never left, or the first time the Light model puts an answer into the required form, can cost.
- **To keep the staged version,** save the newer edits elsewhere, make the file equal to its staged version and repeat the call without the flag. Bring the edits back after the commit.
- **To take the working version,** repeat the call with `stage_working_files=true`. It stages these files by the ordinary rules of selection: a deletion as a deletion, a submodule by its new commit. If you continue without `paths` and a reviewed file has become a folder, its deletion is staged and nothing that the folder holds. While the review is open, a later call without the flag treats the versions that the flag has put over somebody's staging (`over_staged`) as staged by hand. The operator lane of `scripts/run_external_review.py`, which only reviews (`review_only`), has no flag, so stage the files by hand there.
- **To commit the working version after the review,** pass `review_reference`, `author_disposition` and the flag again. The flag takes the files as they are at that moment, so the earlier review does not cover what has changed since. Without `paths` the call still selects all reviewed files.
- **To recover a staged version that was replaced,** use its Git ref. Before its first write to the index, that of the release sync included, the call saves each version it may replace under such a ref (`kept_staging.py`; PERSISTENCE, `carried_staging`). A call outside any task saves none. A confirmed commit makes these versions obsolete. If the index could not be given back, or it is unknown whether the commit was made, the warning names the ref, and nothing puts the version back by itself.

### Version carriers and submodules

**Version carriers.** The release sync runs when `VERSION` is selected or changed. The call refuses first if `VERSION` or a file that the sync rewrites would bring in foreign changes, or uncertain ones you did not name. Where the index keeps a staged version of such a file, only the version text in it changes. In a continuation without the flag the number is that of the staged `VERSION`, so a newer one only in the working file stays out.

**Submodules** count by their commit. Attribution, staging and review include one whose commit has moved, even if Git is configured to ignore it, but never uncommitted changes inside it.

### Work taken over from another task

**A task that continues another one in the same checkout may adopt the changes that one left uncommitted,** which would otherwise count as foreign. `_predecessor_git_changes` wants proof. The host must have verified the link between the two tasks, and the earlier one's final state must be recorded for the same repository without gaps other than unread files. A path is adopted if its content and mode are exactly those of then, and HEAD holds the same version of it. An equal size alone proves nothing, and no more is recorded of a file over 32 MiB or of an unread one. The baseline still lists the adopted files as older changes, and only the attribution passes on: no approval by a reviewer, no fresh start of the task and no fresh budget (`tests/test_predecessor_mutation_handoff.py`).

**A body candidate** is the private copy in which a task changes Ouroboros's own code (`ouroboros/body_candidate.py`). Its baseline is the state recorded when the copy was prepared, else the one its previous owner had established, else its clean creation. Today's files would be a wrong start, because a task that continues there would find its own work called foreign. They are recorded only if none of the three can be proved, and every change such a late look finds is **uncertain**: a commit without `paths` leaves it out. A late record that is replaced by a better one stays in the history.

By naming the paths you may take uncertain changes into the review, and also go on if a new commit has touched the changed files or if the copy is missing from the task's baseline. The baseline stays where it was. The reviewers are told of the gap in their brief and you in the outcome, and it stays in the history of the baseline (`selection_disclosure`, `tests/test_candidate_attribution_continuity.py`). No other gap can be passed like this.

### Who made an early look stale

An early look (chapter 05) judged the files as they were, so the first edit afterwards makes it stale for every task on that checkout. `invalidate_advisory_after_mutation(mutating_task_id=…)` in `ouroboros/review_state.py` records this editor, and no later one, on the checkout's own marker, or on one for all checkouts if the edit cannot be tied to exactly one. An editor without an id stays unknown. While the look itself cannot be read, later edits are recorded too, until it can tell which came first. A missing marker does not prove that the look is fresh: a shell command leaves none if it only edits files that were changed already.
