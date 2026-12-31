# Mutation Attribution Rule: edits a commit takes

Read before changing how `commit_reviewed` selects and stages files, how tasks distinguish their edits from others’ or how the host attributes a stale early look.

Several writers can share a checkout. The host attributes to a task the paths that were clean at its start (the **baseline**) and have changed since. It reserves nothing, so another writer's later edits look like yours: check the list (ARCHITECTURE §6.4 "Git and commit review").

### The baseline and what it decides

**Evidence is part of the task's result.** `capture_root_baseline` records the state at the start of a root, and the final record adds the changes since. Leave unclear authorship to review; add no ledger, reservation service or guesses from commands.

**No scan may hang on one file.** `ouroboros/tree_reading.py` limits each read. A file that does not answer is **unread**: name it, credit nobody with it and block the commit. If the listing itself fails, nothing is attributed or committed. With over 4,096 changes a baseline is unusable and a final record passes nothing on (`tests/test_unread_files.py`).

**Attribution never decides whether a task succeeded.** Report its gaps (`tests/test_mutation_attribution.py`).

**Read a task's record where it was written:** in `budget_drive_root` if set, else in the task's folder, because a wrong folder looks empty.

Code: `mutation_attribution.py`, `agent.py`, `agent_task_pipeline.py`, `result_material.py`, `tools/git.py`.

### Which files a commit takes

**Without `paths`** a call that starts a review takes the attributed paths and those adopted from a predecessor. A continuation, the call that lands a change after its review, takes the reviewed paths and those whose staged version the review replaced, where they still differ from HEAD.

**With `paths`** you choose among the attributed and adopted paths only, except in a body candidate (see below). In a continuation this can add a path nobody reviewed; the host names it but asks no reviewer. A foreign change, one known to be older than the task, is refused even by name.

**Unclear evidence stops the whole call** with `GIT_ATTRIBUTION_BLOCKED`, and nothing is staged, even if `paths` names only other files. An unreadable record of the start stops it too (`TOOL_ERROR`) and never counts as missing.

**Without a baseline nothing is attributed,** as in a conversation outside its project folder or a call outside any task. Without `paths` such a call takes every staged or changed file except unstaged ones of the `_BINARY_EXTENSIONS`. In the server's own checkout that can be others' work, so name the files.

**Nothing else may be staged,** because the review and the commit take the whole index. If it holds a path outside the selection, the call stops with `GIT_INDEX_OUTSIDE_SELECTION_BLOCKED`. Only two kinds of path may pass: files that show the version, when you select `VERSION` and their changes are neither foreign nor uncertain, and this task's other changes, uncertain ones too, when the call collects an unchanged open review.

**In `commit_reviewed` only the task that resolves an official update stages the whole tree,** whatever `paths` says (chapter 07). Give no other commit of Ouroboros's code this right.

**When `VERSION` is selected or changed,** the release sync copies the number into other files and stages just those. The call refuses first if `VERSION` or one of them would bring in foreign changes, or uncertain ones you did not name. **A submodule** counts by its commit, never by uncommitted changes inside it.

Code: `tools/review_collection.py`, `tools/git_review_cycle.py`, `supervisor/git_ops_updates.py`, `supervisor/update_candidate.py`, `capture_patch.sh` (whole trees elsewhere); `tests/test_commit_index.py` (also for the next two sections).

### What the index already holds

**Keep what is there.** Somebody may have staged it on purpose. So the host leaves alone a staged version and a file marked `skip-worktree` or `assume-unchanged` or announced with `git add -N`, and lets no file or folder of the same name displace them. Four kinds of entry give way: a staged deletion of a selected file that exists again, the version text that the release sync rewrites, what you hand over with `stage_working_files=true`, and what this task staged for a review still open, unless somebody has changed it since or that flag had put it in place of an earlier staged version.

**A call that ends without a commit and leaves no review open gives back the entries it changed,** if HEAD has not moved, they still hold what it left there and nothing newer is staged in a path above or below them. The staging of a review is given back once, by the task's own call that collects the finished review while its files are still staged.

Code: `tools/git_plumbing.py`.

### When a working file differs from its staged version

Reviewers and the commit read the index, an early look and the tests the working files. If Git shows that a staged file has been edited since, in more than its version text, you say which version counts:

- **Without the flag `stage_working_files=true` a new review or a continuation stops** at $0 before anything is staged (`GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED`).
- **To collect a review,** call `commit_reviewed(review_reference=…)` without `author_disposition`, the flag or `continue_seats`. This starts no new round and commits nothing. A saved verdict costs $0, but an unsent request, or an answer that the Light model still has to put into form, can cost.
- **To keep the staged version,** save the newer edits elsewhere, set the file back to its staged version and repeat the call.
- **To take the working version,** repeat the call with the flag, also after a review, which covers nothing that changed since.
- **To recover a staged version that was replaced,** use the Git ref that the warning names. A call outside any task saves none, and a confirmed commit retires only the refs of what it supersedes.

Code: `tools/kept_staging.py`, `scripts/run_external_review.py` (has no such flag).

### Work taken over from another task

**A task that continues another one in the same checkout may adopt what that one left uncommitted.** The host must have verified the link between the two, and a path must be unchanged since in content and mode, over the same version in HEAD. Only the attribution passes on: no approval by a reviewer and no fresh budget (`tests/test_predecessor_mutation_handoff.py`).

**A body candidate** is the private copy in which a task changes Ouroboros's own code (`ouroboros/body_candidate.py`). Its baseline is the state recorded when the copy was prepared, or else another proven earlier one. Today's files serve only if no such state is proven, because they may already hold the edits of the task that goes on there. Changes found by such a late look are **uncertain**, and a new review without `paths` leaves them out. Only in a candidate may you pass three gaps by naming the paths: uncertain changes, a new commit that touched files changed now, and a task baseline that lacks the copy. The reviewers are told (`tests/test_candidate_attribution_continuity.py`).

### Who made an early look stale

An early look (chapter 05) judged the files as they were, so the next edit makes it stale for every task on that checkout. `invalidate_advisory_after_mutation` in `ouroboros/review_state.py` records the task of that edit, if known. A missing record does not prove the look fresh, because a shell command that only edits already changed files leaves none.
