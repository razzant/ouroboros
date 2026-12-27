# 6.4 Agent Core — Self-Modification & Review Stack

In a checkout, outside Light I change a copy (`prepare_self_change`), review and commit it (`commit_reviewed`) past Git and preflight, then adopt it at Restart. Cyber Pro allows live edits (`in_place`); a package belongs to its installer. `review_change` judges changes or results; `/review` reads the system without a verdict. `skill_review` judges a skill, `plan_task` a plan.

### Own-body candidates

**I change my body in a copy,** so that no unfinished edit reaches the live process. The copy, a **candidate**, is a Git worktree with its own branch, made from the `HEAD` commit of the running checkout, the folder my live process imports from. Uncommitted changes are not copied. The candidate belongs to the root of a work, which finds it again after a Resume.

I ask for one with `prepare_self_change`. The host makes one by itself when I write a file of my body, bring a pull request into it or start a helper on a copy of it, but not for a command, whose text does not show what it will write. So I prepare one before I run something that changes or tries out my code.

**Who works without one** (access modes: §6.1 "Safety and runtime mode"):

- In Light I may not change my body, nor may a wake below the level Full or anything it starts (§6.13).
- The task that settles the conflicts of an official update, a **managed update**, works in the running checkout, also in Light. A helper works in the folder its parent chose.
- In Cyber Pro I may choose `in_place=true` before the work has a candidate, and then edit the running files.
- A Python package (§1) refuses a candidate and an edit in place, even in Cyber Pro. If an organisation manages this installation, adoption and edits of the running checkout by my file and Git tools are refused too, but no shell command is stopped.
- A body that Git confirms to be no repository is edited in place. If Git cannot answer, the edit is refused.

If the task has a folder of its own, that folder stays the default, so I name the candidate in every call that means it (`root="system_repo"`, `cwd=`). There a write to the full path of a running file is refused, or in Cyber Pro changes that file; in a task without a folder of its own that path leads to the candidate.

**Code of a candidate runs apart from my data.** A command or service that runs there, or in a helper's copy of my body, gets its own home, data folder and settings, and no variable named like a credential. This is no wall: that code can still reach my human's SSH agent and any folder it looks for itself.

**The host names the manuals and leaves the reading to me.** When I open a source file of my body with `read_file`, a line names the manual that owns it, if any. The first step into a change brings §10.2 "Closed roads", so that I meet the reason against a design before I propose it again.

**Another work's candidate.** A Continue takes over the candidate of the task it continues once it prepares one. Any other work names one with `prepare_self_change(resume=…)` before its first write. The earlier owner and its processes must have ended. The host does not guess from a name or a room, or one work could commit another's unfinished edits.

**When it is removed.** A finished candidate goes some time after its last use (`OUROBOROS_GC_RETENTION_DAYS`), unless something holds it, such as my human's Keep. Work that exists only there, uncommitted files included, is first saved in Git under `refs/ouroboros/candidates/<id>`. Files that Git ignores are deleted and at most listed, unless a Git repository among them keeps the copy.

Code: `body_candidate.py`, `test_environment.py`, `domains.toml` (which manual owns a file).

### Git and commit review

**A change of my body becomes a commit in two calls** of `commit_reviewed`. The first stages the change, runs the free checks and the tests, sends it to a panel of reviewers and returns their answers. The second, with the returned `review_reference` and my decision (`author_disposition`), commits. There are two so that my decision cannot be written before the review. The reviewers advise and my decision commits, in every access mode also over a FAIL or a missing verdict.

The second call repeats the free checks and, as a rule, the tests, but asks no reviewer. It commits the reviewed files as they are now and says what has changed. A version I staged myself is committed as staged; if the file on disk differs from it, both calls stop unless I pass `stage_working_files=true`. If I have added a file since, I name every file of the commit. If an answer has come in that I was not shown, it commits nothing until I have read it. While a counted reviewer is still at work, I may decide only when another has answered or failed. Cyber Pro lifts both conditions and records the gap.

**Which files go in.** At the start of a root the host records which files were already changed, and `commit_reviewed` leaves those out. It stages what has changed since as the work of this task or the one it continues, whoever edited it. If it cannot tell such a change from an earlier one, it leaves the file out or stops before the review (`GIT_ATTRIBUTION_BLOCKED`). Only in a candidate can I then name the paths myself, if a new commit touched such a file or its origin is uncertain; files known to be another's stay out. A managed update takes the whole tree, and so does a task without such a record when I name no paths. A conversation has no such record, so when I edit the running files there, I name the paths.

**The new commit is compared with what its call had checked:** the tree, its parents, the version and the release tag. One that differs is neither pushed nor counted a success (`REVIEW_BINDING_FAILED`). A release tag is never moved. The host takes its own staging back by path: a plain `git reset` would end a merge under way.

**A commit in a candidate** is not pushed: I adopt it or publish it myself.

**A Pause** stops each step that has not begun: the commit, the tag, the tests after it, the push. A commit already handed to Git completes. After Resume I do the remaining steps without committing again; for a managed update another `commit_reviewed` does them.

Code: `tools/git.py`, `tools/git_review_cycle.py`, `mutation_attribution.py` (whose change it is), `tools/kept_staging.py`, `tools/git_managed_postcommit.py`. Rules: DEVELOPMENT "Review & Commit Protocol".

### Commit preflight

Three things carry this name: the free checks, the test run ("Hermetic preflight proof") and an early look by one reviewer, which costs money. Outside Cyber Pro a failed free check or a failed test run stops the commit; in Cyber Pro it is a warning, though a failed check of version or syntax skips the tests before the commit. What the early look finds stops nothing.

**The free checks** look at the version and the syntax of Python files. A new module under `ouroboros/` or `supervisor/` must have its row in `domains.toml` and, unless it is an `__init__.py`, a docstring, because the live map of my body is built from both. An ordinary commit on the running checkout must be a numbered release, while a candidate may leave `VERSION` alone.

**The tests** run in both calls, in the first before the reviewers, and once more after the commit, unless I pass `skip_tests` or `OUROBOROS_PRE_PUSH_TESTS` turns them off; a run that passed on the same files is as a rule not repeated. A managed update is tested all the same, as is a commit of Evolution, my work on myself (§6.13), after it lands. If tests fail after an ordinary commit, it stays with a warning (`TESTS_FAILED`), and the host may still push it from the running checkout. A commit of Evolution is pushed only once a full run has qualified it. The host tries to undo a managed update if its smoke check, an import of the new core, fails or, outside Cyber Pro, its tests do.

**The diff pulse** tells me and, as a rule, the reviewers how large the change is, which manuals own the touched files and how much prose was taken out. It stops nothing.

**An early look** by one enabled agent is optional (`commit_reviewed(preflight_reviewer="<row>")` or `preflight_review(reviewer=…)`). It shares the code allowance, never the panel's vote. Only the standalone look may spend the panel's last needed round. `review_status` reports later file changes or an unknown state.

Code: `tools/commit_gate.py`, `tools/preflight_review.py`, `review.py` (the pulse), `reference_books.py`.

### Hermetic preflight proof

The host tests a commit in a throwaway copy, with a temporary data folder and without variables named like credentials. It takes only its own copy off Git's list of worktrees, never by `git worktree prune`, which could drop others. Only this run proves that the tests passed, and only for the exact commit, files and index it names. A run of mine with `scripts/safe_test.py` is an observation for the reviewers, because I chose its tests; of any other I tell them. `not_run` says that no proof exists, not that nothing was run.

An adoption and a push by Evolution can reuse the proof of exactly their commit. Its receipt in `state/preflight_receipts/` survives a restart but could be forged.

Code: `preflight_runner.py`, `test_selection.py`, `preflight_inventory.py`, `preflight_lanes.py`, `preflight_whose.py` (who broke a test), `preflight_qualification.py`, `scripts/safe_test.py`. Rules: DEVELOPMENT "The tiered commit and CI gates".

### Commit review evidence

All reviewers of a commit get one record of the browser and vision calls in this run of the task and of my replies to them, with secrets masked in the arguments and replies but not in the results; a reviewer without tools gets an excerpt if there is room. With `frames_manifest` I show pictures of my work and name those I could not take. The reviewers of a change also get the plan of its work, those without tools only if there is room.

Code: `review_evidence.py`, `review_frames.py`, `tools/plan_delivery.py`.

### Structural gates

The limits on the size of my modules are in DEVELOPMENT "Module Size & Complexity". `size_ratchet_manifest.py` is the generated list of exceptions and must match the files. The official size check blocks a release; elsewhere it only reports or warns.

Code: `review.py` (the scan of sizes), `size_ratchet_manifest.py`, `context_first_hour.py` (dated facts in my context), `tests/test_generated_inventories.py`.

### Adopting a candidate

**A commit in a candidate does not run until I adopt it** with `request_restart(adopt_commit=<sha>)`; the restart of an Evolution cycle does the same. In one attempt of a task only the first restart request counts, even a refused one, so I name the commit there. The commit must build on the `HEAD` of the running checkout. If that has moved, I bring it into the candidate and have that reviewed. Uncommitted changes to the same files stop the adoption.

Outside Cyber Pro three more things are required: each commit up to the adopted one on the first-parent line came through `commit_reviewed`, whatever the verdict; a qualifying test run of exactly this commit is on record, because adoption runs none; and a change of `BIBLE.md` is a numbered release.

**The next process switches the files** before it imports my body, so that no process runs half of each version. My human's Restart or Panic neither carries an adoption out nor waits for one. An adoption that was not handed on is reported as `not_applied`, and the candidate stays. If only the lock of the checkout was busy, my permission stays open, and the next restart I request uses it even if it names no commit.

`adopted` is recorded only by a process that has started from that commit and is ready; until then the outcome is `unconfirmed`. After that the host pushes the branch to `origin` if automatic pushes are on, `origin` is not the source of my updates and a full test run qualified the commit.

Code: `body_adoption.py`, `review_overrides.py` (commits over a FAIL).

### GitHub and merges

`github_read`, `github_write` and `pr_merge` work through the program `gh`, with its account. Read-only helpers have only `github_read`.

**A write is sent once.** If its answer is lost, the tool does not send again, or it could post twice; what it cannot confirm stays `unknown`. To open or change a pull request I state the head I have read, and nothing is sent if the check just before finds another there.

**`pr_merge`** sends one merge for the head I named, and none if auto-merge is on or GitHub calls the pull request `BLOCKED`, `BEHIND` or `DIRTY`. The receipt, which the text of the pull request shows too, names a missing or failed review and the red tests I report, but they forbid no merge. While the effect of a merge is unknown, only my own decision sends exactly one more (`continue_receipt_id`). An open merge holds the whole work: as a rule a Resume is refused, and a Continue waits.

Only a comparison of the tree the reviewers read with the merged one shows whether the merged content was reviewed. A merge made in a shell or on the web leaves no receipt.

Code: `tools/github.py`, `tools/github_pr_write.py`, `github_pr_identity.py`, `merge_receipts.py`, `update_qualification.py`.

### Surfaces and money admission

The enabled reviewers my human marked in Settings are the review pool (§7 "Review pool"). Each kind of review is a surface:

| What is judged | Who asks | What is asked |
|---|---|---|
| a commit to my body | `commit_reviewed` | both questions |
| my body before the commit | I, for an early look | both questions |
| a change in any repository | I, with `review_change` | both questions, under the common checklist, for my body with its own layer |
| what I intend to do | I, with `plan_task` | the Plan Review Checklist |
| a skill (§13) | I, with `skill_review`, or my human on the Skills page | the Skill Review Checklist |
| the result of a task (§6.7) | I, with `review_change(subject="result")`, or the host if a required review is missing | one question |
| my whole body (§6.5 "Deep self-review") | my human with `/review`, or I | a report without a verdict, by my main model unless I name another |

The two questions are whether the change is right (`triad`) and how it fits the rest of the code (`scope`), which only a reviewer that can read the repository gets (§6.10 "The coupling question").

**Who sits on a panel.** If I name nobody, as a rule the whole pool sits, or my main model alone if nobody is marked. In Cyber Pro I compose the panel freely. Otherwise at least one marked reviewer must sit, or my main model if nobody is marked (else `REVIEW_PANEL_EMPTY`), and for my body, a skill or a required result I must say why I leave a marked one out. Questions about a plan are free of both rules, except the two about my body that §6.5 names. An unmarked reviewer is an adviser, heard and not counted. My helpers never sit on a panel; a check by one is my evidence and no verdict.

Reviewers of a change, a skill or a result do not see each other's answers in the same round, because a majority could then erase the one voice that saw the defect.

**Money is asked for before the panel is sent.** A round is refused when a limit of the root, of the whole work or, if a seat may cost money, `TOTAL_BUDGET` is reached, or the root's limit cannot be verified. If only the spend or the limit of the whole work cannot be read, the round goes on. Each paid request still reserves its own money, so a limit reached midway refuses the remaining paid seats. Outside agents run on my human's subscription and have no price here, so a used-up limit stops a round of them alone only for a plan or when I let a stopped reviewer go on. Credits beyond the subscription are checked apart (§6.10 "The bill of a review"). `/review` and skill reviews from the Skills page are checked only request by request.

A contributor's review (`scripts/run_external_review.py --contributor`) has its own limit, `--run-cap-usd` (`OUROBOROS_REVIEW_RUN_CAP_USD`), and its own data folder.

Code: `tools/review.py`, `tools/parallel_review.py`, `tools/review_admission.py` (the money), `reviewer_slot_config.py` (the panel), `review_run_isolation.py`.

### Review stack

**How often I may buy a review.** `OUROBOROS_REVIEW_MAX_CYCLES` gives three separate allowances of paid rounds, two each by default (§6.10 "Paid stamp and owner custody").

- **Code:** changes, commits and early looks share one allowance for the whole work, with its helpers, continued tasks and all repositories.
- **Results:** per root, not per version of my answer.
- **Skills:** per root; on the Skills page, per version of the skill.

Questions about a plan and `/review` do not count. When an allowance is spent, open rounds are still collected and saved answers still serve. I may still correct, finish and commit, and I say what was not reviewed.

**How long a reviewer has.** Its window ends with `OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC` or with my human's deadline less a reserve, whichever is first. Without either, a reviewer that reads by itself as a rule has the lifetime of a task (`OUROBOROS_TASK_ABS_CEILING_SEC`) from its own start.

Code: `review_cycles.py`, `deadline_utils.py`.

### Subject operation

**What is reviewed is fixed once:** parent commit, tree and diff hash. Reviewers read a separate copy in `state/review_checkouts/` (§6.10), so I can keep editing. The running checkout supplies the rules, including edits made there. Only my body's index may be read live. A change before dispatch then bars both review and commit. While a live reader may remain, `REVIEWED_ATTEMPT_IN_PROGRESS` prevents another dispatch. Interrupting the shared write ends the call without switching to live files; partial copies are never read.

**The same question is not paid for twice.** The subject, all that I ask and say about it, the pictures and the panel make one question; the rules in the manuals do not belong to it. Its settled PASS or FAIL is given again at $0, a call of the same task joins a round that is still open, and a round that ended without a verdict is as a rule bought again. An answer counts only once its exact question is saved; if the process dies before, the answer is lost to the review.

Code: `tools/review_subject.py`, `tools/review_binary_context.py`, `tools/review_checkout.py` (the copy), `scripts/run_external_review.py`.

### Change review on any root

`review_change` judges the staged index, the working files or a range `base..head` of the repository I work in, of my body (`root=system_repo`) or of another folder that this task may read (`workspace_root`), always the whole worktree around that folder. From an outside chat it also needs a grant for that repository. It commits nothing and runs no tests, so its record says `NOT_RUN` unless a run on the same files is attached. My body still lands through `commit_reviewed`, which asks a panel of its own.

**Helpers.** Outside Cyber Pro a helper that may write can have its own result and a repository in its own folder reviewed, never the whole system. A read-only helper starts no review in any mode. A review gives a helper no right to approve or commit, and its parent still checks the work.

Code: `tools/review_change.py`, `tools/review_change_binding.py` (the repository), `tools/review_change_custody.py` (where its row is kept).
