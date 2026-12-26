# Review & Commit Protocol

Read this before you commit a change of Ouroboros's own code, buy a review, or touch the code that does either. The rules for the code that records reviews and reads their answers are in chapter 06.2, and the review of a pull request from outside and the version numbers of a release in chapter 14. This one says how edits become a commit, what a review costs and what it allows. What reviewers ask, and how they grade and answer, is in `docs/CHECKLISTS.md`, the mechanism in ARCHITECTURE §6.4 "Git and commit review" and "Review stack".

A review informs and never decides: on every install the author has the last word (BIBLE P3). So a failed review and the permission to commit are two separate facts, and a review that failed or never happened is never recorded as PASS.

**Which tool.** Commit Ouroboros's own code, its body, with `commit_reviewed`, also in a body candidate, the worktree in which a task changes it (`tests/test_git_review_tests_gate.py`). In any other registered repository commit with ordinary Git, and let `review_change` review the change when you judge that worth the cost. In any other checkout of Ouroboros you do the same but owe that review first, except in Cyber Pro, the widest access mode, where the rules of review only advise.

**When the change runs.** A commit in a candidate is not pushed and does not run until a restart adopts it. A commit on the serving checkout, the folder the server runs from, runs from the next restart on, and outside Cyber Pro it must be a numbered release unless the task resolves an official update (chapter 06, "Own-body candidates and adoption"). An ordinary restart keeps a commit there but may reset uncommitted edits.

**An early look is optional.** Name one enabled row of `OUROBOROS_SUBAGENTS` as `preflight_reviewer`, or call `preflight_review(reviewer=…)`. It never answers for the panel, the reviewers who judge the commit together, but is paid from the same allowance; `commit_reviewed` keeps the last round for a panel still to be bought, `preflight_review` does not (ARCHITECTURE §6.4 "Commit preflight"; `tests/test_preflight_as_review_change.py`).

### From edits to a commit

Code: `tools/git.py`, `tools/git_review_cycle.py`, `tools/commit_gate.py`; `tests/test_commit_index.py`.

**1. Before the panel** come the arguments, the free checks and the tests (chapter 14, "The tiered commit and CI gates"). A failure there ends the call before any reviewer is paid; in Cyber Pro it is only a warning. A refusal must leave the index as you prepared it, unless an open review still needs it. In every mode a selected file must equal its staged version before a new review or a commit, or reviewers and tests would read different versions; the task that resolves an official update is exempt. A file that changes during the checks ends the call without a commit. Neither a skipped suite nor a reused result counts as a new run.

**2. The author decides.** `commit_reviewed` returns every outcome before any commit, tag or push, even a PASS and a review still running. To land the change, call again with the returned `review_reference` and an `author_disposition`, your decision with its `rationale`. This asks no reviewer and costs nothing. It takes the files as they are now and repeats the checks, while the earlier verdict still speaks for the earlier files. Outside Cyber Pro an answer or a failure must have come back or the review have ended, and the reference must cover the newest outcome, because a later answer may hold an objection; a call with the reference alone collects it. A helper's report named in `subagent_check` is your evidence, neither a seat nor a PASS.

**3. Before a push** the new commit is compared with what was reviewed or accepted. If they differ, the commit stays local and no tag is moved. Then the tests run once more, unless switched off; after a red run an ordinary commit stays and may still be pushed, one of Evolution is not pushed, and outside Cyber Pro the merge of an official update is rolled back. Any later edit, a rebase, a resolved conflict or another parent makes it a different change, which needs a review or your decision again.

**What reviewers are sent.** When a packet for a reviewer without tools is too large, `fit_triad_prompt` (`tools/review_admission.py`) shortens it, the books and `docs/DESIGN.md` last (ARCHITECTURE §6.4 "Commit review evidence").

### Ledger honesty and failure

**A record claims no more than is known** (`review_ledger.py`, `tests/test_review_ledger.py`). Every round leaves one, and so does a refusal in place of a round, unless saving fails, which the answer shows. While an answer that counts is outstanding, the record is `pending`. `PASS` needs enough usable answers, a refusal that sent nothing is `NOT_DISPATCHED`, and a model that nobody reported is `unknown`. A price of zero, a partial price and no price are three different facts (`tests/test_review_cost_knowledge.py`).

**A technical failure stays a failure.** Its reason, the findings that did arrive, the requests still running and the costs stay on record, also when you continue over it. Stop or a passed deadline still ends the call.

**A repeated call collects.** While a review is open, the same call with the same files and intent collects it from the reviewers already paid, asks no replacement and stages nothing anew, because they read the index as it was. If the earlier call provably sent nothing, the answer `REVIEWED_ATTEMPT_IN_PROGRESS` says when to repeat it.

### Review pool and paid cycles

**Who reviews.** The pool is the rows of `OUROBOROS_SUBAGENTS` that are enabled and marked `review_eligible`; without any, Main's model reviews alone. Two rows with one model are two independent reviewers. The whole pool sits unless you name reviewers; an enabled row without the mark may join as an adviser, who is heard and not counted. Outside Cyber Pro a smaller panel needs at least one marked row, and a reason when it judges the body, a skill, a body plan for the first time, or the result of a root task whose review the owner requires; other plan questions need neither. A review counts when two of the counted reviewers give a usable answer, and a panel of one or two needs one from each (`review_model_routes.py`). A review of a change is PASS only if a counted reviewer has also judged whether it fits everything else, so a panel of rows without tools (`delivery` `packet`) never reaches PASS (ARCHITECTURE §6.10 "The coupling question").

**How much was read is a diagnostic.** Neither it nor the size of the reviewer's window takes an answer out of the count, blocks a commit or buys another review.

**What counts as a paid round.** `OUROBOROS_REVIEW_MAX_CYCLES` limits the paid rounds of code, result and skill review, each kind counted by itself (`review_cycles.py`); plan questions do not count. The allowance for code belongs to the whole work, not to one checkout. `unlimited` lifts only this count, while the deadline, the budget, Stop and Pause still bind. A round counts from just before its first request leaves, whatever comes back, so a Pause in that moment can still cost one. Collecting a saved answer is no round unless it first sends a request that had never left, but may pay the Light model once to put the answer into form.

**The same question is not paid for twice** (`tools/commit_gate.py`). A task that repeats its commit call, or any task that repeats a `review_change`, gets the settled verdict back free while nothing in the request has changed, such as files, message, goal, rebuttal or pictures. So a new `review_rebuttal` is the way to ask again about the same files. A finished round without a usable verdict may be repeated and is, as a rule, paid again (`tests/test_review_no_verdict_retry.py`).

**When the allowance is spent,** a call that would buy a round answers `review_cycles_exhausted` and neither buys nor commits anything. You decide: finish, or land and say what was not reviewed. Neither creates a PASS or a new allowance (`tests/test_review_cycles.py`).
