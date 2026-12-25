# 6.4 Agent Core — Self-Modification & Review Stack

I change my body in an isolated copy (`prepare_self_change`), have the change reviewed and commit it (`commit_reviewed`); it runs once I adopt it at a restart. `review_change` judges a change, a result or the whole system, `skill_review` a skill and `plan_task` a plan.

### Own-body candidates

**I change my body in a copy.** When a task from the queue, a turn with my human or a cycle of Evolution, my work on myself (§6.1), changes my code, it writes in a **candidate**, so that no unfinished edit reaches the live process. This is a separate Git worktree on the branch `candidate/<task>`, in the folder for isolated worktrees (`OUROBOROS_SUBAGENT_WORKTREE_ROOT`). The host makes it from the `HEAD` commit of the running checkout, the folder from which the live process imports my code. Uncommitted changes there are not copied: they stay, and the candidate shows the files without them. The candidate belongs to the root task of the work. Its record (`kind=body_candidate` in `state/private_copies/`) gives it back to the same work after a retry, a Resume or a change of worker.

I make a candidate with `prepare_self_change`. The host makes one by itself (`body_candidate.authoring_seam`) when I write a file of my body, use a tool that puts a pull request into my files, such as `stage_pr_merge` (`git_pr.BODY_WORKTREE_TOOLS`), or start a helper that may write on a copy of my body (`self_worktree`). It makes none for a command or a script, because it does not guess from their text what they will write. So I call `prepare_self_change` before I run something that changes or tries out my code; what I read before that came from the running checkout, uncommitted changes included. The answer that gives me a candidate also names the other open ones and the files changed in them, so that two works notice when they edit the same file.

**Who gets none.** Access has four settings, Light, Advanced, Pro and Cyber Pro (§6.1 "Safety and runtime mode"). In Cyber Pro, the widest, most refusals of the host become warnings that I weigh.

- In Light I may not change my body (`LIGHT_MODE_BLOCKED`), except as the resolver below. This also holds for whatever a background wake below the level Full has started (§6.1).
- A helper works in the folder that its parent chose and is refused a candidate (`CANDIDATE_NOT_APPLICABLE`). If it may write and Access is Cyber Pro, it is offered `prepare_self_change` too, but the answer only names that folder, and `resume=` is refused.
- The resolver of a managed update, the task that settles the conflicts of an official update, is refused in the same way and finishes its merge in the running checkout.
- In Cyber Pro I may choose `prepare_self_change(in_place=true)` before the work has a candidate, and then edit the running files.
- A body that Git confirms to be no repository, such as an installed package or an image, is edited in place, and `prepare_self_change` answers `CANDIDATE_UNAVAILABLE`.

The same code, with other words, refuses the edit too if the running checkout lies inside another repository or if Git could not answer: a failed check must not turn into an edit of live files. If an organisation manages this installation, the host refuses every adoption and every edit of the running checkout by my file and Git tools (`MANAGED_BY_DEPLOYMENT`), in Cyber Pro too, but it stops no shell command; in a candidate I can still prepare a change, for example for a pull request.

**The host names the manuals and leaves the reading to me,** as my Constitution asks (BIBLE P1, P5). When I or a helper reads a source file of my body with `read_file`, one short line follows the text. It names the first manual that owns the file by `[references]` in `ouroboros/domains.toml`, how many more there are, and §10, the key invariants (`body_candidate.read_contact`, `tool_result_delivery.delivery_notes`). The line stands only in what I am shown, not in the file's text, the tool's own result or a stored copy. It follows every such read, because the host does not remember which lines it has given. A file belongs to my body if the read ended in the running checkout, my candidate, a copy recorded as made from my body, or a folder recognised as my body (`body_candidate.own_body_root`), so a foreign project with a file of the same name gets no line. Neither do tests, files without an owner, Markdown documents other than prompts, and reads by search, a shell, a reviewer or an outside agent.

**The first step into a change brings the closed roads.** The first answer that gives me a candidate, confirms `in_place` or follows a write to a body without Git also carries §10.2 "Closed roads" whole, so that I meet the reason against a design before I propose it again (`body_candidate.entry_contact`). It says what my body holds and forbids nothing, because it can arrive with a write that has already happened. The text comes once in a running context of the work and counts as delivered when an answer that holds it has returned (`settle_entry`). So if the first write is refused, a write in a later message of mine brings it, while another write in the same message goes without it. Returning to the work's own candidate does not repeat it, except that `resume=` may after my context was rebuilt.

**A new module must be findable.** A commit that adds one under `ouroboros/` or `supervisor/` needs its row under `[modules]` in `ouroboros/domains.toml` and a docstring, because the live map of my body is built from both. Whether the manual says enough is for the reviewers to judge and stops no commit (§10.2).

**The candidate counts as my body.** Once I have a candidate, the fields by which my tools find my body name its folder (`repo_dir`, `system_repo_dir`) and its branch (`branch_dev`). So paths, guards, review and commit follow the rules for my own body. `serving_repo_dir` still names the running checkout: a review takes its rules from there, a restart is checked against its state, and a rollback works on it. If the task has a folder of its own, such as a workspace or a Project, that folder stays the default for writes, commands, delegated runs, planning and `review_change`. So I name the candidate in every call that means it (`root="system_repo"`, `cwd=`); a relative path without it lands in the task's folder. A write to an absolute path of the running checkout without `root` is refused, but in Cyber Pro it changes the running files.

**Code of a candidate runs apart from my data.** A command or a service whose working folder is a candidate, or a helper's copy of my body, gets an environment of its own in the folder `<candidate>.env` beside that copy (`test_environment.isolated_environment`): its own home, data folder and settings, `pip` only in a virtual environment, and neither the credentials of the installation nor the global settings of Git. So untried code does not find my live data, and I push or call a provider from another working folder. If the host cannot make this environment, it refuses the process with `CANDIDATE_ENVIRONMENT_UNAVAILABLE` and does not lend it that of the running body.

**Taking a candidate over.** A Continue that the host has checked takes over the candidate of the task it continues. Any other work has to name one with `prepare_self_change(resume=…)`; the Runtime section of my context lists the newest (`body_candidates`). I do this before my first write, because a work has only one candidate (`CANDIDATE_ALREADY_OWNED`). In both cases the earlier owner must have ended, and its recorded processes too (`CANDIDATE_OWNER_LIVE`, `CANDIDATE_OWNER_PROCESSES_LIVE`). The same room, name or date does not show that one work goes on with another, and an unrelated work would commit somebody's unfinished edits as its own.

**Which changes are mine** follows from the clean start of the candidate, its state before any change: the one recorded when it was made, the one its earlier owner handed on, or else the commit it was made from (`base_sha`). A state that the host recorded only later, over files already changed, gives way to a proven one and stays in the history of the record. If none can be proven, the changes found there stay uncertain, and automatic staging leaves them out ("Git and commit review"). `commit_reviewed` tries to record a missing start before it stages.

**Commits in a candidate.** `commit_reviewed` does not push them; I adopt one or publish it myself, for example as a pull request. Each has one of three forms (BIBLE P9):

- neutral: the places that carry the version stay unchanged, and there is no tag;
- a numbered release: all of them change, and it gets a tag;
- a marker of the development between two releases: all of them change except the download links and the history, and there is no tag.

A version raised only in part fails the free checks ("Commit preflight").

**When a candidate is removed.** A candidate's copy is removed whole once it is proven finished and its last use is older than `OUROBOROS_GC_RETENTION_DAYS`, unless something still holds it: a Keep, my human's order not to delete a task's files, an output still owed, work in it that the host could not save, or a file `OUROBOROS_RETAINED.txt` anywhere in `<candidate>.env`, which says that a process not proven ended may still write there. First the host pins the work that exists only there, uncommitted files included, at `refs/ouroboros/candidates/<id>`, under the lock of the copy (`body_candidate.verdict_holds`). Files that Git ignores are deleted with the copy and only listed. My human can free the copy earlier, after the same proof. An interrupted removal is finished only on the proof that the first attempt recorded (PERSISTENCE §7).

### Git and commit review

**A change of my body becomes a commit in two calls** of `commit_reviewed`. The first stages the change, runs the free checks and the tests, lets one reviewer take an early look if I ask for it ("Commit preflight"), sends the change to the reviewers and returns every outcome so far, a clean PASS or an unfinished review included. Nothing is committed yet. The second, with the returned `review_reference` and my decision (`author_disposition`), commits. There are two so that my decision cannot be written before the review has come back. The reviewers advise and my decision commits, in every access mode also over a FAIL or a missing verdict (DEVELOPMENT "Review & Commit Protocol"). Then the card of the work says so, and `state/advisory_overrides.json` names the commit (BIBLE P3).

**Which files go in.** When a root begins, `capture_root_baseline` (`ouroboros/mutation_attribution.py`) records which files were already changed. What was clean then and has changed since counts as the task's own work, and so do changes taken over from a finished task that it continues (DEVELOPMENT "Mutation Attribution Rule"). With such a record `commit_reviewed` stages only this work. Paths that I name must be part of it, and an empty selection is refused with `GIT_NO_ATTRIBUTED_CHANGES`. A second call without paths takes the files that were reviewed; if I added one later, I name every file of the commit. A file that I had staged myself keeps its staged version. If its working file differs, a new review and also my second call stop at $0 (`GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED`) unless I pass `stage_working_files=true` each time.

Two cases take the whole tree: a managed update, which merges an official version and commits the whole result, and a task without such a record, if I name no paths. A conversation has no record of my body, so when I edit the running files there in Cyber Pro, I name the paths.

**When the record cannot say who made a change,** staging stops with `GIT_ATTRIBUTION_BLOCKED` before any review. This happens when a commit has since changed a file that I have changed too, or when a file that was already changed at the start has changed again. If `HEAD` only moved forward over other files, the record follows it and nothing stops. On the running checkout naming the paths does not help. In a candidate I can name them and commit over the moved `HEAD`. There I can also name files of uncertain origin, which had already changed before the host recorded the copy; a call without paths leaves these out. Files known to be somebody else's cannot be named anywhere. The reviewers and I are told of such a gap, and the next record, which begins with the commit, notes it; the present one keeps its old starting point.

**What a task leaves behind.** If a task ends with uncommitted changes to my body, its card says how many, those of uncertain origin included (`attribution_uncertain`). Details show the paths and `HEAD`. If the host cannot tell, the card says so; if nothing is left, it says nothing. Whether a commit runs is another question ("Adopting a candidate").

**A merge that is under way stays a merge** (`ouroboros/tools/git.py`). Preparing a commit does not check out the current branch again, and refuses to switch branches during a merge (`GIT_MERGE_IN_PROGRESS_BLOCKED`) or when the state of Git cannot be read. It takes back its own staging by path, even if it had staged everything, because a `git reset` without a path also ends the merge: Git would drop `MERGE_HEAD`, `MERGE_MODE` and `MERGE_MSG` and write an ordinary commit without the second parent.

**One fingerprint names what a call has reviewed or commits** (`ouroboros/tools/git_review_cycle.py`): the staged tree, its parents in order, VERSION, its release tag and where a tag of that name already points, and the hash of the binary diff. A tag is never moved, so a release whose tag already exists is refused before its tests; a managed update makes no tag. The tests read the working files, but the review and the commit take the staged ones. So a call that buys reviewers, and one that commits, compares the staged files with the chosen working files before the tests and after them, and stops if they differ. A managed update stages everything, so there a hash of the working files catches a change made during its tests. After `git commit` the host compares the tree, the parents and VERSION of the new commit with the fingerprint, and then its tag. A commit that differs is neither pushed nor counted as a success (`REVIEW_BINDING_FAILED`).

If a call replaces a version that I had staged, Git keeps the older one under a ref until it is back in the index or a confirmed commit has taken its place (`ouroboros/tools/kept_staging.py`). A call that ends without a commit tries once to put it back, unless a reviewer whose vote counts is still open; if that fails, its warning names the command.

For a managed update the reviewers read only what the resolution changed, from the mechanical merge (M0) to the staged result (S), because the rest is official code that was already released. If M0 was not recorded, they read the whole difference. The fingerprint always covers all of S (`ouroboros/tools/review_subject.py`).

When VERSION changes, staging lets `release_sync.sync_release_metadata` write it to the places listed in `VERSION_CARRIER_SPANS`. Two it leaves alone: the row in README's history, which I write, and for a development marker the download links. A file that conflicts in an update's merge only in these places takes them from the official side (`substitute_carrier_spans`).

**My second call** commits my files as they are now, also where they differ from the reviewed ones, and says what has changed since. It repeats the free checks, the tests unless I skip them, and the checks of Git, but asks no reviewer. A work started by a recorded Continue can decide on the review of the task before it. The first call has left its attempt, the row of this round of reviewers, in `state/advisory_review.json`, with status and phase `reviewed/review_only`, or `reviewing/late_wait` while the answer of a reviewer whose vote counts is still open. Then I may decide only when at least one other reviewer has answered or failed, except in Cyber Pro. If nobody was sent and that row is already gone, the host reads the settled review record.

The reference also says which answers I was shown (`shown_outcomes`). If another has come in since, the call commits nothing, and the host looks once more right before `git commit`. I then call `commit_reviewed` with the reference alone, read the new answer and decide with the reference that this call returns. It needs no new review, and even an objection only has to be known. In Cyber Pro my decision goes on, and the gap is recorded. The receipt of an Evolution cycle records how its commit came about (`triad_scope_status`), so a commit by my own decision never reads as a PASS.

**A Pause between the steps.** The commit, the tag, the tests after it and the push each ask first whether my human has paused (`owner_pause.run_operation`). A commit not yet handed to Git is refused, and the change and its review stay. One that was handed over completes, and the steps after it are reported as not started. After Resume I do these steps myself and do not commit again.

If a Pause comes after the merge of a managed update is committed, the host keeps a receipt (`postcommit_resume`). After Resume another `commit_reviewed` checks that `HEAD` is still that commit and the tree is clean, and finishes the tests and the smoke check, which compiles and imports the core of the new code, under the earlier review, without a second commit (`ouroboros/tools/git_managed_postcommit.py`). If these tests fail outside Cyber Pro, or the smoke check fails in any mode, the host tries to undo the merge.

### Commit preflight

Three different things are called preflight: the free checks (`deterministic_preflight`), the test run (`preflight_execution`, "Hermetic preflight proof"), and a paid early look by one reviewer (`preflight_reviewer`, in the review record `preflight`). Outside Cyber Pro a failed free check, or a failed test run before the commit, stops it. In Cyber Pro it is a warning that I weigh, but after a failed free check the tests before the commit do not start. Tests that fail after an ordinary commit leave it in place with a warning (`TESTS_FAILED`), and if it was made on the running checkout, the host may still push it. What the early look finds stops nothing.

**In what order.** My first call of `commit_reviewed` takes these steps (`ouroboros/tools/git.py`, `ouroboros/tools/git_review_cycle.py`):

1. Under the Git lock it checks that the work may commit now and that staging would not disturb an open review.
2. It stages the files and checks the permission for protected paths among them; if it refuses, it undoes the staging.
3. It takes the fingerprint and looks for an answered or open round of the same request, and otherwise for a paid review left in the allowance.
4. It freezes the record of my tools and runs the free checks, the tests and the early look, comparing the fingerprint again before that look and at the end.
5. It prepares the requests to the panel, the reviewers of this round, checks the money, sends them and returns what has come in.

Nothing sums this up as one verdict, `repo_commit_ready`: that name exists only in the tests that forbid it.

**A free answer at any time.** `preflight_review(deterministic_only=True, source="worktree" | "index")` tells me whether the version is in order in all the places that carry it, and whether this change may leave `VERSION` alone (BIBLE P9; `commit_admission.release_metadata_diagnostics`). It stages, tests, sends and records nothing. An ordinary commit on the running checkout has to be a numbered release. A candidate may leave `VERSION` alone, and a managed update keeps the official version. With `source="index"`, and in a review without a commit, a change that leaves `VERSION` alone passes too, because it may be a contribution to the official branch. The answer names its source, what it found and its `status`:

- `clean`: the version was changed and is in order;
- `blocked`: something is wrong;
- `unavailable`: something it needs could not be read;
- `not_applicable`: nothing changed, or the change rightly leaves `VERSION` alone.

`book_balance` adds how the size of the books and prompts in the worktree has changed, whichever source I asked for (`ouroboros/reference_books.py`), and stops nothing here. Syntax and reviewers are no part of this answer.

**The free checks of a commit** (`commit_gate.deterministic_preflight`) run before reviewers are asked and again in my second call, even if I skip the tests or the early look. A call that goes on with a review still under way does not repeat them. First they show in my progress how much room the size limits leave, the diff pulse (below) and warnings, for example that nothing has changed or that CI will refuse a size; the warnings also go to the event log. Then they check the staged version and, if it is in order, the syntax of the staged `.py` files. My second call also checks what was only a warning in the review: that a new module can be found ("Own-body candidates") and that a `conftest.py` contains no tests.

**The diff pulse** (`review.diff_pulse`) is a short summary of what a change does to my body. My file tools add it to the result of an edit there, and the free checks show it. The reviewers of my body get it in their brief, except for a managed update. It has no threshold and stops nothing. It begins with numbers, such as files, lines and the sizes of the touched modules. They count from the commit where the contribution left the official branch (`reference_books.contribution_base`), so the earlier commits of a branch stay in the totals. Then it says:

- for each touched file, prompts and other owned documents included, which manuals own it (`[references]` in `ouroboros/domains.toml`), whether they are part of the change, and which rules of §10 mention it, even if no manual owns it. A deleted file keeps the owner it had. If the list of owners does not parse or has the wrong form, one line says so;
- whether the module directory (§1.1) is part of a change that adds a module;
- how many lines of prose the change took out of the books, prompts and other documents, the first of them, and the command that shows all. A text that could not be read in one of its two versions is called unknown, not removed;
- how the size of the touched texts has changed, and one question: is all this growth needed?

If the branch already has commits of its own, the pulse of a staged change tells the first three points apart, counted from `HEAD`, so that the work of an earlier commit is not called this one's (`code_shape_facts.contact_notes`). For another subject, such as a range of commits, all but the size of the texts counts from the parent of that subject. For staged work the pulse reads modules, owners and texts from the index.

**Tests** run before the reviewers and once more after the commit, unless I pass `skip_tests` or the environment sets `OUROBOROS_PRE_PUSH_TESTS` to anything but `1`. A managed update is tested both times even then, and a commit of Evolution after it lands. If an earlier run of this process already proves the change, skipping keeps that proof: the reviewers are told its result, and no other run is listed.

What I get back about the tests is `tests_exhibit`, a short form of what the reviewers saw (`preflight_receipts.exhibit_summary`). It shows my own choice of tests (`preflight_execution.author_request`), or "unrecorded", and says where the record keeps my `test_reason`. This choice proves no run and decides nothing for my next call. `test_run_this_call` is reported apart, because a call that only collects a review can run tests too. These go into `tests` in the record, but its reviewers never saw them.

**An early look** by one reviewer is my choice. `commit_reviewed(preflight_reviewer="<row>")` takes it in my first call, after the free checks and tests and before the panel (`commit_gate.run_commit_preflight`); my second call cannot name anybody. `preflight_review(reviewer=…)` takes it alone, without tests and without adjusting the version (`ouroboros/tools/preflight_review.py`; `advisory_review` is an older name of the tool). It is an ordinary `review_change` of the worktree of my body with `surface=preflight`, by any one enabled row of the list of agents, named by id or handle, in the review pool or not. It never counts as the panel's answer and is paid from the allowance for code reviews. Inside a commit that is about to buy a panel it leaves the last paid review to that panel, but taken alone it can use it up.

The review record of the commit says in `preflight` what became of the look:

| `preflight` | What it means |
|---|---|
| `performed` | It was sent, now or in an earlier call. `answered` says whether an answer came back, `reused` that nothing was sent now. |
| `not_performed` | I named nobody, or the look was refused or prepared but not sent. Then `reason` says why. |
| `dispatch_unknown` | Nobody can say whether it was sent. |
| `skipped` | With `skip_advisory_review=True` I put on record that I go without one. |

**Is the look still fresh?** Before I rely on an early look, `review_status` tells me whether the files have changed since (`stale_from_edit`, `freshness_gap`). What counts for a checkout is its newest answered look, by the time at which the host began to read its input; an answer collected later keeps that time. A tool of mine that changes a checkout leaves an edit mark there, with the time and the work that made the edit; an edit that cannot be tied to one checkout marks them all. The first mark since the look makes it stale for every task on that checkout and names the editor. At equal times the checkout's own mark goes before one that names no checkout. A shell command that only edits files already changed leaves no mark, and the host reads only the marks in the data folder in which I run. So without a mark it compares the files:

| The look read | The worktree now | The look is |
|---|---|---|
| anything | has the same files | fresh |
| the worktree | has changed | stale, and no editor is named |
| the `index` or a `base..head` range | differs from it | unknown, because the look read another tree |
| anything | cannot be compared, as when I ask about another checkout | unknown |

A look whose record kept no time of its input counts from the last write of that record: a mark since then makes it stale; without one its freshness is unknown, unless its worktree has moved. While a record cannot be read, the marks made meanwhile are kept, the first two by name and later ones by time alone. In both cases the editor is named only if no earlier or nameless mark could have been the first.

### Hermetic preflight proof

**What proves that the tests passed.** Before the reviewers are asked, the host runs the tests of a commit in a disposable copy of the checkout, shut off from the installation: with a data folder of its own and without credentials. Only `ouroboros/preflight_runner.py` can prove that they passed (`ctx._preflight_test_proof`). The proof names the exact `HEAD`, files and index, and the workload: which parts of the suite ran (its passes), their environment, Python and Node. It exists only if every process of the run is known to have ended. A run anywhere else counts only as an observation, because whoever started it chose its tests, and nobody checked that they were the required ones.

**How the test copy is made and removed.** Before the host hands a copy out, it records which process owns it and in which data folder to look for a Keep. Before Git fills the copy, the host marks it `materializing`, and without that mark it does not start Git. Only when the host itself has seen Git's processes end may it clear the mark and override Git's own lock `initializing`. A second user, the trial merge that plans a managed update, makes a copy without these marks, which no later run clears. Each takes only its own worktree off Git's list and never calls `git worktree prune`, which could drop somebody else's. If a Git command that writes the planning copy times out or dies by a signal, that plan fails. The outer folder is deleted last, when the worktree inside it (`w/`) is proven absent and nothing holds the copy.

A later run also clears copies whose owner has died. It looks for a Keep before it touches anything and leaves a copy whose owner or state it cannot establish; the exact proofs and the order of removal are in PERSISTENCE ("Outside the data root").

**Which tests run, and which change broke a red test,** is said in DEVELOPMENT "The tiered commit and CI gates". `test_selection.py` chooses the tests. A version file in which only the project's own version changed does not call for the whole suite, whatever its line endings. `preflight_inventory.py` compares the tests that were collected with those that ran, and records the cause of each failure. A red test fails the run only if the change broke it or if nobody could tell (`preflight_lanes.py` runs it again, `preflight_whose.py` judges).

**What reviewers are told** is frozen once per review as `preflight_execution`. Only its `status` claims proof: `passed`, or `no_new_red` with the accepted red tests by name. `tested` names the commit, working files and index that a run tested. How these relate to the reviewed change is stated once a test process is known to have started, even if the final record of the run is lost. Which passes ran tests and which red ones were accepted is taken only from the log event of this proof, with the same workload and evidence folder. In the review record, `candidate_bound` beside passed `tests` says that the proof fits the index and the working files of the checkout, those left out of the commit included, but not which files the tests read. What an older record lacks is shown as unrecorded.

`not_run` says only that there is no proof. `observed` then lists, with credentials masked, the latest test run of the commit gate in this process with its diagnosis, and a failed free check that did not stop the review. It also lists runs of `scripts/safe_test.py` by this task, its root or the owner of its candidate. The host relates each of these to the staged change by the files as they were before the command (`test_evidence.run_relation`). Runs on exactly the staged files are shown whole. The others are counted, with how many failed, recorded no exit, could not be compared or could not be read. If a request is too large for one of the reviewers, it only counts them all, while the stored record stays whole. Only the reviewers of a commit get these runs, not an early look.

**A proof can serve later.** An adoption and a push by Evolution accept test evidence only for exactly the commit they name (`preflight_qualification.py`). A run that accepted tests as red from before the change serves an adoption only if every commit on which it found them red is the `HEAD` of the running checkout. A complete run can leave a receipt, `state/preflight_receipts/<key>.json`, so that a restart does not repeat it. Complete means that every pass ran, and that the parallel one, which goes in several parts where memory is short, had in each at least two workers or the only one that memory allowed. A receipt of schema 1 is for the whole suite. One of schema 2 is for a chosen set of tests, for one exact commit or the resolution of an official update, and never counts as a full run. The key covers the proof itself, the Git program, the metadata of the Python installation, the bytes of the packages that updates install, and the source this process has loaded, but not the place of the evidence. The receipt is unsigned. It protects against stale evidence, not against forgery, changes in other programs that the tests call, or package edits that no metadata shows.

### Commit review evidence

**What my tools recorded.** When a commit is about to buy a review, the commit gate freezes one text record of the browser and vision calls in this task's run (`capture_commit_review_evidence` in `ouroboros/review_evidence.py`), after the call is admitted and before the tests, the early look and the reviewers. The record holds each call with its exact arguments, secrets masked, the result as I saw it, the path and hash of a picture attached to the call, and my next visible reply in the same run. A picture that was not available is named as a gap. A reply that follows a screenshot does not prove that anybody looked at it. All reviewers get the same record, each in its own way:

- a native seat, a reviewer that reads with the host's tools (§6.10 "Review delivery"), opens it in ranges;
- a hosted seat, an outside agent, gets the same bytes as a file that Git ignores, `.review-drive/<task>/<sha>.txt`;
- a packet seat, a reviewer without tools, gets an excerpt of limited length, marked as partial unless it holds everything.

A review that is joined again keeps the record it began with. The copies are removed only when no reviewer can still be reading them.

**What I chose to show.** With `frames_manifest`, on `commit_reviewed` and `review_change` (`--frames-manifest` on the external review script), I name pictures that I made of my work, and those I could not take, with the reason (`ouroboros/review_frames.py`). The pictures are frozen by hash into the task's files when the call begins, so a later edit changes nothing. A reviewer with the host's tools opens them with its own `view_image`. An outside agent finds copies in `.review-drive/<task>/frames/` until the review is settled. A reviewer without tools gets them attached to the request if its route takes images. Each reviewer is told which pictures it could not get and why, and the saved request keeps only labels and hashes. The hash of the list and the words the host writes around the pictures are part of the question, so an answer given to other pictures is not reused ("Subject operation"). The host renders and captures nothing itself.

**The reviewers of a change are given the plan of its work** (`plan_delivery.plan_of_work_section`). Each gets, whole, the version about which a reviewer of the plan (§6.5) last answered, or the newest if nobody has, and after it what the author has changed since. A work without a plan shows the one of the work it belongs to or continues, and says whose it is. A packet without room for the plan beside the change leaves it out and says so.

### Structural gates

**The size of my code** (BIBLE P3). The limits, what may join or leave the list of exceptions and how to pay for growth are in DEVELOPMENT "Module Size & Complexity". One scan, `ouroboros/review.py::iter_gated_modules`, lists all my Python files, generated and vendored ones too, and my own JavaScript under `web/`, but nothing in folders such as `tests` or `build`. The smoke check, `codebase_health`, the inventory of exceptions and the limit on bytes all work from it. `ouroboros/size_ratchet_manifest.py` is the generated list of those exceptions and holds only data. `validate_size_ratchet` checks that it names exactly the exceptions of the files as they lie and as they are staged. It also compares it with the list committed in `HEAD` or, if `HEAD` has none, in a parent that has one; older history is not replayed. `touched_band_errors` asks for the reasons of touched modules, also when two commits are compared.

A repository starts a list of its own only if Git shows that neither `HEAD` nor a parent has one, so that a fork from before the list is not blamed for what it inherited. If the committed list or the staged files cannot be read, everything found so far stays, and a finding marked `partial:` names what was not checked, so that a gap does not pass as clean. The official check (`size_ratchet`, §8) blocks a release; after a merge it comes too late and only reports, and a local checkout only warns.

**Dated facts, not gates.** The Runtime section of my context carries dated readings of the disk and of my body (`context_runtime_facts.storage_fact`, `vitals_fact`) and of how this installation began (`ouroboros/context_first_hour.py`). No threshold judges them for me. A source that cannot be read leaves its key out or is named.

**Generated lists.** `tests/test_generated_inventories.py` checks three lists against the source itself: the frozen contracts (§11.1), the paths of the data layout (§1) and how many names each facade module passes on from each module behind it. None of them is kept in Git (§10.2). The one inventory that is kept, of the texts on buttons and other controls (`docs/inventories/`), must match byte for byte.

### Adopting a candidate

**A commit in a candidate does not run yet.** It runs after I adopt it, a deliberate act bound to a restart (`ouroboros/body_adoption.py`). `request_restart(adopt_commit=<sha>)`, or the restart of an Evolution cycle, permits one exact commit (`authorize_row`); a plain restart permits none. The reason I give is recorded as my own words, not as a finding of the host. The commit must build on the `HEAD` of the running checkout, which must be on a branch. If that has moved on, I bring it into the candidate and have the result reviewed (`ADOPTION_BASE_MOVED`). Uncommitted changes to the same files of the running checkout stop the adoption, because the host does not overwrite them (`ADOPTION_SWITCH_SET_DIRTY`); I settle these first with whoever made them. Outside Cyber Pro three more things are required:

- every commit on the first-parent line up to the adopted one has come through `commit_reviewed`, whatever the verdict was;
- a qualifying test run of exactly this commit is on record, such as the one after the commit, because adoption runs no tests (DEVELOPMENT §14);
- a change of the Constitution, `BIBLE.md`, is a numbered release.

Cyber Pro may go on without these. The answer and the card then name the missing tests. The commits that did not come through `commit_reviewed` are named only in `state/body_adoption/handoff.json`, until the adoption is settled.

**The next process switches the files** before it imports my body (§2), so that no process runs half of each version. The process that is leaving writes none of them. It hands the adoption on only with proof that its workers, its child processes and the other work it owns have ended. If the adopted commit pins another version of the engine, it first stops the engine it owns, unless that one is already newer (§9). A Restart or a Panic by my human neither carries an adoption out nor waits for one, so a hanging process cannot hold my human up. An adoption that was not handed on is reported as `not_applied` with the reason, and the candidate stays. If only the lock for changes of the checkout was taken at that moment, the permission stays open as `unconfirmed`, and the next restart that I request uses it even if it names no commit.

**`adopted` is recorded** only by a process that checked, before its imports, that the checkout stood at the adopted commit, because a commit in the folder does not show which files a process has loaded. Its start must also have succeeded and its supervisor be ready (`settle_on_boot`). Until then the outcome is `unconfirmed`, and a later start can still give the proof. Later local edits are kept and named in the outcome, and a checkout that has moved to another commit gives `superseded`. The task that gave the permission gets the outcome on its result (`body_adoptions`) and as a row on its card. An `adopted` outcome names how far the commit was from the official branch, which my updates come from, when I permitted it (`official_relation`), and the commits that landed over a FAIL or without a verdict (`ouroboros/review_overrides.py`). The host then pushes the branch to `origin`, but only if a full test run qualified the commit (DEVELOPMENT §14).

### GitHub and merges

**Three tools work through the program `gh`** (`ouroboros/tools/github.py`): `github_read`, `github_write` and `pr_merge`. They mean the repository I work in, unless the call names one in `repo`. A call that names one needs no local checkout and runs in the task's own folder (`task_drive`). Only an API route with a placeholder for the branch still needs the checkout I work in, because `gh` fills it in from there. An app started from the desktop may lack the usual tool folders in its `PATH`, so these calls add them at its end (`platform_layer.common_tool_directories`). A process of mine that runs commands puts them at the front instead, once, and still behind the Git that the host has chosen.

**Reading.** `github_read` sends only GET requests and queries, so read-only helpers have it too. It returns lists page by page and names everything it cuts. Logs and downloaded archives become files of the task, with size and SHA-256, and an archive is not unpacked.

**Writing.** `github_write` returns a receipt: who acted if GitHub's answer names them, what GitHub then showed, and whether the write took effect. To open a pull request (`create_pr`), to change its title, text or base, or to switch its draft mark, I must state the head I have read (`expect.head_sha`), and for a new pull request or a new base also that base's commit (`expect.base_sha`). If GitHub holds another commit, nothing is sent. `update(kind="pr", target=N)` changes title, text and base in one request to the address of the pull request it has just read (`ouroboros/tools/github_pr_write.py`). So it needs no right to read the organisation (`read:org`), which `gh pr edit` asks for. The draft mark takes a call of its own. Check, request and the look at the result are three steps, and somebody else can change the pull request between them.

A write is sent once. If its answer is lost, the tool looks for the result or tells me where to look, but it does not send again, because a second request could post twice. A pull request that it finds is recognised by the rule that also serves the publication of skills (`ouroboros/github_pr_identity.py`). What it cannot confirm stays `unknown`. An HTTP 4xx from GitHub means not applied, with two exceptions. For the title, text or base of a pull request this holds only if every field I sent still reads as before, because GitHub does not promise that an edit is all or nothing. A failed attempt to open a pull request or to switch its draft mark stays `unknown`.

**Merging a pull request.** `pr_merge` first reads the pull request with its comments and then one snapshot of its state. If a read fails, I see `gh`'s own message without secrets and the state of an earlier request of this task, and no merge is sent. None is sent either if the pull request is closed, its head is no longer the one I named, auto-merge is on, or GitHub calls it `BLOCKED`, `BEHIND` or `DIRTY`. Otherwise the tool saves its intention and then sends one merge for exactly this head, as the account that `gh` uses. The receipt stays with the task that called (`ouroboros/merge_receipts.py`). Once the pull request is merged or queued, the task's card and the pull request's text show the receipt too. A merge made in a shell or on the web has no receipt.

`review_record_id` ties a review to the merge. If the review was of `base..head`, its head must be the merged one. If it was of staged or working files, its record must list the merged head among the commits that landed under it (`commit_landings`). Either way it covers the merge only if base and tree agree as well. `checks` says which tests passed, failed or were not run, and what I leave out stays unknown. The message of a merge or squash commit carries this along (`ouroboros/update_qualification.py`). My statements prove no PASS. A missing or failed review is named openly but forbids no merge.

**While a merge that this task requested is still open,** because its effect is unknown or it is queued, I look at the pull request with `github_read`. A plain `pr_merge` then only reads GitHub too, but it sends a new merge as soon as the first request provably changed nothing (`NO_EFFECT`) and GitHub shows the pull request open and not queued. While the effect is unknown, only my decision sends exactly one more, for the same head and method (`continue_receipt_id`); repeating it sends nothing. The link between the two requests survives the trimming of old receipts, because without it a repeated decision could send again. An open request also holds the whole work until `pr_merge` has read the merge on GitHub or the request provably changed nothing: a Resume is refused, while a Continue is accepted, waits and then starts by itself. If the host has recorded the effect as unknown for good, a Resume that names the request goes on, but does not send it again. No Resume passes a queued one.

**Was the merged content reviewed?** Only a comparison of two trees shows it, the one that the reviewers read and the merged one; different commit ids alone prove nothing. A review that I merely declare, without a record, is compared only if it names the merged head. If that head landed under a review but with another tree than the reviewers read, the receipt says so, and until the merged tree has been compared the answer stays unknown. The scope that I declare, for example only the latest changes (`delta`), is shown beside what the record itself covers, the relation of the trees and its verdict. Every view is made anew from the saved receipt, but the lines in the merge commit stay as they were when the merge was sent.

The receipt names the input of the review by its hash, and calls it reviewed only after a reviewer has answered; until then it says prepared. It counts the answers apart from the planned reviewers. An early look before the commit ("Commit preflight") has a line of its own: sent, taken from an earlier look, answered, or refused and why.

### Surfaces and money admission

**One pool, many subjects.** The reviewers that my human marked in Settings are the review pool (§7 "Review pool"). They judge my commits, plans, skills and results. Each kind of review is called a surface. Two do not ask the pool: the early look at a commit and the review of my whole body.

| What is judged | Who asks | What is asked |
|---|---|---|
| a commit to my body, from the staged index | `commit_reviewed`, at its gate | both questions |
| the files of my body before the commit | I, with `commit_reviewed(preflight_reviewer=…)` or `preflight_review(reviewer=…)` | both questions; the answer informs me and stops nothing |
| `index`, `worktree` or `base..head` of any repository | I, by judgment, with `review_change` | both questions, under the rules for that repository |
| what I intend to do | I, with `plan_task`: `ask='council'` for the whole pool, `ask=[ids]` for those I name | the Plan Review Checklist |
| an installed skill or its staged replacement (§13) | I, with `skill_review`, or my human on the Skills page | the Skill Review Checklist |
| the result of a task (§6.1) | I, with `review_change(subject="result")`, or the host at delivery if a required review is missing | one question about the result |
| my whole body as it runs (§6.5 "Deep self-review") | my human with `/review`, or I with `review_change(subject=system, surface=system)` | a report without a verdict, from my main model unless another enabled row is named, marked or not |

In a task that works in a candidate this last call reads the candidate, so there I queue a review of the running body with `request_deep_self_review`.

The first of the **two questions** (`triad` in the code) is whether the change is right. It follows the Change Review Checklist (`ouroboros/tools/review.py`), for my body with the Body Layer on top of the common part (`review_checklist.load_checklist_layers`). The second (`scope`) is how the change fits the rest of the code, and only a reviewer that can read the repository gets it (§6.10 "The coupling question"). Both go out in one round, which the code calls a wave: one panel is asked together about one subject. Each reviewer has a seat in it, and a seat counts once for both questions.

**Who sits on a panel.** If I name nobody, the whole pool sits, or my main model alone, as a native seat named `main`, if nobody is marked. The host asks about a result the same way and notes that it chose (`chosen_by=host`). If I name the reviewers, my access mode decides:

- In Cyber Pro I compose the panel freely.
- In the other modes at least one marked reviewer must sit, or my main model if nobody is marked. Otherwise nobody is asked (`REVIEW_PANEL_EMPTY`). Only questions about a plan are free of this, except the first about a plan for my body.
- In those modes I must say why I leave a marked reviewer out (`REVIEW_PANEL_REASON_REQUIRED`). This holds for a change of my body, a skill, a result that must be reviewed before delivery, and that first question about a plan. Elsewhere a missing reason is only noted (`reason_missing`).

An unmarked row sits as an adviser, heard and not counted. So does a critic whom I name in `review_change` for the second question alone (`coupling_only`, `review_ledger.seat_parts`).

**What I see of my reviewers.** After `## Available subagents` my context carries the block `## Review` (`subagent_runtime.review_facts_block`). It shows the pool from the settings of this task, never what ran last: for each seat `seat_id`, `subagent_id`, `model`, `effort` and `delivery` (§6.10 "Review delivery"). Then come the `mode`, its `rule` that my decision may go on over any finding but turns none into a PASS, and what each of the `surfaces` lets me choose. `source` says whether the pool can be used:

- `structured`: an ordinary pool.
- `empty`: the list is readable and nobody is marked, so my main model reviews alone, its own work without a second opinion (`pool_empty: true`, `main_self_review: true`).
- `error`: the list is broken, or its migration was refused.
- `unknown`: the settings cannot be read, and the task has no frozen list.

While no seat of the pool can read the repository, the block says `coupling_unanswerable: true`, and no review of a change by that pool can end better than `NOT_PERFORMED`. Seats at a model API without credentials are named (`pool_without_credentials`, or `no_pool_row_has_credentials` if there are no others), as in `GET /api/review-pool` and in Settings → Agents. `migration_snapshot` names the settings file kept from before a migration of the list.

Facts that change come later in the request, so the provider's cache holds: prices and last reviews in `## Review seat activity`, the newest records of this task in `## Review records`, with a note if more exist (`omitted.records`).

**One kind of review per subject.** None stands in for another: a council's word on a plan is no review of the commit. In `plan_task` nobody votes (§6.5). The reviewers of a change, a skill or a result judge one frozen text, and none sees the others' answers. No second round follows in which they persuade each other, because a majority could then erase the one voice that saw the defect. I would reopen this if the records showed that lone critical findings keep blocking work, that some defects appear only in talk, or that false critical findings are the main cost, and then try one cross-check after the blind round, where only whoever raised a finding may withdraw it.

My helpers never sit on a panel. If one has checked a candidate, I can name its report in my decision on the commit (`subagent_check`). The record calls this `review_replaced_by_subagents`, but it is my evidence and no verdict.

**Money is asked for before anybody is sent.** The host first prepares every seat's request, so a round that cannot be prepared asks nobody (`ouroboros/tools/parallel_review.py`). Only a paid sample to measure a large packet can come earlier (§6.10 "Prompt size, density and windows"). Then `review_wave_budget_gate` compares the known spend with the limits of the root task and of the whole work and, if a seat would cost money, with `TOTAL_BUDGET` (§6.2).

| The check finds | What follows | Event |
|---|---|---|
| a limit is reached | nobody is sent; the refusal names the limit (`binding_axis`) and how to go on | `review_wave_budget_insufficient` |
| the recorded limit of the root cannot be verified | nobody is sent; no limit is reported as reached | `review_wave_billing_authority_unavailable` |
| the limit of the whole work, or who belongs to it, cannot be verified | the round goes on | the same event with another `cause` |
| the money cannot be read | the round goes on | `review_wave_admission_unavailable` |

A refused round records each seat as `not_dispatched` at $0, while a refused question about a plan leaves nothing in the plan's record. In a round that goes on, each paid request still reserves its own money, so a limit reached midway refuses the remaining seats one by one. `ouroboros/tools/review_admission.py` also estimates the cost from the first request of each paid seat, but this refuses nothing and is reported only in a refusal or when a price is unknown (`review_wave_budget_partial_unknown`). On these events `surface` is `commit_gate` for a commit, a change, a result and a skill alike.

A hosted seat, the run of an outside agent, lives on my human's subscription and has no price here; the credits that Codex, one of these agents, can buy beyond it are checked apart (§6.10 "The bill of a review"). If the limit of the root or of the whole work is used up, such a seat is refused only for a plan, or when I let a stopped reviewer go on. Elsewhere the check leaves these seats out and never stops a round of them alone. The review of my whole body and a skill review from the Skills page have no such check; only their paid requests reserve money.

**An assisted update** is refused at a spent limit if its merging task or one of its API reviewers must be paid. If a reviewer's transport cannot carry the chosen tier, the panel and the assisted update price the ordinary request that is really sent. The estimate of the update's review is only logged (`managed_update_wave_estimate` in `logs/supervisor.jsonl`), from the cached price list even while money is left, and refuses nothing.

**A contributor's review** that runs apart (`scripts/run_external_review.py --contributor`) has a limit of its own (`OUROBOROS_REVIEW_RUN_CAP_USD`) and a ledger that starts empty; a continuation of that run keeps both the limit and the recorded spend. A value there that is not a positive number is an allowance of zero.

### Review stack

**How often I may buy a review.** One setting, `OUROBOROS_REVIEW_MAX_CYCLES` (§7, `ouroboros/review_cycles.py`), gives three separate allowances of paid reviews, by default of two rounds each. A round counts once, however many reviewers sit in it (§6.10 "Paid stamp and owner custody"). Questions about a plan and the review of my whole body count nowhere.

- **Code.** `review_change` over code and the commit gate, the early look included, share one allowance for the whole work: its helpers, the tasks it continues, and every checkout, copy or repository they review (`paid_review_pool`). `code_review_allowance` shows what is left.
- **Results.** Reviews of a result (`review_result`) count per root, by paid rounds and not by the versions of my answer. The same number separately limits the free reminders to reword a reviewed answer (§6.1).
- **Skills.** Reviews count per root, over all the skills it reviews. Outside a task, as on the Skills page, they count per version of the skill's content.

What uses up an allowance, and what `unlimited` does not lift, is in DEVELOPMENT "Review & Commit Protocol". After the last paid review I may still correct, finish and commit the work, and I say what was not reviewed (§10 invariant 17).

**What limits a review.** Four things do, and none can stand in for another.

| Limit | What it is for |
|---|---|
| read limit of a connection | to notice a dead line during one request |
| window of a reviewer | the time it has, and the longest I wait for it |
| money and Stop | to forbid the next request; a Stop also asks the engine to cancel a reviewer's run, which lives until its end is confirmed (§6.9 "Ending a run") |
| lifetime of a task | the longest a task may run |

The lease of a running operation is no fifth limit. While a reviewer works, it keeps the supervisor from taking my waiting task for silent, until a deadline, the end of the task's lifetime or six hours; after that the reviewer goes on, but the task can count as silent.

**A reviewer's window** (`ouroboros/deadline_utils.py`) ends with `OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC` or with my human's deadline less the reserve for finishing, whichever comes first. If neither is set, a reviewer that gets everything in one request ends with the read limit of its connection. One that reads by itself ends in any case with the lifetime of a task (`OUROBOROS_TASK_ABS_CEILING_SEC`), counted anew from its own start; only one that the engine starts on another computer gets no more than my task has left. If that lifetime is not set either, it has no window.

My own wait can end earlier, and an answer that comes later is kept (§6.10 "Physical custody"). The tool `commit_reviewed` has no time limit of its own, so that no commit is cut off midway.

### Subject operation

**What is reviewed, the subject, is fixed once.** For a change, `ReviewSubjectSpec` (`ouroboros/tools/review_subject.py`) names the root, `system_repo` or `active_workspace` ("Change review on any root"), the kind, the surface, and the layer, which chooses the checklist. The kind is the staged `index`, the `worktree` or a range `base..head`. The base of a range must be an ancestor of its head, or the progress of the target branch would look like part of the proposal. `freeze_subject` then pins the parent commit, the reviewed tree and the hash of their difference (`diff_sha`) as one `FrozenSubject`. The rules come from the running checkout (`governance_root`), not from the candidate; an edit in place is judged by the edited rules (§10 invariant 30).

**Reviewers read a copy of the pinned tree,** a Git worktree under `state/review_checkouts/<token>/` whose `HEAD` is the pinned parent commit (`isolated_checkout`), so I can go on editing while they read. The token comes from the task and the round, so a round that I join again keeps its copy. The host takes their files, briefs and lists of required files from the same tree. A file it cannot read there never counts as read, nor does one whose name contains U+FFFD, because that name can stand for another file.

**Only the staged index of my body can be read live,** in its own folder, and only against `HEAD` with no base named. This happens when the caller cannot leave the wait, as in a script or a managed update, or when no copy could be made. In the second case mail, a message to me, cannot end my wait either, and the result says `receptive_wait_unavailable`. The host compares the index with the pinned tree after reading the difference and again when the briefs are ready; for a commit it compares `HEAD` too. If something has moved, nobody is sent, and a commit's refusal (`review_subject_binding_mismatch`) is no outcome that I could commit over. If the copy of any other change cannot be made, the review stops before a reviewer is sent.

A review of my body also repeats the checks of the version and of new modules ("Commit preflight") on the pinned change; here they only warn. They see both names of a renamed file. If `HEAD` has left the pinned parent during a live reading, they answer `PREFLIGHT_UNAVAILABLE`.

If no base is named, `commit_reviewed` and `review_change` hash the staged index of my body with full object ids, fixed path prefixes and no colour, whatever Git's settings say. For any other change a setting such as `core.abbrev` can give the same change another `diff_sha`, and `diff.context` does so for the index too.

A second commit review of a checkout may start beside an open one only if every reviewer still open is recorded as reading the copy of its round, because then new staging changes nothing that they read. Otherwise the call joins its own open review or is refused with `REVIEWED_ATTEMPT_IN_PROGRESS`. In Cyber Pro it is not refused but sends no new reviewer; it names the open reviews, which can still be collected.

**How the reviewers' copy is made and removed,** so that nobody reads a half-made copy and none vanishes under a reader (`ouroboros/tools/review_checkout.py`, PERSISTENCE):

- Before Git starts, `checkout.json` says whose copy it is and that it is being written. Git registers it without files, and a second step fills it once from the pinned tree, without Git's `initializing` lock.
- In a managed container the repository and the copy need the same path as on the host, and Git's registrations are read only through the container's own files. Otherwise the copy is refused before anything is written.
- A half-made copy is never read, and only the registration its writer recorded is removed.
- Right before a removal the host looks again for readers and for my human's Keep. The writer must be proven ended: the host saw it end, or, on a Mac outside a managed container, the computer has been restarted since. Missing files prove nothing, and a later look that breaks off does not undo the proof.
- The button **Free** on the Storage page checks only the recorded owner and lock of the copy it shows, without asking Git, and the removal checks again.
- If Git no longer lists a copy, its files are removed only with this proof and a readable `.git` file whose target no longer exists; links above that target are followed, the target itself never.

**An answer needs its question.** The exact request is saved before the send, and its answer counts only once it is. If that saving failed, only the process that sent the request still knows its words: it saves them afterwards (`review_seat_outcome.ensure_producer_prompt`) and sends nothing again. The answer waits for this as long as the process lives or cannot be checked (`answer_awaits_its_prompt`); for a seat that was only reserved, this is the process that reserved the round. Once the process is dead, the seat is lost and the answer stays on disk unused. If the answer could not be saved either, only the seat registered in the live process shows that it is open. Before a seat is settled from disk, both texts are read back and must belong to this review.

**A settled answer to the same question is not paid for twice.** The question is the subject with what I ask about it: goal, scope, my questions and rebuttal, the review it follows (`since_review`) and my frames. With the panel and the review contract (DEVELOPMENT "Review pool and paid cycles") it makes the reuse key. For the same key a settled PASS or FAIL is given again at $0, and so is the advice of a round where only advisers sat and all answered; a round that ended otherwise is bought again. The guides, the texts that tell reviewers how to judge (§6.10 "Governance delivery"), are not part of the key, so editing one buys no new answer.

An open round comes first. For a change, `review_change` recognises it by the question and by the reviewers and effort I asked for. For my body's index with no base named, the same parent and tree count as the same difference, because Git can write it in several ways; a round with the same `diff_sha` is taken first. Naming `HEAD` there is another request, because a commit reviews only the index without a named base. A call that joins keeps the recorded panel, the way to each reviewer, the tests, frames and earlier dispute they were shown, and the copy.

For a change or an early look, the row of the round in `state/advisory_review.json` keeps the reuse key and who was asked for, with roles, effort and composition (`review_selection`), in a field of its own beside the votes. With it a paid round is found although its record is missing, and its reserved seats are collected. If today's list does not know a reviewer's handle, or an older record does not name the reviewers asked for, that does not prove that the round was another one.

When something is missing, nobody new is sent:

- If today's list of reviewers gives no panel, an open round proven to be the same is still collected.
- If a round that may have been paid cannot be told from this one, the refusal names the `review_status` call that shows it.
- If an open round provably asked others than this call does, but its record is damaged, only a settled answer to exactly this question is given.
- If this task has a settled review of exactly this question whose record cannot be read, nothing is bought, unless that review was never sent or `state/review_ledger/`, its archive included, holds another usable one.

The contributor lane of `scripts/run_external_review.py`, which maintainers use for a pull request, tests its OpenRouter key after this search and before it reserves seats. With purely local settings, its pool of keys serves only rows that name the built-in public OpenRouter.

### Change review on any root

**Which repository.** `review_change` reviews the repository I work in (`root=active_workspace`), unless I name my body (`root=system_repo`) or another folder that this task may read (`workspace_root`). It takes the change from the whole Git worktree the chosen folder belongs to (`ouroboros/tools/review_change_binding.py`), whose top must be that folder or one above it. Both must lie on this computer, or both in the managed container under the same path that the host uses. An address that would change on the way, such as one ending in a space, is refused, because the reviewers could then read a neighbouring folder. From an outside chat the call also needs a grant for the repository (otherwise `PRESENCE_RESOURCE_BLOCKED`). `/review` reads my body, so it works even when the room's folder is not available.

**What it leaves behind.** `review_change` writes a record and commits nothing. It runs no tests, so the record says `NOT_RUN` unless a run on the same files is attached later. A wrong argument, a folder outside any repository or an empty change is refused at $0 and leaves no record.

**Helpers.** Outside Cyber Pro a helper that may write can have two things reviewed, its own result and a repository whose top lies in the folder it was given to write in, and never the whole system. Cyber Pro lifts both limits. A read-only helper starts no review in any mode. A review gives a helper no right to approve or commit its work, and its parent still checks the work before taking it over.

**Which rules and which panel.** Whether the repository is my body (§6.10 "Governance delivery") decides the checklist and the rules for the panel; where the host cannot tell, I can say so with `treat_as_body`. The panel follows "Who sits on a panel" (`compose_review_panel`; `full_pool` if I name nobody), and an early look has none of these rules. A round in which only advisers sit, possible in Cyber Pro alone, ends without a verdict (`no_counted_reviewers`). A repeated call finds it by a key of its own (retry key), so that a counted round of the same change does not inherit its seats.

`commit_reviewed` chooses its panel by the same code before it stages anything (`commit_gate.compose_commit_panel`). The panel travels in the context of the call (`composed_review_pool`), so rounds that run at the same time each keep their own. If I repeat a call whose round is still open, a panel may be put together to find that round, but the reviewers recorded at its start stay.

**Effort, questions, landing.** With `reviewer_effort` I order an effort for this round; §7 "Review pool" says which rows follow it. My questions (`author_questions`) go word for word into every reviewer's brief and into the record. A FAIL here is advice and locks nothing. My body still lands through `commit_reviewed` (`vcs_commit_reviewed` is its older name), which asks a panel of its own, and another repository through ordinary Git.

**Where the rows are kept.** Each round about a commit, a change, a result or a skill has a row in `state/advisory_review.json`. For `review_change`, a result and a skill it is kept in the main data folder (`review_change_custody.review_state_root`), where a late reader or a successor finds it after a helper's folder is gone. Older rows in a helper's folder move there when that helper uses reviews again. The row of a commit stays in the data folder of the task that commits. If that is a folder of its own, its paid rounds are also noted in the main one (`note_paid_code_wave`), since the count must outlive the folder, and the count and the history read both.

If the reviewed folder is a copy that the host made, the row of a paid round also names the repository it came from (`review_budget_repo_key`). By it `code_review_allowance` shows how the one allowance ("Review stack") was spent, and an older version of me would count by it after a rollback. The allowance is read when a round is admitted and nothing is reserved, so rounds started together can exceed it. When it is spent, only a new round is refused (`NOT_DISPATCHED`, `review_cycles_exhausted`); open rounds are still collected, and saved answers still serve the same request at $0.
