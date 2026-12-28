# 6.10 Agent Core — How a Review Runs

I pay for a review in rounds, at most `OUROBOROS_REVIEW_MAX_CYCLES`, and read its answers again for free. Here: what a reviewer gets to read and what a late or lost answer means.

### Review delivery

**Three ways to reach a reviewer.** A **round** asks several reviewers at once, and each has a **seat** in it. The reviewer's row in the list of agents says how the request goes out (§7 "Review pool"):

- A **packet** seat is one request to a model API. The model has no tools, so it judges only what the request carries.
- A **native** seat is a model API that reads the subject itself, with read-only tools of the host.
- A **hosted** seat is one run of an outside agent in the engine, Claudexor, with tools of its own. It is recorded, cancelled and settled like any other delegated run (§6.9).

**No other reviewer steps in.** A failed route costs that seat its answer. The host never substitutes another model, agent or paid API: my human chooses who reads and who is paid. Only my human can replace a model or account, and only at a model API. The host asks the engine for the named model alone; the record says if an older engine cannot promise that.

A packet is sent at most twice in one round: again only after a failure that may pass, an empty answer or a refused form of the request. A question about a plan is as a rule sent once. An answer in the wrong form buys no second review. From a packet it counts as no answer. A native seat is asked once more, in the same conversation, for its verdict in the form. If none comes that counts, or it is clean although the first held findings that could not be counted, and always for an outside agent, my Light model, the small one for side work, as a rule tries once to put the words into the form.

**What a hosted reviewer may do.** Full access, the default, lets it try changes in a private copy. The engine must trust the project's folder; the copy does not confine the agent (DELEGATED_ADMISSION §3). If preparation fails, the seat gets no start or charge, never my folder or lesser rights. Edits and `.review-evidence/` are evidence only. A receipt of saves and gaps lets the copy go unless it may still be used, my human chose Keep or the start's fate is unknown. The answer does not wait for the deletion of its files, unless the host cannot move the copy away.

**Git writes shared and private copies**, plans included, without a `read-tree` timeout: busy disks slow healthy writes. On macOS each starts, where it can, as a clone of the repository's ready copy (§6.3 "Snapshots, capture and disposition"). Stop, Wrap up or spent task or seat time stops the writer and its children. After a minute the host reports once. `review_copy_write_ended` in `logs/events.jsonl`: total `seconds`, `write_seconds` from the look for a ready copy to Git's last write, waits included (empty if unstarted), `cloned` (it started as a clone), `workers` (empty for Git's choice). Registration waits up to 300 s from the first lock attempt after copying, 20 s for a timed seat.

Code: `review_execution.py`, `review_checking.py` (the copies), `review_thread_continuity.py` (questions about a plan).

### Governance delivery

**The rules that judge a change** come from the running checkout: a candidate cannot set its own rules. Files that a hosted or native reviewer opens in the reviewed tree can already show the change. For my body each reviewer gets:

1. **Always whole:** BIBLE, the key invariants (§10), the removals my human has accepted (`docs/CHECKLISTS_ARCHIVE.md`) and the parts of CHECKLISTS for this review.
2. **Chosen by the change:** the review protocol, the smallest sections of DEVELOPMENT that name a touched file and, for `web/` or other texts that people read, DESIGN or its principles.
3. **As a map:** ARCHITECTURE. A packet also carries its smallest sections that name a touched file.

Items 2 and 3 share a fifth of what the window holds beside the answer; a packet with room left gets more. The brief names the matched pieces that found no room. A seat with tools opens what it needs. One without tools judges by what it did get, and the gap is no finding against the change.

A change of another repository gets the general checklist and a map of that repository's own documents. A skill gets its checklist, BIBLE and the chapters and contracts that bind it.

**Is this repository my body?** Git decides: my body is, among others, the running folder, its worktrees and copies that fetch from this installation, its update source or its `origin`. If Git cannot tell, the answer is as a rule `unknown`, and `treat_as_body` lets me raise it to my body. What was recognised as my body stays so.

Code: `tools/governance_context.py`, `tools/book_matches.py` (which sections match), `review_body_fact.py`, `review_words.py` (texts that people read).

### The coupling question

**Two questions, one brief.** Part 1 (`triad`) asks about the change itself. Part 2 (`scope`), the coupling question, asks how the change fits everything around it (CHECKLISTS "Coupling questions"). The answers are recorded apart.

| Seat | What it is asked | Form of the answer |
|---|---|---|
| packet | Part 1 | a list of findings |
| native or hosted | both parts | one object, `{change, change_clean, coupling}` |
| a `coupling_only` critic of `review_change`, never a packet row | Part 2, never counted | the same object with `coupling` alone, or a list |

**How many must answer** follows from the counted reviewers chosen for the round: one of one, both of two, two of three or more. Advisers do not count. A seat counts once, and a usable answer to one part is enough for that. A seat that was never sent or gave no answer still belongs to the number, so a PASS gets no easier when reviewers fail. With too few answers the round is `QUORUM_FAILED`, and I ask others or go on and say what was not reviewed. For Part 2 one usable answer is enough. Without one a review of a change ends as `NOT_PERFORMED`, so packet seats alone never give a PASS.

**What a reviewer sees.** A brief about a change carries my intention, my human's words, my replies to earlier findings and the history of the reviews. A packet also carries the diff and the whole text of the touched files as the reviewed tree holds them. For some files, such as one that is binary, larger than 1 MiB or named like a store of credentials, only a line stands there, but the diff still has the changed lines of a text file. If the diff is too large, a seat with tools gets it as a file.

**What has to be read whole** is listed for a change of my body: touched prompts and protected files, the whole of a touched family such as the Git operations, and, if one of the two is touched, both files that hold the version or a limit that the browser repeats. Whoever changes this list raises `SCOPE_REQUIRED_SOURCES_POLICY`, or old answers are reused. What was really read is only noted: it changes no answer or count and stops no commit.

Code: `tools/parallel_review.py`, `tools/review_brief_coupling.py` (Part 2), `tools/review_admission.py`, `tools/review_file_pack.py` (touched files), `tools/scope_required_sources.py` (what must be read).

### Prompt size, density and windows

The packet of a commit, a change or a plan holds at most `REVIEW_PROMPT_TOKEN_BUDGET` estimated tokens, and less if the windows of its readers are smaller. The host counts four characters as one token and corrects this by what it has measured on the seat's route, or by a careful guess. Before the packet of a commit or a change loses whole files or is refused, the host may send a paid sample of it, at most 80,000 characters, to each seat for which it seems too large and which has no fresh measurement.

Without evidence about its window a row at a model API is as a rule taken to have a million tokens, because too low a guess would cancel a review that fits.

Code: `tools/review_helpers.py`, `reviewer_window.py`, `tools/scope_window.py`, `context_anchor.py` (my own conversation).

### Guaranteed-fit ladder

One packet serves all seats without tools in a review of a change. If it is too large, it is cut in this order: first lists of test runs, the history of other checkouts and optional evidence get shorter, then the full text of the touched files leaves, then the unchanged lines around each change. Every file name and changed line stays, and the packet names what was left out.

A seat with a smaller window gets it all the same and may fail alone. If the packet still does not fit enough counted reviewers, it is not sent. The round goes on if enough counted seats with tools remain. Otherwise nobody is asked, and I divide the change, because a review is not weakened to fit (BIBLE P3 "Immune Integrity"). A managed update cannot be divided, so it needs seats with tools or larger windows.

Code: `tools/review_admission.py`.

### Native tool-round episode

**A native seat reads for itself.** The model asks for tools and the host runs them, until the model gives its final answer. It may read my files and my saved data, and what it opens, pictures included, goes to its provider. It has no network, no shell and no way to change anything. None of its tools draws a page or plays a sound, so it is told to answer "not seen" for what only a person could see or hear.

**How much it reads is its own judgment.** No number of requests or characters ends the episode, because a count would replace that judgment (BIBLE P13 "Emergence"). Deadline, budget and the provider's limits hold for each request. The host cuts only an oversized answer of a tool; otherwise only the seat shortens its view.

If its text no longer fits, or the last answer is empty or cut off, the episode as a rule ends without a verdict, whatever was paid. Only `/review` delivers its latest draft, marked as incomplete, when time, money or an unusable last answer ended it.

Code: `review_native_episode.py`, `review_native_images.py`, `loop_tool_execution.py` (time limits of its tools).

### Reading, leaving and resuming a review

**Reading is free.** A review returns a `review_reference`. `review_change(read=true)` with it gives back the saved answers at $0 and sends nothing. Without `read` the same call may send a saved start or pay my Light model. The answers of a commit review I collect with `commit_reviewed`, of a skill with `skill_review`, of a plan with `plan_task`. A Continue may decide on the commit review of the earlier task and conclude its code reviews (`author_conclusion`); the others it can only read.

**A stopped reviewer can go on.** If an outside agent stopped before its answer and the engine can resume it, my review as a rule offers me the seat, and I choose it with `continue_seats`. It goes on with the same question in the same round, in what is left of its original time. If its folder was registered with the engine, it needs that registration: after `registration_released` only a fresh review can ask again. It keeps a copy it could write in; anything else it reads must be exactly what it read before. One choice starts one run at most. If my choice is saved but nothing was sent, the answer is `decided_unsent`; I repeat the call, which goes on or offers the seat again while its time lasts.

**I need not wait.** As a rule a message to me ends the wait. With `wake_on` I name a task, a run, a counted reviewer or a time to wait for; Pause, Stop, a word of my human, a helper's letter and a run's question then still wake me. No message ends the wait for a reviewer that reads the live files of my body, or for the review of my whole body. Being woken is not having read: an outcome counts as received only once the text that shows it is saved with my transcript. If I answer in plain text while a review I left is open, I return as a rule to the wait, until I complete explicitly.

**A restart** loses a reviewer still answering at a model API. A run at the engine as a rule goes on (§9 "Restart and retention").

Code: `review_continuation.py`, `review_waiting.py`, `owner_wait.py`.

### Paid stamp and owner custody

**One round counts as one paid review.** The host writes a paid stamp on the row of the round in `state/advisory_review.json`, once for the whole panel, right before the first request that can reach a reviewer. If it cannot be written, no reviewer is asked, because after a crash no record would know of the money and the round could be bought again. A round refused before the stamp does not count, one that crashes after it does. The stamp proves neither that a request arrived nor what it cost. Questions about a plan and `/review` get no stamp. A commit writes its review record only when its call stops waiting, so a missing record does not prove that nobody was paid.

**For a hosted seat** the exact request is saved first, then the stamp, then the request goes out. Right before the engine creates the run the host looks once more at Stop, Pause, Restart, the time and, where credits are used, the money.

**Who may close a seat.** The row names the process that owns each seat. While that process lives, no other declares its seats lost, because time alone proves nothing. When it is proven dead, saved answers are kept, a start at the engine stays open to be collected, and a reviewer that ran in the dead process is lost. Any other seat whose fate is unknown is `custody_lost` and never sent again. Neither a death nor a late answer changes a settled verdict.

Code: `review_dispatch.py`, `physical_attempt_context.py`, `review_owner_custody.py`, `scripts/run_external_review.py`.

### The bill of a review

**Who pays.** The bill follows the run and the task that sent it, never the reader. A finished run keeps its bill even when the reviewer failed or was cancelled.

A price is `measured`, `subscription` or `unknown`, and unknown is not $0:

| What happened to a seat without an answer | Cost |
|---|---|
| still at work | not known yet |
| unsent (§6.9, `not_dispatched`) | $0 once confirmed |
| the engine refused a claimed start (§6.9) | unknown |
| the host stopped a native seat's request with credits before the engine created it | nothing for that request |

**Silence is neither a PASS nor an objection.** If a result's review ended without a verdict when its task delivers, the task shows `DEGRADED`; if I finished before the verdict, `awaiting`, and later only a PASS of exactly what I delivered is written there; anything else reaches me as a mark in the room.

Code: `review_state_custody.py`, `review_price.py`. The ledger: `docs/USAGE_STORE.md`.

### Physical custody

**The request belongs to the review, not to the call that waits for it.** Mail or a wake time ends only my wait; the reviewers stay at work, and a later call finds them without buying them twice.

**Stop and Pause are read once more right before the send.** A Stop also asks the engine to cancel a reviewer's run (§6.9 "Ending a run"). A seat that had not started when a Pause came is refused, also after Resume, while one that had started finishes its check. Only a reviewer that I continue keeps its unsent start.

**A request to a model API without a final reply** may have been paid. So it is lost to this round: it is not sent again, and no other provider is paid in its place. Only a new round brings another opinion.

Code: `review_custody.py`, `review_operation.py`, `review_wave.py`, `review_pause.py`, `review_session_custody.py`, `review_session_preparation.py`, `review_live_join.py`.

### Late completion and typed refusals

**What counts as a vote.** A vote is read only from an answer that is, as a whole, the form that was asked for; a bare list from a seat asked both parts answers Part 1. Any other text is the reviewer's words: unless the form still follows or my Light model reads a verdict from the text, it counts neither for nor against the change, but I get it to weigh. If such words of a counted reviewer hold a critical finding as a row of the form, the round forms no PASS. A PASS of a seat needs every question answered; one FAIL among them fails the seat. The outcome is saved once and never scored again, because parsing an answer twice could give two verdicts.

If an outside agent wrote its findings first and its last message is no complete all-clear, my Light model as a rule reads both, so that the last message does not hide a blocker. For a plan or a report only the last message is read.

**A seat without an answer** names its case. `in_flight`: it still works or can still be looked up. `review_outcome_unread`: its saved outcome cannot be read now. `process_local_review_worker_lost`, `interrupted`, `review_run_cancelled`: it is over without a vote. `delegated_start_unrequested`: it is proven unsent and cost $0.

**A paid review reaches me after its author is gone.** About every five minutes the host collects the saved answers at $0 and puts what I have not received as a mark into the room the work came from or, if none is proved, under `memory_read(room_id='late_reviews')`.

Some late answers still reach nobody (issue #5255): those of a round without a task, of some rounds kept only in a task's own folder, of rows already shortened, and of an engine on another computer. A round whose task has a Continue that never started can wait forever.

Code: `review_seat_outcome.py`, `review_verdict_extraction.py`, `late_review_marks.py`.

### Session identity

Which model, agent and account answered is read from the last attempt in the run's own record (`final/telemetry.yaml`), because the engine may have changed any of them on the way. What that record does not say stays unknown. A difference from what I asked for is noted on the seat and changes no count. Only the review script for contributors as a rule treats such evidence, or a model that cannot be verified, as incomplete.

Code: `gateways/claudexor_identity.py`.

### Review ledger record

**A round keeps one record,** `state/review_ledger/<record_id>.json`: the subject, for each seat what was asked for and what answered, the answers, the verdict, my decision, the commits that landed under it, the tests and the cost.

| Verdict | When |
|---|---|
| `PASS` | enough counted reviewers answered, each question has its usable answers, and none of them found anything critical |
| `FAIL` | enough of them answered, and one found something critical |
| `QUORUM_FAILED` | too few of those chosen answered |
| `NOT_PERFORMED` | the round is open or was stopped, a question lacks its answers, words without a verdict hold a critical finding, only advisers sat, or no verdict was asked for |
| `NOT_DISPATCHED` | the send was refused, or no counted reviewer was sent; an adviser may have been |

While a counted seat is open, too few have answered or Part 2 has no answer, a critical finding stands in the record but does not make the verdict `FAIL`.

**My decision is no verdict.** If I go on over a finding, that is saved apart from the verdict. The verdict permits and blocks no commit, but outside Cyber Pro I must first have received every saved answer. A staged replacement of a skill is activated only with the settled record of its review (§13).

**What a reader sees.** The Reviews pages show the saved words of each answer, with secrets masked.

**One history per task.** All its reviews except plans, with those of the tasks it continues, form one history, and the next code review is shown it. With `compact_context.review_notes` I can put a short note in the place of a decision, in my own view and in the briefs of later reviews, and take it back; the note closes nothing and changes no verdict. A change counts as finished only by a recorded fact: a completed merge, a commit that landed (for a candidate of my body, once it is adopted) or my own word (`author_conclusion`), and not while I hold a finding `partial` or `deferred`. In an emergency cut of my context, reviews of finished work shrink to their decisions before my human's words give way (§6.6).

Code: `review_ledger.py`, `gateway/task_reviews.py`, `review_projection.py` (the pages), `review_history.py`, `review_history_brief.py` (what the next round sees), `review_history_view.py`, `review_resident_rows.py` (my context), `review_doctrine.py` (when a change is finished), `tools/plan_review_artifacts.py`.
