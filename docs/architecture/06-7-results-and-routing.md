# 6.7 Agent Core — Results & Routing

Results are reviewed and kept, and with `start_task` and `tell_task` I reach other works.

**The course of one work.** `start_task` saves the request, and the queue admits the work or refuses it with a letter to me. When I finish, reviewers may judge the result. The host then records it, delivers the answer where one is due and saves what the work changed as files (§5.1 "From the final answer to Done"). My human's Stop is in §5.1 "Cancellation", what is kept after a task in §6.14.

### Owner routing verbs

With these tools I start work and address it. `start_task` starts a separate work, `tell_task` sends a note to a live one, and `move_to_project` moves the work that calls it; its folder changes only when it next starts from the queue. A helper normally has only `forward_to_worker`, which writes to another task.

**`Queued`** confirms only that `start_task` saved a start or `tell_task` saved a note. Neither waits for work to begin or a note to arrive or be read. If I get another round, `[SENT_ACTS]` reports admission or delivery once. A refusal or unknown outcome usually brings a letter to me, to my tree's root or, when both have ended, to the room of my human's work. The host never repeats an unclear start because that would create a second task. My human sees a refused start they requested or a refused note quoting them under their message or in a System row. A successful `arrival` handover confirms a separate write.

**Which message a new work answers.** As a rule it answers the message that the current work answers. A root that my human's message started may, unless it serves an outside chat, choose another original message of theirs that it holds (`owner_source`). Work declared with `mine=true` answers no message and draws on the allowance of my own time. `start_task` always makes a separate work, even from a message that has already started one; only Continue gives a work a successor (§6.8). The message goes along with its words and files, and a file that could not be copied is named.

**Which room and folder it gets.** By default it asks for the Project that the starting work belongs to: the one that the nearest binding of the work, its parent or its root names, else the one that has the id it runs under; admission settles the real room. An id that no Project has, such as one taken from a folder, is not passed on: the new work then starts as one from Main does, with the id and the notes of the folder it names, or on my own repository if it names none. A `workspace_root` that names my own repository exactly is work on my body. Any other folder inside my repository or my data, or one that contains either, is refused, but only at admission, so the tool still answers `Queued`. If a Project has no folder, the named one as a rule becomes its folder for later work.

**Work begun from an outside chat** must say with `destination` whom it serves, and there is no default. `place` is work for that chat and may as a rule post there. `owner` is private work of my human, allowed only by their answer to a private question of mine, which `owner_quote` names; it never speaks in that chat. My turns there can read and stop both.

Code: `tools/control_routing.py`, `promotion_intent.py`, `supervisor/steering.py` (the letter), `presence_delivery.py` (a skill's message that failed).

### Notes and Replies between works

Any independent work can send a note to any other that still takes mail, whichever chat it began in. Every note is signed by the host with the task that wrote it, and no argument of a tool can make it look like one from my human. The signature grants nothing.

**Quoted words and my own.** `tell_task` can carry my human's messages word for word, if this work holds them or may read them; an answer to a question card can be quoted only by the work that received it. Anything else is refused (`QUOTE_NOT_HELD`). The right to quote is checked again when the reader takes the note: a message is not delivered if its account in an outside chat no longer counts as my human's. The text around the quotes is mine, neither my human's order nor a change of the reader's assignment. Nobody owes a reply to a note.

**`forward_to_worker`** carries at most 8,000 characters. A helper below me reads it as a message of the work above it, another task of the tree as a peer's contribution, and an independent root as a signed note. The tool's answer never says that the message was read. Mail nobody read stays in the recipient's result.

Code: `tools/control_relay.py`, `note_signature.py`, `owner_relay.py`.

### My human's words, Replies and clicks

A Reply is my human's answer written under one message or card. A work keeps the messages it holds and the Replies it can still answer on its own record, so they survive a Pause, a restart and a Continue.

**A direct Reply gets one answer,** with `send_user_message(reply_to_relay=…)`, in the room where my human wrote. Until then an ordinary finish of a root whose chat people see is held (`work_reply_open`); my own stop and a forced ending do not wait. The answer is saved before it is sent. If it cannot be saved, nothing is sent and the Reply stays open.

**My human's words reach the whole tree.** When a running work receives them, the host mails them, as a rule at once, word for word and dated, to every unfinished helper below it. They outrank the helper's assignment and ask it for no reply. The host offers them also to the open delegated runs that are not reviews; a run that takes no input while it works gets them with its next continuation.

**A click on a card is my human's act, but its label is not their words.** I see the chosen option as text of whoever wrote the card, and only what my human typed as theirs. A tool that needs their consent can cite a click without typed words by the complete label or by its address, and the host checks that exactly this was chosen.

Code: `answer_facts.py`, `owner_words.py`.

### What I know of other live work

With `update_focus` an independent work tells my human and other roots what it is doing in up to 280 characters. Its line is marked as model-authored and gives no orders. Unless I am a helper I see other live works, their rooms, states, open questions and focus. The list reads bindings together, then room names (§6.15). It names gaps. Later `[INDEPENDENT_ROOTS]` notes report only changes.

Draft P1 exception (requires maintainer approval). Before measuring Main's next request, `focus_recovery.py` may replace four consecutive successful focus-only tool turns with one host row through `context_renewal.publish_reclaimed_transcript`, emitting a `focus_recovery` checkpoint event and saving the working checkpoint. It requires a verified task checkpoint, lists every written focus text (collapsing consecutive duplicates, JSON-quoted as data), reports that all calls returned `ok` and includes any non-standard `ok` result text verbatim, and keeps the previous mixed turn and all tool schemas. Visible prose, other arrivals, uncertain records, known waits (`sleep`, `wait`, `wait_task`, `wait_tasks`, `await_messages`, `delegate_wait` anywhere in the previous mixed turn), running children and open delegated runs prevent replacement. The task result's `focus_recovery` field holds the checkpoint reference and round identity and limits this to once per task, even across resume. No automatic pause (task-only pause escalation after a second streak is follow-up work). Authored notes and exposure checks (§6.15) are unchanged.

My human's turn and a wake also get hints for choosing a target: in Main the Projects, live roots, recent messages and works, in a Project only its own roots. Code picks no target from these lists.

Code: `live_works.py`, `peer_roster.py`.

### Reasoning effort, and what a room's choice reaches

**Who decides my level.** A level written in the name of a Cursor or Antigravity model wins in every mode. Next comes the level my human pinned on a row of the roster or on a task, then the request of the caller, moved into the bounds `OUROBOROS_EFFORT_MIN` and `OUROBOROS_EFFORT_MAX`. In Cyber Pro a request beats the pin and the bounds.

**Where work starts.** Main and ordinary roots start at `OUROBOROS_EFFORT_TASK` or the Project's own choice, which the bounds do not move. A helper without a level of its own starts at the level of the work that delegates it, inside the bounds. Reviewers, Evolution, wakes and my answers in outside chats start at the upper bound, unless a level is set for them. Outside Cyber Pro a level that I pass to `start_task` or a schedule is ignored, and the answer says so, because this level is my human's choice. For the same reason `switch_model` outside Cyber Pro does not change the level of Main or an ordinary root at work, only that of a helper, Evolution or a wake, inside the bounds and if my human has not pinned it.

**What a room's choice reaches.** Work reads the Context and the Effort of its room when it starts, work for an outside chat those of Main, and keeps both until it ends, also through a Pause or a restart. A review or delegated run that it starts reads the room's effort bounds of that moment. The choice of Subagents is read live, so a change reaches ordinary running work at once (exceptions: §6.3).

Code: `settings_scales.py`, `supervisor_route.py`, `agent_dispatch.py`.

### Checks that I run and record

`verify_and_record` runs a check and saves a receipt, which a review and the last check before delivery can read. The command passes the same guards as any command of mine, because a check that changed a protected file and then recorded a pass would vouch for the change.

`recorded:` means that the command ended with 0 and gave the expected result, if one was named; otherwise the reply says `FAIL:`. `DECLARED` states that no machine check exists. An expectation that nothing can be compared with is refused before the check runs, because a pass would only say that the command ended with 0.

If saving the receipt cannot be confirmed, the call is an error (`receipt_custody_failed`), although the check may have run: I read the receipts before I repeat it. If nobody can tell whether a check in a container finished, the receipt says `check_unconfirmed` and counts as no examination. `timed_out` does not prove that the process has ended.

Code: `tools/verify.py`; the receipts are in `task_results/artifacts/<task_id>/verification_receipts.jsonl`.

### Result review

`review_change(subject="result")` asks reviewers one question about what a task produced: does it do what was asked? They judge the method only where my human's own words or choice fixed one. Their rules are in `docs/CHECKLISTS.md` "Result Review Checklist"; how a review runs is in §6.10.

**Who starts it** (`OUROBOROS_TASK_REVIEW_MODE`):

- **Auto**, the default: the host starts none by itself. I ask when another mind could change what I deliver, or when my human wants one.
- **Off** refuses the call for everybody, in Cyber Pro too. Reviews of changes stay available.
- **Required:** the host checks a root's answer before it goes out and, as a rule, wants a review if something was produced. It collects a running review or asks the whole pool once; a settled review of an earlier version counts, so nothing is bought twice. My own stop and an ending forced by a limit buy no review.

**What the reviewers see.** The host freezes the request, claims, my human's words, my reply, what the task produced, recorded checks and marks in force. It names gaps, including late reviews whose sources stay on another drive. Open objections to the plan and my call trace stay out. Files I received and mere promises do not count as produced. A remote engine gets the subject, its named copies and, if the task changed a Git project, a copy of that project.

**How a round is decided.** It has a verdict once no reviewer is still at work and enough have answered: the only one, both of two, or any two of more. The verdict is FAIL if one of them says FAIL, otherwise PASS. A reviewer whose call failed, or whose answer holds no readable verdict, has not answered, and advisers from outside the pool are heard but not counted. A helper's review of its own result never counts for the task that started it.

**What I am shown.** In Auto and Required the host shows me once the outcome of the review it uses, a PASS too, unless I have it whole, and holds the answer until my next finish. If I then finish with the same result, the review holds nothing more. If I revise it, the new version goes out with the earlier review beside it; after anything but a PASS I see the findings again, a limited number of times. The host also asks me once whether words that the reviewers did not see change what was asked.

**A running review** is awaited. New mail or a wake time ends only my wait, not the review; a Pause also refuses the calls not yet sent. If I do not want to wait, I finish with a rationale, and as a root I also pass `pending_review=finish`.

**No review holds an answer for ever.** The answer goes out without an owed review that has not begun when the time kept back before the deadline has begun, when the request is refused before a round exists, or, after I was told once, when the allowance or the money is spent. My human then sees Done with warnings. What I say in a turn of an outside chat is never held for a review, although under Required the host still buys one that is owed.

Code: `tools/review_result.py`, `result_material.py` (what counts as produced), `review_pause.py`, `tools/owner_delivery.py`.

### What a review costs

A repeated request gets its answer at $0 if a verdict exists and nothing it rested on has changed. The paid result reviews of a root and all its helpers share `OUROBOROS_REVIEW_MAX_CYCLES`, two by default, counted apart from code reviews. The count reserves no place, so several requests at once can go over it. Outside Cyber Pro only my human raises it. If the count cannot be read, the review is not refused.

The price of a reviewer is the median cost of its last fully billed reviews. Reviews of results are not in these prices; what one has cost is in its answer (`wave_cost`). "cost unknown" never means free.

Code: `review_price.py`.

### What a review means for the ending

**The review that counts** is recorded with the hash of the result I deliver. When the answer or what it rests on changes, the earlier reviews are marked as superseded. A superseded PASS approves nothing, because its reviewers did not see this answer; a superseded FAIL still counts until a newer review replaces it. A PASS on a result never lets a commit through (§6.4).

**My acceptance is no verdict.** If there is a review and I finish without a PASS on this answer, the host as a rule records my own acceptance, with what I had read. It holds for this answer only:

| Reason | What I knew when I finished | The card, if nothing else changes it |
|---|---|---|
| `author_finish` | a FAIL, or that no verdict formed | Done with warnings |
| `author_finish_pending` | no verdict yet | Done with warnings |
| `previous_revision_accepted` | a PASS on an earlier version | Done |

Without an acceptance the reviewers' verdict decides, and a FAIL reads Failed. A review that ends after its task is advice, starts no turn and as a rule waits as a mark in the room. Only a late PASS on exactly the delivered result withdraws the warning that the review was unfinished. The card calls an answer sent only on the sender's own receipt. Otherwise sending is not confirmed, which does not mean that it failed.

Code: `late_review_marks.py`, `project_completion_facts.py`.

### Words that arrive while I finish

**The host itself knows which of my human's words I have read,** because it notes which ones each request carried. Later words of theirs to this work, or of a task above mine, hold the answer, and I get a round to read them before I answer again. If a limit has ended the work and no round is left, the host says beside the answer that they were not read. A held answer is not lost: the host keeps the latest one, and I can choose it again by its `answer_sha256`.

**A stop that I choose closes the tree.** When I stop a root whose work is unfinished, the host first makes the queue refuse new helpers under it and counts my human's words that arrive; helpers already at work go on. If none came, the root is sealed and takes no further words, notes or Hurry (§5.1). If some came, my stop is dropped and I decide anew. If the supervisor does not answer, unread words of my human still hold my answer; without them it goes out after about twenty seconds, forty at most, marked `admission_released=False`; the root may then stay sealed until its end. An ordinary finish, a helper's stop and an ending forced by a limit request no seal.

Code: `delivery_seal.py`, `loop.py`, `supervisor/queue_transitions.py`.

### What a task changed: the capture

When a task that may write in a Git workspace ends, as a rule also by a Stop, the host compares the folder with the commit recorded at its admission and saves the difference as a patch with a manifest. A turn of a conversation gets none. If that commit is gone, or a file that belongs to the patch cannot be read, the capture fails and the folder stays in place. A capture does not prove who made a change. A folder without Git gives only its registered outputs and a list of them, so what a task changed there cannot be undone as a whole. On a disk that can share blocks (macOS, some Linux), a patch or ZIP equal to that of another task of the same Project as a rule takes the space once. Each result still has its own whole file, and the space comes back when the last of them is removed.

**What is left out.** New binary files and large files lie whole beside the patch. Of the files not yet added to Git, the host leaves out with a reason, among others, tools' own folders such as `node_modules`, temporary files, a folder with its own Git repository and, outside Cyber Pro, environment files and files that begin with a private key. New files that Git ignores are as a rule missing even from the manifest, so if a result lacks a file, I check the ignore rules first. The answer of an apply names what was left out, and my human's card at most 50 entries of it. The commit of a delegated run in its own private copy also holds an environment file or a key that Git does not ignore.

**Applying.** While the outcome of an apply or the end of a run that works in a helper's copy is unknown, a new capture is owed: the result cannot be applied and the copy is not removed. One gap remains: if several tasks share a folder, the capture of one that ended earlier can hold changes that later work made.

**My decision on a helper's result** counts for exactly that result. If its answer, status or files change, it is undecided again. After Continue the successor may decide the finished results of its predecessor's helpers.

**Local checkpoints.** When a tree has come to rest, the host tries to commit all that is uncommitted, my human's edits too, only in the Projects under `OUROBOROS_SUBAGENT_PROJECTS_ROOT` where its helpers could write. Outside Cyber Pro it leaves out environment files and files that begin with a private key; in Cyber Pro environment files are committed and a key is only reported.

Code: `workspace_patch_capture.py`, `workspace_patch_rules.py` (what stays out), `headless.py` (which capture is current), `history_retention.py`, `supervisor/events_coop_checkpoint.py`.
