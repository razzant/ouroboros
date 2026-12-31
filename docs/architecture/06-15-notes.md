# 6.15 Agent Core — Projects & Notes

Projects (`start_task`, `move_to_project`), my notes (`knowledge_write`), agenda (`update_scratchpad`), folds (`compact_context`), old chat (`chat_history`).

§10 "Words used here" explains words such as room, root, focus and wake. §6.11 covers what my memory shows by itself.

### Project registry and lease

A Project has one room with its own chat, journal, workpad, knowledge and usually a folder. The registry keeps its name, room, folder and lifecycle (`active`, `deleting` or `tombstoned`). I can close and reopen it. New work reopens it too. Closing stops delivery of late skill results addressed before the close.

Strict batches and addressed summaries need valid, unique ids and chats throughout but check only matched routes. Display skips bad rows. Read marks need the registry and unique pairs for the rooms in question, not launch routes. For stable pages, `project_pages.py` reads dates and revisions together, reports registry completeness in `complete`, and rejects keys after registry, order or history-coverage changes (CLIENT_CONTRACT §6).

**Choosing a folder.** A work can specify `workspace_root` or opt out with `workspace="none"`. Until the Project has a choice, it adopts a named folder unless temporary, or the first `start_task` with neither option creates one with an empty Git repository. A recorded No folder gives each task its own temporary area unless it works on my repository. A `source` sets the Project folder even after No folder. `manage_project_folder` diagnoses problems, attaches an existing folder or records No folder. It creates and moves nothing and never replaces a usable folder. Clones avoid all registered folders, even those of deleted Projects.

**By folder.** `project_folders.py` reads JSON for the nearest open room. The terminal offers ties; a first folder note lands in Main on ties or misses. A saved key or explicit room bypasses lookup. Expand service links up to a mapping, then use pinned reads. Unknown identity stops lookup. `project_admission.py` checks ordered exact claims, closed too, at preparation and enqueue.

**Background trees take turns in the same real folder** across rooms. The later root queues with its reason in `lane_wait`. Read-only helpers never wait for a folder. A helper that writes can queue without a stated reason. Other trees run together even across dependencies. This orders starts without locking files.

- A conversation turn neither waits for nor holds the folder. Once it goes to the background, later trees wait for it unless it sleeps, and it waits for delegated runs that write there.
- Nested folders count separately.
- A root switching to my serving checkout after it starts is exempt (`in_place` in Cyber Pro).

**Sleep and Pause.** A root sleeping warm keeps its process and folder. Cold sleep releases the folder, as does a Pause or money limit that ends the process, and another tree may write before I return (§6.8). Through cold sleep an engine run for a Project root or a write-capable helper running, queued or asleep keeps it; one that a Pause, limit or app stop parked does not. A running helper keeps the folder it writes in place even after its root ended. A delegated run that writes it directly (§6.3), or a start of one not yet answered, keeps it for its author's tree until its end is proven, even after a Pause or the author's end. While my installation's records of such runs cannot be read, no work that needs a folder starts; those of a separate drive hold only the work paid from it. Sleep is refused when the awaited task queues for the folder the sleeper would keep or its own delegated run writes. This misses a folder held only by a helper, so two trees can wait for each other until one wakes or stops. A Stop during sleep usually saves the task's last text and folder changes (possibly another work's) with its result or says why it couldn't.

**Deleting** through the app (`POST /api/projects/{project_id}/delete`, unavailable to my tools) bars new work, ends even waiting and sleeping work and leaves a tombstone. Until all work ends the host retries, with the reason in `delete_error` while `deleting`. History, folder and memory stay. Reusing the name inherits no notes.

**Bindings** in `state/current.sqlite` place a task by its entry, ancestors, then admitted Project chat. For question detail `RoomResolver.for_tasks` reads just those links and bindings together, then checks the selected route. Grouping can borrow a missing child's parent; indexed reads use each row's own links and one map for selection and membership. Strict read failures keep answers owed, never reroute to Main, delay deletion, bar starts and implicit chronicle writes and leave plan gaps. Retries keep the admitted row as folders can change.

One opening can lead to several Projects. `select_bindings` returns matches in insertion order without text; `select_in` shares a snapshot, closed before decoding. Neither returns a whole map. Only dialogue resolves partial addresses. History accepts string room numbers; placement needs integers. Older writes mark changed keys for repair (PERSISTENCE). `project_activity` keeps proven ids beside malformed ones. Summaries omit unproved activity.

Code: `projects_registry.py`, `project_pages.py`, `project_routing_reads.py` (§6.7), `project_folder.py`, `project_lease.py` (the turns), `store_bindings.py`, `store_binding_rows.py`, `binding_keys.py`, `store_binding_index.py`.

### Work of a Project after a restart

A saved task that had not begun starts only if its record proves this, and proves its Project or that it had none. One that had begun goes on, as a rule, from its saved point (§6.8 "Saved working state and application stops"). Otherwise it is held:

- `project_assignment_unproven`: the Project is not proved. The task waits for a move to a Project, a Stop or its deadline.
- `project_dispatch_unconfirmed`: an earlier start cannot be ruled out. Neither a move nor the deadline ends this wait, but a Stop does.
- If the registry, the bindings or the folder cannot be read, the host checks again on its own. If the Project on the task's record is deleted, gone or not the same one, the task ends as failed, and its result says what differs.

A task can carry an id that no Project had when it was admitted, for example one taken from its folder. A Project registered under that id later neither ends the task nor takes it in: after a restart, a crash of its worker or a released hold the task goes on in its own chat and folder. The two share what is kept under the id, such as the Project's memory, and deleting the Project ends the task too. A helper that the task schedules later, or a work that it starts without naming a Project, is new work and is admitted to the Project.

Work that a Quit or a crash left in the queue starts only after Resume, except what slept cold (§9). Resume lifts none of these holds, and its answer names the one that stands.

Code: `project_admission.py`, `supervisor/task_admission.py`, `supervisor/queue_timeouts.py`.

### Project placement

`move_to_project` and my human's button for turning a work into a Project are one operation. It moves one task; a later Continue follows, and earlier episodes stay where they were. A task already bound to a Project stays in it, and a name in the request then renames that Project. `move_to_project` moves only its caller, which cannot be a helper. The button may ask the Light model once for a name; without one the work stays in Main and a brief notice says so.

Messages, journal, workpad and knowledge follow once the move is made, not when it is only requested. The folder does not: running work stays in its folder until it starts again. A root that sleeps warm wakes in its old folder too, and so does a root of a Project for which the engine still holds a run. Work for which a folder or, in a Project, `workspace="none"` was chosen, or that has a candidate of my body, keeps that; work on my body that has no candidate yet goes to the Project's folder, if any, at its next start. If the folder of the new Project is missing, a background root that needs it waits in the queue, and `manage_project_folder` and the app's folder dialog name such roots, up to 20.

Helpers that exist keep the folder and the Project memory they started with, but their messages follow the root. A helper whose Project changed while it was being prepared is refused (`project_routing_fence_changed`), and I schedule it again.

Code: `project_placement.py`.

### Memory of a Project

The **journal** holds dated milestones, the **workpad** one text. Identity, world map and scratchpad span all Projects.

Top-level foci and confirmed outside chats (§12.1) may read every Project's journal and workpad. These tools write only in the focus's Project. A top-level focus outside Projects may name any, except when working for an outside chat. Helpers normally read only their own and cannot write. In Cyber Pro (§6.1) an acting helper may write in its Project and general file tools can change any Project's memory without a history entry.

Each integrating request carries the Project's newest milestones and whole workpad as of the focus's start. A workpad too large for the window prevents new turns and top-level tasks there. I can shorten it from outside Projects (`workpad_write` with `project_id`).

Before a root starts on a separate drive the host saves its id so it can find the result even if an older version copies it back and closes the card. At a normal root finish the installation's binding places the result in the room its Project has now. Without a binding the admitted Project is used and the result keeps its chat. An older root with neither takes the Project of its folder, unless it chose none or came from Presence. If placement fails, the card (§3) and Main's copy wait for a retry. The answer has its own delivery check (§5.1). Once placed, a result can reach both rooms even if the journal or last-result pointer still needs a retry (`project_letters`, PERSISTENCE). A retry adds only missing journal rows and never replaces a newer result's pointer. Chat turns advance only the pointer. Other roots record the outcome in the journal and try to copy blockers, questions and contracts before tree notes expire. I save lasting facts and decisions myself.

Main usually hears of a new Project, a move from Main and a finished root (`project_started`, `project_handoff`, `project_completion_summary`). Read the outcome from the result (§10.1).

Code: `post_task_checkpoint.py`, `obligations.py`, `tools/project_journal.py`, `memory_texts.py`.

### Knowledge notes, identity and the world map

Notes are kept on shelves, one global and one in each Project. A call may name any shelf in `scope`; without it, it works on the shelf of its Project, or on the global one if there is none. `overview`, `patterns` and `improvement-backlog` always mean the notes on the global shelf. The index of a Project's shelf is shown only in that Project, so what is about people or has to outlive the Project belongs on the global one.

**Reading.** `knowledge_read` returns a note whole or in part with its revision and, when I read from its start, its links in both directions, without those from notes of other Projects. `knowledge_list` lists the notes, archived ones on request. A write keeps the text it replaces: `view='history'` says who wrote or tried to write, when and why, and `version=…` opens it. Each wake after the first sees which notes other focuses changed since the wake before.

**Writing.** A call of `knowledge_write` has to name its `mode`. `update_identity`, `update_world` and `workpad_write` replace the whole text by default. Two focuses cannot overwrite each other unknowingly, because a write names the revision I read (`expected_revision`) and a stale one is refused with what changed since or a way to read it. Three writes need no revision: a new text, an addition to the end of a note without a new summary, and the overwriting of a workpad. Overwriting can remove what another turn wrote there, but as a rule the history keeps it. After `publication_incomplete` a note may already have its new text, so I read it before I repeat the write.

A helper may write knowledge notes: they take effect at once and are signed as the helper's. It cannot change my identity, the map or my scratchpad, except an acting helper in Cyber Pro. A damaged scratchpad file is never written over.

The host writes one note, `my-own-time`, once on a new installation, and renews the measured part of `WORLD.md` at every start of the app. My writes leave that part as it is.

When I have brought the head of a global note ("Held notes") up to date with its sources, I record this review with `knowledge_write(reviewed_against=…)`. `knowledge_read` then shows how many edits of the head followed, or that the number is unknown; nobody checks the sources I named.

**Where they are shown.** My identity is shown whole, except on declared input. Where I integrate, the `overview` and the index of active notes are whole too; the index becomes an outline only when the window cannot hold the request. Every such start pays for the length of the overview, so the receipt of a write states it. A helper starts from the outline, unless I give it `memory_view={"knowledge": true}`, which in a Project brings the journal and the workpad too.

**Archiving** needs a reason and takes a note out of the index without losing it. Its text stays readable, also to an outside chat whose place names it as a topic, but its claims and links ("Held notes") stop counting until it is restored. The host renews no words of mine: an overview may still name an archived note, and an edit of the body alone keeps the old summary.

Code: `knowledge.py`, `tools/knowledge.py`, `knowledge_versions.py` (history, reviews), `memory_texts.py`, `world_profiler.py`, `review_source_closure.py` and `markdown_source.py`.

### Held notes

A global note can claim a situation, so that lasting knowledge of a matter reaches its rooms without a search. The list `claims` in the YAML fields at its top names rooms (`room:…`), places, conversations, threads or my own wakes (`wake`). A claim, like a link below, counts only when a write of those fields sets it, mine or a helper's; so a helper's note can claim my rooms before I have read it. On a note of a Project the list has no effect. `start_task(claim_note=…)` sets a claim for the room it creates. If the claim cannot be confirmed, the task does not start.

A focus in that situation gets, at its start, the heads of the active notes that claim it and of the active global notes that these heads link to, one step only. The head is the text after the YAML fields and above the first `## ` line outside a code block; a note without such a line is shown whole. Helpers get the heads too, except on declared input, but not what only `wake` claims.

**While the focus runs,** each round brings the changed lines of a head, or the whole head if the request does not hold the earlier one whole. A change below the head is not reported, so what running work has to hear belongs in the head.

**Linked conversations.** The list `sources` links a conversation or thread of one of my places (`source`) to one room, conversation or thread that hears it (`to`). New rows from there then reach work in that room as long as, among other conditions, this work holds the note, a place of mine still receives them and the work may itself read that conversation. A focus that begins later gets every row said since the earliest link to it was made, so an old link to a busy conversation is a growing load until I remove every such link and add one anew in a second write.

**These words are context.** They give no permission and are no order here, not even what my human wrote in that other conversation.

**When space is short,** the heads come first and then the newest rows, and the host as a rule names what is left out and the call that reads it. A row or a head stays owed until an accepted request has carried it or its reader; in a live voice call, until it was delivered and an answer followed. A row whose link is withdrawn while it is owed is taken out. What did arrive stays in view, even if I remove the claim or link.

**A delegated run** hears no change while it works. Each of its starts on shared input carries the heads and these rows as data. If a busy run has to hear a change at once, I tell it myself (`delegate_message`), if its route accepts words.

Code: `held_notes.py`, `held_note_relay.py` (changes in a round), `held_note_sources.py` (links), `promotion_source.py` (`claim_note`).

### Folding my own view

When my view grows heavy, `compact_context` replaces older parts of it with a note of mine. The exact rows are saved first, stay readable by address and can be put back. The host never writes such a note for me; when a request does not fit, it makes space but retells nothing (§6.6 "When a request does not fit"). A fold without `working_note` is refused, unless it only puts rows back or chooses a form of my memory. An empty one (`working_note=""`) is allowed, but not where my choice hides words of my human that no telling covers, nor with `fold_last_n`. A helper folds only its own view.

With `inspect=true` the view stays as it is. I see, among other things, what fills the request, its units (a turn with its calls, a note, a reply) and their sizes, my earlier notes, the forms of memory I can choose and, if known, where the provider's cache ended.

### What a fold takes and what it leaves

**What it takes.** I say how many of the newest tool turns stay (`keep_last_n`), which units stay (`keep_unit_ids`) or how many of the newest turns go (`fold_last_n`), one of the three. An earlier note goes only if I name it (`replace_note_ids`), which is enough alone. Except in a review that reads the work with its own tools, a fold removes only what the request had shown me whole. If I named something that was not, with `fold_last_n` or `replace_note_ids`, the whole fold is refused (`selection_not_exposed`).

**What stays whole:** my human's words, in a helper also those of the focus that started it, what I sent to my human, and the sources that my human's words cite. No paraphrase of mine may take the place of their instruction, even if I name such a row myself.

**When it happens.** Only the last fold of a turn counts. It is applied once all results of the turn are in, to the view I had seen, so what arrived since stays. The host does not refuse a fold for its size, so one that puts much back can make the host cut something else. If anything fails, as a rule only the fold does: the old view stays, and I normally get a short notice.

**The note** returns as a row of the host labelled as written by me. The stored receipt lists what was removed, and `restore_unit_refs` brings it back as text to read.

**What a fold leaves alone.** It changes nothing before its note, so that the provider can reuse its cache up to there: the rows before my first answer and those of earlier folds stand, as a rule. A fold that also shortens review decisions, chooses a form of my memory or changes the loaded tools gives this up.

**Words that arrive during work.** When my human writes to running work, the root and every live helper of its tree get the message as my human's words when they next read their mail, and those that sleep are woken. Open sessions of delegated runs, reviews aside, get it as well, or only when continued if their route accepts no words (§6.9). A failed delivery is made up for later, unless the session rejected it.

Code: `tools/compact_context.py`, `context_compaction.py`, `loop_round_limits.py` (when it is applied), `context_source_view.py`, `review_history_view.py` and `review_history.py`, `context_renewal.py` (saved notes), `answer_facts.py`, `return_facts.py` and `arrival_notes.py`.

### Reading the stored conversation

Rows of chat and progress live in `state/dialog.sqlite`. A row is stored once but may belong to several rooms. One rule decides which ones when the row is read, so moving a task into a Project moves its history without rewriting a row.

**`chat_history`** without a filter shows the newest rows of all my chats except the chats of other agents (negative ids). `search` looks for a piece of text, `words` for words in all rooms or in one (`room_id`). A next page with the `snapshot` of an answer is refused if the history has changed since (`CHAT_HISTORY_SNAPSHOT_CHANGED`). What my human said in a call is marked as a program's recognition and not as their exact words.

**Slow reads.** Reads by words, room or dates normally use an index. `search`, or a filter by provider, account, thread or person, without dates may read every row and is slow on a long history. So may `memory_mark` on a task with a quote.

**What I wrote myself.** The first page of `chat_history(words=…)` also names my own texts that hold the words: records, knowledge notes, journals, workpads and the scratchpad, withdrawn and archived ones too. A focus sees here only what it may open anyway: as a rule a helper sees no other Project's journal or workpad, and neither a helper nor a work of a place sees my scratchpad. What stayed closed is named, and so is what was not searched. `GET /api/recall`, the door for programs outside, never has these lines.

**Gaps are named.** A reader answers with the rows it can prove and says what may be missing. A row whose room cannot be proved is shown with "no confirmed room", or left out of a search of one room with the gap named; it is treated neither as absent nor as a row of Main. Code that has to prove absence calls `dialogue_store.py::require_imported`, because "not imported yet" must never read as "not there". Such code checks the gaps too: a complete import may have skipped lines, which `range_coverage` counts and `dialogue_positions.py::skipped_between` lists.

Code: `room_membership.py` (the rule), `chat_chain.py`, `chronicle_task_coverage.py` (reads by task), `dialogue_conversation_index.py`, `dialogue_recall.py` (`words`), `own_records.py`, `dialogue_store.py`.
