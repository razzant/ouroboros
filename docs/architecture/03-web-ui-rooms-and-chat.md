# 3.1 Chat and Projects

I draw each room as one feed of messages, cards of works and questions.

### Timeline ownership and ordering

A **work** is one job: a root task, its helpers and every later Continue of it. An **attempt** is one run of such a task.

The feed orders rows by their time, then by their position in the history. A message of my human counts as saved when its echo or its history row arrives; its final position, its words and what counts as read come only with the history row.

**Finding a source.** A reply, a search, a link to a row and a quoted question look for the exact row, inside cards too. A dead link changes nothing, and a jump to an old passage marks nothing as read. Any jump except a choice in the sidebar remembers the place for Back. A room with unread messages opens at the message that arrived last, unless my human left it while reading older history (DESIGN "Unread").

**A room that is not in view** draws nothing. On return it draws what it has collected, if the connection and the data profile (§4.1) are the same, and reads what is missing. Sending continues. The shell tells a room when something covers it (`ouro:room-covered`), so its parts, such as a dictation, never guess that from the name of the page shown. A room under another page still raises an alert at once, a hidden window when it is shown again.

Code: `web/modules/chat.js`, `chat_timeline_order.js`, `chat_text_bubble.js`, `chat_cards.js`, `chat_history.js` (drawing), `host_notice_text.js`, `chat_media_rows.js`, `chat_attachments.js`, `message_actions.js`, `message_share.js`, `chat_send_receipts.js`, `page_navigation.js` (Back), `chat_reply.js`, `chat_history_reveal.js`, `room_retire.js`, `chat_row_sleep.js`.

### Reading position

The words my human is reading stay in place while things above them change, as far as the length of the feed allows; while they follow the conversation, its end stays in view. A gesture upward stops the following, and a gesture that reaches the end starts it again.

The browser's own anchoring is off for the feed, so one module makes every correction. Two of its choices look wrong and are needed:

- It writes the new position (`scrollTo`), never the difference (`scrollBy`), because under a page zoom, which the desktop app uses for Interface size, WebKit moves the screen and the page by different amounts.
- While a key, a finger or a trackpad still moves the feed, it shifts the content instead, and writes the scroll position when the feed rests, before a jump or when the room is left. An earlier write would stop the browser's animation or leave an empty band.

A message that stands in two rooms and was read whole in one counts as read in the other.

Code: `chat_reading_position.js`, `web/style.css` (`overflow-anchor`), `read_ahead.js`, `project_read_state.js`.

### Main rows and host-stamped card rows

A work's progress is bound to its room, its tree of tasks and its attempt. A line that names no task changes no card.

#### How the end of a work reaches Main

When a root ends, the host records what it owes: a summary row in the work's own room and, for a work in a Project, a copy in Main if one is due. They are written when the summing up of the task, the saving of its files and the delivery of its answer have ended, even if a file could not be saved. The debt survives a restart, and the copy is tried again with growing pauses until it is known to have arrived or the host finds that Main needs none. If nobody can tell whether the first send went out, the copy is not sent again.

Code: `task_results.py`, `terminal_projection.py`.

#### Room contract

Every row is written once, and one rule decides in which rooms it is shown (`room_membership.room_membership`). It also holds when I read a room myself. When a work moves into a Project, what it says, its earlier words included, is as a rule shown there instead of in Main. My human's messages stay where they were written; the one that began the work is shown in both rooms.

- Main keeps the notices that a Project was started, that a work moved into one and that a work there has ended. Refusals and rows from an outside conversation (§12.1) stay with their chat. The row that a work from such a conversation is done also appears in its Project.
- What a work writes to Main on purpose, or answers to another room, stays where it was sent and also appears in the work's Project. So do private words to my human from a work that an outside conversation called, and that conversation never shows them.
- My human's reply to a message of a Project, or of a Project's work, also appears in that Project.

Main shows the whole answer of a Project's work if the work has ended, I wrote the final text, it is not a silent result and it is short enough; a longer one is never cut, and Main links to it. Main gets no row after a silent end if neither I nor the host sent a message about the work, or if it ended without a problem and my latest message went to Main.

Code: `room_membership.py`, `projects_registry.py` (`mirrored_answer`), `project_answer.js`.

#### Questions and quiz cards

A question stands in the room of its work, which the host looks up and never takes from a `project_id` in the question. One from a Project also has a copy in Main until it is settled. One from the hidden chat, which no room shows (§12), appears in Main only with proof that it was published in Main. A work can go on while its question stays open. `GET /api/state` lists the open ones, and settled ones still owed a delivery, and says if something could not be read (`current_questions_complete`). A question missing there is not proved closed.

**Sending an answer.** The page keeps the draft and the sent answer, but nothing from a field for secrets, in this browser, or only in the open window if the browser cannot store them. If the request breaks off, the server fails or 15 seconds pass, the outcome is unknown until the server's record shows it: the page then only checks and never resends by itself, also after a reload. **Retry same answer** first reads the question and sends the same bytes once if it is still open. **Forget** deletes only this browser's copy, not a saved answer. Only a definite refusal gives the words back for a new answer, and only if no other sending of it is still in doubt.

**When a form may be used.** A press needs proof that the question is still open, newer than the last break of the connection or return to the page; without it the page reads the question first. A question that my human or I close without an answer always gets a reason. The card shows it, and at most one work, chosen by the host, is told.

The server retries what it still has to deliver, but never repeats a late answer whose delivery is in doubt; a line on the card says so.

Code: `gateway/main_decisions.py`, `owner_quiz.py`, `quiz_submission.js`, `state_snapshots.js`, `panic_recovery.js` (works held by a Panic). Fields: CLIENT_CONTRACT §7.

#### Facts of the host on a card

A fact of the host about a task goes to that task's card (`card_row`), or as a rule to a System row if there is no card. How a work ended, and what was not clean about it, comes from recorded facts, never from guessing at prose.

Code: `outcome_ending.py`, `project_dialogue.py` (the words), `log_events.js`, `ending_continue.js` (Continue on a row in Main), `chat_relay_deck.js`.

### Project handoff receipts

When a work moves from Main into a Project, or a message in Main starts one there, Main is told once, by a card that leads to the Project. The work's tie to the Project is saved first, then the notice is sent; an id keeps a retry from writing twice. The receipt says what is proved: `durable` means saved, to be sent even after a restart, `already_delivered` that it has arrived. If the notice is not safely recorded, the move stands and the page warns, or for a move of mine only the log. If the origin is not proved to be Main, no notice is written.

The card in Main keeps its place, state, latest line, Resume and Stop, while the timeline is in the Project.

Code: `project_placement.py`, `project_handoff.py`, `work_portal.js`, `task_origin.js`, `task_episodes.js`.

### Composer, attachments and delivered media

Above the input stand four choices, saved per room: **Model**, **Subagents**, **Context** and **Effort** (§7.1). Context shows the mode of the latest requests, which can differ from the saved choice. Restart and the budget are only in Main.

Under Model, **By my rules** lets my human's rules choose the model of each new work in the room, once, before its first request. The choice holds until they make another, changes no running work and switches off Ultrafast. The word `Swarm` on a message records a wish and does not prove that helpers ran.

**Files** are held without a limit on number or size and uploaded on Send, which needs an open connection. A document that I send is as a rule kept as an unchangeable copy, and a large one travels only as its address. If a photo or video could not be saved, it shows live, but the history keeps only its caption or label.

`composer_paste.js` lets WebKitGTK complete an otherwise empty native paste in a temporary rich editor, reading only its local PNG blob into the originating composer. No clipboard bridge or polling. While reading, draft recovery stays separate and ordinary Send asks for a fresh press after staging; Panic remains immediate.

**Voice.** Dictation, calls and the microphone test in one page never listen at the same time. The browser's built-in speech recognition is used only if my human chose it.

Code: `composer.js`, `composer_model.js`, `capsule.js`, `processing_choice.js`, `composer_fold.js`, `context_observation.js`, `window_file_drop.js`, `chat_uploads.py`, `chat_media.js`.

### Direct turns and the activity block

A **direct turn** is my answer to a message in a conversation. If exactly one direct turn is reading in Main, or one turn or work in a Project, an ordinary new message there goes to it. Otherwise the message normally starts a direct turn at once, which needs no place in the queue and does not count toward the limit on tasks that act at the same time (`OUROBOROS_MAX_WORKERS`, §5).

A direct answer that began in a Project stays there. After a Restart a written turn as a rule goes on; a call does not. A turn that only answered and ended well has no card; one that used tools or helpers gets a card with Reply and, where the server allows it (`convertible_to_project`), **Turn into project**. The provider's own reasoning is shown only in the details, as "Thinking". For an outside agent's session the card counts only the rounds and calls of the agent that supervises it.

A note on my human's message says where it was routed, why it was refused or that its delivery is not confirmed. If its task was refused before it began, or may not have begun, a System notice says so.

Code: `chat.js`, `task_origin.js` (which silent works stay out of Main), `earlier_words.js`, `tool_evidence.js`, `settled_card.js`, `supervisor/conversation_lane.py`.

### Liveness census and the chat header

`GET /api/state` lists what is alive (`active_chat_activities`, and `works` with their helpers), and only this makes a work live on the page. An entry leaves when its ending arrives or when a complete read from a ready server does not name it; a partial read removes nothing.

**The header** shows the server's list of works with their controls. A work stays active after its root has ended while a helper lives, a Pause holds or a delegated run is open. A work missing from a partial read is shown as unconfirmed and without controls.

**What needs my human.** Main counts the tasks that wait for them and the open questions; a press leads to the only one or opens a list. A wait for a model counts if a sign-in is needed, automatic continuation is off, access could not be checked or a used-up limit names no reset time. An old wait in the history offers only what the deployment allows today.

**From Send to an answer.** After Send a room without running work says `Sending` until a turn for this message begins, the receipt of its routing arrives or the work ends. **Input saved** means only that the message is stored (§4.1 "WebSocket chat"). After a refusal the page as a rule offers Send again. If another window has changed the room's model, new work on the old choice is not sent. `Starting…` lasts until messages can be saved, `Chat ready` until tasks can run, then the bar says `Online`.

**The end.** A root can answer before it has closed; its card then shows the outcome beside `Finalizing…`. A helper's card is closed only by the helper's own recorded ending. If no record of an ending is found, the card says `Outcome unavailable` and offers no control.

Code: `web/app.js`, `state_snapshots.js`, `gateway/work_status.py`, `gateway/work_projection.py`, `work_status.js`, `task_phase_chip.js`, `model_wait.py`, `gateway/history.py` (helpers in the history).

### Task cards, errors and reason lines

A running work's card names its model, except on a Project's card in Main, and the name is a button when the server allows a change. If my human withdraws their approval of a model that their rules chose, the host sends nothing more to it and the work ends with that reason. If a provider refused the speed class that was asked for and the request was repeated on the ordinary one, the card, or a note beside the answer, says `Retried on Standard`.

Only facts about the task itself put a card into an end state: a failed step stays in the details, and a helper's failure does not fail its parent's card. Notes of the host on how the work runs (checkpoints) stand in the expanded card; the collapsed one shows of them only a Safety check that still waits. The reason of an ending is given once; a Stop names who asked for it, if that is proved. The collapsed card gives the cause in short, and Details keep the full text.

An ended card shows the files, also from earlier copies when the newest is missing, and says which files were left out or could not be saved. Continue appears as the host offers it (§6.8), and a repeated press cannot start a second successor. After `hard_limit_reached` there is no Continue, so no press can buy another model call.

Code: `card_model.js`, `model_routing.js`, `standard_retry.js`, `log_events.js`, `task_checkpoints.js`, `task_reason_words.js`, `tool_error_words.py`, `settled_card.js`, `review_gate_card.js`, `model_handover.js`, `result_files.js`, `task_continue.js`.

### Child cards and executor presentation

Each helper has its own card inside its parent's card, and its answer stays there. The root's card draws a map of them, and the selected one's card takes the place of the root's own words beside it; **Team** opens a searchable list (DESIGN §5). A helper's line is the newest of its own words and its outside agent's, until its report or the cause of its end takes the place; once it is done, only its report can. After a reload every helper of the works on the newest page still has its card, up to 300 that have no other row there, because the server adds a short row for each and names the whole teams. Cards start collapsed unless the preference `nested_subagents_expanded` opens them.

A card keeps apart what was requested and what really ran. Before there is evidence it says `requested …`; at the end `execution_evidence` with `actual_substrate` proves whether an outside agent worked, while `executor_observation` only reports progress. If a helper could not start with its agent, the card says `blocked`.

While a helper is unfinished, `GET /api/state` says what its own card may offer, Wrap up and Stop, and what it has spent itself. An outside agent's session is counted only after its end, so until then the price is a tracked part and no tokens are named.

Code: `task_map.js`, `task_map_face.js`, `task_map_layout.js`, `task_map_rows.js`, `task_map_roster.js`, `child_lineage.js`, `helper_words.js`, `helper_facts.js`, `tool_steps.js`, `gateway/history_lineage.py`, `gateway/member_usage.py`, `chat_activity.js`, `executor_card_facts.js`, `delegated_activity.js`.

### Reviews projection

A card's **Reviews** show its newest skill, plan, result and repository reviews from their records. They give no verdict of their own and do not say whether the work may proceed. A missing or unreadable record is shown as a gap and erases nothing the card has saved. Opening saved answers asks no reviewer again. The silent event that a plan review has changed goes to the work's Project or visible chat, else to the hidden chat (§12), never to Main by default.

Code: `review_presentation.js`, `review_record_card.js`, `review_opinions.js`, `review_dom_patch.js`, `plan_record_presentation.js`.

### Card cost

A cost is one amount with its scope, the task alone or its whole tree. It says whether it is exact, whether more can arrive and whether some steps have no price. Reserved money is inside it and makes it inexact. Missing figures mean unknown, not zero (§6.2 "Budget tracking").

Code: `cost_projection.py`.

### Stop and cancel controls

**Wrap up** asks for a final answer and stops, **Hurry up** asks to finish soon, **Pause** holds the work until **Resume** (calls and reviews already sent finish, its outside runs are asked to stop), **Stop now** asks to end at once, **Stop earlier attempt** ends what still runs of an earlier attempt, and **Close** ends saved work past its deadline.

The server decides which controls a work has, and each press checks the offer again. Until the page is reloaded, a press repeated after a lost answer as a rule stays one action. A Stop asks to stop the whole tree, and a result that was already saved wins. Only a root can be paused, and its helpers with it; a turn in an outside conversation only after it has moved to a Project (§5.1 "Cancellation").

Code: `task_control_menu.js`, `work_status.js`, `chat_row_menu.js`, `gateway/task_close.py`.

### Turning a card into a Project

The button and my tool `move_to_project` do the same: the task and its later Continues move, earlier ones stay (§6.15 "Project placement"). A `project_id` that a program or the terminal gives is something else: the work may use the Project's memory but is not bound to the Project. Its messages go to the Project's room if the Project is active; otherwise they stay hidden.

Code: `project_reference.js`.

### Project rooms

The status in a room's bar opens a list of its works, unconfirmed messages and open questions. New Project offers four choices: no folder, a new folder that I manage, an existing folder or a Git address. The consent to make a folder a Git repository, which commits its files, holds only for that folder. Deleting a Project keeps its working folder, chat history and memory.

Unread counts arrivals past the shared mark, less those read elsewhere. Painting the last arrival from history in a focused, unobscured window clears unread through it. Helper cards and questions to parents don't count; chat messages do. The server checks addressed revisions off its event loop.

Drafts stay in the browser, per address, data profile and room.

Code: `room_work.js`, `project_folder.js`, `project_read_state.js`, `gateway/ui_preferences.py`, `chat_row_placement.js`, `composer_draft.js`.

### History reads and the SSE v2 transport

`GET /api/chat/history` reads pages of a room from `state/dialog.sqlite` and says when a page is not complete. During an import an unreadable page gets 503 `migrating`. If the registry of Projects cannot be read, Main's history is refused; `/api/chat/archive` then shows, for reading only, the messages whose room is proved.

Building a page takes processor time, so the server has one child process for it. If the child fails, the server builds pages itself and logs it. While the stores pass to another version of my code, new reads get 503 `migrating`, and the handover is refused if running reads do not end in 2 seconds.

**The events of a task** stream as Server-Sent Events. Version 2, a POST, continues from a cursor with a position in each source, which a row inserted late does not shift. The positions count rotated log files too, so these must stay unchanged and in place. If one is missing or shorter, the stream refuses to continue (`cursor_unavailable`); it may not notice a loss that new rows hide, or a rewrite of the same length.

Code: `gateway/history.py`, `gateway/history_reader.py`, `gateway/history_live.py`, `gateway/task_events.py`, `supervisor/update_recovery.py` (the child at a start).
