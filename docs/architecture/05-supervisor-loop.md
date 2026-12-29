# 5. Supervisor Loop

My supervisor (`server.py::_run_supervisor()`) takes messages, assigns work and wakes me. `start_task` starts work, `schedule_followup` books it for later, `manage_schedules` changes bookings, and `query_data` (`queue_snapshot`) shows the queue.

Words such as root, helper, worker, room and wake are explained in §10 "Words used here". **Presence** is my part in outside chats, and a connector is the skill that links such a chat to me. My **consciousness** starts my own wakes, and **Evolution** is my work on my own code (§6.13). How work waits, ends and is stopped is in §5.1.

### Tick and locks

The supervisor is one thread of the server. One pass of its loop, a **tick**, checks that the event bus and the workers are alive, serves what workers sent and then what my human wrote, ends work whose time has run out, starts the background passes that are due, carries out a waiting Restart if it may happen now, gives queued work to workers and checks whether one of my wakes is due.

**When the loop fails.** If the process of the bus has ended, or after three failed ticks in a row, the server tells my human in Main and exits with its workers as a fault (§9), because a server that shows its pages while no work moves only looks healthy. The same happens when the queue cannot be saved, because the next start would not know of the work.

**The lock `Q`** (`supervisor.queue._queue_lock`) guards the queue. Whoever adds, moves or removes a waiting or running task holds it. It is meant for decisions in memory, because one slow disk would hold up every start, every Stop and every new message. So files and stores are written after its release, and the decision is checked again when the lock is retaken. The rule has known exceptions, such as a pass over the schedules (issue #3787), and new code must add none. `tests/test_queue_lock_io_inventory.py` and `tests/test_launch_outside_q.py` list most of them.

**Where a stall is recorded:** in `logs/supervisor.jsonl`, in rows such as `supervisor_loop_stall` and `host_duty_stall`. The watchdog tells my human about one case only, a conversation turn inside the server whose heartbeat fell silent, because only a Restart can end it.

**Where the time goes.** Each busy minute the loop records `supervisor_load`. Its `machine` section measures the CPU used by all threads of the server, not its workers or the whole computer. One fully used logical core counts as 100%. The row gives the time between samples because a quiet stretch folds into the next busy minute. The first sample gives no rate.

Code: `supervisor/queue.py`, `supervisor/queue_timeouts.py`, `server_liveness.py` and `supervisor/loop_load.py` (stalls).

### Events and their order

**The bus.** Workers, turns inside the server and reviews report through one queue, the event bus, which a small separate process holds. Which closing messages still have to be delivered is known only from the outbox, a saved list (§5.1 "From a step to the chat"). As a rule a row inside a `log_event` is only shown, so the code that sends one must save it itself.

**What passes and what waits.** A pass serves events for about two seconds at most and stops early for a message of my human, though a slow handler can still delay it. If events still wait then, and no message of my human, stop or restart does, the tick makes one more pass before it starts, wakes and times tasks, because under load that rest takes longer than a pass. Controls such as a Pause overtake the progress steps of other work. Answers, files, questions and the end of a task wait on purpose until the earlier steps of their work are out, so a card does not close before its last step.

**Finding the room.** The room is looked up when a message is sent, because its conversation may have moved to a Project meanwhile. If the store is too busy to name the room, a message that must arrive stays owed, while a progress step is tried for two seconds and then lost. Such a step of a delegated run is shown when the run ends. No step of a run goes to an outside chat or a hidden room.

**An order to free space** whose answer is lost is not repeated, because a second one could remove more.

Code: `supervisor/event_taxonomy.py` (the table of all kinds), `supervisor/events.py` (the handlers), `server_event_consumers.py`, `supervisor/event_observation.py`, `storage_free_receipts.py`.

### Bridge intake

**From arrival to a reader.** The bridge brings the words of people and programs to the supervisor. A message counts as accepted when its row, its receipt and the handover it owes are saved in one transaction. If the store stays busy, the message is refused; an accepted one loses at most some context.

**An ordinary message goes to the one live reader of its room.** In a Project that is the only work that reads there. In Main it is the turn that already answers this chat, even while it waits for an answer to its own question, and never a wake, a call or a `/review`. With no reader or several, and for words sent as new work, the host does not choose: the message opens its own turn, and there I choose. Paused or held work takes no ordinary words, and neither does queued work, except that a turn of my human kept waiting by an update or a Restart takes their next words if nobody else reads there. As a rule the other live works of a Project receive my human's words as context, and so do the helpers and runs below them.

**A Reply goes to the work it answers** if it was written in the app, also when that work waits in the queue or sleeps, and its unfinished helpers receive the same words. A Reply in Telegram opens a turn of its own in the Project of that work, or counts as an ordinary message. If the work cannot take the words, for example because it is paused, being stopped or has ended, the room where the Reply was written answers instead. A Reply lifts no Stop, Pause, hold or limit. If nobody can tell whether the words have reached the work, they are not written again, nobody else is asked to answer them, and the receipt says `unconfirmed`.

**Another program's words** go the same way under its name, without owner authority. They cannot reopen a Project. No connector asked for the turn: its reply normally stays in the app and connector messages cannot join. `program_turn_admission` names the failed step. Only contention on a source read or a rolled-back bind allows one immediate retry.

**An answer to a question** goes to the work that asked, while that work lives, with the part of the card it quotes, if any, in a line of the host's. It can end a wait or a sleep, but lifts no Pause or hold. If the work ended without reading the answer, it goes to the work's Continue, else into the chat as my human's message; if nobody can prove that it was not read, it stays owed. After a crash it is delivered again unless a saved state of the reader already holds it. If an update kept it waiting, the turn that it opens first reads what my human wrote in that conversation since, because they may have withdrawn it. Those words can only narrow the answer, and if they cannot be read, the turn does not run and my human is asked again.

**Which model may see an original file.** At acceptance the host fixes the recipient of video, audio and PDF: the same model name can mean another account. Browser and terminal use the displayed choice (`composer_cognition.accepted_web_choices`); following Main can use its pinned account where the same model by name uses Auto. An addressed Reply uses the work's recorded main model before the mailbox is locked. The bundled bot's verified private Telegram intake uses the accepting room; a file answering a question uses the live work or, if none, the card's room. A later reader gets no grant.

Task copies and replay keep the choice. Routing rules do not grant originals automatically; a work's recorded approval must still match. Fallback, changed or unconfirmed choices, and context-only copies get a reference with the reason (`tools/vision_media_recipient.py`, §6.14).

Code: `supervisor/message_bus.py`, `supervisor/message_ingress.py` (acceptance), `room_reader.py`, `server_owner_routing.py`, `work_reply.py`, `supervisor/update_quiz_turn.py`; rows with writers of their own: `live_conversation.py`, `gateway/host_project_notice.py`, `presence_runner.py`.

### Commands

A command is a whole message made of a known word and its arguments: `/restart`, `/status`, `/review [reviewer id]`, `/bg [on|off|status]`, `/evolve [on [objective]|off]` and `/panic`, which as a rule also acts with more text behind it. The two switches know other words too, and a bare `/evolve` switches Evolution on. Everything else that begins with a slash is dialogue. A program's note, the label of a card and a late answer to a card are dialogue too, except `/panic` typed as such an answer in the app when no Continue of the work takes it.

From an outside chat a command needs real sender and chat ids and a readable record of my human's account there. If that record is empty, the first command only writes its sender into it and asks to send it again, so one stray message cannot both claim the account and control me. From then on only this sender in this chat commands me.

`/panic` waits for no loop, store or lock (§9), and typed into a chat of the app it always works. From outside it works for my human's sender and chat, once this server has read them from the record. As long as the record is known to be empty, any private sender with real ids can stop me, because there is nobody to compare them with; a Panic records no sender.

Code: `owner_commands.py`, `skills/telegram/SKILL.md`.

### Admission and addressing

**Which room a task gets.** A task from the API, a program or `ouroboros run` that names an active Project, or whose workspace is its folder, belongs to its room. Without a Project it is hidden: no conversation shows it, its result is in the terminal, on the Logs page and at `GET /api/tasks/<id>`, and only a question to its human appears in Main. Two kinds are shown even so: the publishing of a skill in Main, and a letter from a linked Ouroboros in the room of that link. `source` is the caller's own word and does not prove who called.

**One id, one task.** The API, `start_task` and Continue reserve the id of a new task before they prepare anything, so two requests with one id cannot both make a folder and enter the queue. If the outcome of a write is unknown, the host reads it back and does not start the work a second time.

New work in a closed Project as a rule opens it again; work that merely comes back does not.

Code: `supervisor/task_admission.py`, `supervisor/worker_promotion.py` (starts from a conversation), `promotion_source.py`.

### Schedules and follow-ups

**What a schedule starts.** A schedule waits for one moment, repeats by a five-field cron line, or watches something ("Watches"). Then the host queues a root task with the saved assignment, or shows a note. It does not fire while an earlier run is queued or running, a paused one included. A late cron schedule owes one run, however many moments it missed.

**One table.** Every schedule is a row of `state/scheduled_tasks.json`. If the file cannot be read, nothing fires, every edit is refused and the lists call the state unknown, because an empty table would quietly drop what my human had planned. Only the notice that my consciousness was switched off then leaves the schedules out and does not say why.

**One occurrence, one task.** The host saves the accepted task under a fixed id and marks it `possible` before a worker can get it. After a restart a task that provably never reached a worker is queued again under the same id. One marked `possible` is not repeated, because the work may have been done. A run that cannot start leaves no failed task and no message. It waits as a `hold`, which `manage_schedules` shows with its reason, and is as a rule tried again later; the hold of a Stop, or of a Pause whose work has ended, waits for a Restore. A run waits like this too if nothing proves its folder, since a guess could put the work into another tree.

**Whose assignment it is.** The row records who gave the assignment. A new time or name keeps the author. If I change the text, the assignment is recorded anew: from a work of my human it is as a rule theirs, from a wake that cites none of their words it is mine. My own schedules wait unspent while my consciousness is off, and only my human can take over a live one (`make_owner`). The text binds the run as its assignment, but it permits nothing that only my human can permit, even if they wrote it, because it may be old or have come from a program. An accepted run keeps its text, folder and author even if its schedule is changed or withdrawn; a withdrawn schedule can be restored until it is cleaned up.

**A note** (`kind: "notify"`) puts my own words into my human's chat at the time I chose. It is marked as spent before it is shown, so it can be lost once and is never shown twice.

**Follow-ups of a work.** I must say whether a follow-up is `related` or `independent`. A related one keeps the budget of its work and the earliest deadline. A Stop of that task or of the root above it holds every related follow-up until somebody restores it, and a Restore cannot lift a Stop newer than the hold it names. Panic, a crash and a time limit leave no such hold, but a running task that my human's Restart cut off unsaved counts as stopped.

**How schedules are changed.** My tools and the Schedules API use one module, `supervisor/schedule_lifecycle.py`. A change that cannot be recorded in `logs/events.jsonl` first is refused. An edit can make the limit on abilities saved with a follow-up stricter and never looser, because an edit without my human could otherwise widen what they had allowed. Work that touches the queue too takes `Q` first and the lock of the table second, because the opposite order could deadlock.

Code: `supervisor/queue_schedules.py` (the table), `supervisor/schedule_occurrence.py`, `supervisor/schedule_notes.py`, `supervisor/followup_policy.py`, `schedule_contract.py`.

### Watches

A watch is a schedule that repeats one read and starts its work when the answer calls for it: a changed value (`change`), a change into a target value (`equals`), new items of a list (`key`) or times that the source names (`windows`). No model runs while it waits.

**Who may set one.** A root sets it by citing the words in which my human asked for it. The host then binds exactly one read, a tool of a skill or of an MCP server, with its arguments and the access of that moment. It takes a new request of my human to change the read or its condition, to check more often, to raise the limit of runs or to reopen a finished watch, because a watch goes on using their access while nobody is watching. Helpers, outside chats and work begun by the letter of a linked Ouroboros may not set one.

**What starts the work.** The first answer is a baseline and starts nothing, unless it names a window that is already open. If access is lost or a read due in a known window fails, one System row says so, at most once for each kind until a read succeeds again, so silence does not prove that the watch works. Neither the saved record nor these rows hold what was read, because it may be private.

Code: `supervisor/schedule_watch.py`, `schedule_contract.py` (the definition), `watch_reader.py` (the read), `tools/followup_trigger.py`.

### Which task starts next

**Who goes first.** Tasks, reviews and skill publications normally precede Evolution, then everything else. Ties follow arrival order. When a store is busy, independent work can pass while the first writer keeps its turn.

**Why a task still waits.** Queued may mean a Pause, Stop or limit on the task or its tree, a restart or unread receipt (§5.1), an unfinished move into a Project, an earlier copy of the task, the cap on acting helpers, another tree writing in its folder (§6.15), its schedule, a Restart I asked for, a spent budget, no free worker or too little memory to start one.

**How a start is made safe.** Before a task is handed to a worker, the host saves the queue and writes that the task may have started, because after a crash nobody could otherwise tell whether it had run. So as a rule such a task is held after a restart, and whoever releases it should first check what it may already have done outside. It goes on by itself only if saved work proves where to go on, or if it provably never reached a worker.

Code: `supervisor/dispatch_choice.py`, `supervisor/worker_assignment.py`, `supervisor/workspace_preparation.py`.

### Workers: how many, and when one is ready

**Room for another.** Assignment checks memory once a tick at most, only for work beyond idle and starting project workers. Each start keeps its share of that reading above a reserve of a tenth of the machine. `OUROBOROS_MAX_WORKERS`, blank by default, limits acting workers and claims. Growth also counts idle and starting project workers. Waiting in place frees a place (§5.1). If no project worker acts or is starting, one may start without room so even small machines can work. Critical pressure bars even that start despite a Restart or higher cap. Running work, conversation and idle reuse go on. Surplus workers exit after their late duties to free memory.

**A worker is ready when it says so.** It first records itself in the process ledger (§9) or exits. Three silent starts or registration failures close its slot until Restart; other deaths at start have no such limit. If all project slots close, new work is refused with `worker_pool_unavailable`, and queued work that never started fails with advice to restart. Paused work is kept; conversation and update recovery go on.

Code: `supervisor/pool_admission.py`, `supervisor/worker_pool_lifecycle.py`, `host_memory.py`, `process_overload.py`.

### Conversation lane

Turns of my human, my wakes, turns in outside chats and the turn that resumes me after a restart as a rule run in workers kept for conversation. The worker cap, the memory check and the rule of one writer per folder do not bind them, so a person never waits for a worker behind project work.

**Preparing** stands on the card until the row of the turn is saved and a worker has taken it. No worker may hold a turn whose row is not on disk, because after a crash nothing would name a turn that has already acted. While an update changes the files, my human's new words are saved in the queue, and wakes and calls are refused.

**Turns inside the server.** A live call runs on a thread of the server, because its connection exists only there. Any other turn does so only when no worker can start, and a notice in the chat says so. A thread has no process to kill, so a Stop asks it to end at its next step.

Code: `supervisor/conversation_lane.py`, `supervisor/inline_carrier.py` (turns inside the server).

### Maintenance and custody

**Passes beside the loop.** The tick starts every recurring pass on its own thread and never two of the same at once; `server_maintenance.HOST_DUTIES` lists them. As a rule a pass over unchanged inputs writes nothing and costs the same however long my history is (§10 invariant 24, `tests/test_cost_contract.py`). Python cannot safely kill a thread, so a pass that hangs does not run again until a Restart, not even the sweep of Stops, and my human is not told.

**Figures on display** are copies and can lag behind. Whether paid work may start is decided by the ledger alone.

**What nobody needs.** Separate passes remove copies made for helpers, reviewers and delegated runs and move the folders of finished works aside. Each reads the present facts again before a removal and keeps what it cannot prove is over (§10 invariant 32). Calls that ended tasks left open in the ledger are closed, and a bill that comes later is still accepted.

Code: `server_maintenance.py`, `display_projections.py`, `delegate_collection.py` and `delegate_feed.py` (watching runs, §6.9), `supervisor/owner_pause_control.py`, `drive_pass.py` (folders), `swarm_receipt.py` (the sums of a tree), `extension_companion.py`, `terminal_cost_reconciliation.py`, `server_boot.py` (the check for a new build).

### Work that grows with history

Imports, clean-ups and compression run in child processes (`python -m ouroboros.maintenance`), because on a thread of the server they would make every request wait. After a start whose recovery left a gap, they delete no task tree and no service log until a later start leaves none, because the task that owns one may be among what was not recovered.

**What wakes a job** is as a rule a start, an ended task, a removal or a changed setting; a pass every five minutes finds the rest.

**Reading whole tasks.** A stored task can be hundreds of kilobytes long, so nothing that runs again and again may open all of them. A question about what runs now should use `queue_only=1`, which reads no task record. The list by status still reads each open row one by one (issue #6151), and with `limit=0` it opens every match.

Code: `maintenance.py` (`JOBS`), `task_store.py`, `gateway/tasks.py`.
