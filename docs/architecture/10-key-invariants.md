# 10. Key Invariants

I read these rules before changing my body, since each binds several parts. §10.1 maps short views to originals, §10.2 lists rejected choices and why, and every body review carries this chapter whole.

Code and tests cite the rules by number. Four are told elsewhere. Spend has one record (4, see invariant 28). A change updates the chapters it touches in the same commit (7, DEVELOPMENT "Documentation contract"). The contracts in `ouroboros/contracts/` are extended, never broken (12, §11). A view that goes away releases its subscriptions, listeners, observers, timers and streams (11, DEVELOPMENT "Invariant: UI resources carry a disposer").

### Words used here

**My human** is the person whose installation this is. **My body** is my code: the **installed** one runs now, a **body candidate** is a copy I change. **The host** is the program around my mind; its **supervisor** gives tasks to a **pool** of **workers**, the processes that run them. A task may start **helpers**; the first task is the **root**, all together are a **tree**. A tree with every later Continue of it is one **work** on one card. A **delegated run** is work of an outside agent through the **engine**, Claudexor; the helper watching it is its **nanny**.

**Stop** ends a work. **Pause** holds it until **Resume**, under the same id. **Continue** starts a successor to an unfinished task inside the same work. **Panic** stops everything at once until my human decides. **Keep** is my human's word that a task's files stay.

A **room** is one conversation: Main, a Project, which can have its own folder, or an outside chat. A **focus** is one run of my mind: a turn, a task, or a wake, which no message of my human starts. It **integrates** when it works across my whole memory, as Main, a root, a wake and an answer in an outside chat do; a helper does not. A **telling** is a text of mine that I see in place of older rows and records; an **account** tells of records in any rooms and replaces them only if I say so.

### The code I run

**1. My Constitution and my identity can change but not disappear.** Except in Cyber Pro (§6.1), neither `BIBLE.md` nor `memory/identity.md` may be deleted. BIBLE "Constraints" limits how their text may change.

**2. One file, `VERSION`, says which version this is.** Its copies elsewhere, except the history in the README, are listed in `VERSION_CARRIER_SPANS` and written by `sync_release_metadata()` (`tools/release_sync.py`). BIBLE P9 decides whether a commit may touch the version.

**5. The app is a replaceable shell around the code I run.** The desktop app runs a checkout outside itself (§8), so replacing it leaves my commits and data alone. An ordinary Restart keeps my branch tip, unless my code cannot be imported.

**9. At a start only the supervisor may reset unsaved edits, and it saves them first.** Nothing is reset if the saved copy is incomplete, nor while an update, a candidate's adoption or a change of Evolution is under way. Only the rollback of a failed update and setting up its merge anew go on without a complete copy, so that working code can come back. A worker or agent that finds such edits reports them and never stages or commits them. An `index.lock` is not removed for its age (§2).

### Facts and who may read them

**3. Every kind of state has an owner, and only the owner writes it.** A feature reads settings through `config.py` and the modules behind it (§7.1), never from the file. Ordinary chat passes through `supervisor/message_bus.py`. A task record changes only in a transaction of `store.py`, the queue only in the supervisor (§5), any other store through its own writer.

**10. What is true now is stored when it changes, not worked out from history.** For tasks, money and chat one transaction writes a change and what is owed because of it, so a crash cannot part them. History is never a permission or an answer about now (DEVELOPMENT "Invariant: Projection over replay"). What cannot be read is a gap and holds back only what depends on it. Proof that a work ran never permits another run.

**29. The interface is written in English and translated when it is shown.** No dictionary ships with the code; an installation builds or imports its own. Names and text by a person or a model are not translated and, like amounts, times and ids, never enter it (§3, `i18n_memory.py`).

### Starting work and correcting it

**27. A work keeps its id and its card when it moves into a Project, and only Continue carries it on in a new task.** `start_task` always makes a separate work (§6.7, §6.8). A start and a note to running work are saved before they are sent. After a restart, but not after a Panic, a note without a receipt is sent again; the work takes it once. A start is never sent again, because it may have begun: without the proof `not_started` it stays `unconfirmed`.

**26. Running work can be corrected.** My human's words to it reach its root as dialogue. Every unfinished helper gets them verbatim and dated; they rank above its assignment and need no reply. A delegated run that is not a review gets them too, some only when continued; another installation never gets them automatically. A running review keeps its subject; the next review reads the new words. Whoever changes routing or context states what each reader receives, when and under which label, and never drops a word to save cache, storage or a review (§6.9).

### Running a skill, asking a model, paying

**8. Every step to a working skill has a proof of its own.** Checking, reviewing its exact bytes, replacing files, granting access, installing packages, switching on and running prove nothing about each other. A switch still on after an edit does not make the edit runnable (§13).

**13. A repaired request stays on its route, and only a repair that worked is remembered.** When a provider refuses the shape of a request, the host may change its fields or values, never the provider, the endpoint, the API or the model. A repair is reused only after it brought back a finished, usable reply. A guess, or a step down made for one answer, is never reused (§6.2).

**28. Money is counted in one place, and neither a page nor a paid call adds up history.** `state/usage.sqlite` holds every attempt and the totals; amounts elsewhere are copies that may lag. Calls in flight can still exceed a limit. An unknown price is never zero and by itself refuses nothing. A spent limit of a tree or a work refuses every call. A spent global one still passes free calls and calls through Claudexor or on a local model, until that model has once charged money (§6.2).

### Checks and independent review

**16. One key decides whether two checks are the same check.** The key is the criterion, else the command with its folder and files, else the paths. As a rule only a later `pass` or `observed` with an equal key clears a failure, or one passing command could clear two criteria (exceptions: `_outcome_receipts.py`).

**17. One setting limits how often a work may buy a review.** `OUROBOROS_REVIEW_MAX_CYCLES` gives code, result and skill review an allowance each. The one for code covers the work with its helpers, copies and Continues, the others a single root. After the last round the author may finish or commit, saying what was not reviewed. A spent allowance is never an approval (§6.4).

**30. A review of a change judges one frozen subject by the rules of the installed body.** The change is captured once with its base. Only a staged change of my own body may be read in place, and the commit is refused if it has changed since. A separate copy cannot rewrite the rules it is judged by. An edit in place, as in Cyber Pro or an update's merge, changes the installed body itself, so the edited rules judge it (§6.4).

**23. A reviewer's tool call has a time limit, and a record speaks only for the answers it holds.** A review I stop waiting for runs on at its cost. Reading saved answers is free; repeating its call may pay for a reviewer not asked before. A reviewer without a saved answer is unknown, never PASS (§6.10).

**22. Waiting for a review never keeps from me a turn the host owes me.** As a rule a message, an unread notice of the host and a wait restored in another process give me one. If I answer a message only in plain text, I go back to waiting (`owner_wait.py`).

### Late words and a silent server

**21. An answer has read what its own request carried.** It counts as having read only the words of my human that the request showed, whole or by their address. Later words hold it for one more round; if none is left, it goes out and says what it has not read. Having read approves nothing (§6.7).

**25. An answer that has not arrived is a gap, never a refusal, a failure, a verdict or a message from my human.** When the queue, the engine or a reviewer is silent, I act only on what I can read. When I end a root unfinished, the host asks the queue to seal it against new helpers; only the reply `sealed` means closed. If the queue replies that another attempt at the task has replaced mine, my answer comes back to me undelivered, or both attempts could answer (§6.7).

**24. The thread that answers workers does only work bounded by what is queued or live.** Network calls, copies and upkeep that grows with history run elsewhere, or every Stop would wait. The queue lock `Q` is held only for work in memory. The lock that lets messages into a running turn is taken before `Q`, never after, or they can deadlock. §5 "Tick and locks" names where this is not yet so.

No turn of my mind, nor the building of its context, runs on a server thread, because it could not be stopped alone. Exceptions: a live voice call and a turn for which no worker can start (a busy pool does not count). `tests/test_executor_inventory.py` lists the entry points.

**20. A stall says where it went silent.** When I seem stuck, look first in `logs/supervisor.jsonl` (§5).

### Stopping, and what comes back

**14. A Stop is written down before anyone acts on it.** It is saved in `state/cancel_intents.json`, then one handler claims it, and a recurring pass finishes it after a crash. Running work is stopped first, helpers before their parents. Work that finished by itself keeps its answer, but its worker, if still alive, is ended. An owed answer is saved before the request is closed (§5.1, §6.3).

**15. A damaged list of Stops or owed answers is reported and never rebuilt from an empty one.** A broken `state/cancel_intents.json` or `state/terminal_deliveries.json` keeps its bytes, because it may still hold good rows. An empty view does not prove that none is owed. One broken row in the list of Stops blocks new claims and the assignment of queued work until somebody repairs it, but not Panic.

**6. A shutdown stops the recorded processes of this server once, under one deadline.** A process not proven dead is stopped again at the next start. A signal needs a measured identity that matches the record. The shared engine outlives a fault and, unless new code needs another build, an ordinary Restart, because other programs use it (§9). No agent may delay Panic, and no client queues or repeats it, or it could stop the next run.

**19. An interrupted parent leaves no helper behind.** When work is cut off unsaved, its helpers not yet started are cancelled, except paused ones and starts still being prepared. A parent whose work was saved keeps its helpers as a rule (§5).

**31. Saved work goes on from where it stopped, and an action that may have happened is not repeated.** If the saved state cannot be verified before a start, the task is held; if its worker cannot open it, the task as a rule begins anew from its request, with a warning. A tool call without a recorded result is closed as `UNKNOWN` and not run again by the host. An owed answer may be sent twice, a model request with a lost reply paid twice.

A recorded Stop wins over saved work. A confirmed Restart or update brings back the work it named. After Quit or a crash of the app saved work as a rule waits for Resume. After Panic my human chooses what returns, or lets my wakes choose. Resume lifts only the stop it answers. Under Pause no new paid step begins, reviews and tool calls under way finish, and delegated runs are asked to stop (§6.8, §9).

### Kept copies and my own words

**18. A shared folder registration is released only when nobody can still need it.** The engine can register the folder of a delegated run, and helpers can share it. A release archives only the runs registered there, so only they hold it: every unsettled start or run, and every run whose answer is still to be read here; a Keep; the task of an ordinary run while it lives, may be continued after a failure or cannot be read; a reviewer while it can be continued. While other work may use that folder the engine itself refuses the release (`docs/DELEGATED_ADMISSION.md`).

**32. A kept copy is released by present facts, never by age alone.** A disposable copy, such as a helper's folder, stays while something uses it, a Pause or a Keep holds it, its result is not taken over, or any of this cannot be read. What exists only there is saved before it goes, except files that Git ignores or my human discards (§6.14, PERSISTENCE).

**33. My turns are only what I said.** An `assistant` row without a tool call is a turn the model emitted. Words of mine that the host brings back, such as a working note, return word for word as a host row labelled as mine, or they would be taken for the final answer. The host never compares my answers with my notes. The rule is still broken in `tools/owner_delivery.py`, `live_conversation.py` and `loop_delivery.py`. `tests/test_main_authored_context.py` pins it.

### 10.1 Continuity data-flow map

A short form of something kept whole elsewhere has no authority. When a decision needs more, I open the original. If it cannot be read, I say so and leave the decision open; asked for a verdict, I abstain.

| What I am shown | The original | How I open it |
|---|---|---|
| **Identity and working memory** | `memory/identity.md`, `memory/scratchpad_blocks.json`, without blocks `memory/scratchpad.md` | `memory_read(source="identity", version=…)`; `memory/scratchpad_journal.jsonl` |
| **Owner authority and biography**: rooms, tellings, accounts | `state/dialog.sqlite`, `memory/chronicle/records.jsonl` | `chat_history`, `memory_read(rows=true)`; `memory_read(node_id=…, revision=…)` |
| **Shared understanding and knowledge summaries** | `memory/knowledge/overview.md`, the notes | `knowledge_read(topic=…, scope=…)`, `knowledge_list` |
| **Execution evidence**: cards, log tails, helpers' summaries | task results, run events, saved calls, service logs, custody records | references on the result; a helper's gaps: `child_ref_promotion` |
| **Terminal task/project memory**: summary rows | the result of the row's task | `get_task_result` |
| **Plan/review authority**: plan, statuses, my notes on old rounds | the plan and review records (§6.10) | versions and readers named in the row |
| **Result review**: the card's panel, `## Review records` | the frozen subject `result-subject-<sha16>`, records with `surface="result"` | `source_ref`, `state/review_ledger/`, or the reviewer's excerpts |
| **Canonical versus execution roots**: Project, fork and task views | the installation's data root; a helper's drive | `install_identity`, the task's pointers |

A source is saved before the view that names it. No retelling replaces my human's words that govern a work, and no note of mine changes a verdict. No card or summary proves that a helper or a file exists, and a receipt of a send proves no reading (`supervisor/terminal_delivery.py`). A stored path gives no right to another installation, and a copied root gets its own identity.

### 10.2 Closed roads

- **Not a map of my body that only work on my body receives**, because I must know my abilities in every task (BIBLE P1).
- **Not whole books in every request**, because with them Max, my fullest memory mode, did not fit common windows.
- **Not a keyword search that picks my manuals**, because choosing what to read is my judgment (BIBLE P5); the host names a path's manual (`domains.toml`).
- **Not a refusal to commit when a chapter was not read or a manual not touched**, because a forced edit documents nothing (BIBLE P3).
- **Not tracked copies of code maps**, because every source change would have to rebuild them.
- **Not a size cap on whole books or on each chapter, nor files that grant one chapter more room, nor a limit of its own for one text of the first request**, because such limits were paid for by deleting reasons; a chapter must fit one `read_file` (`tests/test_reference_book_budgets.py`).
- **Not a register of my failure patterns in every request, nor reflections that the host writes after a task**, because a lesson belongs where it acts (§6.15).
- **Not connectors that filter events**, because dropping one as unimportant judges in my place (§12).
- **Not a preview, before I write a telling, of how my next start would fit the window**, because its numbers made good tellings look like a loss.
- **Not a separate directory of decision records**, because whoever changes a rule should read the reason beside it.
