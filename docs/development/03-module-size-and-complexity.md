# Module Size & Complexity, stores, shortened views

Read this when you come near a size limit, split a module or change how a fact reaches its readers. It says what a frequent read may cost, what a shortened view can prove, how one task continues another, and what a hidden room or widget may keep doing. Most rules name the test or the checklist item that enforces them, or say that nothing does.

### Size limits

Modules aim at about 1,000 lines, so that whoever changes one sees its whole responsibility in one reading (BIBLE P7). Every `.py` file counts, and in `web/` every `.js` file, but not folders named `tests`, `assets`, `build` or `dist`, dependencies, caches or, in `web/`, vendored and minified code. Chapters, prompts and the first request have limits of their own (chapter 02, "Size rule").

| Size | What it asks of you |
|---|---|
| 1,001–1,500 lines | an entry in `BAND_PATHS`, whether or not your change touches the module |
| 1,501–1,600 lines | an entry in `BAND_PATHS` once a change touches the module |
| either of the two, when your change touches the module | a reason in the entry why the module stays whole; it may be replaced but not dropped |
| more than 1,600 lines (`GIANT_PATHS`) | refused, except in modules listed already |
| more than 200,000 bytes (`BYTE_DEBT`) | refused, except in modules listed already, whose sizes may only shrink |
| a Python function of more than 300 lines (`FUNCTION_DEBT`) | refused, except in functions listed already, in `devtools/` and in the entrypoints of `FUNCTION_COUNT_EXCLUDED_FILES` |
| a function of more than 150 lines or with more than eight parameters | nothing is blocked; ask whether it does too much |

`size_ratchet_manifest.py` holds the lists, and an entry that no longer matches the tree fails the check as a missing one does. `scripts/regenerate_size_ratchet.py` rewrites them, takes a reason with `--band-rationale PATH=TEXT` and refuses new entries in the other three lists: whatever newly passes one of those limits has to become simpler, and no reason or label replaces that. A renamed module counts as new, but a listed function may move to one other file.

The `size_ratchet` lane of CI runs the check after a merge into `ouroboros` and on a release tag, where a failure stops the release. The ordinary local checks only warn. When you run the lane yourself, name the commit your work starts from in `OURO_SIZE_RATCHET_BASE_REF`: without a name that Git can resolve it silently compares the code with the parent of HEAD and skips the size rule.

### Paying down a size cap

When a change meets one of these limits, or the size rule for what every request carries, make room by removing what readers no longer need. In code, simplify the control and data flow, delete dead code and re-exports without a caller (a test that only checks their presence is not one), and use the module that already keeps a fact. In texts, remove stale descriptions, history and facts that another place owns. The inside of a mechanism moves from `prompts/SYSTEM.md` or a tool description to the chapter that owns it; what a mind needs to choose or use the tool stays.

Judge a new wording by its clarity, never by the bytes it saves, and do not pay with the opening of a chapter. Tighter formatting, a file made only to hold the overflow, a passthrough with one caller, and bytes won by dropping comments, docstrings, messages, tests, reasons or qualifiers that carry a contract are defects.

**Extracting a module is the last resort,** when nothing is left to simplify, delete or reuse, and right only at a natural boundary: the new module has its own reason to change, an explicit contract, a real caller and no import back into the old one. The owner approved one exception, for old modules that set their values anew at every start: a part taken out of such a module may read these values through a small function that imports the old module when called. Each such part needs its row in `LEAVES` in `tests/test_module_handle_extraction.py`, or nothing checks it (those of `tool_access.py`: `tests/test_tool_access_extraction.py`). Only the owner can allow this for one more old module.

When nothing honest fits, a module of 1,001 to 1,600 lines gets its reason in the list; for the totals of the size rule only the repository owner's label `book-growth` helps. CHECKLISTS item 27 `size_cap_paydown` advises on this.

### Pragmatic SOLID

- **Single responsibility:** a module has one coherent reason to change and one authority over it.
- **Open/closed:** extend a stable seam that keeps its contract, and leave unrelated callers alone.
- **Liskov substitution:** another implementation keeps the behaviour its callers can see.
- **Interface segregation:** depend only on the capabilities you need.
- **Dependency inversion:** a policy depends on a small contract that the host owns, never on the details of one provider.

None of this asks for a class hierarchy or a framework. The size of a diff alone proves no needless complexity: a finding names the needless piece and the simpler way that keeps the same abilities. Only review checks this (`architecture_fit`).

### Shared behavior and data-flow changes

Before you change a fact that several parts share, name who decides it, what identifies it, how far it reaches, and everyone who writes or reads it. That includes readers whose input shifts though you do not touch them, and writers that nobody reads any more. Live and after a recovery the fact must mean the same if both are equally fresh; where they rightly differ, say why. Prove the behaviour where it is used, not by a helper function. Only review checks this (`implicit_contracts`).

### Invariant: Projection over replay (hot readers of growing stores)

A page or a prompt that is built again and again must learn what is true now without replaying the past. The transaction that changes a fact therefore also writes it where a reader finds it by address (ARCHITECTURE §10 invariant 10).

**Copy the facts in one short transaction, then close it,** outside the queue lock and, as a rule, before anything is decoded or drawn. An open read lets the store's log grow or, with a rollback journal, lets no writer commit (`store.py`). A decision taken under the queue lock gets its facts read before the lock. What cannot be read stays unknown, because an empty list would claim that the read succeeded. Whoever then changes a row reads it again in its own transaction. Code: `store_hot_facts.py`, `store_task_cards.py`, `gateway/main_decisions.py`; `tests/test_hot_facts*.py`, `tests/test_main_decisions_reads.py`.

**Passive GET: a read for display writes nothing** once a store is ready. There are three exceptions: Recall may log that it was used, without content; a fact about a provider that the request had to fetch anyway may be stored (`vision_routing.py`); and a display may create an empty usage store, unless older usage history waits to be imported (`usage_store.py`, `tests/test_usage_store.py`). None of them allows an extra network call or a change of control state. Some such reads still break the rule, for example the skill catalog, `GET /api/evolution-data` and first looks at old records (`places.py`, `place_arrivals.py`); add none.

**A public view names the fields it shows** of a pause, a stop, a refusal, a delegated run, a queued task or nested evidence (`work_stop_view.py`). Never copy such a record whole into a view and never rely on a list of what to leave out, because it also holds private recovery data. The columns for control code and the answer of `GET /api/tasks/{id}` can carry a whole pause or stop: before you show it anywhere else, pass it through `stop_view`, and a refusal through `refusal_view`. The ordinary fields of a task list pass through unless `gateway/task_list_projection.py` names them, so name a new heavy field there (`tests/test_stop_projection_and_context_recovery.py`).

**Measure growth at the reader.** While nothing changes, what the host does again and again should cost the same, however much work has finished or is live. Finished history may slow a recurring pass only where its decision must read that history. `tests/test_cost_contract.py` lengthens the history and `tests/test_cost_live_set.py` the set of live work; both cover chosen paths and mark as expected failures those whose cost still grows. Declare a new recurring pass of the supervisor loop in `HOST_DUTIES` (`server_maintenance.py`) and in `COMPANION_COUNTERS` (`tests/test_cost_contract.py`), and a maintenance job in `maintenance.JOBS`.

**Before you add a cache,** see if one of these will do: a writer that also writes the fact its readers ask for (`dialogue_store.py`, `delegate_custody_current.py`), a capture in one step (`store_capture.py`), a bounded tail (`jsonl_tail.py`) and reuse while the source is the same, never by age (`skill_discovery_reuse.py`).

A new growing store gets a row in PERSISTENCE, which says who writes it and what removes it, and a place in `storage.PLACES` if no listed place covers it. CHECKLISTS item 9 `perf_lifecycle` asks about all this as advice.

### Changing or moving a store

**Working code reads only the current form of a record;** only imports and readers of history decode an old one. A reader of `settings.json` adapts an old form in memory and saves it only under the settings lock (`config.py`). A few readers still know two forms. Whoever changes one of them makes it read only the current form, and proves on old data that the import opens the old file and takes in again what an older version writes after a rollback.

**A new import** runs at startup, before the work that depends on it, and keeps the original bytes. That it has run is recorded in the data folder, never in the process, so a restored copy or a write by an older version makes it run again. Older imports differ: later additions to the old money journal are reported as `changed_after_import`, not merged (PERSISTENCE). While an import is owed, a display says what it does not know yet and starts nothing. A conversion as large as the history is a job in `maintenance.JOBS`: it can be resumed, and it changes a row only if the row is still as the job read it. Until it is done, a reader of Stop, Pause and delegated runs takes the full record of a row not yet converted and writes nothing. An import is retired only when the owner of the repository accepts which upgrade will stop working, never for its age.

**Close the transaction before you decode,** call anything outside or fork. A fork while you hold a store connection hangs for good. Decode inside only when the read decides a write, as in `store.update_task`, or fills missing control columns from the same row.

**Memory has one writer at a time,** or older text could replace newer. Every path that writes a shelf of notes takes its `knowledge_write_lock` (`knowledge.py`), and every change of the scratchpad goes through `mutate_scratchpad_blocks` (`memory.py`).

**Whoever renames a live database or hands it to an older version** first stops its users and calls `store.prepare_handoff`, or committed rows can stay behind. Where the file system has no locks of its own, hold `store.name_lock` during that call. A whole data folder moves through `store.prepare_store_move`.

Tests: `tests/test_store.py`, `tests/test_store_connections.py`, `tests/test_store_journal.py`, `tests/test_store_boot.py`, `tests/test_store_legacy_reconcile.py`.

### Invariant: Source-complete decision pipeline

Whatever carries memory, results or reviews from one mind to the next works in this order: the producer saves the full source, readers get a shorter view of it, somebody decides, and cleanup comes last.

**Save first, then announce.** Save the complete event or file before you publish a lasting view of it or wake a reader. The saved original decides identity, order, bytes and integrity, never a cache or an index. Live dialogue is the exception: a row may reach the screen while its save is still waiting, and that save can fail. Offer Reply only when the saved address has arrived (CLIENT_CONTRACT "Merging live frames and history").

**A view says what it lacks,** whether that was kept, and whether and how this reader can open it. When a tool result is cut for the mind, its exact text, with any secret the tool did not mask, is saved and read back first. If that fails, the cut text is still delivered, marked `FULL_RESULT_SOURCE_UNAVAILABLE=true` and without an address. An answer of a skill's own process larger than `_RESULT_CAP` (`extension_process_runner.py`) is not cut but lost: the call ends as an error.

**Whoever decides opens the original.** Whoever is about to give a PASS, to rewrite destructively or to replace a contract opens the named source first and abstains when that is impossible. The host takes no vote away for what a reviewer did not open (chapter 05). A reviewer who has only a packet judges the text shown and names what stays unverified, and such a gap alone does not fail a result. One with tools reads the kept copies, because a live file may have changed.

**Cleanup comes last.** Before a work folder is deleted, everything that a result, a review, an identity decision or a summary refers to is kept or copied to its lasting home.

**Doubt never changes an answer already paid for.** Record a doubt about its route, account or form beside it. Votes are counted question by question: an answer that did not arrive, cannot be read or belongs to another reviewer or subject gives none, and a missing part does not cancel the rest.

CHECKLISTS item 20 `source_completeness` asks about all of this; `tests/test_tool_output_source_retention.py` covers a save that fails.

#### Review presentation adapters

The modules that draw a review on a task card show what its producers recorded and decide nothing. A model that was only asked for is never shown as the one that ran, and whatever a record lacks stays a visible gap. Code: `web/modules/review_presentation.js`, `review_opinions.js`, `review_dom_patch.js`, `review_record_card.js`, `harness_presentation.js`; `review_execution_projection.py`, from which the ledger takes facts (`review_ledger.py`), `gateway/task_reviews.py` (exports mask secrets); `web/tests/review_presentation.test.js`.

#### Context and growth matrix

A new store that is read often gets a row in ARCHITECTURE §10 "Continuity data-flow map" and an entry here that names the proof that its reads do not get dearer as it grows. Nothing checks this.

- **Chat and biography** (`dialogue_store.py`, `memory_view.py`): opening a room costs its page, never another room's history. One known debt: the memory view reads the whole stored tail.
- **Skills reviewed for a root task** (`skill_readiness.py`) come from the hot index of reviews, at most the newest 512 rows about skills, and the answer does not say when there were more.
- **Plans, reviews and execution** stand in ARCHITECTURE §10.1; `tests/test_review_change_child.py` and `tests/test_review_claim_cost_projection.py` measure only parts of their growth.

### Invariant: Continuation authority and bounded role projections

One task continues another only through Continue, which a person presses, a program requests or a mind chooses with `continue_task`. The earlier task records its single successor in `continued_by` before the new task is admitted, and only that record, once the task is admitted, proves a continuation. Never infer a predecessor from the chat or from a task's metadata, because a guess can take the result of the wrong work for its own (ARCHITECTURE §10 invariant 27).

The successor, its helpers and its delegated runs all see the direct predecessor through the same short brief (`main_context_authority.py`, `contracts/task_contract.py`). It invents no summary and lists every omitted field; `get_task_result(task_id=…, include_authority=True)` opens the record itself, without raw traces such as tool calls. Only the successor also gets the notes of the earlier mind, and work started with declared inputs gets no more than the identity of the earlier task and the list of what is missing (`tests/test_continuation_context_authority.py`; ARCHITECTURE §6.8 "Continue after interruption or an unfinished author stop").

### Invariant: UI resources carry a disposer

Whatever a view takes for longer than one call, it returns or records together with the function that releases it, and its `destroy()` releases all of it: `ws.on(...)` subscriptions, `document` and `window` listeners, observers, timers, `requestAnimationFrame` loops and `EventSource` streams.

Some views stay alive after the owner leaves them. A visited room stays in the page, with its reading place, its forms and unsent work; while it is away it stops polling and painting but finishes its sends. A framed widget set to Keep running goes on working on the Widgets page. Hidden pages and Dashboard tabs keep their state and needed subscriptions, as Logs does. Any other view that is closed or replaced releases what it holds. Stop ends a kept widget, deleting its Project ends a kept room once its pending work is safe, and a reload ends both.

A reply that arrives late checks that its view still lives before it changes state. A module widget gets a moment to save before its frame is removed, but not when the page closes, so it must save while it runs (ARCHITECTURE §3 "Extensions and Widgets").

Browser tests count what a Project room leaves behind (`tests/test_ui_smoke_project_continuity.py`, `tests/test_room_suspension_browser.py`). Both are red while a known leak of socket listeners is open (issue #5885).

### Invariant: Embedded surfaces declare geometry and refresh semantics

Whoever adds an embedded or framed surface settles four things or says why one can be left out: how large it may grow and who scrolls the rest, how each long-lived resource is released, what it shows while it refreshes, streams or fails, and on which real consumer its look is checked.

The height of a framed widget is bounded, and a new height must not change the width its content is laid out in. Where a frame's size feeds back into its content, check it in the browser engine concerned, with a real widget or a production fixture long enough to wrap, and wait until nothing changes.

The log of widget faults (`widget_fault`) is never evidence that work was done.

CHECKLISTS item 9 `perf_lifecycle` asks about this as advice. Tests: `web/tests/widgets_geometry_polling.test.js`, `web/tests/widget_fault_report.test.js`, `tests/test_widgets_ui_browser*.py`.
