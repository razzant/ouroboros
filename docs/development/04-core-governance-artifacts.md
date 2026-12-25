# Core Governance Artifacts: who reads what, context modes

Read this when you change what Ouroboros or a reviewer is shown: a rule, a conversation, an old review or any shortened text. It says who receives which governance text, whose words a plan rests on and how a cut is made visible.

### Invariant: Full availability in reasoning flows

Four texts govern Ouroboros's body, its own code. `BIBLE.md` holds the values, ARCHITECTURE (`docs/ARCHITECTURE.md`) describes the parts and why they are so, DEVELOPMENT (`docs/DEVELOPMENT.md`) says how to change them, and DESIGN holds the rules of the product's interface. Whoever reasons about one of these subjects receives the texts that apply to it, whole or as addresses to open, and the request names what is missing. Otherwise a reviewer could pass a change without having seen the rule it breaks.

That a text was available, that it was delivered, and that somebody read and applied it are three facts, and none of them may be recorded as another. A map gives titles, headings and addresses without the text, so it proves only the first. A reviewer with tools can open the addresses. A reviewer without tools has a single packet of text and can open nothing. The Body Map (`reference_books.body_map`) is a map of ARCHITECTURE and DEVELOPMENT that also holds the opening of each ARCHITECTURE chapter, and Ouroboros has it in view in every context mode.

This is the register of who receives what. In it *whole* means that the text stands in the request. There are two exceptions, and both concern readers that have tools: the council on a plan that changes the body, and the reviewers of a skill as far as the chapters go. They do not find the text in the request and are told to read it in full.

| Who reasons | `BIBLE.md` | ARCHITECTURE | DEVELOPMENT |
|---|---|---|---|
| Ouroboros itself in every turn, task and helper (`ouroboros/context.py`), and in a wake of consciousness, a turn of Main that nobody typed (`handle_wake_direct` in `ouroboros/consciousness.py`) | whole | the Body Map; chapters are read on demand | read on demand at the addresses in the Map; whole, as a block of its own, for a task whose contract sets `context_requires_development` |
| Reviewers of a change to the body (`ouroboros/tools/review.py`) | whole | chapter 10 whole, a map of the rest; without tools also the sections that name a touched file, as far as they fit | chapter 05 and the chapters that name a touched file, each only if it fits; without tools, first the sections that name it; a map of the rest |
| Reviewers of a change to another repository | not given | not given; instead a map of that repository's own documents | not given |
| The council of reviewers on a body plan, a plan that changes the body (`ouroboros/tools/plan_review.py`) | whole | chapters 10 and 11 whole, then the chapters that own a file the plan declares and the sections of others that name one; a map of the rest | the chapters that own a declared file; a map of the rest |
| The council on any other plan | not given | not given | not given |
| Reviewers of a skill (`ouroboros/tools/review_skill.py`) | whole | chapters 10, 12 and 13 whole, also 12.1 or 13.1 for a skill of the kind that chapter is about; a map of the rest | chapter 03 whole; a map of the rest |
| Reviewers of a task's result (`review_change(subject="result")`) | not given | not given | not given |
| Deep self-review of the whole system (`ouroboros/deep_self_review.py`) | whole | chapter 10 whole, a map of the rest | chapter 05 if it fits; a map of the rest |

A rule that binds a skill of any kind stands in chapter 10, 12 or 13 of ARCHITECTURE or in chapter 03 here, never only in 12.1 or 13.1, because most reviewers of skills are not given those two.

**Review surfaces.** The reviews of changes and of skills and the deep self-review ask one function for their texts, `governance_context()` in `ouroboros/tools/governance_context.py`, so that all of them judge by the same rules. Which rules apply to a change follows from what its repository is, never from the name of a folder or a branch (`review_body_fact.layer_for`). The body and its recognized copies are judged by the rules of the body. Any other repository is judged only by the universal `Change Review Checklist` and by what its own documents promise; the code calls this layer `core` and that of the body `body`. Its reviewers are told of no constitution (`review_prompt_text.review_preamble`), and the record of the review lists the texts of the body as `not_applicable`. The same holds for a folder that Git cannot identify, unless the call raises it to the body with `treat_as_body=true`, and nothing else can be raised. The rules come from the installed body, the version that runs now, because a change made in a separate copy could otherwise rewrite the rule it is judged by. An edit of the installed files themselves is judged by its own version (ARCHITECTURE §10 invariant 30), and so is one in a checkout that the operator lane reviews (chapter 05).

No governance text is cut at a length to make it fit. Whole chapters or sections are left out instead, and the reviewer is told which, apart from the rest of a chapter that gave a packet only some of its sections. A share of the reviewer's window decides first what is taken, and for a reviewer without tools the measured size of the packet has the last word (ARCHITECTURE §6.10 "Governance delivery"). Which sections belong to a change is found by `ouroboros/tools/book_matches.py`: those that name a touched file, the words that introduce them, and what they cite by its title. The rest of their chapters comes last, if there is room.

**One brief for two questions.** A reviewer of a change who has tools is asked in one brief whether the change is right and whether it fits everything around it. The governance texts stand there once, in Part 1, and serve both questions. Part 2 adds the checklist section `Coupling questions`, the list of sources to read in full, an index of the repository and the answers of earlier rounds (`ouroboros/tools/review_brief_coupling.py`).

**An early look** at a change, the preflight, is given by one reviewer that Ouroboros names, an enabled row of the owner's list `OUROBOROS_SUBAGENTS`. It gets the texts that a review of the same subject gets. `preflight_review` and the look that `commit_reviewed` offers read the working files of the body. `review_change(surface="preflight")` can be given another change or another repository, and the rules follow that subject.

**Skills.** The chapters in the table say what a skill may touch. Two contracts of the host are delivered in the same way, the PluginAPI and the validator of widgets (`SKILL_PLUGIN_API_PATH`, `SKILL_UI_VALIDATION_PATH`). A skill whose manifest says `type: extension` brings both, because its code can register widgets that the manifest does not declare. Any other skill brings each only if its manifest declares something it governs. The tool is `skill_review`; `review_change` refuses `subject="skill"`.

**Required reading is a minimum.** For a change to the body, `ouroboros/tools/scope_required_sources.py` lists what a reviewer with tools has to read in full: every touched protected file, prompt and frozen contract, with the files that belong to it (ARCHITECTURE §6.10 "The coupling question (Part 2 of the brief)"). The list is a floor and never a ceiling, and for another repository it is empty. No changed line is left out of the diff, and one too long for the brief comes as pages to read. How much a reviewer has read, or how large its window is, takes away no vote and buys no further review (chapter 05, "Review pool and paid cycles").

### Plan review

With `plan_task` Ouroboros asks a council of reviewers about an intention before the work starts. The council gets the texts of the body only for a body plan. The declared `affected_paths` decide whether a plan is one, never its prose or its kind (BIBLE P5), or a plan for a slide deck that mentions a file would carry the whole constitution. It is enough that one path lies in the installed body or in a recognized copy of it, wherever that copy is. A path to the files of an installed skill does not count. If no path is declared, which is also the case when the council is asked to read a request before there is a plan, two things must hold together. The task declares `context_requires_self_body_docs=true`, and `task_design_source` finds a body for it. It finds the installed one for a task without a folder, and otherwise only a folder that is the body or a copy of it. Main, the current folder or an empty list `[]` alone proves nothing (`plan_is_body` in `ouroboros/tools/plan_ask.py`).

`plan_body_pack.body_governance` builds what the council on a body plan reads. Every member reads `BIBLE.md`, the key invariants (chapter 10) and the frozen contracts (chapter 11) whole, even when Ouroboros itself plans in Low or Nano, because a plan can break any of them without naming it. A member whose window cannot hold these three texts is not asked, and the others still get everything. The declared files choose the rest, and the domain manifest, the table of modules and their manuals, says which chapters own them. What is not given is named, so that a member knows what it has not read. The author of any plan may attach as evidence what the council needs.

A member with tools has to read those three texts in full, starts from the chosen chapters and finds the rest through the Body Map. In a managed deployment its engine cannot reach Ouroboros's own checkout, so it reads copies placed for the question, or finds the texts in its request if one cannot be placed. A member without tools gets the texts in its packet, the chosen ones as far as its window holds them, and an index of both books. What was left out is named in the packet and beside that member in the plan's record (`books_left_out`), where the author sees it.

If `BIBLE.md` is missing or ARCHITECTURE cannot be put together, the question is refused with `PlanPacketError` and nobody is asked. Evidence that could not be attached is named with the reason (`ouroboros/tools/plan_packet.py`). A member that is asked again continues only its own conversation, and the record then says `continued=true`. For a session of an outside agent that conversation is its thread. For a member without tools it is the messages it was sent and its own answer, with the rules as they stand now put in front in place of the earlier ones. If the conversation cannot be read or no longer fits the member's window, the question goes out fresh and whole as `continued=false`, never with a transcript that is borrowed or made up. An API model with the host's read tools always starts fresh (ARCHITECTURE §6.5 "Plan construction and review").

A plan is read in the folder where its task works: the workspace or the folder of the room comes before a body candidate, the private copy in which a task changes the body (`plan_ask.planning_roots`). If that folder is missing the question is refused, and Ouroboros's own checkout never takes its place. A file can be attached only if `read_file` would open it for this task (`read_admission`), and the data folder is closed except for the task's own stores. The files of an installed skill lie there too, so they are refused as `denied_path`, and naming one does not turn a plan into a body plan.

### DESIGN delivery

Whoever changes the interface needs the section "Design bible" of DESIGN before the first change, because the headings alone lead to a rule about layout and leave out the principles behind it. So the first request carries this section whole in every context mode, with the headings of the rest. Whose text it is depends on the work (`context_layout.author_design_source`):

- Work on the body or on a recognized copy of it gets the text of that copy.
- Any other task that declares `context_requires_self_body_docs=true` gets the installed text, whatever its folder.
- Work without a folder gets the installed text too, unless it is known to belong to another project.
- Other work in a folder has only the address in the Body Map.

In a tight request the headings stand in for the section, and where the task cannot open files, only the title of the section with a note. So look at what you really hold before you change the interface (ARCHITECTURE §6.6 "What yields first at a start").

A delegated run, a session of an outside coding agent, gets this view for the folder of the work in its start instructions, beside the work order and not in it. The text, its path and its SHA-256 come from one reading after the folder is prepared, so the digest belongs to the text that was sent (`session_design_navigation`). Of `BIBLE.md` a run on the body gets only the path and the digest, with the order to read Principle 1 before its first proposal. Reviewers judge by the installed DESIGN. The council on a body plan gets its headings, so attach the sections your plan rests on, because not every member can open them. The reviewers of a change get what ARCHITECTURE §6.4 selects, with a note on what is missing.

### Old reviews in Ouroboros's view

The reviews of a long work pile up in Ouroboros's context, and only Ouroboros chooses which of them it sees in short, with `review_notes` in `compact_context`. Code never shortens one because it is old, because its change was merged or because the work has ended, since what still matters in a dispute is a judgment (BIBLE P5). Only when the window cannot hold the request may the host show a review whose change has ended as the list of its decisions, with the address of the whole text (`review_resident_rows.decision_list_row`). Always in full view are the plan in force, where the author and each reviewer stand now, and what is open, deferred or pending.

Ouroboros shortens with notes. A note is a short remark with its reason, bound to the decisions it names exactly, and what one call of `compact_context` selects is saved as one choice. A note can stand in place of the words of one decision, or in place of several decisions that have become history. Once a change has ended (`concluded`), a note can also cover settled answers of its reviewers, and there it replaces nothing. Each answer keeps its row with every finding whole, unless a note rewords that finding. What gets shorter is the reviewer's letter, the original answer that is shown beside these rows: it gives the number of each recorded finding instead of repeating its text, gives both numbers where two findings are equal, and keeps every other word. A note of this kind holds only as long as the fact that ended the change, for example its merge. If another fact ends the change later, if the change is worked on again, or if this task may no longer open the source of an answer (`read_admission`), all the words return.

Every choice can be withdrawn, the last one too. None of them gives a verdict, closes anything or changes what a paid reviewer was sent, and the saved choice keeps the list of the decisions it covers and the notes it came from.

Whoever changes this code (`ouroboros/review_history_view.py`) keeps six things:

- A decision is written once and referred to wherever it would repeat.
- A field the code does not know stays whole. A text whose note cannot be read stays whole too, and the gap is named.
- A choice is checked against the exact version of each decision it names: when it is made, and again whenever a new packet is built from it, or a context after a restart.
- A row that has been sent stays as it is until the view is rewritten, and an unchanged row is not sent again. This keeps the cached prefix, the beginning of a request that a provider need not read anew.
- Notes that still stand are carried into the next choice. At a Continue the successor receives their words, not the choice itself.
- With `review_transfers` Ouroboros declares that the plan in force has taken over the decisions of an attachment to an earlier plan, and the view then shows that declaration in place of the attachment. When the attachment or the plan has changed since, the declaration no longer fits and the attachment is shown whole again.

(ARCHITECTURE §6.10 "Review ledger record", §6.5 "Plan construction and review"; `tests/test_review_history_view.py`, `tests/test_review_finding_notes.py`.)

### Context mode (Nano / Low / Max)

The mode decides how much of its memory and of the Body Map Ouroboros has in its own context. No mode and no folder adds a chapter of ARCHITECTURE or DEVELOPMENT. A telling is a short text in which Ouroboros has retold older rows.

- **Max** needs room for the whole Body Map, the shortest tellings of the whole memory and the work. Where these do not fit, that work runs in a temporary Low, while the owner's choice stays Max.
- **Below Max** the Map stands whole beside the tellings as long as there is room. When room runs out, the Map gives way first, down to titles and addresses, and only after that may a part of the memory become shorter than its telling, because the chapters behind the Map can be opened again.
- **In a Nano that the owner chose** the same order holds, even for a model whose window is unknown.

The Map gives way in two more cases: when the task requires a handbook that needs the room, and when a provider goes on refusing a request for its size (BIBLE P1, ARCHITECTURE §6.6).

A change here keeps four things. Work that the window has taken from Max to Low is not raised by a restart or another account; Ouroboros itself asks for Max, for its next request, with `compact_context(view_address=["mode:max"])` (ARCHITECTURE §6.6, `tests/test_max_return.py`). Work taken to Nano goes back to Low by itself once the route it runs on has room for a start in Low (`leave_nano` in `ouroboros/window_learning.py`). The Low and Nano that the owner chose keep their own targets, but no target shortens a text Ouroboros chose to read or the words of people that govern the work; only the window can. A switch of model or account keeps the view already sent while it fits (`tests/test_context_economy_window.py`), and a return from a fallback model restores the view held before it (`tests/test_primary_view_return.py`). And no mode touches the core that is always whole or the review of changes (BIBLE P1, P3).

### Invariant: Exact premises with explicit source ownership

**A plan rests on what was really said.** The council gets the conversation of the room as it is kept, both sides, with the exact options of a question and the exact answer (`ouroboros/dialogue_evidence.py`, `ouroboros/tools/plan_dialogue.py`). Each member receives as many of the newest whole rows as its window holds and the line numbers of the rest. Add no separate limit for dialogue. Never build the premise from Ouroboros's own view of the room, where older talk may already be retold, or from the list of the owner's words for one task (`_accept_owner_directives`), which holds one side of the talk.

**A line ends at the newline byte.** Split a JSONL file and the numbered lines of a captured conversation there and nowhere else, never with `str.splitlines()`. A message may hold U+2028 or U+0085, and such a split would tear its row in two and shift the number of every later line. Some readers of local logs still do it.

**The line a task wrote about itself.** What a task says it is doing now (`update_focus`, `ouroboros/focus.py`) is its own line with a date and an author. Show it as data, never as an instruction of the owner. Read it from the main record of the task, not from a copy in the data folder of one run, and keep apart a task that wrote no line and a record that could not be read, which the request reports as `own focus unavailable`. If the line changes while a round is being prepared, append the new one, leave what was sent as it is and measure the request again (`tests/test_self_focus_context.py`).

### Invariant: Compaction must earn its rewrite

**The host makes room without a model.** It shortens Ouroboros's running work when a known window would leave no room for the reply, or when a provider refuses a request for its size. Addresses and shorter forms then stand in place of text (ARCHITECTURE §6.6). No helper model writes a summary, because it would stand where only Ouroboros's own telling may stand (BIBLE P1). Such a step has to earn its rewrite. It counts only if the measured request becomes smaller, and otherwise the text stays as it was (`no_measurable_shrink`), because every rewrite costs the cached prefix.

**Ouroboros folds its own work.** With `compact_context` it puts a note of its own, the `working_note`, in place of its own finished words and tool results. A fold without a note is refused as `authored_note_required`. Looking at the view, restoring a source in a separate call and choosing a form of the memory need none. Only an API reviewer with the host's read tools has to pass a `working_note` to restore, and it may be empty. Unlike a step of the host, a fold does not have to make the request smaller; the request only has to fit its window.

A fold leaves whole the words of people that govern the work, what Ouroboros has said to people, messages that arrived after the view it chose from, and parts of a provider's protocol that cannot be read or are not finished. Earlier notes stay in their place unless the new note names them as merged. A fold takes only what was really shown. The text of the request that went out proves that, never the id of a call, because an id can be used again and a position can shift. Neither showing a text nor leaving it out proves that it was understood.

Test a change here on the request as it finally goes out, after a restore from saved state in a new process, and with both sides of the dialogue: `tests/test_compaction.py`, `tests/test_main_authored_context.py`, `tests/test_context_source_view.py`, `tests/test_delivery_dialogue_context.py`.

### Invariant: No silent truncation

Whatever is shown shorter than its source says so where its reader sees it, or a part would be taken for the whole. It names what is missing and the source this reader can open, or it says that there is none. `BIBLE.md`, the system prompts and Ouroboros's identity are never cut (BIBLE P1).

- **A governance text that does not fit.** What a flow requires is never replaced by a shorter version; a change too large for its reviewers is split instead (BIBLE P3). A packet that cannot hold the rules and every changed line is not sent. The reviewers without tools are then recorded as `not_dispatched` with the cause, and the review goes on if the counted reviewers with tools are still enough for a verdict (chapter 05). Otherwise nobody is asked, and nobody is asked either if the brief of even one reviewer with tools cannot be built. A note about a gap accompanies such a refusal and never replaces it.
- **A governance text that is missing.** Four flows refuse to go on: the council on a body plan without `BIBLE.md` or ARCHITECTURE, the deep self-review without `BIBLE.md`, the review of a change, a skill or a result without its checklist, and a task without the handbook it requires. Elsewhere the request names the gap in the place of the text, `[⚠️ OMISSION: …]` in a review and `Reference book source unavailable: …` in Ouroboros's own context, for a missing ARCHITECTURE too. Two places do not name the gap yet. Without `BIBLE.md` Ouroboros's own context keeps only the heading, and when a book cannot be put together the record of a review says so but its request does not.
- **A tool result** that is cut for Ouroboros is first saved whole, whichever tool gave it (chapter 03, "Invariant: Source-complete decision pipeline"). The shortened form says how the call ended, why the host cut it, which ranges it shows and lacks, and whether the source was kept, because the save can fail. The page size of a tool that pages its own output is not such a cut, and a record of reading counts only the ranges its reader was shown.
- **A map** delivers no chapter, at most its opening. That goes for the short form of the Body Map, the navigation of a book by chapters (`context_layout.book_navigation`), a list of headings and a pointer. A reviewer of a change who can open no file gets the names of a chapter's sections without their lines, except in a chapter the change touches; a member of a plan's council gets every line, because it may ask the author for them. Never shorten a document with `[:N]`; give whole chapters, whole sections or an address.
- **A string** is shortened by one of two functions, and both mark the cut with `⚠️ OMISSION NOTE`. `utils.truncate_review_artifact` makes a preview and lets a small excess pass whole, because a cut that saves less than its own note only loses text. `utils.truncate_within_limit` keeps a hard limit of a prompt or a message, with the note inside it. If the limit is too small for the note it returns the bare beginning, so say beside the field that it was cut. Do not write `text[:cap] + marker` by hand, which can return more than it was given. Some older modules still do.
- **A list** cut with `[:N]` says how many items it leaves out, on review surfaces through `_outcome_receipts.disclosed_list_projection`. If a later step compares the whole list and nothing else keeps it, add a hash of all of it, as `receipt_identity_projection` does for the paths of a check. Shortening a list is allowed; hiding it breaks BIBLE P1.

`tests/test_tool_result_delivery.py` holds this for tool results, `tests/test_owner_facing_honesty.py` for previews, and `tests/test_governance_context.py` and `tests/test_reference_book_pack_assembly.py` for governance texts. No test finds a new cut elsewhere, so review asks about it (CHECKLISTS item 20 `source_completeness`).

### Invariant: What a person reads whole stays whole

A cut with an `⚠️ OMISSION NOTE` is for what goes to a model, such as a review packet, a section of the context or a tool result, and keeps it within its limit. It gives no right to shorten what a person reads.

- **What people read**, such as a reviewer's reasons or an answer, stays reachable whole, in the details of a card or through the saved original that `response_ref` names. A cut that names no source would lose a part of the memory (BIBLE P1). A finding on a card may be shortened with a note, because the whole answer is named beside it. Lines of status, labels and cards are short on purpose (DESIGN, principle 7).
- **The closing text after a provider has failed** speaks only of attempts and retries that the record of the round shows, and never of a way out that this route does not have (`provider_recovery_hint`, `tests/test_provider_terminal_notice.py`).

`tests/test_owner_facing_honesty.py` holds both.

### Invariant: No "only if touched" gate for core artifacts

The files a change touches never decide whether the governance of the body reaches its reviewer, because a change can break a rule without touching or naming it. They decide only which further chapters and sections stand in the request and what has to be read in full. `BIBLE.md`, the key invariants, the checklist and the maps of both books come with every change to the body. `build_touched_file_pack` packs the changed files and has no say in this. Tests that look for the texts in the finished request enforce the rule (`tests/test_governance_context.py`); where a flow has no such test, only review does.

### When adding a new reasoning flow

A new flow that reasons about the structure or the standards of the body does three things.

1. It takes its texts from the function that already prepares them for its kind of reader, and it gets a row in the table above. For Ouroboros itself that is `ouroboros/context.py`, for a reviewer `governance_context()`, for a plan `plan_body_pack.body_governance`. ARCHITECTURE then arrives whole, as the Body Map with chapters to open, or as chosen chapters and sections with a map that names the rest. For a reader without tools the chosen ones have to hold what its judgment needs, because it can open nothing. `BIBLE.md` always comes whole.
2. If a text is missing or cannot be read, it writes a warning to the log and names the gap in the request, because the model that decides sees only the request. The loader that the reviews share names the gap but does not log it yet. A required text that cannot be delivered is refused ("Invariant: No silent truncation").
3. It gets a test that finds the texts in the finished request, as `tests/test_book_context_capture.py` does for Ouroboros and `tests/test_governance_context.py` for reviewers. This test is what enforces the rule. CHECKLISTS item 22 `context_building` asks about new files of data and memory, not about a new flow.
