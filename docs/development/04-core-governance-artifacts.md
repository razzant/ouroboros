# Core Governance Artifacts: who reads what, context modes

Read this when you change what Ouroboros or a reviewer is shown: a rule, a conversation, an old review or any shortened text. It says who receives which governance text, whose words a plan rests on and how a cut is made visible.

### Invariant: Full availability in reasoning flows

Four texts govern Ouroboros's body, its own code: `BIBLE.md` (the values), `docs/ARCHITECTURE.md` (the parts), `docs/DEVELOPMENT.md` (how to change them) and DESIGN (the interface). Whoever reasons about one of these subjects receives the texts that apply, whole or as addresses, and the request names what is missing.

That a text was available, that it was delivered, and that somebody read and applied it are three facts, and none may be recorded as another. A map gives titles, headings and addresses, so it proves only the first. A reviewer with tools can open the addresses; one without tools can open nothing. The Body Map (`reference_books.body_map`) is a map of both books with the opening of each ARCHITECTURE chapter.

In this table *whole* means that the text stands in the request or, if it grows too long, in a file it says to read. Two kinds of reader with tools are instead told to read it in full: the council on a body plan and, for the chapters alone, the reviewers of a skill.

| Who reasons | `BIBLE.md` | ARCHITECTURE | DEVELOPMENT |
|---|---|---|---|
| Ouroboros itself, in every turn, task, helper (`ouroboros/context.py`) and wake (`supervisor/worker_chat_lane.py`) | whole | the Body Map; chapters on demand | on demand; whole for a task whose contract sets `context_requires_development` |
| Reviewers of a change to the body (`ouroboros/tools/review.py`) | whole | chapter 10 whole, a map of the rest; without tools also the sections that name a touched file, as far as they fit | chapter 05 and the sections that name a touched file, as far as they fit; without tools also the rest of these chapters if there is room; a map of the rest |
| Reviewers of a change to another repository | not given | not given; a map of that repository's own documents | not given |
| The council on a body plan, a plan that changes the body (`ouroboros/tools/plan_review.py`) | whole | chapters 10 and 11 whole; the chapters that own a declared file and the sections that name one, without tools as far as they fit; a map of the rest | the chapters that own a declared file, without tools as far as they fit; a map of the rest |
| Reviewers of a skill (`ouroboros/tools/review_skill.py`) | whole | chapters 10, 12, 12.1, 13 and 13.1 whole; a map of the rest | chapter 03 whole; a map of the rest |
| The council on any other plan; reviewers of a task's result (`review_change(subject="result")`) | not given | not given | not given |
| Deep self-review (`ouroboros/deep_self_review.py`) | whole | chapter 10 whole, a map of the rest | chapter 05 if it fits; a map of the rest |

**Which rules apply** follows from what the repository is, never from the name of a folder or a branch. The reviews of changes and skills and the deep self-review take their texts from `governance_context()` in `ouroboros/tools/governance_context.py`. The body and its recognized copies are judged by the rules of the body. Any other repository is judged only by the universal `Change Review Checklist` and by what its own documents promise. So is a folder that neither Git nor the registry of copies can identify, unless `treat_as_body=true` raises it to the body; nothing else can. The rules come from the installed body, the version that runs now, or a change in a separate copy could rewrite the rule it is judged by. Only an edit of the installed files themselves, or of a checkout that the operator lane of `scripts/run_external_review.py` reviews, is judged by its own version; the script's contributor lane never allows that.

**No governance text is cut at a length to make it fit.** Whole chapters or sections are left out instead, and as a rule the reviewer is told which (ARCHITECTURE §6.10 "Governance delivery"). `ouroboros/tools/book_matches.py` finds the sections of a change by the file names in them, so it misses a rule that names no file.

A review of a skill also delivers the PluginAPI and the validator of widgets: both for `type: extension`, otherwise what the manifest calls for.

**Required reading is a minimum.** For a change to the body, `ouroboros/tools/scope_required_sources.py` lists what a reviewer with tools has to read in full: every touched protected file, prompt and frozen contract, with the files that belong to it. No changed line is left out of the diff (`ouroboros/tools/review_brief_coupling.py`). How much a reviewer has read, or how large its window is, takes away no vote and buys no further review (chapter 05, "Review pool and paid cycles").

### Plan review

With `plan_task` Ouroboros asks a council of reviewers about an intention before the work starts. The declared `affected_paths` decide whether it is a body plan, never its prose or its kind (BIBLE P5): one path in the installed body or a recognized copy is enough, except an installed skill's own files. A plan without a declared path is a body plan only if the task declares `context_requires_self_body_docs=true` and works in the body, in a copy of it or without a folder (`plan_is_body` in `ouroboros/tools/plan_ask.py`).

Every member of the council on a body plan reads `BIBLE.md` and chapters 10 and 11 of ARCHITECTURE whole, even when Ouroboros plans in Low or Nano, because a plan can break any of them without naming it. A member without tools whose window cannot hold these three texts is not asked. The declared files choose the rest, so §11.1, what each contract promises, comes along only if the plan declares a file that §11.1 owns or names. What is not given is named to the member, and what had no room also to the author (`books_left_out`), who may attach what the council needs.

If `BIBLE.md` is missing or ARCHITECTURE cannot be put together, the question is refused with `PLAN_ASK_PACK_INCOMPLETE` and nobody is asked (`ouroboros/tools/plan_ask.py`). A member that is asked again continues only its own conversation. If that cannot be read or no longer fits, and always for an API model with read tools, the question goes out fresh and whole (`continued=false`), never with a borrowed transcript (ARCHITECTURE §6.5 "Plan construction and review").

A plan is read in the folder where its task works. If that folder is missing the question is refused; Ouroboros's own checkout never takes its place. A file can be attached only if `read_file` would open it for this task, and the data folder, installed skills included, is closed except for the task's own stores (`denied_path`).

### DESIGN delivery

Whoever changes the interface needs the section "Design bible" of DESIGN before the first change. So in every context mode the first request of work on the body carries this section whole, from the copy it works on (`context_layout.author_design_source`). Other work gets the installed text if it has no folder or declares `context_requires_self_body_docs=true`, otherwise as a rule only the address in the Body Map. A tight request holds at most the headings instead of the section, so look at what you hold.

A delegated run, a session of an outside coding agent, gets it in its start instructions if it works in a copy of the body or, where the task itself gets it, in the task's own folder (`session_design_navigation`). Reviewers judge by the installed DESIGN. The council on a body plan gets only its headings, so attach the sections your plan rests on.

### Old reviews in Ouroboros's view

**Ouroboros itself chooses which old reviews it sees in short,** with `review_notes` in `compact_context`. Code never shortens one because it is old, its change was merged or the work has ended, since what still matters in a dispute is a judgment (BIBLE P5). Only if the window cannot hold the request may the host show a review whose change has ended as the list of its decisions, with the address of the whole text. Always in view, at most reworded by a note, are the plan in force, where the author and each reviewer stand now, and what is open, deferred or pending.

A note is a short remark with its reason, bound to the decisions it names. Only when a change has ended may a note also cover settled answers of reviewers, and each finding there stays whole unless the note rewords it. Every choice can be withdrawn, and none gives a verdict, closes anything or changes what a paid reviewer was sent. All the words return if the fact that ended the change no longer holds, or if the task may no longer open the source of an answer.

Whoever changes this code (`ouroboros/review_history_view.py`, `tests/test_review_history_view.py`, `tests/test_review_finding_notes.py`) keeps these things:

- A field the code does not know stays whole, and so does a text whose note cannot be read, with the gap named.
- A choice is checked against the exact version of each decision it names, when it is made and whenever a packet or a context is built from it.
- Until the view is rewritten, a sent row stays as it is; a new copy goes out only if the row's facts have changed since the last one.

### Context mode (Nano / Low / Max)

The mode decides how much of its memory and of the Body Map Ouroboros has in its own context. No mode adds a chapter of the books, and none touches the core that is always whole or the review of changes (BIBLE P1, P3). A change here keeps these rules (ARCHITECTURE §6.6):

- Max needs room for the whole Map, the whole memory in its shortest tellings, Ouroboros's own retellings of older rows, and the work. Work that does not fit runs in Low, while the owner's choice stays Max. A restart or another account does not raise it; Ouroboros asks for Max with `compact_context(view_address=["mode:max"])` (`tests/test_max_return.py`). Work taken to Nano goes back to Low by itself once its route has room (`ouroboros/window_learning.py`).
- Below Max the Map gives way first when room runs out, down to titles and addresses, and only then may a part of the memory become shorter than its telling.
- The size a mode aims at never shortens the range of a text that Ouroboros asked for or the words of people that govern the work; only the model's window can.

### Invariant: Exact premises with explicit source ownership

**A plan rests on what was really said.** The council gets the newest whole rows of the room's conversation that fit and the line numbers of the rest, both sides, with a question's exact options and answer, because a "yes" says nothing without its question (`ouroboros/dialogue_evidence.py`, `ouroboros/tools/plan_dialogue.py`). Add no separate limit for dialogue. Never build the premise from Ouroboros's own view of the room, where older talk may be retold, or from the list of the owner's words for one task, which goes along beside it, whole.

**A line ends at the newline byte.** Split a JSONL file and the numbered lines of a conversation there, never with `str.splitlines()`, because a message may hold U+2028 or U+0085.

**The line a task wrote about itself** with `update_focus` (`ouroboros/focus.py`) is data, never an instruction of the owner. Read it from the task's main record, not from a run's copy, and keep apart a task that wrote no line and a record that could not be read (`tests/test_self_focus_context.py`).

### Making room in running work

**The host makes room without a model.** When the window runs short, addresses and shorter forms stand in place of text (ARCHITECTURE §6.6). No helper model writes a summary, because only Ouroboros's own telling may stand there (BIBLE P1). Such a step counts only if the measured request becomes smaller.

**Ouroboros folds its own work.** With `compact_context` it puts a note of its own, the `working_note`, in place of its own finished words and tool results. A fold must have a note (only `fold_last_n` refuses a blank one), but need not make the request smaller. It leaves whole the words of people that govern the work, what Ouroboros has said to people, messages that arrived after the view it chose from, unreadable or unfinished parts of a provider's protocol, and earlier notes that the new one does not name as merged. It may replace only what the text of a sent request proves Ouroboros was shown; the id of a call proves nothing.

Test a change here on the request as it goes out, after a restore in a new process: `tests/test_compaction.py`, `tests/test_main_authored_context.py`, `tests/test_context_source_view.py`.

### Invariant: No silent truncation

Whatever is shown shorter than its source says so where its reader sees it, names what is missing and says where this reader can open it, if anywhere. `BIBLE.md`, the system prompts and Ouroboros's identity are never cut (BIBLE P1).

- **A governance text that does not fit** is never replaced by a shorter version; a change too large for its reviewers is split instead (BIBLE P3), except the merge of an official update. A packet that cannot hold the rules and every changed line is not sent. The reviewers without tools are then `not_dispatched`, and the review goes on only if the counted ones with tools are enough for a verdict (chapter 05). If the brief of even one reviewer with tools cannot be built, nobody is asked.
- **A governance text that is missing** stops four flows: the council on a body plan without `BIBLE.md` or ARCHITECTURE, the deep self-review without `BIBLE.md`, the review of a change, a skill or a result without its checklist, and a task without the handbook it requires. A blank file counts as missing. Elsewhere the request names the gap, in a review usually as `[⚠️ OMISSION: …]`. One gap is open: a review whose book cannot be put together says so in its record, not in its request.
- **A tool result** that is cut for Ouroboros is first saved whole (chapter 03, "Invariant: Source-complete decision pipeline"). The shortened form says how the call ended, why it was cut, which ranges it shows and whether the source was kept. Only ranges shown count as read.
- **A map** delivers no chapter, at most its opening. Never shorten a document with `[:N]`; give whole chapters, sections or an address.
- **A string** is shortened by `utils.truncate_review_artifact` for a preview or by `utils.truncate_within_limit` for a hard limit. Both mark the cut with `⚠️ OMISSION NOTE`; where a hard limit leaves no room for it, say beside the field that it was cut. Do not write `text[:cap] + marker` by hand.
- **A list** cut with `[:N]` says how many items it leaves out, and adds a hash of the whole list if a later step compares it.

`tests/test_tool_result_delivery.py` and `tests/test_reference_book_pack_assembly.py` hold this for tool results and plan packets. Only review finds a new cut elsewhere (CHECKLISTS item 20 `source_completeness`).

### Invariant: What a person reads whole stays whole

A cut with an `⚠️ OMISSION NOTE` is for what goes to a model or for a preview. What a person reads, such as a reviewer's reasons or an answer, stays reachable whole, in the details of a card or through the saved original that Read opens (`sources`, `reply_ref`; `tests/test_owner_facing_honesty.py`). The closing text after a provider has failed speaks only of attempts that the record shows, never of a way out that this route does not have (`tests/test_provider_terminal_notice.py`).

### Invariant: No "only if touched" gate for core artifacts

The files a change touches never decide whether its reviewer gets the rules of the body, because a change can break a rule without touching it. `BIBLE.md`, the key invariants, the checklist and the maps of both books come with every change to the body (`tests/test_governance_context.py`).

### When adding a new reasoning flow

A new flow that reasons about the body does three things.

1. It takes its texts from the function that prepares them for its kind of reader (`ouroboros/context.py`, `governance_context()`, `plan_body_pack.body_governance`), and it gets a row in the table above. `BIBLE.md` always comes whole.
2. It logs a text that is missing or cannot be read and names the gap in the request.
3. It gets a test that finds the texts in the finished request, as `tests/test_book_context_capture.py` and `tests/test_governance_context.py` do.
