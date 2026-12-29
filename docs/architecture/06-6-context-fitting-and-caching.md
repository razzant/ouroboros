# 6.6 Agent Core — Context Fitting

What I see, what yields, when Max becomes Low.

A request of my own carries my whole view: my constitution, my memory, a map of my body, the tools and the work so far. A model accepts only so much, its window. The host measures each request against the window and, when it does not fit, shortens the view in a fixed order. As a rule everything it shortens or removes stays readable at an address. How I fold my view myself is in §6.15, how my memory shortens in §6.11, how a request is counted and cached in §6.12.

### The three context modes

My human chooses how much I see: Max, Low or Nano (`OUROBOROS_CONTEXT_MODE`). Main and each Project have a choice of their own; work from an outside chat uses Main's. A task reads the choice when it starts and keeps it to its end, through a pause and a restart too, so a change in Settings reaches the next task. No mode decides whether a change is reviewed.

Six parts stay whole in every mode: the system prompt, `BIBLE.md`, my identity, my scratchpad, my marks and the shared overview of what I know. A helper carries those its role names. If a known window cannot hold them, the start is refused. If the system prompt or `BIBLE.md` cannot be read, the start goes on, and a sentence in its place says so.

**A target is a wish for economy, a window is a limit.** Max has no target. Low aims at 250,000 tokens of input, Nano at 85,000 of input and reply together. To meet a target, a start puts shorter forms in place of full ones. If the request is still larger, it is sent as it is, and I am told by how much. Once a focus runs, a target removes nothing from its view; it only limits how much of a new tool result comes in. After a restart it usually shortens the view again, as at a start.

Code: `composer_cognition.py` (the choice of a room), `context_budget.py` (the numbers), `memory_forms.py`.

#### Window Low

Max promises that three things fit the window beside the space for the reply: the whole Body Map, my memory at least in my own shortest summaries of it (my tellings), and space for the work. If they do not fit, this one focus runs in Low, and as a rule the Map then becomes titles and addresses. This can also happen to running work, when its view meets the end of the window or a provider refuses a request, and to a new chat after such a refusal.

My human's choice stays Max, and the next focus starts from Max again. The screen says `Low for now, not Max` with the reason, so that nobody takes it for their choice. Low's target does not apply here. The record of each request names the cause in `mode_cause`, because the cause decides what helps: at `memory` a fold of my memory can give a later start Max again, at `request` fewer loaded tools or a shorter assignment help, at `route` a shorter assignment, a larger window or another model. `window` stands for a new chat that began lower after a refusal, or for a start in Nano instead of Low; `after_start` for a change after the start.

If the window is unknown, the host cannot test the promise of Max, so such a focus normally starts in Max. The targets of Low and Nano apply there too.

Code: `memory_floor.py` (the gate of Max), `context_view_facts.py` (the causes and their wording).

#### The two kinds of Nano

My human may choose Nano, for a small local model or for economy. The records then say `owner_nano` with `rendered_mode=nano`, and the target applies. The host also uses Nano as the last rescue when a start fits neither in Max nor in Low. The records then say `task_local_nano`, no target applies, and this Nano lasts only until the work fits in Low. Records of calls outside my loop say `task_local_nano` too, but with `view_kind: helper`; those are no rescue.

Running work usually goes to the rescue Nano only if even a fresh start of it in Low would not fit; work that has merely grown long gives up its older rows instead. My human usually gets one line that says why.

A start that does not fit even in Nano sends nothing and ends with the reason `context_capacity`; a wake by my own clock, and a start in a Nano my human chose, may first try a shorter form of their input. The notice gives the size needed, the size accepted and what would change it. In an outside chat I say nothing about it: a text turn is kept as one whose outcome is unknown, so it is neither answered twice nor counted as answered; only for a voice call does the result of the task give my human the sizes.

Code: `window_learning.py` (into Nano and out of it), `context_input_selection.py` (the shorter input), `presence_recovery.py` (the turn kept without an answer).

### Asking for Max again

A focus that the window moved to Low does not return to Max on its own, with one exception: when only a fallback model was too small, the old view can come back with my own model. Otherwise I ask, with `compact_context(view_address=["mode:max"])`, because space that a fold frees can serve the fuller view or the work, and that is my choice. The ask is refused, for example, where my human chose Low or Nano, and in a live call.

As a rule my next request decides the ask, once. The full view of Max is sent if it fits a window that is known for exactly this provider, model, account and address, because another account may have a smaller one. If not, the request goes out in Low, my fold stays, a line says why, and I may ask again. Through Claudexor only Codex proves which account answers, so on Claude Code a focus stays in Low.

If the reply to such a request is lost on its way through Claudexor, the request may already be running and costing money. Until the host knows, or can no longer find out, the focus sends nothing else, and Low is sent instead only when it is proven that nothing started. If the request carried approval to spend account credit, the host only looks it up and does not send it again (§6.2 "Caller-owned subscription model calls").

Code: `tools/compact_context.py` (the ask), `loop_routes.py` (the decision), `primary_route_observation.py` (the view kept for a return).

### What stands in view at a start

**The Body Map** rides in my requests in every mode and every kind of work. It holds the introduction of this book, the title and opening of each chapter and the Reference Atlas, and it names the chapters of DEVELOPMENT. Counts, line numbers and versions stay out of it, because each release or edit would then change its bytes and cost the provider's cache. The whole manuals do not ride along, because with them Max would not open on common windows. If a single chapter of this book cannot be read, or has no opening paragraph under its title, there is no Map at all: a line names the chapter, and four addresses stand in its place.

**The Development handbook** is shown whole in a task that was started with `context_requires_development=true`. A Continue keeps this; helpers, follow-ups and schedules do not inherit it. Neither my memory nor my history is shortened for its sake. If the window cannot hold it even after DESIGN and, in Low, the Map have given way, the task ends with `context_capacity`, and the notice names the ways out; a focus that has already begun in Max first goes on in Low. If the handbook cannot be read, the task ends before its first request with `required_reference_unavailable`, because no part of a book stands in for the whole.

**DESIGN** is shown in all my work that has no outside folder, because any chat may turn to my interface: the section "Design bible" whole, the rest as headings. Work in a folder known to be someone else's has only the address in the Map, unless it was started with `context_requires_self_body_docs=true`.

As a rule a section is shortened only for an actor that has a tool to open the full text; otherwise it could not find out what was left out. DESIGN is one exception: without such a tool only its heading stays, and it says so.

Code: `context.py`, `context_layout.py` (the layout, the excerpt of DESIGN), `reference_books.py` (the Map).

### What yields first at a start

The order goes from what the host can write again to what my human said. Each step has its own condition, so a later one may sometimes come before an earlier one.

1. Six sections of the host take a shorter form: the running installation, the review pool, the continuity of reviews, the skills, the saved switches (`## Drive state`) and the list of helpers.
2. My memory steps down to my own tellings.
3. The Body Map becomes titles and addresses, but never in Max: there DESIGN yields first, and then the focus starts in Low.
4. DESIGN becomes headings.
5. The news from elsewhere since my human's previous message becomes shorter.
6. My memory steps down below my tellings, and my human's open words in other conversations become one line each with their first words and an address, where the room does not bring them back whole (§6.11).
7. My map of the world, then the indexes of knowledge and the registry of sources, then the notes I hold open become headings, outlines and the summaries I wrote.
8. Usually last, and only when the window itself cannot hold them: my human's words in this room that no telling covers.

In a small window, one that would bind the start before Low's target could, the texts of my tools give way before step 6: while my memory does not fit even in my shortest tellings, the tools outside Nano's set and my human's pins stand in `## Connections`, in the end as names, and one call opens a full description. Wider windows keep every text.

A target moves fewer steps than the window. Low's target moves only the first two, and it spares my memory of this room and all words of my human. The target of a chosen Nano also moves steps 3, 4 and 6 and does not spare this room, but it too leaves the words of step 8 alone.

The short form of a host section keeps what I must not miss, such as what I may do, the budget, unfinished reviews, my human's advice on each helper and the reason why a skill cannot run. The exact full text is saved first, and if saving fails, the section stays whole. A Map that was reduced stays so in this focus, even if space becomes free, as a rule until Max is given back; the next focus begins again with the whole Map.

Code: `memory_floor.py` (the order), `start_frames.py` (the texts of the tools), `section_floor.py` (saving and shortening), `held_notes.py`; the short forms in `context_sections.py`, `subagent_runtime.py`, `work_stop_view.py`, `update_qualification.py`, `return_facts.py` (news).

### What I owe, and my tools

The section `## Health Invariants` shows what was wrong or still owed when the focus started, and it is not renewed. It names delegated runs whose result this task has not read or whose patch waits for a decision. A run whose stop failed or cannot be confirmed is marked CRITICAL, whoever started it. Seeing a run there gives no right to accept it: while the task that started it is alive, only that task, or its confirmed retry, decides the patch. After that any live top-level task of mine may reject it, or apply it to its original target if it may write there (§6.3).

The list of tool definitions normally stays the same through a text task, because a change would lose the provider's cache. It is chosen again when the task enters or leaves Nano, when the limit of a model leaves out definitions or lets them back, and when the task comes back after its process ended. Then a permission that was withdrawn meanwhile does not come back. I may still call a tool whose definition is not loaded. Every helper may use `compact_context`, whatever its rights, so that it can fold a full window instead of ending.

Code: `context_health.py` (the section), `window_learning.py` (the definitions for a route).

### What I can see of my own load

At a start, `Runtime.vitals` reads the last busy minute it finds in the supervisor log (§5), even if it predates this boot. The server process can use more than one core. Host load averages, where available, are neither a percentage nor the capacity of a container. `Runtime.queue` shows the supervisor's last memory admission reading, which can be older still. Neither observation polls the machine again. `query_data` reads the log and the saved queue (§6.14).

The queue separates pending helpers from markers on running tasks. A folder wait counts only when the supervisor reported it. The earliest known queue stamp among rows without a reported hold or sleep is not the start of a continuous wait. Running markers come from the matching liveness record, not the saved queue alone. They can overlap, and only helpers report ordinary model calls. Absence of a marker proves neither progress nor silence. The snapshot dates these facts; `get_task_result` reads an individual task.

In the round facts I see how much of **Other conversations** each kind takes in the selected system text, with a reader for one room of the largest separately shown Place. This counts the groups as drawn, including their headings but not shared framing or program messages carried apart. A block covering several conversations by count stays separate. These estimates are part of the changing context, not extra tokens or a provider's count. The by-room table in `compact_context` instead measures my shortest tellings (§6.11). Neither measure decides what I fold.

Code: `context_runtime_facts.py` (the snapshots), `context_assembly_trace.py` (the selected groups), `context_view_facts.py` (the sizes).

### How a request is sized

The host reads its sources once, draws the view of the mode from them and counts it in the form the provider will receive, tools included.

**What I may use** is the smaller of the input limit and the total limit less my reply reserve. A start leaves the whole reserve, normally 65,536 tokens in Max and Low, 8,192 in Nano. Running work except live calls may go closer until the provider proves the reply counts too. One refusal costs less than cutting work on a guess.

**Whose word about a window counts.** My human's Context window for a role overrides the cloud catalogue in either direction. Success never raises it. A smaller limit in a refusal or a local or custom server's report can cap it. Against other claims, a larger accepted input disproves a smaller input limit. The total limit still stands. A live call has its own window, unaffected by settings and usually by accepted requests.

An unknown window stops no request before a refusal. Claude Code usually states none before its first reply. Until it does, or my human sets one, the host plans within 1,000,000 tokens. This can shorten my view and even cost Max, but by itself it refuses nothing.

Code: `context.py` (the sources), `context_fit.py`, `context_measurement.py`, `capability_evidence.py` and `context_window.py` (what is known about a window), `response_limits.py` (my human's number).

### The check before sending, and a start that cannot fit

The host checks the finished request and usually makes space before sending if it looks too large. The built-in server counts exactly. Stop, a deadline, the budget or an earlier send with an unknown outcome can forbid any new send. A `context_fit_refused` row records the host's forecast. The forecast alone never stops a forced final call (§6.1 "When a provider or a limit ends the work"), whose view may shrink to Nano.

A start whose fixed parts alone exceed the known window even in Nano is, as a rule, refused before my memory is read. The notice names a setting only if that setting was the limit and raising it can help. No setting here makes a cloud provider's window larger.

Code: `context_start_bound.py` (the early refusal), `context_start_advice.py` (the window a Retry needs), `context_view_facts.py`.

### When a request does not fit

The host makes space in one order, whether it foresaw the problem or the provider refused the request. It calls no model for this, because only a telling of mine may stand in place of what I saw. First it tries what costs me neither results nor memory, such as a line in place of a picture. Then come two passes, each as a rule at most once for a view in a round. The first takes, as far as needed:

1. host rows that a newer copy has replaced;
2. results I have already been shown, the oldest first;
3. the shorter forms of the host's sections and my memory in my own tellings; then, unless the provider refused without naming a number, the Map as titles, which takes a focus from Max to Low, and more of my memory.

After a further refusal, or at once if the first pass saved nothing, the second pass shortens the Map if it is still whole, then takes results I have not been shown yet and the rest of my memory. A row stands in place of the removed results and names the calls that read the originals.

**A result whose form I chose goes last, and as a rule not on a forecast**, because an estimate can be too high, and I would pay to read the same page again. After a refusal by the provider, those I have already seen go with the other results. If only such results are left, the request is normally sent once as it is. The host does not do this on an OpenAI-compatible server other than Ollama that was never seen to refuse a size, because such a server might cut my history without saying so.

**What a refusal teaches.** A stated token limit usually binds a route for up to a day. Without a number the guess lasts a day or until a larger send succeeds. If the input fit a stated total but used some reply reserve, such a refusal confirms the reply counts toward that total. Fresh HTTP Chat starts compare raw text estimates with function tools on the same credentialed route and reply allowance. A filtered OpenRouter pool does not set the account's window. After a measured OpenRouter text overflow, retries until a useful answer need less input including notices, a reply that fits or an endpoint that holds both, even for a late directive.

**Claude Code never names a number.** After its refusal the window that it stated, or else the one the host plans within, stands in for the number until the round ends. A request that counts clearly above it is then not sent. If a reply had already begun, the retry tries to leave space for one of that length. A pass sized in this way may take too little, so after a further refusal both start over on what is left.

Code: `loop_model_call.py` (the passes), `context_budget.py` and `size_refusal.py` (reading a refusal), `window_learning.py` and `context_window.py` (what it teaches).

### How a task goes on after a refusal

Above Nano, if the passes fail, the same model gets a fresh view first. It keeps the assignment, every message delivered to me, what I said to people, my working notes, the reads I chose and current review decisions. A row names the exact copy of the transcript that keeps what left the view. Next comes Nano on that model, then any configured Fallback models.

If none of them answers, the task goes on in a fresh view from which whole rows may be cut. My human's older words go last of all, together with the words of other people and rows whose author is not proven. Some things are never cut, among them the core, the assignment, my notes, the current decisions of reviews, my human's newest message, the newest exchange and everything after my last act. A call leaves only together with its result, because a call without one looks like an act that never finished, and I might repeat it. The exact copy is stored before the smaller view is used, so a crash does not lose what was cut.

If no cut would let the next request pass, the task as a rule ends and names its largest parts. The reason is `context_overflow` if the host's forecast refused last, `llm_api_error` if the provider did, and `context_capacity` if only a required handbook is in the way. My human may press Continue on a root task, and the new task starts with the window learned meanwhile.

A voice call goes through the same steps, on its own model, when a connection is opened fresh. If the opening still does not fit, the call does not start, or ends if no open connection can carry it, with one System notice that gives the numbers (§13.1 "Keeping a call alive"). If the voice engine accepts the opening and then refuses the input, nothing is cut or sent again, because size may not be the cause.

`events.jsonl` records each step of text work, `conversation-wire.jsonl` those of a call. In a `context_reclaim` row only the `status` `applied` says that something was removed; `context_view_renewed` marks a fresh view or a cut.

Code: `context_renewal.py` (the fresh view and the cut), `review_resident_rows.py` (a finished review), `realtime_setup.py` (a call).

### Tool results and pictures

When the tools of a turn have finished, their results are fitted together. A result whose form I chose, for example by `offset` and `limit`, arrives as I asked for it, unless it alone is larger than the window can take. As a rule the others share one eighth of the window or of my human's target, whichever is smaller, so that one large output cannot use up the space of the work. They arrive whole if no window or target is known, and in a live call while they fit into the open connection. A cut result says which part it shows and how to read the rest, or that it cannot be read.

**An interruption.** In a text task a Pause, a spending limit and a Wrap up keep every result already returned, while Stop and a passed deadline end a running batch before its results enter my view. A live call first writes down what was returned and then ends. Panic never waits (§9). A call that had begun keeps a record in `tools.jsonl`, `interrupted` or `host_error`, because its effect may have happened. So before I repeat it I check what it did, for example whether the mail was sent. A call that was never reached has no record there; its answer says `not_started`.

The host stamps each result with the digest of its text. Code that rewrites the text must stamp it again; otherwise the outcome of the call reads as unknown.

The answer of a delegated run counts as read only when the task that started it, or its recognised successor, has been shown all of it; a preview never counts.

Pictures leave the view several at a time, because removing one in every round would lose the provider's cache each time. `context_images.py` sets how many may stay in each mode.

Code: `tool_result_delivery.py`, `loop.py` (the rows of the next request), `tool_capabilities.py` (what counts as a choice), `tool_result_record.py` (the stamp), `delegate_output.py` (what counts as read), `context_images.py`, `vision_image_limits.py`.
