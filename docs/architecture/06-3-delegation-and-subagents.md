# 6.3 Agent Core — Delegated Subagents & Vendor Maintenance

I give work to a helper with `schedule_subagent`. I read first, then take over: `get_task_result`, then `integrate_subagent_patch`; for a run `delegate_wait`, then `integrate_delegated_patch`. My human's Stop and later words reach helpers but give them no new right. A cancel is a request until the host confirms the end.

### Delegated subagents (Claudexor transport + the nanny)

A **helper** is a task started by another task of mine, its **parent**. The first task of a work is its **root**; it and all its helpers are the **tree**. Settings → Agents lists whom I can ask. Each entry is a **row**, and the row I choose decides who does the work:

- An **API child** does it itself, as a task of mine, possibly on another model.
- A **nanny** watches an outside coding agent such as Codex or Claude Code do it. The **engine**, Claudexor, a separate program that keeps the accounts, starts that agent in a session, a **delegated run**. The nanny follows the run, answers its questions as far as its rights go, checks what was done and reports to its parent.

With `delegate_start` I can also start a run myself and then do the watching (§6.9). **A task answers for the runs it started:** their rights, time limit, money and cancelling. A run gets at most the time its task has left, up to seven days; where the task has no limit, the run has none either, unless I set one (`max_seconds`). I do not see what a run starts inside its vendor's own program. A finished run does not prove right or reviewed work, so I read the changes before I apply them.

Code: `agent_dispatch.py` (what a nanny is told), `prompts/SYSTEM.md`.

### Child coordination, registry and scheduling

**Whom I may ask is my human's choice.** The list (`OUROBOROS_SUBAGENTS`) holds at most 50 rows, each with a route and my human's guidance on when to use it; the host never chooses for me. With an empty list I am offered my main model. Once the whole list or its last active row is switched off, I can start neither a helper nor a run of my own (`subagents_disabled`). Any other row that is off (`subagent_disabled`) takes no new work, but a task already running chooses from the rows as they were at its start. A row marked as a reviewer still reviews while the list is off, unless the row itself is off. No switch ends work already begun: a nanny still starts the runs of its assignment. My request and the chosen row are copied into the helper's task, so no later change of the row reaches it.

**Two rights are easy to confuse.** `write_surface` decides if and where the helper itself may change files: in a private copy of a Git folder (`self_worktree`), in a project folder that helpers share (`external_workspace`) or in a new, empty repository (`genesis`). Without it the helper changes no file of a project, and it cannot start a helper that has it. My human can forbid helpers that write (`OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS`). Left blank, this setting forbids only copies of my own body, and only in the runtime mode Light. A wake below the level Full (§6.13) never gets such a copy. `access` concerns the outside agent alone and can only lower what its row allows; it does not make a writing API child read-only.

**The tree can only get narrower.** A helper's contract says whether it may start helpers, how many in all and how many levels deep, and from level to level this only shrinks. My human's ban on writing helpers and a depth of zero (`OUROBOROS_MAX_SUBAGENT_DEPTH`) reach running trees too, from the next helper on. No message widens a helper; its money grows only with the limits of the whole work. Only in Cyber Pro, the runtime mode with the fewest limits, can a helper that may write commit my own code; otherwise the root does that, after review.

**Who controls whom.** A helper can look into, cancel and discard only the helpers it started itself, though it can read any task's result. A root may also look into and cancel any other task, even of another work; but a wake that may only look (level Observe, §6.13) cancels only its own helpers, and an outside chat only its own work. Tasks can write to each other with `forward_to_worker`; the receiver only weighs words that do not come from above in the tree.

**My human's Stop reaches the whole work:** it ends every helper, asks their runs to stop (§6.9 "Ending a run") and admits no new helper. My own `cancel_task` does the same for one helper and everything below it. A helper that finished first keeps its result.

**Shared notes** of the tree are written with `tree_note`. With a `delegation_constraint` note any task of the tree can make the host refuse further helpers, but not runs started with `delegate_start`. Only the parent of its author can release such a note; the root can release its own. Once that parent has ended, the note holds to the end of the tree. If the notes cannot be read, a new helper is refused; a damaged line is only skipped.

Code: `configured_subagents.py`, `subagent_runtime.py`, `tools/control_scheduling.py`, `supervisor/events_schedule_task.py`, `task_tree_ledger.py`, `owner_mailbox.py`, `swarm_rollup.py` (counts).

### The model of a nanny, and Persistent reasoning

A nanny as a rule thinks with the model of its parent. With `supervisor` I can name another row to think for it, which must run an API model; nothing takes the place of a row that cannot serve. A model on another computer of my human's needs their approval, checked again before each request. The nanny is billed apart from its run.

**Persistent reasoning** is a mode that an outside agent can offer for one run. Only my human can ask for it, so I quote their exact words in `persistent`; the host checks that the words are theirs, not what they ask for. If the row or the engine cannot do it, nothing is sent.

Code: `supervisor_route.py`, `model_slots.py`, `remote_recipients.py`, `persistent_reasoning.py`, `gateways/claudexor_metadata.py`.

### Selected first-input sources

**Every helper starts with** its assignment, my human's standing rules and their words for this work, the marks in force (§6.11) with my human's messages that they point to, from any room, and the outline of my knowledge. Words from an outside chat whose sender could not be verified as my human are replaced by a line that quotes none of them and permits nothing. Later words reach running helpers by themselves, but a run only where its route takes words while it works; otherwise its next start or continuation brings them (§6.9 "My human's words in a run").

An API child and a nanny are my own mind. A delegated run is not me: it gets a work order (§6.9 "The work order a run receives") and has no tool for my knowledge notes, so I send it those it needs (`knowledge_notes`).

**How much of my memory comes along** I decide with `input_sources`. The ordinary choice, `shared`, adds the opening texts of fitting knowledge notes. An API child and a nanny also get my identity and, by default, the page of the room without its open conversation. An API child as a rule also gets my story, what I remember of all time and rooms (§6.11). Under `declared` my story, identity and room stay out and what I name comes along, for the helper and whatever it starts in turn; it still gets the rules and the outline of my knowledge. I use it where a helper must not be led by my view. My human's words and the marks come along either way. It proves no independence: such a helper can still open my memory.

**Files sent to an Agent** are selected by the caller. [DELEGATED_ADMISSION §§3a–3b](../DELEGATED_ADMISSION.md#3a-selected-task-attachments) describes their order, checked copies and Git ranges, and how imports are recognized, continued and released (`delegate_documents.py`, `gateways/claudexor_uploads.py`).

**Inline model audio and PDF** need a different proof. The engine's input classes (`includeInputClasses`) give MIME types, roles and byte and count limits; the account's catalog must name the exact model with that input. Claude Code declares PDF itself (`base64_stream`): a PDF-only call needs no `inputRequirements`, and its pin compares the profile name. Other pins keep the witnessed account fingerprint; Auto lets the engine choose. The host rechecks the proof before upload and the engine checks sealed requirements at dispatch. Missing proof leaves a note in Main and refuses `vlm_query`. A positive pre-send refusal can retry without the input (§6.14); an unknown upload or create stays unknown. A reply publishes a recipient only when it establishes who answered, including a fuller name with no reported mismatch. Remote media consent is checked just before upload, also for recorded cuts of owner attachments.

Code: `context_input_selection.py`, `owner_words.py`, `owner_relay.py`, `held_note_relay.py`, `llm_claudexor_inputs.py`, `remote_recipients.py`.

### Live room Subagents mode

For each room, Main or a Project, my human decides how freely I may ask for help. **Auto** leaves it to me. **Swarm** asks me not to economise, but lifts no limit. Under **Off** the host refuses (`subagents_off_in_room`) every new helper, every run I start or continue myself and every answer to a finished plan run, even a nanny's, which starts a new run. Help already given goes on: running helpers finish, a start whose answer was lost can be looked up (`retry_of`), and a nanny still starts and continues the runs of its assignment, but not a run for which it chooses a row itself.

A change reaches running work at once. If a Project's choice cannot be read, no new help is admitted. Reviews do not depend on this switch. Scheduled work obeys Off but reads Swarm as Auto. My wakes, Evolution and work for outside chats or a linked Ouroboros follow their own controls (§6.13, §12.1).

Code: `settings_integrity.py`.

### Dispatch, route health and history

**A helper runs on the row I chose, or it does not run.** Before it starts, the host checks that the row can serve. If not, the helper ends without a model call; if something may have started already, its nanny wakes to check. The host neither takes the first healthy row nor turns a subscription session into paid API calls.

**Quota refuses a start only on proof:** when every account that could serve is blocked until a known time. Credits that my human approved lift this refusal only for spent quota (`exhausted`), never during a `cooldown`.

Code: `subagent_route_health.py`, `claudexor_observations.py`, `claudexor_credit_dispatch.py`, `subagent_metrics.py`, `swarm_receipt.py`, `swarm_receipt_sources.py`, `swarm_wait_facts.py`.

### Delegated spend and token reads

**Who pays.** The host asks for a subscription for every outside agent, because left to itself the engine could fall back unnoticed to a paid API key. Only if my human allowed an account's paid credits may a Codex run on my own engine go on with them once the included usage is spent (§6.2); the host writes this approval into each request anew, but never into one with `attachments`.

**What a run costs.** The host books what the engine reports. A stated charge, zero included, is final; an estimate or a partly known cost is not. If the engine reports no cash, the cost is unknown, which is not zero; it adds nothing to the known total, so `TOTAL_BUDGET` cannot stop it. A run can be booked after its task has ended, and then the amount on the card still moves.

**Before dispatch** a spent work limit pauses the task. Only starts with credits count against the installation limit. For these the host rechecks spend, Stop, Pause and time left. It sends once. After a crash or lost reply it looks up the start and usually avoids resending to prevent double payment (§6.9 "The records of starts and runs").

Code: `delegate_custody_usage.py`, `delegate_collection.py`, [USAGE_STORE](../USAGE_STORE.md).

### Child handoffs and task waits

**Waiting** for helpers (`wait_task`, `wait_tasks`) puts me to sleep and usually frees my worker. I wake on completion, a call for attention, mail or expiry. A hold does not wake me. The parent or root can request `resume_child_task`.

**A configured API helper's first call** already shows in `model_request` in `peek_task`, `get_task_result` and waits: start time and any dispatch evidence. Dispatch does not prove receipt. The first lost reply alerts the waiting parent. The tools show the loss count, latest outcome and cause, and when the next try is due or began. The parent decides whether to ask another model.

**Reading is not deciding.** By default `get_task_result` gives the full answer, ending and cost on completion. I decide on that exact result by applying or discarding it or with `tree_note` (`integrated`, `irrelevant`, `deferred`). Before I finish, the host reminds me once per result of helpers still running or awaiting my decision. Unfinished helpers degrade my answer unless it already failed.

Code: `tools/control_task_results.py`, `tools/task_result_views.py`, `child_result_handoff.py`, `main_context_authority.py`.

### Run shape and mutation authority

A run answers a question (`ask`), writes a plan (`plan`) or does the work (`agent`). The first two modes only read. **Where a run may write** follows from rights that its starter already holds: for a helper that may write, the folder granted to it; for a root, the outside or Project folder it works in, or the installed skill it works on. Otherwise the run is as a rule an **investigation**: it can run checks in a private copy, but its changes are kept only as evidence.

An outside agent changes my own body only for a helper with `write_surface="self_worktree"`. A wake at the level Observe and an outside chat that may not write get at most a run that only reads.

**Where a run works.** In a Git project a run that may write works in a private copy unless I choose `workspace="in_place"`; if a helper has such a copy, its runs as a rule work there too. In a folder without Git a run writes directly unless I ask for a copy.

**A run changes a skill** only through a copy; I apply the result with `integrate_delegated_patch` (`integrate_payload_patch` in the code). If the installed files changed meanwhile, nothing is applied. A patch that touches a file the host keeps there is refused whole (`blocked_reserved_paths`). After an apply the earlier review no longer counts, and outside Cyber Pro the server takes the skill's extension out of service until the new files are reviewed or accepted. Until the server acts, the old code can still run.

Code: `subagents.py` (`delegated_run_shape`), `tools/delegate_integration.py`, `delegate_directory.py`, `subagent_worktrees.py`, `tools/delegate_payload_patch.py`, `review_thread_continuity.py`.

### Snapshots, capture and disposition

As a rule helpers, runs and I edit separate copies, so that nobody overwrites another's work. The host saves the changes in a copy as a **capture**; I read it, then apply or reject it with `integrate_subagent_patch` or `integrate_delegated_patch`. In a Git project an apply stages the changes, except new files that Git ignores, and never commits.

Whoever writes in a shared folder, with `in_place`, or directly in a folder without Git, changes the files at once. There a rejection undoes nothing, because that could delete the work of others.

**A capture made during my call is not applied but shown first** (`INTEGRATE_DELEGATED_INSPECT_CAPTURE`). One that was ready before is applied at once, so I read it before I call.

**Every apply checks again** what I may write now and the protected paths. In Light as a rule no copy is applied to my own body. Its protected files need Pro or Cyber Pro, and in Pro a helper also needs `protected_paths_grant`. If a file that the patch touches was changed since the copy was made, the apply is refused before it writes; in one case both changes are merged instead. A staged version that differs from the file on disk is never overwritten.

**If an apply breaks off or fails halfway,** the host takes back only a failed one in a Git project, only while the target is exactly as the apply left it, and never a patch merged with edits of mine. In other folders what was written stays. Where it cannot tell what landed (`INTEGRATE_DELEGATED_APPLY_AMBIGUOUS`, `INTEGRATE_APPLY_UNKNOWN`), it does not repeat the apply; I compare the files with the saved patch and settle it by hand.

**On macOS a new copy starts as a clone** of the ready copy, one finished copy that the host keeps of each repository, because Git took minutes to write the files one by one; Git then checks the content of every cloned file, removes what is not its own and writes what differs, or everything in a repository with submodules, a sparse or partial clone, names that differ by letter case alone or files that a filter program such as Git LFS writes. File times are the ready copy's, and access rights that a folder passes on reach only the top entries.

**Copies are temporary.** The host removes one when nothing holds it any more, such as running work or a result not yet saved. It first saves the work that exists only there, but files that Git ignores are deleted with the copy and only listed (§6.14, PERSISTENCE §7).

**What a copy leaves behind.** It holds every file of the project that Git neither tracks nor ignores, videos and archives too, and making it puts them into the project's own Git store, where each version stays when the copy goes. So the start receipt of a run and what I see of a helper with a copy of its own say how many such files it took and their size, and name the largest of those over 5 MiB, at most five. A line in `.gitignore` or `.git/info/exclude` keeps a file out from the next copy on; a helper then neither gets such a file nor returns a new one in its patch.

Code: `tools/subagent_integration.py`, `tools/subagent_integration_delegated.py`, `tools/patch_staging.py` (apply and undo), `workspace_copies.py`, `ready_copy.py`, `workspace_file_outputs.py`, `delegate_folder_delivery.py`, `delegate_directory.py`.

### Terminal products

**What stays owed.** The host saves the answer of an ended run and captures the changes in its copy. If these may be applied, the run stays in the warnings of my context, even when the capture failed, until I decide or a continuation that may write takes over the copy. **Custody disclosures:** the stored result of a task lists what it still owes (`delegated_runs_unreconciled`): runs, except a review's, without a recorded end or cost, starts whose fate is unknown and results without a decision. A missing list proves nothing: the answer is sent before the list is written.

**Who decides on a run's changes:** the task that started it. Once that task has provably ended, any live task at the top of a tree may decide on what it left. The record of the decision, `PATCH_DISPOSED`, names the task that made it (`disposed_by_task_id`). An apply needs the right to write to the target now; a rejection does not. After my human's Continue (§6.8) the new root may also apply or reject the finished, undecided results of the earlier root's direct helpers, but can neither resume nor discard those helpers.

**Known limits.** Two helpers can apply to one folder at the same time, so one can miss the other's change; runs that write in place there can mix edits. A Git copy on this computer, except that of a skill, shares the refs, the stash, the hooks and the settings of its repository. Changes that a run wrote in place are checked for protected paths of my own body only when the helper's copy is applied and at the commit.

Code: `delegate_terminal.py`, `delegate_folder_results.py`, `context_health.py`.

### Access disclosure

**Full access means no sandbox,** and a row of an outside agent gives it unless my human lowers it. Such a run can read and write wherever the account that runs it can. A private copy only decides how its work reaches the project: what the run writes elsewhere is in no capture, and I check or undo it there.

A run gets a home folder of its own (`execution.delegated`, required for a new run that writes), because in my human's real home it would find the token that controls their engine. That is no wall: with full access it can read there.

`delegate_start` can lower the access of a run but not raise it above its row. A run with write access goes on even where no barrier of the operating system is proven; the host only notes it (`delegate_run_unconfined`). If the engine applied wider access than was granted, or does not say which access a run already at work has, the host asks the run to stop and records the breach. It does the same if a run with write access got my human's own home, but the engine records this only when an attempt ends, and a missing record is no breach. So a breach is found, not prevented.

Code: `tools/delegate.py`, `delegate_containment.py`, `delegate_registration_policy.py`; [DELEGATED_ADMISSION §7](../DELEGATED_ADMISSION.md#7-what-this-does-not-cover).

### Vendor program maintenance

Delegated runs use vendor programs such as Codex, the harnesses. I look at them with `inspect_harness` and install or update them with `maintain_harness`; my human does the same on the Accounts page. Nothing updates by itself.

A Pause and the rights of a task limit my changes, not my human's own request. A wake at the level Observe may only look, and so may a helper, unless it may write and the mode is Cyber Pro. If the answer to a change is lost, I repeat it with the same `request_id`, or a new one could start a second update.

Code: `harness_maintenance.py`, `tools/control_maintenance.py`, `gateways/claudexor_maintenance.py`, `harness_program_facts.py`, `gateway/claudexor_accounts.py` (sign-in; keeps no credential).
