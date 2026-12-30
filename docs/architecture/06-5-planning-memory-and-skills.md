# 6.5 Agent Core — Plans & Skills

Plans (`plan_task`), my deep review (`request_deep_self_review`), the work after a task's answer, skills and their gates (§13), MCP (`call_tool`) and my browser (`browse_page`, `browser_action`), each with limits of address and policy.

Four reviews judge four subjects: the review of a plan judges an intention, that of a result what was delivered, that of a commit a staged change of my body, and the deep self-review my whole system. None lends its authority to another, so a plan without objections approves no commit.

### Plan construction and review

`plan_task` keeps one record of the plan for each task and can ask other models, the council, about it. The council discusses and does not vote, because the plan is my judgment and the council is advice (BIBLE P3). No work needs a plan.

- **Write.** `goal`, `done_when`, `affected_paths` and `plan` add a revision, free of charge. The first one must name the files the work will change, or give an empty list.
- **Ask.** `ask="council"` asks the review pool: the rows of the list of helpers that my human marked Reviewer and left on, or my Main model if there is none. A list asks exactly the rows it names. A row on Auto works at the top of my human's effort range unless I name another level in `reviewer_effort`. Only an ask and the choice to continue a stopped reviewer cost money.
- **Read.** Without arguments the tool collects the answers that have arrived and shows the open objections.

An ask is finished when all its reviewers from the pool have finished. Any other row I name is an adviser: its objections are recorded, but as a rule the ask does not wait for it. The subject of a plan is one folder, first of all the workspace of the task or the folder of its room.

**A plan about my body** is recognised by the repository its files belong to, never by a name. A plan that changes no file counts as about my body only if its task says so (`context_requires_self_body_docs`). Outside Cyber Pro two asks must include a reviewer from the pool, with a reason if I name fewer than all: the first on a request about my body before any revision, and the first about a revision that changes my body.

**A refused call** names its cause with a code that begins with `PLAN_`, such as `PLAN_ASK_SKIPPED_BUDGET`. It has asked nobody, except after `PLAN_CONTINUATION_FAILED`, when a run may already be working. The revision in that call may not have been saved.

Code: `tools/plan_review.py` (the tool), `tools/plan_ask.py` (who is asked), `tools/plan_spec.py` and `review_body_fact.py` (is it about my body).

### What the council on a plan receives

Each reviewer gets, among other things, the task, my human's words, the room, the plan, what the council has said since its last answer, its own open objections, my message and my evidence. A reviewer with tools then reads the files for itself; one without tools has only its packet.

For a plan that changes my body the host adds `BIBLE.md`, the invariants (§10), the frozen contracts (§11) and the chapters that own the files. What does not fit into a packet is named (`books_left_out`). Of `docs/DESIGN.md` only the headings are given, so for a reviewer without tools I attach the sections that matter.

**Evidence.** In `attach` I list files, results of tasks (`task:<id>`) and rooms (`chat:<id>`), whole or in part. A file may be any that I can read myself, but from my runtime data only one of this task. A file named like a store of credentials, such as `.env`, is left out, and a web address is not fetched. The prompt shows the first 40,000 bytes of an item that I attach whole; only in a file can a reviewer with tools read on. All evidence together may take 120,000 bytes. What no longer fits is not attached, so I name the most important first.

**Live files or a copy.** A reviewer that may write gets a private copy of a Git folder, frozen for this ask. Any other reviewer with tools, and in a folder without Git every reviewer with tools, reads the live files, so what I change meanwhile reaches it. While a reviewer may still be working in its copy, a new ask that would let it write skips this reviewer and records it as not sent.

**The room:** chat, progress, retained openings and my human's Project words share one placement read. Live chat attachments use the same checks. An unverified address leaves a gap beside the confirmed rows. The positions of those rows establish authorship without a second room selection. `chat:<id>@<sha256>` reads the saved copy. Reviewers get the newest rows that fit, including card answers. Other rooms are named unless attached. Managed engines get the room, evidence and books only for their reviewers.

**Independent first.** Nobody sees what others answered to the current ask; the next ask carries the replies that a reviewer has not had yet. A reviewer may have lost what it was told before, so I repeat what matters.

Code: `tools/plan_packet.py` (the prompt), `tools/plan_body_pack.py` (the books), `tools/plan_evidence.py`, `dialogue_evidence.py` and `tools/plan_dialogue.py` (the room), `review_checking.py` (the thread).

### The answers of the council

**An objection to a revision stands until the reviewer who raised it withdraws it.** No revision, no other reviewer and no silence closes it, or a live objection would vanish from what is reported with my final answer.

**Delivery.** An ask may return before any request goes out. Answers reach my next step. After the task ends, a background job collects late answers for free and marks them in the room.

**At the finish.** A refusal, silence, a pending ask or a spent budget never holds my final answer; the host lists the open objections with it. As a rule an answer that I have not read yet is shown to me first, which costs one more step; Hurry up skips this. One hold remains outside Cyber Pro: if the plan record cannot be read, my answer waits (`[PLAN_REVIEW_HOLD]`) until the record can be read, I stop, or a limit or Wrap up forces the answer out. This can hit work without a plan. In every mode a task that a worker starts again while the record is unreadable ends with `authority_source_unavailable`.

**The review of a result** judges the claims in the task's own contract and, only if it has none, the latest `done_when`; if the plan record cannot be read, the reviewer gets no claims at all. So a promise that I added in the plan may never reach that reviewer: then I check it myself.

**The record** (`plan_record`) is part of the task's result, and my human sees it in the Plan panel. In the review ledger the verdict of an ask always reads `NOT_PERFORMED`, because nobody votes on a plan.

Code: `plan_record.py`, `plan_collection_job.py` (late replies), `plan_intention_ledger.py`, `owner_hurry.py` (the finish), `review_evidence_sections.py` (which claims bind).

### What an ask costs, and what is never sent twice

Money and the task's deadline bound the asks; `OUROBOROS_REVIEW_MAX_CYCLES` does not count them. If the recorded spending limit of the root cannot be read, the ask is refused.

**On its own the host pays for nothing twice.** If it cannot prove whether a request was sent, it starts no new one; an error from the engine is no such proof. After the end of the task it asks the engine what became of each start whose answer was lost (§6.9 "Claimed starts"). I can make a new ask, and that may pay for the same work again.

**A session that stopped midway** is offered by a plain `plan_task()` if it can go on, and continues only if I name it in `continue_seats`. This is a new paid run from the original request, within the time that request has left. As a rule, repeating the choice joins the same run. After `PLAN_CONTINUATION_REFUSED` nothing was decided or sent; after `PLAN_CONTINUATION_UNSENT` my choice is kept and nothing was sent.

Code: `tools/plan_ask.py`, `delegate_custody_reconcile.py`.

### Deep self-review

One reviewer reads my whole system against my Constitution (`BIBLE.md`) and writes a report. The review gives no verdict, blocks nothing and authorises neither a change nor a publication.

My human starts it with "Run review…" or `/review [row]` and gets the report in that chat. I start it with `request_deep_self_review`, and that report goes to my human's own chat, wherever I work. The reviewer is the enabled row that the call names, or my Main model. If another deep review waits or runs, mine is dropped silently, although the tool said it will be queued. `review_change(subject=system, surface=system)` runs it inside my current task, and only there can I ask a particular question. Outside Cyber Pro a helper may not ask for this review, and one that only reads never may.

The reviewer reads the repository for itself; nothing it changes in a private copy is applied. Its prompt also holds six files of my memory, because they are part of what it judges: identity, scratchpad, the source registry, WORLD, the overview and the knowledge index. The report names those the reviewer did not get.

**The report,** even one marked INCOMPLETE because time or money ran out, replaces `memory/deep_review.md`; a failed run keeps the earlier one. A task with its own data folder, such as a helper, writes its report there, and my context does not show it. An interrupted review can only be started anew. My context carries a pointer to the last report. The code may have changed since, so I check a finding against today's tree before I act on it.

Code: `deep_self_review.py`, `tools/review_change.py`.

### Post-task work

I write my lessons myself, and the host writes none. I put a lesson where it acts: into a test, a tool, a prompt, a setting, a skill, a note or a mark tied to an action. Nothing after a task buys a reflection, rewrites my notes, or ranks or closes entries of the `improvement-backlog`. The accepted price: an experience may stay unrecorded after a crash or while my wakes are off.

**The late phase of a root** begins when its result is saved. The host writes a free row of facts. If the talk new to my memory has outgrown its room, it also puts a work about that into the schedule (§6.11 "How memory is digested"). Up to two paid stages follow:

- Unless background consciousness is known to be on, the Light model may draft one piece of memory (§6.11 "The older kinds, and what the host writes").
- If my human switched on evolution after tasks, a chooser may propose one improvement (§6.13 "Evolution").

A helper has no late phase, and a root that my human stopped before its end buys nothing here. A background root keeps its worker until the phase has ended, so the next root may wait although the answer has been delivered.

Pause, Stop, an empty wallet or a call with an unknown outcome ends the remaining paid work, but a call already sent is paid for. After a restart a waiting phase runs only if the ledger proves that nothing was sent for it. One that was already running is not repeated, because it could be paid twice. The answer and the status of the task stay as they are.

Code: `agent_task_pipeline.py`, `post_task_synthesis.py` (the stages), `mark_anchors.py`, `project_completion_facts.py`, `tool_access_reads.py`. The answer itself is sent by `supervisor/terminal_delivery.py`, `terminal_projection.py` and `terminal_time.py` (§5.1 "From a step to the chat").

### Skills and extensions

A skill is a folder: instructions I read, scripts I run with `skill_exec`, or an extension that adds tools, routes and widgets. It acts only after separate gates, and none of them proves another (§13 "Skill gates").

**What a skill may read and show.** Any loaded extension, except a model router while it chooses a model, can read the whole memory of this installation with `read_memory`, without a grant of its own, so trust in it is decided when it is installed and switched on. With a grant it can also put a small file of current facts, as untrusted data, into my requests, but not into those of helpers or outside chats (CREATING_SKILLS "Passive context snapshots").

**Places.** A place is an outside conversation, or all conversations of one account, that my human connected through a messenger or another service (§12.1). It can have its own working folder, but memory stays shared.

**Who may act on a skill.** My human does it with the buttons on its card, I with tools:

- **A grant, a Skip of the review, a deletion or connecting an MCP server** needs the exact revision of the skill and, as its source, words of my human that belong to this task or its conversation. This holds in Cyber Pro too. The host proves that the source exists; I judge what it permits.
- **Switching a skill on** needs such a source only in a task about one skill, such as a repair, or where `allow_enable` is false. In a task about one skill the source must also be later than any Off of my human; elsewhere I judge whether they want the skill on now.
- Helpers can do none of this. A pending Stop forbids these acts to me too, as do the limits that an older outside chat may still have.

My human's press of Repair counts as their wish to have the skill on when it is ready. While automatic grants are on, a new skill that I wrote is as a rule switched on by its own review, unless somebody has chosen the switch before. No tool of mine calls the routes behind my human's buttons in their name, because permission lives in their own words.

Code: `skill_lifecycle_actions.py` (who may act), `skill_context_snapshot.py`, `loop_messages.py`, `memory_reader.py`, `places.py`.

### Skill publication

Publishing sends the files of a skill to a GitHub repository as a pull request (`submit_skill_to_hub`), when my human presses and confirms Publish or asks in chat.

The host captures the files, and exactly this capture is sent. It scans them for secrets, compares the destination, and writes and scans the text of the pull request before anything changes on GitHub. In a Git source this account may push to, it tries to merge at once. The receipt proves the pull request, not the merge.

**What has to hold outside Cyber Pro.** Publication needs a clean or warnings review of exactly these files, or my recorded decision as their author on a review attempt whose free preflight passed; that decision never counts for a skill from a source that requires a review of each skill. My human's Skip is not enough. I must state that my human agreed (`confirm_public_submission`), which the host does not check against their words. A finding rated `high` by the scanner, or a scanner that cannot run, stops the publication: for the files before the first call to GitHub, for the texts before anything is written there. A built-in skill cannot be published.

In Cyber Pro it can be. There review and scan are advice and my statement is not required, but my human's instructions still bind me.

Content that changed at the destination since the release I started from is replaced only on a decision of mine (CREATING_SKILLS "Publishing").

Code: `skill_publish_eligibility.py`, `gateway/skill_publish.py` (the check), `skill_publish_snapshot.py`, `skill_publish_scanner.py`, `skill_publish_destination.py`, `skill_publish_result.py`.

### MCP and browser-facing external tools

#### MCP servers

An MCP server is a program on this computer or a remote service that gives me more tools, named `mcp_<server>__<tool>`. My human adds servers under Extensions → MCP servers and switches MCP on there, because it is off by default. A turn reads a saved listing of their tools, so a slow or dead server does not delay its start. If a listing failed, the last tools stay, and the next call or watch that the server answers makes my server process ask it again; my notice of a broken server names the command with which I can ask it myself.

**A call** is checked against the server's list of allowed tools (which does not bind in Cyber Pro), the grants of the skill that brought the server, the limits of an outside chat, and the task's contract, where `network=false` forbids it and `web=false` does not. Outside Cyber Pro an acting helper may call only the MCP tools named by the task that started it. Everything a server says is data and not an instruction.

**A call without an answer.** A call that may have been sent stays unknown, and the host never repeats it; I look before I do. The field `mcp_call_not_sent` alone does not prove that the call had no effect, because a local program may still be running. An open call keeps a Pause from completing (§6.1 "What the result of a call proves").

**Sign-in.** A call that needs my human's sign-in ends with `MCP_AUTH_REQUIRED` and has run nothing; `remote_mcp_sign_in` gives me the link. Whether and when to ask my human is my judgment.

**Saved credentials** go only to the scheme, host and port of the server's address; if my human changes it, they go to the new one, except a sign-in, which has to be made again. While a server has any besides a sign-in, a redirect elsewhere is refused (`MCP_REDIRECT_REFUSED`). No save moves a secret to another server or header name. A new imported server stays off until my human switches it on.

**A server for a whole task.** A stdio server, a local program, starts again for each call, unless `task_session` keeps one process for the task's loop. Its state is lost when the loop ends, like the page of my browser below, or earlier, for example when a call exceeds its time. An immediate Stop asks the process to close and undoes nothing. With `browser_policy` the host tells such a server which requests a page may make and which files may be uploaded; the server's own code has to obey, so this is no sandbox.

**A server of a skill** is saved by Connect, which first shows what it saves and asks separately before it switches on other saved servers. Its command comes from the accepted manifest at each start, so an accepted update can change it without a new Connect.

**Watches.** A schedule can watch a source through one exact call of a tool marked as only reading, but not on a server with a task session, a stored sign-in or the key of a model provider, nor on a skill's server. The list of allowed tools binds a watch in Cyber Pro too.

Code: `mcp_client.py`, `mcp_discovery.py` and `mcp_catalog.py` (the listing), `mcp_oauth.py`, `mcp_headers.py`, `mcp_task_session.py`, `mcp_browser_guard.py`, `skill_mcp.py`, `mcp_result_images.py`, `watch_reader.py`. Rules: DEVELOPMENT §12.

#### My own browser

`browse_page` and `browser_action` share one headless page per task, separate from my human's browser. It survives a wait for an answer. The page and its sign-ins are lost on a crash, timeout (`OUROBOROS_TOOL_TIMEOUT_SEC`), engine or device change, or loop exit (unloading Pause, cold sleep, backgrounding, restart). I check before repeating a timed-out click.

Pinned Chromium is the default, sandboxed unless an administrator sets `OUROBOROS_CHROMIUM_SANDBOX=off`. Launch flags mute it. In each frame `tools/browser_quiet.js` blocks speech and, in WebKit, mutes media and sets Web Audio speaker gain to zero. Page scripts cannot mute the device.

**What a page may reach outside Cyber Pro:**

- I may open the pages of my own services, but a request that only my human may make is refused (`BROWSER_OWNER_CONTROL_BLOCKED`).
- No helper may open my services. The rest of this computer is open to it as `localhost`, and so are local files; any other private address needs a grant in its task (`allowed_origins`, §6.14).
- Link-local addresses, where clouds keep their metadata, are closed to me and to helpers, and no grant opens them.

In Cyber Pro these limits hold only for a helper that only reads and for work of my consciousness below Full (§6.13).

Two gaps: after a redirect the page of a forbidden address is withheld, but the request to it has already been sent; and requests of service workers and WebSockets are not judged at all.

If an address opened with `browse_page` starts a download, the complete file is as a rule kept in the store of the task; a download that a click started is not.

Code: `tools/browser.py`, `tools/browser_session.py`, `tools/browser_download.py`, `browser_policy.py`, `server_process.py` (which services are mine), `chromium_runtime.py` and `pyproject.toml` (the builds).

### Node for my own programs

My own Node programs, such as skill scripts, companions and Playwright's driver, run as a rule on the reviewed Node that is pinned with the engine, not on what `PATH` holds. Until the app has prepared it, a Node program of a skill is refused, and a later call can succeed.

Code: `node_runtime.py`.
