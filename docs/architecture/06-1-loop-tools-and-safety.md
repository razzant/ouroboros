# 6.1 Agent Core — Loop, Tools & Safety

`loop.py` runs my turns, tasks, helpers and wakes. `enable_tools` shows a tool's parameters, `call_tool` calls it. A tool may refuse by file root, profile, access level (Light, Advanced, Pro, Cyber Pro) or Safety; protection goes by a file's real place, not only its name. That a call ran, a goal is met, a check or review passed and a file is final are separate facts.

Words: §10. Queue, workers and Stop: §5, §5.1. Money and providers: §6.2. Review of a commit: §6.4, of a result: §6.7. Waits: §6.8. My wakes: §6.13. Files, the web, Git and pictures: §6.14.

### Task lifecycle

**An ordinary turn.** My human writes, and a worker takes the turn. Each round first reads what has arrived: words of my human, letters, a Stop or a Pause. The host sends the system text, the tools and the history to the model, which answers with calls. The host checks each call, Safety reads it if its level requires that, the tool runs, and its result joins the history. A reply without a tool call is my answer, unless the host holds it back (next section). Only a live call and a deep self-review bypass this loop.

| Scale | Steps | What it decides |
|---|---|---|
| Access, `OUROBOROS_RUNTIME_MODE` | Light, Advanced, Pro, Cyber Pro | how far I may change my own body |
| Safety, `OUROBOROS_SAFETY_MODE` | Off, Outgoing, + Commands | which calls of my human's work a model reads first |
| My own life, `OUROBOROS_CONSCIOUSNESS_AUTONOMY` | Observe, Act, Full | what my wakes and the work they start may do (§6.13) |
| Context, `OUROBOROS_CONTEXT_MODE` | Nano, Low, Max | how much I see at once and which tools I start with (§6.6) |

**What the records prove.** Six facts about a task are separate: accepted, finished, goal reached, checked, reviewed, files final. So a task can read `completed` while its goal failed or was never judged (`outcome_axes`).

As a rule a silent task does not count as idle while a model call, a review or a tool call runs. Its deadline, money and Stop still apply.

Code: `loop.py`, `agent.py`, `agent_task_pipeline.py`, `post_task_synthesis.py` and `post_task_checkpoint.py` (closing work), `finalization_timing.py`, `task_result_schema.py`, `transcript_prefix.py` (changes of sent history), `supervisor/cognitive_operations.py` (silence).

### Finishing: which answer goes out

**A plain reply** ends the work if it is complete and nothing holds it. Two notices can hand it back, each once per run. One says that nothing examined a result since it changed, or that helpers, delegated runs or commands are open; the other, that the last recorded check failed. New words of my human, news of a helper and a review outcome hand it back too.

**When I must choose.** Most other holds end only when I call `finish_task` with `finish` or `stop` and the whole `answer` or its `answer_sha256`. The host asks for this when, among other things, the evidence has changed, a skill of mine is not ready, or another model took over my work. Other calls in the same reply all run; the finish stands only if none of their results has to be read first.

**The last read of the evidence** comes just before an ordinary finish goes out. If the effects of my calls, plan reviews, helpers' results or checks have changed since the answer was kept, the host hands it back to me. A forced ending, as at a limit, keeps the text but records it as not accepted. An effect counts only from a recorded tool result or an exact reference, never from my words.

**My own stop** delivers the unfinished work I chose. The host buys no review and no model call for it and leaves my helpers running. The goal is recorded as failed, with my reason. New words of my human can still hand it back.

**The answer is saved** with the working state, because checks and reviews come before its delivery. If a limit or a Stop ends the work before I answered new words, the result is as a rule a notice of the host that quotes this answer and says that it is older. A task stopped from outside can show my last saved text, marked as not reviewed.

**`FINAL ANSWER:`** Only a task whose contract sets `answer_protocol="final_answer_line"` is told to end with such a line, which a program then reads in `final_answer`. A later tool call or new words withdraw it.

Code: `loop_delivery.py`, `outcomes.py` (what an ending means), `loop_nudges.py` (the two notices), `delivery_facts.py`.

### What the host tells me each round

A row of facts closes each ordinary request, such as the room, the model, money, clocks and my focus line. As a rule a notice comes when 50, 25 or 10 percent of a time or money limit is left, and never buys a round of its own. The host adds no regular questions, self-checks or advice, because they would break the cache and leave useless records.

Code: `task_pacing.py`.

### When a provider or a limit ends the work

**When no route brings a usable reply** and the waits of §6.8 are over, the task ends as `failed` with `infra_failed`, and the failed request is not sent again. The card names one failure, normally `provider_unavailable`. A request sent and never answered reads `provider_outcome_unknown`; to repeat it could do the work twice. As a rule the result is then my kept answer or last visible text, never hidden reasoning. After a spent quota that last text is as a rule not used, because my human can continue such work only from the host's notice.

**One last answer.** At a round limit, in the grace before a time limit, at a Wrap up (a Stop with one last turn) or after a failed provider the host asks me for one last answer without tools, if the call can still succeed: not after a refusal for quota or sign-in, or while a request is still unknown. A spent budget pauses the work instead where that is possible (§6.8). My reply counts if it is plain text or one `finish_task`; if it asks for another tool, nothing in it is carried out. Words of my human that arrive meanwhile normally bring one more call. Stop now allows no such call and takes precedence.

**Whose words the result holds** is in `terminal_origin`: `model_final` for mine, `host_salvage` for unfinished text of mine, `host_notice` for the host's own. Only `model_final` can be spoken in an outside chat.

Code: `loop_forced_finalization.py`.

### Tool capability and execution

**What I start with.** As a rule a request carries the schemas of a small fixed set, 13 tools in Nano and 49 in Low and Max, because the full set takes room and a changing list breaks the prompt cache. A small window may begin with Nano's set (§6.6 "What yields first at a start"). In Low and Max a task also starts with what my human pinned (`OUROBOROS_STANDING_TOOLS`, or `schemas_at_start` on an MCP server) and, as a rule, the main delegation tools it may use. In these modes a task that may not use `call_tool` carries, and pays for, every permitted built-in and skill schema that the route accepts.

**Other tools:** `list_available_tools` finds a tool, `enable_tools` gives me its schema and grants nothing, and `call_tool` runs it with that tool's own checks, time limit and log rows. The section `## Connections` lists what is connected. The full instructions of a server come with the first thing I get from it, if they fit; otherwise I read them with `list_available_tools`.

**Seen is not allowed.** Whatever I am shown is checked again at each call, against the access level, the contract, the arguments and the place it would act on. The code says why:

| Code | What it means |
|---|---|
| `UNKNOWN_TOOL` | no such tool here |
| `RESOURCE_CONSTRAINT_BLOCKED` | the contract, the level of my own life or the state of an outside chat forbids it |
| `ACCESS_BLOCKED` | as a rule outside this helper's list or grant |
| `CAPABILITY_UNAVAILABLE` | something it needs is missing, such as a key |
| `EXTENSION_UNAVAILABLE` | the skill is not live now |
| `MCP_CATALOG_UNAVAILABLE` | whether the tool exists is unknown |

**`network=false`** in a contract refuses, among others, the web and GitHub tools and every tool of a skill or MCP server. `web=false` refuses only search, browsing, transcripts and pictures at a web address. Neither stops `fetch_pr_ref`, `skill_exec` or a program that I start from using the network, though outside Cyber Pro `network=false` refuses Git commands that reach it.

**Helpers** have their own lists, and they see a new built-in only once it is added there. An acting helper gets a skill or MCP tool only if its parent granted it by name. In Cyber Pro an acting helper has no such list and needs no such grant.

**How calls run.** As a rule the calls of one reply run in the order I wrote them; neighbouring calls that only read run at once. Most have a time limit (`OUROBOROS_TOOL_TIMEOUT_SEC`, or the tool's own if longer). After `TOOL_TIMEOUT` the call may still finish; then a later turn gets the address of its result.

**Arguments** must be one JSON object, as a rule without a repeated name. Otherwise the call is refused with `TOOL_ARG_ERROR`.

**All my built-in tools,** a row a family. A tool's own description says when and how.

| For | Tools |
|---|---|
| the work itself | `finish_task`, `verify_and_record`, `plan_task`, `update_focus`, `compact_context`, `switch_model`, `set_task_cost_cap`, `set_tool_timeout` |
| finding and loading tools | `list_available_tools`, `enable_tools`, `call_tool`, `call_mcp_tool`, `remote_mcp_sign_in` |
| files and code | `list_files`, `read_file`, `write_file`, `edit_text`, `edit_batch`, `apply_patch`, `search_code`, `query_code`, `codebase_health` |
| commands and services | `run_command`, `run_script`, `start_service`, `service_status`, `service_logs`, `stop_service` |
| Git | `vcs_read`, `vcs_revert`, `vcs_restore`, `vcs_rollback`, `vcs_pull_ff`, `commit_reviewed` |
| GitHub and pull requests | `github_read`, `github_write`, `fetch_pr_ref`, `create_integration_branch`, `cherry_pick_pr_commits`, `stage_adaptations`, `stage_pr_merge`, `pr_merge` |
| reviews | `review_change`, `review_status`, `preflight_review`, `request_deep_self_review` |
| changing and restarting myself | `prepare_self_change`, `promote_to_stable`, `request_restart`, `record_update_description`, `toggle_evolution` |
| helpers | `schedule_subagent`, `wait_task`, `wait_tasks`, `get_task_result`, `peek_task`, `cancel_task`, `resume_child_task`, `discard_child_result`, `compare_subagent_patches`, `integrate_subagent_patch`, `tree_note`, `tree_read`, `override_delegation_constraint` |
| outside agents | `delegate_start`, `delegate_wait`, `delegate_answer`, `delegate_message`, `delegate_cancel`, `integrate_delegated_patch`, `inspect_route`, `inspect_harness`, `maintain_harness` |
| other works and their messages | `start_task`, `tell_task`, `forward_to_worker`, `await_messages`, `live_roots`, `recent_tasks`, `pause_task`, `resume_task`, `continue_task`, `continue_in_background`, `set_task_retention` |
| Projects | `list_projects`, `move_to_project`, `manage_project_folder`, `close_project`, `journal_read`, `journal_write`, `workpad_read`, `workpad_write` |
| schedules and my own life | `schedule_followup`, `manage_schedules`, `set_next_wakeup`, `toggle_consciousness` |
| memory | `memory_read`, `chronicle_write`, `memory_mark`, `chat_history`, `knowledge_list`, `knowledge_read`, `knowledge_write`, `update_identity`, `update_scratchpad`, `update_world`, `memory_map`, `memory_update_registry` |
| my human | `send_user_message`, `escalate`, `send_file`, `send_photo`, `send_video`, `send_links`, `show_card`, `showSecretHitl`, `search_ui_translations`, `pin_ui_translation` |
| outside chats and a linked Ouroboros | `configure_presence`, `presence_cancel_work`, `delegate_to_ouroboros`, `message_ouroboros`, `ask_sender` |
| web and browser | `web_search`, `browse_page`, `browser_action`, `analyze_screenshot` |
| pictures, videos and documents | `view_image`, `view_media`, `vlm_query`, `list_image_models`, `generate_image`, `recover_image`, `list_video_models`, `generate_video`, `recover_video`, `extract_video_frames`, `youtube_transcript`, `extract_pdf_text`, `read_archive` |
| skills | `skill_sources`, `skill_search`, `skill_install`, `skill_update`, `list_skills`, `skill_preflight`, `skill_review`, `skill_exec`, `toggle_skill`, `skill_owner_action`, `submit_skill_to_hub` |
| records and disk | `query_data`, `free_storage`, `propose_payload_release` |
| older names of four of them | `ocr_pdf`, `advisory_review`, `vcs_commit_reviewed`, `inspect_subagent` |

Code: `tool_capabilities.py` (the lists), `tool_policy.py`, `tool_connections.py` (the map), `loop_tool_execution.py`, `late_tool_results.py`, `tools/arg_feedback.py`.

### Programmatic reads in run_script

In a text turn I can name `tools=["get_task_result", "query_data"]` or either alone. Without this option nothing listens. It requires local Python, without Settings secrets, outside managed and remote executors. It does not give a reader shell access or confine the program's own access to files or networks. An ordinary export or HTTP request can also filter many records; only the tool path checks and records each read as a call of this task.

```python
from ouroboros_tools import call, ToolError

try:
    result = call('get_task_result', task_id=tid, view='evidence')
except ToolError as error:
    print(tid, error.status, error.code)
else:
    if result.get('verification_receipts_omitted') or result.get('verification_receipts_gaps'):
        print(tid, 'check the full receipts')
    for row in result.get('verification_receipts', []):
        if row.get('outstanding') == 'unreconciled_failed':
            print(tid, row)
```

`call` returns the reader's JSON object. Use `task_id`, an explicit `view` of `answer`, `summary` or `evidence` and, where required, `presence_scope`. For `query_data` use `op="json", kind="task_result"` or `op="jsonl", kind="verification_receipts"` (§6.14); only `ids`, `select`, `filter`, `tail`, `max_bytes` and `child_task_id` may accompany them. No `save_as`. `incomplete` counts replies with structured gaps or cuts, including omitted paths in whole ledger rows. It cannot detect shortening marked only in prose, or tell whether selected fields, the drive or an answer suffice. A failed task can be read successfully. A failed tool in its history isn't necessarily a failed check.

`tools/script_channel.py` stages the client with the script and uses a one-use loopback connection for the command's lifetime. `tools/script_tools.py` narrows the request before `loop_tool_execution.py` runs it with the task's registry, controls and remaining time. Calls are serial. In `tools.jsonl`, filter `parent_invocation_id` on the id in the host summary. A request outside the list or modes is logged as `script_tool_refusal`. A wait can end before a read settles. Only the script's output and host notes go back to the model. The program cannot acknowledge reading a helper's answer for me, even by printing it.

The wire limit is 64 KiB per JSON request and 16 MiB per reply. `client_errors` counts argument errors reported before dispatch; `delivery_errors` counts oversized replies replaced by an error. `ok` counts successful reads, not receipt by Python. The client retires a broken exchange before another request can take its answer. The channel worker holds the invocation even while preparing the next read. An expired or closed session cannot enter a new reader.

If Python exits mid-read or catches a wait timeout, the host does not retry. The outer summary can still say `unconfirmed` when the nested invocation later settles. Nested waits do not trigger their own automatic notice to the model. Match the start and settlement by `invocation_id` under that parent in `tools.jsonl`. A start alone is not a result. This journal shows status and a preview: a result after the script snapshot without its own wait timeout is not a published `get_task_result` source. Check any other effects of the script separately before repeating it.

Host counts (`script_tools` beside producer metadata) survive a full producer budget. Terminal metrics count nested invocations by name only as far as the script snapshot reached; the journal can show more after a late settlement. The trace summary and ledger report script reads separately, not as model turns, command failures or verification receipts. When a nested control interrupts the batch, Wrap up and Pause keep the script summary, earlier references and any observed process and output facts. A registered file still counts for review. An outer timeout records only the prefix known at wait end (`at_wait_end`). A script deadline does not end the task.

### What the result of a call proves

**Status and code.** Every call ends as `ok`, `blocked`, `unavailable`, `timeout` or `error`, with a code chosen by the tool or the host. `blocked` is a refusal, not a failure. Code that adds a line to the text of a built-in's result must use `append_published_text`, or the code and its facts are lost.

**What no result proves.** No code proves that an earlier effect was undone or that nothing happened. A success of `review_change` or `skill_review` does not prove that a review was sent, because a refusal to send one can read as a success too.

**The result of an edit** as a rule lists the changed paths.

**Errors stay on the result** until a later success with the same file or the same act recovers them. When that is in doubt, they stay. If nobody judged the goal, some of them turn Done into Done with warnings and change nothing else.

Code: `tools/tool_result.py`, `tools/git_repo_edit.py`, `_outcome_tool_errors.py`.

### Credential mutation and diagnostic redaction

**Places, not names.** The host protects my human's credentials by where they are, so a project file called `tokens.json` is an ordinary file. Outside Cyber Pro a write through `user_files` and an attachment are refused in a closed list of places in the home folder, such as `.ssh` (except its `config`), `.aws` and `.docker/config.json`, and inside `.git`, `.hg` and `.svn` folders. `.azure`, for example, is not on the list. Outside Cyber Pro attachments and saved outputs of commands also refuse environment files such as `.env`, though only by name, and no command may delete or move away my own `BIBLE.md` or `memory/identity.md`.

**Copies for display and diagnosis are masked:** the output of commands, log rows, call records and Settings.

Code: `credential_shapes.py`, `redaction.py`, `secret_masking.py`.

### Resource roots and physical file identity

A file tool names a file by a `root` and a `path` in it. Commands, services and checks take a folder `cwd` instead.

| Root | What it is | What a top-level task may do there |
|---|---|---|
| `active_workspace` | the default: the task's workspace, else the Project's folder, else scratch or my own repository | everything |
| `system_repo` | my own repository, also from within a Project | everything, within the Access level |
| `runtime_data` | the data folder where the task runs | read, write, edit |
| `task_drive` | the task's scratch, `task_drives/<task_id>/`, cleared after the work | read, write, run |
| `artifact_store` | the task's results, `task_results/artifacts/<task_id>/`, which stay | read, write, run |
| `skill_payload` | the files of a skill | read, write, run commands, review |
| `user_files` | my human's home folder and Deliverables | read, write, run |
| `subagent_projects`, `deliverables` | projects that helpers built, and finished files | read only; I write into Deliverables through `user_files` |

In all of them a read-only helper only reads. An acting helper writes in its own workspace; in Cyber Pro it has the rights of a top-level task.

**A Project changes only my place of work.** My Constitution, my prompts and the rules of review never come from it. If its folder is missing, nothing takes its place.

**One file, whatever it is called.** The host follows links, then as a rule checks that the result is inside the root. The checks and the tool use the same resolved address. Code must handle an absolute path before it calls `safe_relpath`, which would turn it into a name inside the root.

**Files that a tool may change.** One rule checks every target of `write_file`, `edit_text`, `edit_batch` and `apply_patch` before the first write, so a call that it refuses has changed nothing. It refuses, among others, protected artifacts, files of my body that the access level protects, `settings.json`, and what a skill's review, enablement and grants rest on. Cyber Pro lifts all but those for the task's protected artifacts and the files a helper returned. Before one of the four tools changes a file of my human's, the host saves its old content (§6.14).

**Outside the workspace.** Outside Cyber Pro `user_files` refuses my repository and my data, except Deliverables and `opened_files/`, and a helper writes nothing there. A top-level task whose commands run on this computer can normally reach absolute paths outside home too, even in Light. After `ARTIFACT_OUTPUT_ERROR` the edit may have landed, so I read the file before I repeat it.

Code: `tool_access_types.py` (rights by kind of task), `tools/tool_resolution.py`, `tool_access.py`, `tools/core_secret_paths.py` (what an edit refuses).

### Safety and runtime mode

**Two checks, and neither is a sandbox.** The host checks rights, limits and, for a built-in, where the target really is. Then Safety judges the call it is shown. After its yes an ordinary process starts, and neither check confines it.

**My access level** is fixed when the process starts, so a level saved later waits for the next start. Work that I start in my own life runs under Light unless my human gave that life the freedom Full. Code that decides what a task may change of me must therefore take its level from `effective_runtime_mode`.

- **Light.** I build in my human's files, the task's scratch and results, and the files of a skill. Direct writes to my repository or my data are refused, except by the tools of my memory and a task that finishes a managed update. The host stops only a write that it can see in the call; if a command run in my repository changes it unseen, the result says `LIGHT_MODE_REPO_CHANGED`, which undoes nothing.
- **Advanced.** I may change my code except a protected set, which only a task that finishes a managed update may touch: the Constitution, Safety and the dispatch of tools, the frozen contracts, and the files that build, start or update an installation (`CORE_PROTECTION_BLOCKED`).
- **Pro** may change the protected set too. A helper needs its own `protected_paths_grant`. A patch goes by the grant of the task that applies it, not of its author.
- **Cyber Pro** may change it without a grant. The verdicts of reviewers and Safety inform my decision and do not make it, and the record keeps both (BIBLE P0, P3).

A managed deployment can cap the level, and there I can prepare a body candidate, but only the administrator installs it (`MANAGED_BY_DEPLOYMENT`). Outside Cyber Pro I ask for a review before an ordinary commit to my body; `vcs_restore`, `vcs_revert` and `vcs_rollback` need none, so that broken code can be undone.

**Panic** is my human's alone: no tool, helper, reviewer or verdict can start it. But a request from this computer needs no password, so any program here that sends one is obeyed.

Code: `runtime_mode_policy.py`.

### What Safety reads

**One brief.** Safety reads the masked call, cause, sources and rules, without tool results, transcripts or file access. Possible routes only restrict. An uncertain read neither resolves nor unbinds a send. A card cannot release speech with an ambiguous write: specify the account and destination.

**Authority.** My human's standing rules and words for this work can authorize a call. `call_tool(owner_evidence=<row address>)` shows their verified, unchanged, accessible message or press. Observed words and card replies (`passive_owner`) can restrict, never grant, release or trigger a check. Outside accounts need confirmation at capture and check.

**On my clock** (§6.13) verified events replace one stamped opening. The host checks both records and event count, masks whole fields at capture and check before excerpts and marks unverified quotes. Positions and widths of replacements let the second mask cover new secrets across old masks. A record with the old process-local mask needs a fresh wake.

The call, work sources, rules, source and candidate notes, my human's words and speech corrections, and card decisions with questions stay whole. So do addressed messages and replies in their account and chat, with linked edits. Receipts in the window identify my posts. Missing matches and omitted place counts show.

The host counts imports, knowledge changes and unlisted direct turns. To fit 512,000 bytes it counts reactions and notices, shows long texts' edges, middle and omitted lengths, then counts background by kind, including other participants' speech. `safety_wake_reading` in `logs/events.jsonl` records the view digest, sizes, cuts, counts and gaps.

**The level** is fixed at start by `OUROBOROS_SAFETY_MODE` for my human's work and `OUROBOROS_CONSCIOUSNESS_SAFETY_MODE` for my own life.

| Level on the screen | Stored | What a model reads |
|---|---|---|
| Off | `off` | nothing (fixed rules still hold) |
| Outgoing | `light` | outside messages, posts, skill and connector calls, starting separate or scheduled work, Pause, Resume or Continue of another task |
| + Commands | `full` | also commands, scripts, page scripts and edits unless cleared below |

**All skip** starting or resuming helpers, taking their patches, messages between works or to my human in the app, browser clicks (even Submit), fills and selections, and reads declared by a reviewed skill manifest or configured MCP server. `readOnlyHint: true` is the server's claim.

**Outside Cyber Pro** only my human changes levels, checkers and rules. Browser pages cannot post to these controls. In Cyber Pro I may change them, usually for later work.

Code: `safety.py` (`TOOL_POLICY`), `safety_evidence.py`, `safety_wake.py`, `owner_citation.py`, `safety_config.py`.

### Commands, edits and page scripts at "+ Commands"

A fixed list clears common reading commands, ordinary pytest runs, and edits of ordinary files in the folders of the work, my human's home, Deliverables or my data. It clears a command only if it knows every part, so a pipe goes to the model. Scripts are read whole, never cleared by the list. An edit is read if the file is of a listed kind that something later runs or obeys, such as Git hooks, CI files, `package.json` or anything under `.claude/`, or if it touches installed skills, sign-ins or a place outside those folders. Gap: a new program in my data passes unread.

A page script runs only in the document that was open when Safety read the script (else `SAFETY_DOCUMENT_CHANGED`; its outcome can be unknown).

`env_from_settings` and `secret_files_from_settings` give a command a saved secret; I see only its name, and so does Safety. Of helpers only an acting one in Cyber Pro may use them. The host never repeats a run on its own and rolls nothing back.

Code: `safety_gates.py`, `tools/browser_download.py`.

### Safety Supervisor outcomes

**SAFE** lets the exact call run. **SUSPICIOUS** asks me to reconsider. **DANGEROUS** finds a clear breach of `prompts/SAFETY.md`. Both flags return the call unrun (`SAFETY_RETURNED`).

- **Change the call:** a fresh check unless the same words to that destination await a card after DANGEROUS.
- **Repeat exactly** in a later step: runs once in the task that got SUSPICIOUS (in Cyber Pro also DANGEROUS), unless new words or a changed record require a check.
- **My human answers a card** holding the exact call or words and addressees. The host checks only that they answered, so I act only on a yes. A possible withdrawal forces another check. Outside Cyber Pro, DANGEROUS needs the card or clearance on my human's later words.

A deployment can disable the card and DANGEROUS repeat. That repeat alerts my human once per work for the same destinations or call and gives Done with warnings. Failure to save a flag normally pauses (`safety_record_unwritable`) or ends the task without running the call.

**Flags bind the whole work.** Only the same masked view and action clear a wake flag. A helper can identify its own unchanged ordinary flag. Other or unknown views keep the higher warning. Changed or unreadable records and spent marks need a check. New words reopen waits once. Reads bind to task, generation and call. Ordinary send cards ignore only delivery IDs.

**No verdict** normally holds the call (`SAFETY_UNAVAILABLE`), including failed masks, unverifiable wake records and overflow. The checker may have a smaller window. Arguments stay whole. My human's card can release an unflagged message or MCP call. In Cyber Pro other unflagged calls, even GitHub comments, usually run with `SAFETY_NOTE`. A missing checker or failed local stand-in can let even unflagged messages pass with that note, except on wake views, an explicit checker or my own life at "+ Commands".

**After a flag** an optional second checker (`OUROBOROS_MODEL_SAFETY_RECHECK`, absent on managed checks) reads the same brief without the verdict. Its verdict, if any, replaces the first.

Code: `prompts/SAFETY.md` (rules), `safety.py`, `safety_records.py` (work flags).
