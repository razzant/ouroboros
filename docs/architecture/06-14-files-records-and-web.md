# 6.14 Agent Core — Files, Records & Web

I read files, records (`query_data`), the web and pictures, and use Git.

Which tools I have, the places a call can name (`root`) and the files I may change are in §6.1, what a task changed in its folder in §6.7.

### Files: what a read returns and how far it reaches

**A read returns what the file holds.** My file tools mask nothing, at every access level and for helpers too, so secrets in a file are visible. A masked copy would not match the hash in a receipt.

**In my data folder** the root `runtime_data` reads most files, `settings.json` with its keys included. It refuses at every access level the stores of Projects, the journal of a Project outside the task's scope and, to helpers and outside chats, some sources saved for other work. In an installation below Cyber Pro it also refuses the state of linked computers, Windows hosting and skills, except a skill's current `review.json`. The root `user_files` differs: below Cyber Pro it reaches there only documents opened from chat, in Cyber Pro even the stores of Projects.

**Other tasks' folders** can be read along recorded ties, never written: a helper reads those of the tasks above it, a continuation only the scratch and results of the one task it continues, scheduled work those of the task that scheduled it. An old work of an outside chat with a saved grant reads and hands on only what the grant allows, and cannot stop a kept service.

**Files that may be run and not read.** By default my tools allow running a grader protected by `resource_policy.protected_artifacts` but refuse reads, copies and edits. File permissions stay the same. In Cyber Pro the command itself goes unchecked.

**What a person's file held before.** Before my file tools change a file of my human's, the host keeps the old content with the task's records, and the answer names the copy. If it cannot, as a rule nothing is written (`PREVIOUS_VERSION_ERROR`); in Cyber Pro the change goes on and the answer says that nothing was kept. No copy is made before an append, nor of bytes that this task wrote itself or that are committed in the project's Git. For a command the host keeps only declared files that lie outside its Git checkout, and a failed copy does not stop it. The copies stay until my human frees them in Storage.

**Whole-file edits on Windows.** Before my file tools replace a file or give a new one its name, they ask Windows to flush the temporary file (`tools/git_repo_edit.py`, `land_bytes`). A failed flush leaves that target alone, not undoing earlier edits in the batch. This reduces the risk of losing content on power loss but does not guarantee the rename survives. Appends and writes inside a work container take separate paths.

A `list_files` that walked a tree and left something out says `complete: false` and counts the gaps.

Code: `tool_access_reads.py` (other tasks' folders), `protected_artifacts.py`, `previous_versions.py`.

### Outputs of commands and services

**A command or service declares** the files it leaves as results. After exit 0 the host usually tries to save them all, after another exit only what the command demonstrably made or changed, after a timeout or Stop nothing. If a command declared nothing and changed files in my human's home or Deliverables that it names literally, its result usually gets the note `ARTIFACT_OUTPUT_UNDECLARED`. A copy that fails gives `ARTIFACT_OUTPUT_ERROR` and keeps the command's own exit code and text.

**In Docker** the container itself says where its outputs lie, because its links and mounts can mean other files than the same path here. If it cannot be asked, nothing starts, and a command in a folder without a mapping is not run on this computer instead.

**A service** is called ready only while its process is known to run. After a confirmed stop the host tries to save its outputs for the task that started it, so the process can be gone and the copy still fail. An unconfirmed stop saves nothing and has to be repeated. A kept service (`keep_alive`, `service_teardown=keep`) outlives its task and owes its outputs until somebody stops it. After a restart I find it by its launch id under `kept_services` in my context, not by name.

Panic, a shutdown and an update end services without saving anything. What a kept service still owes can then be saved with Save outputs in Activity, or by a root with `stop_service` once the work that started it has ended.

Code: `tools/shell_audit.py` (undeclared files), `workspace_executor_paths.py` and `artifact_directories.py` (Docker), `tools/kept_service_outputs.py`, `tools/service_stop.py`.

### Reading runtime records

`query_data` reads records of the running system by name, never by a path: JSON documents, logs, evidence by its SHA-256, and SQL over task facts, money and the index of evidence packs. It refuses names that lead to a store of secrets.

**Whose copy.** A task can have a data folder of its own, so a successful answer names in `source.plane` the copy it read. The queue and money come from the installation, or for a reviewer from the data folder its review names, unless the call chooses a folder. Logs and `db=current` come from the caller's folder, so a helper with its own finds no other tasks there; it reads them with `kind=task_result` and the installation's logs with `plane=canonical`. `child_task_id` reaches only the caller and tasks below it. For a file outside the folder so chosen the caller usually needs the right to that very file. Evidence refused or damaged in that folder is not taken from the installation.

**Limits.** As a rule one call reads at most 8 MiB of records, and neither `select` nor `max_bytes` raises that; a positive `tail` is the way into a larger log. An answer over `max_bytes` is cut and says so; `save_as` keeps what was selected before that cut. SQL stops earlier, at `max_rows` or `max_bytes`, and a `select` of the rows alone hides its flag `truncated`.

**SQL** runs one read-only statement in a process of its own, for 1 second by default and 10 at most. Writers of tasks wait 10 seconds for the lock such a read holds, so a direct read of the task store for more than 5 is refused; a longer one needs `snapshot=true`, which queries a temporary copy.

**The records of model and tool calls** lie in `observability/` under the root `runtime_data`: a card for each call, `calls/<task>/<call>.json`, and the bodies it names by SHA-256 (`query_data` with `op=blob`). Once a task has been over for as long as my human keeps finished work (a day at least), the maintenance job `call_records` compresses its records to about a fifth: the bodies stay in its container `call_containers/<task>.sqlite`, and most cards move there from their files, every byte kept. The address stays: `read_file`, `list_files` and `search_code` open, list and search them there. A script finds no file any more, so mine asks `ouroboros.call_cards.read(path)`, or writes all records of a task out as files with `python3 ouroboros/task_source_dense.py CONTAINER FOLDER`.

Code: `tools/query_data.py`, `query_data_sql.py`, `call_cards.py`.

### How my view is built

The view is what I see of my memory at the start of a request; §6.11 says what it holds.

**Capturing it** reads the chronicle and the open rows of all rooms, for a helper usually those of its own room, so its cost grows with the history. A worker normally does this in a child process that lives for this one reading, because a long-lived process could keep the memory it used. If that child began and failed, the worker does not repeat the reading, because the same cause would end it next.

**A failed read is not an empty memory.** If the chronicle cannot be read, work starts all the same, and the view gives the reason and what can still be read. If the conversation or the list of tasks fails later, the view keeps what it has, calls the rest unknown, not absent, and nothing is concluded from the gap.

**The newest progress, tool calls and events** in a request are those of this task alone. My scratchpad is shown whole; only my own `update_scratchpad(replaces=…)` folds it.

**A slow start** is read in the row `context_memory_view` of the installation's `logs/events.jsonl`.

Code: `context.py`, `context_layout.py` (the request), `memory_view_job.py` (the child process), `memory_floor.py`, `memory_form_facts.py` (prices), `memory_sealing.py`, `chronicle_records.py`, `chronicle_heads.py` (rows), `jsonl_tail.py`, `context_timing.py`.

### Git, in the shell and by my tools

**In the shell** Git may read any repository. Outside Cyber Pro it may change only one outside my body and my data, and a helper in an isolated copy may only read, and only that copy: its result is a patch, and its parent makes the commits. The host does not see Git inside a wrapper such as `xargs` or a program.

**My tools** `vcs_read`, `vcs_pull_ff`, `vcs_restore` and `vcs_revert` act on the repository that `root` names; without it that is the workspace, in Main usually my own source. `vcs_read` starts no hook of the repository, but its filters do run in `status`, `diff` and `identity`.

**`vcs_restore` cannot be undone.** It returns whole files to HEAD: edits, staged changes and untracked files are lost; ignored files and a repository inside the folder stay. Without paths it takes the whole folder. Without `confirm=true` it only shows what it would do, and the confirmed call can also take a file that appeared since. It makes no backup, Safety does not read it, and it does not show who made a change. So I read the preview first and restore only what I know to be mine or was asked to undo. What it cannot judge it keeps (`RESTORE_PARTIAL`).

In a checkout of my body it obeys the access level, and one refused file refuses the whole call. Outside Cyber Pro it does not remove `BIBLE.md`, but a Constitution moved to another name is not guarded. Before I restore the Constitution or the rules of BIBLE P3, I record whether that text was ever reviewed; the host only reminds me.

**For my body alone:** `preflight_review` gives an early review, `commit_reviewed` reviews and commits, `vcs_rollback` returns the running checkout to a tag or commit and restarts the server, `promote_to_stable` moves `ouroboros-stable`; the last two only send a request that can still be refused. Five tools, from `fetch_pr_ref` to `stage_pr_merge`, bring in a pull request. Another project is reviewed with `review_change` and committed with ordinary Git.

Code: `git_shell_policy.py`, `tools/vcs_read.py`, `tools/git_vcs_ops.py`.

### Web access mechanisms (three distinct paths — do not conflate)

When I report a finding from the web, I say which of the three ways brought it. No code checks that.

| | Native search | The tool `web_search` | The browser |
|---|---|---|---|
| What it is | `openrouter:web_search`, a server tool added to my own request | a query to a search source in a call of its own; every built-in source except DDGS charges | `browse_page`, `browser_action` on this computer |
| Who reads the pages | the model that is answering | the source's model; DDGS and DeepSeek only list hits | my own model; for `analyze_screenshot` a vision model |
| Who fetches them | OpenRouter | the source | this computer |
| What is recorded | up to 20 cited pages and counts, never the query | the query, in `tools.jsonl` | arguments, a preview of the result and its address, in `tools.jsonl` |
| What switches it | `OUROBOROS_MAIN_WEB_SEARCH`, off by default, OpenRouter only | Source and Model in Settings | nothing; the build must be installed |

A task that sets the web or the network to false stops all three. One that disables only the tool `web_search` still has native search.

**Which source answers `web_search`.** Auto tries OpenAI, OpenRouter, Anthropic and DDGS with the required keys or packages. A saved Model can reorder or narrow the list. Naming a Source pins it and is required for DeepSeek or a skill. A call's model is never replaced. Auto stops on unknown or broken replies to avoid paying twice.

Plan each leg's tier with its route. Fast belongs to the configured primary connection even if unavailable. Only Auto with no saved Model uses the first eligible model route. A substitute on another connection never inherits Fast.

**A skill** (`plugin:<skill>`) needs my human's exact recipient confirmation, renewed on release, installation or address change. Review checks what the skill sends because the host cannot see it. Never retry or redirect that query.

**The browser** is my own, without a window (§6.5 "My own browser"). A restricted helper (outside Cyber Pro every helper, in Cyber Pro one that just reads) reaches a private network address only if the task's `resource_policy.allowed_origins` names its origin; `localhost` and other loopback addresses need no grant. It can pass on only the origins it has.

Code: `search_routes.py`, `search_sources.py` (a skill as the source), `tools/control_subagent_spec.py` (origins).

### Vision and local image evidence

**How a picture arrives.** My human's pictures come as pixels, at most five for each message and up to 8 MiB each; any other comes as a note with its path. `view_image` attaches a local picture, and results of skills and MCP servers can bring one. If a skill's picture cannot be attached, the result does not say so. Media tools resolve relative paths from the workspace or the task’s staged `attachments/` and accept absolute paths where `read_file` reaches, including for `frames_manifest`.

**Old pictures become notes** with the path, so each can be seen again. They leave in batches, because each removal breaks the prompt cache.

**Whether my rounds send pixels** is set by `OUROBOROS_IMAGE_INPUT_MODE`: Auto sends them unless the route's own catalog says no, Inline even then; Caption sends a caption or a note, Off a note. Image tools and calls for a caption send them in every mode. The built-in local model and GigaChat get none. If nobody knows whether a model takes pictures, Auto sends them, because one refusal or its name proves nothing.

**If a provider refuses the pictures,** my round is usually tried once more on the same route, with notes, or in Auto captions, in place of the pictures new to that route. A refusal about money, access, policy or length, an unknown outcome, the last answer of a forced ending and a call of an image tool are not repeated.

**For pictures,** `vlm_query` and `analyze_screenshot` need pixels and a model: without them the answer would be invented. My human's wait choice (§6.8) comes first, then the named model alone, then Vision. If Vision cannot serve, the host tries my active model, Main, Light or a Fallback unless work must stay here. Task time bounds dispatch; the route's timeout (§6.12) and Stop apply. Only automatic captions use the caption clock.

Code: `tools/vision.py`, `vision_routing.py`, `image_preparation.py` and `vision_image_limits.py` (the fitted copy), `tools/vision_process.py`, `context.py`, `llm_messages.py`.

### Original video, audio and PDF files

**What reaches a model as it is.** The bytes identify the format, including a sound-only WebM. Originals share 20 MiB per request; confirmed ones go first, then the newest. A larger file, AVI or Matroska needs a cut. `media_wire.py` supplies one Chat shape (`video_url`, `input_audio`, PDF `file`) for the adapters. Logical history keeps references; the host checks bytes at send and records what went out per attempt (`physical_llm_candidate`).

**Who gets it.** Send fixes the recipient (§5). The digest must match, the client must be able to stop redirects, and ambient headers must not change accounts. `vision_image_limits.wire_carries` describes our adapters: Messages takes PDF; direct OpenAI Chat and Responses also take some audio; Claudexor takes PDF and supported audio, no video. Built-in local, GigaChat and native Ollama take no originals, and other compatible Chat routes get the canonical part. Main needs current evidence for the exact model: a route catalog (underlying model on `:nitro` or `:floor`), direct provider documentation or public catalog, or a subscription engine's proof (§6.3). Remote engines also need Media sharing (CLIENT_CONTRACT §13). Failed checks leave text and a reference with the reason, including on fallback.

**What a later request keeps.** Same-route, unchanged originals already received can keep their place without fresh public catalog evidence; subscriptions still prove input. A note stays a note. After my answer and my human's next message, old originals become notes so later questions do not pay for them again. Verified Continue preserves the facts. An unproved delivery stays unknown; dropping an original the request carried records the cache break (`media_original`).

**After a refusal that allows a media retry** the round first leaves out originals that no answer received, in every image mode, while keeping its pictures. An answer keeps those originals out for the task. If the engine proves it sent nothing and names a file, the retry omits it, then all originals if required; if it names a picture, the retry omits the picture while keeping the other admissible media. An unnamed engine refusal drops originals before pictures, with a final attempt carrying neither. A picture refused beside an original is held only when a request carries one (`vision_routing.retry_refused_image_round`).

**`vlm_query(file_path=…)`** sends only to the Vision recipient chosen in Settings or on the wait card. A named model must match; no fallback. Retry and Switch copy the original bytes, not the live task: the parent reads its clocks and Stop anew. Confirm the adapter and recipient; subscriptions need engine proof, with no separate model catalog check. The reply names the recipient, choice and digest. Public OpenRouter PDFs use native input to avoid paid text recognition.

### Cuts of recordings and PDFs

**Cutting on this computer.** `extract_video_frames` produces timestamped stills, a stretch of WAV or an MP4 clip; `extract_pdf_text` reads the text layer or saves selected pages as images or PDF, including scans. A smaller PDF can retain shared parts, so it is not a redaction tool. The tools cut from one read; the source digest and output coverage travel with the cut (`tools/media.py`, `view_media.record_cut`). A still uses its presentation time, not the nominal frame rate; unknown times and missing sound are named. Clips report each track's actual coverage, including what overlaps. The app sees a bounded view; the tool row keeps all output facts. A hard kill can leave a temporary copy.

**Looking and sharing.** `view_media` prepares references for my next request; `view_image` also takes a cut picture. Only the next answered send shows what reached the model. Frames and page images follow ordinary image routing, including fallback and captions; a remote engine needs Media sharing if the cut record names an owner attachment. An audio, MP4 or PDF cut needs the source's grant to the current recipient, or separate chosen Vision and an eligible source record. A file too large or unsupported whole can still grant a supported cut. A missing grant sends none. Reopening or cutting retains the witnessed account for the same source and recipient across verified Continue. A paid picture caption is reused; errors or empty captions may retry, unknown sends may not.

### What an answer says about each file

**The answer's receipt** (`attachment_access`) says whether the answering model received each file whole, read it, received a part (pages or times), got only its path, got nothing, or whether delivery is unknown. A fitted picture counts as a part. Evidence comes from the answered requests and the tool results they carried, not what the model says it saw. Other models and earlier requests are named separately, without paths, digests or keys.

The receipt is frozen with the answer or saved draft, including an older draft delivered later and a Reply answered on its own. Without a receipt delivery is unknown. Main mirrors it only with the Project's answer; host notices and outside chats get none. See CLIENT_CONTRACT "History rows" and DESIGN "Chat attachments".

### Image and video orders

Every accepted `generate_video` is a new paid order, even with the same arguments. An unclear one is recovered with `recover_video`, never repeated, and only the task that placed it can collect it, before it ends. `generate_image` and `recover_image` do the same for pictures, but only the video tools are read by Safety, at its levels Outgoing and + Commands (docs/VIDEO_GENERATION.md, docs/IMAGE_GENERATION.md).

### What is kept after a task, and what can be deleted

**Keep** forbids deleting the materials of exactly this task, not those of its helpers or successors.

**A disposable copy,** such as the folder a helper worked in, stays while a task, process or run uses it, and also for a Pause, a Keep, a retention marker, work not yet saved from it or a fact that cannot be read. Before removing it, the host saves commits, differences and new files and checks what it saved. Files that Git ignores are only listed, and are lost with the copy. If its work cannot be saved, the copy stays, unless my human accepts the counted loss with Discard in Storage and nothing else holds it.

**A helper's session scratch** stays until its parent has settled the result or cancelled the helper, or until the parent and its successors are over. A Keep that comes after the saved decision to delete is too late.

**In the engine** the thread of a plan's reviewer is released only when the whole work is over and a complete export is in the task's archive. A Keep surely prevents it only if it is saved before the release is recorded; a later one can come too late.

Storage shows what each cleanup released and still holds, and `docs/PERSISTENCE.md` says what removes each stored thing.

Code: `owner_keep.py`, `storage_free.py` (Discard), `workspace_residual.py` (saving a copy's work), `maintenance_jobs.py`, `storage_removers.py`, `retention.py`, `session_scratch.py`, `review_thread_retention.py`, `historical_retirement.py`, `delegate_result_taken.py` (the engine).

### Removing the folder of a finished task

The folder `state/headless_tasks/<id>/`, which holds a task's own `data/`, and a task's scratch in the installation's own `task_drives/<id>/` are called drives. They outlive the task because related work may still use their files, and usually become due `OUROBOROS_GC_RETENTION_DAYS` after the last ending in the work. Remove on the Storage page skips that wait, but not the checks.

A drive goes only when no task, process, delegated run or unfinished step of the work can still use it; what cannot be read counts as in use. The host first saves what the drive still owes, such as results, unread messages and logs; if something is missing or damaged and no verified copy exists, the drive stays. After a last check under the locks the drive moves to the trash, from which another job deletes it. If something of this work changed meanwhile, it waits for a later pass, and Storage shows why.

One gap remains: what a call that timed out writes later can be lost.

Code: `drive_pruning.py`, `drive_pass.py` (its child process), `drive_use.py` (who still uses it), `task_custody.py`.
