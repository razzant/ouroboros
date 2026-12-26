# 1.3 Module Directory: Work

Files of my tools, review, delegation, skills and Projects.

**Tools: files, code, commands, media and outside services.** Each tool file offers its tools through `get_tools()`; `ouroboros/tools/registry_core.py` collects them and hands on each call. The way in is `ouroboros/tools/core.py` for files (it writes, edits and searches itself), `ouroboros/tools/query_code.py` for questions about code, `ouroboros/tools/shell.py` for commands and `ouroboros/mcp_client.py` for outside tools. State lies in `task_results/artifacts/<task_id>/`, `data/uploads` and folders under `state/`. A change usually starts in the file that registers the tool.

```
ouroboros/tools/core.py — registers `read_file`, `list_files`, `write_file`, `edit_text`, `search_code`, `send_photo`, `send_video`, `send_file`, `send_links`, `show_card`, `escalate` and `forward_to_worker` (§6.1)
ouroboros/tools/core_file_tools.py — carries out `read_file` and `list_files`; tells other readers whether a file may be read (`read_admission`)
ouroboros/tools/core_secret_paths.py — says where a file tool may write (`write_block_reason`), closes peer links and Windows hosting state below Cyber Pro, tells which helpers are restricted (§6.1)
ouroboros/tools/edit_ops.py — registers `apply_patch` and `edit_batch`, which write nothing until every place is found; `edit_text` uses the same engine for one file
ouroboros/code_search_rg.py — runs ripgrep for `search_code`; skips binaries and files over 1 MB (code-navigation)
ouroboros/tools/query_code.py — registers `query_code`, ten read-only questions about source code; answers `structural` itself (code-navigation)
ouroboros/code_intelligence.py — builds the inventory of a source tree: symbols, imports, routes, calls (`state/code_intel/`, code-navigation "Local cache and consumers")
ouroboros/code_navigation.py — answers most `query_code` questions from the inventory and the source; a match by name proves no link
ouroboros/code_occurrences.py — finds the uses of a name in the current source, with line and grammar role, at most 20,000
ouroboros/code_import_candidates.py — lists the files an import could mean, for the question `impact`; keeps every match
ouroboros/code_intelligence_architecture.py — answers the question `architecture` from `domains.toml` and the code: who owns a module, which contracts a diff touches
ouroboros/code_intelligence_module_map.py — lists the modules of a domain or path with the first paragraph of their docstring (`module_map`)
ouroboros/code_shape_facts.py — tells the diff pulse how a change altered Python code, which manuals own it and if this list changed with a new module (§6.4 "Commit preflight")
ouroboros/tools/health.py — registers `codebase_health`: the largest files, longest functions and size findings of my code (§6.4 "Structural gates")
ouroboros/tools/shell.py — registers `run_command` and `run_script` and runs them in an allowed folder (§9 "Process custody")
ouroboros/tools/shell_process.py — starts and ends the commands of tools, by default within `OUROBOROS_TOOL_TIMEOUT_SEC`, and lists the running ones (§9 "Process custody")
ouroboros/process_interpreters.py — settles which Python or Node a bare name in a command means (§2 "Interpreters")
ouroboros/tools/shell_outputs.py — saves the declared `outputs` of a command with its task; refuses protected and credential paths
ouroboros/tools/shell_effects.py — notices file changes in a command's folder; accepts as throwaway (`scratch`) only files Git does not track
ouroboros/tools/shell_audit.py — names files a command seems to have written undeclared and an exit code 0 that may hide a failure
ouroboros/tools/services.py — registers `start_service`, `service_status`, `service_logs` and `stop_service` for background processes (§9 "Process custody")
ouroboros/tools/service_stop.py — reports how the stop of a service ended and what became of its declared outputs; stops nothing itself
ouroboros/tools/kept_service_outputs.py — notes in `services/kept_outputs/` what a service that outlives its task still owes it (§9 "Process custody")
ouroboros/tools/verify.py — registers `verify_and_record`: runs a check and writes its receipt to `verification_receipts.jsonl` (§6.7 "Checks that I run and record")
ouroboros/artifacts.py — keeps a task's `artifact_store` (`task_results/artifacts/<task_id>/`): results, attachments, long texts, `.scratch_manifest.json` (§6.1)
ouroboros/artifact_directories.py — saves a folder as a result of a task: a ZIP and a list of its files with hashes
ouroboros/artifact_storage.py — copies files as clones where the disk allows, never as hard links; compresses old records in place (PERSISTENCE)
ouroboros/previous_versions.py — keeps my human's file as it was before a tool changed it, in `source_handles/previous_versions/`, and names the copy (§6.14)
ouroboros/tools/query_data.py — registers `query_data`: reads runtime records by kind, never by path (§6.14 "Reading runtime records")
ouroboros/query_data_sql.py — runs one read-only SQL query on the `current`, `money` or `packs` store (§6.14 "Reading runtime records")
ouroboros/tools/recent_tasks.py — registers `recent_tasks`, pages of past results, and `live_roots`, the works running now
ouroboros/tools/owner_delivery.py — sends my messages, files and cards while I work, or from `pending_events` after a failed send
ouroboros/tools/core_artifacts.py — carries out `send_photo`, `send_video`, `send_file`, `send_links` and `escalate`, a question to my human or a helper's parent
ouroboros/link_actions.py — checks the buttons of `send_links`, at most 12 web addresses or places of the interface; one bad button refuses all
ouroboros/tools/cards.py — carries out `show_card`: checks and stores a card, widget or HTML app, then sends it with `send_card` (DESIGN "Living cards")
ouroboros/card_store.py — keeps living cards in `state/cards/`, up to 200 presses each, and those on Widgets in `state/pinned_cards.json` (§4, PERSISTENCE)
ouroboros/chat_uploads.py — stores each chat attachment once in `data/uploads` and tells its kind from its bytes (§4, §12 "Host Service boundary")
ouroboros/tools/secret_hitl.py — registers `showSecretHitl`: asks my human in a protected form for a key a skill declared; I never see it (§11.1)
ouroboros/tools/core_task_mail.py — carries out `forward_to_worker`, mail to another task; tells what became of an ended work (`ended_work_facts`, §5 "Admission and addressing")
ouroboros/tools/control_relay.py — carries out `tell_task`: sends another work my note with quoted words of my human (§6.7 "Owner routing verbs")
ouroboros/tools/control_ui_translation.py — registers `search_ui_translations` and `pin_ui_translation`: pins my human's wording of an interface text (§3.2 "Settings and onboarding")
ouroboros/tools/control_update_description.py — registers `record_update_description`: saves my text about an official update (§3 "Updates")
ouroboros/tools/search.py — registers `web_search`: asks the sources `search_routes.py` allows, or a skill's (`search_sources.py`, §6.14 "Web access mechanisms")
ouroboros/tools/browser.py — registers `browse_page` and `browser_action`: opens pages in WebKit or the pinned Chromium, acts on them, takes screenshots (§6.5 "My own browser")
ouroboros/tools/browser_session.py — keeps a task's browser running between my calls; asks `browser_policy.py` about its requests, not about redirects and WebSockets
ouroboros/tools/browser_download.py — saves the file a page visit surely brought, and ties a page script to the document Safety read
ouroboros/browser_policy.py — decides for every browser which address, script and request may go; below Cyber Pro my human's controls are off limits
ouroboros/chromium_runtime.py — installs and finds the one pinned Chromium, sandboxed unless `OUROBOROS_CHROMIUM_SANDBOX=off`
ouroboros/browser_output.py — leads the error output of the Playwright driver into the process log
ouroboros/mcp_client.py — connects to the MCP servers from Settings and calls their tools, `mcp_<server>__<tool>` (§6.5 "MCP and browser-facing external tools")
ouroboros/mcp_discovery.py — lists the tools of MCP servers in the background after a start, a changed setting or a skill's report
ouroboros/mcp_catalog.py — keeps each MCP server's last complete listing (`state/mcp/catalogs/`) and whether its last call was answered (`state/mcp/calls/`)
ouroboros/mcp_schema.py — labels an MCP server's words as untrusted, masks secrets, changes no literal value (DEVELOPMENT "MCP Client Integration")
ouroboros/mcp_headers.py — checks the HTTP headers saved for an MCP server, masks them for display and sends them to no other address
ouroboros/mcp_import.py — turns a pasted MCP configuration of Claude Code, Cursor or VS Code into a draft of the server list
ouroboros/mcp_oauth.py — keeps and renews the sign-in to a remote MCP server (`state/mcp/oauth/`)
ouroboros/oauth_engine.py — runs the OAuth steps for MCP servers and skill services, from registration to revocation (§13 "Service sign-in")
ouroboros/tools/mcp_sign_in.py — registers `remote_mcp_sign_in`: gets my human the sign-in link, finishes the sign-in or signs out
ouroboros/mcp_task_session.py — keeps one stdio MCP server process for the calls of a running task (`task_session`)
ouroboros/window_preview.py — carries pictures and commands of the Window panel between the gateway and a window server through a private socket; names the open windows of a task (`attach_offers`)
ouroboros/mcp_browser_guard.py — tells an MCP browser server whether a page, script or request may go; admits uploads, at most 16 files and 20 MiB
ouroboros/mcp_result_images.py — saves the images and files an MCP server returns; masks secrets in text, not in the bytes
ouroboros/watch_reader.py — repeats one exact read of a skill or MCP server for a watching schedule, without a model (§5 "Schedules and follow-ups")
ouroboros/service_sign_in.py — signs my human in to services of skills (`state/sign_in/grants/`); a skill never gets the refresh token (§13 "Service sign-in")
ouroboros/service_sign_in_declaration.py — reads the services a skill's manifest declares under `sign_in`; leaves out a wrong entry
ouroboros/sign_in_offers.py — notes in `state/sign_in/offers.json` in which chat I offered a skill's sign-in; says there once that it succeeded
ouroboros/tools/imagegen.py — registers `list_image_models`, `generate_image` and `recover_image` (IMAGE_GENERATION)
ouroboros/tools/video_tools.py — registers `list_video_models`, `generate_video` and `recover_video`, which never orders again (VIDEO_GENERATION)
ouroboros/video_routes.py — resolves the connection and model I name for a video; never falls back (§6.2 "Configured routes and primary return")
ouroboros/tools/vision.py — registers `view_image`, which puts a local image into my context, and `vlm_query` and `analyze_screenshot`, which ask a vision model separately (§6.14)
ouroboros/tools/vision_process.py — runs a separate call to a vision model in a child process, which a deadline or a Stop can end
ouroboros/tools/vision_media.py — sends a video, audio or PDF file unchanged, up to 20 MiB, in a `vlm_query` or my main request, only on the route my human chose (§6.14 "Original video, audio and PDF files")
ouroboros/tools/media.py — registers `extract_pdf_text` (old name `ocr_pdf`; reads no scans), `youtube_transcript`, `extract_video_frames` and `read_archive`
ouroboros/archive_reader.py — lists a ZIP or reads one file's text in it, extracts nothing; `byte_kind` names a file's type
```

**Review of changes, results and plans; tests before a commit.** The ways in are `ouroboros/tools/review_change.py`, `ouroboros/tools/plan_review.py` and the commit tools, which first have `ouroboros/preflight_runner.py` run the tests. `ouroboros/reviewer_slot_config.py` says who reviews, `ouroboros/tools/review_brief_coupling.py` what a reviewer with tools reads, `ouroboros/tools/review_admission.py` what one without tools gets, `ouroboros/review_execution.py` how it is reached, and `reduce_verdict` in `ouroboros/review_ledger.py` what counts as PASS; a change usually starts in these. Rounds lie in `state/review_ledger/`, attempts in `state/advisory_review.json`.

```
ouroboros/tools/review_change.py — registers `review_change`: sends a change, a task's result or the whole system (`/review`) to reviewers; never commits (§6.4 "Change review on any root")
ouroboros/tools/review_change_binding.py — settles whether a review reads my repository, the workspace or a registered folder
ouroboros/tools/review_change_custody.py — finds a round left open by a crash, so that a repeated call joins it instead of paying again (§6.4 "Subject operation")
ouroboros/tools/parallel_review.py — runs one round for a commit or a change: briefs and money are settled before the first reviewer is asked
ouroboros/tools/review.py — prepares and sends the review before a commit and sorts its findings into critical and advisory
ouroboros/tools/review_admission.py — fits the change into the window of reviewers without tools and checks the money limits (§6.10 "Guaranteed-fit ladder")
ouroboros/tools/review_multi_model.py — asks all reviewers of a round, each with its own model, effort and access
ouroboros/tools/review_subject.py — freezes what is reviewed: a change with its base commit or, of an official update, only what my merge added (§6.4 "Subject operation")
ouroboros/tools/review_checkout.py — makes the separate copy that reviewers read (`state/review_checkouts/`), removes it when its writer has provably ended
ouroboros/review_body_fact.py — decides by Git, install manifest or PEP 610 source, never a name, whether a repository is my body
ouroboros/tools/review_checklist.py — cuts the sections a review needs out of `docs/CHECKLISTS.md` and hashes them (`checklist_fingerprint`)
ouroboros/tools/governance_context.py — decides which rule books a reviewer gets whole, in part or as a map (§6.10 "Governance delivery")
ouroboros/tools/book_matches.py — finds the sections of ARCHITECTURE and DEVELOPMENT that speak about given files (§6.10 "Governance delivery")
ouroboros/tools/review_prompt_text.py — holds the fixed wording of review prompts and the sections on earlier rounds, my answers and my questions
ouroboros/tools/review_brief_coupling.py — builds the brief of a reviewer that reads files itself: part 1 on the change, part 2 (`coupling`) on its effect elsewhere
ouroboros/tools/scope_required_sources.py — lists the files a reviewer must read whole; a new `SCOPE_REQUIRED_SOURCES_POLICY` stops the reuse of old answers
ouroboros/tools/scope_review_contract.py — checks the answers to part 2 of a brief (`normalize_scope_items`, shared with `scripts/validate_scope_receipt.py`)
ouroboros/tools/scope_window.py — gives the window that sizes a two-part brief; if unknown, 1,000,000 tokens for the default reviewer, 200,000 for others
ouroboros/tools/review_context_atlas.py — builds the map of the repository in a brief: every tracked path, but no file bodies (`repository_index`)
ouroboros/tools/review_file_pack.py — packs changed files whole for reviewers without tools; names what it leaves out, such as files over 1 MB (§6.10 "The coupling question")
ouroboros/tools/review_binary_context.py — captures the staged diff exactly (§6.4 "Subject operation") and describes a binary file by hash, mode and size (§6.10 "The coupling question")
ouroboros/review_words.py — lists the texts a change adds, alters or removes in Python, JavaScript and HTML
ouroboros/tools/review_synthesis.py — computes each reviewer's input limit and the largest prompt a quorum can take; writes part 2 of a brief
ouroboros/tools/review_response.py — turns one reviewer's raw reply into the row the round counts: verdict, error or pending, cost, run ids
ouroboros/tools/review_helpers.py — holds what all reviews share: loading rule books, `REVIEW_PROMPT_TOKEN_BUDGET`, the money check of a round
ouroboros/tools/preflight_review.py — registers `preflight_review` (old name `advisory_review`), one reviewer's early look, free with `deterministic_only`, and `review_status` (§6.4)
ouroboros/tools/review_collection.py — reads a paid review again by its `review_reference`; records my word on what became of the change
ouroboros/reviewer_slot_config.py — builds the list of reviewers (`review_pool_slots`): catalog rows marked `review_eligible`, Main if none is, or rows I name (§7 "Review pool")
ouroboros/reviewer_window.py — finds a reviewer's context window, only to size prompts; unknown counts as 1,000,000 tokens (§6.10 "Prompt size, density and windows")
ouroboros/review_pool_migration.py — turns the retired setting `OUROBOROS_REVIEWER_SLOTS` into marked catalog rows (§11.4)
ouroboros/review_pool_receipts.py — keeps in `state/review_migrations/` the settings from before reviewers became catalog rows (§11.4)
ouroboros/review_cycles.py — counts the paid rounds of a work against `OUROBOROS_REVIEW_MAX_CYCLES`; plan questions do not count (§10 invariant 17)
ouroboros/review_price.py — measures what one review by one reviewer costs: the median of its recent rounds (USAGE_STORE)
ouroboros/review_overrides.py — counts reviews without a PASS and the commits and skills that went on regardless (`state/advisory_overrides.json`)
ouroboros/review_substrate.py — runs the reviewers of one request side by side: sends, retries, reads the answers, counts the quorum
ouroboros/review_execution.py — delivers one review by API call or delegated run and never switches; tells if a reviewer reads files itself (`delivery_retrieves`, §6.10 "Review delivery")
ouroboros/review_native_episode.py — lets an API reviewer read the repository with read-only tools, without a limit on rounds (§6.10 "Native tool-round episode")
ouroboros/review_native_images.py — gives an API reviewer the images it opened as pixels, if its route can take them
ouroboros/review_frames.py — stores the pictures an author chose for a review and hands them to each reviewer (§6.4 "Commit review evidence")
ouroboros/review_checking.py — makes the private copy in which a reviewer with write access works; nothing goes back from it (§6.10 "Review delivery")
ouroboros/review_checking_prune.py — removes reviewers' private copies and old checkouts once it is proven that nobody needs them (PERSISTENCE)
ouroboros/review_session_preparation.py — prepares the request for a reviewer that works through the engine
ouroboros/review_session_custody.py — saves a delegated reviewer's start before it is sent and finds its run again after a crash
ouroboros/review_session_reads.py — reads from the engine's journal which files a delegated reviewer opened (`harness_observed`)
ouroboros/review_session_usage.py — books a delegated reviewer's cost to its round; keeps unknown and estimated amounts apart from zero
ouroboros/review_thread_continuity.py — opens or continues the engine conversation of a reviewer or a plan; records if account and thread stayed the same
ouroboros/review_dispatch.py — marks a round as paid just before its first request; without the mark a commit, change, result or skill review sends nothing (§6.10)
ouroboros/review_custody.py — runs the threads that ask reviewers; a repeated call joins the same thread (§6.10 "Physical custody")
ouroboros/review_operation.py — owns a paid review from first request to last answer: who may stop it, how long it waits
ouroboros/review_owner_custody.py — settles paid reviews nobody waits for: their process (server session, pid) is proven dead, or the task and its Continues have ended
ouroboros/review_wave.py — holds one round together: an author who leaves ends only the wait; saves again an answer that could not be saved
ouroboros/review_live_join.py — lets a repeated review call wait for reviewers that still run in this process
ouroboros/review_waiting.py — keeps what may wake me from waiting for a review (`wake_on`) and which answers I have been shown (§10 invariant 22)
ouroboros/review_pause.py — lets me leave a running paid review; its answer waits for me and is not bought again
ouroboros/review_slot_cancel.py — says whether a stopped delegated reviewer ended, may still run or is unreadable (`ReviewSessionSucceededResultUnavailable`)
ouroboros/review_continuation.py — continues a stopped delegated reviewer that I name in `continue_seats` (§6.10 "Reading, leaving and resuming a review")
ouroboros/review_source_closure.py — copies every source a review request names into the task's store before a reviewer is paid
ouroboros/triad_review.py — sets the form of each review's answer (`review_output_shape`: array, two parts, report, plan reply); reads an array (`REVIEW_JSON_ARRAY_CONTRACT`), `[]` if clean, or two parts
ouroboros/review_verdict_extraction.py — brings the answer of a reviewer that reads files itself into form; the Light model may copy it out, never judge
ouroboros/review_seat_outcome.py — settles once what a reviewer answered: any FAIL fails it, PASS needs every part (§6.10 "Late completion and typed refusals")
ouroboros/review_verdict.py — picks the worst rating among the reviewers that count and the one line that names what blocks
ouroboros/review_doctrine.py — checks what an author claims beside the verdict, such as a landed commit; none of it can become a PASS
ouroboros/review_ledger.py — writes one record per round to `state/review_ledger/`; `reduce_verdict` settles quorum and verdict (§6.10 "Review ledger record")
ouroboros/review_records.py — defines the shared shapes of a review: a reviewer's row, request, answer, result, kinds of failure
ouroboros/review_state.py — reads and writes `state/advisory_review.json`, the list of review attempts
ouroboros/review_state_model.py — holds the review attempts in memory and defines every step they may take
ouroboros/review_state_records.py — defines one commit attempt, how many are kept and how two versions of one are merged
ouroboros/review_state_custody.py — decides which review attempts and sources must stay, for a late answer or a Continue
ouroboros/review_status_projection.py — composes what `review_status` shows: the last matching attempt, why it was blocked, the next step
ouroboros/review_projection.py — makes the short, masked view of a review for task results and pages, also from older records
ouroboros/review_execution_projection.py — says how each reviewer really worked, `api`, `harness` or `native`, and which model answered
ouroboros/review_history.py — gathers the earlier rounds of a task, from any checkout and from works it continues
ouroboros/review_history_brief.py — writes the section on earlier rounds for every reviewer: this checkout's whole, the others in short
ouroboros/review_evidence.py — freezes my browser and image checks per commit attempt; shows which answer followed which look (§6.4 "Commit review evidence")
ouroboros/review_evidence_sections.py — writes evidence for reviewers: what the task promised, what the host confirmed, my human's words verbatim
ouroboros/tools/review_result.py — runs the review of a task's result (`review_change(subject="result")`); holds its delivery until I have the outcome or finish without it (§6.7 "Result review")
ouroboros/result_material.py — lists what a task produced and keeps an exact copy of each file for its review (§6.7 "Result review")
ouroboros/result_excerpts.py — cuts text excerpts from a task's products for reviewers without tools (§6.7 "Result review")
ouroboros/task_continuation.py — saves in `state/review_continuations/` why a review stopped a work, for a later work to take up
ouroboros/tools/plan_review.py — registers `plan_task`: writing a plan is free, asking reviewers costs money; wrong calls get a `PLAN_*` refusal (§6.5 "Plan construction and review")
ouroboros/tools/plan_body_pack.py — gathers what governs a plan that changes my body: the constitution, the key invariants, the frozen contracts and the chapters its files need, whole, the rest by name (§6.5 "What the council on a plan receives")
ouroboros/tools/plan_ask.py — sends one question about a plan to the review pool or reviewers I name; enters each answer into the plan
ouroboros/tools/plan_packet.py — builds what each reviewer of a plan question reads, with the form of the reply (`PLAN_REPLY_CONTRACT`)
ouroboros/tools/plan_evidence.py — reads the files I attach to a plan question within size limits; names every omission, refuses secrets
ouroboros/tools/plan_dialogue.py — fits the conversation of the room into a plan question for each reviewer's window, newest first
ouroboros/dialogue_evidence.py — reads the conversation, progress and mail of one room as evidence with a stable address
ouroboros/tools/plan_delivery.py — chooses what a participant has not yet seen of a plan's discussion; shows the reviewers of a change its plan
ouroboros/tools/plan_review_runtime.py — turns the review pool into reviewers for a plan question (`plan_review_slots`), checks time and money, sends (`run_plan_review_slots`)
ouroboros/tools/plan_spec.py — tells from the declared paths whether a plan changes my own body (`resolve_constitutional`)
ouroboros/tools/plan_review_artifacts.py — reads plan reviews saved by older versions; nothing writes their form any more
ouroboros/tools/plan_author_history.py — follows which plan the author had chosen in plan reviews saved by older versions
ouroboros/tools/plan_review_references.py — tells open pages that a task's plan review changed (`review_reference`)
ouroboros/plan_record.py — keeps a task's plan, questions and replies; an objection stands until its reviewer withdraws it (§6.5 "The answers of the council")
ouroboros/plan_intention_ledger.py — keeps the exact texts, models and costs of a plan question in the review ledger (`intention`), without a verdict
ouroboros/deep_self_review.py — runs `/review`: one reviewer, Main by default, reads my code, Constitution and memory (§6.5 "Deep self-review")
ouroboros/commit_admission.py — checks before review that version files agree and staged Python parses; ties a test run to its files (§6.4 "Commit preflight")
ouroboros/preflight_runner.py — runs the tests of a change in a throwaway checkout and alone may say that they passed (§6.4 "Hermetic preflight proof")
ouroboros/preflight_lanes.py — runs the test groups of a commit, then each red test alone with the change and on the commits it started from
ouroboros/preflight_whose.py — decides whose a red test is: broken by the change, red before, flaky or unsettled; only broken and unsettled stop the change
ouroboros/preflight_case_facts.py — reads one pytest report the same way for my commits and for CI
ouroboros/preflight_diagnosis.py — words the refusals of a test run and shortens long output in the middle
ouroboros/preflight_inventory.py — records inside pytest which tests were collected, started and finished
ouroboros/preflight_node.py — runs the web tests (`node --test`) of a commit; refuses it if they are owed and Node is missing or too old
ouroboros/preflight_packages.py — copies the packages named in the runtime lock for a test run without importing them
ouroboros/preflight_probe.py — adds a pytest plugin that proves how many test processes really started
ouroboros/preflight_qualification.py — tells whether a commit has test evidence good enough to become my body or be published by Evolution
ouroboros/preflight_receipts.py — keeps complete test results in `state/preflight_receipts/<key>.json`, reused after a Restart
ouroboros/test_selection.py — chooses the tests of a change: a fixed minimum, direct (not indirect) importers of changed files, what the author adds
ouroboros/test_environment.py — builds the environment of test runs: own HOME and data, no provider keys; no sandbox (§9 "Test runs")
ouroboros/test_bytecode.py — compiles the code once at the start of a test run, for faster imports
ouroboros/test_evidence.py — writes logs and records of test runs to files that outlive them; compares a run with the tree under review
ouroboros/safe_test_supervisor.py — owns one command started through `scripts/safe_test.py`; ends its whole process tree at the time limit (§9 "Test runs")
ouroboros/review.py — measures my code: files over 1,600 lines or 200,000 bytes and functions over 300 may only shrink; sums up a change (`diff_pulse`, §6.4 "Structural gates")
```

**Delegation: helpers, delegated runs and the engine Claudexor.** A helper starts with `schedule_subagent` (`ouroboros/tools/control_scheduling.py`); in its worker `ouroboros/subagents.py` settles model, effort and rights. Delegated runs start in `ouroboros/tools/delegate.py`, which saves the start and then sends it through `ouroboros/gateways/claudexor.py`. `ouroboros/delegate_custody.py` records its steps in `state/current.sqlite` and says who owns it, `ouroboros/delegate_collection.py` saves its end. A change usually starts in `subagents.py`, `delegate.py` or `delegate_custody.py`.

```
ouroboros/tools/control_scheduling.py — carries out `schedule_subagent`: checks catalog row, rights, folder, depth and time left, then saves and sends the request
ouroboros/tools/control_subagent_spec.py — defines the arguments of `schedule_subagent` and names all problems of a malformed call at once
ouroboros/configured_subagents.py — reads and checks `OUROBOROS_SUBAGENTS`, the catalog of helpers my human offers, at most 50
ouroboros/subagent_runtime.py — freezes the catalog row a call names by `subagent_id` and settles at the start whether it can run; lists the helpers I see
ouroboros/subagents.py — settles once, at a helper's start, its model, effort, rights and way of running, and records them beside what was asked
ouroboros/subagent_route_health.py — checks before a delegated start that the engine offers route, access and model family (DELEGATED_ADMISSION)
ouroboros/subagent_dispatch_notes.py — records as blocked, at no cost, a start that no route could serve; tells the loop which tasks supervise a delegated run
ouroboros/supervisor_route.py — freezes the model, effort and account with which a helper supervises its delegated run
ouroboros/persistent_reasoning.py — runs one delegated task in the engine's Persistent reasoning mode when my human's words ask for it
ouroboros/tools/control_delegation.py — narrows how deep, how many and with which rights a helper may start helpers; carries out `move_to_project` (§6.15 "Project placement")
ouroboros/tools/control_route_options.py — sets OpenRouter serving options, for one work or in `state/serving_preferences.json` (§6.2 "OpenRouter serving controls & route awareness")
ouroboros/subagent_inspection.py — answers `inspect_subagent`: one row of the catalog with dated quota and measurements (PASSIVE_QUOTA_READ)
ouroboros/tools/control_task_results.py — registers `get_task_result` and `await_messages`; carries out `wait_task` and `wait_tasks` (§6.3 "Child handoffs and task waits")
ouroboros/tools/task_result_views.py — renders the shorter views of a task result (`answer`, `summary`, `evidence`) and exact fields or ranges
ouroboros/tools/join_ledger.py — registers `peek_task`, `discard_child_result`, `cancel_task`, `resume_child_task` and `override_delegation_constraint`; names undecided results at Finish
ouroboros/child_result_handoff.py — records which helper results reached me whole, so that Finish can name the others
ouroboros/tools/task_tree.py — registers `tree_note` and `tree_read`, the notes that all tasks of one tree share
ouroboros/task_tree_ledger.py — keeps a tree's notes in `data/task_trees/<root>/blackboard.jsonl`, up to 4,000 characters each, past 2 MB only decisions; holds its limits on helpers
ouroboros/tools/delegate.py — registers `delegate_start`, `delegate_wait`, `delegate_cancel`, `delegate_answer` and `delegate_message`; carries out the start (§6.9)
ouroboros/delegate_shared.py — decides whether a task may control a delegated run (`_owned_run`) or only write to it (`message_run`)
ouroboros/subagent_bootstrap.py — starts a supervising helper's delegated run before its first model call, or takes over the one it already had
ouroboros/subagent_work_order.py — writes the work order of a delegated session: assignment, my human's words, notes, rules of the body
ouroboros/delegate_start_instructions.py — holds the fixed instructions of a delegated session: access, where it may write, where evidence goes
ouroboros/delegated_owner_projection.py — prints each message of my human once per request and lets other copies point there
ouroboros/delegate_documents.py — hands task files to the engine as unchangeable documents and releases them (DELEGATED_ADMISSION "3a. Selected task documents")
ouroboros/delegate_readonly_inputs.py — gives a delegated run its `input_files` as checked copies without write access (DELEGATED_ADMISSION "3b. Selected input files")
ouroboros/delegate_git_range.py — writes a comparison of two commits, or of a commit and the staged changes, as files for `input_files`
ouroboros/delegate_continuation.py — decides whether a finished delegated run may be continued (`continue_from`): own task line, proven end, no wider access
ouroboros/delegate_start_claims.py — saves a delegated start (`START_REQUESTED`) before it is sent, sets its time limit, has my human confirm a named computer
ouroboros/delegate_engine_claims.py — reserves a delegated start at the engine; after a lost reply asks what became of the claim and does not send again
ouroboros/delegate_invocation.py — reads one saved start of a delegated run: who made it, its body, runs and decisions; names gaps (`legacy_gap`)
ouroboros/delegate_pending.py — keeps a delegated start that got no answer and repeats it byte for byte to the same engine store (`retry_of`)
ouroboros/delegate_unsent_start.py — closes a local start that never connected, including from its ended sender's saved receipt (§6.9)
ouroboros/delegate_accepted.py — asks the engine whether a start with a lost reply was accepted and binds the run it finds; has it refuse one that nobody is left to send
ouroboros/delegate_resume.py — lets a Resume pass a delegated start with a lost reply when it accepted the risk for exactly this start
ouroboros/delegate_bootstrap_identity.py — records the first delegated start of a work order, for a restart to find (`state/delegate_bootstrap/`)
ouroboros/delegate_registration_policy.py — decides whether a run's folder is registered with the engine for good, for this run or not at all (DELEGATED_ADMISSION 2a)
ouroboros/delegate_workspace_hold.py — keeps the engine's temporary registration of a folder while another Project's run works there (§10 invariant 18)
ouroboros/delegate_custody.py — defines the recorded steps of a run, cancels it and says who owns it: `OWNED`, `FOREIGN` or `UNKNOWN` (§6.9 "Nanny, transport and custody")
ouroboros/delegate_custody_current.py — keeps delegated runs as rows of `current.sqlite` and can rebuild them from `logs/events.jsonl`
ouroboros/delegate_custody_reconcile.py — settles open delegated runs at Finish, Stop, a killed worker and in the regular pass; cancels only for tasks ended on purpose
ouroboros/delegate_custody_usage.py — reads cost, tokens and model out of a finished run, keeps unknown apart from zero; holds the lock on a folder registration
ouroboros/delegate_collection.py — watches every open delegated run and saves its end, answer, changes and cost, whether or not its author looks
ouroboros/delegate_capture_attempt.py — decides when saving a delegated run's result may be tried again: on new facts, on request, after a restart
ouroboros/delegate_capture_job.py — has the maintenance process save a delegated run's changes under the run's lock
ouroboros/delegate_named_evidence.py — saves the files a delegated run left in `.review-evidence/` and names each file it could not keep
ouroboros/delegate_output.py — keeps the whole final answer of a delegated run and records which task has read it to the end (PERSISTENCE)
ouroboros/delegate_evidence.py — sums up what a task's delegated runs provably did, refused starts included (§11.1 "What is frozen")
ouroboros/delegate_containment.py — stops a delegated run whose access or HOME, as the engine reports it, exceeds the grant (§6.3 "Access disclosure")
ouroboros/delegate_source_coverage.py — records which parts of a too long work order a run has fetched; until all are, its changes cannot be applied
ouroboros/delegate_terminal.py — writes into a task's saved result which delegated runs are open, ended or undecided
ouroboros/delegate_result_taken.py — tells the engine once that a finished patch is saved here (`taken`)
ouroboros/delegate_state_sweep.py — removes the wait and recovery files of ended tasks, such as those in `state/delegate_recovery/`
ouroboros/review_thread_retention.py — saves a finished reviewer conversation whole before the engine may retire it (§6.14 "What is kept after a task, and what can be deleted")
ouroboros/historical_retirement.py — releases once per installation older reviewer conversations and folder registrations made for one use
ouroboros/delegate_directory.py — prepares a delegated run on a plain folder and saves the files it changed
ouroboros/delegate_folder_delivery.py — applies or discards a delegated run's folder copy; holds back what a failed apply may have left half done
ouroboros/delegate_folder_results.py — makes the files an investigation created in its folder copy into files of its task
ouroboros/delegate_plan.py — carries on a delegated run in plan mode; only the task that started it may turn the plan into work
ouroboros/delegate_interactions.py — answers a run's question (`waiting_on_user`, `_delegate_answer`), writes to it (`_delegate_message`), brings it my human's later words
ouroboros/delegate_message_store.py — saves each message to a running session with its exact bytes in `current.sqlite` before it is sent
ouroboros/delegate_reply.py — defines and checks the exact address of a delegated run's question (`reply_to`)
ouroboros/delegate_activity.py — turns the engine's journal of a run into typed records of speech, thinking, problems and tool counts
ouroboros/delegate_feed.py — follows the journal of every open delegated run, shows its speech and last state (`state/delegate_observation/`), reports a silent engine
ouroboros/delegate_progress.py — shows the present state of a delegated run when a wait ends and publishes its speech
ouroboros/delegate_supervision.py — carries out `delegate_wait`: the helper sleeps until a run ends or asks (§6.9 "Supervision, activity and recovery")
ouroboros/delegate_supervision_state.py — keeps a supervising helper's waits per run in `state/delegate_supervision/`
ouroboros/delegate_cut_mail.py — finds a supervising helper's letters that a wake showed only shortened, so that they stay unread
ouroboros/delegate_hold.py — keeps a supervising helper asleep on its live run when its own model call has no known outcome (§6.12 "When a model call fails")
ouroboros/nanny_pacing.py — counts a supervising helper's rounds since its last delegate call and its cost since its last start; limits nothing
ouroboros/delegate_recovery.py — proves after a crash or planned restart that a new attempt may take over a task's runs; never after a Panic or cancellation
ouroboros/delegate_recovery_holders.py — keeps the runs in the handoff of a crashed or restarted task apart, so that a bad entry spoils no other
ouroboros/delegate_restart_records.py — names in `state/delegate_recovery_transactions/` the tasks the next process may take over after a planned restart (PERSISTENCE)
ouroboros/tools/delegate_integration.py — decides what a delegated run may change, makes its private copy, saves its changes (§6.3 "Snapshots, capture and disposition")
ouroboros/tools/delegate_terminal_evidence.py — writes the final report of a run for its supervisor: answer, cost, proven access and HOME
ouroboros/tools/subagent_integration.py — registers `integrate_subagent_patch`, `compare_subagent_patches` and `integrate_delegated_patch`; applying stages, never commits
ouroboros/tools/subagent_integration_delegated.py — carries out `integrate_delegated_patch`: applies or rejects the saved changes of one delegated run
ouroboros/tools/delegate_payload_patch.py — saves what a delegated run changed in a skill; applies it only if the skill is still as the run found it
ouroboros/tools/patch_verdict.py — writes the verdict on a patch as file and record (`run_<rid>`, `delegate_run_patch_verdict`)
ouroboros/subagent_worktrees.py — makes and removes private Git copies (`copies.noindex/`), recorded in `state/private_copies/`, pinned by a branch or `refs/ouroboros/delegated*/` (PERSISTENCE)
ouroboros/worktree_removal.py — removes one private copy and its pins; proves before a repeated try that the rest is saved
ouroboros/workspace_copies.py — tells whether a private copy is one of my body; checks rights again before its changes are applied (PERSISTENCE)
ouroboros/workspace_residual.py — saves what is unsaved in a finished copy into its task's `sources.sqlite`; what cannot be saved holds the copy (§6.14)
ouroboros/private_copy_read.py — reads the records of private copies for previews and checks, without writing anything (PERSISTENCE)
ouroboros/copy_environments.py — removes the temporary environment beside a private copy (`<copy>.env`) once the work is over (PERSISTENCE)
ouroboros/body_candidate.py — gives each author of my code a separate copy of the running commit (§6.4 "Own-body candidates")
ouroboros/genesis_project.py — creates an empty Git project for a helper that builds from nothing or for a new Project
ouroboros/owner_keep.py — saves my human's Keep on one task, which every cleaner reads before it removes that task's files (PERSISTENCE)
ouroboros/tools/task_retention.py — registers `set_task_retention`: sets or releases a Keep, only from a root and on words of my human in this turn
ouroboros/owner_stop_receipt.py — records at Wrap up what was saved of a work, its helpers and runs (§5.1 "Stop policy and hurry")
ouroboros/subagent_messages.py — defines which fields identify a helper's message; keeps what the host observed apart from the helper's own words
ouroboros/helper_receipt.py — writes the receipt of a helper's start: what was asked, prepared and seen
ouroboros/subagent_history.py — records per catalog row when it last ran, on which model and account (`state/subagent_last_delegation.json`)
ouroboros/subagent_metrics.py — adds up per catalog row the measured starts, answers and silences; never decides who is chosen
ouroboros/subagent_metric_events.py — turns the receipts of tasks, delegated runs and reviews into the measurements kept per catalog row
ouroboros/depth_evidence.py — reads a task's depth in its tree, in one way for every entrance that receives one
ouroboros/effort_evidence.py — checks the engine's reports on effort and cache lifetime; asks for `promptCacheTtl` where offered
ouroboros/engine_facts.py — writes the one line on main route, engine and worker pool that I read before I start a helper or wait
ouroboros/swarm_rollup.py — counts the helpers a task has started, each start once
ouroboros/swarm_receipt.py — measures a whole task tree when it ends: times, overlaps, waits and cost
ouroboros/swarm_receipt_sources.py — reads from the stores the current facts for the receipt of a task tree (`swarm_receipt.py`)
ouroboros/swarm_wait_facts.py — records what a task waited for and what woke it
ouroboros/claudexor_observations.py — reads from the engine's quota whether an account has room for a model, is spent or unknown (PASSIVE_QUOTA_READ)
ouroboros/subscription_census.py — counts every 10 minutes during work the subscription accounts with room (`state/subscription_census.json`, PASSIVE_QUOTA_READ "Subscription census")
ouroboros/route_inspection.py — answers `inspect_route` and `GET /api/route-observation`: settings, dated prices and measured deliveries of any model route (§6.2)
ouroboros/claudexor_daemon.py — starts, attaches to and stops (`stop_outcome`) this installation's own engine in `data/claudexor`, never the one in `~/.claudexor` (§9)
ouroboros/claudexor_startup_failure.py — describes a failed start of the engine: its exit code or signal (`ExitFact`) decides whether a new try must wait
ouroboros/claudexor_restart.py — carries out Restart Claudexor; first lists the live runs it would end (§3.2 "Agent accounts")
ouroboros/claudexor_exit_facts.py — saves engine exits, memory, load and failure shares per route (`state/claudexor_route_health.json`)
ouroboros/engine_pin_policy.py — holds one rule for every restart and update: a newer pinned version replaces the running engine, a lower one does not
ouroboros/claudexor_runtime.py — installs the engine pinned in `claudexor_runtime_pin.json` under `data/state/cx`; picks what a start runs (`reviewed_node`, `planned_node`)
ouroboros/claudexor_served_runtime.py — records the highest engine version that served this data (`claudexor/ouroboros-served-engine.json`); a lower pin does not replace it (§9)
ouroboros/claudexor_runtime_retention.py — removes engine versions no start can need; the pinned, running and recorded ones stay (PERSISTENCE)
ouroboros/claudexor_node_seed.py — copies the app's Node into `state/cx/node` for the engine (PERSISTENCE)
ouroboros/claudexor_model_source.py — offers Claude Code as a model source when `OUROBOROS_CLAUDE_MODEL_SOURCE` is on (§6.2 "Caller-owned subscription model calls")
ouroboros/claudexor_ca.py — gives my human's extra certificates (`OUROBOROS_EXTRA_CA_BUNDLE`) to an engine I start and to the app's downloads
ouroboros/claudexor_credits.py — reads from the engine which accounts my human allowed to go on with paid credits
ouroboros/claudexor_credit_dispatch.py — adds my human's consent to paid credits to a Codex request the money rules allow (§6.2 "Caller-owned subscription model calls")
ouroboros/gateways/claudexor.py — talks to an engine over HTTP: finds it (`discover_daemon_at`, `daemon/control-api.json`), checks its version, starts, reads and cancels runs (§6.9)
ouroboros/gateways/claudexor_metadata.py — keeps the handshake of the running engine (`storeId`) and what it supports (`model_families_declaration`, `model_contexts_declaration`)
ouroboros/gateways/claudexor_observation.py — watches up to a thousand runs with one waiting call (`wait-many`)
ouroboros/gateways/claudexor_run_events.py — receives a run's journal from the engine as it is written; knows where to go on after a break
ouroboros/gateways/claudexor_start_claims.py — carries the five `/v2/start-claims` operations by which a start is reserved at the engine
ouroboros/gateways/claudexor_threads.py — carries the engine's conversations: create, add a turn, read, export and retire
ouroboros/gateways/claudexor_uploads.py — carries documents into the engine's store and releases them, as `delegate_documents.py` decides
ouroboros/gateways/claudexor_identity.py — reads which model, account and effort a run really had (`--model` for Antigravity and Cursor, §6.10 "Session identity")
ouroboros/gateways/claudexor_images.py — carries image requests to the engine (`requestKind=image`) and checks each image (IMAGE_GENERATION "Subscription contract")
ouroboros/gateways/claudexor_live_runs.py — lists the runs an engine holds, whoever started them, for Restart Claudexor (§3.2 "Agent accounts")
ouroboros/gateways/claudexor_route_health.py — reads how many runs of each route failed in the last seven days (§9 "Owned daemon stop and startup failure")
ouroboros/gateways/claudexor_routing.py — reads what the engine noted about accounts, refused models and overloads, for Accounts and `inspect_route`
ouroboros/gateways/claudexor_maintenance.py — carries installs and updates of the engine's programs; releases a folder registration (§6.3 "Vendor program maintenance")
ouroboros/gateways/__init__.py — marks the folder of transports to outside services as a Python package
ouroboros/harness_maintenance.py — serves installs and updates of the engine's programs for Accounts, Connect and my tools (§6.3 "Vendor program maintenance")
ouroboros/harness_program_facts.py — saves what the engine last said about its programs (`state/harness_programs.json`)
ouroboros/remote_engines.py — connects by SSH to engines on other computers (`OUROBOROS_ENGINE_CONNECTIONS`); new work goes only to one my human trusted
ouroboros/remote_ssh.py — holds the one SSH session to a remote engine and proves which computer and login it reached
ouroboros/remote_identity.py — names this installation in its remote work (`installation_id`), so that stops and cleaning touch only its own
ouroboros/remote_workspace.py — copies a remote run's folder and inputs to its computer and brings the patch back (§6.9 "Runs on another computer")
ouroboros/remote_directory.py — sends a folder without Git to the computer of a remote engine as plain files
ouroboros/remote_collector.py — writes the shell steps that read a remote copy with my own Git settings, never with those of the session
ouroboros/remote_returns.py — brings home what a remote run's patch does not carry, evidence up to 50 MiB and ignored files up to 5 MiB (`returned.json`)
ouroboros/remote_fact_mirror.py — keeps local copies of the engine's own records of a remote run
ouroboros/remote_retirement.py — removes a remote run's folder once its result is settled and no waiting file, Keep or Continue holds it
ouroboros/remote_session_policy.py — keeps how long a remote session may go on without this computer: 15 minutes, or 1, 2 or 4 hours (`OUROBOROS_ENGINE_SILENT_PERIODS`)
ouroboros/remote_deadline.py — sets and renews the time limit a remote engine enforces (`state/remote_permissions`); renews nothing after a Stop or Panic
ouroboros/remote_deadline_protocol.py — reads the engine's time limits, clock and answers in the form `run-deadline/1`
ouroboros/remote_stops.py — records a Panic stop still owed to a remote run and delivers it after the next start (§9 "Panic path")
ouroboros/tools/peer_delegate.py — registers `delegate_to_ouroboros` and `message_ouroboros`, letters to my human's linked Ouroboros (§12.1 "Linked Ouroboros")
ouroboros/gateways/peer.py — carries letters to my human's linked Ouroboros (`/api/letters`) and shows each as a run (§12.1 "Linked Ouroboros")
```

**Skills and extensions.** I come in through `ouroboros/tools/skill_exec.py` and `ouroboros/tools/skill_source_tools.py`, my human through the Skills page; switches, grants and the deletion of a local skill by either end in `ouroboros/skill_lifecycle_actions.py`, uninstalling one that came from a source in `ouroboros/skill_source_install.py`. `ouroboros/skill_loader.py` joins each skill with its state from `state/skills/<name>/`, `ouroboros/extension_loader.py` loads extensions. A change usually starts in `ouroboros/skill_review_status.py` (which files may run), in `ouroboros/extension_plugin_api.py` (what an extension can reach) or in `ouroboros/skill_source_install.py` (how a skill arrives).

```
ouroboros/tools/skill_exec.py — registers `list_skills`, `skill_review`, `skill_exec`, `toggle_skill` and `skill_owner_action`; runs a skill's scripts (§13 "Skill gates")
ouroboros/tools/skill_owner_actions.py — reads the arguments of `toggle_skill` and `skill_owner_action` for `skill_lifecycle_actions.py` (§6.5 "Skills and extensions")
ouroboros/skill_loader.py — finds the skills in `data/skills` and connected folders (`OUROBOROS_SKILLS_REPO_PATH`), with switch, review and grants from `data/state/skills/<name>/` (§13)
ouroboros/skill_discovery_reuse.py — lets one process reuse its list of skills while none of the files behind it has changed (§13 "Skill gates")
ouroboros/skill_identity.py — computes the release digest of a skill, one hash over its files and declared packages (§13 "Skill review authority")
ouroboros/skill_catalogue.py — writes the answer of `list_skills` and the full text of skills that stand in my context (§13)
ouroboros/skill_readiness.py — tells whether a skill can run now and names each blocker with the step that removes it (§13 "Skill gates")
ouroboros/skill_conflicts.py — decides which skills that are switched on exclude each other (§13 "Skill gates")
ouroboros/skill_peer_inventory.py — reads for the check of conflicts what the other skills declare and their switch (`SkillPeer`, §13 "Skill gates")
ouroboros/skill_dependencies.py — reads which packages a skill declares; has them installed once its files are accepted (§13 "Sources, installs and dependencies")
ouroboros/skill_payload_binding.py — finds the folder a file tool means by a skill's name; closes a `.seed-origin` copy to edits (§13 "Extension import and isolation")
ouroboros/skill_context_snapshot.py — adds to a root's request the facts a granted extension keeps in a local file (§6.5 "Skills and extensions")
ouroboros/skill_schedule_suggestions.py — shortens the schedules a skill's manifest suggests for the list of skills
ouroboros/skill_mcp.py — writes the MCP servers a skill declares into `MCP_SERVERS` after a preview (§6.5 "MCP and browser-facing external tools")
ouroboros/secret_requests.py — keeps what became of a `showSecretHitl` request for a skill's keys; the value goes to Settings and not to me (CLIENT_CONTRACT)
ouroboros/tools/skill_preflight.py — registers `skill_preflight`: checks a skill's manifest, syntax and declarations without a model (CREATING_SKILLS)
ouroboros/skill_review.py — carries out `skill_review` and writes its verdict to `state/skills/<name>/review.json` (§13 "Skill review authority")
ouroboros/tools/review_skill.py — writes the question, the rules and the files for the reviewers of a skill (§13 "Skill review authority")
ouroboros/skill_review_packs.py — keeps the frozen copy that all reviewers of a skill read; refuses compiled programs (§13 "Skill review authority")
ouroboros/skill_review_status.py — decides whether the current files of a skill may run (`executable_review`, §13 "Skill review authority")
ouroboros/skill_acceptance.py — reads what besides a review lets files run: a trusted source, a Skip, my human's own edit (§13 "Skill review authority")
ouroboros/skill_owner_attestation.py — carries out Skip review and Turn on anyway on my human's word, after the preflight (§13 "Skill review authority")
ouroboros/skill_review_runner.py — runs a skill's review as a job (`review_job.json`, `skill_review_*` events), then loads the skill (§13 "Skill review authority")
ouroboros/skill_review_output.py — writes the text of a skill's review that I and the chat card get, sorted by reviewer
ouroboros/skill_review_history.py — finds earlier reviews of a skill for the Skills page and the chat card, also in the old `review_history.jsonl`
ouroboros/skill_candidate.py — copies a local replacement for a skill and ties its review to exactly these files (§13 "Skill review authority")
ouroboros/skill_candidate_activation.py — puts a reviewed replacement in the place of a skill and undoes a failed change (§13 "Skill review authority")
ouroboros/skill_repair_admission.py — refuses a skill repair's next write if the files have changed otherwise (`base_content_hash`, §13 "Extension import and isolation")
ouroboros/skill_lifecycle_queue.py — lets one change of an installed skill run at a time in all processes (`state/skill_lifecycle.lock`, §13 "Skill gates")
ouroboros/skill_lifecycle_actions.py — carries out a switch, a grant, a Skip or a deletion for the Skills page and for me (§6.5 "Skills and extensions")
ouroboros/skill_grant_follow.py — keeps which keys and permissions were granted for which files; lets keys follow a reviewed repair (§13 "Skill review authority")
ouroboros/skill_install_record.py — keeps a skill's source, original release and why it may run in `state/skills/<name>/install.json` (§13 "Sources, installs and dependencies")
ouroboros/skill_uninstall_state.py — decides whether a skill can be uninstalled, deleted or neither (§13 "Sources, installs and dependencies")
ouroboros/tools/skill_source_tools.py — registers `skill_sources`, `skill_search`, `skill_install` and `skill_update` (§13 "Sources, installs and dependencies")
ouroboros/skill_sources.py — reads and changes the list of sources in `OUROBOROS_SKILL_SOURCES` (§13 "Sources, installs and dependencies")
ouroboros/skill_source_catalog.py — lists what each source holds and which installed skill has an update (§13 "Sources, installs and dependencies")
ouroboros/skill_source_git.py — keeps a shallow clone of each Git source in `state/skill_sources/` (§13 "Sources, installs and dependencies")
ouroboros/skill_source_search.py — ranks the entries of all sources for `skill_search` and the Browse page (§13 "Sources, installs and dependencies")
ouroboros/skill_source_install.py — installs, updates and uninstalls skills from sources, keeps the previous copy (§13 "Sources, installs and dependencies")
ouroboros/skill_builtin.py — installs the skills the app ships in `skills/` and renews unchanged copies (§13 "Sources, installs and dependencies")
ouroboros/skill_starter.py — offers skills at the first setup (`OUROBOROS_STARTER_SKILLS`) and installs the chosen ones once (`state/skill_starter.json`, PERSISTENCE)
ouroboros/onboarding_connections.py — shows and completes in setup the card by which a built-in skill connects to its service (§12.1)
ouroboros/marketplace/__init__.py — opens the ClawHub package; refuses its client a redirect to a host that is not allowed
ouroboros/marketplace/clawhub.py — searches ClawHub, an outside registry of skills, and reads archives from it (§13 "Sources, installs and dependencies")
ouroboros/marketplace/fetcher.py — unpacks or copies a skill for all installers, refuses unsafe paths, links and sizes, swaps the finished folder in
ouroboros/marketplace/adapter.py — translates a ClawHub package's description into a `SKILL.md` and names what prevents its installation
ouroboros/marketplace/install.py — installs, updates and uninstalls ClawHub skills; restores files for the other installers too (§13 "Sources, installs and dependencies")
ouroboros/marketplace/install_specs.py — sorts a skill's packages into those the host installs and those my human installs (§13 "Sources, installs and dependencies")
ouroboros/marketplace/isolated_deps.py — installs a skill's packages into its own `.ouroboros_env`, recorded in `deps.json` (§13 "Sources, installs and dependencies")
ouroboros/marketplace/provenance.py — keeps where a ClawHub skill came from (`clawhub.json`) and what was published (`ouroboroshub.json`, §13 "Sources, installs and dependencies")
ouroboros/tools/skill_publish.py — registers `submit_skill_to_hub`: publishes a skill as a pull request (§6.5 "Skill publication")
ouroboros/skill_publish_eligibility.py — tells without a scan whether a skill shows Publish and whether a task for it may start (§6.5 "Skill publication")
ouroboros/skill_publish_destination.py — decides to which GitHub repository a skill goes; replaces unexplained content only on my decision (§6.5 "Skill publication")
ouroboros/skill_publish_snapshot.py — captures the exact files of one publication, from which everything is sent (§6.5 "Skill publication")
ouroboros/skill_publish_scanner.py — searches the captured files for keys with Betterleaks, names none in its report (§6.5 "Skill publication")
ouroboros/skill_publish_github.py — reads the destination on GitHub and writes fork, branch, files and pull request (§6.5 "Skill publication")
ouroboros/skill_publish_client.py — sends one request to the GitHub API with the token from Settings and hides secrets in its errors
ouroboros/skill_publish_result.py — checks the receipt of the pull request, without which a publishing task does not count as done (§6.5 "Skill publication")
ouroboros/betterleaks_runtime.py — finds the pinned Betterleaks program, first in the app; downloads it only by its own command (§8 "Build scripts")
ouroboros/extension_loader.py — loads and unloads the extensions that may run, here or through a child process (§13 "Extension import and isolation")
ouroboros/extension_plugin_api.py — gives an extension its one object for reaching the host, `PluginAPIImpl` (§13 "Extension import and isolation")
ouroboros/extension_process_runner.py — runs each call of an extension with own packages or compiled code in a child process (§13 "Extension import and isolation")
ouroboros/extension_child_catalog.py — checks again in the host what the child process of an extension says it registers (§13 "Extension import and isolation")
ouroboros/extension_registry_state.py — keeps in memory what loaded extensions registered, and leases on files in use (§13 "Extension import and isolation")
ouroboros/extension_liveness.py — answers in one place whether an extension should run, whether it does and what is missing (§13 "Skill gates")
ouroboros/extension_import_staging.py — copies an extension's files before their import into a folder named by their content (§13 "Extension import and isolation")
ouroboros/extension_isolated_deps.py — puts a skill's own packages on the import path of its one-call child, once, and lets the handlers of a skill run one at a time (§13 "Extension import and isolation")
ouroboros/extension_surface_names.py — builds and reads the names of an extension's tools, routes, tabs and settings, prefixed with the skill's name
ouroboros/extension_reconcile_queue.py — carries changes of extensions between the server and the workers in files under `state/` (§12 "Companion processes")
ouroboros/extension_companion.py — starts, restarts and stops the lasting processes a skill declares; the server alone runs them (§12 "Companion processes")
ouroboros/extension_health.py — records in `health.json` whether an extension loads and which lasting process of it failed (§12 "Companion processes")
ouroboros/event_bus.py — hands events to the extensions that subscribed to them (§13 "Extension import and isolation")
ouroboros/extension_contributions.py — takes over what an extension's manifest offers, such as buttons and speech engines (§3 "Extensions and Widgets")
ouroboros/gateway/contributions.py — lists the buttons, speech engines and other offers of loaded skills to the interface and serves their files (CLIENT_CONTRACT)
ouroboros/extension_ui_validation.py — checks the widgets, settings sections and offers a skill declares (§3 "Widgets page")
ouroboros/extension_widget_assets.py — checks and reads the browser files a module widget names, at most 256 files and 32 MiB (§3 "Module widget bridge")
ouroboros/icon_geometry.py — draws a skill's icon anew from its shapes alone, in the colour of the text (`currentColor`)
ouroboros/extension_route_stream.py — streams the answer of a route in a child process to the browser, without a time limit (§3 "Out-of-process extension responses")
ouroboros/extension_routing.py — runs a skill's model router and asks the model my human bound to an extension (§13 "Model routers and work sources")
ouroboros/extension_late_result.py — lets a tool that sent a message return the answer later to the room it was called from (§12 "Operation correlation")
ouroboros/deployment_extensions.py — applies an administrator's policy: which extensions must be on, whose code is trusted, which changes are refused (DEPLOYMENT)
ouroboros/skill_token.py — wraps the token with which a skill calls the Host Service, so that it shows up in no text (§12 "Host Service boundary")
```

**Projects, chats, task records and work folders.** `ouroboros/projects_registry.py` is the way in for Projects and says in which room a task lives. The facts of tasks lie in `state/current.sqlite` (`ouroboros/store.py`), written by `ouroboros/task_results.py` and read through `ouroboros/task_status.py`; chats lie in `state/dialog.sqlite` (`ouroboros/dialogue_store.py`). When a task ends, `ouroboros/headless.py` publishes its patch and files. A change to a stored fact usually starts in `ouroboros/store_hot_facts.py` or `store.py`, one to what a room shows in `ouroboros/room_membership.py`.

```
ouroboros/projects_registry.py — keeps the Projects in `state/projects.json` and says in which room a task lives; only my human deletes one (§6.15 "Project registry and lease")
ouroboros/project_registry_recovery.py — saves `projects.json` with a certified copy; restores a lost registry only from a copy proved to be the latest (PERSISTENCE)
ouroboros/project_registry_layout.py — lays out `projects.json` so that on macOS a change of one value rewrites only its own bytes
ouroboros/project_admission.py — decides whether work may start in a Project, and once more when the task enters the queue (§6.15 "Project registry and lease")
ouroboros/project_closure.py — applies closing and reopening to a Project's row and selects Projects by it for lists
ouroboros/project_folder.py — shows a Project's working folder; changes it only while the Project has no usable one (`manage_project_folder`, §3.1 "Project rooms")
ouroboros/project_sources.py — attaches a folder to a Project (`init_git` on request) or clones a Git address; `apply_folder` records it, or `no_folder`
ouroboros/project_volume.py — tells whether a new Project folder would collide with my own folders or one that any Project holds, even a deleted one
ouroboros/project_lease.py — lets one tree at a time write in a shared folder (§6.15 "Project registry and lease")
ouroboros/project_placement.py — moves a work into a Project: its room changes at once, its folder only at its next start (§6.15 "Project placement")
ouroboros/project_naming.py — names works and Projects, at admission without a model, a turn in Main by one Light call (§5 "Admission and addressing")
ouroboros/project_handoff.py — leaves a receipt in Main when work moved into a Project, sent by `supervisor/terminal_delivery.py` (§3.1 "Project handoff receipts")
ouroboros/project_dialogue.py — builds what Main and a Project show of each other's messages, questions and endings (§3.1 "Main rows and host-stamped card rows")
ouroboros/project_completion_facts.py — stores the facts of a finished task with its row in Main (§3.1 "Main rows and host-stamped card rows")
ouroboros/tools/project_journal.py — registers `journal_write`, `journal_read`, `workpad_read`, `workpad_write` and `update_focus` (§6.15 "Memory of a Project")
ouroboros/tools/project_journal_reader.py — cuts `journal_read` into pages that new rows do not shift
ouroboros/dialogue_store.py — keeps every chat and progress row in `state/dialog.sqlite`; `append` writes a row and its room's facts together (PERSISTENCE)
ouroboros/dialogue_retry.py — holds in memory chat rows that could not be saved, at most 2,048 or 4 MiB; what is left after one try at exit is lost (PERSISTENCE)
ouroboros/dialogue_read_budget.py — counts the bytes of the chat rows a read would load, so that a page stops at its limit
ouroboros/dialogue_positions.py — turns a row's place in the chat store into the counts older records cite, and back
ouroboros/dialogue_import.py — moves chats from the old JSONL logs into `state/dialog.sqlite` and writes them back for an older version (PERSISTENCE)
ouroboros/dialogue_history_evidence.py — looks for signs of Projects in saved chats when `projects.json` is missing, to tell a first start from a loss
ouroboros/dialogue_unpack.py — unpacks compressed progress rows in a stopped copy of the data folder for an older version; runs only by hand (PERSISTENCE)
ouroboros/dialogue_word_index.py — proposes chat rows by word for `chat_history(words=…)` (PERSISTENCE)
ouroboros/dialogue_conversation_index.py — proposes chat rows by conversation ID, including unindexed rows (PERSISTENCE)
ouroboros/room_membership.py — decides which rooms show a chat row, by its work, where it was written and what it answers (§3.1 "Main rows and host-stamped card rows")
ouroboros/room_appearances.py — indexes the rows a Project shows though they were written elsewhere (PERSISTENCE)
ouroboros/room_messages.py — keeps the time of each room's newest message, by which the sidebar orders Projects (§3.1 "Main rows and host-stamped card rows")
ouroboros/room_archive.py — shows saved rooms, for reading only, while the Project registry cannot be read (§3.1)
ouroboros/chat_annotations.py — records in `logs/chat_annotations.jsonl` where each message was routed; past 800 KB it drops outdated rows (PERSISTENCE)
ouroboros/routing_wait.py — waits for the receipt of a started work or a sent note; tells me later what became of it (`[SENT_ACTS]`, §6.7 "Owner routing verbs")
ouroboros/promotion_intent.py — saves the start of a new work before it is sent, so that a restart can tell `not_started` (§6.7 "Owner routing verbs", §10 invariant 27)
ouroboros/owner_words.py — shows helpers, delegated runs and reviewers my human's dated words that govern a work, word for word (§10 invariant 26)
ouroboros/owner_citation.py — opens a message or press of my human by its address and proves it is theirs; grants nothing (§6.1 "Safety and runtime mode")
ouroboros/unanswered_owner_mail.py — marks words of my human as Not answered when the turn that took them ended without finishing
ouroboros/work_sources.py — gives a model router what was granted to it of the work it serves, for one call (§13 "Model routers and work sources")
ouroboros/store.py — keeps the current facts of all tasks in `state/current.sqlite`; each write raises `meta.commit_seq` (PERSISTENCE, USAGE_STORE)
ouroboros/store_access.py — sets how long the calling code may wait for the current store and whether it may use only a published one
ouroboros/store_connections.py — lends SQLite connections and keeps other reads of a database file from dropping its locks (USAGE_STORE "5. Lock tiers")
ouroboros/store_capture.py — takes a query's whole answer in one step, so that a reader does not hold up writers (DEVELOPMENT "Changing or moving a store")
ouroboros/store_journal.py — chooses at a start between WAL and rollback journal for each store; an ordinary open never changes it (USAGE_STORE)
ouroboros/store_checkpoint.py — copies the WAL of the three stores into their files in the job `wal_checkpoint` (§5 "Maintenance and custody")
ouroboros/store_import.py — builds the current store once from older versions' task files; writes the facts back for such a version (§2 "Boot order", PERSISTENCE)
ouroboros/store_empty.py — answers reads of a data folder without a store from an empty copy in memory
ouroboros/store_hot_facts.py — keeps what controls and lists read, such as pause and budget hold, in columns of their own (§6.1 "Task lifecycle")
ouroboros/store_task_cards.py — keeps a card's number of tool calls and last line in a small row of its own (PERSISTENCE)
ouroboros/store_bindings.py — records once per task in `state/current.sqlite` to which Project it belongs (§6.15 "Project registry and lease")
ouroboros/store_timing.py — measures how long each store transaction waited for and held its lock, for `logs/store_sites.jsonl` (PERSISTENCE)
ouroboros/maintenance_jobs.py — keeps one row `job:<name>` per background job: its state, how far it came, what it released and what it still holds (§6.14)
ouroboros/install_identity.py — names the installation in `state/install.json` and says whether this process may change a stored folder (PERSISTENCE)
ouroboros/task_results.py — merges a status or result into a task's record, keeps an ended task ended, finds root and parent (`resolve_ctx_lineage`, §6.1 "Task lifecycle")
ouroboros/task_store.py — reads and patches task records in the current store, one, many or a whole tree (PERSISTENCE)
ouroboros/task_reads.py — reads the tasks of one history page together, with their retries and the copies in helpers' folders
ouroboros/task_result_schema.py — stamps task records with `_schema_version`; moves unstamped, future or malformed ones to `task_results/quarantine/` (§11.4)
ouroboros/task_status.py — works out a task's real status; keeps who runs it (`execution_owner`) apart from being seen alive (`execution_observation`, §5, §10 invariant 14)
ouroboros/outcome_ending.py — decides once, for every page and for me, how a work ended and by whom (§3.1 "Main rows and host-stamped card rows")
ouroboros/tool_error_words.py — puts in plain words which tool call failed or why a check did not pass (§3.1 "Task cards, errors and reason lines")
ouroboros/terminal_projection.py — publishes the result of an ended root in its Project and in Main without a model (§3.1 "Main rows and host-stamped card rows")
ouroboros/terminal_time.py — keeps when each attempt of a task ended, apart from its publication (§6.5 "Post-task work")
ouroboros/pause_notices.py — words why a work pauses for a technical reason; keeps the notice owed until the chat has it (§5.1 "Waiting, holds and Resume")
ouroboros/headless.py — prepares a task's own data folder, takes over the results of a helper, publishes the patch and files of an ended task (§6.7)
ouroboros/headless_status.py — names the states of a task's files, from pending to ready or failed; constants only
ouroboros/history_retention.py — separates what of a helper's work is taken over at once from the history that follows later (`memory_export.json`)
ouroboros/task_custody.py — decides whether an admitted task's data folder may go; first saves what only it holds (`settle_child_drive`, §6.14)
ouroboros/drive_pruning.py — picks old data folders in `state/headless_tasks/` and `task_drives/` for `settle_child_drive`; removes old task trees
ouroboros/drive_pass.py — removes the data folders of finished works in a maintenance child; what only the server knows it asks over its pipes (§5)
ouroboros/drive_use.py — tells why a finished task's data folder must stay: related work, a pending Continue, a process or a fact it cannot read
ouroboros/retention.py — turns the one age limit for disposable files, `OUROBOROS_GC_RETENTION_DAYS`, 7 by default, into a date (§9 "Restart and retention")
ouroboros/payload_release_state.py — reads which files of a task my human released on the Storage page (PERSISTENCE)
ouroboros/coop_checkpoint.py — commits what helpers left uncommitted in a host-made folder (`write_root`) once the tree is quiet (§6.7 "What a task changed: the capture")
ouroboros/workspace_admission.py — admits a task's folder, apart from my body and data; never replaces an unusable one by my checkout (§1 "A task in somebody's folder")
ouroboros/workspace_preflight.py — reports a workspace's kind, tools and Git state; prepares scratch for a delegated session (§1 "A task in somebody's folder")
ouroboros/workspace_executor.py — runs a task's commands and services on this computer or in its Docker container (§9 "Process custody")
ouroboros/workspace_executor_paths.py — translates paths between this computer and a container (§6.14 "Outputs of commands and services")
ouroboros/docker_process_observer.py — builds the shell check that tells inside a container whether a process still runs (§9 "Process custody")
ouroboros/workspace_patch_capture.py — writes what a task changed as `workspace.patch` and `workspace_patch.json`; lists withheld credentials (`sensitive_blocked`, §6.7)
ouroboros/workspace_patch_rules.py — says what stays out of a workspace patch, such as tools' own folders and `.env` files, and why; names it for a terminal (`left_out_line`)
ouroboros/workspace_file_outputs.py — carries changed files a patch cannot hold, large or binary, beside it (§6.3 "Snapshots, capture and disposition")
ouroboros/workspace_capture_result.py — reads one published patch or file result and checks it against its manifest
ouroboros/tools/patch_staging.py — applies a patch and stages it; undoes only what it can prove it did (§6.3 "Snapshots, capture and disposition")
ouroboros/session_scratch.py — records who holds each scratch folder of a delegated session and releases it when the holder has ended (PERSISTENCE)
ouroboros/session_scratch_allocation.py — creates the scratch folder of a delegated session with its mark and record
ouroboros/session_scratch_removal.py — deletes a released scratch folder of a session, its proof of ownership last
ouroboros/deliverables_paths.py — gives the configured Deliverables folder as it is spelled, without following links
ouroboros/execution_domain.py — reads the `execution` part of a deployment policy: container, engine and folders for people's work (DEPLOYMENT "Execution domain")
ouroboros/work_domain.py — carries out each step on a work folder of a managed deployment inside its container (DEPLOYMENT "Execution domain")
ouroboros/work_domain_commands.py — lets an operation run its nested commands under its own Stop check and wait (§9)
ouroboros/work_skill_payloads.py — copies a skill's reviewed files into a managed deployment's work folder (DEPLOYMENT "Execution domain")
```
