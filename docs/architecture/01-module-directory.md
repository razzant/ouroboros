# 1.1 Module Directory

What my files do and which section tells how they work. Here: server, app, Git, settings. The live list: `query_code` (`module_map`).

```
web/, web/ui.css, web/modules/ — my interface in plain JavaScript and its styles; §3 begins with the modules
skills/browser_speech/, skills/device_voice/, skills/templates/ — built-in speech and starter skills (`skills/builtin.json`)
skills/live_conversation/, skills/gemini_live/, skills/grok_realtime/, skills/openai_realtime/ — built-in live calls and the providers behind them (§13.1)
```

In a row the first name carries the folder of the names after it, files that belong together share a row, and `query_code` with `module_map` gives the first words of each file (§1 "Code navigation").

The folders: `supervisor/` runs in a thread of the server (§5). In `ouroboros/`, `contracts/` holds the frozen contracts (§11.1), `gateway/` everything that comes in over HTTP and WebSocket (§1, §4), `gateways/` thin adapters for what I call outside, without rules of their own (§1), `tools/` my tools, where a file is found by itself (§6.1), and `marketplace/` the skill hub ClawHub (§13).

**Supervisor: queue, workers, events and runtime control.** The way in is the loop `_run_supervisor` in `server.py`. `supervisor/queue.py` holds the queue, and a worker's reports come back through `supervisor/events.py`.

```
supervisor/queue.py, queue_publication.py, queue_snapshot.py, queue_transitions.py, ouroboros/queue_observation.py — the task queue and its saved copy (§5.1)
supervisor/dispatch_choice.py, worker_assignment.py, task_admission.py, task_ownership.py — which task is admitted and who gets it (§5)
supervisor/workers.py, worker_pool_lifecycle.py, pool_admission.py, worker_process.py, worker_health.py, task_reaper.py — the worker processes: how many, what one runs, a dead one (§5, §5.1)
supervisor/queue_timeouts.py, cognitive_operations.py, silence_attention.py — time limits; silence alone ends nothing (§5.1)
supervisor/__init__.py — only marks `supervisor/` as a Python package
supervisor/state.py, state_initialization.py, first_meeting.py — `state/state.json`, budget left, new or reset installation (§2)
supervisor/work_stop_migration.py, direct_roots.py — one-time takeover of what older versions saved about tasks
supervisor/message_bus.py, message_ingress.py, log_addressing.py, ouroboros/owner_commands.py — messages taken once, addressed, commands (§4.1)
supervisor/worker_chat_lane.py, conversation_lane.py, inline_carrier.py, active_activity.py, update_quiz_turn.py — conversation turns: no queue, workers of their own (§5)
supervisor/worker_promotion.py, events_project_routing.py, events_coop_checkpoint.py, ouroboros/promotion_source.py — tasks and Projects begun from chat, a Project folder's commit (§6.7)
supervisor/events.py, event_observation.py, event_taxonomy.py, events_worker_reports.py — the event bus from the workers (§5)
supervisor/events_task_done.py, events_chat_delivery.py, card_delivery.py, progress_writer.py, progress_delivery.py — a task's progress, chat messages and cards, up to Done (§5.1)
supervisor/events_schedule_task.py, events_subagent_admission.py, workspace_preparation.py, task_dispatch.py, subagent_task_truth.py — helpers from `schedule_subagent`: admission, caps, start (§6.3)
supervisor/events_runtime_controls.py, events_evolution_done.py, consciousness_carriers.py — Evolution, consciousness, rollback (§6.13)
supervisor/events_budget.py, budget_resume.py, budget_resume_unstarted.py, exact_resume_publication.py — usage, the money limit and the return of paused work (§6.8)
supervisor/owner_pause_control.py, owner_pause_resume.py, events_mind_controls.py, ouroboros/tools/control_mind.py — Pause and Resume of a whole tree, by my human or me (§6.8)
supervisor/worker_owner_wait.py, park_confirmation.py, sleep_wake.py, ended_work_helpers.py — tasks that wait or sleep: the kept worker, wake and close (§5.1, §6.8)
supervisor/continuation_admission.py, tree_census.py, ouroboros/local_custody_repair.py, custody_owed.py — Continue after an interruption (§6.8)
supervisor/queue_schedules.py, schedule_lifecycle.py, schedule_occurrence.py, schedule_time.py, schedule_watch.py, schedule_notes.py, schedule_view.py, followup_policy.py — schedules: the table, due times, watches and notes (§5)
ouroboros/tools/followup.py, followup_trigger.py, ouroboros/schedule_contract.py, ouroboros/gateway/schedules.py — making schedules, tool and API (§5)
ouroboros/tools/control.py, control_routing.py, control_events.py, control_runtime.py, control_models.py — my tools that steer work and myself (§6.1, §6.3)
```

**Cancellation, my human's controls and the processes I started.** Every Stop enters through `request_cancel` in `ouroboros/cancel_intents.py`, which only writes it down; `supervisor/task_lifecycle.py` carries it out. `ouroboros/process_custody.py` decides what survives the server.

```
ouroboros/cancel_intents.py, cancel_stop_observation.py, cancel_retry_lineage.py, supervisor/task_lifecycle.py, cancel_publication.py — every Stop: saved first, then carried out and written as a result (§5.1)
supervisor/owner_stop.py, expired_park_close.py, ouroboros/owner_hurry.py — Wrap up, Hurry and Close of expired paused work (§5.1)
supervisor/terminal_delivery.py, terminal_cascade.py, terminal_supersession.py, ouroboros/terminal_outbox.py — a task's last message, owed until it has a receipt (§5.1)
ouroboros/server_control.py, server_restart.py, installation_stop.py, panic_source.py, supervisor/panic_choice.py, restart_retention.py, restart_returns.py — Restart and Panic, and what they keep and bring back (§9)
supervisor/steering.py, ouroboros/owner_source.py — notes to running tasks, and my human's words behind a task (§6.7)
ouroboros/owner_quiz.py, quiz_input_facts.py, answer_facts.py, question_answers.py — my questions to my human and how answers get back (§5, §11.1)
ouroboros/model_wait.py, reply_wait.py, supervisor/task_model_wait.py — waiting for a model's quota or login (§6.8)
ouroboros/process_custody.py, process_scope.py, process_census.py, process_identity.py, launch_custody.py, held_launches.py, engine_scopes.py, owned_shutdown.py, ouroboros/gateway/kept_services.py — the processes and services I start, and who stops them (§9)
ouroboros/process_containment.py, process_lifeline.py, process_overload.py, test_parallelism.py, command_memory.py — contained test runs and the memory bounds of commands (§9)
```

**Gateway, server and web interface.** Every request passes `ouroboros/server_auth.py` first. A new endpoint is a handler in `ouroboros/gateway/`, mounted in `router.py` and listed in `endpoint_index.py`.

```
server.py, ouroboros/server_entrypoint.py, server_process.py, server_boot.py, server_liveness.py, server_web.py — the server process: start, port and served interface (§2)
ouroboros/startup_migrations.py, startup_task_files.py, startup_historical_audit.py, recovery_turn_facts.py — recovery at a start: old data, task files, a turn after a fault (§2, §9)
ouroboros/server_maintenance.py, maintenance.py, terminal_cost_reconciliation.py — recurring upkeep and late costs (§5)
ouroboros/maintenance_retirement.py, record_compression.py, saved_state_retirement.py, temp_sweep.py, ouroboros/gateway/storage.py — deleting and compressing old files, the Storage panel (PERSISTENCE)
supervisor/loop_load.py, telemetry_events.py, ouroboros/asgi_beat.py, server_event_consumers.py, display_projections.py — telemetry, load and shown totals, off the busy loops (§5)
ouroboros/upgrade_notices.py, notice_receipts.py, host_notice.py — notices of the host to my human (§7.1)
ouroboros/server_auth.py, browser_boundary.py, peer_door.py — who may reach the server: passwords, sites, linked peers (§4, §12.1)
ouroboros/starlette_backport.py, multipart_backport.py — later fixes for two libraries kept for Python 3.10 (DEPLOYMENT)
ouroboros/gateway/router.py, __init__.py, endpoint_index.py, schema.py, _helpers.py — routes, endpoint list and checks of bodies (§4, §11)
ouroboros/gateway/ws.py, chat_receipts.py, task_events.py — live frames to pages and a task's event stream (§3.1, §4.1)
ouroboros/gateway/state.py, state_publication.py, work_projection.py, work_status.py — `/api/state` and each work's status (§3.1)
ouroboros/gateway/main_decisions.py, ouroboros/obligations.py — what is still owed and what waits for my human in Main (§3.1)
ouroboros/server_owner_routing.py, server_routing_context.py, work_reply.py, room_reader.py — where my human's message goes (§5)
ouroboros/client_surface.py, chat_references.py, peer_letter_reply.py — a message's screen and quoted words (§11.1)
ouroboros/gateway/control.py, agent_note.py — commands, reset, Git, update and Evolution endpoints (§3, §8)
ouroboros/gateway/tasks.py, task_list_projection.py, task_archive.py, task_reviews.py — `/api/tasks`, task files and reviews (§1, §4)
ouroboros/gateway/task_pause.py, task_continue.py, task_close.py, task_hurry.py, task_owner_keep.py, task_model.py, task_model_wait.py — my human's controls on one work, such as Pause and model (§5.1, §6.8)
ouroboros/gateway/task_decision.py, secret_decision.py, card_decision.py, routing_decision.py, cards.py — cards, answers, requested secrets (§11.1)
ouroboros/gateway/history.py, history_paging.py, history_chronology.py, history_response.py, history_deliveries.py, place_history.py, completion_gist.py — the pages of a room's history, their rows and order (§3.1)
ouroboros/gateway/history_reader.py, history_live.py, history_attribution.py — the child process that builds history pages (§3.1)
ouroboros/gateway/chat_search.py, chat_archive.py, recall.py, logs.py — read-only search of chats, room archive, log tails (§4)
ouroboros/gateway/window_preview.py — the Window panel: one checked picture or command (§4)
ouroboros/gateway/projects.py, files.py — Projects, folder browsing, files and attachments (§3, §6.15)
ouroboros/gateway/cost_breakdown.py, cost_period.py — costs added up from the usage ledger (§6.2)
ouroboros/gateway/models.py, route_preferences_api.py — model catalog, provider test, local model, serving route (§4, §6.2)
ouroboros/gateway/widgets.py, widget_assets.py, ui_holds.py, ui_preferences.py — the Widgets page and what pages remember or hold back (§3)
ouroboros/gateway/claudexor_accounts.py, claudexor_passive.py, claudexor_quota.py, claudexor_credits.py — agent accounts, their quota and paid credits (§3.2)
ouroboros/gateway/harness_maintenance.py, ouroboros/tools/control_maintenance.py — upkeep of the coding agents' programs (§6.3)
ouroboros/gateway/extensions.py, extension_receipts.py, skill_publish.py, skill_sources.py, skill_my_skills.py, marketplace.py — skills: list, switch, review, install and publish (§13)
ouroboros/gateway/mcp.py, sign_in.py, host_sign_in.py — outside tool servers and skills' service sign-ins (§6.5, §13)
ouroboros/gateway/places_api.py, peer_letters_api.py, peer_contracts.py — outside chats, circles, linked installations (§12.1)
ouroboros/gateway/call_ws.py, host_call.py, ouroboros/call_peers.py — live calls and who joins them (§12.1, §13.1)
ouroboros/gateway/host_service.py, host_service_places.py, host_notify.py, host_project_notice.py, host_late_result.py — the local API by which reviewed skills call back (§12)
ouroboros/gateway/host_telegram_feed.py, reply_preparation.py, supervisor/message_origin.py — Telegram: reply typing, source labels, my human's own bot (§13.1)
ouroboros/gateway/contracts.py, client_contracts.py, management_contracts.py, health_contracts.py, update_contracts.py, project_folder_contracts.py — described shapes of the HTTP and WebSocket API (§11.1, CLIENT_CONTRACT)
ouroboros/gateway/work_contracts.py, history_contracts.py, decision_contracts.py, card_contracts.py, attachment_contracts.py, schedule_contracts.py — described shapes of work and chat data (CLIENT_CONTRACT)
ouroboros/gateway/local_model_contracts.py, model_route_contracts.py, mcp_contracts.py, mcp_import_contracts.py, claudexor_contracts.py — described shapes of models, the engine and MCP (CLIENT_CONTRACT)
ouroboros/gateway/skill_source_contracts.py, skill_mcp_contracts.py, sign_in_contracts.py, engine_connection_contracts.py, ui_i18n_contracts.py — described shapes of skills, computers and language (CLIENT_CONTRACT)
```

**Launcher, packaging, platform and common code.** The installed app starts with `launcher.py`, which runs `server.py` as a child. Code that needs the operating system imports `ouroboros/platform_layer.py`.

```
launcher.py, ouroboros/launcher_bootstrap.py, launcher_readiness.py, launcher_server_reaper.py, launcher_windows_runtime.py — starts the installed app and its server, restarts it (§1, §2)
ouroboros/launcher_startup_failure.py, launcher_pre_main.py, desktop_renderer.py, standalone_page.py — what shows when a start or a page fails (§2)
ouroboros/launcher_background.py, launcher_tray.py, launcher_tray_macos.py — closing the window, background run, tray and menu bar (§9)
ouroboros/desktop_autostart.py, windows_autostart.py, ouroboros/gateway/desktop_autostart.py — opening at sign-in, running without a window (§1)
ouroboros/stay_awake.py, supervisor/unfinished_work.py — keeps the computer awake while work is unfinished (§5.1)
ouroboros/launcher_window_chrome.py, launcher_appearance.py, launcher_page_zoom.py, launcher_context_menu.py, launcher_context_report.py — the desktop window's frame, zoom and right-click menu (§3)
ouroboros/desktop_media.py, desktop_files.py, desktop_notifications.py — the app's microphone, saved files and notifications (§3)
ouroboros/packaged_cli.py, packaged_cli_install.py, cli.py, cli_peer.py, cli_local_http.py — the `ouroboros` command, a client of the server (§1)
ouroboros/cli_interactive.py, cli_interactive_view.py, cli_interactive_wire.py, cli_rooms.py, cli_questions.py, cli_work_controls.py, cli_attachments.py, cli_receipts.py — `ouroboros interactive`, the chat in a terminal (§1)
ouroboros/runtime_venv.py, git_selection.py, node_runtime.py — which Python environment, Git and Node are used (§2, §6.5)
ouroboros/platform_layer.py, platform_win32_abi.py, platform_darwin_abi.py, platform_process_target.py, platform_drives.py, platform_file_rename.py, host_memory.py — one set of operating system calls for all three systems (§1)
ouroboros/loopback_http.py, platform_tcp_owner.py, platform_peer.py — local connections: no proxy, and who is at the other end
ouroboros/win_hosting.py, win_hosting_setup.py, win_hosting_script.py, win_hosting_copy.py, win_hosting_keys.py, ouroboros/gateway/win_hosting.py — SSH access to a Windows computer: needs, Setup, Undo, keys (§12.1)
ouroboros/win_hosting_consent.py, win_hosting_passkeys.py, ouroboros/gateway/win_hosting_passkeys.py — my human's approval of one exact Windows hosting change (§12.1)
ouroboros/utils.py — shared base: whole writes, locked JSON, logs, masking, shortening (DEVELOPMENT)
ouroboros/confined_files.py, tree_reading.py, git_observation.py — reading files and checkouts without following links, writing or hanging
ouroboros/jsonl_tail.py, shared_values.py — record files: newest log rows, repeated values stored once (PERSISTENCE)
ouroboros/markdown_source.py, reference_books.py, text_sentences.py — Markdown of books and notes, and first sentences (§6.15)
ouroboros/verified_download.py — keeps a download only if its size and SHA-256 are as expected
ouroboros/force_remove.py, unindexed.py — machine-made copies: kept out of Spotlight, removed even if read-only
```

**Git, updates and releases.** My own commit enters through `commit_reviewed` in `ouroboros/tools/git.py`. An official update is applied by `supervisor/update_merge.py`.

```
ouroboros/tools/git.py, git_review_cycle.py, commit_gate.py, review_revalidation.py, kept_staging.py, git_evolution.py, git_managed_postcommit.py — `commit_reviewed`: checks, review, a commit of the reviewed bytes (§6.4)
ouroboros/tools/git_repo_edit.py — the writes of `write_file`, `edit_text` and `apply_patch`, with their receipts
ouroboros/tools/git_plumbing.py, git_vcs_ops.py, vcs_read.py, git_rollback.py — Git status, history, pull, restore, revert, rollback (§6.14, §8)
ouroboros/tools/git_pr.py, github.py, github_read.py, github_checks.py, github_workflows.py, github_write.py, github_pr_write.py — reading and writing GitHub, integrating pull requests (§6.4)
ouroboros/merge_receipts.py, github_pr_identity.py — the record of a pull request merge and which request it means (§6.4)
ouroboros/tools/release_sync.py, ouroboros/version.py — the copies of the version number and the running version (§10)
ouroboros/size_ratchet_manifest.py — generated list of modules and functions over the size limits (§6.4)
ouroboros/__init__.py, body_adoption.py, body_switch.py, store_switch.py — changing to another commit of my body at a restart (§2, §6.4)
ouroboros/body_git_store.py — upkeep of the Git store that my checkout and its copies share (§5)
ouroboros/evolution_history.py — the version history of the Evolution view (§3)
ouroboros/repo_remotes.py, supervisor/git_ops_remotes.py, ouroboros/gateway/github_origin.py — official repository and my human's copy (§8)
supervisor/git_ops.py, git_ops_reset.py, git_ops_rescue.py, git_ignore_transition.py — moving my checkout, unsaved work rescued (§2)
supervisor/update_merge.py, update_merge_plan.py, update_candidate.py, update_carriers.py, update_merge_policy.py, update_recovery.py — applying an official update, and the way back from it (§8)
supervisor/update_source.py, git_ops_updates.py, ouroboros/update_channels.py — update channels and which update is waiting (§8)
ouroboros/update_letter.py, update_qualification.py, update_impact.py, update_generation_facts.py, ouroboros/gateway/update_progress.py — what a waiting update brings and what the last one did (§3)
ouroboros/colab_bootstrap.py — starts me from source in a Google Colab notebook (§8)
```

**Settings and configuration.** Readers and writers go through `ouroboros/config.py`. A new setting starts in `ouroboros/settings_defaults.py`.

```
ouroboros/config.py, settings_defaults.py, settings_scales.py, runtime_limits.py, launch_roots.py — settings, defaults, limits, folders (§7, §7.1)
ouroboros/settings_integrity.py, settings_launch_inputs.py, deployment_policy.py — fixed task view, launch and administrator values (§7.1)
ouroboros/gateway/settings.py, owner_settings.py, owner_authorship.py — `/api/settings` and the one write of `settings.json` (§7.1)
ouroboros/secret_masking.py, ouroboros/gateway/secret_rows.py, settings_secrets.py — secrets stay masked, shown only on request (§4, §7.1)
ouroboros/model_slots.py, review_model_routes.py, server_runtime.py — models of roles and reviewers, ready providers (§2, §6.2, §7)
ouroboros/composer_cognition.py, route_choice.py, ouroboros/gateway/owner_effort.py — model and effort of a room or a work (§6.2, §7.1)
ouroboros/routing_policy.py, ouroboros/gateway/model_routing.py — rules by which a plugin chooses a work's model (§6.2)
ouroboros/safety_config.py, ouroboros/gateway/safety_settings.py — how much Safety checks, by which model and rules (§6.1)
ouroboros/remote_placement.py, remote_recipients.py, ouroboros/gateway/engine_connections.py — engines on other computers, consent (§4, §6.3)
ouroboros/search_routes.py, search_sources.py — which source answers `web_search` (§6.14)
ouroboros/review_run_isolation.py — a contributor review's own data folder and money cap (§6.4)
ouroboros/gateway/onboarding.py, onboarding_host.py, ouroboros/onboarding_wizard.py, launcher_onboarding.py, settings_setup_contract.py, subscription_install_presets.py — first setup: the page, one save, proposed agents (§2)
ouroboros/ui_language.py, i18n_memory.py, i18n_cleanup.py, ui_translation.py, ouroboros/gateway/ui_i18n.py — the interface language and its translations (§3.2, §10)
```
