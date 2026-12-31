# 1.3 Module Directory: Work

Files of my tools, review, delegation, skills and Projects.

Related files share one row, where a name without a folder takes the last one shown before it (`ouroboros/` is left out), and `query_code` with `module_map` gives the first words of each file.

**Tools: files, code, commands, media and outside services.** Each tool file offers its tools through `get_tools()`, collected by `ouroboros/tools/registry_core.py`. Start in `ouroboros/tools/core.py` for files, `query_code.py` for questions about code, `shell.py` for commands, `ouroboros/mcp_client.py` for outside tools.

```
tools/core.py, core_file_tools.py, core_secret_paths.py, edit_ops.py — read, write and edit files; where a tool may write (§6.1)
tools/query_code.py, ouroboros/code_search_rg.py, code_intelligence.py, code_navigation.py, code_occurrences.py, code_import_candidates.py — code search and questions about source code (code-navigation)
code_intelligence_architecture.py, code_intelligence_module_map.py, code_shape_facts.py, ouroboros/tools/health.py — module owners, shape and size of code (§6.4)
tools/shell.py, shell_process.py, ouroboros/process_interpreters.py, ouroboros/tools/shell_outputs.py, shell_effects.py, shell_audit.py — run commands, keep outputs, notice changes (§9)
tools/services.py, service_stop.py, kept_service_outputs.py — background services and what they leave behind (§9)
tools/verify.py — run a declared check and record its receipt (§6.7)
artifacts.py, artifact_directories.py, artifact_storage.py, previous_versions.py — stored results of tasks and earlier versions of files (§6.1, §6.14)
tools/query_data.py, ouroboros/query_data_sql.py, ouroboros/tools/recent_tasks.py — read runtime records and recent tasks (§6.14)
tools/owner_delivery.py, core_artifacts.py, ouroboros/link_actions.py, chat_uploads.py, ouroboros/tools/secret_hitl.py — files, links, questions and keys in chat (§4, §11.1)
tools/cards.py, ouroboros/card_store.py — living cards in a message and on Widgets (§4)
tools/core_task_mail.py, control_relay.py — send a message or a note to another work (§6.7)
tools/control_ui_translation.py — find and pin my human's wording of interface texts (§3.2)
tools/control_update_description.py — save my text about an official update (§3)
tools/search.py — `web_search` over the allowed sources (§6.14)
tools/browser.py, browser_session.py, browser_download.py, ouroboros/browser_policy.py, chromium_runtime.py, browser_output.py, mcp_browser_guard.py — browsing and what a browser may request (§6.5)
mcp_client.py, mcp_discovery.py, mcp_catalog.py, mcp_schema.py, mcp_task_session.py, mcp_result_images.py — list and call the tools of MCP servers (§6.5)
mcp_headers.py, mcp_import.py, mcp_oauth.py, oauth_engine.py, ouroboros/tools/mcp_sign_in.py — set up MCP servers and sign in to them (§13)
service_sign_in.py, service_sign_in_declaration.py, sign_in_offers.py — my human's sign-ins to services of skills (§13)
watch_reader.py — repeat one read for a watching schedule (§5)
window_preview.py, preview_ticket.py — pictures and commands of the Window panel, and who may see them
tools/imagegen.py, video_tools.py, ouroboros/video_routes.py — make, edit and recover images and videos (IMAGE_GENERATION, VIDEO_GENERATION)
tools/vision.py, vision_process.py, vision_media.py, vision_media_recipient.py — route images and originals to models (§6.14)
tools/view_media.py, video_window.py, media.py, ouroboros/archive_reader.py — view and cut media, read PDFs and archives (§6.14)
```

**Review of changes, results and plans; tests before a commit.** The ways in are `ouroboros/tools/review_change.py`, `plan_review.py` and the commit tools, which first run tests through `ouroboros/preflight_runner.py`. `reduce_verdict` in `ouroboros/review_ledger.py` says what counts as PASS.

```
tools/review_change.py, review_change_binding.py, review_change_custody.py, review_collection.py — review without a commit, read again later (§6.4)
tools/parallel_review.py, review.py, review_multi_model.py, review_admission.py, review_response.py, review_helpers.py — one round: money, reviewers, findings (§6.10)
ouroboros/tools/review_subject.py — freeze the exact change that reviewers are shown (§6.4 "Subject operation")
tools/review_checkout.py, ouroboros/review_copy_write.py, review_checking.py, review_checking_prune.py, review_checking_skill.py — review copies (§6.10)
tools/review_checklist.py, governance_context.py, book_matches.py, ouroboros/review_body_fact.py — which checklist and rule books a review gets (§6.10)
tools/review_prompt_text.py, review_brief_coupling.py, scope_required_sources.py, scope_review_contract.py, scope_window.py, review_synthesis.py — the two-part brief of a reviewer that reads files (§6.10)
tools/review_context_atlas.py, review_file_pack.py, review_binary_context.py, ouroboros/review_words.py, review_source_closure.py, review_frames.py — the map, files and pictures given to reviewers (§6.10)
review_evidence.py, review_evidence_sections.py, review_history.py, review_history_brief.py — the evidence and earlier rounds shown to reviewers (§6.4)
tools/preflight_review.py, ouroboros/review_status_projection.py — one reviewer's early look, and what `review_status` shows (§6.4)
reviewer_slot_config.py, reviewer_window.py, review_pool_migration.py, review_pool_receipts.py — the pool of reviewers and their context windows (§7)
review_cycles.py, review_price.py, review_overrides.py — count paid rounds, their price and going on without a PASS (§10 invariant 17)
review_substrate.py, review_execution.py, review_native_episode.py, review_native_images.py, review_dispatch.py — reach reviewers by API or delegated run (§6.10)
review_session_preparation.py, review_session_custody.py, review_session_reads.py, review_session_usage.py, review_thread_continuity.py, review_slot_cancel.py, review_continuation.py — reviewers that work through the engine: start, cost, stop (§6.10)
review_custody.py, review_operation.py, review_owner_custody.py, review_wave.py, review_live_join.py, review_waiting.py, review_pause.py — a paid review: waiting, leaving, rejoining, settling (§6.10)
triad_review.py, review_verdict_extraction.py, review_seat_outcome.py, review_verdict.py, review_doctrine.py — from a reviewer's answer to a verdict (§6.10)
review_ledger.py, review_records.py, review_state.py, review_state_model.py, review_state_records.py, review_state_custody.py — the saved records of review rounds and attempts (§6.10)
review_projection.py, review_execution_projection.py — short views of a review for results and pages
tools/review_result.py, ouroboros/result_material.py, result_excerpts.py — does what a task produced do what was asked (§6.7)
task_continuation.py — save why a review stopped a work, for a later one
tools/plan_review.py, plan_ask.py, plan_packet.py, plan_review_runtime.py, plan_delivery.py — `plan_task`: ask reviewers about a plan (§6.5)
tools/plan_body_pack.py, plan_evidence.py, plan_dialogue.py, ouroboros/dialogue_evidence.py — what the reviewers of a plan are given to read (§6.5)
plan_record.py, plan_intention_ledger.py, ouroboros/tools/plan_spec.py, plan_review_artifacts.py, plan_author_history.py, plan_review_references.py — saved plans and answers, old and new (§6.5)
deep_self_review.py — `/review` of my whole self by one reviewer (§6.5)
commit_admission.py, preflight_runner.py, preflight_lanes.py, preflight_whose.py, preflight_case_facts.py, preflight_diagnosis.py — tests before a commit, and whose a red one is (§6.4)
preflight_inventory.py, preflight_node.py, preflight_packages.py, preflight_probe.py, preflight_qualification.py, preflight_receipts.py — web tests, packages and proof of what a gate ran (§6.4)
test_selection.py, test_environment.py, test_bytecode.py, test_evidence.py, safe_test_supervisor.py, test_scratch_custody.py — choose tests, run them isolated and time-limited (§9)
review.py — size limits of my code and the summary of a change (§6.4)
```

**Delegation: helpers, delegated runs and the engine Claudexor.** A helper starts in `ouroboros/tools/control_scheduling.py`, a delegated run in `delegate.py`, which reaches the engine through `ouroboros/gateways/claudexor.py`; `ouroboros/delegate_custody.py` says who owns it.

```
tools/control_scheduling.py, control_subagent_spec.py, control_delegation.py, ouroboros/configured_subagents.py, subagent_runtime.py, subagents.py, supervisor_route.py — start a helper: catalog row, model, rights
tools/control_route_options.py — OpenRouter serving options of a route (§6.2)
persistent_reasoning.py — run a delegated task in Persistent reasoning mode
subagent_route_health.py, subagent_dispatch_notes.py, claudexor_observations.py, subscription_census.py, route_inspection.py, route_window.py, engine_facts.py, subagent_inspection.py — routes, quotas and input room (PASSIVE_QUOTA_READ, §6.12)
tools/control_task_results.py, task_result_views.py, join_ledger.py, ouroboros/child_result_handoff.py — wait for, read and settle helpers' results (§6.3)
tools/task_tree.py, ouroboros/task_tree_ledger.py, depth_evidence.py — a task tree's shared notes, depth and limits
tools/delegate.py, ouroboros/delegate_shared.py, subagent_bootstrap.py, subagent_work_order.py, delegate_start_instructions.py, delegated_owner_projection.py — the delegate tools, a run's first start and its work order (§6.9)
delegate_documents.py, delegate_readonly_inputs.py, delegate_git_range.py, delegate_source_coverage.py — attachments and input files given to a run (DELEGATED_ADMISSION)
delegate_continuation.py, delegate_plan.py — continue a finished run or turn its plan into work
delegate_start_claims.py, delegate_engine_claims.py, delegate_invocation.py, delegate_bootstrap_identity.py — save a delegated start before it is sent
delegate_pending.py, delegate_unsent_start.py, delegate_accepted.py, delegate_resume.py — starts whose reply was lost or that never left (§6.9)
delegate_registration_policy.py, delegate_workspace_hold.py, historical_retirement.py, review_thread_retention.py — keep or release folders and threads in the engine (§6.14)
delegate_custody.py, delegate_custody_current.py, delegate_custody_reconcile.py, delegate_custody_usage.py, delegate_state_sweep.py, delegate_terminal.py — who owns a run, its recorded steps and its end (§6.9)
delegate_collection.py, delegate_capture_attempt.py, delegate_capture_job.py, delegate_named_evidence.py, delegate_output.py, delegate_result_taken.py — save a finished run's answer, changes and evidence (PERSISTENCE)
delegate_evidence.py, delegate_containment.py, ouroboros/tools/delegate_terminal_evidence.py — what a run provably did, within what access (§6.3)
delegate_directory.py, delegate_folder_delivery.py, delegate_folder_results.py — runs on a plain folder: the copy, its files and their delivery
delegate_interactions.py, delegate_message_store.py, delegate_reply.py — answer a run's questions and send it messages
delegate_activity.py, delegate_feed.py, delegate_progress.py — show what a run says and does while it works
delegate_supervision.py, delegate_supervision_state.py, delegate_cut_mail.py, delegate_hold.py, nanny_pacing.py — a helper supervising its run: sleep, wake, pace (§6.9)
delegate_recovery.py, delegate_recovery_holders.py, delegate_restart_records.py — take over runs after a crash or a restart (PERSISTENCE)
tools/delegate_integration.py, subagent_integration.py, subagent_integration_delegated.py, delegate_payload_patch.py, patch_verdict.py — what a run may change; apply or reject its patch (§6.3)
subagent_worktrees.py, ready_copy.py, worktree_removal.py, workspace_copies.py, workspace_residual.py, private_copy_read.py, copy_environments.py, body_candidate.py, genesis_project.py — private Git copies and new projects for tasks (§6.4)
owner_keep.py, ouroboros/tools/task_retention.py — my human's Keep on a task's files (PERSISTENCE)
owner_stop_receipt.py — record what Wrap up saved of a work (§5.1)
subagent_messages.py, helper_receipt.py, subagent_history.py, subagent_metrics.py, subagent_metric_events.py — receipts and measurements of helpers
swarm_rollup.py, swarm_receipt.py, swarm_receipt_sources.py, swarm_wait_facts.py — counts, waits, time and cost of a task tree
claudexor_daemon.py, claudexor_startup_failure.py, claudexor_restart.py, claudexor_exit_facts.py, claudexor_ca.py — the own engine's process: start, stop, failures (§9)
engine_pin_policy.py, claudexor_runtime.py, claudexor_served_runtime.py, claudexor_runtime_retention.py, claudexor_node_seed.py — install the pinned engine, retire old ones (§9)
claudexor_model_source.py, claudexor_credits.py, claudexor_credit_dispatch.py — Claude Code as a model source; paid credits (§6.2)
gateways/claudexor.py, claudexor_metadata.py, claudexor_observation.py, claudexor_run_events.py, claudexor_start_claims.py, claudexor_threads.py, claudexor_uploads.py, claudexor_images.py — the HTTP transport to the engine (§6.9)
gateways/claudexor_identity.py, claudexor_live_runs.py, claudexor_route_health.py, claudexor_routing.py, ouroboros/effort_evidence.py — engine reports on runs, accounts and routes
gateways/claudexor_maintenance.py, ouroboros/harness_maintenance.py, harness_program_facts.py — install and update the engine's programs (§6.3)
gateways/__init__.py — package of transports to outside services
remote_engines.py, remote_ssh.py, remote_identity.py, remote_session_policy.py, remote_deadline.py, remote_deadline_protocol.py, remote_stops.py — engines on other computers: links, limits, stops (§9)
remote_workspace.py, remote_directory.py, remote_collector.py, remote_returns.py, remote_fact_mirror.py, remote_retirement.py — files of a remote run, there and back (§6.9)
tools/peer_delegate.py, ouroboros/gateways/peer.py — letters to my human's linked Ouroboros (§12.1)
```

**Skills and extensions.** I come in through `ouroboros/tools/skill_exec.py` and `skill_source_tools.py`, my human through the Skills page. `ouroboros/skill_loader.py` finds skills, `skill_review_status.py` says which files may run, `extension_loader.py` loads extensions.

```
tools/skill_exec.py, skill_owner_actions.py, ouroboros/skill_lifecycle_actions.py, skill_lifecycle_queue.py, skill_grant_follow.py — run, switch, grant and delete skills (§13)
skill_loader.py, skill_discovery_reuse.py, skill_identity.py, skill_catalogue.py — find installed skills, hash and list them (§13)
skill_readiness.py, skill_conflicts.py, skill_peer_inventory.py, extension_liveness.py — whether a skill can run now and what blocks it (§13)
skill_dependencies.py, ouroboros/marketplace/install_specs.py, isolated_deps.py, ouroboros/extension_isolated_deps.py — a skill's own packages: install and import (§13)
skill_payload_binding.py, skill_repair_admission.py, skill_candidate.py, skill_candidate_activation.py — edit, repair or replace an installed skill (§13)
skill_context_snapshot.py, skill_schedule_suggestions.py, skill_mcp.py, secret_requests.py — a skill's context facts, schedules, MCP servers and keys (§6.5)
tools/skill_preflight.py, ouroboros/skill_review.py, ouroboros/tools/review_skill.py, ouroboros/skill_review_packs.py, skill_review_runner.py, skill_review_output.py, skill_review_history.py — review a skill: preflight, reviewers, job and report (§13)
skill_review_status.py, skill_acceptance.py, skill_owner_attestation.py — may the files run: verdict, trust or my human's Skip (§13)
tools/skill_source_tools.py, ouroboros/skill_sources.py, skill_source_catalog.py, skill_source_git.py, skill_source_search.py — sources of skills: catalogs and search (§13)
skill_source_install.py, skill_install_record.py, skill_uninstall_state.py, skill_builtin.py, skill_starter.py, onboarding_connections.py — install, update, uninstall, first setup (§13, §12.1)
marketplace/__init__.py, clawhub.py, fetcher.py, adapter.py, install.py, provenance.py — skills from ClawHub and the safe unpacking all installers use (§13)
tools/skill_publish.py, ouroboros/skill_publish_eligibility.py, skill_publish_destination.py, skill_publish_snapshot.py, skill_publish_result.py — publish a skill, from the first check to the receipt (§6.5)
skill_publish_scanner.py, betterleaks_runtime.py, skill_publish_github.py, skill_publish_client.py — key scan and GitHub writes of a publication (§6.5)
extension_loader.py, extension_plugin_api.py, extension_registry_state.py, extension_import_staging.py, extension_surface_names.py, skill_token.py — load extensions and give them their way to the host (§13)
extension_process_runner.py, extension_child_catalog.py, extension_route_stream.py — extensions that run in a child process (§13, §3)
extension_reconcile_queue.py, extension_companion.py, extension_health.py, event_bus.py — companion processes, events and health (§12)
extension_contributions.py, ouroboros/gateway/contributions.py, ouroboros/extension_ui_validation.py, extension_widget_assets.py, icon_geometry.py — the buttons, widgets and icons skills add to the interface (§3)
extension_routing.py — a skill's model router and bound model (§13)
extension_late_result.py — return a message tool's late answer to its room (§12)
deployment_extensions.py — an administrator's required and trusted extensions (DEPLOYMENT)
```

**Projects, chats, task records and work folders.** `ouroboros/projects_registry.py` is the way in for Projects. Task facts lie in `state/current.sqlite` (`ouroboros/store.py`, written by `task_results.py`), chats in `state/dialog.sqlite` (`dialogue_store.py`).

```
projects_registry.py, project_registry_recovery.py, project_registry_layout.py, project_closure.py, project_pages.py, project_routing_reads.py — Projects, pages and routing hints (§6.15)
project_admission.py, project_lease.py, project_placement.py, project_naming.py — starts, writer order, moves and names (§6.15)
project_folder.py, project_sources.py, project_volume.py — attach, clone or change a working folder (§3.1)
project_folders.py — find rooms by folder (§6.15)
project_handoff.py, project_dialogue.py, project_completion_facts.py, terminal_projection.py — what Main and a Project show of each other's work (§3.1)
tools/project_journal.py, project_journal_reader.py — a Project's journal, workpad and focus (§6.15)
dialogue_store.py, dialogue_retry.py, dialogue_read_budget.py, dialogue_positions.py, dialogue_import.py, dialogue_history_evidence.py, dialogue_unpack.py — the chat store: writing, reading, older formats (PERSISTENCE)
dialogue_word_index.py, dialogue_conversation_index.py, room_membership.py, room_appearances.py, room_messages.py, room_archive.py — which rooms show a row; chat indexes (§3.1)
chat_annotations.py, routing_wait.py, promotion_intent.py — receipts of where messages and new works went (§6.7)
owner_words.py, owner_citation.py, unanswered_owner_mail.py — my human's words: carried on, proved, or left unanswered (§10 invariant 26)
work_sources.py — what of a work a model router may read (§13)
store.py, store_access.py, store_connections.py, store_capture.py, store_journal.py, store_checkpoint.py, store_timing.py — SQLite connections, journals and locks (USAGE_STORE)
store_import.py, store_empty.py, store_hot_facts.py, store_task_cards.py, maintenance_jobs.py — current store (PERSISTENCE)
store_bindings.py, store_binding_rows.py, binding_keys.py, store_binding_index.py — Project placement and opening lookup (§6.15, PERSISTENCE)
install_identity.py — name the installation; who may change stored folders (PERSISTENCE)
task_results.py, task_store.py, task_reads.py, task_result_schema.py, task_status.py — task records and a task's real status (§6.1)
outcome_ending.py, tool_error_words.py, terminal_time.py, pause_notices.py — how and when a work ended or paused, in plain words (§3.1, §5.1)
headless.py, headless_status.py, history_retention.py, coop_checkpoint.py — a task's own data folder and the publishing of its changes (§6.7)
task_custody.py, drive_pruning.py, drive_pass.py, drive_use.py, retention.py, payload_release_state.py — remove old task folders and files safely (§6.14)
workspace_admission.py, workspace_preflight.py, workspace_executor.py, workspace_executor_paths.py, docker_process_observer.py — a task's work folder and its commands (§1, §9)
workspace_patch_capture.py, workspace_patch_rules.py, workspace_file_outputs.py, workspace_capture_result.py, ouroboros/tools/patch_staging.py — capture what a task changed as patch and files, apply it (§6.7)
session_scratch.py, session_scratch_allocation.py, session_scratch_removal.py — scratch folders of delegated sessions (PERSISTENCE)
deliverables_paths.py — the path of the configured Deliverables folder
execution_domain.py, work_domain.py, work_domain_commands.py, work_skill_payloads.py — managed deployments: work in its own container (DEPLOYMENT "Execution domain")
```
