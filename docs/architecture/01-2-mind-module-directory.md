# 1.2 Module Directory: Mind

Files of my loop, models, context, memory, safety and outside chats.

In a row the first name carries its folder and the names after it stand in the same folder; related files share a row, and `query_code` with `module_map` gives the first words of each file.

**Agent core and main loop.** A task enters through `ouroboros/agent.py`; `ouroboros/loop.py` repeats the rounds, and `ouroboros/loop_delivery.py` takes the reply without tool calls. A change of a round usually starts in `loop.py`.

```
ouroboros/agent.py, agent_task_pipeline.py, agent_startup_checks.py, task_carrier.py — a task from a worker to its end (§6.1 "Task lifecycle")
ouroboros/loop.py, loop_messages.py, transcript_prefix.py — the rounds of a work and the transcript they build (§6.1)
ouroboros/loop_round_limits.py, loop_budget.py, task_pacing.py, loop_nudges.py, deadline_utils.py — round, time and money limits, and notices (§6.2 "Budget tracking")
ouroboros/loop_model_call.py, loop_llm_call.py, loop_transport.py, loop_output_exhaustion.py — a round's model call: retries, outages, cut replies (§6.12)
ouroboros/loop_routes.py, route_rules.py, primary_route_observation.py, owner_model.py, lead_fact.py, agent_dispatch.py — which model and effort a work runs on (§6.2)
ouroboros/loop_tool_execution.py, tool_result_delivery.py, tool_call_log.py, late_tool_results.py, tool_custody.py, tool_result_record.py, ouroboros/tools/process_facts.py — running tool calls and keeping their results (§6.1 "Tool capability and execution")
ouroboros/loop_delivery.py, delivery_facts.py, delivery_seal.py, loop_forced_finalization.py, loop_completion_schema.py, task_finalization.py — which text is the final answer (§6.1)
ouroboros/mermaid_repair.py, mermaid_check.py — correcting diagrams the chat cannot draw (§6.2 "Roles, accounts and context")
ouroboros/outcomes.py, _outcome_tool_errors.py, _outcome_receipts.py, outcome_receipt_store.py — judging how a task ended, by its receipts (§6.1)
ouroboros/mutation_attribution.py — which files changed while a root ran (§6.4 "Git and commit review")
ouroboros/post_task_synthesis.py, post_task_checkpoint.py, synthesis_cost_text.py — a root's late work after its answer (§6.5 "Post-task work")
ouroboros/owner_mailbox.py, owner_relay.py, owner_held_state.py, note_signature.py — my human's words and notes to running work (§10 invariant 26)
ouroboros/main_room_state.py, live_works.py, peer_roster.py, focus.py, task_activity_facts.py, return_facts.py — what a work learns of other works and rooms (§6.7)
ouroboros/owner_pause.py, budget_pause.py, control_actor.py, external_runs.py, work_stop.py, work_stop_view.py, parked_deadline.py — Pause, Stop and Resume of work (§6.8)
ouroboros/working_checkpoint.py, working_checkpoint_encoding.py, owner_wait.py, owner_wait_restart.py — saved state of a running or waiting work (§6.8)
ouroboros/model_sleep.py, native_task_wait.py, model_detach.py, sleep_custody.py, start_lease.py — my own sleep and waits, and waking from them (§6.8)
ouroboros/owner_continue.py, schedule_continuation.py, api_continuation.py, continuation_tools.py, main_context_authority.py — what a successor of earlier work gets (§6.8)
ouroboros/live_conversation.py, live_connections.py, realtime_setup.py, realtime_turn.py, realtime_credentials.py, live_tool_lane.py, live_context_view.py, live_timing.py — a live voice call as one turn of mine (§13.1)
```

**Model client, routes and providers.** A call enters through `LLMClient` in `ouroboros/llm.py`. A new provider starts in the table `PROVIDER_KINDS` of `ouroboros/provider_models.py` and in the file of the request form it speaks.

```
ouroboros/llm.py, llm_routing.py, provider_models.py, route_spec.py — model client, route names, address, key (§7.1 "Which address and which key a call uses")
ouroboros/provider_connections.py, compatible_profiles.py, credential_refusal.py, route_health.py, llm_probe.py — connections, their keys, health and Test (§7.1)
ouroboros/llm_attempt.py, transport_custody.py, llm_stream.py, net_transport.py, model_concurrency.py, llm_observability.py — one physical send and its record (§6.8 "Streams and transport waits")
ouroboros/llm_fallback.py, failure_classification.py, llm_substitution.py — how a failed or refused call is tried again (§6.12 "Who may send a request again")
ouroboros/request_wire_recovery.py, request_wire_contract.py, request_wire_refusal.py, request_wire_prework.py, request_wire_resolution.py, request_wire_receipts.py, request_wire_attempt.py, request_wire_temperature.py — repair of a refused request shape (§10 invariant 13)
ouroboros/llm_openai_compatible.py, llm_messages.py, send_clock.py, reasoning_artifacts.py, zai_chat.py, request_wire_google.py — OpenAI's Chat form and history reshaped per provider (§6.12)
ouroboros/openai_chat_custom.py, openai_chat_dispatch.py, request_wire_custom_validation.py, openai_responses.py, openai_responses_custody.py — direct OpenAI: custom tools and Responses (§6.12)
ouroboros/llm_anthropic.py, anthropic_native_custody.py — Anthropic's own Messages API (§6.12 "One history, a copy for each provider")
ouroboros/llm_gigachat.py — GigaChat through its own library (§7.1)
ouroboros/llm_claudexor.py, claudexor_model_recovery.py — models on a subscription, asked through the engine (§6.2)
ouroboros/llm_helper_window.py, llm_capability_policy.py — how long a reply may be and what a route accepts (§6.12)
ouroboros/openrouter_routing.py, openrouter_serving_fit.py, serving_preferences.py, llm_route_options.py, openrouter_attribution.py — which OpenRouter upstreams serve a call (§6.2)
ouroboros/opencode_go.py, qwencloud.py, kimi_code.py, kimi_payg.py, hopscotch.py — addresses and rules of single providers (§7.1)
ouroboros/pricing.py, llm_pricing.py, pricing_catalog.py, manual_pricing.py, openrouter_cost.py — prices of model calls (§6.2 "Monetary authority and projections")
ouroboros/local_model.py, local_model_launch.py, local_model_autostart.py, local_model_probe.py, local_model_server.py, local_model_checkpoints.py — the built-in llama.cpp server (§3.2, §6.16)
ouroboros/llm_local.py, local_reply_grammar.py, local_request_pages.py, local_role_order.py — requests to local models and their replies (§6.16, §7.1)
ouroboros/llm_ollama.py, llm_ollama_guard.py, llm_ollama_policy.py, llm_ollama_wire.py — Ollama and private servers not yet identified (§7.1)
ouroboros/vision_routing.py, vision_image_limits.py, image_preparation.py — whether and in what form a model gets an image (§6.14)
ouroboros/gateways/image_api.py, video_api.py, search_api.py — image, video and web search requests to providers (§6.14)
ouroboros/realtime_session.py, realtime_item_echo.py — the websocket of a live voice provider (§13.1)
```

**Context: assembly, fit and compaction.** A first request starts in `ouroboros/context.py`, and `ouroboros/context_fit.py` draws it to the window. A change starts in `ouroboros/context_sections.py` for a text, `ouroboros/memory_forms.py` for what yields first, `ouroboros/context_budget.py` for a number.

```
ouroboros/context.py, context_fit.py, context_input_selection.py — a task's first request, drawn to fit (§6.6 "What stands in view at a start")
ouroboros/context_sections.py, context_layout.py, section_floor.py, context_runtime_facts.py, context_health.py, context_first_hour.py — the sections of a request (§6.6)
ouroboros/context_window.py, window_learning.py, server_window.py, capability_evidence.py, response_limits.py, size_refusal.py, density_identity.py, density_probe.py — a route's known window and token counts (§6.6 "How a request is sized")
ouroboros/context_measurement.py, context_anchor.py, context_start_bound.py, context_start_advice.py — the size of a request, and a start too large (§6.6)
ouroboros/context_budget.py, context_mode_compat.py, context_view_facts.py, context_images.py — the Max, Low and Nano modes and their limits (§6.6)
ouroboros/tools/compact_context.py, ouroboros/context_compaction.py, arrival_notes.py — folding my own view with `compact_context` (§6.15)
ouroboros/context_source_view.py, context_renewal.py — how a task goes on after a refusal for size (§6.6 "When a request does not fit")
ouroboros/context_review_menu.py, review_history_view.py, review_resident_rows.py — how my task's reviews are shown to me (§6.10 "Review ledger record")
ouroboros/memory_view.py, memory_view_job.py, memory_view_parts.py, memory_view_rows.py, memory_view_marks.py, reply_source.py, dialogue_provenance.py — my memory in a request (§6.11)
ouroboros/memory_view_conversations.py, memory_view_conversation_forms.py, memory_view_events.py, memory_view_work.py, memory_room_activity.py — other conversations and rooms (§6.11)
ouroboros/memory_view_telling.py, memory_view_account.py, memory_view_legacy.py — tellings, accounts, old memory in my story (§6.11 "Tellings and older records")
ouroboros/memory_forms.py, memory_floor.py, memory_form_facts.py — shorter forms of memory for a tight window (§6.11)
ouroboros/memory_reading.py, memory_coverage.py, memory_waiting.py — what I have read, may cover and still owe (§6.11)
ouroboros/memory_budget.py, nano_budget_reference.py, local_index_form.py, memory_budget_counter.py — exact token counts of a Nano start (§6.12 "How tokens are counted")
```

**Memory, knowledge, consciousness and Evolution.** I reach memory through the tools in `ouroboros/tools/chronicle.py` and `ouroboros/tools/knowledge.py`. Wakes of my own start in `ouroboros/consciousness.py`, an Evolution request in `ouroboros/post_task_evolution.py`.

```
ouroboros/tools/chronicle.py, chronicle_marks.py, chronicle_telling.py, chronicle_coverage.py — tools that write and read my memory (§6.11 "How memory is digested")
ouroboros/chronicle_store.py, chronicle_rules.py, chronicle_quotes.py, chronicle_task_coverage.py, chronicle_lead.py — the chronicle and its record checks (§6.11 "Who may write what")
ouroboros/chronicle_records.py, chronicle_pages.py, chronicle_heads.py — fast reads of the chronicle's index for a view (§6.14 "How my view is built")
ouroboros/chronicle_import.py, memory_nomination_receipts.py — memory from before the chronicle (PERSISTENCE)
ouroboros/memory_inventory.py, memory_sealing.py, memory_members.py, memory_fold_receipt.py — what is folded and what is still open (§6.11)
ouroboros/memory_fallback.py, consolidator.py — the Light model's draft after a root ends (§6.11 "The older kinds, and what the host writes")
ouroboros/late_review_marks.py, mark_anchors.py — marks that keep late reviews and tied notes before a work (§6.5, §6.7)
ouroboros/memory_reader.py — the read of my memory for extensions (CREATING_SKILLS "Reading memory")
ouroboros/chat_chain.py, dialogue_recall.py, own_records.py, dialogue_words.py — reading and searching talk and my writing (§6.15 "Reading the stored conversation")
ouroboros/memory.py, memory_texts.py, memory_publication.py, world_profiler.py, ouroboros/tools/memory_tools.py — identity, scratchpad, world map, source list (§6.15)
ouroboros/tools/knowledge.py, ouroboros/knowledge.py, knowledge_edits.py, knowledge_versions.py, knowledge_rows.py, text_change.py, project_facts.py, delegation_knowledge_index.py — my linked notes, their edits and history (§6.15 "Knowledge notes, identity and the world map")
ouroboros/held_notes.py, held_note_relay.py, held_note_sources.py — notes that claim a work's situation and reach it (§6.15)
ouroboros/consciousness.py, consciousness_controls.py, consciousness_clock.py, consciousness_authority.py, consciousness_allowance.py, own_time_seed.py — when I wake, and what a wake may do (§6.13)
ouroboros/consciousness_wake.py, consciousness_observation_views.py, consciousness_standing.py, consciousness_transitions.py — what a wake is shown (§6.13)
ouroboros/consciousness_hold.py, consciousness_view.py — the state of consciousness in words (DESIGN "Dashboard › Consciousness")
ouroboros/post_task_evolution.py, improvement_backlog.py, supervisor/evolution_lifecycle.py, evolution_cleanup.py, ouroboros/evolution_checkpoints.py, evolution_fingerprint.py — Evolution: what to improve and the campaign (§6.13)
ouroboros/plan_collection_job.py — plan reviewers' answers that came after the task ended (§6.5 "The answers of the council")
```

**Observability, usage accounting and cost.** A paid call goes through `ouroboros/usage_accounting.py` into `state/usage.sqlite`; `ouroboros/observability.py` writes the private record of calls. A new sum starts in `ouroboros/_usage_rows.py`.

```
ouroboros/usage_accounting.py, usage_store.py, usage_ledger.py, usage_admission.py, _usage_wait.py, usage_origin.py — the spending ledger and its limits (§6.2 "Budget tracking")
ouroboros/_usage_response.py, _usage_settlement.py, session_cost_correction.py, credit_admission_evidence.py, video_order_receipts.py, live_usage.py — what a paid attempt cost (§6.2)
ouroboros/_usage_rows.py, _usage_money.py, _usage_open_sets.py, _usage_cache_splits.py, usage_period_reads.py, usage_journal.py — sums and reads of the ledger (USAGE_STORE)
ouroboros/cost_projection.py, event_usage.py, event_token_totals.py — cost and token counts that cards and events show (§6.2, §11.4)
ouroboros/observability.py, redaction.py, model_send_seal.py, physical_attempt_context.py, context_assembly_trace.py — the record of each model request (MODEL_SEND_OBSERVABILITY)
ouroboros/context_attempt_reader.py, context_report_archive.py — viewers of saved model requests (MODEL_SEND_OBSERVABILITY, §3 "Widgets page")
ouroboros/context_timing.py, finalization_timing.py, checkpoint_waits.py — timing of context builds, delivery and host waits (§6.1, §6.14)
ouroboros/process_logging.py — the logs `server.log` and `agent_stdout.log` (PERSISTENCE)
ouroboros/task_source_store.py, task_source_views.py, task_source_export.py, source_retention.py, child_promotion_retry.py — a task's saved sources (§10 invariant 32)
ouroboros/evidence_packs.py, evidence_index_retry.py, evidence_part_cache.py, evidence_xz.py, unpack_evidence.py — evidence that older versions packed as `.xz` (PERSISTENCE)
ouroboros/storage.py, storage_deleted.py, storage_removers.py — the count of what lies on disk (§3 "Dashboard")
ouroboros/storage_free.py, storage_free_view.py, storage_free_receipts.py, payload_release.py, ouroboros/tools/control_storage.py — freeing disk space (CLIENT_CONTRACT §15)
```

**Safety, guards and runtime mode.** Before a handler runs, `ouroboros/tools/registry_guards.py` and then `ouroboros/safety.py` judge the call. One tool's check is set in `TOOL_POLICY` of `safety.py`, protected files in `ouroboros/runtime_mode_policy.py`.

```
ouroboros/safety.py, safety_gates.py, safety_evidence.py, safety_records.py — the Safety check of a tool call and its verdicts (§6.1 "Safety and runtime mode")
ouroboros/tools/registry_guards.py, registry_guard_process.py — refusal of a call or command before it runs (§6.1)
ouroboros/runtime_mode_policy.py, credential_shapes.py — protected files of my body and places of credentials (§6.1)
ouroboros/shell_parse.py, git_shell_policy.py, ouroboros/tools/shell_guards.py, deliverables_shell.py, write_shape.py — reading shell commands for the guards (§6.1, §6.14)
ouroboros/argv_budget.py — whether a command line fits the system limit
```

**Tool execution: registry, access and results.** The way in is `ouroboros/tools/registry_core.py`; `ouroboros/tool_access.py` says what a profile may do. A new tool starts as a `ToolEntry` in its own module.

```
ouroboros/tools/registry_core.py, registry.py, tool_catalog.py, tool_context.py, tool_result.py, __init__.py — loading tools and running a call (§6.1, §11.1)
ouroboros/tools/tool_resolution.py, arg_feedback.py — a call's arguments: real targets and what was not obeyed (§6.1 "Tool capability and execution")
ouroboros/tools/extension_dispatch.py — running extension and MCP tools (§13 "Extension import and isolation")
ouroboros/tools/tool_discovery.py, ouroboros/tool_capabilities.py, tool_policy.py, tool_connections.py, capability_breakage.py — which tools a task sees and can load (§6.1)
ouroboros/tool_access.py, tool_access_types.py, tool_access_roots.py, tool_access_paths.py, tool_access_user_files.py, tool_access_reads.py, protected_artifacts.py — who may do what in which folder (§6.1 "Resource roots and physical file identity")
```

**Frozen contracts.** These files define what others rely on; none of them keeps state. A change starts in section 11.3 and in the test that pins the name (`tests/test_contracts.py`).

```
ouroboros/contracts/skill_manifest.py, plugin_api.py, skill_payload_policy.py, model_routing.py — what a skill declares and may call (§11.1)
ouroboros/contracts/task_contract.py, task_constraint.py — one form for a task's terms and a helper's limits (§11.1)
ouroboros/contracts/tool_abi.py, tool_context.py, __init__.py — what a tool module exports and may count on (§11.1)
ouroboros/contracts/live_conversation.py, realtime.py, ouroboros/call_protocol.py, ouroboros/gateway/call_contracts.py — shapes of live calls and voice providers (§11.1, §13.1)
ouroboros/contracts/chat_id_policy.py, ouroboros/gateway/reference_contracts.py — meaning of chat numbers and message references (§11.1, §12 "Chat-id delivery")
ouroboros/contracts/record_contract.py, schema_versions.py — log fields others may rely on, and document versions (§11.1, DEPLOYMENT)
```

**Presence: places and linked installations.** A connector's event enters through `ouroboros/gateway/host_service_places.py`, and `ouroboros/place_intake.py` decides what it wakes. A linked Ouroboros writes through `ouroboros/gateway/peer_letters_api.py`.

```
ouroboros/places.py, place_projection.py, places_migration.py, telegram_owner_bot.py, ouroboros/tools/presence.py — places and circles: states and edits (§12.1 "A place and its states")
ouroboros/place_guard.py, tool_effects.py, place_words.py, place_words_history.py — a place's state and notes at a tool call (§12.1)
ouroboros/place_intake.py, place_arrivals.py, presence_admission.py, presence_events.py, presence_history.py, place_message_recent.py, own_sends.py, presence_call.py — arriving events and calls (§12.1 "What happens to an arrival")
ouroboros/presence_runner.py, presence_carrier.py, presence_executions.py, conversation_lease.py, presence_continuation.py, presence_recovery.py, presence_observations.py — a turn in a place (§12.1 "A turn in a place")
ouroboros/presence_context.py, presence_message_facts.py, place_reply.py, presence_delivery.py, presence_owner_contact.py — what a turn is told and sends (§12.1)
ouroboros/presence_authority.py, presence_capabilities.py, presence_bindings.py — what older versions left of places (§12.1)
ouroboros/peer_links.py, peer_link_store.py — links between two installations of my human (§12.1 "Linked Ouroboros")
ouroboros/peer_letters.py, peer_replies.py, peer_channel_queue.py, ouroboros/tools/peer_letter.py — letters, replies and their delivery (§12.1)
ouroboros/peer_channel.py, peer_tls.py, peer_channel_tls.py, peer_opener_tls.py — the letter channel's sockets and encryption (PERSISTENCE)
ouroboros/peer_ssh_manager.py, peer_ssh.py, peer_ssh_tls.py, peer_win_ssh.py, peer_win_endpoint.py, peer_ssh_argv.py, peer_ssh_exec.py, peer_remote_cli.py — links over SSH (§12.1)
```
