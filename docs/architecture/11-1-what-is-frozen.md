# 11.1 What is frozen

I read this before I change a shape that others rely on: which files own it, which tests pin it, and what it promises.

`query_code` compares changed paths with the last two columns, so a new contract file is named there by full path, and the table stays one table. The text above the table names no file path, or `query_code` would count that file as an owner.

| Contract | File | Anchored by |
|---|---|---|
| `__all__`: the exported names | `ouroboros/contracts/__init__.py` | `tests/test_contracts.py` |
| `gateway/contracts.py`: all HTTP and WebSocket shapes | `ouroboros/gateway/contracts.py`, `ouroboros/gateway/endpoint_index.py`, `ouroboros/gateway/schema.py`, `ouroboros/gateway/attachment_contracts.py`, `ouroboros/gateway/card_contracts.py`, `ouroboros/gateway/claudexor_contracts.py`, `ouroboros/gateway/client_contracts.py`, `ouroboros/gateway/contributions.py`, `ouroboros/gateway/engine_connection_contracts.py`, `ouroboros/gateway/github_origin.py`, `ouroboros/gateway/health_contracts.py`, `ouroboros/gateway/history_contracts.py`, `ouroboros/gateway/local_model_contracts.py`, `ouroboros/gateway/logs.py`, `ouroboros/gateway/management_contracts.py`, `ouroboros/gateway/mcp_contracts.py`, `ouroboros/gateway/mcp_import_contracts.py`, `ouroboros/gateway/model_route_contracts.py`, `ouroboros/gateway/peer_contracts.py`, `ouroboros/gateway/project_folder_contracts.py`, `ouroboros/gateway/reference_contracts.py`, `ouroboros/gateway/schedule_contracts.py`, `ouroboros/gateway/sign_in_contracts.py`, `ouroboros/gateway/skill_mcp_contracts.py`, `ouroboros/gateway/skill_source_contracts.py`, `ouroboros/gateway/ui_i18n_contracts.py`, `ouroboros/gateway/widgets.py`, `ouroboros/launch_custody.py`, `ouroboros/owner_keep.py`, `ouroboros/physical_attempt_context.py`, `ouroboros/storage.py`, `ouroboros/storage_deleted.py`, `ouroboros/storage_free_view.py`, `ouroboros/storage_removers.py` | `tests/test_contracts.py`, `tests/test_gateway_parity.py`, `tests/test_gateway_abi3_removals.py`, `tests/test_ui_i18n_contract_parity.py`, `tests/test_storage_dashboard_backend.py`, `tests/test_gateway_client_contract.py`, `tests/test_client_contract_bindings.py` |
| `TaskCreateRequest`: a new root task; host-only keys in `metadata` are dropped or get a 400 | `ouroboros/gateway/contracts.py`, `ouroboros/gateway/tasks.py` | `tests/test_contracts.py` |
| `ProviderTestRequest` `{provider_id, overrides?, connection?, api_key_setting?, connection_edit?, connections_if_unchanged?, draft_only?}`, `ProviderTestResponse` `{ok, error?, caution?, code?, model?}`: a provider's test | `ouroboros/gateway/contracts.py` | `tests/test_gateway_parity.py`, `tests/test_provider_key_test.py`, `web/tests/provider_test.test.js` |
| `ClaudexorLoginJobResponse` (`job`), `ClaudexorLoginJobProblem` (`error`, sometimes `code`, `required_actions`, `retryable`, `context`): a sign-in at the engine | `ouroboros/gateway/contracts.py`, `ouroboros/gateway/management_contracts.py` | `tests/test_contracts.py`, `tests/test_claudexor_owned_daemon.py` |
| `OwnerSkillPresenceRuntimeRequest`: retired, no route takes it | `ouroboros/gateway/contracts.py` | `tests/test_extensions_api.py` |
| `client_surface`: what a window says about itself, a closed set, saved but not shown in chat history | `ouroboros/client_surface.py` | `tests/test_client_surface.py` |
| `cancelable`: Stop will reach this task; `stop_policy`: `immediate` (default), `finalize_then_cancel`, `close_expired`; `cascade`: helpers too | `ouroboros/gateway/contracts.py`, `ouroboros/gateway/work_contracts.py`, `ouroboros/gateway/tasks.py` | `tests/test_task_cancel_endpoint_v682.py`, `tests/test_owner_stop_s3.py`, `tests/test_e2e_cancellation_scenarios.py`, `tests/test_ended_work_helpers.py`, `tests/test_gateway_history.py` |
| `requested_executor_route` `{kind, target_id}`: who was chosen (no account), not who did it | `ouroboros/agent.py`, `ouroboros/subagent_dispatch_notes.py`, `ouroboros/subagents.py`, `ouroboros/subagent_messages.py`, `ouroboros/gateway/history.py`, `ouroboros/gateway/contracts.py`, `ouroboros/gateway/history_contracts.py`, `web/modules/executor_card_facts.js` | `tests/test_claudexor_owned_daemon.py`, `tests/test_subagent_card_facts.py`, `web/tests/review_truth.test.js` |
| `ChatOutbound.executor_observation`: a delegated run's last progress that named its agent | `ouroboros/delegate_progress.py`, `ouroboros/subagent_messages.py`, `ouroboros/gateway/history.py`, `ouroboros/gateway/contracts.py`, `web/modules/executor_card_facts.js` | `tests/test_executor_observation.py`, `web/tests/executor_observation.test.js`, `web/tests/wire_contract.test.js` |
| `ChatOutbound.delegated_activity`: what a delegated run said and did | `ouroboros/delegate_activity.py`, `ouroboros/subagent_messages.py`, `ouroboros/gateway/contracts.py`, `web/modules/delegated_activity.js` | `tests/test_delegated_activity.py`, `tests/test_delegated_activity_source.py`, `web/tests/delegated_activity.test.js` |
| `execution_evidence`: what an ended helper's runs did | `ouroboros/delegate_evidence.py`, `ouroboros/subagents.py`, `ouroboros/tools/control_task_results.py`, `supervisor/subagent_task_truth.py`, `web/modules/executor_card_facts.js` | `tests/test_execution_evidence.py`, `tests/test_terminal_delegation_receipt.py`, `web/tests/review_truth.test.js`, `tests/test_task_status_flow.py` |
| `ChatOutbound.cost_presentation` `{scope: "own"\|"root_tree", tracked_amount, has_unpriced, tracked_final, accounting_open, has_rows}` or null: the cost on a card | `ouroboros/cost_projection.py`, `ouroboros/gateway/contracts.py` | `tests/test_cost_presentation_scope.py`, `web/tests/cost_presentation.test.js` |
| `cost_custody` `{status: "available"\|"unavailable", open_run_ids, unrecorded_run_ids, closed_unrecorded_run_ids?, pending_invocation_ids, closed_unpriced_invocation_ids?}` or null: what that cost lacks | `ouroboros/delegate_custody_usage.py` | `tests/test_cost_r1_repair.py`, `tests/test_session_cost_coverage.py` |
| `TaskCostBreakdown`: how a root's cost divides; a task being stopped has `cancel_state: "pending"`, `cancel_reason` if given | `ouroboros/gateway/cost_breakdown.py`, `ouroboros/gateway/contracts.py` | `tests/test_gateway_parity.py`, `web/tests/cancel_run.test.js` |
| `POST /api/tasks/{task_id}/hurry` `{request_id}`: asks a live root to finish sooner, once per attempt (else `duplicate`); `OwnerHurryProjection` | `ouroboros/gateway/task_hurry.py`, `ouroboros/owner_hurry.py`, `ouroboros/gateway/contracts.py` | `tests/test_owner_hurry_s3.py`, `web/tests/task_control_menu.test.js` |
| `StateResponse.works`, `rooms`, `work_summary`, `works_complete`, `works_gaps` (`WorkStateFields`): what every work and room is doing | `ouroboros/gateway/work_contracts.py`, `ouroboros/gateway/work_status.py` | `tests/test_work_status.py` |
| `StateResponse.active_chat_activities`: the older list, only of root tasks and turns | `ouroboros/gateway/contracts.py`, `ouroboros/task_activity_facts.py` | `tests/test_census_card_facts.py` |
| `ChatOutbound.card_row`, `card_row_id`, `card_row_revision`, `terminal_receipt`: a host line's place and version | `ouroboros/gateway/contracts.py`, `supervisor/message_bus.py`, `supervisor/message_ingress.py`, `ouroboros/gateway/history.py`, `supervisor/events_chat_delivery.py`, `ouroboros/merge_receipts.py` | `tests/test_card_row_plumbing.py`, `tests/test_terminal_host_notice.py`, `web/tests/chat_card_row_placement.test.js`, `web/tests/chat_history_replay.test.js` |
| `project_completion_summary`: Main's line on a Project work's end | `ouroboros/project_completion_facts.py`, `ouroboros/project_dialogue.py`, `ouroboros/terminal_projection.py`, `supervisor/message_bus.py`, `ouroboros/gateway/history.py`, `ouroboros/gateway/completion_gist.py` | `tests/test_project_completion_mirror.py`, `tests/test_telegram_reply_references.py` |
| `ChatOutbound.initiator`: `"consciousness"` on a wake, what it starts unasked and work I began as my own (`mine: true`) | `ouroboros/gateway/contracts.py`, `ouroboros/consciousness_authority.py`, `supervisor/log_addressing.py`, `ouroboros/subagent_messages.py`, `supervisor/message_ingress.py`, `ouroboros/gateway/history.py` | `tests/test_consciousness_initiator_label.py`, `tests/test_consciousness_wake_lane.py`, `web/tests/consciousness_label.test.js` |
| `project_thread`: a Project's frame, kept out of Main | `supervisor/message_bus.py`, `supervisor/log_addressing.py`, `supervisor/card_delivery.py`, `ouroboros/projects_registry.py`, `web/modules/chat_activity.js` | `tests/test_message_bus.py`, `web/tests/chat_thread_routing.test.js` |
| `LinkAction` (`links`, `chat.links`, 1 to 12 links), media (`task_id`, `download_url`, a document's `size_bytes`), `WS_MESSAGE_TYPES` | `ouroboros/gateway/contracts.py`, `ouroboros/link_actions.py`, `ouroboros/tools/core_artifacts.py`, `ouroboros/tools/core.py`, `ouroboros/event_bus.py`, `supervisor/message_bus.py` | `tests/test_contracts.py`, `tests/test_gateway_parity.py` |
| `attachment_access`: an answer’s optional file receipt, live and in history, without paths, digests or keys; without it delivery is unknown (§6.14) | `ouroboros/gateway/attachment_contracts.py`, `ouroboros/attachment_access_rows.py` | `tests/test_gateway_client_contract.py`, `tests/test_attachment_access.py` |
| `QuizOption` `{label, detail?, recommended?}`, `QuizOutbound`, `QuizStateOutbound`, `DecisionRequest`: a question to my human | `ouroboros/gateway/contracts.py`, `ouroboros/gateway/decision_contracts.py`, `ouroboros/gateway/task_decision.py`, `ouroboros/gateway/secret_decision.py`, `ouroboros/owner_quiz.py`, `ouroboros/question_answers.py`, `ouroboros/tools/core_artifacts.py`, `ouroboros/tools/secret_hitl.py` | `tests/test_quiz_display.py`, `tests/test_quiz_answer.py`, `tests/test_question_answer_routing.py`, `tests/test_secret_hitl.py`, `web/tests/chat_decision.test.js` |
| `UpdateMergePlan`: exact commits, refused when one moved; `update_progress_changed`, `update_status_ready`; only `outcome` in `update_progress` says success | `ouroboros/gateway/update_contracts.py`, `ouroboros/gateway/management_contracts.py`, `ouroboros/gateway/update_progress.py` | `tests/test_update_apply_routing.py`, `tests/test_update_check_duty.py`, `tests/test_update_attempt_consumers.py` |
| `ChatOutbound.review_projection`: a card's review, `MAX_PROJECTED_ACTOR_FINDINGS` per reviewer | `ouroboros/gateway/contracts.py`, `ouroboros/review_projection.py`, `ouroboros/review_execution_projection.py` | `tests/test_review_substrate_custody.py`, `tests/test_review_record_card_projection.py`, `web/tests/review_truth.test.js` |
| `review_gate`: whether review lets a skill's files run (`executable_review`); `false` in `preflight_failed` or `preflight_failed_stale` does not prove a pass, missing means unknown | `ouroboros/skill_review_status.py` | `tests/test_contracts.py`, `tests/test_skill_preflight_repair.py`, `web/tests/skill_preflight_repair.test.js` |
| `reply_to`: what a message answers, also `task:<task_id>`; `reply_excerpt`, `reply_to.excerpt` in UTF-16 units (`null`: a chat reported the passage, not its place) | `ouroboros/chat_references.py`, `ouroboros/peer_letter_reply.py` | `tests/test_reply_transports.py`, `tests/test_chat_references.py`, `tests/test_peer_letter_reply.py` |
| `ChatModelChoice`: a room's model: `main`, `model`, `rules` | `ouroboros/gateway/work_contracts.py`, `ouroboros/gateway/owner_effort.py` | `tests/test_model_routing_settings.py` |
| `OwnerChatProcessingBatchRequest`, `OwnerChatProcessingBatchResponse` (Project tiers, CLIENT_CONTRACT §9) | `ouroboros/gateway/client_contracts.py`, `ouroboros/gateway/owner_effort.py` | `tests/test_room_processing_batch.py` |
| `ToolContextProtocol`: what a tool may rely on | `ouroboros/contracts/tool_context.py` | `tests/test_contracts.py` |
| `ToolEntryProtocol`, `GetToolsProtocol`: a tool module's exports; a `ToolResult` whose text differs from the returned one is ignored | `ouroboros/contracts/tool_abi.py` | `tests/test_contracts.py` |
| `chat_id_policy`: `1` is Main, `0` a real chat that no page shows, below zero traffic between agents; only the registry proves a Project | `ouroboros/contracts/chat_id_policy.py` | `tests/test_chat_id_policy.py`, `tests/test_chat_id_truthiness_guard.py` |
| `task_contract`: aim, constraints, resources, budget profile and acceptance claims of a task; optional keys are left out unless set | `ouroboros/contracts/task_contract.py` | `tests/test_contracts.py`, `tests/test_acceptance_claims_wiring.py` |
| `TaskConstraint`: what a task may write (`mode`, `VALID_WRITE_SURFACES`); a saved helper without one only reads | `ouroboros/contracts/task_constraint.py` | `tests/test_contracts.py`, `tests/test_task_constraint_tools.py` |
| `skill_payload_policy`: which skill files (`bucket`, `skill_name`) my tools may write; `SKILL_OUTSIDE_SETTINGS`, other programs' files the host opens to remove a skill | `ouroboros/contracts/skill_payload_policy.py` | `tests/test_skill_payload_policy.py`, `tests/test_desktop_agents_connections.py` |
| `PluginAPI` 2.9: the 25 methods an extension may call, five only in the host's process | `ouroboros/contracts/plugin_api.py` | `tests/test_contracts.py`, `tests/test_extension_plugin_api_matrix.py`, `tests/test_extension_loader.py` |
| `register_model_router`, `ask_model`, `read_source`: models and sources for extensions | `ouroboros/contracts/model_routing.py`, `ouroboros/contracts/plugin_api.py` | `tests/test_contracts.py`, `tests/test_extension_model_routing.py` |
| `RealtimeInput`, `RealtimeRoute`, `ProviderCatalog`, `RouteFacts`, `USAGE_AXES`, `RealtimeSetupError`: a voice provider | `ouroboros/contracts/realtime.py` | `tests/test_live_contracts.py`, `tests/test_live_usage.py` |
| `LiveSession`, `LiveOptions` and events: a call | `ouroboros/contracts/live_conversation.py`, `ouroboros/call_protocol.py`, `ouroboros/gateway/call_contracts.py` | `tests/test_live_conversation.py`, `tests/test_live_conversation_browser.py` |
| `SkillManifest`: what a skill declares | `ouroboros/contracts/skill_manifest.py` | `tests/test_contracts.py` |
| `record_contract`: the promised log rows, keys and ids (`RECORD_CONTRACT_VERSION`) | `ouroboros/contracts/record_contract.py` | `tests/test_record_contract.py`, `tests/test_monitoring_examples.py` |
| `schema_versions`: `_schema_version` in saved files that choose it, missing = 0 | `ouroboros/contracts/schema_versions.py` | `tests/test_contracts.py` |

### How the shapes are published

`ouroboros/gateway/schema.py` builds `GET /api/contract` from the Python types; `endpoint_index.py` assigns them to routes by hand. `web/modules/api_types.js` repeats `MAX_LINK_ACTIONS` (`link_actions.py`), `MAX_QUIZ_OPTIONS` (`tools/core_artifacts.py`) and `GATEWAY_CONTRACT_VERSION`, the release number, not a version of the contract.

### Who does a helper's work, and what came of it

**Chosen, sent and done are three facts,** and none overwrites another: `requested_executor_route`, `executor_route` and `execution_evidence`. Neither `executor_observation` nor `delegated_activity` proves that a run is alive or how it ended. With `evidence_read_failed` or without evidence nobody knows what ran (`subagents.py`, `delegate_evidence.py`, §6.9).

### Money

`tracked_amount` is a number only if a ledger row in its `scope` has a price or an upper bound. So `$0` rests on a price, final only with `tracked_final`, and `has_unpriced` says that a part is unknown. In `cost_custody` the two `closed_…` lists name runs and starts whose cost will stay unknown; any other unrecorded run may still bring a cost. With `status` `unavailable` the lists prove nothing. `accounted_upper_bound_usd` is a bound only if all work has a price (`cost_projection.py`, `cost_breakdown.py`, §6.2).

### Works, rooms and the lines on a card

If `works_complete` is false, a client keeps showing a work that the answer lacks, as unconfirmed and without controls (`work_status.py`, CLIENT_CONTRACT §5). The page takes what is live from `works` and `active_chat_activities` (§3.1).

`card_row` (`"timeline"` or `"reviews"`) puts a host line on the card of its task. Copies can arrive late, so as a rule a line with a `card_row_revision` gives way only to a higher one (`message_ingress.py`).

When a root task ends in a Project's room, the host as a rule owes Main a line about it until it is sent or its first sending cannot be settled. The line carries my whole answer or none of it (`project_dialogue.py`, §3.1).

### Questions to my human

A root task asks with `escalate`; a helper's question goes to the nearest living task above it. A secret an installed skill declares is asked with `showSecretHitl`, and only `POST /api/decisions/secret` takes its value (CLIENT_CONTRACT §7).

- **The first answer or closure wins.** A later one is refused; a repeated `request_id` gets its outcome. A question expires only when the task that asked has ended; a late answer is still taken.
- **Closing.** My human can close any unanswered question, a root task its own, one of an ended task, or one of the task it continues or retries by record. A closure is neither an answer nor a consent and wakes no task that has ended.
- **An answer is owed** until the task that asked, or its Continue, has read it and history has its row. If neither is alive, the host takes it, unless it is a saved secret, as a message from my human into the chat of the question; without proof of that chat it stays owed (`owner_quiz.py`, `question_answers.py`).

### Rules that choose a model

If my human's routing rules cannot be read or are not approved, the work does not start. If they change before the choice or their router fails, the room's ordinary choice (`fallback`) runs; under rules that keep the work on this computer it runs only if local (`route_rules.py`, §6.2 "Routing rules", CLIENT_CONTRACT §9).

### Extensions, models and voice

The manifest field `plugin_api` names the version an extension needs, and the host checks it before importing code: the major number must equal mine, the minor must not exceed it. Without the field a reviewed extension keeps loading but counts as `1.3` and gets neither a new PASS nor a method from 2.4 on.

`plugin_api.py` also fixes `ExtensionRegistrationError`, `FORBIDDEN_SKILL_SETTINGS` (secrets given only by a grant), `VALID_EXTENSION_PERMISSIONS`, `VALID_EXTENSION_ROUTE_METHODS` (`tests/test_extensions_api.py`), `ExecutionMode`, `skill_job_dir`, `read_memory` and `HOST_CALL_CODES`. Which permissions need my human's grant: `skill_grant_follow.py`.

A router starts, and its answer counts, only while my human's routing rules name it. The permissions `ask_model` and `read_sources` alone reach nothing: the routing settings name the model and the sources. In a call the host, never the model, decides whose sound it is (§13.1).

### What a skill declares

A declaration, in the frontmatter of `SKILL.md` or in `skill.json`, that cannot be parsed is refused. A warning of `validate()` alone stops no skill from loading, but bars Skip review for it (`skill_manifest.py`, CREATING_SKILLS).
