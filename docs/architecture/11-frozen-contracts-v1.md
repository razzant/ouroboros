# 11. Frozen Contracts v1 (`ouroboros/contracts/`)

Others rely on the shapes I publish, so I only add to them, and a change that would break a reader needs a new version (§11.3). §11.1 lists the shapes and §11.4 the retired names. `gateway/schema.py` builds `GET /api/contract`; `web/modules/api_types.js` keeps the limits that the page shares.

Before each change I check how older readers, including installed skills and open pages, will behave.

### The contracts, by who relies on them

**Clients** rely on all gateway types, even those omitted here ([CLIENT_CONTRACT](../CLIENT_CONTRACT.md)).

- tasks, helpers and cost: `TaskCreateRequest`, `TaskModelRequest`, `cancelable` and `cascade`, `POST /api/tasks/{task_id}/hurry`, `requested_executor_route`, `ChatOutbound.executor_observation`, `ChatOutbound.delegated_activity`, `execution_evidence`, `ChatOutbound.cost_presentation`, `cost_custody`, `TaskCostBreakdown`
- `GET /api/state` returns `StateResponse` with `StateMaps` by default. `CompactStateResponse` shares the census (`StateResponse.works`, `StateResponse.active_chat_activities`) without the maps (CLIENT_CONTRACT §5).
- `POST /api/state/resolve` takes `StateResolveRequest` and returns `StateResolveResponse` with chat reservations and task addresses (`StateTaskAddress`, with `TaskProjectAddress` inline).
- rooms and messages: `ChatOutbound.card_row`, `project_completion_summary`, `ChatOutbound.initiator`, `project_thread`, `ProjectFolderResolveRequest`, `ProjectFolderResolveResponse`, `reply_to`, `LinkAction`, `attachment_access`, `QuizOption`, `ChatModelChoice`, `OwnerChatProcessingRequest`, `OwnerChatProcessingBatchRequest`, `ProjectPageRequest`, `ProjectPageResponse`, `ProjectSummary`, `client_surface`
- setup, reviews and updates: `ProviderTestRequest`, `ClaudexorLoginJobResponse`, `OwnerSkillPresenceRuntimeRequest` (retired), `UpdateMergePlan`, `ChatOutbound.review_projection`, `review_gate`

**My tool modules and extensions** rely on `__all__`, `ToolContextProtocol`, `ToolEntryProtocol`, `PluginAPI`, `register_model_router`, `RealtimeInput` and `LiveSession`; **skills** on `SkillManifest` and `skill_payload_policy`; **saved tasks and messages** on `task_contract`, `TaskConstraint` and `chat_id_policy`; **programs that read my records** on `record_contract` and `schema_versions`.

### 11.2 What is NOT frozen (intentionally)

What `ToolContext` holds beyond `ToolContextProtocol`, the text of a `SKILL.md` below its frontmatter, and my state files except task results (§11.4) may change. Text for people may be reworded once I have checked that no client compares it. A `code` or `reason_code` keeps its words, because clients go by them, and so does a closed list of words that a test pins.

### 11.3 What to do when extending

**To see what a change touches,** call `query_code` with `op=architecture` and the query `protected_contracts_affected` plus the changed paths. A file in no row of §11.1 still affects a contract if it fills a promised field.

**To add,** put an optional field or a new shape into the file that declares the contract and extend the tests of its row (CHECKLISTS 23, `tests/test_gateway_parity.py`). No request that older clients send may require the new field. A new contract also gets a row in §11.1 and its name in the list above.

**To remove a promised field, change its meaning or make an optional one required,** raise the version: `GATEWAY_ABI_VERSION` (`gateway/schema.py`) for clients, `RECORD_CONTRACT_VERSION` (`record_contract.py`) for readers of my logs, the major number of `PLUGIN_API_VERSION` for extensions, `SKILL_MANIFEST_SCHEMA_VERSION` for manifests that state it. The release explains the migration and §11.4 names what was retired. A green run proves little: not every field has a test, and the host does not check its own answers.

`PluginAPI` needs a new minor version, with its fingerprint in `plugin_api.py`, even for an added method, or the host loads no extension.

### 11.4 Recent ABI Retirements

Old data and skills still carry these names; I revive none.

- **ABI 7.0.** `scripts/rc_audit.py` names what will break in an older installation's data. Later retirements, against the rule of §11.3, left `GATEWAY_ABI_VERSION` at `7.0`, so a client goes by `GET /api/contract`.
- **Token counts.** In `llm_round` and `llm_usage` rows a null count means unknown, and a `0` is a sure zero only with `record_contract_version: 2` (`record_contract.LEGACY_RULE`).
- **Retired settings** (`RETIRED_SETTING_KEYS`) have no effect of their own, except `OUROBOROS_PROCESSING_PREFERENCE` for a role without a tier; a few pass their value to a successor (§7).
- **Reviewer settings.** `OUROBOROS_REVIEWER_SLOTS` with its effort and model keys becomes rows of `OUROBOROS_SUBAGENTS`; if that conversion fails, only my human's save of that list removes the old keys. Not carried over are `OUROBOROS_REVIEW_MODELS`, `OUROBOROS_SCOPE_REVIEW_MODELS`, `OUROBOROS_SCOPE_REVIEW_MODEL`, `OUROBOROS_REVIEW_ROUTES`, `OUROBOROS_SCOPE_REVIEW_ROUTES` and `OUROBOROS_ADVISORY_REVIEW_ROUTE`: with only these the standard reviewers serve until others are marked.
- **Task results** carry `_schema_version: 1` (`task_result_schema.py`). As a rule a file without that stamp, with another stamp or with a retired task contract goes unchanged to `task_results/quarantine/` (PERSISTENCE).

| Retired | Now |
|---|---|
| `cost_usd`, `cost_usd_with_children` in chat frames and task results | `accounted_upper_bound_usd`, `accounted_upper_bound_usd_with_children` |
| `telegram_chat_id` | `transport` with its `conversation_id` |
| `project_last_viewed`, `project_hidden` | `project_seen_revision`, which hides nothing |
| `project_name` in `task_bindings` | the name in `GET /api/projects` |
| the module `contracts/api_v1` | `gateway/contracts.py` |
| `StorageMeasurement`, `StorageCategory`, `measurement`, `measuring` | `StorageCount`, `StoragePlace`, `count`, `counting` |
| `catalog`, `preview/{slug:path}`, `install`, `update/{name}`, `uninstall/{name}`, `publication/{name}/clear` under `/api/marketplace/ouroboroshub/` | `/api/skill-catalog*` for the first three, `/api/skills/{skill}/…` for the others; `GET installed` still answers |
| `HubCatalogResponse`, `HubPreviewResponse`, `adopt`, `expected_content_hash` of `MarketplaceInstallRequest`, and `adopted`, `pre_adopt_retained`, `retention_error`, `live_content_hash`, `reason`, `rolled_back`, `rollback_errors` of `MarketplaceInstallResponse` | nothing |
| `official_hub_verified` in `GET /api/extensions` | `install.official`, for unmodified files only |
| `marketplace ouroboroshub` in the terminal, still accepted | `marketplace sources`; its `installed` lists all skills |
