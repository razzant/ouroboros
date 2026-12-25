# 11. Frozen Contracts v1 (`ouroboros/contracts/`)

Others rely on the shapes I publish, so I only add to them, and a change that would break a reader needs a new version (§11.3). §11.1 lists the shapes and §11.4 the retired names. `gateway/schema.py` builds `GET /api/contract`; `web/modules/api_types.js` keeps the limits that the page shares.

These contracts are my ABI: their readers do not change together with me, such as an installed skill or a page opened before an update. A renamed field or a new meaning would break them or, worse, let them read something false. So before every change I ask what a reader that does not know about it will do.

### The contracts, by who relies on them

Each name below has a row in [§11.1](11-1-what-is-frozen.md).

**Clients** rely on the requests, answers and live messages, called frames, of the gateway, my HTTP and WebSocket interface. All its types, in `gateway/contracts.py` and other files, are frozen, also those without a line here. `GET /api/contract` publishes most of them, and [CLIENT_CONTRACT](../CLIENT_CONTRACT.md) says how a client uses them.

- `TaskCreateRequest`: a new task
- `ProviderTestRequest`: the test of a model provider
- `ClaudexorLoginJobResponse`: a sign-in at the engine
- `OwnerSkillPresenceRuntimeRequest`: types of a retired form
- `client_surface`: what a window says about itself
- `cancelable` and `cascade`: Stop on a card, and whether it covers helpers
- `requested_executor_route`, `ChatOutbound.executor_observation`, `ChatOutbound.delegated_activity` and `execution_evidence`: who was chosen for a helper's work, and what came of it
- `ChatOutbound.cost_presentation`, `cost_custody` and `TaskCostBreakdown`: the cost on a card and its gaps
- `POST /api/tasks/{task_id}/hurry`: the request to finish sooner
- `StateResponse.works` and `StateResponse.active_chat_activities`: what every work and room is doing
- `ChatOutbound.card_row`: the host's lines on a task's card
- `project_completion_summary`: Main's line on the end of a Project's work
- `ChatOutbound.initiator`, `project_thread` and `reply_to`: whether I began a message, its Project, and what it answers
- `LinkAction`: links and media
- `QuizOption`: questions to my human
- `UpdateMergePlan`: an update
- `ChatOutbound.review_projection` and `review_gate`: a review on a card, and whether it lets a skill run
- `ChatModelChoice`: a room's model

**My tool modules** and **extensions**, skills whose code the host loads, rely on what they may import, call and receive.

- `__all__`: the names that `ouroboros/contracts/` exports
- `ToolContextProtocol` and `ToolEntryProtocol`: what a tool gets, and what its module exports
- `PluginAPI`: the methods an extension may call
- `register_model_router`: an extension chooses or asks a model
- `RealtimeInput` and `LiveSession`: what a voice provider and the host exchange

**Skills** rely on `SkillManifest` and `skill_payload_policy`, **saved tasks and messages** on `task_contract`, `TaskConstraint` and `chat_id_policy`, and **programs that read my records** on `record_contract` and `schema_versions`.

### 11.2 What is NOT frozen (intentionally)

`ToolContext`, the object a tool gets, holds more than `ToolContextProtocol` promises, and the rest may change. Tests pin keys of HTTP and WebSocket shapes and closed lists of words, such as `timeline` and `reviews` for `card_row`, an `enum` in `GET /api/contract`. Text for people may be reworded once I have checked that no client compares it, as the page does with two answers of a provider's test. A `code` or `reason_code` keeps its words, because clients go by them. Of a `SKILL.md` only the frontmatter is a contract. My state files are not frozen, though `state.json` is written with `_schema_version: 1` and `state/queue_snapshot.json` with `2`. Both are read without it too, but task results are not (§11.4).

### 11.3 What to do when extending

**To see what a change touches,** call my tool `query_code` with `op=architecture` and the query `protected_contracts_affected` plus the changed paths. It names each contract whose row in §11.1 lists one of them; a file in no row still affects a contract if it fills a promised field.

**To add,** put an optional field or a new shape into the file that declares the contract (§11.1) and extend the tests of its row (CHECKLISTS 23, `tests/test_gateway_parity.py`). A new contract also gets a row in §11.1 and its name in the list above. Older skills and clients must work without the new field or shape, so no request may require it: the host refuses one that lacks a required field.

**To remove a promised field, change its meaning or make an optional one required,** raise the version: `GATEWAY_ABI_VERSION` (`gateway/schema.py`) for clients, `RECORD_CONTRACT_VERSION` (`record_contract.py`) for readers of my logs, the major number of `PLUGIN_API_VERSION` (`plugin_api.py`) for extensions, `SKILL_MANIFEST_SCHEMA_VERSION` for manifests that state it. The release explains the migration and §11.4 names what was retired. A green run proves little: not every published field has a test, and the running host checks no answer against its shape.

`PluginAPI` needs a new minor version even for an added method: while its methods and signatures differ from the fingerprint of that version in `plugin_api.py`, the host loads no extension.

### 11.4 Recent ABI Retirements

Old installations, stored rows and skills still carry names that I no longer write. Here is what became of them, so that nobody revives one or misreads old data. For an older name I look into the version history of the README and into Git, where the code that used it still stands.

- **ABI 7.0** put its breaks into one upgrade. Before it, `scripts/rc_audit.py`, run on the data folder of an older installation, writes nothing and names what will break, in six classes. Later retirements, not all listed here, left `GATEWAY_ABI_VERSION` at `7.0`, against the rule of §11.3, so a client goes by the `GET /api/contract` of its installation.
- **Token counts in the logs.** In rows of model calls, `llm_round` and `llm_usage`, with `record_contract_version: 2`, null in `prompt_tokens`, `completion_tokens`, `cached_tokens` or `cache_write_tokens` means unknown and `0` a reported zero. In older rows a zero may mean either (`record_contract.LEGACY_RULE`). An unknown count makes every sum and cache hit rate that needs it unknown; the known part is a lower bound. If a provider's adapter gives `usage.reported_tokens`, all four come from there, gaps included, because the counts for billing may hold an invented zero.
- **Retired settings** (`settings_defaults.RETIRED_SETTING_KEYS`) have no effect of their own. At each read of the settings file a few pass their value to a successor, and the next save normally removes them. Only `OUROBOROS_PROCESSING_PREFERENCE` still counts for a role without a tier, from the environment or, until the whole map of tiers by role is replaced or removed, from the file (§7). The log names each dropped group once per process, and my human hears of it once, at the first start that has a chat (`state.json:retired_settings_notified`). The two groups below chose reviewers (§7) and do nothing as environment variables either.
- **The old lists of reviewers** (`RETIRED_COMMA_LIST_SETTING_KEYS`: `OUROBOROS_REVIEW_MODELS`, `OUROBOROS_SCOPE_REVIEW_MODELS`, `OUROBOROS_SCOPE_REVIEW_MODEL`, `OUROBOROS_REVIEW_ROUTES`, `OUROBOROS_SCOPE_REVIEW_ROUTES`, `OUROBOROS_ADVISORY_REVIEW_ROUTE`) are not carried over. With only these an installation gets the standard reviewers (§7) until others are marked in Settings → Agents.
- **The later settings of reviewers** (`REVIEW_POOL_MIGRATED_SETTING_KEYS`: `OUROBOROS_REVIEWER_SLOTS` with its effort and model keys) become rows of `OUROBOROS_SUBAGENTS`, the list of agents, at every read until a save stores them. A model set to judge changes keeps the mark Reviewer; an adviser that was on or a deep reviewer becomes an agent of its own without the mark, unless the old setting named an agent of the list by its id. `GET /api/review-pool`, before it `/api/reviewer-slots`, shows the result or the error. After an error nothing is converted, and only my human's save of that list removes the old keys. The old values stay in `state/review_migrations/` (`state.json:review_pool_migrations`), and my human is told once.
- **Retired limits.** No setting caps a review in my own loop by rounds or characters any more; it stops at the end of the reviewer's own time, or when my task needs the rest of its time to finish, or when the budget refuses. A wake has the limits of a turn in Main, `OUROBOROS_MAX_ROUNDS` included, and one on the cost of wakes and the tasks they start in any 24 hours (§6.13); it starts at the effort in `OUROBOROS_EFFORT_MAX`, unless the name of its model fixes one. All records of model calls are kept (DEVELOPMENT §6).
- **Task results** in `current.sqlite` carry `_schema_version: 1` (`task_result_schema.py`), and `task_results/<id>.json` serves only import and export. The import converts nothing: a file without that stamp, with another one or with a retired form of its task contract goes unchanged to `task_results/quarantine/`. No new task gets that id, and only the logs record the move (`task_results_quarantined`; recovery: PERSISTENCE). Only the unstamped file of a task with an unfinished Stop is stamped and taken in, to carry the Stop out.

| Retired | Now |
|---|---|
| `cost_usd`, `cost_usd_with_children` in chat frames and task results | `accounted_upper_bound_usd`, `accounted_upper_bound_usd_with_children`, for stored costs too |
| `telegram_chat_id` in chat frames | `transport` with its `conversation_id`; a stored old one is ignored |
| `project_last_viewed`, `project_hidden` | `project_seen_revision`, a read mark that hides nothing; stored old ones are ignored, and `POST /api/ui/preferences` answers 400 to unknown keys |
| `project_name` in `task_bindings` | the name in `GET /api/projects` |
| the module `contracts/api_v1` | `gateway/contracts.py` |
| `StorageMeasurement`, `StorageCategory`, `measurement`, `measuring` of `GET /api/storage` | `StorageCount`, `StoragePlace`, `count`, and `counting`, the progress or null; `error` stayed, `volume`, `retention_days` and `free` are new (§4) |
| `catalog`, `preview/{slug:path}`, `install`, `update/{name}`, `uninstall/{name}` and `publication/{name}/clear` under `/api/marketplace/ouroboroshub/` | `/api/skill-catalog*` for the first three, `/api/skills/{skill}/` with `update`, `uninstall` and `publication/clear` for the others; the old address answers only `GET installed` (`MarketplaceInstalledResponse`, frozen) |
| `HubCatalogResponse`, `HubPreviewResponse`, `adopt` and `expected_content_hash` of `MarketplaceInstallRequest`, and `adopted`, `pre_adopt_retained`, `retention_error`, `live_content_hash`, `reason`, `rolled_back` and `rollback_errors` of `MarketplaceInstallResponse` | nothing; removed with the routes above |
| `official_hub_verified` in `GET /api/extensions` | `install.official`, true only while the files match the release that their source endorses |
| `marketplace ouroboroshub` in the terminal, still accepted | `marketplace sources`; only `installed` differs: the old one lists the hub's skills, the new one all |
