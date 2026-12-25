# 7. Configuration (ouroboros/config.py)

I configure provider routes, model roles, context mode, budgets and paths. Each has one home and default, projected here from `config.SETTINGS_DEFAULTS`. Owner edits commit through `gateway/owner_settings.py`. Environment, defaults and policy normalization determine the effective value from stored settings.

`ouroboros/config.py` is the public face of the settings. It re-exports paths, reading and writing of settings and environment, normalization, the runtime mode, the skills location and the PID lock. The modules behind it, `settings_defaults`, `settings_scales`, `model_slots`, `review_model_routes`, `runtime_limits` and `settings_integrity`, each own one kind of value (§10 invariant 3). `settings_scales.setting_effect` owns UI timing (§3, outside actor snapshots); `update_channels.py` owns update defaults.

Paths use `OUROBOROS_*` overrides or `launch_roots`' pre-import `APP_ROOT` (`~/Ouroboros`). A direct server defaults `REPO_DIR` to its checkout; with only `APP_ROOT`, it refuses (`AmbiguousDataRoot`) if `~/Ouroboros/data` may contain memory. `resolve_port_file` relocates only the hosting root's port file. Unset work roots follow the initialization witness basis (`home` = `~/Ouroboros`, `app_root` = `APP_ROOT`); an `unknown` basis refuses (`WorkRootUnavailable`) while the two candidates differ. `settings.json` under the data root requires its lock for writes. `secret_masking.py` repairs only disk-recognized placeholders before env precedence, never real env credentials. Under `OUROBOROS_SETTINGS_SHA256`, `settings_integrity.py` treats the isolated child's seeded snapshot as an owner-authored trust root: reads verify every byte without a sibling lock and all writers refuse.

`openrouter_attribution.py` owns API bases and app identity (forks own theirs). Built-in base editable, named keys public; no redirects. Catalog and receipts follow SDK joining (path case and repeated separators kept). App headers need the public HTTPS origin without userinfo; tariffs and probes also need `/api/v1`. Chat-only gateway: `openai-compatible` plus `openrouter@<name>` search.

### Reading and writing the settings document

`TaskSettingsSnapshot` holds entry Context/Effort, review settings and catalog per task. Resume keeps cognition private (fallback: pre-room env; `RoomResolver`: lineage/conversion). `composer_cognition.py` freezes legacy rooms before Main changes (new projects' own model and `metadata.lead`: CLIENT_CONTRACT §9). Main effort ignores helper bounds (`_effort_range_format=1`). Live Subagents (`OUROBOROS_SUBAGENTS_MODE` in Main, `cognition.subagents_mode` in Projects) defaults to Auto even in legacy rooms; it bypasses checkpoints and Settings only masks it. Immediate keys, writers, granted skill keys and process `env_from_settings` and `secret_files_from_settings` read disk, including clears (credential-free skill children reread it; payloads carry operator env; reload failures disclose prior env and missing values).

`normalize_settings_raw()` is pure/idempotent, before defaults in `load_settings`, `_owner_read_settings_raw` and `build_colab_settings`. `safety_config.normalize_consciousness_safety` seeds missing coverage from saved owner coverage; explicit choices stay, guards compare the disk-derived value. `review_pool_migration.apply_at_read_seam` maps seats to roster rows, keeps unconvertible keys and seeds factory rows on comma-only/lane-free installs. Retired keys and comma-lists drop permanently with one notice per set, including `OUROBOROS_DELEGATE_WAIT_SEC`/`OUROBOROS_DELEGATE_WAIT_MAX_SEC` (no wait-window setting). Review env keys are inert (one startup notice). Colab budget/mode: launch > saved Drive > `200`/`advanced`, no default worker cap. Read proposes unauthored slots (§2); `apply_runtime_provider_defaults` respells without saving; `apply_settings_to_env` gives children `OUROBOROS_PROJECTED_PROPOSALS`, separate from operator env. Provider Test (except search Model) and credential plans share `provider_models.ACTIVE_MODEL_SETTING_KEYS`, including Safety pins (blank inherits). Unmarked saved `OUROBOROS_MAX_WORKERS=10` (Colab first-launch `1`; explicit launch wins), `OUROBOROS_MODEL_MAX_CONCURRENCY=3`, `OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT=6`, `OUROBOROS_BG_WAKEUP_MAX=14400` read empty, `LOCAL_MODEL_N_GPU_LAYERS=0` reads `-1` in the document (`_UNCHOSEN_*`); windows and others stay; typos read `10`/`3`/`6`/`14400`. `OUROBOROS_MAX_ROUNDS`, `OUROBOROS_TASK_ABS_CEILING_SEC` and `OUROBOROS_REVIEW_MAX_CYCLES` use `parse_positive_or_unlimited` (`unlimited` → `None`; money, deadlines and Stop/Panic bind; silence triggers attention, §5). The first two take `OPTIONAL_BOUND_LEGACY` (200 rounds / 21600 s, one `upgrade_notices.py` notice) when missing from a document (its creator saves the shipped `unlimited`) or blank, non-positive or malformed. The review limit defaults to `2` for missing/malformed values (`review_cycles.py`). Operations take only real bounds (window, deadline, finite execution). `HOST_MEMORY_RESERVE_FRACTION = 0.10` sets the shared reserve in code (DEVELOPMENT §9).

Five locked `serialize_settings()` writers (`tests/_shared.py::SETTINGS_WRITERS`; startup Safety migration exempt). `prepare_settings_for_persist` refuses unreadable disk, applies context/Safety ratchets and judges deployment policy on what lands, with `unset` and its metadata removed before receipts. First save seeds own-life `full`, owner-work `light` (launch coverage and policy floors apply); omission keeps saved levels. `normalize_and_persist_context_mode_compat` writes only the raw pair, without receipts. Colab proposes roles and mints the catalog on effective connections, but saves only stored rows and layers; foreign Drive has migration receipts (own root: `_owner_write_settings`).

Locked `_owner_update_settings` checks conditions. `remote_recipients.judge_settings_write` binds consent (CLIENT_CONTRACT §13) and clears omitted account and Window choices when a role's network source or engine changes, including Safety through Light. Local alone keeps dormant choices; explicit choices stay. Commit precedes receipts and sanitized `record_settings_change`. `DecidedSettings`/`fields_on_saved_document` land choices and effects; whole writers may store all inputs. Digest mismatch rereads/remerges once, then 409. `owner_authorship.py`: scalar Undo (§9). `settings_document_mutation` guards in-process projection. Context switches date a room System row; external saves group changes in one Main notice (§5).

`settings_launch_inputs.py` separates launch from mirrors: numbers and tier maps use `OUROBOROS_PROJECTED_SETTINGS`; other inputs stay private at launcher/server or pool birth. No choice grants engine trust. A role edit over launch saves an entry layer; whole maps still shadow launch. The kept old tier fills only unchosen roles. Unset inherits launch or defaults; GET `_meta.from_environment` names on/off keys launch decides (`launch_seeded_flags`; none while unreadable). Context stays disk-owned; language projects normally. GET brackets process coverage (one retry, no mutation); locked Safety uses raw tokens and `safety_config.supervisor_levels`.

API, MCP and engine lists: without a layer, nonempty saved arrays shadow launch; absent/`[]` inherit. Conditional edits separate local rows from launch choices, exclusions and order; engine edits save only the changed row. Removing/replacing an inherited ID excludes it; local deletion does not. Closed lists stay closed at `[]`; `unset` drops both layers. Colab preserves layers and explicit blanks; older readers may miss them (CLIENT_CONTRACT §9).

Off, withdrawal and exclusion follow ID; On, consent, pinning, grants and editable stdio lifetime bind to the target (`row_binding`; PERSISTENCE §1). HTTP credentials can rotate; stdio binds launch declarations, not referenced values; skill/browser lifetime rules stay. Nonempty tool choices cap changed targets. Settings and Connect refuse a requested enable the effective list would keep off (CLIENT_CONTRACT §11). Files and non-Cyber writers guard key identity.

On a subscription Main, owned (`@default` included) or on a named engine, an unauthored Light inherits Main and Fallbacks take no network route (`server_runtime.subscription_slot_defaults`; any document age, no migration; an older install whose key served such a role is told once, `upgrade_notices.subscription_roles_notice`); an enabled local Fallback lane takes Main's ` (local)` label, which the local box ticked on the only, still empty fallback never saves: that Save writes the box and, beside a saved blank, the choice (`_local_fallback_only: true`), which `server_runtime.local_fallback_only` reads as that label while the box stays ticked and an older reader ignores, reading no chain; a blank saved without it still means no chain, and an absent chain stays absent and follows the box. Clearing the box ends the choice and leaves the chain as it was, so an operator variable the blank kept off stays off. Other saved values, blanks included, and nonempty operator variables (never projected echoes) stay, so a key added for another purpose authors no role; Safety (disk-authored, blank inherits Light) follows Light. Colab and headless read the same defaults; §2 covers the wizard's preview and Start. A known lane travels beside its model (`provider_models`: `use_local`), never read back from the text, since a network id may itself end in ` (local)`: the route followed states it (`route_choice.following_route`), and engine, pin, recipient, window, wire options, cache key and metadata take that one pair (`model_slots.route_binding`, `model_role_option`); an automatic window reads that lane's provider, endpoint and native id (`gateway/settings._active_main_route`, then `llm_routing.resolve_target`). Text that states no lane (an agent row, Vision's or Safety's own slot, a catalog choice omitting `use_local`, an old record, the effort profile) still takes a trailing ` (local)` as the local runtime, so it holds no such network id. On an older install whose engine consent covers only Main, a Light or Safety now following Main there is refused and held (`remote_scope_unconfirmed`, CLIENT_CONTRACT §13) until the owner answers Review what goes there on the engine's page; nothing continues on a paid route meanwhile.

### LLM output token budgets

`max_tokens` (OpenRouter/Anthropic-compatible), `max_completion_tokens` (OpenAI Chat) and `max_output_tokens` (Responses) follow the API (§10 inv. 13). Floors yield to known route maxima; growth proof is in §6.6.

| Surface | Output-token budget |
|---------|---------------------|
| `LLMClient.chat()` default | 65,536 |
| Main (`context_budget` reserve; proven Auto ceiling) | 65,536; 131,072 |
| `LLMClient.vision_query()` and VLM tools (`analyze_screenshot`, `vlm_query`) | 32,768 |
| Light memory drafts (`consolidator.LIGHT_ANSWER_CEILING_TOKENS`) | 16,384 |
| Post-task evolution promotion decision (`post_task_evolution`; no `max_tokens`, the client default) | 65,536 |
| Skill publish PR body generation | 8,192 |
| Project naming LIGHT one-shot (`project_naming.llm_project_name`) | 256 |
| Provider Test (`llm_probe`; OpenAI tool call 4,096, Kimi profiles and the two Hopscotch GLMs 512) | 16 |

Naming/translation share one deadline; earliest wins, detached naming costs unpublished. Naming's one view serves slot, target and dispatch and binds the selected connection (its account, else the generation of the document read, so a save before the send refuses); unreadable pins; a typed refusal dispatches no model (an approved server engine may hold the request). Translation and memory consolidation keep their routing: translation binds no connection, a cloud Light without a credential takes the first credentialed slot instead (`ui_translation._light_route`).

On the person's own model (`llm_openai_compatible.local_endpoint`: the built-in model, or an `openai-compatible` server at a private or tailnet address, Ollama's included) naming, translation and verdict extraction ask effort `none`, elsewhere `low`: they ask `SERVICE_EFFORT`, which the client resolves on the route the attempt finally takes (`resolve_service_effort`, after a Light override or a model change); Safety and memory drafts keep `low`. `none` has three wire forms. A compatible server gets `reasoning_effort: none` (llama.cpp reads it) with `chat_template_kwargs.enable_thinking: false` beside it (vLLM and SGLang with a Qwen template read that; `llm_local.carry_template_effort`). The built-in server gets the switch alone, which it hands to whichever formatter the model's handler selected, over the model's own `chat_template_kwargs`, at count and generation alike (`local_model_server.formatter_with_request_arguments`; a format the vendor registers at import, such as `chatml`, reads no template arguments, so there `none` changes nothing); Main's own work there (model role `main` or `lead`, `llm_local.MAIN_WORK_ROLES`, on its fallback rows too: the loop's send options name the work a `fallback:N` row serves, `model_slots.send_processing_options`) sends it true at every other effort, as llama.cpp's own server does, since a GGUF template may default to false (Gemma 4's, the shipped Qwen3.5-9B preset's) and Main would never reason, while service calls keep the template's default. Native Ollama gets `think: false`, but only at a `private_host` address (`llm_ollama`); a tailnet one (`100.64.0.0/10`, `.ts.net`) gets `none` in the compatible form. Each explicit refusal of a field costs one retry in the form the server takes, the attempt records the mode it sent (the switch alone is `none`), evidence learned with the switch binds to that form (`RequestWireProfile.template_effort`) so a level sent without it keeps its own, a prescribed positive floor is sent without the switch, a timeout never resends, and a one-send rail (verdict extraction, a conversion's name) gets one more send when a local server refuses part of none's form, the host's own choice (`llm_attempt.grant_host_repair_send`). A turn namer whose Light call would share the turn's local slot (its own model choice, `route_choice.task_lead`, else Main's; loopback names of one server are one address) asks no model when that slot is the built-in model or a server whose local engine stated its window (`server_metadata` capability evidence); a gateway on a private address keeps its call. A standing name stays, else `fallback_project_name`, never over a name already saved.

### Default settings

One row per key (`settings_defaults.py`). `unset`-default and `Env-only` rows have no `settings.json` carrier; `(migrated)`/`(none)` rows convert retired disk keys at load (env inert); `ENDPOINT_AUTHORED_SETTINGS` are endpoint-authored, disk-only. `OUROBOROS_UI_PUBLIC_*` variables are separate from settings: `GET /api/ui/config` (§4) publishes their start-time values.

| Key | Default | Description |
|-----|---------|-------------|
| OPENROUTER_API_KEY | "" | OpenRouter key |
| OPENAI_API_KEY | "" | Direct-OpenAI key |
| OPENAI_API_SURFACE | "" | `chat_completions`/empty or `responses` (new keys; rows: `api_surface`) |
| OPENAI_BASE_URL | "" | Legacy compatible URL (with `OPENAI_API_KEY`) |
| OPENAI_COMPATIBLE_API_KEY | "" | OpenAI-compatible key |
| OPENAI_COMPATIBLE_BASE_URL | "" | OpenAI-compatible URL (own key; blank = no auth) |
| OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED | "" | Unnamed server's consent URL, saved as an id (§6) |
| OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE | "" | Ollama keeps the model loaded `15m`/`30m` after a reply; empty: its server decides (rows: `ollama_keep_alive`; CLIENT_CONTRACT §4) |
| CLOUDRU_FOUNDATION_MODELS_API_KEY | "" | Cloud.ru key |
| CLOUDRU_FOUNDATION_MODELS_BASE_URL | `https://foundation-models.api.cloud.ru/v1` | Cloud.ru base URL |
| GIGACHAT_CREDENTIALS | "" | Auth key |
| GIGACHAT_USER | "" | User login |
| GIGACHAT_PASSWORD | "" | Password |
| GIGACHAT_SCOPE | `GIGACHAT_API_PERS` | API scope |
| GIGACHAT_BASE_URL | `https://api.giga.chat/v1` | Base URL |
| GIGACHAT_VERIFY_SSL_CERTS | `true` | TLS check |
| GIGACHAT_PROFANITY_CHECK | "" | Profanity passthrough |
| OUROBOROS_EXTRA_CA_BUNDLE | "" | Extra CA PEM (§6.6, DEPLOYMENT) |
| ANTHROPIC_API_KEY | "" | Direct-Anthropic key |
| MINIMAX_API_KEY | "" | MiniMax key |
| MINIMAX_REGION | "" | Region (empty = `global_en`) |
| DEEPSEEK_API_KEY | "" | DeepSeek key (`deepseek::`) |
| ZAI_API_KEY | "" | Z.ai key (`zai::`) |
| ZAI_PLAN | "" | Save empty selects `payg`; legacy blank inherits launch. `coding` selects Coding Plan. |
| AIMLAPI_API_KEY | "" | AI/ML API key (`aimlapi::`), masked. Skills need a manifest request and current-byte grant (§13). Rename conflicting custom secrets and their manifest references. |
| OUROBOROS_CONNECTIONS | [] | Named provider rows: masked credentials, no host env export. Its own skill grant covers the list, AI/ML API included, not flat keys. Launch rows: Turn off, not Remove. |
| OUROBOROS_ENGINE_CONNECTIONS | [] | Named SSH engines (§6) |
| OUROBOROS_ENGINE_TRUST | "{}" | Owner-confirmed engine store (§6) |
| OUROBOROS_ENGINE_SILENT_PERIODS | "{}" | Disk-only JSON text: `{name: {period_sec, subject: {ssh_host, engine_home, store, principal}}}`. Only trusted 1, 2 or 4 h overrides persist; unmatched entries use 15 min. Older cores ignore this key for new starts but may retain it across trust edits: reset to 15 min before downgrading or check the interval after upgrading if the same identity is trusted again (§6.9, CLIENT_CONTRACT §13). |
| OUROBOROS_ENGINE_SCOPES | "[]" | Recipient and scope consent; checked at send (§6) |
| OUROBOROS_SUBAGENT_COMPUTERS | "{}" | `{subagent_id: engine}`; older clients read the roster |
| OUROBOROS_NEW_SESSIONS_COMPUTER | "" | New sessions: blank selects this computer |
| OUROBOROS_NETWORK_PASSWORD | "" | Non-loopback HTTP password; unset warns (§8 Docker) |
| OUROBOROS_SERVER_HOST | 127.0.0.1 | HTTP bind host (`0.0.0.0` Docker/non-loopback) |
| OUROBOROS_MCP_PUBLIC_BASE | unset | Env-only: this server's public HTTPS origin (`https://host[:port]`, no path) for MCP sign-ins by client ID metadata document; serves `/auth/mcp-client.json` (§4) |
| OUROBOROS_UI_DIR | "" | UI source (§4, setup/login included): empty builtin, `none`, or trusted dir with `index.html`; restart-required; saved value (blank too) beats env, never exported; merged save never authors absent (`SAVED_CHOICE_SETTINGS`) |
| OUROBOROS_UPDATE_CHANNEL | `stable` | Feed `stable`/`qa`/`development` (§8) |
| OUROBOROS_MANAGED_UPDATE_FETCH_TIMEOUT_SEC | 300 | Managed-update fetch ceiling |
| OUROBOROS_RESCUE_GIT_TIMEOUT_SEC | 300 | Per-process rescue Git ceiling |
| OUROBOROS_TRUST_NONLOCAL_BIND_WITHOUT_PASSWORD | unset | `1` allows saving non-loopback bind without password |
| OUROBOROS_MODEL | google/gemini-4-hydrogen | Main model |
| OUROBOROS_MODEL_HEAVY | "" | Migration input only, outside `ACTIVE_MODEL_SETTING_KEYS` |
| OUROBOROS_MODEL_LIGHT | openai/gpt-6-luna | Light model |
| OUROBOROS_MODEL_SAFETY | (empty) | Safety checker (empty → Light → Main); outside Cyber Pro only owner writes (Safety endpoints, model-wait card) change it; provider re-proposal of unauthored slot saves (audited); deployment checker replaces |
| OUROBOROS_MODEL_SAFETY_RECHECK | (empty) | Optional blind second Safety checker on flags (empty = Off unless an active legacy `rechecks_flags` row in `OUROBOROS_SUBAGENTS` remains unretired; dedicated runs at `high` effort via owner-only `/api/owner/safety-model`, local/key only, replaces first verdict, retires legacy `rechecks_flags` on save; disabled under deployment checker; applies from next task) |
| OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT | (empty) | Optional managed-account pin for the dedicated blind second Safety checker (top-level for rollback safety; empty = Auto; owner-only `/api/owner/safety-model`) |
| OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING | (empty) | Optional processing-tier preference for the dedicated blind second Safety checker (top-level for rollback safety; empty = Auto; owner-only `/api/owner/safety-model`) |
| OUROBOROS_MODEL_ACCOUNTS | {} | Role managed-account pins (empty = Auto) |
| OUROBOROS_PROCESSING_PREFERENCE | (retired) | Fills blank Main and independent roles on read (`model_slots`): in the saved map, else after the launch map until an explicit map write/unset; its env var falls below role inheritance |
| OUROBOROS_MODEL_PROCESSING_PREFERENCES | {} | Role tiers (empty single-model roles follow `model_slots.ROLE_FOLLOWS` for ordinary tiers; only `main` accepts `ultrafast`, inherited by `safety` only) |
| OUROBOROS_MAIN_CHAT_MODEL | "" | Main chat's new-work model, a new room's first (empty: Main's route now) |
| OUROBOROS_MAIN_CHAT_PROCESSING | "" | Its tier; Ultrafast names a route (API: also its saved revision) |
| OUROBOROS_MAIN_CHAT_RULES | false | Main chat chooses a confirmed routing profile for new work (disk, composer writer). |
| OUROBOROS_MODEL_ROUTING | None | Owner routing policy and skill-tool bindings. Recipient proofs also bind the evaluator and tool grants to accepted plugin bytes and installation (`routing_policy`, §13). |
| OUROBOROS_MODEL_CONTEXT_WINDOWS | {} | Role context-window assertions (0 = Auto; no reviewer authority). Ollama loads follow §6; a larger load needs RAM/VRAM |
| OUROBOROS_MODEL_VISION | "" | Vision model (empty inherits) |
| OUROBOROS_IMAGE_INPUT_MODE | auto | Send-time image routing (`vision_routing.py`) |
| OUROBOROS_VISION_CAPTION_TIMEOUT_SEC | 90 | Caption ceiling |
| OUROBOROS_MODEL_CONSCIOUSNESS | "" | Consciousness model (empty inherits) |
| OUROBOROS_MODEL_FALLBACKS | openai/gpt-6.1-terra | Fallback chain, Safety too on outage or confirmed provider content denial (unmanaged owner work; not owner-guarded; `failure_classification.py`; blank = none) |
| OUROBOROS_SERVED_MODEL_REDOS | 2 | Redos when another model answers (0-5) |
| OUROBOROS_MODEL_MAX_CONCURRENCY | "" | Install-wide fair queue per wire model/account/endpoint (connection names share), a local engine's per server (awaited turns first, a background call on a local engine yields to one when every slot is taken, always with blank; blank: 1 for the built-in model, its count and Test, and an own server that stated itself a local engine (`model_concurrency.stated_local_engine`) and that this process reaches directly (`net_transport.reaches_directly`: only there can a send be cut), unlimited elsewhere; ≤0 off everywhere; live in Settings › Models › More; Claudexor owns its queue) |
| OUROBOROS_PROJECT_NAMING_TIMEOUT_SEC | 60 | Project-naming ceiling |
| OUROBOROS_PROJECT_NAMING_ASYNC_TIMEOUT_SEC | 8 | Inline naming bound on card→project (`gateway/projects.py`) |
| OUROBOROS_UI_TRANSLATION_TIMEOUT_SEC | 120 | Translation batch ceiling, slot wait + call (`ui_translation.py`) |
| OUROBOROS_UI_LANGUAGE | "" | BCP-47 UI language (`""` = not chosen; live; `POST /api/ui/i18n/language` only, `ENDPOINT_WRITTEN_SETTINGS`; §3) |
| OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL | 1 | Attempts per model in fallback walk |
| OUROBOROS_MODEL_DEEP_SELF_REVIEW | (migrated) | Deep-review helper row in `OUROBOROS_SUBAGENTS`, no Reviewer mark (§6) |
| OUROBOROS_MAX_WORKERS | "" | Acting-project cap (blank: memory admits) |
| OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT | "" | Acting-child cap per root (`runtime_limits.py`) |
| OUROBOROS_MAX_SUBAGENT_DEPTH | 3 | Subagent tree depth |
| OUROBOROS_DISABLE_MANAGED_UPDATES | unset | `1` disables managed updates (`git_ops.py`) |
| OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS | "" | Mutative-subagent Auto override |
| OUROBOROS_SUBAGENT_WORKTREE_ROOT | "" | Acting-worktree root (Save empty = basis) |
| OUROBOROS_SUBAGENT_PROJECTS_ROOT | "" | Projects root (Save empty = basis) |
| OUROBOROS_SUBAGENTS_MODE | auto | Live delegation `off`/`auto`/`swarm` (§6) |
| OUROBOROS_SUBAGENTS | "" | Catalog (§6, `configured_subagents.py`), saved rows unexported |
| OUROBOROS_SUBAGENT_HARNESS | "" | Legacy harness migration input |
| OUROBOROS_SUBAGENT_PROFILE | "" | Legacy profile migration input |
| OUROBOROS_DELIVERABLES_ROOT | "" | Deliverables root (empty = basis; `tool_access.py`) |
| OUROBOROS_GC_RETENTION_DAYS | 7 | Unified GC retention (`retention.py`) |
| OUROBOROS_RESTART_DRAIN_MAX_SEC | 120 | Restart drain bound |
| TOTAL_BUDGET | 200.0 | Global USD budget over known spend (≤0 unlimited; live per call, `resolve_total_budget_usd`) |
| OUROBOROS_PER_TASK_COST_USD | 50.0 | Hard cap per task tree, confirmed + estimated (§6) |
| OUROBOROS_RUB_USD_RATE | "" | Manual RUB→USD rate |
| OUROBOROS_PRICING_TTL_SEC | 21600 | Pricing cache TTL |
| OUROBOROS_MANUAL_PRICING | "" | Owner-set tariffs for catalog-less routes (JSON, USD/1M, read live; `manual_pricing.py`) |
| OUROBOROS_TOOL_TIMEOUT_SEC | 600 | Default tool timeout |
| OUROBOROS_FINALIZATION_GRACE_SEC | 120 | Finalization grace |
| OUROBOROS_WEBSEARCH_MODEL | "" | `web_search` Model (§6) |
| OUROBOROS_WEBSEARCH_BACKEND | auto | `web_search` Source, or a skill as `plugin:<skill>` |
| OUROBOROS_WEBSEARCH_APPROVAL | None | Skill recipients of `web_search` the owner confirmed (`ENDPOINT_AUTHORED_SETTINGS`) |
| OUROBOROS_MAIN_WEB_SEARCH | off | Inline web search (§6) |
| OUROBOROS_MAIN_WEB_SEARCH_ENGINE | auto | Inline-search engine |
| OUROBOROS_MAIN_WEB_SEARCH_MAX_TOTAL_RESULTS | 10 | Inline-search result cap |
| OUROBOROS_OR_PROVIDER | "" | OpenRouter provider-routing preference for chat, web search and video: `resilience`, `repro`, a JSON object, or `off` (also over a launch variable). Another value is not saved; brought by a launch variable or an edited file, it stops those sends. |
| OUROBOROS_SEARCH_CODE_WALL_SEC | 45 | `search_code` wall budget |
| OUROBOROS_PRESENTATION | unset | `desktop_window`/`browser_fallback`/`android_app` (absent = `web`) |
| OUROBOROS_DESKTOP_BACKGROUND | unset | `1` when desktop launcher can run hidden |
| OUROBOROS_EXTERNAL_HOST_UPDATE | unset | External-host installer supporting `--check` |
| OUROBOROS_EXTERNAL_HOST_RESULT | unset | Launcher-verified artifact facts for one generation, not a persisted PASS |
| OUROBOROS_USER_FILES_ROOT | "" | Env-only: `user_files` root (default `$HOME`); if set, confines Project browsing and attachment (dialogs, local `interactive`, `manage_project_folder` choose, `start_task(source=…)`). Mappings: DEPLOYMENT “Execution domain”. |
| OUROBOROS_CHROMIUM_SANDBOX | unset | `off` = admin Chromium sandbox opt-out (§6) |
| OUROBOROS_OBSERVABILITY_KEEP_RAW | unset | Truthy persists raw observability payloads |
| OUROBOROS_REVIEWER_SLOTS | (migrated) | Read once into `OUROBOROS_SUBAGENTS` reviewer rows; unreadable stays for owner (rollback: `before` in `state/review_migrations/<ts>-slots-to-pool.json`) |
| OUROBOROS_SUBSCRIPTION_PRESET_VERSION | "" | One-shot install-preset marker (`ENDPOINT_AUTHORED_SETTINGS`, §2); absence authorizes nothing |
| OUROBOROS_SUBAGENT_PRESET_RECEIPT | "" | Install-preset receipt; likewise |
| OUROBOROS_ONBOARDING_COMPLETED_AT | "" | Onboarding timestamp; likewise |
| OUROBOROS_ONBOARDING_ATTEMPT_ID | "" | Onboarding attempt (§2); likewise |
| OUROBOROS_ONBOARDING_CONSCIOUSNESS | "" | Setup Consciousness switch (PERSISTENCE); likewise |
| OUROBOROS_ONBOARDING_SURFACE | "" | The page Start was pressed on, JSON `client_surface` with its language, for the first meeting; likewise |
| OUROBOROS_ONBOARDING_RESET_STARTERS | "" | First completed setup's starter choice, bound to its Reset (PERSISTENCE); likewise |
| OUROBOROS_TASK_REVIEW_MODE | auto | Result review `auto`/`required`/`off` (§6) |
| OUROBOROS_SAFETY_MODE | light | Safety mode of owner work (brand-new installs `light`, an older one without `settings.json` too, told once: `upgrade_notices.fileless_coverage_notice`; existing `settings.json` without it, or any other text, `full`; lowering owner-guarded, §6) |
| OUROBOROS_CONSCIOUSNESS_SAFETY_MODE | full | Consciousness Safety: own wakes, places and what they start |
| OUROBOROS_SAFETY_OWNER_RULES | (empty) | Owner standing rules for every mind/check; owner-only |
| OUROBOROS_SAFETY_MAX_TOKENS | 2000 | Safety output budget |
| OUROBOROS_SAFETY_CALL_TIMEOUT_SEC | 60 | Safety call ceiling |
| OUROBOROS_WEBSEARCH_TIMEOUT_SEC | 480 | `web_search` ceiling |
| OUROBOROS_DIRECT_TURN_STOP_WAIT_SEC | 2 | Stopped direct-turn round wait before custody retries (0-10) |
| OUROBOROS_ONBOARDING_SNAPSHOT_TIMEOUT_SEC | 45 | Onboarding Claudexor snapshot bound (wedged daemon refuses, never hangs) |
| OUROBOROS_SETTINGS_DOCUMENT_LOCK_TIMEOUT_SEC | 30 | Owner-write lock bound; contention refuses before transform runs (`owner_settings.py`) |
| OUROBOROS_LLM_TRANSPORT_READ_TIMEOUT_SEC | 2700 | LLM read timeout |
| OUROBOROS_REVIEW_MAX_CYCLES | "2" | Shared result/code/skill review cap (`unlimited` = no count cap; `review_cycles.py`, §6) |
| OUROBOROS_ACCEPTANCE_MAX_IMPROVEMENT_PASSES | (none) | Alias → `OUROBOROS_REVIEW_MAX_CYCLES` (passes + 1) |
| OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC | unset | Logical review window (late results stay in custody) |
| OUROBOROS_REVIEW_MAX_TOKENS | 65536 | Env-only: reviewer output budget (floor 8192; proven >=262k routes grow up to 131072 unless lowered) |
| OUROBOROS_PREFLIGHT_TIMEOUT_SEC | unset | Total time limit of a selected preflight run (`preflight_runner.py`; unset none, never the full suite's or an official update's) |
| OUROBOROS_PREFLIGHT_SERIAL | unset | `1` serial pytest; scrubbed from candidate |
| OUROBOROS_PREFLIGHT_TEST_WORKERS | unset | Env-only: requested xdist workers, capped by memory and other runs (`test_parallelism.py`); scrubbed from candidate |
| OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS | true | Grant accepted requests before a key is saved (§13) |
| OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS | true | Built-in trust before sources are saved (`false` = review) |
| OUROBOROS_CONTEXT_MODE | low | Main `nano`/`low`/`max` (brand-new installs `low`; existing unauthored `settings.json` `max`; owner-only outside Cyber; §6) |
| OUROBOROS_STANDING_TOOLS | "" | Comma-separated built-in tool names, skill names, `ext_<slug>` extension namespaces, or `mcp_<server>` names whose call schemas are pinned from task start in `low`/`max` (`tool_policy.py`; §6) |
| OUROBOROS_CONTEXT_MODE_AUTO_LOW | false | Tombstone: normalization writes `false`; persisted `low` honoured only beside it (`context_mode_compat.py`) |
| OUROBOROS_RUNTIME_MODE | advanced | Access `light`/`advanced`/`pro`/`cyber_pro`, next boot (§6) |
| OUROBOROS_SKILLS_REPO_PATH | "" | My folder's location even with saved sources |
| OUROBOROS_SKILLS_REPO_NAME | "" | My folder's label, independent of location |
| MCP_ENABLED | false | MCP toggle (§6) |
| MCP_SERVERS | [] | Saved servers, never exported; changes re-list |
| MCP_TOOL_TIMEOUT_SEC | 60 | Per listing/tool call |
| OUROBOROS_HUB_CATALOG_URL | `https://raw.githubusercontent.com/razzant/OuroborosHub/main/catalog.json` | Derives two hub rows (non-GitHub raw URL needs `OUROBOROS_SKILL_SOURCES`) |
| OUROBOROS_CLAWHUB_REGISTRY_URL | `https://clawhub.ai/api/v1` | ClawHub URL |
| OUROBOROS_SKILL_SOURCES | "" | Skill sources (§13; absent/`""` = derived, unwritten; `[]`/`"[]"` = none) |
| OUROBOROS_SKILL_SOURCE_SUGGESTIONS | "" | Build Add-source suggestions (never auto-connected) |
| OUROBOROS_STARTER_SKILLS | "" | Starter ids (absent/`""` = recommended; `[]`/`"[]"` = none; built-ins before git) |
| OUROBOROS_STARTER_SKILLS_TURN_ON | true | Enable starter installs when ready (owner Off persists) |
| OUROBOROS_PROMPT_CACHE_TTL | 1h | Prompt-cache tier `default`/`5m`/`1h` stamped at send |
| OUROBOROS_EFFORT_MIN | low | Main helper floor (`settings_scales.effort_range`) |
| OUROBOROS_EFFORT_TASK | medium | Main/project primary effort (Auto helpers: when the work's level is unknown) |
| OUROBOROS_EFFORT_MAX | high | Main helper ceiling; Auto reviewers, evolution and wakes |
| OUROBOROS_EFFORT_REVIEW | (migrated) | Fills missing triad-seat effort |
| OUROBOROS_EFFORT_SCOPE_REVIEW | (migrated) | Consumed into scope reviewer rows |
| OUROBOROS_EFFORT_DEEP_SELF_REVIEW | (migrated) | Consumed into deep-review helper row |
| OUROBOROS_RETURN_REASONING | true | Request OpenRouter reasoning (stripped on direct/local) |
| OUROBOROS_REASONING_SUMMARY | auto | Display-only reasoning summary (never in history/provider) |
| OUROBOROS_TASK_IDLE_TIMEOUT_SEC | 900 | Silence-attention threshold (§5); the accounting wait of a call's unopened replacement connection (§13) |
| OUROBOROS_TASK_ABS_CEILING_SEC | unlimited | Activity-independent task lifetime (s) |
| OUROBOROS_SUPERVISOR_LIVENESS_DEADLINE_SEC | 90 | Liveness watchdog (alerts `/restart`, never frees wedged locks) |
| LOCAL_MODEL_SOURCE | "" | HF repo or path |
| LOCAL_MODEL_FILENAME | "" | GGUF filename (split first shard expanded) |
| LOCAL_MODEL_CONTEXT_LENGTH | 80000 | Context window |
| LOCAL_MODEL_N_GPU_LAYERS | -1 | GPU layers |
| USE_LOCAL_MAIN | false | Route Main locally |
| USE_LOCAL_HEAVY | false | Migration input only, unrouted |
| USE_LOCAL_LIGHT | false | Route Light locally |
| USE_LOCAL_CONSCIOUSNESS | false | Route Consciousness locally |
| USE_LOCAL_FALLBACK | false | Route fallback locally |
| OUROBOROS_MAX_ROUNDS | unlimited | Round limit (hot-reloadable) |
| OUROBOROS_TRANSIENT_RETRY_MAX | 6 | Same-model transient retries |
| OUROBOROS_SKILL_LIFECYCLE_TIMEOUT_SEC | 1800 | Skill lifecycle timeout |
| OUROBOROS_CLAUDEXOR_HARNESS_INSTALL_TIMEOUT_SEC | 300 | Connect wait (expiry leaves install running) |
| OUROBOROS_CLAUDEXOR_QUOTA_REFRESH_TIMEOUT_SEC | 90 | Quota-refresh POST ceiling (1-90) |
| OUROBOROS_CLAUDE_MODEL_SOURCE | false | Claude Code as a Claudexor model source, from the engine's next start (§6.2) |
| OUROBOROS_BUNDLE_DIR | unset | Env-only: bundle root for child Node/ripgrep discovery and autostart |
| OUROBOROS_GIT | unset | Env-only: absolute path of selected Git (`git_selection.py`) |
| OUROBOROS_HELPER_INPUT_RESERVE_BYTES | unset | Env-only: local helper input copy floor, bytes (0 off; DELEGATED_ADMISSION §3b) |
| OUROBOROS_BG_WAKEUP_MIN | 900 | Min `set_next_wakeup` step (s), re-read per alarm |
| OUROBOROS_BG_WAKEUP_MAX | "" | The owner's longest wait (s; blank: none, the mind chooses; a named time beyond it kept). A wake that did not happen is retried within `runtime_limits.WAKE_RETRY_MAX_SEC`; `WAKE_DEFAULT_SEC` warms prefix cache |
| OUROBOROS_CONSCIOUSNESS_AUTONOMY | act | `observe`/`act`/`full`: with `act` its tools change no own code, prompts or settings and start no evolution or restart (a command it runs is not bound by this); `full` adds evolution (`consciousness_authority.py`) |
| OUROBOROS_CONSCIOUSNESS_DAILY_USD | 15.0 | Rolling-24h ceiling on wakes + started tasks (§6; `0` = no spend) |
| OUROBOROS_CONSCIOUSNESS_MAX_TASKS | 2 | Concurrent consciousness-started tasks (`0` = none) |
| OUROBOROS_POST_TASK_EVOLUTION | false | Post-task evolution toggle; guards block self-enablement (§6) |
| OUROBOROS_POST_TASK_EVOLUTION_CADENCE | llm | `llm` or `every_n:k` (malformed → `llm`) |
| OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD | 0.0 | Remaining-global-budget start floor, not cycle cap |
| OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE | "" | Owner-only campaign bias (still reviewed) |
| LOCAL_MODEL_PORT | 8766 | Local server port |
| OUROBOROS_HOST_SERVICE_PORT | 8767 | Host Service loopback port (§12) |
| OUROBOROS_DESKTOP_KEEP_RUNNING | false | Closing desktop window keeps running (`launcher_background.py`; disk-authored consent) |
| OUROBOROS_PRESENCE_MAX_ACTIVE | 2 | Cross-process Presence turn cap (UI 1-20) |
| LOCAL_MODEL_CHAT_FORMAT | "" | Chat template override; Save empty lets the model file choose |
| GITHUB_TOKEN | "" | GitHub tools; updates or removes the app's Git credential, never connects a copy. A running task acts with the saved one from its next call on. |
| GITHUB_REPO | "" | An absent key or old default blank inherits the environment. An explicit stop records a revision and keeps code local (§8). |
| OUROBOROS_FILE_BROWSER_DEFAULT | "" | File Browser root (required on Docker/non-localhost) |

#### Review pool

One helper/reviewer roster: enabled `OUROBOROS_SUBAGENTS` with `review_eligible: true` (Settings → Agents Reviewer; `reviewer_slot_config.review_pool_slots` in task scope; waves: §6 Review stack). Row `effort` (empty = Auto): `reviewer_slot_config.row_effort` takes model name → pin → clamped wave order → range top. API `delivery`: `native` two-part brief with tools by default; `packet` only with proven tool absence, not quota, timeout, unknown capability or fallback. Sessions always retrieve. Optional `route.credential_profile_id` for sessions/managed-model APIs; empty rotates. Delivery changes contract identity (later review may cost again), starting no review. Disabling a marked row silently removes it; naming off/unknown (`review_change(reviewers=[…])`, `preflight_reviewer`, `/review`) refuses via `catalog_review_row` without rerouting. No reading seat means no coupling question, body commits `NOT_PERFORMED` until one is marked; Save only warns (`subagent_runtime.review_pool_save_warning`).

Save/review reject malformed catalogs (`reviewer_slot_config.review_pool_save_error`/`review_pool_save_judgement`); unmarked non-empty saves need `allow_empty_review_pool`. Never-configured installs (no catalog/lanes key; e.g. wizardless Docker/Colab) re-mint factory rows on env-merged reads until saved. `subscription_install_presets.factory_review_rows`: OpenRouter Main or no access yet → three `OPENROUTER_REVIEW_DEFAULTS`; MiniMax Main → Main, Light, Light; other reachable Main → its sole route row; unreachable Main → none (naming `OUROBOROS_MODEL`). Only never-configured installs also mint Auto helpers (`subscription_install_presets.factory_actor_rows`): generalist on reachable Main, scout if reachable Light differs by whole binding, plus `OPENROUTER_HELPER_DEFAULTS` alongside reachable OpenRouter; no helpers without reachable Main. Operator env catalogs (not our echo) beat factory rows (`review_pool_migration.environment_overridable_keys`); saved or lane-minted rows shadow env.

#### Direct-provider routes

`parse_model_route`/`llm_routing.resolve_target` map `kind@name::model` onto `OUROBOROS_CONNECTIONS` (missing/disabled → `connection_unavailable`, no fallback key). For `launch_backed` rows (`launch_connection_ids`), see CLIENT_CONTRACT §9. `compute_direct_review_seats` covers direct providers; `exclusive_direct_kind` requires one without OpenRouter, a compatible URL or the legacy pair (`OPENAI_BASE_URL` with `OPENAI_API_KEY`, even while that connection is switched off; the address alone is no access). `proposal_connection` picks built-in, sole named or `main_connection_choice`; only built-in respells saved IDs, each Fallbacks entry in its own place, never a chain ticked local; off-provider Main mints no proposals; while Main names a removed row, or runs local under an id that names none of several named keys, unauthored Light/Fallbacks get no network proposal (saved slots and ticked local lanes stay; DEVELOPMENT "Provider Independence"). Ouroboros's User-Agent goes to the official Go Chat URL (ASCII case-insensitive scheme/host, exact path) and to Kimi Code; only Go also gets a conversation ID, `x-opencode-session` scoped to conversation and model (allowance ≠ cash; OpenRouter's `session_id` is cache stickiness, not this); Claudexor's `opencode` Agent runs the external CLI. A named compatible row's closed `profile` (`compatible_profiles.py`; only Add key writes it; the built-in pair, a bare address and older rows stay generic) binds its key to one canonical endpoint: `qwencloud` (`qwencloud.py`) a listed region's pay-as-you-go Chat URL (https, exact `/compatible-mode/v1`, not Token Plan's), `kimi-code` (`kimi_code.py`) `https://api.kimi.ai/coding/v1` (membership), `kimi-payg` (`kimi_payg.py`) `https://api.moonshot.ai/v1` (Open Platform, ordinary key billing and manual pricing), `hopscotch` (`hopscotch.py`) `https://api.hopscotchlabs.ai/v1` (several providers' models on one key). A build that does not know a row's profile keeps the row, unusable, and saves no keys until it is removed. No key: `CredentialMissing`; another address (not written by Settings): `connection_unavailable` `not_a_<profile>_endpoint` (underscores), before any request. Sends follow no redirect, carry only the row's key and headers, no SDK environment (`net_transport.profiled_client`), on an unshared client (`_remote_client_key`); no profile counts toward `exclusive_direct_kind`, so adding one changes no role. Test needs a model (QwenCloud lists none: `QWENCLOUD_NO_MODEL`; `llm_probe.profile_test_model` reads the saved choices on that key in CLIENT_CONTRACT §4's order). `qwencloud.py` owns its `max_completion_tokens` models, `ultra`→`max` (`reasoning_effort_clamped`), cache `ttl` and 429 codes (`insufficient_quota` rate limit, `Arrearage`/`PostpaidBillOverdue` no credits). `kimi_code.py` owns both profiles' effort and temperature table (`EFFORT_MODELS`, setup's `kimiEffort`; a fixed temperature withholds only the host's hint), 401 guidance and per-key learned limits, and the membership's 403/429 openings (a 403 membership check is transient, keeping any Retry-After; spent window: `subscription_window_exhausted`, §6.2, no automatic retry), unknown cost and quota (no manual tariff) and a tools copy folding four offline-observed schema shapes (rest, and what a local `$ref`/`$dynamicRef` pointer reaches, as is). Kimi Code in the composer chip alone moves no role; as Main (on Main's lane) it is a subscription Main (`subscription_slot_defaults`): unauthored Light and Fallbacks stay blank, as for Codex (a ticked local Fallback stays), and it serves every role and background work. A Save keeps no untyped key across an endpoint or profile change (409 `QWENCLOUD_KEY_ADDRESS_CHANGED`, `PROFILE_KEY_ADDRESS_CHANGED`); Test with a kept key elsewhere: 400 `masked_key_endpoint_changed`. Older versions refuse a profiled list: remove the key before downgrading. Both Kimi profiles read models and limits on their own key; neither live protocol is qualified.

Both Kimi profiles and direct Z.ai stamp reply reasoning for verbatim echo only to the same endpoint, connection, key and model (`reasoning_artifacts.py`). An unchanged key may gain its first revision; distinct revisions never share echoes. Old document or empty stamps prove no binding. The automatic payload withholds unproven or foreign echoes (mandatory echo models get `""`) and all stamps. Deliberate reads of retained sources keep their existing access rules.

Direct prefixes hit official APIs while proxies/mirrors (and Z.ai's China host) use `openai-compatible::` (`deepseek/...` and `zai/...` stay OpenRouter); DeepSeek, MiniMax and Z.ai map effort via provider aliases and disclose tier changes as `reasoning_effort_clamped` (probes: DEVELOPMENT "External facts", `provider_models.py`, `llm_openai_compatible.py`):
- **DeepSeek (`deepseek::`)**: `DEEPSEEK_BASE_URL`, `DEEPSEEK_REASONING_EFFORT_ALIASES`; forced tools disable thinking.
- **MiniMax**: `MINIMAX_DIRECT_DEFAULTS` (saved choices stay); exact direct `MiniMax-M3.1-Flash` maps none/minimal→low, ultra→max (`MINIMAX_FLASH_EFFORT_ALIASES`); `reasoning_split=true` replays verbatim same-route (display-only details; live wire unverified). Move PAYG M2.7 pins before [18 Nov 2026](https://platform.minimax.io/docs/faq/models.md).
- **Z.ai (`zai::`)**: `ZAI_PLAN`/`resolve_zai_base_url`, profiled client, `ZAI_REASONING_EFFORT_ALIASES` (absent effort runs at max; forced tools keep tier). Test reports 429/1113 as `No credits`, including Coding Plan keys on PAYG.
- **AI/ML API (`aimlapi::`)**: fixed `AIMLAPI_BASE_URL`, no redirects or ambient SDK credentials (`net_transport.profiled_client`); `/models` lists rows typed `openai/chat-completions`. A sole key proposes Main and Light (`AIMLAPI_DIRECT_DEFAULTS`), with no deep-review or Vision pin. Vision follows Main when unset; only an explicit Vision route gets video, audio or PDF originals. Requests use automatic routing without a zero-retention requirement. Loop and ledger take a usable standard price first, then `meta.usage.usd_spent` (the [final stream chunk](https://docs.aimlapi.com/capabilities/request-tracing-and-cost), or also the error object on failure). An explicit zero is a price; an unreadable amount stays `cost_invalid`. No manual tariff applies (`manual_pricing.PINNED_ROUTES`): a zero rate cannot admit paid work at the limit. `meta.provider` names the intermediary's reported upstream, which may not be the ultimate provider ([contributor probes](https://github.com/razzant/ouroboros/pull/5240), 9 Dec 2026). Tests use synthetic frames; no full live reply is recorded.
- **GigaChat (`gigachat::`)**: native `gigachat` library (`llm_gigachat.py`, not compatible lane); a launch `GIGACHAT_ACCESS_TOKEN` alone makes the built-in connection ready, by the client's own rule (`credential_refusal.gigachat_auth_ready`); beside another key or a Main on this computer it takes no role by itself. It is never saved, and Settings shows it as from the environment; one tool call/turn, omits `reasoning_effort` (hidden reasoning can exhaust the output budget and return empty content); with no live cost source, cost stays unknown, never a static tariff; scope rows retrieve on their own window (§6 Review stack).

---
