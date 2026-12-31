"""Lists every setting with the value of a new installation, and the retired settings.

What settings exist, the values a fresh install ships, which keys a release has
retired, and which keys never travel between disk and the environment. Data and
derivations only: nothing here reads or writes settings.json.
"""

from __future__ import annotations

from ouroboros.update_channels import UPDATE_SETTINGS_DEFAULTS

FINALIZATION_GRACE_DEFAULT_SEC = 120
# Owner finalization outer cap starts at the stop request; grace starts at control delivery
# (the loop's mailbox drain). No summary by this cap -> honest custody cancel.
OWNER_STOP_OUTER_CAP_SEC = 600
# Supervisor-loop liveness deadline (WS3, v6.34.0): a watchdog thread flags the main supervisor loop STALLED if it has not ticked within this many seconds (healthy tick ~0.5s, real wedges only). 0 disables.
SUPERVISOR_LIVENESS_DEADLINE_DEFAULT_SEC = 90

# Caller wait windows, not process lifetime or permission to terminate a startup.
CLAUDEXOR_STARTUP_WAIT_SEC = 20.0
CLAUDEXOR_STARTUP_POLL_SEC = 0.25
CLAUDEXOR_ADMISSION_WAIT_SEC = 5.0
CLAUDEXOR_ADMISSION_POLL_SEC = 0.15


# Shipped router profile. Keeping the root-loop role policy beside the direct
# provider profiles gives onboarding, runtime defaults, and tests one vocabulary
# instead of repeating model ids across those surfaces.
OPENROUTER_DEFAULTS = {
    "main": "google/gemini-4-hydrogen",
    "heavy": "",
    "light": "openai/gpt-6-luna",
    "vision": "",
    "consciousness": "",
    "fallback": "openai/gpt-6.1-terra",
    # Plain Sol, not the `-pro` routing slug: a pro-mode call bills the prompt
    # three to four times over (parallel test-time compute), so the density
    # witness it records can never admit a repository-sized pack, and every
    # packed review costs that multiple. Same id the direct-OpenAI slot ships.
    "deep_self_review": "openai/gpt-5.6-sol",
}

OPENROUTER_REVIEW_DEFAULTS = {
    "triad": (
        "google/gemini-4-hydrogen",
        "openai/gpt-6.1-sol",
        "anthropic/claude-opus-5.5",
    ),
    # Scope and advisory are the retired lanes' values as they shipped, read only by the
    # retired-key tolerance; the factory pool is the triad (``factory_review_rows``).
    "scope": ("openai/gpt-5.6-terra",),
    "advisory": "anthropic/claude-sonnet-5",
}

# Ordinary helpers (row id, model, recommended use) any reachable OpenRouter adds to a factory catalog beside
# Main, Light and the subscriptions (owner, 2026-11-16): Auto effort, never marked Reviewer, never added to a
# catalog the owner saved (``subscription_install_presets.compile_available_subagents``).
OPENROUTER_HELPER_DEFAULTS = (
    ("analysis-critic", "z-ai/glm-5.3",
     "Use for analysis, labeling and an extra critical read from another model family."),
    ("bulk-reader", "deepseek/deepseek-v4.1-flash-1017",
     "Use as an inexpensive reader of large volumes of text and an independent view of them."),
    ("alternative-voice", "moonshotai/kimi-k3.1-pro",
     "Use as a stronger alternative voice on hard questions; its long answers cost more than the two lighter helpers."),
)


# Settings defaults
SETTINGS_DEFAULTS = {**UPDATE_SETTINGS_DEFAULTS,
    "OPENROUTER_API_KEY": "",
    "OPENAI_API_KEY": "",
    # The built-in OpenAI connection's API: "" (never chosen: Chat Completions), "chat_completions" or "responses".
    "OPENAI_API_SURFACE": "",
    "OPENAI_BASE_URL": "",
    "OPENAI_COMPATIBLE_API_KEY": "",
    "OPENAI_COMPATIBLE_BASE_URL": "",
    # The owner's consent to send to a private compatible server that names no program: a write saves the id of
    # the endpoint it covers, a base URL given at launch is read as that id (``llm_ollama_guard.consent_token``).
    "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": "",
    # How long an Ollama behind the built-in compatible connection keeps the model loaded after a reply: "" (the
    # server's own setting decides), "15m" or "30m" (``provider_models.ollama_keep_alive``).
    "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE": "",
    "CLOUDRU_FOUNDATION_MODELS_API_KEY": "",
    "CLOUDRU_FOUNDATION_MODELS_BASE_URL": "https://foundation-models.api.cloud.ru/v1",
    "GIGACHAT_CREDENTIALS": "",
    "GIGACHAT_USER": "",
    "GIGACHAT_PASSWORD": "",
    "GIGACHAT_SCOPE": "GIGACHAT_API_PERS",
    "GIGACHAT_BASE_URL": "https://api.giga.chat/v1",
    "GIGACHAT_VERIFY_SSL_CERTS": "true",
    "GIGACHAT_PROFANITY_CHECK": "",
    # PEM file with CA certificates ADDED to the default trust bundle for every
    # first-party provider call and HTTPS MCP connection (net_transport); "" = defaults only.
    "OUROBOROS_EXTRA_CA_BUNDLE": "",
    # Claude Code as a model source of the engine Ouroboros starts (claudexor_model_source.py; a flag).
    "OUROBOROS_CLAUDE_MODEL_SOURCE": "false",
    "ANTHROPIC_API_KEY": "",
    "MINIMAX_API_KEY": "",
    "MINIMAX_REGION": "",
    "DEEPSEEK_API_KEY": "",
    "ZAI_API_KEY": "",
    "AIMLAPI_API_KEY": "",
    "ZAI_PLAN": "",
    "OUROBOROS_CONNECTIONS": [],  # extra keys/endpoints per kind, one row each (provider_connections)
    "OUROBOROS_ENGINE_CONNECTIONS": [],  # named remote Claudexor engines over SSH, one row each (remote_engines)
    # Where new agent sessions run (remote_placement): each agent's own Computer {subagent_id: name} beside the
    # roster, and the Settings default ("" = this computer).
    "OUROBOROS_SUBAGENT_COMPUTERS": "{}",
    "OUROBOROS_NEW_SESSIONS_COMPUTER": "",
    # The store each trusted engine proved when the owner confirmed it {name: store} (remote_engines.trust_store):
    # beside the rows, so an older body that reads the rows strictly still reads them.
    "OUROBOROS_ENGINE_TRUST": "{}",
    # The owner's longer silent period for a trusted engine's new sessions {name: {period_sec, subject}}, bound to
    # the subject trusted then; absent is 15 min (remote_session_policy). Beside the trust map for the same reason.
    "OUROBOROS_ENGINE_SILENT_PERIODS": "{}",
    # What the owner consented may go to a server engine's recipient beyond its sessions: [{engine, ssh_host,
    # engine_home, store, source, scope}], minted by the settings writers' own judgement, never by a request
    # (remote_recipients).
    "OUROBOROS_ENGINE_SCOPES": "[]",
    "OUROBOROS_NETWORK_PASSWORD": "",
    "OUROBOROS_SERVER_HOST": "127.0.0.1",
    "OUROBOROS_HOST_SERVICE_PORT": 8767,
    # Main interface at / and /static: "" builtin, "none", or a trusted directory (server_web.select_ui).
    "OUROBOROS_UI_DIR": "",
    "OUROBOROS_DESKTOP_KEEP_RUNNING": "false",  # desktop window close keeps running (launcher_background.py)
    "OUROBOROS_MODEL": OPENROUTER_DEFAULTS["main"],
    # Role-owned choices; empty account and zero window mean Auto, not healthy/known.
    "OUROBOROS_MODEL_ACCOUNTS": "{}",
    "OUROBOROS_MODEL_CONTEXT_WINDOWS": "{}",
    "OUROBOROS_MODEL_PROCESSING_PREFERENCES": "{}",
    # The Main chat's own model and tier for new work there, which a new room starts on once (composer_cognition).
    # Blank follows Main / is Default. Never a role's key: no role's model, account, window or tier moves with them.
    "OUROBOROS_MAIN_CHAT_MODEL": "",
    "OUROBOROS_MAIN_CHAT_PROCESSING": "",
    "OUROBOROS_MAIN_CHAT_RULES": False,
    "OUROBOROS_MODEL_ROUTING": None,
    # Worker lanes; empty means "use OUROBOROS_MODEL" (one model by default, per-lane
    # override optional). HEAVY = mutative first-level subagents; LIGHT = auto/deep bulk.
    "OUROBOROS_MODEL_HEAVY": OPENROUTER_DEFAULTS["heavy"],
    "OUROBOROS_MODEL_LIGHT": OPENROUTER_DEFAULTS["light"],
    "OUROBOROS_MODEL_VISION": OPENROUTER_DEFAULTS["vision"],
    "OUROBOROS_IMAGE_INPUT_MODE": "auto",
    # Background consciousness is a high-horizon loop, not a cheap helper lane.
    "OUROBOROS_MODEL_CONSCIOUSNESS": OPENROUTER_DEFAULTS["consciousness"],
    # Cross-model resilience CHAIN (comma-separated, ordered). A single model is a 1-element
    # chain; empty disables cross-model fallback. Resilience slot — keeps a real default,
    # unlike the worker lanes. (Renamed from the singular MODEL_FALLBACK.)
    "OUROBOROS_MODEL_FALLBACKS": OPENROUTER_DEFAULTS["fallback"],
    "OUROBOROS_SERVED_MODEL_REDOS": 2,  # redos of a round another model answered (`llm_substitution.py`)
    "OUROBOROS_MAX_WORKERS": "", "OUROBOROS_PRESENCE_MAX_ACTIVE": 2,  # "": no cap, memory admits (settings_scales)
    "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": "",  # "": no number, the mind decides (settings_scales)
    "OUROBOROS_MAX_SUBAGENT_DEPTH": 3,
    # Mutative ("acting") subagents master toggle. Empty = follow runtime mode
    # (ON in advanced/pro, OFF in light); explicit true/false overrides. Owner-
    # controlled; light-mode self-repo writes stay blocked by the sandbox.
    "OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS": "",
    # Acting self_worktree base location + durable genesis projects root (both
    # outside repo/ and data/). genesis projects are durable and never GC'd.
    "OUROBOROS_SUBAGENT_WORKTREE_ROOT": "",
    "OUROBOROS_SUBAGENT_PROJECTS_ROOT": "",
    "OUROBOROS_DELIVERABLES_ROOT": "",
    # Unified age-based GC retention (days) for ALL disposable runtime artifacts:
    # subagent worktrees, headless/direct task drives, and leftover service logs.
    # Single owner-facing knob (math SSOT in ouroboros/retention.py); deprecated
    # per-subsystem keys are migrated to this on settings load.
    "OUROBOROS_GC_RETENTION_DAYS": 7,
    "TOTAL_BUDGET": 200.0,
    # A sum for each month, "unlimited" while no month rules; while one does it takes the place of TOTAL_BUDGET. The
    # save that sets it writes the three beside it (``settings_setup_contract.MonthlyBudget``): the zone its months turn
    # in, since when it rules and when it was last raised.
    "OUROBOROS_MONTHLY_BUDGET_USD": "unlimited",
    "OUROBOROS_BUDGET_TIMEZONE": "",
    "OUROBOROS_MONTHLY_BUDGET_SINCE": "",
    "OUROBOROS_MONTHLY_BUDGET_RAISED_AT": "",
    "OUROBOROS_PER_TASK_COST_USD": 50.0,
    # cloud.ru catalog prices are RUB per 1M while the budget is USD. No implicit
    # exchange rate: the owner must explicitly configure the divisor.
    "OUROBOROS_RUB_USD_RATE": "",
    # Live-pricing (OpenRouter + cloud.ru catalog) refetch interval; prices/FX drift.
    "OUROBOROS_PRICING_TTL_SEC": 21600,
    # Owner-set tariffs for routes no catalog prices (JSON object keyed by kind@name::model, kind::model
    # or a full model id: {"input", "cache_read", "output", optional "cache_write"}, USD per 1M tokens;
    # ``manual_pricing``). Accounting prices only; unknown stays unknown, never zero.
    "OUROBOROS_MANUAL_PRICING": "",
    # Optional main-loop round limit: a positive int or "unlimited" (legacy: settings_scales).
    "OUROBOROS_MAX_ROUNDS": "unlimited",
    # Same-model attempt budget for TRANSIENT provider failure classes
    # (finish_reason=null, 429/5xx/overloaded); floored at the caller's base
    # retry budget. Permanent classes fail fast regardless.
    "OUROBOROS_TRANSIENT_RETRY_MAX": 6,
    # The owner's limit on physical calls in flight per model route (``model_concurrency``): excess sends wait in
    # line (no clock of their own: a slot, the caller's deadline, Stop or Pause ends the wait). "": not chosen, so an
    # API route has no limit of the host's and the built-in server admits one (``settings_scales.MODEL_CAP_KEY``); a
    # whole number limits both; <=0 limits neither.
    "OUROBOROS_MODEL_MAX_CONCURRENCY": "",
    # The owner's interface language for this install: a BCP-47 tag ("ru", "pt-BR", "art-x-<slug>"
    # for an invented language); "" = not chosen, the English source renders. Written by
    # POST /api/ui/i18n/language, read live by the SPA and the Telegram skill, by the mind at its
    # next attempt (ouroboros/ui_language.py, ouroboros/i18n_memory.py). Never an enumeration.
    "OUROBOROS_UI_LANGUAGE": "",
    # LIGHT one-shot ceilings (naming, its gateway wait): SSOT here, never consumer magic numbers.
    # One translation-generator batch call (ui_translation.py): slot wait and provider call together.
    "OUROBOROS_UI_TRANSLATION_TIMEOUT_SEC": 120,
    "OUROBOROS_PROJECT_NAMING_TIMEOUT_SEC": 60,
    "OUROBOROS_PROJECT_NAMING_ASYNC_TIMEOUT_SEC": 8,
    # Skill lifecycle lane deadline (wedged-job loud-failure bound).
    "OUROBOROS_SKILL_LIFECYCLE_TIMEOUT_SEC": 1800,
    "OUROBOROS_CLAUDEXOR_HARNESS_INSTALL_TIMEOUT_SEC": 300,
    "OUROBOROS_CLAUDEXOR_QUOTA_REFRESH_TIMEOUT_SEC": 90,
    # Onboarding completion: the ONE blocking Claudexor snapshot read is bounded so a
    # wedged owned-daemon initialization surfaces as a typed preset failure, not a
    # wizard stuck on "Saving..." (issue #464).
    "OUROBOROS_ONBOARDING_SNAPSHOT_TIMEOUT_SEC": 45,
    # In-process settings-document lock: a writer wedged inside its hot-reload
    # side effects must surface as a typed "settings busy" answer to the next
    # writer (the onboarding save among them), never as an endless wait.
    "OUROBOROS_SETTINGS_DOCUMENT_LOCK_TIMEOUT_SEC": 30,
    # Custody's bounded wait for an in-process direct-chat turn to reach its
    # next round boundary after the owner's stop control was written; the
    # same custody pass runs on the supervisor sweep, so this stays short.
    "OUROBOROS_DIRECT_TURN_STOP_WAIT_SEC": 2,
    # Activity observation (the flat wall-clock pair it replaced is RETIRED below): the
    # idle window dates silence (no real progress AND no progressing subtree) for attention,
    # never a stop (#1376); abs ceiling = the optional per-task lifetime, "unlimited" or
    # seconds (budget/cost stays a separate hard axis).
    "OUROBOROS_TASK_IDLE_TIMEOUT_SEC": 900,
    "OUROBOROS_TASK_ABS_CEILING_SEC": "unlimited",
    "OUROBOROS_FINALIZATION_GRACE_SEC": FINALIZATION_GRACE_DEFAULT_SEC,
    "OUROBOROS_SUPERVISOR_LIVENESS_DEADLINE_SEC": SUPERVISOR_LIVENESS_DEADLINE_DEFAULT_SEC,
    "OUROBOROS_TOOL_TIMEOUT_SEC": 600,
    "OUROBOROS_VISION_CAPTION_TIMEOUT_SEC": 90,
    # Consciousness: MIN/MAX bound the wake-up interval the MODEL picks (set_next_wakeup), MAX only when the owner gave
    # one (settings_scales.WAKE_MAX_KEY); autonomy is what a wake may do; DAILY_USD is its rolling-24h spend ceiling
    # (0 = may not spend), MAX_TASKS its concurrent roots (0 = none).
    "OUROBOROS_BG_WAKEUP_MIN": 900,
    "OUROBOROS_BG_WAKEUP_MAX": "",
    "OUROBOROS_CONSCIOUSNESS_AUTONOMY": "act",
    "OUROBOROS_CONSCIOUSNESS_DAILY_USD": 15.0,
    "OUROBOROS_CONSCIOUSNESS_MAX_TASKS": 2,
    # Post-task self-evolution envelope (V4). Owner-enabled capability whose
    # CONTENT stays LLM-first; default OFF. When enabled, after a qualifying task
    # the worker may promote one high-value code-class backlog item into the
    # existing (gated) evolution campaign. Cadence: off | llm | every_n:<k>.
    "OUROBOROS_POST_TASK_EVOLUTION": "false",
    "OUROBOROS_POST_TASK_EVOLUTION_CADENCE": "llm",
    "OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD": 0.0,
    # Optional owner steer appended to each evolution cycle's objective (never
    # overrides the LLM-first promotion). Empty = pure LLM choice.
    "OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE": "",
    "OUROBOROS_WEBSEARCH_MODEL": "",
    # web_search backend pin: auto (default OpenAI-first cascade) | ddgs (pure
    # retrieval, no second LLM — for fixed-model runs) | openai | openrouter | anthropic
    # | deepseek (DeepSeek's Search API) | plugin:<skill> (search_sources); the last two explicit only, never in auto.
    "OUROBOROS_WEBSEARCH_BACKEND": "auto",
    "OUROBOROS_WEBSEARCH_APPROVAL": None,
    # Main-loop OpenRouter server web-search tool. Off by default: provider-
    # specific capability, not a core provider-independence requirement.
    "OUROBOROS_MAIN_WEB_SEARCH": "off",
    "OUROBOROS_MAIN_WEB_SEARCH_ENGINE": "auto",
    "OUROBOROS_MAIN_WEB_SEARCH_MAX_TOTAL_RESULTS": 10,
    # OpenRouter provider routing: "" (off) | resilience (same-model failover, cache-warm)
    # | repro (pin, no failover — fixed-model runs) | a raw JSON `provider` object.
    "OUROBOROS_OR_PROVIDER": "",
    # search_code total wall-clock budget (seconds) bounding the rg walk + the fallback walk.
    "OUROBOROS_SEARCH_CODE_WALL_SEC": "45",
    # NOTE: OUROBOROS_OBSERVABILITY_KEEP_RAW (writes UNREDACTED secret-bearing payloads to
    # disk) is intentionally NOT a settings/UI carrier — it is an env-only operator debug
    # override so a self-change or non-owner save can never enable secret logging.
    # Configured task-actor SSOT and, since the review pool, the ONE reviewer
    # configuration surface too (rows marked review_eligible); "" = bounded
    # legacy/undecided read. The former review-lane keys are RETIRED (see
    # REVIEW_POOL_MIGRATED_SETTING_KEYS) and migrate into this catalog on read.
    "OUROBOROS_SUBAGENTS": "",
    "OUROBOROS_SUBAGENTS_MODE": "auto",
    # INSTALL-TIME facts: the agent-preset generation this install received, and WHEN onboarding last completed
    # and by which client attempt (recorded on EVERY completion), "on" when its Consciousness switch was left on and
    # the page its Start was pressed on (a first state is born with both). Endpoint-authored and disk-only — see ENDPOINT_AUTHORED_SETTINGS.
    "OUROBOROS_SUBSCRIPTION_PRESET_VERSION": "",
    "OUROBOROS_SUBAGENT_PRESET_RECEIPT": "",
    "OUROBOROS_ONBOARDING_COMPLETED_AT": "",
    "OUROBOROS_ONBOARDING_ATTEMPT_ID": "",
    "OUROBOROS_ONBOARDING_CONSCIOUSNESS": "",
    "OUROBOROS_ONBOARDING_SURFACE": "",
    "OUROBOROS_ONBOARDING_RESET_STARTERS": "",  # the first completed setup's choice, bound to its Reset
    # Auto-grant manifest requests when recording acceptance through a grant-issuing lifecycle action.
    "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS": "true",
    # Trust of the built-in source while no source list is saved (its derived row): true installs the bundled
    # skills with basis trusted (exact bytes only; any edit leaves the release), false reviews them like a
    # review-each source. A saved list's built-in row decides instead (skill_builtin.builtin_trust).
    "OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS": "true",
    # Agent-requested restarts drain running tasks first: while any RUNNING
    # task still heartbeats, the restart waits up to this many seconds before
    # proceeding fail-closed (0 = no drain, restart immediately).
    "OUROBOROS_RESTART_DRAIN_MAX_SEC": 120,
    # Runtime mode: light | advanced | pro; pro still requires review gates.
    "OUROBOROS_RUNTIME_MODE": "advanced",
    # Context mode: nano | low | max, the owner-only working-context size (BIBLE P1: the agent cannot lower it).
    # Shipped default for brand-new installs without settings.json is low (existing unauthored documents keep max via
    # settings_scales.EXISTING_DOCUMENT_DEFAULTS). max: memory under no mode target; low: memory held under the 250k
    # target; nano: the same under 85k with a tool selection; the Body Map rides every mode. It never changes the model
    # or reasoning effort; the reply follows the route window (context_budget.reply_allowance_tokens: Nano floor 8,192).
    "OUROBOROS_CONTEXT_MODE": "low",
    # One-window compatibility tombstone for the retired persistent auto-Low mechanism.
    # It never sizes or routes context and no runtime writer may set it true.  An explicit
    # false still distinguishes owner-authored Low from a bare forwarded env Low for P3.
    "OUROBOROS_CONTEXT_MODE_AUTO_LOW": "false",
    # Optional comma-separated built-in tool names or skill names whose call schemas are loaded
    # from task start in Low/Max (effective next task start; Nano keeps its compact seed).
    "OUROBOROS_STANDING_TOOLS": "",
    # Optional extra user-managed skills checkout; Ouroboros never clones/pulls it.
    "OUROBOROS_SKILLS_REPO_PATH": "",
    "OUROBOROS_SKILLS_REPO_NAME": "",  # display name only; never selects or trusts a folder
    "OUROBOROS_CLAWHUB_REGISTRY_URL": "https://clawhub.ai/api/v1",
    "OUROBOROS_HUB_CATALOG_URL": "https://raw.githubusercontent.com/razzant/OuroborosHub/main/catalog.json",
    # JSON source rows: {id, name, kind, url|path, ref|commit, part, trust, confirmed}; builds may add managed: true.
    # Blank: skill_sources.derived_sources uses the keys above and OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS.
    "OUROBOROS_SKILL_SOURCES": "",
    "OUROBOROS_SKILL_SOURCE_SUGGESTIONS": "",  # a build's Add source offers: [{name, url, ref|commit, path, about}]
    # Starter catalog ids install once; absent/"" uses recommended built-in/Official (skill_starter.default_starter_ids).
    # An explicit [] means none; the first-enable choice never overrides an owner's Off.
    "OUROBOROS_STARTER_SKILLS": "",
    "OUROBOROS_STARTER_SKILLS_TURN_ON": "true",
    "MCP_ENABLED": False,
    "MCP_SERVERS": [],
    "MCP_TOOL_TIMEOUT_SEC": 60,
    "OUROBOROS_TASK_REVIEW_MODE": "auto",
    # LLM safety-supervisor coverage (owner-only, like runtime/context mode):
    #   full  — LLM check on POLICY_CHECK + conditional shell. An existing settings.json without the key keeps it
    #           (settings_scales.EXISTING_DOCUMENT_DEFAULTS); a text outside the three words reads it too.
    #   light (shipped for a new install's owner work; my own life ships full) — LLM check ONLY on POLICY_CHECK
    #           integration tools; POLICY_CHECK_CONDITIONAL shell/verify fall to the deterministic whitelist +
    #           registry guards (no LLM).
    #   off   — no LLM safety calls at all; the deterministic registry sandbox, protected-path
    #           policy and light-mode guards STAY ON. Every non-full mode audits durably.
    "OUROBOROS_SAFETY_MODE": "light",
    "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full",
    "OUROBOROS_MODEL_SAFETY": "",
    "OUROBOROS_MODEL_SAFETY_RECHECK": "",
    "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT": "",
    "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING": "",
    "OUROBOROS_SAFETY_OWNER_RULES": "",
    # Safety-supervisor LLM call shaping (v6.54.3 parse-bug fix): a tight output
    # budget + no reasoning keeps the light model from spending its whole budget on
    # hidden reasoning and returning a 1-token/empty body that fails JSON parse and
    # then fail-closed blocks a benign command. Registered numeric SSOT (no inline literals).
    "OUROBOROS_SAFETY_MAX_TOKENS": 2000,
    "OUROBOROS_SAFETY_CALL_TIMEOUT_SEC": 60,
    # v6.54.3 transport-timeout SSOT (deadline package D). web_search: 480 is one
    # provider-attempt bound; the ToolEntry envelope derives the configured paid
    # cascade. LLM no_proxy: 2700 leaves room for long silent reasoning without
    # pinning a worker on a dead socket.
    "OUROBOROS_WEBSEARCH_TIMEOUT_SEC": 480,
    "OUROBOROS_LLM_TRANSPORT_READ_TIMEOUT_SEC": 2700,
    # Shared paid-review-cycle cap (SSOT + per-gate meaning: ouroboros/review_cycles.py):
    # STRING "N"|"unlimited": paid result/commit/skill waves (plan asks stand outside it); final feedback still permits author response. Explicit task-local author limits and free identical-material replay remain separate.
    "OUROBOROS_REVIEW_MAX_CYCLES": "2",
    # Prompt-cache TTL, one honest GLOBAL override (owner decision 2026-08-08, batch #2 Q2=A): applied to
    # EVERY cache_control breakpoint on the Anthropic-normalizing family (direct, OpenRouter anthropic/, the
    # generic compatible lane) — main loop, review lanes, safety supervisor alike — at the ONE send-time
    # finalizer (llm._normalize_payload_cache_ttl). 'default' = bare markers (provider default 5m tier); '5m'/'1h'
    # = the explicit Anthropic ephemeral tiers (pricing uses only applicable catalog rates). Other
    # wire formats are a NO-OP (Gemini documents no ttl field — the v5.30.0 outage class).
    "OUROBOROS_PROMPT_CACHE_TTL": "1h",
    # Main's primary TASK is independent of the helper corridor MIN <= MAX.
    # Projects copy these once; explicit reviewer-row pins retain their precedence.
    "OUROBOROS_EFFORT_MIN": "low",
    "OUROBOROS_EFFORT_TASK": "medium",
    "OUROBOROS_EFFORT_MAX": "high",
    "OUROBOROS_RETURN_REASONING": True,
    "OUROBOROS_REASONING_SUMMARY": "auto",
    "GITHUB_TOKEN": "",
    "GITHUB_REPO": "",
    # Local model (llama-cpp-python server)
    "LOCAL_MODEL_SOURCE": "",
    "LOCAL_MODEL_FILENAME": "",
    "LOCAL_MODEL_PORT": 8766,
    # -1: every layer where the runtime reports a GPU, else the processor (local_model_launch.served_gpu_layers).
    "LOCAL_MODEL_N_GPU_LAYERS": -1,
    # 80,000: the memory guard keeps 20,000 for memory beside work and the reply (owner, 29.11.2026).
    "LOCAL_MODEL_CONTEXT_LENGTH": 80000,
    "LOCAL_MODEL_CHAT_FORMAT": "",
    "USE_LOCAL_MAIN": False,
    "USE_LOCAL_HEAVY": False,
    "USE_LOCAL_LIGHT": False,
    "USE_LOCAL_CONSCIOUSNESS": False,
    "USE_LOCAL_FALLBACK": False,
    "OUROBOROS_FILE_BROWSER_DEFAULT": "",
    # Attempt ceiling (1..2) for each candidate in the cross-model fallback walk.
    "OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL": 1,
    "OUROBOROS_RETURN_AFTER_OVERLOAD": False,
    # Delegated subagents. NARROW key, read ONLY by the subagent scheduler; deliberately absent from
    # provider_models.MODEL_SETTING_KEYS (see ARCHITECTURE "Delegated subagents"). Empty = delegation off AND
    # undecided (Settings' Subagents section offers the connected-subscription default); the literal `off` =
    # delegation off because the owner said so.
    "OUROBOROS_SUBAGENT_HARNESS": "",
    # Optional Delegation account pin (D-U5): a credential-profile id sent as `credentialProfileId`; empty = engine
    # rotation pool (D28; presets never author it). Read ONLY by get_subagent_harness -> DelegationRoute.profile_id.
    "OUROBOROS_SUBAGENT_PROFILE": "",
}


# Setting keys a release DELETED. `load_settings` keeps unrecognized keys so a rename never destroys
# an owner customization — which would otherwise leave a removed key living in data/settings.json
# forever, still served by GET /api/settings. Retiring a key is a decision; its ghost is not.
RETIRED_SETTING_KEYS: tuple[str, ...] = (
    # Retired with ouroboros/fallback_cooldown.py (owner 2026-12-10 3A): vendor Retry-After
    # and Claudexor's AccountObservationLedger replace the worker-local 120s cooldown timer.
    "OUROBOROS_FALLBACK_COOLDOWN_ENABLED",
    "OUROBOROS_FALLBACK_COOLDOWN_SEC",
    "OUROBOROS_GENERATIVE_PROBE",
    "OUROBOROS_GENERATIVE_PROBE_CHARS",
    # v6.87.7: the depth cap conflated how DEEP delegation nests with how STRONG a descendant is.
    "OUROBOROS_SUBAGENT_CAPABILITY_DEPTH_LIMIT",
    # The acceptance improvement-pass and plan-swarm knobs are retired (the cap bounds result/commit/skill waves).
    "OUROBOROS_ACCEPTANCE_MAX_IMPROVEMENT_PASSES",
    # Blocking left the product: consumed before the purge (config.normalize_settings_raw), so the generic notice never
    # names it; an install that had Blocking hears it once in its own words (upgrade_notices.review_enforcement_notice).
    "OUROBOROS_REVIEW_ENFORCEMENT",
    "OUROBOROS_PLAN_TASK_SWARM_TIMEOUT_SEC",
    "OUROBOROS_PLAN_TASK_SWARM_MAX_WAIT_SEC",
    "OUROBOROS_PLAN_TASK_SWARM_HEARTBEAT_STALE_SEC",
    # ABI 7.0 (owner Q10=A): the P3 scope-review floor key is REMOVED, not merely
    # enforcement-inert. Deprecated + inert since v6.80.0 (applicability follows the
    # owner-only OUROBOROS_CONTEXT_MODE); the whole surface — key, owner endpoint,
    # guards, SAFETY clause — is retired in the 7.0 ABI window.
    "OUROBOROS_SCOPE_REVIEW_FLOOR",
    # ABI 7.0 (ABI-10, owner 5.4=A): the reviewer comma-lists and the phase-5
    # per-row/advisory route envs are retired as SETTINGS keys — the structured
    # OUROBOROS_REVIEWER_SLOTS became the one configuration surface (retired below, PR-3). An install
    # that carried only comma keys gets the shipped default panel (the RC
    # auditor names this migration explicitly). The ENV spellings of the two
    # comma model lists live on as the derived runtime projection for the
    # API-pinned surfaces, never as a settings surface.
    "OUROBOROS_REVIEW_MODELS",
    "OUROBOROS_SCOPE_REVIEW_MODELS",
    "OUROBOROS_SCOPE_REVIEW_MODEL",
    "OUROBOROS_REVIEW_ROUTES",
    "OUROBOROS_SCOPE_REVIEW_ROUTES",
    "OUROBOROS_ADVISORY_REVIEW_ROUTE",
    # CPL4-C22 (owner 7A): the observability retention knob was parsed,
    # clamped and reported while deleting nothing — a documented no-op is a
    # misleading operator surface. Manifests/blobs stay preserved
    # indefinitely BY CONTRACT; the knob is gone, not honored.
    "OUROBOROS_OBSERVABILITY_RETENTION_DAYS",
    # ABI 7.0 (D04, owner 1B): the flat wall-clock pair. The activity model replaced
    # them long ago: OUROBOROS_TASK_ABS_CEILING_SEC is the optional lifetime stop, and
    # OUROBOROS_TASK_IDLE_TIMEOUT_SEC now only dates silence for attention (#1376). They
    # were then kept as typed no-ops that a settings save reported
    # as "retired" and a non-default value merely logged. A knob the UI accepts, the
    # status line renders and nothing obeys is the misleading-surface class; the 7.0 ABI
    # window deletes it rather than carrying the ghost another minor.
    "OUROBOROS_SOFT_TIMEOUT_SEC",
    "OUROBOROS_HARD_TIMEOUT_SEC",
    "OUROBOROS_REVIEW_NATIVE_MAX_ROUNDS",  # execution retains deadline and ledger limits
    # Serialized characters are diagnostic, never a native-review admission limit.
    # Retire every stored value without inferring whether it was owner-selected.
    "OUROBOROS_REVIEW_NATIVE_MAX_TRANSCRIPT_CHARS",
    "OUROBOROS_BG_MAX_ROUNDS",  # a wake is an ordinary Main turn: the per-task cost cap (+ any OUROBOROS_MAX_ROUNDS) bounds it
    # #1748 (owner 11 Oct: facts, no advice): the periodic [PACING] note it timed is gone; elapsed time,
    # rounds and cost ride every round's facts line, so no cadence is left to set.
    "OUROBOROS_PACING_INTERVAL_SEC",
    # The effort range: evolution tasks and consciousness wakes start at its top (EFFORT_RANGE_RETIRED_SETTING_KEYS).
    "OUROBOROS_EFFORT_EVOLUTION", "OUROBOROS_EFFORT_CONSCIOUSNESS",
    # Review pool (PR-3): the review lanes and their surface keys. MIGRATED, not dropped:
    # ``review_pool_migration`` runs at the read seam BEFORE this purge and turns what the
    # lanes executed into reviewer rows of OUROBOROS_SUBAGENTS; only a document the migration
    # could not finish, or a stray effort key without lanes, reaches the retired-key notice.
    "OUROBOROS_REVIEWER_SLOTS",
    "OUROBOROS_EFFORT_REVIEW",
    "OUROBOROS_EFFORT_SCOPE_REVIEW",
    "OUROBOROS_EFFORT_DEEP_SELF_REVIEW",
    "OUROBOROS_MODEL_DEEP_SELF_REVIEW",
    # Task acceptance folded into review_change(subject="result"): its launch floor and default reserve are gone (a
    # budget profile's reserve_finalization_pct still applies; a review is bounded by the deadline less the grace).
    "OUROBOROS_ACCEPTANCE_REVIEW_EST_SEC",
    "OUROBOROS_ACCEPTANCE_RESERVE_PCT",
    "OUROBOROS_UPDATE_LETTER_TIMEOUT_SEC",  # #2389: the description is ordinary Main work; no host one-shot to bound
    # Its remaining/4 floor outlived the quarter-window planning wait it scaled: a plan ask is refused
    # only by a spent deadline (less the finalization reserve), budget or Stop.
    "OUROBOROS_PLAN_TASK_DEADLINE_MIN_SEC",
    "OUROBOROS_PER_CALL_TIMEOUT_CEILING_SEC",  # owner 3A; 30 Oct: await waits its ask, silence its window
    # pool-capacity WP5: delegate_wait is a sleep on runs (the body observes them); no window holds a slot.
    "OUROBOROS_DELEGATE_WAIT_SEC", "OUROBOROS_DELEGATE_WAIT_MAX_SEC",
    "OUROBOROS_MODEL_SLOT_MAX_WAIT_SEC",  # owner 13 Nov: a send waits in the install's own queue with no clock of its own
    # Retired global processing tier (owner 8 Dec 2026): Main's tier is the root for following roles; a valid value
    # fills only the per-role tiers the role map leaves blank (model_slots.migrate_retired_processing_preference).
    "OUROBOROS_PROCESSING_PREFERENCE",
)


# ABI 7.0 (ABI-10) classification INSIDE RETIRED_SETTING_KEYS: the reviewer
# comma-list / phase-5 route keys whose migration is "move the config to the
# structured OUROBOROS_REVIEWER_SLOTS BEFORE the upgrade" (an install carrying
# only comma keys gets the shipped default panel). The RC auditor
# (scripts/rc_audit.py) snaps this list at execution time instead of hardcoding
# it; membership in RETIRED_SETTING_KEYS is pinned by the auditor at runtime
# (fail-closed) and by tests/test_rc_audit_fixture_suite.py.
RETIRED_COMMA_LIST_SETTING_KEYS: tuple[str, ...] = (
    "OUROBOROS_REVIEW_MODELS",
    "OUROBOROS_SCOPE_REVIEW_MODELS",
    "OUROBOROS_SCOPE_REVIEW_MODEL",
    "OUROBOROS_REVIEW_ROUTES",
    "OUROBOROS_SCOPE_REVIEW_ROUTES",
    "OUROBOROS_ADVISORY_REVIEW_ROUTE",
)


# The third classification INSIDE RETIRED_SETTING_KEYS (review pool, PR-3): the former
# review-lane keys. Their migration is AUTOMATIC — the read seam
# (``review_pool_migration.migrate_review_lanes``) turns what the lanes executed into
# reviewer rows of OUROBOROS_SUBAGENTS before the purge — so the RC auditor reports them as
# a note ("migrated on load; no action required"), never as an incompatibility; membership
# in RETIRED_SETTING_KEYS is pinned fail-closed by the auditor and its fixture suite.
REVIEW_POOL_MIGRATED_SETTING_KEYS: tuple[str, ...] = (
    "OUROBOROS_REVIEWER_SLOTS",
    "OUROBOROS_EFFORT_REVIEW",
    "OUROBOROS_EFFORT_SCOPE_REVIEW",
    "OUROBOROS_EFFORT_DEEP_SELF_REVIEW",
    "OUROBOROS_MODEL_DEEP_SELF_REVIEW",
)
# The fourth classification: the role effort keys the owner's effort range replaced. No value is carried
# (evolution and consciousness start at OUROBOROS_EFFORT_MAX): the RC auditor reports a stored one as a note.
EFFORT_RANGE_RETIRED_SETTING_KEYS: tuple[str, ...] = ("OUROBOROS_EFFORT_EVOLUTION", "OUROBOROS_EFFORT_CONSCIOUSNESS")
# The one sentence every surface uses for that class (the RC auditor's check text
# and the settings read seam share it, so the two never describe the migration differently).
REVIEW_POOL_MIGRATION_CLASS_LINE = (
    "the review lanes are migrated on load into the review pool — reviewer rows of the "
    "subagent catalog (OUROBOROS_SUBAGENTS, Settings → Agents); no action required"
)


# The second classification INSIDE RETIRED_SETTING_KEYS: retired keys whose SUCCESSOR SETTING
# this retirement table states, so the first-boot notice can name it instead of telling the
# owner there is none. Membership is a decision recorded HERE, next to the retirement it
# explains — a retired key is absent from this map when the table names no successor for it
# (the knob's effect became fixed behavior, or the replacement is a surface rather than a
# setting), and the notice then stays neutral instead of claiming either. The pair below is
# stated twice over: by the comment above the keys in the tuple, and by the ABI-5/D04 rows in
# docs/ARCHITECTURE.md. A key whose value the read seam CONSUMES before the purge normally never
# reaches the notice (`OUROBOROS_ACCEPTANCE_MAX_IMPROVEMENT_PASSES` -> `OUROBOROS_REVIEW_MAX_CYCLES`:
# no loss to report, so no entry). The review-lane keys are the exception that DOES belong
# here: their migration can finish later (an error outcome keeps them until the owner's catalog
# save) and a stray effort key can survive without lanes, so the notice must name their successor.
RETIRED_SETTING_SUCCESSORS: dict[str, tuple[str, ...]] = {
    # The flat wall-clock pair was superseded by the activity model.
    **{key: ("OUROBOROS_TASK_IDLE_TIMEOUT_SEC", "OUROBOROS_TASK_ABS_CEILING_SEC")
       for key in ("OUROBOROS_SOFT_TIMEOUT_SEC", "OUROBOROS_HARD_TIMEOUT_SEC")},
    # The review lanes and their surface keys became rows of the subagent catalog.
    **{key: ("OUROBOROS_SUBAGENTS",) for key in REVIEW_POOL_MIGRATED_SETTING_KEYS},
    # Evolution tasks and consciousness wakes start at the top of the owner's effort range.
    **{key: ("OUROBOROS_EFFORT_MAX",) for key in EFFORT_RANGE_RETIRED_SETTING_KEYS},
    "OUROBOROS_PER_CALL_TIMEOUT_CEILING_SEC": ("OUROBOROS_TOOL_TIMEOUT_SEC", "OUROBOROS_TASK_IDLE_TIMEOUT_SEC"),
    "OUROBOROS_PROCESSING_PREFERENCE": ("OUROBOROS_MODEL_PROCESSING_PREFERENCES",),
}


def retired_setting_keys_notice(dropped: tuple[str, ...]) -> str:
    """THE sentence every surface says about retired keys found in the owner's document.

    Read by the settings read seam (``config.normalize_settings_raw``, the once-per-process
    log line) and by the boot-time owner chat notice (``server_maintenance``), so the log
    and the chat never describe the same loss differently. It names every dropped key,
    says they are NOT honored, and states what replaced them from the tables above: the
    reviewer comma-lists by the review pool (reviewer rows of the subagent catalog — the
    migration notice says which rows run), the successor map by its named settings, and
    the rest as removed without a successor.
    """
    return " ".join(part["template"].format(**part["values"]) for part in retired_setting_keys_parts(dropped))


def retired_setting_keys_parts(dropped: tuple[str, ...]) -> list[dict]:
    """The settings log and the owner's notice share these words; names of keys are literal."""
    comma = [k for k in dropped if k in RETIRED_COMMA_LIST_SETTING_KEYS]
    clauses: list[tuple[str, dict]] = []
    if comma:
        clauses.append((
            "the reviewer comma-lists ({keys}) are replaced by the review pool — the rows of the "
            "subagent catalog marked Reviewer (OUROBOROS_SUBAGENTS, Settings → Agents); an install "
            "that carried only the comma keys runs the shipped default reviewer rows", {"keys": ", ".join(comma)}))
    if named := [k for k in dropped if k in RETIRED_SETTING_SUCCESSORS]:
        clauses.append(("the retirement table names a successor setting: {keys}", {"keys": "; ".join(
            "%s -> %s" % (k, ", ".join(RETIRED_SETTING_SUCCESSORS[k])) for k in named)}))
    if rest := [k for k in dropped if k not in comma and k not in named]:
        clauses.append((
            "the retirement table names no successor setting for {keys}: they are "
            "removed, not honored — see the release notes for what, if anything, "
            "replaced them", {"keys": ", ".join(rest)}))
    head = "retired key(s) {keys} are present in the settings document and are NOT honored;"
    return [{"template": head if clauses else head + " ", "values": {"keys": ", ".join(dropped)}}, *(
        {"template": text + (";" if i + 1 < len(clauses) else ""), "values": values}
        for i, (text, values) in enumerate(clauses)
    )]


# The same keys from the other side: load_settings overlays env onto disk-ABSENT keys, so without this an
# ordinary load->save round-trip in a process whose env says low/off would launder that value onto disk
# unauthorised — or, once the guard reads disk, raise a PermissionError nobody authored. Owner endpoints
# write BOTH disk and env, so the owner path is unaffected. Keep-running is consent: absent means not asked yet.
_DISK_AUTHORED_SETTINGS = ("OUROBOROS_CONTEXT_MODE", "OUROBOROS_CONTEXT_MODE_AUTO_LOW", "OUROBOROS_SAFETY_MODE",
                          "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "OUROBOROS_SAFETY_OWNER_RULES",
                          "OUROBOROS_MODEL_SAFETY", "OUROBOROS_MODEL_SAFETY_RECHECK",
                          "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT", "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING",
                          "OUROBOROS_DESKTOP_KEEP_RUNNING", "OUROBOROS_MONTHLY_BUDGET_USD")

# ENDPOINT-AUTHORED, DISK-ONLY: install-time facts POST /api/onboarding/complete alone writes, and the Main chat's own
# model and tier (composer), plus the routing profile (model-routing) and the skill search recipients the owner
# confirmed as they saved the Source (search_sources). The ratchets above are
# disk-authored yet DO project once the file carries them; these never leave disk in EITHER direction — an env timestamp alone closed the onboarding window on a fresh install, and an env marker was then persisted by a save.
# Each trusted engine's silent period is one too: its own endpoint alone writes it (remote_session_policy). So are the
# three facts of a monthly sum: the save of the sum writes them (owner_settings.settle_month), a posted value is ignored.
ENDPOINT_AUTHORED_SETTINGS = frozenset({"OUROBOROS_SUBSCRIPTION_PRESET_VERSION", "OUROBOROS_SUBAGENT_PRESET_RECEIPT",
                                        "OUROBOROS_ONBOARDING_COMPLETED_AT", "OUROBOROS_ONBOARDING_ATTEMPT_ID",
                                        "OUROBOROS_ONBOARDING_CONSCIOUSNESS", "OUROBOROS_ONBOARDING_SURFACE",
                                        "OUROBOROS_ONBOARDING_RESET_STARTERS",
                                        "OUROBOROS_MAIN_CHAT_MODEL", "OUROBOROS_MAIN_CHAT_PROCESSING",
                                        "OUROBOROS_MAIN_CHAT_RULES", "OUROBOROS_MODEL_ROUTING",
                                        "OUROBOROS_WEBSEARCH_APPROVAL", "OUROBOROS_ENGINE_SILENT_PERIODS",
                                        "OUROBOROS_BUDGET_TIMEZONE", "OUROBOROS_MONTHLY_BUDGET_SINCE",
                                        "OUROBOROS_MONTHLY_BUDGET_RAISED_AT"})
# ENDPOINT-WRITTEN, PROJECTED: one endpoint owns the write (the generic save skips the key and names the writer in
# `ignored_keys`, so a language change always creates the memory header, fires the hooks and broadcasts), yet the value
# projects to the environment like any setting: a restart, the worker and the Telegram bridge read it (the disk-only set above lost it).
# A disk-only key above may also name its writer here; it stays disk-only (the silent periods).
ENDPOINT_WRITTEN_SETTINGS = frozenset({"OUROBOROS_UI_LANGUAGE", "OUROBOROS_ENGINE_SILENT_PERIODS"})
ENDPOINT_WRITERS = {"OUROBOROS_UI_LANGUAGE": "POST /api/ui/i18n/language",
                    "OUROBOROS_ENGINE_SILENT_PERIODS": "POST /api/engine-connections/{name}/silent-period"}


# Settings keys deliberately NOT projected into the environment. Everything else in SETTINGS_DEFAULTS IS
# exported, by derivation rather than a parallel hand-kept list: such a list drifts silently and the failure
# is invisible — settings accept the key, the UI shows it saved, and the consumer goes on reading os.environ
# and falling back to its hardcoded constant (OUROBOROS_SKILL_LIFECYCLE_TIMEOUT_SEC sat like that behind a
# hardcoded 1800). Deriving makes export the DEFAULT for a new key and an exclusion a decision written here.
SETTINGS_KEYS_NOT_EXPORTED_TO_ENV = frozenset({
    # Structured list value: `str(value)` is a Python repr no reader parses back, and every consumer already reads
    # it from the settings dict (mcp_client.parse_servers, gateway.mcp), never from the environment.
    "MCP_SERVERS",
    # The same for the API connection rows, whose keys would otherwise ride every child's environment.
    "OUROBOROS_CONNECTIONS",
    # And the remote engine rows (no secret, but the same structured list a child never needs).
    "OUROBOROS_ENGINE_CONNECTIONS",
    # The subagent catalog: its readers take the document or the task's snapshot (``settings_integrity.
    # runtime_catalog_settings``), and a copy of its rows' free text outgrows one environment entry (Linux execve: 32
    # pages; Windows documents 32,767 characters per variable). An operator's own variable stays input for a document
    # that sets none; ``note_proposal_projection`` retires the mirror an earlier projection left.
    "OUROBOROS_SUBAGENTS",
    # ENV IS THE AUTHORITY for the bind host, not settings. `ouroboros server --host 0.0.0.0` puts the choice in
    # the environment, and both consumers (server.main, server_control.restart_current_process) deliberately read
    # env BEFORE settings. Exporting this key stamped the settings value — usually the shipped 127.0.0.1 default,
    # which no owner authored — back over that environment, so the operator's LAN-reachable server silently became
    # loopback at the first self-restart. A default standing in for an absent key is not a decision.
    "OUROBOROS_SERVER_HOST",
    # Read once per server generation (server_web.ServedUI.apply). An exported copy outlives the choice it
    # copied: the desktop launcher keeps its environment across Restart, so clearing a saved directory or
    # `none` would come back from that stale copy. The environment stays an operator's input for an ABSENT key.
    "OUROBOROS_UI_DIR",
    # No money gate reads a month from an environment (``settings_setup_contract._saved_limits``), and an installation of
    # its own started from here would show a limit that none of its gates knows.
    "OUROBOROS_MONTHLY_BUDGET_USD",
}) | ENDPOINT_AUTHORED_SETTINGS  # disk-only in BOTH directions (never read from env, never exported to it)

GITHUB_LOCAL_REVISION = "_github_local_revision"  # a new decision even when automatic pushes are already off

# These explicit clears differ from legacy whole-form blanks that inherit launch input.
EXPLICIT_BLANKS_KEY = "_explicit_blank_settings"
EXPLICIT_BLANK_KEYS = frozenset({"OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE", "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE",
                                 "OPENAI_BASE_URL", "OUROBOROS_WEBSEARCH_MODEL", "OUROBOROS_STANDING_TOOLS",
                                 "OUROBOROS_EXTRA_CA_BUNDLE", "LOCAL_MODEL_CHAT_FORMAT",
                                 "OUROBOROS_SKILLS_REPO_PATH", "OUROBOROS_SKILLS_REPO_NAME",
                                 "OUROBOROS_SUBAGENT_WORKTREE_ROOT", "OUROBOROS_SUBAGENT_PROJECTS_ROOT"})


def explicit_blank_choices(document: dict) -> set[str]:
    """Ignore unknown markers and choices with no matching blank in the document."""
    saved = document.get(EXPLICIT_BLANKS_KEY)
    return {key for key in EXPLICIT_BLANK_KEYS if key in saved and document.get(key) == ""} if isinstance(saved, list) else set()


def store_explicit_blanks(document: dict, choices: set[str]) -> None:
    if choices:
        document[EXPLICIT_BLANKS_KEY] = sorted(choices)
    else:
        document.pop(EXPLICIT_BLANKS_KEY, None)


# A SAVED value of these keys, blank included, is the owner's choice and wins over the environment; an
# ABSENT key leaves the choice to the environment (a deployment's OUROBOROS_UI_DIR=none). A merged write
# carries every key the read produced, so it must not author an absent key with the value the environment
# or the default gave it: one unrelated Settings save would otherwise freeze the operator's choice on disk.
SAVED_CHOICE_SETTINGS = frozenset({"GITHUB_REPO", "OUROBOROS_UI_DIR", "OUROBOROS_MAX_WORKERS", "OUROBOROS_MODEL_MAX_CONCURRENCY",
                                   "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT", "OUROBOROS_BG_WAKEUP_MAX"})


def legacy_github_blank(document: dict) -> bool:
    """Older whole-form saves wrote the shipped blank without asking about a code copy."""
    return ("GITHUB_REPO" in document and not str(document["GITHUB_REPO"] or "").strip()
            and not document.get(GITHUB_LOCAL_REVISION))


def unauthored_saved_choices(prepared, stored, authored=()) -> frozenset:
    """Only the writer's explicit authorship can create a saved choice. Merged reads may contain defaults
    or environment values; equality with either is not evidence of intent. Existing saved values survive."""
    stored = stored if isinstance(stored, dict) else {}
    return frozenset(key for key in SAVED_CHOICE_SETTINGS - set(authored) if key in prepared
                     and (key not in stored or key == "GITHUB_REPO" and legacy_github_blank(stored)))


def settings_env_keys() -> list:
    """Settings keys projected into os.environ, derived from SETTINGS_DEFAULTS."""
    return [k for k in SETTINGS_DEFAULTS if k not in SETTINGS_KEYS_NOT_EXPORTED_TO_ENV]
