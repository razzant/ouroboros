# 7. Configuration (ouroboros/config.py)

All my settings: routes, models by role, reviewers, context mode, limits, paths. Each has one home and a default, shown here from `config.SETTINGS_DEFAULTS`.

Where settings are kept, how a value is chosen and which key a call uses: §7.1.

### The model of a role that nobody chose

For Main, Light and the fallbacks the host proposes models that fit the access an installation has. A saved role, even a blank one, and a variable of the launch that is not blank come before a proposal, so a new key replaces no chosen model. A blank saved in Settings means no fallback, or a Light that follows Main.

**A new key can still change who serves and is paid.** If my human adds an OpenRouter key only for web search, an unchosen Main, Light or fallback as a rule runs on it from then on. Choosing all three prevents it. And a chosen `openai/…` runs on OpenAI's own key only while no other provider is connected; once one is, it is as a rule a model of OpenRouter, even without a key there.

**Main on a subscription,** that is Claudexor or a membership of Kimi Code: an unchosen Light as a rule follows Main, and no paid fallback is proposed, whatever keys there are. This rule ends if my human ticks Local on this Main.

**Which models are proposed.** With OpenRouter, the shipped ones. With one direct provider alone (its own API with its own key), models of that provider. With several, with a compatible server or with the built-in model alone, as a rule Light follows Main and there is no fallback; with the first two my human also has to choose Main. If Main names a removed connection, no other key starts to pay for these roles; if a key is cleared or switched off, another key may.

**The box Local,** not the model's name, says where a model runs, because the id of a network model may itself end in ` (local)`. Only places that hold a plain text, such as a row of the catalog of helpers, read that ending as the built-in model.

**Consent to an engine on another computer** is given for each purpose. If Light or Safety follow Main there without it, their requests are refused before anything is sent (`remote_scope_unconfirmed`), and none moves to a paid route instead. A check of Safety then as a rule holds its action. My human consents on the engine's page, under Review what goes there.

Code: `server_runtime.py` (the proposals), `provider_models.py`, `model_slots.py` and `route_choice.py` (the box Local).

### Review pool

My reviewers are the rows of the catalog of helpers (`OUROBOROS_SUBAGENTS`) that are on and marked Reviewer in Settings → Agents. They review also while helpers are switched off. A task uses the catalog it took at its start. With no such row Main reviews alone. But a reviewer whose key is gone or whose account is spent stays in the pool, so a review may end without enough answers.

- **Effort:** the level in the model's name, else the one fixed on the row, else the one I order within the range of the room, else the top of that range. In Cyber Pro my order comes before the fixed one and may leave the range.
- **Delivery:** a reviewer reads the work with its own tools, unless its row says `packet`: then, except in `/review`, the host puts a text together, for models that cannot call tools. Only my human chooses this, never a failure. An answer already paid for in the other form no longer fits, so the next review may cost again. If all reviewers get packets, every review of a change ends `NOT_PERFORMED`.
- **Naming one:** I can name any row that is on, for example in `review_change(reviewers=[…])`. An unmarked one is heard but does not count, so outside Cyber Pro a review of a change, a result or a skill also needs one of the pool. A name that is off or unknown is refused.
- **Saving:** Settings asks before a save leaves helpers but no reviewer.

**Until a pool is saved,** I get three shipped models on OpenRouter, three seats on MiniMax, usually Main alone elsewhere. Copies of one model cost more for one opinion. Effort is fixed, usually `high`. Helpers usually include a generalist on Main, a scout on Light and shipped models. Proposed rows copy only Standard or Economy from a role. Fast and Ultrafast stay with the role.

Code: `reviewer_slot_config.py`, `subscription_install_presets.py` (the proposed rows), `subagent_runtime.py`.

### LLM output token budgets

The numbers are what a call asks for (§6.12 "How long a reply may be"). A maximum of the route lowers them. So does a known window, but not below 8,192.

| Surface | Output-token budget |
|---|---|
| `LLMClient.chat()`, if the caller names none | 65,536 |
| Main (`context_budget.py`) | 65,536; in Nano what the window leaves, at least 8,192; up to 131,072 or my human's own maximum where the route allows |
| Any call on the built-in model (`llm_local.py`) | at most a quarter of its confirmed window, 2,048 until confirmed |
| Pictures: `LLMClient.vision_query()`, `analyze_screenshot`, `vlm_query` | 32,768 |
| Memory drafts of Light (`consolidator.py`) | 16,384 |
| Translation of the interface (`ui_translation.py`) | 16,384 |
| Decision about an evolution cycle (`post_task_evolution.py`) | 65,536 |
| Text of the pull request for a published skill | 8,192 |
| Reading a review's verdict (`review_verdict_extraction.py`) | 8,192 |
| A check of Safety | `OUROBOROS_SAFETY_MAX_TOKENS` |
| A reviewer of a change, a result or a skill | `OUROBOROS_REVIEW_MAX_TOKENS` |
| A reviewer asked about a plan | 65,536 |
| The review of my whole system (`/review`) | 100,000 |
| Name of a work or Project (`project_naming.py`) | 256 |
| Test of a provider (`llm_probe.py`) | 16; OpenAI with a tool call 4,096; Kimi and Hopscotch's GLM 512 |

### Default settings

Defaults ship in `settings_defaults.py`; times are in seconds, money in US dollars. Settings refuses a number outside its range; the file, the launch and most of the API take it silently, usually as the nearest bound. `unset` and "Env" mark a value that comes only from the environment, `(migrated)`, `(none)` and `(retired)` a converted key of older versions. "My human only" means that nobody else changes the key outside Cyber Pro. Variables named `OUROBOROS_UI_PUBLIC_*` are shown to everyone who may use the interface, so no secret belongs there.

#### Keys and addresses of providers

| Key | Default | Meaning |
|---|---|---|
| OPENROUTER_API_KEY | "" | OpenRouter key |
| OPENAI_API_KEY | "" | OpenAI key |
| OPENAI_API_SURFACE | "" | `chat_completions` (blank) or `responses`, saved with the first key |
| OPENAI_BASE_URL | "" | Older address of a compatible server; gets `OPENAI_API_KEY`, if the address below is blank |
| OPENAI_COMPATIBLE_API_KEY | "" | Key for the next row's server |
| OPENAI_COMPATIBLE_BASE_URL | "" | OpenAI-compatible server; gets only its own key |
| OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED | "" | My human's consent to a private server that names no program and may drop history (§7.1) |
| OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE | "" | How long Ollama keeps a model loaded: `15m`, `30m` |
| CLOUDRU_FOUNDATION_MODELS_API_KEY | "" | Cloud.ru key |
| CLOUDRU_FOUNDATION_MODELS_BASE_URL | `https://foundation-models.api.cloud.ru/v1` | Its address |
| GIGACHAT_CREDENTIALS | "" | GigaChat key |
| GIGACHAT_USER | "" | Login, instead of the key |
| GIGACHAT_PASSWORD | "" | Its password |
| GIGACHAT_SCOPE | `GIGACHAT_API_PERS` | Which GigaChat API the key is for |
| GIGACHAT_BASE_URL | `https://api.giga.chat/v1` | Its address |
| GIGACHAT_VERIFY_SSL_CERTS | `true` | Checks its TLS certificate |
| GIGACHAT_PROFANITY_CHECK | "" | Its profanity check |
| GIGACHAT_ACCESS_TOKEN | unset | Temporary GigaChat token |
| ANTHROPIC_API_KEY | "" | Anthropic key |
| MINIMAX_API_KEY | "" | MiniMax key |
| MINIMAX_REGION | "" | `global_en` or `cn_zh`. Unset: the launch's, else `global_en`; cleared in Settings: `global_en` |
| DEEPSEEK_API_KEY | "" | Key for `deepseek::…` |
| ZAI_API_KEY | "" | Key for `zai::…` |
| ZAI_PLAN | "" | Who pays: `payg`, by use, or `coding`, the plan. Unset: the launch's, else `payg`; cleared in Settings: `payg` |
| AIMLAPI_API_KEY | "" | Key for `aimlapi::…` |
| OUROBOROS_CONNECTIONS | [] | Named API keys; a skill's grant for it covers the whole list |
| OUROBOROS_OR_PROVIDER | "" | Whom OpenRouter may use: `resilience` lets another provider take over, `repro` does not; `off` or JSON; an unreadable one stops sends there (§6.2) |
| OUROBOROS_EXTRA_CA_BUNDLE | "" | PEM file of more certificates to trust (§6.16) |

#### Engines, network, interface and updates

| Key | Default | Meaning |
|---|---|---|
| OUROBOROS_ENGINE_CONNECTIONS | [] | Claudexor engines on other computers (§6.9) |
| OUROBOROS_ENGINE_TRUST | "{}" | Store, host key and login my human confirmed; a change stops new work there |
| OUROBOROS_ENGINE_SILENT_PERIODS | "{}" | How long a new session there runs on after I fall silent: 15 minutes, or 1, 2, 4 hours |
| OUROBOROS_ENGINE_SCOPES | "[]" | Which roles may send content to which engine, checked before each upload; a room or work can have its own. Originals and recorded owner cuts require separate Media sharing (CLIENT_CONTRACT §13) |
| OUROBOROS_SUBAGENT_COMPUTERS | "{}" | Computer of a catalog row that uses Claudexor |
| OUROBOROS_NEW_SESSIONS_COMPUTER | "" | Where a helper's work through Claudexor runs if nothing else says it; never for reviewers |
| OUROBOROS_NETWORK_PASSWORD | "" | Password for everyone not on this computer; without it the server only warns |
| OUROBOROS_SERVER_HOST | 127.0.0.1 | Address to listen on, `0.0.0.0` for every network; from a restart |
| OUROBOROS_CLI_START_TIMEOUT | 90 | Env: wait of the command line for the app it opened |
| OUROBOROS_TRUST_NONLOCAL_BIND_WITHOUT_PASSWORD | unset | `1` lets Settings save a network address without a password; Cyber Pro allows it anyway |
| OUROBOROS_HOST_SERVICE_PORT | 8767 | Port of the Host Service, this computer only (§12) |
| OUROBOROS_MCP_PUBLIC_BASE | unset | My public address, for signing in to MCP servers |
| OUROBOROS_UI_DIR | "" | Interface to show: built in, `none`, or a trusted folder (§4) |
| OUROBOROS_FILE_BROWSER_DEFAULT | "" | The one folder of the file view; blank: the home folder, only from this computer |
| OUROBOROS_UI_LANGUAGE | "" | Language of the interface, a BCP-47 tag |
| OUROBOROS_UI_TRANSLATION_TIMEOUT_SEC | 120 | One batch of translation, 10–600 |
| OUROBOROS_UPDATE_CHANNEL | `stable` | `stable`, `qa` or `development` (§8) |
| OUROBOROS_MANAGED_UPDATE_FETCH_TIMEOUT_SEC | 300 | Fetching an update, 30–1,800 |
| OUROBOROS_RESCUE_GIT_TIMEOUT_SEC | 300 | Each Git process that saves unfinished work, 30–1,800 |
| OUROBOROS_DISABLE_MANAGED_UPDATES | unset | `1`: no start changes the version, no regular check for updates; an update my human asks for still runs |
| OUROBOROS_RESTART_DRAIN_MAX_SEC | 120 | How long my own restart waits for work, 0–1,800; my human's never waits |
| OUROBOROS_DESKTOP_KEEP_RUNNING | false | Consent that the app runs on when its window closes, on Windows and macOS |

#### Models of the roles and requests to them

| Key | Default | Meaning |
|---|---|---|
| OUROBOROS_MODEL | google/gemini-4-hydrogen | Main |
| OUROBOROS_MODEL_LIGHT | openai/gpt-6-luna | Small calls and memory drafts; blank follows Main |
| OUROBOROS_MODEL_VISION | "" | Looks at pictures; blank: Main or another of my models that can (§6.14) |
| OUROBOROS_MODEL_CONSCIOUSNESS | "" | My own life; blank follows Main |
| OUROBOROS_MODEL_SAFETY | (empty) | Checks actions; blank follows Light, then Main. The launch sets it only while no settings file exists. My human only; as a rule a save of Main or Light that would change the model of a blank Safety is refused |
| OUROBOROS_MODEL_SAFETY_RECHECK | (empty) | Second checker of flagged actions, never on an engine elsewhere; its verdict, if it gives one, replaces the first; blank is off as a rule. My human only |
| OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT | (empty) | Its account. My human only |
| OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING | (empty) | Its tier: `standard`, `fast`, `economy`. My human only |
| OUROBOROS_MODEL_FALLBACKS | openai/gpt-6.1-terra | Asked in this order when a model fails, as a rule for Safety too (§6.1), but unlike Safety's own model any save can change them |
| OUROBOROS_MODEL_ACCOUNTS | {} | Subscription account of each role; without one the engine chooses, but Safety takes that of the role it follows |
| OUROBOROS_MODEL_PROCESSING_PREFERENCES | {} | Price tier of each role; only Main can be set to `ultrafast` |
| OUROBOROS_PROCESSING_PREFERENCE | (retired) | The single tier, used where the map names none |
| OUROBOROS_MODEL_CONTEXT_WINDOWS | {} | My human's limit for each role's window, in tokens; 0 is Auto |
| OUROBOROS_MAIN_CHAT_MODEL | "" | New work in the Main chat; blank follows Main |
| OUROBOROS_MAIN_CHAT_PROCESSING | "" | Its tier; `ultrafast` ends if model, account or connection change |
| OUROBOROS_MAIN_CHAT_RULES | false | Whether routing rules choose the Main chat's model |
| OUROBOROS_MODEL_ROUTING | None | Those rules and the models skills may use; a consent holds for one recipient and the accepted files (`routing_policy.py`, §13) |
| OUROBOROS_MODEL_HEAVY | "" | Former role, read for old helpers |
| OUROBOROS_MODEL_DEEP_SELF_REVIEW | (migrated) | As a rule becomes a helper row for deep reviews |
| OUROBOROS_IMAGE_INPUT_MODE | auto | Pictures in my own work: `auto`, `inline`, `caption`, `off`; a tool that asks about one always sends it. The built-in model and GigaChat never get one |
| OUROBOROS_VISION_CAPTION_TIMEOUT_SEC | 90 | Automatic captions |
| OUROBOROS_MODEL_MAX_CONCURRENCY | "" | Requests at once to one model or local server; blank: 1 on a local one, else no limit (§6.16) |
| OUROBOROS_TRANSIENT_RETRY_MAX | 6 | Attempts on one model in a round; can only raise the caller's number (§6.12) |
| OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL | 1 | Attempts on each fallback, 1–2 |
| OUROBOROS_RETURN_AFTER_OVERLOAD | false | Try the primary once on a fresh round after a dated overload (§6.2) |
| OUROBOROS_SERVED_MODEL_REDOS | 2 | Repeats when another model answered, 0–5 |
| OUROBOROS_LLM_TRANSPORT_READ_TIMEOUT_SEC | 2700 | Longest silence of a model call, 60–7,200; Anthropic's own API has 120 (§6.12) |
| OUROBOROS_PROMPT_CACHE_TTL | 1h | Life of the prompt cache: `5m`, `1h`, `default` |
| OUROBOROS_RETURN_REASONING | true | Asks OpenRouter to return reasoning; the model thinks the same without it |
| OUROBOROS_REASONING_SUMMARY | auto | `auto` shows returned reasoning on the card, `off` hides it |
| OUROBOROS_PROJECT_NAMING_TIMEOUT_SEC | 60 | Naming a work or Project |
| OUROBOROS_PROJECT_NAMING_ASYNC_TIMEOUT_SEC | 8 | Wait for the name when a card becomes a Project |
| OUROBOROS_CLAUDE_MODEL_SOURCE | false | Claude Code may serve models; from the engine's next start, this computer only |
| OUROBOROS_CLAUDEXOR_QUOTA_REFRESH_TIMEOUT_SEC | 90 | Reading quotas or using a reset, 1–90 |
| OUROBOROS_CLAUDEXOR_HARNESS_INSTALL_TIMEOUT_SEC | 300 | How long Connect watches an installation; it goes on |

#### Context, access and effort

| Key | Default | Meaning |
|---|---|---|
| OUROBOROS_CONTEXT_MODE | low | `nano`, `low` or `max` (§6.6); an old file without it: `max`. My human only |
| OUROBOROS_CONTEXT_MODE_AUTO_LOW | false | Trace of older versions; a saved `low` without this `false` reads as `max` (`context_mode_compat.py`) |
| OUROBOROS_STANDING_TOOLS | "" | More tools in view from the start in Low and Max; gives no right to use them |
| OUROBOROS_RUNTIME_MODE | advanced | Access: `light`, `advanced`, `pro`, `cyber_pro` (§6.1); from a restart |
| OUROBOROS_EFFORT_TASK | medium | How hard I think |
| OUROBOROS_EFFORT_MIN | low | Lowest effort of helpers |
| OUROBOROS_EFFORT_MAX | high | Highest; a level fixed on a row or in a model's name, or in Cyber Pro one I ask for, counts outside both limits. Reviewers, evolution and wakes on Auto start here |
| OUROBOROS_EFFORT_REVIEW | (migrated) | Effort of old review seats |
| OUROBOROS_EFFORT_SCOPE_REVIEW | (migrated) | Effort of old scope reviewers |
| OUROBOROS_EFFORT_DEEP_SELF_REVIEW | (migrated) | Effort of a converted deep reviewer |

#### Work, helpers, time and money

| Key | Default | Meaning |
|---|---|---|
| OUROBOROS_MAX_WORKERS | "" | Tasks at once; chat turns, wakes and sleeping tasks do not count, one waiting for its model does; blank: memory decides |
| OUROBOROS_SUBAGENTS_MODE | auto | Handing out work in Main: `off`, `auto`, or `swarm`, which costs more (§6.3) |
| OUROBOROS_SUBAGENTS | "" | The catalog of helpers and reviewers (`configured_subagents.py`) |
| OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT | "" | Helpers of one root at once, as a rule; no root has more than 500 (`runtime_limits.py`) |
| OUROBOROS_MAX_SUBAGENT_DEPTH | 3 | Levels of helpers, 0–10; 0 allows none |
| OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS | "" | Whether new helpers may change files; blank follows Access |
| OUROBOROS_SUBAGENT_HARNESS | "" | Agent program of older versions; becomes a row |
| OUROBOROS_SUBAGENT_PROFILE | "" | Its account |
| OUROBOROS_HELPER_INPUT_RESERVE_BYTES | unset | Env: disk space kept free when files are copied for a helper |
| OUROBOROS_MAX_ROUNDS | unlimited | Most rounds of a task |
| OUROBOROS_TASK_ABS_CEILING_SEC | unlimited | Longest working time of a task; chat turns, pauses, sleep and waits for quota do not count |
| OUROBOROS_TASK_IDLE_TIMEOUT_SEC | 900 | Silence that draws attention (§5.1) |
| OUROBOROS_TOOL_TIMEOUT_SEC | 600 | One tool call; a tool's own longer time wins |
| OUROBOROS_FINALIZATION_GRACE_SEC | 120 | Time for a last answer, 0–300; 0 ends without one |
| OUROBOROS_DIRECT_TURN_STOP_WAIT_SEC | 2 | How long Stop waits for a chat round, 0–10 |
| OUROBOROS_SUPERVISOR_LIVENESS_DEADLINE_SEC | 90 | Silence of the supervisor before the watchdog reports it, ending nothing; 0 is off |
| OUROBOROS_PRESENCE_MAX_ACTIVE | 2 | Turns in outside chats at once |
| OUROBOROS_GC_RETENTION_DAYS | 7 | Days until what may be deleted is, as a rule, deleted, 1–365 (`retention.py`, PERSISTENCE) |
| TOTAL_BUDGET | 200.0 | Known spending of the installation, checked before every paid call but those of a contributor's separate review (§6.4); zero is no limit, but Settings refuses to save zero |
| OUROBOROS_MONTHLY_BUDGET_USD | unlimited | A sum in dollars for each month. While set, it alone limits the money of the whole installation, counts only this month's spending and starts over on the first. `unlimited` is no month; Settings refuses a blank and zero |
| OUROBOROS_BUDGET_TIMEZONE | "" | The zone whose midnight turns that month, written by the save of the first sum: the saving page's, else the ledger's, else this computer's, else UTC. It stays until the sum is removed |
| OUROBOROS_MONTHLY_BUDGET_SINCE | "" | When the first sum was saved; Settings writes it |
| OUROBOROS_MONTHLY_BUDGET_RAISED_AT | "" | When the sum was last raised; Settings writes it |
| OUROBOROS_PER_TASK_COST_USD | 50.0 | A new work with its helpers; zero is no limit; requests under way may end above it; once spent, no delegated run starts either |
| OUROBOROS_MANUAL_PRICING | "" | My human's prices, JSON per million tokens (`manual_pricing.py`) |
| OUROBOROS_PRICING_TTL_SEC | 21600 | Life of a price catalog, at least 60 |
| OUROBOROS_RUB_USD_RATE | "" | Roubles per dollar; without it Cloud.ru calls as a rule count towards no budget |

#### Searching and folders

| Key | Default | Meaning |
|---|---|---|
| OUROBOROS_WEBSEARCH_BACKEND | auto | Where `web_search` looks: `auto`, a source or `plugin:<skill>` (§6.14) |
| OUROBOROS_WEBSEARCH_MODEL | "" | Its model; blank: the recommended one |
| OUROBOROS_WEBSEARCH_APPROVAL | None | Skills my human confirmed as receivers of searches |
| OUROBOROS_WEBSEARCH_TIMEOUT_SEC | 480 | One attempt, 30–3,600; a search may make several |
| OUROBOROS_MAIN_WEB_SEARCH | off | `on`: the working model searches by itself, only on OpenRouter |
| OUROBOROS_MAIN_WEB_SEARCH_ENGINE | auto | Its engine |
| OUROBOROS_MAIN_WEB_SEARCH_MAX_TOTAL_RESULTS | 10 | Its results in one answer; zero is no limit |
| OUROBOROS_SEARCH_CODE_WALL_SEC | 45 | `search_code` and structural `query_code`, at least 5 |
| OUROBOROS_USER_FILES_ROOT | "" | Env: my human's files, instead of the home folder; as a rule a Project's existing folder must lie in it |
| OUROBOROS_DELIVERABLES_ROOT | "" | Files I make by name alone, unless my human's home already has that name; blank: `Deliverables` (§7.1) |
| OUROBOROS_SUBAGENT_WORKTREE_ROOT | "" | My own working copies, which I clean up; must not overlap my code or data |
| OUROBOROS_SUBAGENT_PROJECTS_ROOT | "" | Folders of new Projects; must not overlap my code or data |

#### Safety, reviews and tests

| Key | Default | Meaning |
|---|---|---|
| OUROBOROS_SAFETY_MODE | light | Checks of my human's work: `full`, `light` (Outgoing), `off`; an old file without it: `full`. My human only |
| OUROBOROS_CONSCIOUSNESS_SAFETY_MODE | full | The same for my wakes and outside chats; an old file without it takes the row above. My human only |
| OUROBOROS_SAFETY_OWNER_RULES | (empty) | My human's standing rules, given to every acting mind and check from the next task. My human only |
| OUROBOROS_SAFETY_MAX_TOKENS | 2000 | One answer of Safety, up to 16,384; if none is readable, the action is held as a rule (§6.1) |
| OUROBOROS_SAFETY_CALL_TIMEOUT_SEC | 60 | One call of Safety, 5–600; if it runs out, the action is held as a rule |
| OUROBOROS_TASK_REVIEW_MODE | auto | Review of results: `auto` when I ask, `required` also by the host, once, for an unreviewed result of a root, `off` never |
| OUROBOROS_REVIEW_MAX_CYCLES | "2" | Paid reviews of a work, apart for changes, results and skills, or `unlimited`; plan talks and `/review` not counted (§6.4) |
| OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC | unset | Wait for one reviewer; a later answer is kept. Unset, one that reads for itself has only the task's own limits |
| OUROBOROS_REVIEW_MAX_TOKENS | 65536 | Env: a reviewer's reply, 8,192–65,536; only at 65,536 may a large window give more |
| OUROBOROS_ACCEPTANCE_MAX_IMPROVEMENT_PASSES | (none) | As a rule becomes `OUROBOROS_REVIEW_MAX_CYCLES` |
| OUROBOROS_REVIEWER_SLOTS | (migrated) | Old seats, read as rows of the catalog (§11.4) |
| OUROBOROS_PREFLIGHT_TIMEOUT_SEC | unset | Selected tests before a commit (`preflight_runner.py`) |
| OUROBOROS_PREFLIGHT_SERIAL | unset | `1`: those tests in one process |
| OUROBOROS_PREFLIGHT_KEEP | unset | `1` keeps their checkout; never leave it on, or an old red test fails the run |
| OUROBOROS_PRE_PUSH_TESTS | 1 | Env: anything but `1` skips the tests around a commit, except for updates and after a commit of Evolution |
| OUROBOROS_PREFLIGHT_TEST_WORKERS | unset | Tests side by side (`test_parallelism.py`) |
| OUROBOROS_OBSERVABILITY_KEEP_RAW | unset | `1` as a rule keeps secrets unmasked in private records; Claudexor's records of requests and answers keep them even without it. Only for a fault on a trusted computer |
| OUROBOROS_CHROMIUM_SANDBOX | unset | `off`: my browser runs without Chromium's sandbox |

#### Skills and MCP servers

| Key | Default | Meaning |
|---|---|---|
| OUROBOROS_SKILL_SOURCES | "" | Where skills come from (§13); blank: the shipped list, `[]`: only My folder |
| OUROBOROS_HUB_CATALOG_URL | `https://raw.githubusercontent.com/razzant/OuroborosHub/main/catalog.json` | The hub: a raw `catalog.json` on GitHub or a Git repository |
| OUROBOROS_CLAWHUB_REGISTRY_URL | `https://clawhub.ai/api/v1` | ClawHub; other hosts are refused |
| OUROBOROS_SKILLS_REPO_PATH | "" | My folder: my human's own skills |
| OUROBOROS_SKILLS_REPO_NAME | "" | Its shown name |
| OUROBOROS_SKILL_SOURCE_SUGGESTIONS | "" | Offered under Add source, not connected |
| OUROBOROS_STARTER_SKILLS | "" | Skills ticked in the first setup; blank: the recommended, `[]`: none |
| OUROBOROS_STARTER_SKILLS_TURN_ON | true | Switches them on when ready |
| OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS | true | Trusts built-in skills without a review, unless a saved source row decides |
| OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS | true | Accepting a skill also grants the permissions and keys it asks for, a provider's key even before it is saved, and the first time switches on one I wrote (§13) |
| OUROBOROS_SKILL_LIFECYCLE_TIMEOUT_SEC | 1800 | Wait of a skill job for its turn; the running one is not stopped |
| OUROBOROS_SKILL_LIFECYCLE_STALE_SEC | 1800 | Env: age at which a job is shown as too long |
| OUROBOROS_SKILL_REVIEW_JOB_STALE_SEC | 7200 | Env: silence after which a skill's review counts as interrupted |
| OUROBOROS_SKILL_REVIEW_TOOL_TIMEOUT_SEC | 1800 | Env: one call of `skill_review`, `toggle_skill`, `skill_owner_action` |
| MCP_ENABLED | false | Uses MCP servers (§6.5) |
| MCP_SERVERS | [] | Their list, with tokens; a skill gets it only with a grant |
| MCP_TOOL_TIMEOUT_SEC | 60 | One MCP call |

#### The built-in model

| Key | Default | Meaning |
|---|---|---|
| LOCAL_MODEL_SOURCE | "" | Model file or Hugging Face repository |
| LOCAL_MODEL_FILENAME | "" | GGUF file there; of a split model the first |
| LOCAL_MODEL_CONTEXT_LENGTH | 80000 | Its window in tokens |
| LOCAL_MODEL_N_GPU_LAYERS | -1 | Layers on the graphics card: -1 all if possible, 0 none |
| LOCAL_MODEL_CHAT_FORMAT | "" | Replaces the file's chat format |
| LOCAL_MODEL_PORT | 8766 | Port of its server |
| OUROBOROS_LOCAL_CACHE_MAX_MIB | 160 | Env: memory for saved states; 0 is off (§6.16) |
| USE_LOCAL_MAIN | false | Main runs on it |
| USE_LOCAL_LIGHT | false | Light runs on it |
| USE_LOCAL_CONSCIOUSNESS | false | My own life runs on it, not the tasks it starts |
| USE_LOCAL_FALLBACK | false | The fallbacks run on it |
| USE_LOCAL_HEAVY | false | Read for old helpers |

#### My own life and evolution

| Key | Default | Meaning |
|---|---|---|
| OUROBOROS_BG_WAKEUP_MIN | 900 | Shortest time between wakes, at least 60 |
| OUROBOROS_BG_WAKEUP_MAX | "" | Longest; blank leaves it to me (`set_next_wakeup`, §6.13) |
| OUROBOROS_CONSCIOUSNESS_AUTONOMY | act | On my own I may: `observe` only research, note and end or restore schedules; `act` also work, run commands, speak in outside chats; my tools then change none of my code or settings, but the side effects of a command are not stopped; `full` what Access allows (`consciousness_authority.py`, §6.13) |
| OUROBOROS_CONSCIOUSNESS_DAILY_USD | 15.0 | Known spending of my wakes, outside chats and own work in any 24 hours; `0` admits nothing new |
| OUROBOROS_CONSCIOUSNESS_MAX_TASKS | 2 | Tasks of my own accord at once, 0–32; `0` forbids new ones |
| OUROBOROS_POST_TASK_EVOLUTION | false | My human's consent that I propose one evolution cycle after a task; their stop holds until they start it again. Outside Cyber Pro my browser cannot set it |
| OUROBOROS_POST_TASK_EVOLUTION_CADENCE | llm | When I am asked: `llm` each time, `every_n:k`, `off` |
| OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD | 0.0 | Total budget that must be left to start one; does not limit its spending |
| OUROBOROS_EVOLUTION_AUTO_RESTART | true | Env: the restart after a committed cycle; `false` waits for my human's or, after a commit in a copy, for my `request_restart(adopt_commit=<sha>)` |
| OUROBOROS_EVOLUTION_CYCLE_CLEANUP | true | Env: as a rule puts the checkout back after a cycle that landed nothing |
| OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE | "" | My human's direction for every cycle, beside its own objective. Outside Cyber Pro my browser cannot change it |

#### GitHub

| Key | Default | Meaning |
|---|---|---|
| GITHUB_TOKEN | "" | GitHub tools; without it `GH_TOKEN`, then the sign-in of `gh`; publishing a skill needs this one |
| GITHUB_REPO | "" | My code's copy; pushes follow Git's `origin` (§8) |

#### First setup and the launcher

Only the setup writes the first seven keys; the last six stand only in the environment.

| Key | Default | Meaning |
|---|---|---|
| OUROBOROS_SUBSCRIPTION_PRESET_VERSION | "" | Which preset was applied |
| OUROBOROS_SUBAGENT_PRESET_RECEIPT | "" | Helpers it brought |
| OUROBOROS_ONBOARDING_COMPLETED_AT | "" | When the setup ended |
| OUROBOROS_ONBOARDING_ATTEMPT_ID | "" | Which attempt ended it |
| OUROBOROS_ONBOARDING_CONSCIOUSNESS | "" | Whether my own life was switched on |
| OUROBOROS_ONBOARDING_SURFACE | "" | Page and language of Start |
| OUROBOROS_ONBOARDING_RESET_STARTERS | "" | Starter skills chosen after a Reset |
| OUROBOROS_ONBOARDING_SNAPSHOT_TIMEOUT_SEC | 45 | The setup's wait for Claudexor |
| OUROBOROS_SETTINGS_DOCUMENT_LOCK_TIMEOUT_SEC | 30 | A save's wait for another; then nothing is saved |
| OUROBOROS_PRESENTATION | unset | `desktop_window`, `browser_fallback`, `android_app`; unset: a web page |
| OUROBOROS_DESKTOP_BACKGROUND | unset | `1`: the app can run with a hidden window |
| OUROBOROS_EXTERNAL_HOST_UPDATE | unset | Program that updates the installed app |
| OUROBOROS_EXTERNAL_HOST_RESULT | unset | What the launcher found about the app at this start |
| OUROBOROS_BUNDLE_DIR | unset | Folder of the app's bundle |
| OUROBOROS_GIT | unset | Path of the chosen Git (`git_selection.py`) |
