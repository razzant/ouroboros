# 7.1 Saving, Keys & Providers

How a setting gets its value (saved, environment, default, rules), who saves my human's (`gateway/owner_settings.py`), which key I use.

§7 holds the table of settings and the models of my roles. Code reads settings through `config.py`; behind it stand `settings_defaults.py`, `settings_scales.py` (limits), `model_slots.py` and others. Reviewers are rows of the catalog of helpers (`reviewer_slot_config.py`).

### Where the installation keeps its files

One parent folder, `OUROBOROS_APP_ROOT` (`~/Ouroboros` by default), holds the launcher's repository, the data root with `settings.json`, and the files with the process id and the port. A launch variable can place each elsewhere (DEPLOYMENT).

**When the place is in doubt, nothing is guessed.** A server started without the launcher refuses to start (`AmbiguousDataRoot`) if the launch names an app root but no data root while `~/Ouroboros/data` is another folder that may hold my memory. The desktop app has no such check and uses the data root under its app root, even a new one. If the default folder for Projects, worktrees or deliverables is unclear, I get the error `WorkRootUnavailable` until one is named.

**If the settings file exists but cannot be read at start,** the server shows its pages, says why, and begins no work, because no default is my human's choice. It saves nothing until somebody repairs the file, and works again after a restart. Without any file I start with default limits, no saved keys and no saved network password.

Some benchmark servers and the review of a contributor's change are bound to one state of the file (`OUROBOROS_SETTINGS_SHA256`): they refuse a changed one and never write settings.

Code: `launch_roots.py` (folders), `config.py`, `settings_integrity.py` (the checked reading), `safety_config.py` (fills in a missing Safety level).

### How a setting gets its value

A value comes from the first of these that has one:

1. **What was saved.** Old names are translated in memory at each read.
2. **What the launch gave** in the environment variable of the same name.
3. **A proposal**, for Main, Light, the fallbacks and the reviewers if nobody chose them (§7).
4. **The shipped default** (§7).

**The rules of the deployment** (`OUROBOROS_DEPLOYMENT_POLICY`, DEPLOYMENT) are applied last, over all of these.

Some keys never take a launch value, such as the model and rules of the Main chat, the routing rules, the second checker of Safety, the monthly limit and `OUROBOROS_DESKTOP_KEEP_RUNNING`. For `OUROBOROS_SERVER_HOST` the launch comes before the file.

**A saved blank** may be a choice or a leftover of an older version, so the kind of key decides. A saved `false` or `0` of a switch is a no and hides the launch; so does an empty list in a few keys, such as `OUROBOROS_SKILL_SOURCES`.

| Blank in the file | Reads as | Launch counts? |
|---|---|---|
| text or list not named below | missing | yes |
| other numbers | default | no; but the check of `TOTAL_BUDGET` before a paid call uses the launch's |
| `OUROBOROS_REVIEW_MAX_CYCLES`, `OUROBOROS_SEARCH_CODE_WALL_SEC`, `OUROBOROS_RUB_USD_RATE` | missing | yes |
| `USE_LOCAL_MAIN` and the like, `MCP_ENABLED`, `OUROBOROS_RETURN_REASONING`, `OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS`, `OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS`, `OUROBOROS_STARTER_SKILLS_TURN_ON`, `OUROBOROS_CLAUDE_MODEL_SOURCE` | off | no |
| other switches and fixed choices | missing | yes |
| `OUROBOROS_RUNTIME_MODE`, `OUROBOROS_CONTEXT_MODE`, `OUROBOROS_UPDATE_CHANNEL`, `OUROBOROS_SUBAGENTS_MODE` | default | no |
| `OUROBOROS_MAX_ROUNDS`, `OUROBOROS_TASK_ABS_CEILING_SEC` | old limit | no |
| model of a role, `OUROBOROS_UI_DIR`, `OUROBOROS_MAX_WORKERS`, `OUROBOROS_MODEL_MAX_CONCURRENCY`, `OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT`, `OUROBOROS_BG_WAKEUP_MAX` | a choice | no |
| `GITHUB_REPO` | a choice if my human stopped the copy, else missing | only if missing |
| `OPENAI_BASE_URL`, `OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE`, `OUROBOROS_EXTRA_CA_BUNDLE`, `OUROBOROS_WEBSEARCH_MODEL`, `OUROBOROS_STANDING_TOOLS`, `OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE`, `OUROBOROS_SKILLS_REPO_PATH`, `OUROBOROS_SKILLS_REPO_NAME`, `OUROBOROS_SUBAGENT_WORKTREE_ROOT`, `OUROBOROS_SUBAGENT_PROJECTS_ROOT`, `LOCAL_MODEL_CHAT_FORMAT` | a choice if the save marked it, else missing | only if missing |

**An installation that already has a settings file** gets the older defaults where the file and the launch are silent: 200 rounds, 21,600 seconds of lifetime, Max, and Safety `full` for my human's work. A new one starts without those two limits, in Low and with `light`. An update must not lift a limit, shrink my view or lower Safety behind my human's back.

Rounds, lifetime and review cycles accept a positive whole number or `unlimited`, which removes this one limit and nothing else: money, deadlines, Stop and Panic still bind. An unreadable value reads as the old limit, for review cycles as 2.

Settings trims outer whitespace from a new, nonblank provider key. I also trim a key before sending it, so keys saved with spaces work without rewriting the file. Spaces can belong to a GigaChat password: Settings saves it and I send it as entered, though Setup and Test trim a new password.

Settings shows a secret as a mask (a prefix or stars). Returning the mask keeps the saved value. A page opened before an update may send an older mask that counted leading spaces. I compare it with what that page would have shown for this field (CLIENT_CONTRACT, section 9). In the file a standard mask in place of a top-level key reads as empty, but an older spelling can be a real key. If a mask already replaced the key, my human must enter it again.

On Colab the notebook's options come first and are saved.

Code: `config.py` (`settings_of_document`), `settings_scales.py`, `deployment_policy.py`, `review_cycles.py`, `upgrade_notices.py`, `secret_masking.py`, `review_pool_migration.py` (old reviewer seats, §11.4).

### When a change takes effect

Settings shows for each key when a change counts, from now to after a restart.

**A task keeps most of what it started with,** its context mode, effort, review settings and catalog of helpers; restored after a stop, it keeps the first two and reads the others anew. Its lifetime and the silence before it draws attention follow Settings at once, so a shorter lifetime can end running work. Before each model call the task reads again the routes that follow Settings, the keys, the prices and what may go to engines on other computers. So no later request uses a provider key that my human removed; the work goes on over a fallback, waits or ends. Skills, and commands that name a setting, read values from the file at that moment. My GitHub tools read the token at each call; without one they use the sign-in of `gh`.

If the file becomes unreadable while the server runs, a new task uses the last values read, without provider keys and whatever else only the file holds. The named reviewers are then as a rule refused, never replaced by Main.

**Each room keeps its own** context mode, effort and switch for helpers. A new Project copies them from Main once, though as a rule not a Low that only the launch gave; a later change of Main moves no Project. If the switch for all rooms in Settings → Agents is off, no room can start a helper.

Code: `settings_scales.py` (`setting_effect`), `settings_integrity.py` (`TaskSettingsSnapshot`), `route_choice.py`, `composer_cognition.py`.

### How a change is saved

Every endpoint that saves settings uses one entry point, which locks the file, checks the edit and writes. I change ordinary settings through it too, under my own name and without extra rights (CLIENT_CONTRACT §9). A new writer is added to `tests/_shared.py::SETTINGS_WRITERS`.

**What lands** is what the edit decides and what follows from it. A proposal or launch value that was only shown is as a rule not saved, because a saved value no longer follows a new access or launch. `unset` lets the launch or the default count again; secrets, Access, granting, the context mode, the levels of Safety and some others cannot be unset.

Before the write, the whole file is judged:

- Outside Cyber Pro only my human's own endpoints may lower a saved level of Safety or choose a smaller context mode.
- The rules of the deployment must hold.
- If calls of Main, of a role that follows it or of the Main chat would now go to an engine on another computer, my human has to confirm it first (CLIENT_CONTRACT §13).
- A role that moves to another provider or engine loses, as a rule, the account and the window chosen for it.

**Two edits at once.** The server binds an edit to the file it read; a client protects its earlier reading with `if_unchanged`. If the file has changed, the Settings page checks and saves once more; other endpoints as a rule answer 409 and save nothing. At the endpoint for the Safety level (`POST /api/owner/safety-mode`) the later of two edits wins.

Many saves write an event to `events.jsonl`, never with the value of a secret. The file is written first, so a missing event does not prove that nobody chose a value. If a save did not come from the app's own page, Main as a rule gets a notice; Access, granting, effort and routing rules changed through their own endpoints give none.

Code: `gateway/owner_settings.py` (`_owner_update_settings`), `gateway/owner_authorship.py` (what lands), `remote_recipients.py`, `colab_bootstrap.py` (Colab saves its whole document).

### Values given at launch

The installation exports most settings to the processes it starts. The host keeps these copies apart from what the launch gave, so that Undo, `unset` and a restart can return to the launch's value. For secrets, Access, the trust in engines and a few others it cannot: once a saved value has replaced the launch's, clearing it surely brings the launch's back only when somebody launches anew with the variable; a Restart from the app only may.

Code: `settings_launch_inputs.py`, `config.py`.

### Lists that the launch can fill

API connections (`OUROBOROS_CONNECTIONS`), MCP servers (`MCP_SERVERS`) and engines (`OUROBOROS_ENGINE_CONNECTIONS`) are lists of rows. A row comes from the launch or is my human's own.

| The file holds | Rows in force |
|---|---|
| no list, or an empty one not marked closed | the launch's |
| own rows kept apart from choices on launch rows, or only such choices | the own ones, and the launch's with these choices and exclusions |
| a list saved whole | the saved ones only |
| a list saved whole and then emptied | none |

| The edit | What is saved |
|---|---|
| with the token of the list it was made on (`if_unchanged`) | own rows and choices apart, so later launch rows still appear; but whole, if the list was saved whole or never held a launch row |
| without the token | the list as sent, whole. With launch rows in force, a masked secret or an empty list gives 409; only an empty list of engines is saved and shuts out the launch's |
| changes more on a launch row than a choice | the row as my human's own; with masked credentials 409 (`launch_rows_changed`) |
| changes a launch row of an engine, even only to off | the whole row as my human's own |
| removes or replaces a launch row | its exclusion |
| removes an own row | nothing new; a launch row it replaced stays out until `unset` |
| `unset` | nothing; the launch's list counts again |

| Choice on a launch row | After the launch changed its address or command |
|---|---|
| off, the name, a withdrawn consent, an exclusion | stays |
| on, a consent, every tool allowed, schemas from the start, the lifetime of a server | the launch's own value counts again |
| a list of allowed tools that is not empty | still limits; if the launch allows none of them, the row is off |

So a right given to one server does not pass to another that takes its place. An older version knows neither these choices nor chosen blanks, so after a return to it the launch counts again.

Outside Cyber Pro (§6.1) my editing tools leave `settings.json` alone. A command I run can still change it: the result then usually says `OWNER_SETTINGS_CHANGED`, and nothing is undone. The change may be my human's save, so I look before I put anything back.

Code: `settings_launch_inputs.py` (`row_binding`); CLIENT_CONTRACT §§9 and 11; PERSISTENCE §1.

### Which address and which key a call uses

A model id names its route: `kind::model` and `kind@default::model` use the built-in key, any other `kind@name::model` a row of `OUROBOROS_CONNECTIONS`. The kinds are `openrouter`, `openai`, `anthropic`, `deepseek`, `zai`, `minimax`, `aimlapi`, `cloudru`, `gigachat` and `openai-compatible`. `claudexor::source=model` goes to the subscription engine (§6.9). An id without `::`, or with a mistyped kind, goes to OpenRouter as written.

If the row is missing or off, the call ends as `connection_unavailable` before anything is sent. No other key steps in, because that would change who pays; fallbacks my human set are another matter (§6.2), and memory drafts and translation can move to Main.

An id such as `deepseek/…` belongs to OpenRouter. The host reads it as the direct route only for Main, Light and the fallbacks, and only if that provider is the only direct one, its built-in key works, and there is no OpenRouter key and no ordinary compatible server.

**OpenRouter.** The headers with my app's name go only to `https://openrouter.ai`; OpenCode Go and the Kimi membership get the name as `User-Agent`. A fork sets its own name and gateway in `openrouter_attribution.py`, but not `PUBLIC_OPENROUTER_BASE_URL`, which named keys use.

**Compatible keys with a profile** are tied to one plan's address: `qwencloud` (one region), `kimi-code` (the membership), `kimi-payg` (paid by use) and `hopscotch`. A call to another address, without a key or with an unknown profile is refused before it is sent. No call with such a key follows a redirect. A changed address or profile needs the key typed again; a masked one gives 409. A version that does not know the profile cannot save a list with such a row, so my human removes such a key before returning to it. Without a manual tariff the price of QwenCloud, `kimi-payg` and Hopscotch is unknown when the reply names none.

Code: `provider_models.py` (`parse_model_route`), `llm_routing.py`, `openrouter_attribution.py`, `compatible_profiles.py`, `qwencloud.py`, `net_transport.py`.

### What is special about single providers

Where a provider has fewer levels of effort, mine is translated and the usage row says so (`reasoning_effort_clamped`). When each fact was observed stands beside the code and in DEVELOPMENT "External facts".

- **DeepSeek** refuses thinking together with a demanded tool, so thinking is then off.
- **Z.ai** always thinks: `none` becomes `low`. The key goes only to the address of the plan in Settings. `No credits` in Test may mean the other plan.
- **Cloud.ru** lists only `low`, `high` and `max` for GLM-5.3, so at its own address `medium` goes as `high`.
- **AI/ML API** chooses who serves a request, and I do not ask for zero retention. The price comes from the reply; no manual tariff applies, because a tariff of zero would let paid work pass a spent budget.
- **GigaChat** goes through its vendor's library and makes at most one tool call per reply. `GIGACHAT_ACCESS_TOKEN` comes only from the environment and is never saved.
- **OpenCode Go** is recognised by its exact address. Only `usage.cost` is money; without it the price is unknown, and a manual tariff has no effect.
- **QwenCloud:** `insufficient_quota` means requests come too fast; `Arrearage` and `PostpaidBillOverdue` mean missing money.
- **Hopscotch** refuses its own keys a cache mark of one hour, so my marks last at most five minutes there.
- **Kimi:** a key of one plan fails on the other. The membership reports neither price nor what is left, a manual tariff has no effect, and while its window is spent the host retries nothing on this key by itself. As Main it also carries every role that follows Main, background work included, though Kimi's terms cover personal interactive use only; my human decides.

**Reasoning that has to come back.** The Kimi plans and direct Z.ai get the reasoning of an earlier reply back only at the address, connection, model and key it came from. That of DeepSeek and MiniMax may go to any key of the same provider.

Code: `provider_models.py` (effort, addresses), `llm_gigachat.py`, `credential_refusal.py`, `opencode_go.py`, `qwencloud.py`, `hopscotch.py`, `kimi_code.py`, `llm_probe.py` (Test), `reasoning_artifacts.py`.

### Ollama and other private servers

Ollama's compatible `/v1` can drop the beginning of a long conversation without an error. So the host asks a server at a private address which program it is, and talks to Ollama through its own `/api/chat` with this cutting turned off. Versions below 0.12.6 are refused. An Ollama at a public address or name is not recognised and keeps the risk.

A private server that does not say what it is gets a request only with my human's consent, unless an update recorded that this connection and address had already answered. Tailscale addresses need none.

All roles on one connection and model as a rule ask for one window, the largest that Settings name and the model allows, because otherwise Ollama would load the model again between a chat and its helper. Each request still fits its own role's window.

Code: `llm_ollama.py`, `llm_ollama_wire.py`, `llm_ollama_guard.py` (consent), `llm_ollama_policy.py`, `server_window.py`; CLIENT_CONTRACT §4.

### Strict chat templates on my human's own server

A local model's template may accept less than Main sends. If it refuses two user turns in a row, the same call as a rule sends one copy in which turns alternate; no words are lost. If that is refused too, the turn as a rule shows the server's words (`tool_exchange_refused`).

If a model on Ollama takes no tools, the host may leave their definitions out and I can only converse; if a configured fallback could take over, the definitions are sent. Other local servers always get the definitions. The chat and Settings → Models tell my human.

Code: `local_role_order.py`, `loop_routes.py` (`catalogue_optional`), `extension_late_result.py` (a letter sent only once, §12).

### Text replies of the built-in model

The window of the built-in model is what its server was started with. A larger request is refused and never cut, because silent trimming would lose instructions or history.

This model usually returns text, so the host reads tool calls from it in two notations, Qwen's and Gemma 4's. With another notation it can call tools only if the server returns them as fields. Calls must be whole and end the reply; if the notation is broken or words follow, the reply as a rule stays text and no call runs. An example at the very end can become a real call if the host misses that it is quoted.

Code: `llm_local.py`, `local_reply_grammar.py` (its rule is held by `tests/test_local_tool_parsing.py`), `tool_discovery.py` (types of arguments), `local_model_server.py`.
