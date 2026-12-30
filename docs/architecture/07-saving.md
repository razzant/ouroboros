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

Settings shows when each change takes effect.

**A task keeps** its starting context mode, effort, review settings, helper catalog and second Safety checker with its Fast payer. Restoring stopped work refreshes the last three. Lifetime and silence limits apply at once. A shorter lifetime can end work. Each call refreshes routes following Settings, keys, prices and remote permissions. Removing a key can cause fallback, a wait or failure. Skills and commands read settings from disk. My GitHub tools read the token per call, else use `gh`'s sign-in.

If the running server loses access to the file, new tasks use the last values read except provider keys and other file-only values. Named reviewers are usually refused and never replaced by Main.

**Each Project copies** Main's context mode, effort and helper switch once, usually excluding Low set only at launch. Settings → Agents can still turn helpers off everywhere.

**Room edits.** Bulk changes target open Projects. `switch_model` rejects closed rooms and groups ids by prior choice. Filters skip Rules and Follow Main. Default survives migration. Even after closure, bind or restore on matching profile, choices and generation (Reset may reuse ids, CLIENT_CONTRACT §9).

Code: `settings_scales.py` (`setting_effect`), `settings_integrity.py` (`TaskSettingsSnapshot`), `route_choice.py`, `composer_cognition.py`, `room_choices.py`.

### How a change is saved

Settings edits share a locked writer under the caller's name and rights (CLIENT_CONTRACT §9). All writers use `config.serialize_settings` and belong in `tests/_shared.py::SETTINGS_WRITERS`.

Displayed proposals and launch values usually stay unsaved so later access and launch changes reach them. `unset` restores launch or default except for secrets, Access, grants, context mode, Safety levels and some other keys.

**Before saving** check the whole file against deployment rules.

- Outside Cyber Pro only my human's endpoints may lower saved Safety levels or context mode.
- Moving Main, a follower or Main chat to another computer's engine requires my human's confirmation (§13 of CLIENT_CONTRACT).
- Provider or engine changes usually clear account and window. Payer changes (§6.2) end Fast for roles, followers, fallbacks and Second check. Labels and the legacy OpenAI pair shadowed by an explicit compatible address do not change that payer. Proposals and Local count. Explicit choices win. Identified rows keep choices on reorder.

**Fast.** Saves hide acceleration from older role readers. Safety and context boot upgrades leave its spelling alone. While an Update can roll back, `settings_tier_boot` keeps legacy spelling for unchanged payers and defers acceleration, binding and replacement destinations (`processing_update_pending`). Before a first incompatible assisted Update commits, `RecoveryRequest` lets my human confirm a provider change. If setup lacks a provider and must move Main off its former destination, **Use the default speed** can also clear Main's Ultrafast in that same save; no other tier changes. The old spelling stays unproven; a rollback may apply it. An old reader's save can clear a hidden choice. `plan_role_fast` binds payers under lock; `provider_connections` records proof. Fast on a launch-backed or unrecorded API payer expires on restart; a Settings save can also require reselection for a room or work. Direct OpenAI includes SDK organization and project. Unproven Fast stays inactive; Keep preserves proven Fast. Confirmation failure reports `saved: true`. Agents keep proof by id, rooms and work with the choice. Reselection ends undo. Agent edits and tier picks revise that row (CLIENT_CONTRACT §§5, 9).

**Concurrent edits.** The server checks its read. Supported `if_unchanged` guards the client's snapshot (usually 409 on conflict). Settings retries once. At `POST /api/owner/safety-mode` the last edit wins.

Many saves then log to `events.jsonl` without secrets. Missing events prove nothing. Off-page saves usually notify Main except dedicated Access, grant, effort and routing rule edits.

Code: `gateway/owner_settings.py` (`_owner_update_settings`), `gateway/owner_authorship.py` (what lands), `remote_recipients.py`, `colab_bootstrap.py` (Colab saves its whole document).

### Values given at launch

Child processes inherit most settings. The host distinguishes its copies from launch inputs so Undo, `unset` and restart can restore the original. For secrets, Access, engine trust and a few others, clearing a saved override reliably restores the variable only on a fresh launch with it. Restart from the app may suffice.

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

**Compatible keys with a profile** are tied to one plan's address: `qwencloud` (one region), `kimi-code` (the membership), `kimi-payg` (paid by use), `hopscotch` and `xindu`. A call to another address, without a key or with an unknown profile is refused before it is sent. No call with such a key follows a redirect. A changed address or profile needs the key typed again; a masked one gives 409. A version that does not know the profile cannot save a list with such a row, so my human removes such a key before returning to it. Without a manual tariff the price of QwenCloud, `kimi-payg`, Hopscotch and Xindu is unknown when the reply names none.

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
- **Xindu** uses Chat Completions at `https://xindu.xyz/v1`. In Settings › Accounts and keys › More providers, [get an API key](https://xindu.xyz) and save it as a named connection. Choose a model from its authenticated catalog in Models or Agents.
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
