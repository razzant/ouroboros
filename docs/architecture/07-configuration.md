# 7. Configuration (ouroboros/config.py)

All my settings: routes, models by role, reviewers, context mode, limits, paths. Each has one home and a default, shown here from `config.SETTINGS_DEFAULTS`.

§7.1 covers where the settings are kept, how a setting gets its value, when a change takes effect and how it is saved, which key a call uses and what is special about single providers and my human's own servers.

### The model of a role that nobody chose

Main, Light and the fallbacks have proposals that follow the access an installation has (`server_runtime.py::provider_slot_proposals`; §2 covers how the setup shows them and what Start saves). Two things come before a proposal: a saved role, even a blank one, and a variable set by whoever started the installation. A blank variable of the launch is no choice; only a saved blank is. So to have no fallback, or a Light that follows Main, my human saves the blank in Settings. Vision and Consciousness follow Main when they are blank, and Safety follows Light and then Main. Once there is a settings file, Safety's own model is read only from this file, never from a variable of the launch; only a checker named by the rules of the deployment (§7.1) takes its place.

So a new key changes no model that was chosen, and no unchosen role either while Main runs on a subscription (below). But it can change who serves a chosen id with a slash, and who is paid for it: `openai/…` runs on OpenAI's own key only while no other provider has a key. From then on it is an id of OpenRouter, even if there is no OpenRouter key (below). Otherwise a new key can change what an unchosen role uses, by the rules below: if my human adds an OpenRouter key only for web search, an unchosen Light and unchosen fallbacks run on that key from then on. Choosing these roles, even as blanks, prevents it. Colab and an installation without a screen read the same proposals; on Colab Main is a choice from the first launch on (§7.1 "How a change is saved").

**Main on a subscription.** This means Claudexor, here or on a named engine, or a membership of Kimi Code. A Light that nobody chose then stays blank and follows Main, or runs on the built-in model if its box Local is ticked, and no paid fallback is proposed (`server_runtime.subscription_slot_defaults`). If my human ticks Local on this Main, the rule ends: an unchosen Light and unchosen fallbacks then use what the keys propose, so with an OpenRouter key they run on it. Without any API key Light follows this Main and no fallback is proposed. New and older installations read this alike, and nothing is rewritten in the file. In an older installation where a key could have served such a role, my human is told once in the chat, if a chat was bound at the first start of the version that introduced this rule.

**Which key a proposal uses.** A direct provider is one whose own API I call with its own key, such as OpenAI or DeepSeek. Its built-in key is the one saved under its plain name, such as `OPENAI_API_KEY`; a named key is a row of `OUROBOROS_CONNECTIONS`. A key that is switched off does not count here. If exactly one direct provider has a key, and there is no OpenRouter, no compatible server and no older pair of `OPENAI_BASE_URL` with `OPENAI_API_KEY`, the proposals are models of that provider (`provider_models.exclusive_direct_kind`). The pair counts even while the compatible connection is switched off, because its key belongs to that address; the address alone decides nothing. A key with a profile, such as Kimi's, does not count here (§7.1 "Which address and which key a call uses"). GigaChat's token from the launch (`GIGACHAT_ACCESS_TOKEN`) counts as a key only where no other key or server can serve and Main does not run on this computer. The proposals use the built-in key of that one provider, else its only named key. If it has several named keys and no built-in one, they use the key that Main names. If Main names none of these keys, there are two cases. As long as nobody has chosen Main, Settings asks for the choice (`main_connection_choice`). If my human chose a Main of another provider, the proposals name no usable key until my human names one of these keys, in Main or in the role itself.

An unchosen Light stays blank and follows Main, and no fallback is proposed, when there is no OpenRouter and the installation has keys of several direct providers, a compatible server or nothing but the built-in model. So a second provider key removes the Light and the fallback that the first one had brought. The exception is an unchosen Light, or an unchosen chain of fallbacks, whose own box Local is ticked while Main's is not: it keeps the shipped id and runs on the built-in model. With OpenRouter the shipped models are proposed, on an OpenRouter key chosen by the same rule.

A saved id may begin with a direct provider's own name and a slash, such as `openai/…` beside an OpenAI key. §7.1 "Which address and which key a call uses" says when the host reads it as that provider's own route and not as OpenRouter's.

A Main of another provider does not stop the proposals: with only a DeepSeek key and a saved Anthropic Main, an unchosen Light still uses DeepSeek's default. If Main names a row of `OUROBOROS_CONNECTIONS` that was removed, an unchosen Light and unchosen fallbacks get no paid proposal, so that no other key of my human starts to pay for them. The same holds if Main runs locally, the provider has several named keys but no built-in one, and Main's id names none of them. With a built-in key the proposals use that key also beside a local Main. Clearing a built-in key has no such guard: the proposals then follow the keys that are left. Switching a row off has none either. Saved roles and ticked boxes Local stay (DEVELOPMENT "Provider Independence").

**The built-in model as the only fallback.** While Main runs on a subscription, my human can tick Local on the only fallback and leave its model empty; under any other Main Settings asks for a model there. The save writes the box and no made-up model id, and while the box is ticked the chain reads as Main's model with the ending ` (local)`, which means the built-in model. What the box does depends on what the file says of the chain (`server_runtime.local_fallback_only`):

| Chain in the file | Box ticked | Box cleared |
|---|---|---|
| never saved | what the launch gives or, without that, what the access gives (on a subscription Main's model as above), run on the built-in model | the same chain on its own route |
| saved blank, with the choice of the built-in model beside it (`_local_fallback_only`) | the built-in model | the choice ends and the blank stays: no fallback, and a chain given at launch is still ignored |
| saved blank without that choice | no fallback | no fallback |

An older version ignores the choice and reads no chain.

**Where the box Local is known, it alone says where a model runs, never the name,** because the id of a network model may itself end in ` (local)`. So the box travels beside the model (`use_local`), and the engine, the account, the recipient, the window, the options of the request and the cache key all use the two together (`route_choice.following_route`, `model_slots.py::route_binding`). The effort is an exception: a level written in the saved name counts even while the box Local sends the role to the built-in model. Some places hold only a text: a row of the catalog of helpers, the model of the Main chat, Vision's and Safety's own model and the second checker's, a choice that leaves out `use_local`, an old record. There the ending ` (local)` means the built-in model, so such a place cannot hold a network model whose id really ends that way.

**Consent to an engine on another computer** is given for each purpose. An older installation may have given it only for Main. If Light or Safety now follow Main there, their requests are refused before anything is sent (`remote_scope_unconfirmed`), and none of them moves to a paid route instead. A check of Safety then holds its action, and a call of Light ends without a result, for example without a title. My human lifts this on the engine's page, under Review what goes there (CLIENT_CONTRACT §13).

### Review pool

The catalog of helpers (`OUROBOROS_SUBAGENTS`) also names my reviewers: every row that is on and has the mark Reviewer in Settings → Agents (`review_eligible`). The switch that forbids helpers does not switch reviewers off. A task reviews with the rows of the catalog it took at its start (`reviewer_slot_config.review_pool_slots`). If that catalog can be read and has no such row, Main reviews alone. Main stands in only for an empty pool: reviewers whose key is gone or whose account is spent stay in it, so such a review may end without enough answers. §6.10 covers how a review runs.

**Effort.** `reviewer_slot_config.row_effort` uses the level in the name of the model, else the level my human fixed on the row, else the level that I order for this review, else the top of the range of effort. Only the level that I order is held within that range. This range is the one my human has set for the room when the review starts, not the one the task began with. In Cyber Pro an ordered level comes before the fixed one and may fall outside the range (§6.7 "Reasoning effort, and what a room's choice reaches").

**How a reviewer gets the work** (`delivery`). An agent session always reads it with its own tools. A reviewer on an API does the same (`native`, the default) unless its row says `packet`. Then it gets the text put together by the host, which is meant for models that cannot call tools. The review of my whole system is the exception: there a reviewer on an API always reads for itself, so it needs a model that can call tools. In this review alone an `openai/…` row that OpenRouter cannot serve runs on OpenAI's own key, if there is one, whatever other providers have a key. Only my human chooses `packet`: nothing checks the choice, and neither a spent quota nor a timeout switches a row to it. The one exception is an old seat that asked an API directly and named no delivery; it is converted into a row with `packet`, because that is how it ran. A change of the delivery starts no review. But the same reviewer is then asked in another form, so an answer that was already paid for no longer fits, and the next review of the same change may cost again.

**Account.** An agent session and an API model that the engine serves may name an account (`route.credential_profile_id`). A blank leaves the choice to the engine. If the agent of the row works on another computer, its account does not count there, and the engine of that computer chooses.

**Rows that are off.** A row that is off is silently left out of the pool. For a running task the catalog as it was at its start decides which rows are on, also when I name one. I can name any other row that is on, marked or not, in `review_change(reviewers=[…])`, `preflight_reviewer` or `/review`. An unmarked one is heard but does not count, so outside Cyber Pro a review of a change, a result or a skill also needs a reviewer of the pool (§6.4 "Review stack"). A name that is off or unknown is refused, and no other row takes its place (`catalog_review_row`). I can then name a row that is on, or ask my human to switch this one on, which counts for tasks that start afterwards.

**Saving the pool.** Settings refuses a malformed catalog, and so does a review. If a save would leave rows in the catalog but no reviewer that is on, Settings asks for a confirmation first (`allow_empty_review_pool`). It asks only if the save changes the catalog or ends old seats that are still in the file. If all reviewers get packets, none of them can look at the rest of the code, so no reviewer is asked how a change fits the rest, and every review of a change, whether to my body or to another repository, ends `NOT_PERFORMED`. Settings warns of this but saves (`subagent_runtime.review_pool_save_warning`).

**An installation that never set up a pool** gets one from the access it has, at every read until a pool is saved (`subscription_install_presets.py::factory_review_rows`):

- Main on OpenRouter, or the shipped Main before any access exists: the three models of `OPENROUTER_REVIEW_DEFAULTS`.
- Main on MiniMax: a panel of two models, Main once and a Light of MiniMax twice, my human's own if they chose one there, else the one that ships for MiniMax.
- Any other Main that can be reached: one row of itself, because a panel of nothing but copies of one model costs more and gives no second opinion.
- A Main that the access does not reach: none, and the log names `OUROBOROS_MODEL`. That is a Main chosen without its key, or a Main that nobody chose while several providers have a key and OpenRouter has none. A Main that no row can describe also gives none; this Main then reviews alone. One on another computer is such a Main, because a row's computer stands in a setting of its own (`OUROBOROS_SUBAGENT_COMPUTERS`).

These reviewer rows carry a fixed effort, not Auto: `high`, or the level under `OUROBOROS_EFFORT_REVIEW` in an older file that also holds a blank `OUROBOROS_REVIEWER_SLOTS`, the key of the old seats. So a change of my human's range does not move them, and outside Cyber Pro an effort that I order for a review does not either, until they change the rows.

An installation without a pool also gets helpers on Auto (`factory_actor_rows`): a generalist on Main; a scout on Light, if Light differs from Main in model, account or tier; and the models of `OPENROUTER_HELPER_DEFAULTS`, if it is clear which OpenRouter key pays for them. It gets these helpers only if its file does not hold the key of the old seats (`OUROBOROS_REVIEWER_SLOTS`) at all, not even the blank one that many versions saved without asking my human. Without a Main that has access and that a row can describe there are none, and a Light without access brings no scout. A catalog in the environment comes before these rows, and a saved catalog or converted old seats come before the one in the environment.

### LLM output token budgets

The field that limits a reply has a different name on each API: `max_tokens` on OpenRouter, Anthropic and most compatible servers, `num_predict` on Ollama's own API, `max_completion_tokens` on OpenAI's Chat API and for some models of QwenCloud and the Kimi Open Platform, `max_output_tokens` on OpenAI's Responses API. If a provider refuses the field, the repair follows §10 invariant 13. Through Claudexor no limit is sent, and the number only keeps space free.

The numbers below are what a call asks for. A maximum of the route that was stated within the last 24 hours lowers them, and so does one that my human entered for it, however old. So does the window, where the host knows it: a call outside my own rounds gets no more than its input leaves there, less an eighth of the window as a margin. The window does not lower the number below 8,192. If by the estimate the input leaves less than that, the call is not refused but sent with the number it asked for, because an estimate may be wrong. The built-in model's server counts the input exactly. Then no margin is kept, and such a call is refused before it is sent if its input leaves less than 8,192 tokens, or less than it asks for if that is fewer. §6.12 "How long a reply may be" covers when Main may ask for more.

| Surface | Output-token budget |
|---------|---------------------|
| `LLMClient.chat()`, if the caller names none | 65,536 |
| Main (`context_budget`) | 65,536 in Low and Max. In Nano what the window leaves after the input, at least 8,192 and at most 65,536. Where the route's maximum and window are known, every mode, Nano too, may ask for more than that, up to 131,072, and beyond that up to a maximum that my human entered for this route |
| Any call of this table on the built-in model (`llm_local.local_context_limits`) | what the call asks for, but no more than a quarter of the window its server confirmed (256 if the quarter is smaller), and no more than 2,048 until it confirmed one |
| Pictures: `LLMClient.vision_query()`, `analyze_screenshot`, `vlm_query` | 32,768 |
| Memory drafts of Light (`consolidator.LIGHT_ANSWER_CEILING_TOKENS`) | 16,384 |
| Translation of the interface (`ouroboros/ui_translation.py`) | 16,384 |
| The decision about an evolution cycle after a task (`ouroboros/post_task_evolution.py`) | 65,536, the default of the client |
| Text of the pull request when a skill is published | 8,192 |
| Reading the verdict out of a review (`ouroboros/review_verdict_extraction.py`) | 8,192 |
| A check of Safety | `OUROBOROS_SAFETY_MAX_TOKENS` |
| A reviewer of a change, a result or a skill | `OUROBOROS_REVIEW_MAX_TOKENS` |
| A reviewer asked about a plan | 65,536 |
| The review of my whole system (`/review`) | 100,000 |
| The name of a work or a Project (`project_naming.llm_project_name`) | 256 |
| Test of a provider (`ouroboros/llm_probe.py`) | 16. On OpenAI, where Test asks for a tool call, 4,096. On the Kimi profiles and for the two GLM models on Hopscotch (§7.1), 512 |

### Default settings

One row for each key, with the default that ships in `ouroboros/settings_defaults.py`, before the launch, proposals and the deployment change it. Times are in seconds and money in US dollars unless a row says otherwise. A number above the range that a row names counts as its highest value; one below it counts as its lowest or, for `OUROBOROS_MAX_SUBAGENT_DEPTH`, `OUROBOROS_CONSCIOUSNESS_MAX_TASKS`, `OUROBOROS_PRESENCE_MAX_ACTIVE` and `OUROBOROS_GC_RETENTION_DAYS`, as the default. The page Settings refuses both where it shows the number, but the file, the launch and most keys of `POST /api/settings` take them without a word. A default of `unset`, or the words "only from the environment", marks a value that no settings file holds; `(empty)` and `""` both mean a blank. `(migrated)`, `(none)` and `(retired)` mark keys of older versions that are converted when the file is read; of these only the retired tier still counts in the environment. Variables named `OUROBOROS_UI_PUBLIC_*` are no settings: the server reads them once at its start, and `GET /api/ui/config` shows them to everyone who may use the interface. Without a network password that is anyone who reaches the port, so no secret belongs there (§4).

#### Keys and addresses of providers

| Key | Default | Description |
|-----|---------|-------------|
| OPENROUTER_API_KEY | "" | OpenRouter key |
| OPENAI_API_KEY | "" | Key for OpenAI itself |
| OPENAI_API_SURFACE | "" | Which OpenAI API is used: `chat_completions`, which a blank also means, or `responses`, which is saved if nothing is chosen and the connection had no key before, neither a saved one nor one from the launch. A key that replaces another one changes nothing here. A named connection has its own `api_surface`. |
| OPENAI_BASE_URL | "" | Older way to name an OpenAI-compatible server. It is used with `OPENAI_API_KEY`, and only while `OPENAI_COMPATIBLE_BASE_URL` is blank. |
| OPENAI_COMPATIBLE_API_KEY | "" | Key for the server in the next row |
| OPENAI_COMPATIBLE_BASE_URL | "" | Address of an OpenAI-compatible server. It gets only its own key; if that is blank, requests go without one. |
| OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED | "" | My human's consent to use a private server that does not say which program it runs, and so may drop part of the history. It is given as the server's address and saved as an id (§7.1 "Ollama and other private servers"). A Tailscale address needs none. |
| OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE | "" | How long Ollama keeps the model loaded after a reply, `15m` or `30m`. A blank leaves it to the server; one that my human chose also hides a value from the launch (§7.1 "A saved blank"). A named connection has its own `ollama_keep_alive` (CLIENT_CONTRACT §4). |
| CLOUDRU_FOUNDATION_MODELS_API_KEY | "" | Cloud.ru key |
| CLOUDRU_FOUNDATION_MODELS_BASE_URL | `https://foundation-models.api.cloud.ru/v1` | Cloud.ru address |
| GIGACHAT_CREDENTIALS | "" | GigaChat authorization key |
| GIGACHAT_USER | "" | GigaChat login, used with the password instead of that key |
| GIGACHAT_PASSWORD | "" | GigaChat password |
| GIGACHAT_SCOPE | `GIGACHAT_API_PERS` | Which GigaChat API the key is for |
| GIGACHAT_BASE_URL | `https://api.giga.chat/v1` | GigaChat address |
| GIGACHAT_VERIFY_SSL_CERTS | `true` | Whether GigaChat's TLS certificate is checked |
| GIGACHAT_PROFANITY_CHECK | "" | GigaChat's profanity check, passed on to its library as written |
| GIGACHAT_ACCESS_TOKEN | unset | Only from the environment: a temporary token for the built-in connection to GigaChat, enough access for a start (§7.1 "What is special about single providers") |
| ANTHROPIC_API_KEY | "" | Key for Anthropic itself |
| MINIMAX_API_KEY | "" | MiniMax key |
| MINIMAX_REGION | "" | MiniMax region, `global_en` or `cn_zh`. Blank means the launch value, else `global_en`; Settings saves `global_en` in place of a blank. |
| DEEPSEEK_API_KEY | "" | DeepSeek key, for models written `deepseek::…` |
| ZAI_API_KEY | "" | Z.ai key, for models written `zai::…` |
| ZAI_PLAN | "" | Which Z.ai plan pays: `payg`, by use, or `coding`, the Coding Plan. Blank means the launch value, else `payg`; Settings saves `payg` in place of a blank. |
| AIMLAPI_API_KEY | "" | AI/ML API key, for models written `aimlapi::…`. Like every provider key it is shown masked, and a skill gets it only if its manifest asks for it and a grant covers its current files (§13). A secret of my human's own with this name must be renamed, also in the manifests that use it. |
| OUROBOROS_CONNECTIONS | [] | The named API keys, one row each. Settings shows the keys masked, and they are not exported to other processes. A grant for this list gives a skill the list and none of the single keys above. For a row from the launch Settings offers Turn off but no Remove (§7.1 "Lists that the launch can fill"). |
| OUROBOROS_OR_PROVIDER | "" | How OpenRouter chooses the provider behind a model: `resilience` lets another provider take over when one fails, `repro` allows no other, or OpenRouter's own `provider` object as JSON. It governs conversations, web search and video. `off` sets nothing, also over a launch variable. A value I cannot read is not saved; brought by a launch variable or an edited file, it stops those three, because it may say where a request must not go. What was saved for a single model stands apart from this key (`state/serving_preferences.json`, §6.2 "OpenRouter serving controls & route awareness"). While that file cannot be read, no conversation is sent to OpenRouter, because it may say where a request must not go; fallbacks on other providers still answer. If my human limits the price for one work (`max_price`), each part they name replaces only that part of their standing limit. |
| OUROBOROS_EXTRA_CA_BUNDLE | "" | Path of a PEM file with certificates to trust besides the usual ones (§6.12, DEPLOYMENT) |

#### Engines, network, interface and updates

| Key | Default | Description |
|-----|---------|-------------|
| OUROBOROS_ENGINE_CONNECTIONS | [] | The named Claudexor engines on other computers, reached over SSH (§6.9) |
| OUROBOROS_ENGINE_TRUST | "{}" | For each trusted engine the store and the login that my human confirmed: the server's SSH host key and the user id there. New work goes there only while all of it still matches, so a new host key stops it too (CLIENT_CONTRACT §13). |
| OUROBOROS_ENGINE_SILENT_PERIODS | "{}" | How long a session on a trusted engine may run on after this installation went silent: 1, 2 or 4 hours if my human chose so, else 15 minutes. The choice is held with the engine's identity, counts for sessions that start afterwards and needs trust saved in the file: with trust from the launch alone it stays 15 minutes. An older version ignores it but may leave it in the file, and trust renewed there would bring it back. So set 15 minutes before going back to such a version, or look at the value again once this version runs (§6.9, CLIENT_CONTRACT §13). |
| OUROBOROS_ENGINE_SCOPES | "[]" | Which roles may send their content to which engine on another computer, as my human allowed it: Main, Safety, Light, Vision, Consciousness and the Main chat's own model. It is checked before each upload. Of the roles only Main can name a model on such an engine; the others get there by following Main. The Main chat, a room and a single work can each choose a model there for themselves. Sessions need only the engine's trust, and a room or a single work keeps its own consent (CLIENT_CONTRACT §13). |
| OUROBOROS_SUBAGENT_COMPUTERS | "{}" | On which computer a row of the helper catalog runs, be it an agent session or a model served by Claudexor: the id of the row and an engine's name or `local`. It stands apart so that older versions can still read the catalog. |
| OUROBOROS_NEW_SESSIONS_COMPUTER | "" | Where a new session of a helper starts if neither the request nor its row says it; blank or `local` means this computer. Reviewers look only at their own row, never here. The same holds for the second check of Safety where an old row marked `rechecks_flags` still does it: if another computer is set for that row, the check is refused and nothing is sent. |
| OUROBOROS_NETWORK_PASSWORD | "" | Password for everyone who does not come from this computer itself. Without it a server that listens on the network starts with a warning (DEPLOYMENT). While the settings cannot be read, a running server goes by what it read last, and one that has read nothing since its start lets nobody in from the network (§4). |
| OUROBOROS_SERVER_HOST | 127.0.0.1 | Address the server listens on. `ouroboros server --host` and the environment come before the saved value. Settings accepts only this computer or `0.0.0.0`; one particular network address must come from the launch. It changes with a restart. `0.0.0.0` means every network, as in Docker (§8). |
| OUROBOROS_CLI_START_TIMEOUT | 90 | Only from the environment: how long the command line of the installed app waits for the app that it opened |
| OUROBOROS_TRUST_NONLOCAL_BIND_WITHOUT_PASSWORD | unset | `1` lets Settings save a network address without a password. Cyber Pro allows this anyway. |
| OUROBOROS_HOST_SERVICE_PORT | 8767 | Port of the Host Service, open only to this computer (§12) |
| OUROBOROS_MCP_PUBLIC_BASE | unset | Only from the environment: the public address of this server (`https://host[:port]` without a path) for signing in to MCP servers that read a document about the client. The document stands at `/auth/mcp-client.json` (§4). |
| OUROBOROS_UI_DIR | "" | Which interface the server shows (§4): blank for the built-in one, `none` for no main page (setup and sign-in stay built in), or an absolute folder with an `index.html` that my human trusts and that may bring its own setup and sign-in pages. A folder that cannot be used leaves the built-in one, with the reason in `GET /api/state`. It changes with a restart. A saved value, a blank too, comes before the launch; other saves never write this key by themselves, and it is not exported. |
| OUROBOROS_FILE_BROWSER_DEFAULT | "" | The one folder in which the file view reads and changes files; nothing outside it can be reached there. If it is blank, a visitor from this computer sees the home folder, and anyone else is refused. If the folder is set but not there, as on an unplugged disk, everyone is refused. |
| OUROBOROS_UI_LANGUAGE | "" | Language of the interface as a BCP-47 tag; a blank means that nobody chose one. Only `POST /api/ui/i18n/language` writes it; the Host Service uses the same writer when a skill passes on my human's `/language`. It works at once (§3). |
| OUROBOROS_UI_TRANSLATION_TIMEOUT_SEC | 120 | Limit of one batch of translation, the wait for a free place included, from 10 to 600 |
| OUROBOROS_UPDATE_CHANNEL | `stable` | Where updates come from: `stable`, `qa` or `development` (§8) |
| OUROBOROS_MANAGED_UPDATE_FETCH_TIMEOUT_SEC | 300 | Limit for fetching an update, the wait for its lock included, from 30 to 1,800 |
| OUROBOROS_RESCUE_GIT_TIMEOUT_SEC | 300 | Limit for each Git process that saves unfinished work before an update, a restart, a restore or a rollback, or that takes over my own changed code, from 30 to 1,800 |
| OUROBOROS_DISABLE_MANAGED_UPDATES | unset | `1` keeps the checkout as it is: no start or restart moves it to another version, not even when it fails its import test, and the check for updates every six hours is off (`supervisor/git_ops.py`). An update that my human asks for still runs. |
| OUROBOROS_RESTART_DRAIN_MAX_SEC | 120 | How long a restart that I ask for waits for running work, from 0 to 1,800; 0 does not wait. A restart that my human orders never waits: it stops the running work at once. |
| OUROBOROS_DESKTOP_KEEP_RUNNING | false | My human's consent that closing the window leaves the app running in the background. This works on Windows and macOS as long as their icon for it is showing; on Linux closing the window always ends the app (`ouroboros/launcher_background.py`). As long as the file does not hold it, my human has not been asked yet, and closing the window asks; only a saved `false` is a no. |

#### Models of the roles

| Key | Default | Description |
|-----|---------|-------------|
| OUROBOROS_MODEL | google/gemini-4-hydrogen | Main model. Saved blank, the shipped one runs. |
| OUROBOROS_MODEL_LIGHT | openai/gpt-6-luna | Light model, for small calls and memory drafts. Blank follows Main. |
| OUROBOROS_MODEL_VISION | "" | Model that looks at pictures and media for me. Blank follows Main, but Main is then not the only one: a question about a picture goes to the first of my models that is known to take pictures: the one at work, then Main, Light and the fallbacks. If none is known to, it goes to the first one that is not known to refuse them. And `vlm_query` then sends no video, audio file or PDF (§6.14 "Vision and local image evidence"). |
| OUROBOROS_MODEL_CONSCIOUSNESS | "" | Model of my own life between tasks. Blank follows Main. |
| OUROBOROS_MODEL_SAFETY | (empty) | Model that checks actions. Blank follows Light, then Main. Outside Cyber Pro only three of my human's own entry points change it: the setup, the endpoints of Safety and the card of a focus that waits for a model. Outside Cyber Pro an ordinary save that chooses Main or Light is refused too if a blank Safety would move with that choice. But if Safety moves only because a Light or Main that nobody chose follows a new access, the save goes through and is recorded. If the rules of the deployment name a checker, that one replaces it (§7.1 "How a setting gets its value", DEPLOYMENT). |
| OUROBOROS_MODEL_SAFETY_RECHECK | (empty) | Optional second checker. It reads a flagged action without seeing the first verdict, and its verdict replaces the first if it answers (§6.1 "Safety Supervisor outcomes"). The host asks it for `high` effort, unless the model's name sets a level; an old marked row keeps its own. It runs on this computer's engine, the built-in model or a key, never on an engine elsewhere. Blank means Off, unless the helper catalog is on and a row that is on still carries the old mark `rechecks_flags`; saving here ends that mark. A checker of the deployment switches it off. Outside Cyber Pro only my human chooses it, its account and its tier. Written through `/api/owner/safety-model`, used from the next task. |
| OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT | (empty) | Account of the second checker; blank leaves the choice to the engine. It is a key of its own so that an older version can still read the accounts of the roles. |
| OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING | (empty) | Processing tier of the second checker: `standard`, `fast` or `economy`. Blank asks for none. |
| OUROBOROS_MODEL_FALLBACKS | openai/gpt-6.1-terra | Models that are asked in this order when the first one fails, separated by commas. Safety uses the same chain when its model was asked and gave no answer, except when a request that was sent has no known end, as after a timeout (`OUROBOROS_SAFETY_CALL_TIMEOUT_SEC`). It also uses the chain after a Codex refusal for `cyber_policy`, unless the focus is a turn in an outside chat or works for one (§6.1 "Safety Supervisor outcomes"). If the provider of its model has no key, the chain does not take that model's place. If the model was chosen for Safety itself, the action is held. If Safety has no model of its own, the built-in model checks as long as the box Local of any role is ticked, and the chain is asked only if the built-in model gives no answer; if no box is ticked, work of my own accord that is checked at `full` is held, and all other work goes on unchecked, with a note. A checker of the deployment never uses it. This key is not guarded like Safety's own model: any ordinary save can change it. A saved blank means none (but see "The built-in model as the only fallback"). |
| OUROBOROS_MODEL_ACCOUNTS | {} | Which account of a subscription each role uses. Without an entry the engine chooses; only Safety then takes the account of the role it follows (§6.2 "Roles, accounts and context"). |
| OUROBOROS_MODEL_PROCESSING_PREFERENCES | {} | Processing tier of each role. A role that names no model of its own and has no entry takes the tier of the role it follows (`model_slots.ROLE_FOLLOWS`), except `ultrafast` (see the next sentence); a role with its own model then asks for none. Of the roles only Main can be set to `ultrafast`, and only Safety inherits it from there; the Main chat has a tier of its own (`OUROBOROS_MAIN_CHAT_PROCESSING`). |
| OUROBOROS_PROCESSING_PREFERENCE | (retired) | The single tier of older versions. While the file keeps this tier, it is used wherever neither the saved map of tiers nor the one of the launch names a tier: for Main, for the Main chat if it has a model of its own, and for each role that has one, a proposed one included, but never for a fallback. Each active room of a Project with a model of its own and no tier got it once, when the installation was updated. Replacing or unsetting the whole map ends this; choosing the tier of one role does not. As a variable this key comes after everything a role inherits. |
| OUROBOROS_MODEL_CONTEXT_WINDOWS | {} | Limit that my human sets for the context window of each role, in tokens; 0 means Auto. It holds even where the route has accepted a larger request (§6.6). Ollama loads the largest one that any role names for the same connection and model (§7.1), and a larger one needs more memory. It only sizes requests: a larger window makes no model a reviewer, and choosing a window pins no account. If Main is set to a model of Claude Code, a room or a work that chose this model by the same name on the same engine shares the window of Main, as long as both leave the account on Auto and no smaller window is stated. |
| OUROBOROS_MAIN_CHAT_MODEL | "" | Model for new work in the Main chat, and the first model of a new room. Blank means whatever Main runs on at that moment. |
| OUROBOROS_MAIN_CHAT_PROCESSING | "" | Tier of the Main chat. `ultrafast` counts only for the model and account it was chosen for, and on an API only while that connection stands in the file exactly as it was saved; its label alone may change. After any other change it reads as Default until my human chooses it again. |
| OUROBOROS_MAIN_CHAT_RULES | false | Whether my human's routing rules choose the model for new work in the Main chat. The composer switches it on, once my human has confirmed the rules in Settings → Models. Choosing a model there, or my `switch_model(scope="new")` at my human's word, switches it off. |
| OUROBOROS_MODEL_ROUTING | None | My human's routing rules and the models that tools of skills may use (`ouroboros/routing_policy.py`, §13). Each consent holds for one recipient. A consent for a skill, whether the skill decides or its tool uses a model, also holds only for exactly the accepted files of that skill and for this installation, so an update asks again. |
| OUROBOROS_MODEL_HEAVY | "" | Role that no longer exists. It is read only to convert old helpers, to run a saved helper task that names no row of the catalog, and to name calls of its model on the Costs page. It is not among `ACTIVE_MODEL_SETTING_KEYS`. |
| OUROBOROS_MODEL_DEEP_SELF_REVIEW | (migrated) | Becomes a helper row for deep reviews in `OUROBOROS_SUBAGENTS`, without the mark Reviewer, if the old seats are converted with it and name no deep reviewer of their own; otherwise it is dropped (§6.5) |
| OUROBOROS_IMAGE_INPUT_MODE | auto | What a model gets when a picture is to be shown to it: `inline` always the picture, `caption` always a description, `off` always a note; `auto` the picture, unless the route says that it takes none, then a description or a note. All this is about the requests of my own work: when I ask a model about a picture with a tool (`vlm_query`, `analyze_screenshot`), it gets the picture in every mode, with `off` too. The built-in model and GigaChat never carry pictures, not even with `inline`: they get words in place of them. When a route has refused a request with pictures, the round is tried once more without those that may be the cause, and if that try is answered they stay out of its requests for the rest of the task, with words in their place (`ouroboros/vision_routing.py`, §6.14 "Vision and local image evidence"). |
| OUROBOROS_VISION_CAPTION_TIMEOUT_SEC | 90 | Limit for describing a picture in words |

#### Requests to models

| Key | Default | Description |
|-----|---------|-------------|
| OUROBOROS_MODEL_MAX_CONCURRENCY | "" | How many requests may run at once in the whole installation for one model, account and address, or for one program on my human's own computer. The rest wait, and a turn that my human waits for goes first; on my human's own computer it even cuts off a running background request, which is sent again later (§6.16 "My human's own server: one line for everybody"). Blank means 1 for the built-in model and for a server that proved to be local and is reached directly, and no limit elsewhere. At a limit of 1 the built-in model's counts and the Test in Settings wait in the same line. Zero or less removes the limit. Claudexor has a queue of its own. Settings → Models shows the key under More. |
| OUROBOROS_TRANSIENT_RETRY_MAX | 6 | How often one model is asked in one round when it fails for a passing reason, the first time included. The key can only raise the caller's own number: a value below it has no effect (§6.12). |
| OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL | 1 | How often each fallback is asked in one walk, 1 or 2 |
| OUROBOROS_SERVED_MODEL_REDOS | 2 | How often a round through Claudexor is asked again when another model answered than the one asked, from 0 to 5 (where it applies: §6.12) |
| OUROBOROS_LLM_TRANSPORT_READ_TIMEOUT_SEC | 2700 | Longest silence on the connection of a model call, from 60 to 7,200 (§6.12). Anthropic's own API does not use it. There the limit is 120 seconds, and with that much time or more the host asks for a stream, for a reviewer too, so that the limit bounds only a silence. |
| OUROBOROS_PROMPT_CACHE_TTL | 1h | Lifetime that is asked for the prompt cache where a provider lets me choose, also through Claude Code if the engine offers it: `5m` or `1h`; `default` leaves the marks as they are (§6.12) |
| OUROBOROS_RETURN_REASONING | true | Whether OpenRouter is asked to return the reasoning. Other routes do not get this field. `false` only leaves it out of the reply: the model thinks at the same effort, and later rounds go on without it. |
| OUROBOROS_REASONING_SUMMARY | auto | `auto` shows, in the details of the card, the reasoning that the provider returned for a round in which I use tools and say nothing; `off` hides it. What is shown there is a copy that is never part of the history and never sent; reasoning that a provider expects back is sent whatever is chosen here (§7.1). |
| OUROBOROS_PROJECT_NAMING_TIMEOUT_SEC | 60 | Limit for naming a work or a Project |
| OUROBOROS_PROJECT_NAMING_ASYNC_TIMEOUT_SEC | 8 | How long the page waits for the name when a card becomes a Project (`ouroboros/gateway/projects.py`) |
| OUROBOROS_CLAUDE_MODEL_SOURCE | false | Whether Claude Code may serve as a source of models in Claudexor. It counts from the engine's next start (§6.2 "Caller-owned subscription model calls") and reaches only the engine that I start on this computer; for an engine elsewhere it is chosen there. |
| OUROBOROS_CLAUDEXOR_QUOTA_REFRESH_TIMEOUT_SEC | 90 | Limit for asking the engine to read quotas again or to use a reset of an account, from 1 to 90 |
| OUROBOROS_CLAUDEXOR_HARNESS_INSTALL_TIMEOUT_SEC | 300 | How long Connect watches an agent program being installed. When the time is up, the installation goes on. |

#### Context, access and effort

| Key | Default | Description |
|-----|---------|-------------|
| OUROBOROS_CONTEXT_MODE | low | Main's context mode: `nano`, `low` or `max` (§6.6). An existing file without it means `max`. Outside Cyber Pro only my human changes it. |
| OUROBOROS_CONTEXT_MODE_AUTO_LOW | false | Trace of older versions, which could lower the mode by themselves. `false` says that this did not happen, so every save writes it beside a saved mode. A saved `low` without this `false` reads as `max`, and the file is then rewritten to `max` (`ouroboros/context_mode_compat.py`). |
| OUROBOROS_STANDING_TOOLS | "" | Tools whose definitions are in view from the start of a task in Low and Max, besides the set that always is: names of tools and skills, `ext_<slug>` or `mcp_<server>`, separated by commas (§6.1 "Tool capability and execution"). It gives no right to use them. |
| OUROBOROS_RUNTIME_MODE | advanced | Access: `light`, `advanced`, `pro` or `cyber_pro` (§6.1 "Safety and runtime mode"). It changes with a restart. |
| OUROBOROS_EFFORT_TASK | medium | How hard I think in Main or a Project. A helper on Auto starts at the effort of the focus that started it, within the two limits below, and at this one if that effort is not known. |
| OUROBOROS_EFFORT_MIN | low | Lowest effort of Main's helpers (`settings_scales.effort_range`) |
| OUROBOROS_EFFORT_MAX | high | Highest effort of Main's helpers. A level in the name of the model or one fixed on a row counts as it is, also outside both limits, and in Cyber Pro so does a level that I ask for (§6.7 "Reasoning effort, and what a room's choice reaches"). Reviewers, evolution and wakes on Auto start here. |
| OUROBOROS_EFFORT_REVIEW | (migrated) | Fills the effort of old review seats that name none, and that of the shipped reviewers if the old seats were saved blank |
| OUROBOROS_EFFORT_SCOPE_REVIEW | (migrated) | Fills the effort of old scope reviewers that name none |
| OUROBOROS_EFFORT_DEEP_SELF_REVIEW | (migrated) | Fills the effort of a converted helper for deep reviews that names none. Alone it creates no row. |

#### Work, helpers and time

| Key | Default | Description |
|-----|---------|-------------|
| OUROBOROS_MAX_WORKERS | "" | How many tasks may work at once, helpers, scheduled work and evolution included, whatever room they belong to. Turns of a conversation and my own wakes do not count, and neither does a task that sleeps or waits for my human, its helpers, a message, a review or a delegated run. A task that waits for its model keeps its place, also while the provider cannot be reached or a quota is used up, so an outage does not start the rest of the queue. Blank sets no number: free memory decides. |
| OUROBOROS_SUBAGENTS_MODE | auto | Main's choice whether I hand work to helpers and to delegated runs: `off` not at all, `auto` where I find it worth it, `swarm` at every step and as widely as my models allow, which costs more. A Project has its own. Scheduled work follows `off` but takes `swarm` as `auto`; my own wakes, evolution and outside chats do not look at this choice and are always on `auto` (§6.3). |
| OUROBOROS_SUBAGENTS | "" | The catalog of helpers and reviewers (`ouroboros/configured_subagents.py`, §6.3). It is not exported. |
| OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT | "" | How many helpers of one root task may work at once. Blank sets no number. Others wait, but a running helper that has no running helper of its own may still start one, so that a wide first level does not starve a deep one. No root has more than 500 waiting and running (`ouroboros/runtime_limits.py`). |
| OUROBOROS_MAX_SUBAGENT_DEPTH | 3 | How many levels of helpers may stand below a root task, from 0 to 10; 0 allows none |
| OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS | "" | Whether helpers may change files. Blank or `auto` follows Access (§6.3). |
| OUROBOROS_SUBAGENT_HARNESS | "" | The one agent program of older versions. It is converted into a row of the catalog, and a review without a target may still use it (§6.10). |
| OUROBOROS_SUBAGENT_PROFILE | "" | The account that belongs to it |
| OUROBOROS_HELPER_INPUT_RESERVE_BYTES | unset | Only from the environment: how many bytes must stay free on the disk when files are copied for a delegated run or a helper on this computer. Unset or 0 switches the check off; a value that is no whole number refuses every start that has to copy (DELEGATED_ADMISSION §3b) |
| OUROBOROS_MAX_ROUNDS | unlimited | Most rounds of one task. It is read when the task starts. |
| OUROBOROS_TASK_ABS_CEILING_SEC | unlimited | Longest time a task may work on its answer, whatever it is doing. The work on my memory after a root's settled answer is not ended by it. Pauses, waits for quota and the time that a task sleeps while it waits for others do not count, and turns of a conversation are exempt. |
| OUROBOROS_TASK_IDLE_TIMEOUT_SEC | 900 | How long a task may be silent before it draws attention (§5.1 "Time limits and silence"). In a voice call it is also how long a new connection, which is to replace the serving one, waits for the usage ledger while that is busy, before it gives up (§13.1). |
| OUROBOROS_TOOL_TIMEOUT_SEC | 600 | Limit for one call of a tool, unless the tool's own time is longer: then that counts, so this number can lengthen but not shorten. A few tools that only wait have no limit. For a command it is the limit if the call names none. |
| OUROBOROS_FINALIZATION_GRACE_SEC | 120 | Time for a task's last answer, from 0 to 300: before a deadline, after the limit of its lifetime, and when my human stops it with Wrap up. With 0 it is ended at once, without a last answer. |
| OUROBOROS_DIRECT_TURN_STOP_WAIT_SEC | 2 | How long Stop waits for the running round of a chat turn before it finishes the stop later, from 0 to 10 |
| OUROBOROS_SUPERVISOR_LIVENESS_DEADLINE_SEC | 90 | How long the supervisor, or a turn that runs inside the server, may give no sign before the watchdog acts; 0 switches it off. Only a live call and a turn for which no worker could start run there, and no other turn is watched by this number. A stalled supervisor is only written to `supervisor.jsonl`; when such a turn falls silent, the host also advises `/restart`. The watchdog ends no stalled thread and frees no lock that such a thread holds. The number is read once, so a change counts from the next start. |
| OUROBOROS_PRESENCE_MAX_ACTIVE | 2 | How many turns in outside chats may run at once in all processes (Settings offers 1 to 20) |
| OUROBOROS_GC_RETENTION_DAYS | 7 | After how many days what may be deleted is deleted, from 1 to 365 (`ouroboros/retention.py`, PERSISTENCE) |

#### Budgets and prices

| Key | Default | Description |
|-----|---------|-------------|
| TOTAL_BUDGET | 200.0 | Budget of the whole installation for known spending. Zero or less means no limit. Settings and the setup refuse to save such a value, so it comes from the launch, as long as the file holds no number, or from a file written by hand. Undo puts back such a value if it was saved before. The file is read before every paid call (§6.2 "Monetary authority and projections"). If it holds a blank, this check takes the launch value, which may be a zero, and the default only if the launch gives none, although Settings shows the default. A contributor's review that runs apart does not read this key: it has a limit of its own (`OUROBOROS_REVIEW_RUN_CAP_USD`, §6.4 "Surfaces and money admission"). |
| OUROBOROS_MONTHLY_BUDGET_USD | unlimited | A sum for each month, in dollars. While it is set, it alone limits the money of the whole installation, counts only what this month spent and starts over on the first, and the total budget waits until it is removed. `unlimited` means no month: the save that removes the sum writes this word or, as an Undo, takes the key out. Settings refuses a blank, zero and a word. Read only from the file and never exported (§6.2 "Monetary authority and projections"). |
| OUROBOROS_BUDGET_TIMEZONE | "" | The zone at whose midnight the months of that sum turn. The save of the first sum writes it (`owner_settings.settle_month`): the zone of the page that saves, else the one the ledger already counts its days in, else this computer's, else UTC. It then stays, so a raise from another country moves no midnight. To change it, remove the sum and set it again. |
| OUROBOROS_MONTHLY_BUDGET_SINCE | "" | When the first sum was saved |
| OUROBOROS_MONTHLY_BUDGET_RAISED_AT | "" | When the sum was last raised, an Undo that brought a higher one back included. The three keys are written with the sum in one save, leave with it, and a posted value is ignored. |
| OUROBOROS_PER_TASK_COST_USD | 50.0 | Budget that a new work gets for itself and all its helpers, over confirmed and estimated cost. A work that has begun keeps its own, and Continue shares it. Requests already under way may end above it (§6.2 "Monetary authority and projections"). Once it is spent, the work starts no delegated run either, new or continued, not even one that a subscription pays for (§6.3). As for the total budget, zero or less means no limit, and Settings refuses to save it. |
| OUROBOROS_MANUAL_PRICING | "" | My human's own prices for routes without a catalog, as JSON in dollars for a million tokens. Read live (`ouroboros/manual_pricing.py`). |
| OUROBOROS_PRICING_TTL_SEC | 21600 | How long a price catalog that was read is used, at least 60 |
| OUROBOROS_RUB_USD_RATE | "" | How many roubles one dollar costs, entered by hand, for Cloud.ru's prices. Without it the host cannot work out the price of a paid Cloud.ru call from the catalog, so the call counts towards no budget unless the provider itself reports a charge. |

#### Searching and folders

| Key | Default | Description |
|-----|---------|-------------|
| OUROBOROS_WEBSEARCH_BACKEND | auto | Where `web_search` looks: `auto`, one source, or a skill written `plugin:<skill>` (§6.14 "Web access mechanisms (three distinct paths — do not conflate)") |
| OUROBOROS_WEBSEARCH_MODEL | "" | Model for `web_search`; blank takes the model that my code recommends for the source (§6.14 "Web access mechanisms (three distinct paths — do not conflate)") |
| OUROBOROS_WEBSEARCH_APPROVAL | None | Which skills my human confirmed as receivers of searches |
| OUROBOROS_WEBSEARCH_TIMEOUT_SEC | 480 | Limit for one attempt of `web_search`, from 30 to 3,600. One search may make several, so the whole call may take more than twice as long. |
| OUROBOROS_MAIN_WEB_SEARCH | off | `on` lets the model that works on a task search the web by itself while it answers. This is a tool of OpenRouter, so on every other route it does nothing (§6.14 "Web access mechanisms (three distinct paths — do not conflate)"). |
| OUROBOROS_MAIN_WEB_SEARCH_ENGINE | auto | Which engine that search uses. `auto` leaves the choice to OpenRouter; any other text goes to it unchecked as the name of an engine. |
| OUROBOROS_MAIN_WEB_SEARCH_MAX_TOTAL_RESULTS | 10 | Most results of that search in one answer; zero sets no limit and does not switch the search off |
| OUROBOROS_SEARCH_CODE_WALL_SEC | 45 | Longest time for `search_code` and for a `query_code` that reads the structure of code, at least 5 |
| OUROBOROS_USER_FILES_ROOT | "" | Only from the environment: the folder that stands for my human's files instead of the home folder. Where my commands run on this computer itself, `~/` in a path of my file tools means it too. If it is set, an existing folder can be chosen for a Project only inside it: in the dialogs, in the local `ouroboros interactive`, with `manage_project_folder` and with `start_task(source=…)`. Where a deployment runs the work in containers of its own, a folder that my human chooses must also lie inside the paths that are mapped there (DEPLOYMENT "Execution domain"). A folder that I give as `start_task(workspace_root=…)` may lie outside the folder of this key, though in such a deployment no command runs in it outside the mapped paths. It can also become the folder of the Project (§6.15 "Project registry and lease"). |
| OUROBOROS_DELIVERABLES_ROOT | "" | Folder for files that I make for my human without naming a place. If I give only the name of a file, and a file or folder with that name already exists at the top of their files, the name means that one and not a new file in this folder. Blank means `Deliverables` in the parent folder that it shares with the Projects and the worktrees (§7.1), or inside `OUROBOROS_USER_FILES_ROOT` if that is set, because my file tools then refuse everything outside it, except in Cyber Pro and for a root that works in a folder outside my own code. A folder saved here must then lie inside it too. |
| OUROBOROS_SUBAGENT_WORKTREE_ROOT | "" | Folder for the working copies that I make and clean up by myself: those of helpers and of delegated runs, and my own unfinished changes to my code. It may not overlap my repository or my data. Saved blank it is the default again. |
| OUROBOROS_SUBAGENT_PROJECTS_ROOT | "" | Folder in which a new Project gets its own folder. It may not overlap my repository or my data, and Projects that exist stay where they are. Saved blank it is the default again. |

#### Safety, reviews and tests

| Key | Default | Description |
|-----|---------|-------------|
| OUROBOROS_SAFETY_MODE | light | How much of my human's work Safety checks: `full` (+ Commands in Settings), `light` (Outgoing) or `off`. An existing file without it, and any other text, mean `full`. An installation without a settings file has `light`, the default, even if it is an older one; such an older one is told so once (`upgrade_notices.fileless_coverage_notice`). Outside Cyber Pro only my human changes it (§6.1 "What Safety reads"). |
| OUROBOROS_CONSCIOUSNESS_SAFETY_MODE | full | The same three levels for my own wakes, for outside chats and letters, and for what they start. But an existing file without it takes the level saved for my human's work, `off` too, and an installation without a settings file has `full`. Any other text means `full` here as well. Outside Cyber Pro only my human changes it (§6.1 "What Safety reads"). |
| OUROBOROS_SAFETY_OWNER_RULES | (empty) | My human's standing rules, given word for word to every mind that acts, to delegated runs and to each check. A change reaches the next task or turn, not one that already runs. Outside Cyber Pro only my human writes them. |
| OUROBOROS_SAFETY_MAX_TOKENS | 2000 | Most tokens of one answer of Safety. What its model thinks counts as well, so a model that thinks long needs more, up to 16,384. If neither its first answer nor the one second try brings a readable verdict, the action is held. In Cyber Pro that stops only a message, a call to an MCP server and what was flagged before in the same tree; everything else runs with a note (§6.1 "Safety Supervisor outcomes"). |
| OUROBOROS_SAFETY_CALL_TIMEOUT_SEC | 60 | Limit for one call of Safety, from 5 to 600; a slow model needs more. If it runs out after the request was sent, no fallback is asked and the action is held, with the same exception for Cyber Pro as in the row above. There is one more exception: if Safety has no model of its own and the built-in model checks only because a blank Light follows a Main that runs on it, or because the provider of the model that Safety follows has no key, whatever was not flagged before goes on unchecked with a note, except work of my own accord that is checked at `full` (§6.1 "Safety Supervisor outcomes"). |
| OUROBOROS_TASK_REVIEW_MODE | auto | Whether the result of a task is reviewed (§6.7 "Result review"): with `auto` when I ask for it, with `required` also by the host before delivery, if a root task produced something that nobody has reviewed, with `off` never, even if I ask |
| OUROBOROS_REVIEW_MAX_CYCLES | "2" | How often a work may pay for reviews, counted apart for changes, results and skills. For changes a Continue goes on with the same count; for results and skills each root task counts anew. A review of a skill that my human starts by hand counts for each version of the skill. Asks about a plan and the review of my whole system (`/review`) are not counted. `unlimited` sets no number (§6.4). |
| OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC | unset | How long a review waits for one reviewer. A later answer is kept and can still be collected. Unset, a reviewer that reads the work itself is held only by the task's deadline and lifetime, because it makes many requests. A reviewer with a packet ends with its request. |
| OUROBOROS_REVIEW_MAX_TOKENS | 65536 | Only from the environment: tokens asked for the reply of a reviewer of a change, a result or a skill, from 8,192 to 65,536. Only while it stands at 65,536 may a route that states a window of 262,144 tokens or more get more than this range, up to 131,072. |
| OUROBOROS_ACCEPTANCE_MAX_IMPROVEMENT_PASSES | (none) | Any number in the file except the old default 1 becomes `OUROBOROS_REVIEW_MAX_CYCLES`, one higher and at least 1, if that key is missing. In the environment it does nothing. |
| OUROBOROS_REVIEWER_SLOTS | (migrated) | The seats of older versions, read as reviewer rows of `OUROBOROS_SUBAGENTS` until a save writes those (§11.4); §7.1 "How a setting gets its value" says when they are not. The state before the conversion stands under `before` in `state/review_migrations/<ts>-slots-to-pool.json` (PERSISTENCE). |
| OUROBOROS_PREFLIGHT_TIMEOUT_SEC | unset | Limit for a chosen part of the tests before a commit (`ouroboros/preflight_runner.py`). Unset there is none; the whole suite and an official update ignore it. |
| OUROBOROS_PREFLIGHT_SERIAL | unset | `1` runs the tests before a commit, the whole suite too, one after another in one process. The tested code does not see the variable. |
| OUROBOROS_PREFLIGHT_KEEP | unset | Only from the environment: `1` keeps the throwaway checkout in which the tests before or after a commit ran, so that somebody can look for the fault. Do not leave this on: every run then leaves its checkout behind, and a test that was already red before the change makes the run fail. Otherwise the host sets the checkout back to the state before the change and runs a red test there too, but it never sets back a kept one. |
| OUROBOROS_PRE_PUSH_TESTS | 1 | Only from the environment: any value other than `1`, the default, leaves out the tests before and after a commit (§6.4 "Commit preflight"). The tests of an official update's resolution, and those after a commit of Evolution, run all the same. |
| OUROBOROS_PREFLIGHT_TEST_WORKERS | unset | Only from the environment: how many tests should run side by side. Unset it is the number of processor cores. Memory and other runs may lower it (`ouroboros/test_parallelism.py`), and the tested code does not see it. |
| OUROBOROS_OBSERVABILITY_KEEP_RAW | unset | `1`, `true`, `yes` or `on` keeps the secrets in the private records of my calls, where they are otherwise masked, unless the writer of a record has a rule of its own. So the copy of a request as it was sent is masked even then, and a request and answer through Claudexor keep their secrets even without the switch; the field `full_payload_custody` of a record says which holds. The switch is meant only for finding a fault on a computer that my human trusts. |
| OUROBOROS_CHROMIUM_SANDBOX | unset | `off`, set by the administrator, starts my browser without Chromium's own sandbox (§6.5) |

#### Skills and MCP servers

| Key | Default | Description |
|-----|---------|-------------|
| OUROBOROS_SKILL_SOURCES | "" | Where skills come from (§13). Blank means a list of the built-in skills, the hub, ClawHub and My folder, put together from the keys below and not written down; an empty list, as `[]` or as the text `"[]"`, means none but My folder. A saved source that this version cannot use stays saved but serves nothing, and the others work. A value that is no list at all connects nothing but My folder, and no source can be changed until it is repaired or removed. Extensions › Sources gives the reason for both. Use defaults… there deletes a value that is no list, which leaves the key blank. |
| OUROBOROS_HUB_CATALOG_URL | `https://raw.githubusercontent.com/razzant/OuroborosHub/main/catalog.json` | Address of the catalog behind the two rows of the hub. It is a raw `catalog.json` on GitHub, which also names the branch, or the address of a Git repository itself. A raw file on another host does not work here: give the address of its repository instead. |
| OUROBOROS_CLAWHUB_REGISTRY_URL | `https://clawhub.ai/api/v1` | Address of ClawHub. Only `clawhub.ai`, `www.clawhub.ai` and `registry.clawhub.ai` over https and a server on this computer are accepted; any other host is refused. |
| OUROBOROS_SKILLS_REPO_PATH | "" | My folder: a folder of my human's with skills. It counts even when a list of sources is saved. A changed folder counts fully only from the next start. |
| OUROBOROS_SKILLS_REPO_NAME | "" | The name shown for My folder. It is only a name: it selects no folder and makes none trusted. |
| OUROBOROS_SKILL_SOURCE_SUGGESTIONS | "" | Sources that this build offers under Add source. None of them is connected by itself. |
| OUROBOROS_STARTER_SKILLS | "" | Which skills come ticked in the first setup, and are installed by an installation that skips it: a JSON list of ids, for example `["builtin/telegram"]`, or the text of one. The id of a skill from ClawHub also names its author: `clawhub/<author>/<name>`. Blank means the recommended ones; an empty list, and any text that is no such list, none. Built-in ones come before those from Git. |
| OUROBOROS_STARTER_SKILLS_TURN_ON | true | Whether those skills are switched on when they are ready. An Off of my human stays. |
| OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS | true | Whether the built-in skills are trusted while the list of sources has no row for them, because none was saved or because it was removed; `false` has them reviewed first. A saved row decides instead. If that row or the whole list cannot be used, they are reviewed first whatever this key says. |
| OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS | true | Whether accepting a skill also grants the permissions and keys it asks for (§13). A key of the host's own, such as a provider's, is granted even before it is saved. A custom key or the list of MCP servers that is saved only later waits for my human's grant. While it is on, the review of a skill that I wrote also switches that skill on the first time (§6.5). |
| OUROBOROS_SKILL_LIFECYCLE_TIMEOUT_SEC | 1800 | How long a job on a skill (installing, updating, reviewing, granting, switching or removing it) waits for its turn, because only one changes skills at a time: this long for the lock inside its process, and as long again for the one between processes. A review lets both go while its reviewers read. When the time is up, the waiting job fails. The running one is not stopped, and if it hangs, only a restart frees the others. |
| OUROBOROS_SKILL_LIFECYCLE_STALE_SEC | 1800 | Only from the environment: from which age on a running job on a skill is shown as running too long. It stops nothing. |
| OUROBOROS_SKILL_REVIEW_JOB_STALE_SEC | 7200 | Only from the environment: how long a running review of a skill may give no sign of life before it counts as interrupted. Its card shows the silence after five minutes. |
| OUROBOROS_SKILL_REVIEW_TOOL_TIMEOUT_SEC | 1800 | Only from the environment: the limit of a call of `skill_review`, `toggle_skill` or `skill_owner_action`. In this row and the two above, zero and anything that is no whole number mean the default. |
| MCP_ENABLED | false | Whether MCP servers are used (§6.5) |
| MCP_SERVERS | [] | The saved MCP servers. They are not exported, and a change reads their tools again. A skill gets this list only with a grant for it, because its rows hold tokens and sign-in headers (§6.5). |
| MCP_TOOL_TIMEOUT_SEC | 60 | Limit for one call to an MCP server or one reading of its tools |

#### The built-in model

| Key | Default | Description |
|-----|---------|-------------|
| LOCAL_MODEL_SOURCE | "" | Path of a model file or the name of a repository on Hugging Face |
| LOCAL_MODEL_FILENAME | "" | The GGUF file in that repository. If the model is split into several files, name the first one: the others are loaded with it, and a later one is refused. |
| LOCAL_MODEL_CONTEXT_LENGTH | 80000 | Context window in tokens that it is loaded with |
| LOCAL_MODEL_N_GPU_LAYERS | -1 | How many layers run on the graphics card: -1 means all if possible, 0 none |
| LOCAL_MODEL_CHAT_FORMAT | "" | A chat format in place of the one in the model file. Saved blank, the file decides, also against the launch. |
| LOCAL_MODEL_PORT | 8766 | Port of its server |
| OUROBOROS_LOCAL_CACHE_MAX_MIB | 160 | Only from the environment: how many MiB of memory the built-in server may use to keep the state of a model with recurrent layers between two requests; 0 switches this off (§6.16 "Local servers: what they can reuse"). It is read when that server starts. |
| USE_LOCAL_MAIN | false | Main runs on the built-in model |
| USE_LOCAL_LIGHT | false | Light runs on it |
| USE_LOCAL_CONSCIOUSNESS | false | My own life between tasks runs on it |
| USE_LOCAL_FALLBACK | false | The fallbacks run on it |
| USE_LOCAL_HEAVY | false | The box of the role Heavy, read to convert old helpers and to run a saved helper task that names no row of the catalog. Like any ticked box Local, it also lets Safety turn to the built-in model when Safety has no model of its own and the connection of the one it follows is not set up. |

#### My own life and evolution

| Key | Default | Description |
|-----|---------|-------------|
| OUROBOROS_BG_WAKEUP_MIN | 900 | Shortest time between two wakes, never less than 60. It is read again each time the clock is set. |
| OUROBOROS_BG_WAKEUP_MAX | "" | Longest time between two wakes that my human allows; blank leaves it to me (`set_next_wakeup`). As long as I have chosen no number, the time is `runtime_limits.WAKE_DEFAULT_SEC`, just less than the hour a prompt cache lives. A limit that my human sets or lowers also shortens an ordinary sleep that has already begun, but no wait after a skipped or refused wake. §6.13 "Background consciousness and Evolution" tells how my number, a date and a failed wake set the clock. |
| OUROBOROS_CONSCIOUSNESS_AUTONOMY | act | What I may do on my own: in a wake, in an outside chat and in the work these start (`ouroboros/consciousness_authority.py`, §6.13 "What my own life may do and spend"). `observe` (Advises in Settings): research and keep notes of my own; what I would answer in an outside chat waits for my human. `act` (Acts): also start and steer work, run commands, write files outside my own code and speak in outside chats. My tools then act as if Access were `light`, even where it allows more: they change none of my code, prompts or settings, and start neither evolution nor a restart. In my data folder my file tools write only the files of a skill and the stores of the task itself, and I can still install a skill. While `OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS` is on, a skill gets the permissions it asks for as soon as it is accepted (§6.5), otherwise only on a word of my human. A command whose own text plainly writes into my code is refused too; what else a command does is not stopped by this. `full` (Changes itself): whatever Access allows. Any other text means `act`. |
| OUROBOROS_CONSCIOUSNESS_DAILY_USD | 15.0 | Known spending of any 24 hours for my wakes, my turns in outside chats and the work they start of their own accord. Work that I start on verified words of my human is theirs and does not count, even if a wake starts it. `0` does not mean "no limit" here: it admits nothing new of these three, also where it would cost nothing, so a message in an outside chat then gets no answer until the limit is raised. What already runs goes on, and a task that was admitted before and still waits begins too. When a wake that waited for money is tried again after a change of this limit is told in §6.13 "What my own life may do and spend". |
| OUROBOROS_CONSCIOUSNESS_MAX_TASKS | 2 | How many tasks that I started myself may wait or run at once, from 0 to 32. `0` forbids new ones; wakes, helpers and work that is my human's do not count. |
| OUROBOROS_POST_TASK_EVOLUTION | false | My human's consent that after a finished task I may propose one cycle of evolution, which the idle supervisor then starts (§6.13 "Evolution"). A stop by my human holds until my human starts evolution again; I cannot lift it. Outside Cyber Pro my browser cannot turn this switch. |
| OUROBOROS_POST_TASK_EVOLUTION_CADENCE | llm | When I am asked whether to propose one: `llm` after each such task, `every_n:k` after every k-th, `off` never. A turn of the conversation in Main counts as such a task, and so does a wake at the level Full. Tasks after which I am never asked (§6.5 "Post-task work"), for example helpers and cycles of evolution, do not count. Settings refuses anything else; a saved value that cannot be read means `llm`. |
| OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD | 0.0 | How much of the total budget must be left for such a cycle to start. It does not limit what the cycle spends. |
| OUROBOROS_EVOLUTION_AUTO_RESTART | true | Only from the environment: whether the host asks for the restart that a committed cycle of evolution needs. With `false` it waits for my human's own Restart (§6.13 "Evolution"). |
| OUROBOROS_EVOLUTION_CYCLE_CLEANUP | true | Only from the environment: whether the host puts back the checkout that runs me after a cycle there that landed nothing (§6.13 "Evolution") |
| OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE | "" | A direction from my human that goes with every cycle, beside the cycle's own objective and never in its place. The objective that I propose after a finished task is chosen without it. The change that comes of it is reviewed like any other (§6.4). Outside Cyber Pro my browser cannot change it. |

#### GitHub

| Key | Default | Description |
|-----|---------|-------------|
| GITHUB_TOKEN | "" | Token for the GitHub tools. Without one they use `GH_TOKEN` from the environment, and without that the sign-in of the program `gh` on this computer, if there is one; publishing a skill always needs `GITHUB_TOKEN` itself. In a source checkout, saving or clearing it also updates the app's Git credential without connecting a code copy. In a wheel, Remove warns about copies left in Git (§8). A running task acts with the saved token from its next call on. |
| GITHUB_REPO | "" | Repository that receives a copy of my code. A missing key and an old saved blank take the launch value. If my human stops the copy, this decision is recorded and keeps the code here (§8). |

#### First setup

Except for the two rows that call themselves ordinary settings, these keys stand only in the file, and only the setup writes them (`settings_defaults.ENDPOINT_AUTHORED_SETTINGS`, §2). If one of them is missing, nothing follows from that: a preset, for example, is applied only where there is no settings file at all, the setup was never finished and no model can be reached.

| Key | Default | Description |
|-----|---------|-------------|
| OUROBOROS_SUBSCRIPTION_PRESET_VERSION | "" | Which preset for a subscription was applied, once |
| OUROBOROS_SUBAGENT_PRESET_RECEIPT | "" | Which helpers that preset brought |
| OUROBOROS_ONBOARDING_COMPLETED_AT | "" | When the setup was finished |
| OUROBOROS_ONBOARDING_ATTEMPT_ID | "" | Which attempt finished it, so that a page whose request timed out can find out what became of it |
| OUROBOROS_ONBOARDING_CONSCIOUSNESS | "" | Whether my human switched my own life on in the setup (PERSISTENCE) |
| OUROBOROS_ONBOARDING_SURFACE | "" | The page and language in which Start was pressed, for our first meeting |
| OUROBOROS_ONBOARDING_RESET_STARTERS | "" | The choice of starter skills in the first setup after a Reset, tied to that Reset (PERSISTENCE) |
| OUROBOROS_ONBOARDING_SNAPSHOT_TIMEOUT_SEC | 45 | How long the setup waits for the state of Claudexor. If the engine hangs, the setup says so instead of waiting on. This one is an ordinary setting. |
| OUROBOROS_SETTINGS_DOCUMENT_LOCK_TIMEOUT_SEC | 30 | How long a save waits for another save in the same process. When the time is up, nothing is saved. A save that itself takes longer than twice this time is answered as unfinished and may still land; Settings opened again shows what was saved. This one is an ordinary setting, too. |

#### What the launcher tells the server

These variables stand only in the environment.

| Key | Default | Description |
|-----|---------|-------------|
| OUROBOROS_PRESENTATION | unset | How the interface is shown: `desktop_window`, `browser_fallback` or `android_app`; unset means a web page |
| OUROBOROS_DESKTOP_BACKGROUND | unset | `1` if the desktop app can go on running while its window is hidden (Windows and macOS) |
| OUROBOROS_EXTERNAL_HOST_UPDATE | unset | Program that updates the installed app outside my repository and answers `--check` |
| OUROBOROS_EXTERNAL_HOST_RESULT | unset | What the launcher found for this one start about this installed app: whether it is verified, with its commit and checksums. It is no lasting proof. |
| OUROBOROS_BUNDLE_DIR | unset | Folder of the app's bundle. Child processes find Node and ripgrep there, and where the app starts together with the computer, this folder tells which program has to be opened. |
| OUROBOROS_GIT | unset | Full path of the Git that was chosen (`ouroboros/git_selection.py`) |
