# 6.2 Agent Core — Model Calls, Usage & Budget

My calls go by API, local server or subscription. I choose my model with `switch_model`, a helper's with `schedule_subagent`; OpenRouter also takes `route_options` (standing ones: `state/serving_preferences.json`). `inspect_route` reads a route's settings, use and a helper's last quota; only a real call shows if it answers. An unknown price alone refuses nothing; a spent total refuses paid calls, a work's cap all (`set_task_cost_cap` raises it on my human's word).

Words: §10. A **route** is a provider with its address, key and model, for a subscription also the account. The **primary** is the route a work was given, a **fallback** a configured route to try when it fails. On **Auto** the engine (Claudexor) chooses the account. Waits: §6.8. My human's own servers and other providers: §6.16.

**The path of one call.** The role sets model, account, tier and window. Even on ordinary calls, the configured key overrides `Authorization` from `OPENAI_CUSTOM_HEADERS` in the OpenAI SDK. The host measures the request and reserves it within ledger limits. It marks the send just before dispatch and settles at the reply's price.

| What went wrong | What the host does |
|---|---|
| the request is too large | prepares a smaller form (§6.6) |
| one detail was refused, such as a tier or a changed sign-in | repairs it and sends once more on the same route, if the refusal proves that no work began |
| a rate limit or an overload | repeats after a short pause, then tries the fallbacks |
| spent quota, a refused key or payment | tries the fallbacks; if none takes over, the work waits on a card (§6.8) |
| a refusal of the content | does not ask this model again in this round; a fallback may answer |
| the answer was lost after the send | counts the outcome as unknown and repeats nothing on that route without fresh evidence that the provider answers (§6.8) |
| a limit of money is reached | refuses the call before it leaves; the work pauses or ends |

### OpenRouter serving controls & route awareness

**Who may answer.** OpenRouter passes a request to one of several upstream providers. Four sources say to whom, the strongest first: two rules of the host, my human's Settings (`OUROBOROS_OR_PROVIDER` and the connection's own rules), words of my human that I cite, and my own choice. Outside Cyber Pro a lower source may only narrow what a higher one set. In Cyber Pro only the host's rules and cited words bind me; Settings are defaults. If my choice names allowed providers, Settings' list of excluded ones falls too.

**My choice** is for one work (`switch_model(route_options=…)`) or standing (`state/serving_preferences.json`). A standing one applies to every Chat call on that connection and model and to video orders, whoever makes them, unless the work has `route_options` of its own, even `{}`; cited words hold beside them. A root may save one, a wake and its work only at Full autonomy, and a helper or a reviewer never. My choice for one work reaches a helper only through `schedule_subagent`, and a Continue not at all. A choice made on cited words is replaced or cleared only on cited words or by my human, in Cyber Pro too. My human can clear standing choices in the Dashboard; a Reset deletes the file.

**If the file cannot be read,** the host sends no Chat request and no video order through OpenRouter, because the file may say who must never receive my human's messages (`serving_preferences_unreadable`). An unusable provider rule in Settings stops them, and web search, for the same reason. Only my human's clearing of all choices starts the file anew. A single choice that cannot be used stops only its model.

**My choice gives way** in Chat if it would block a request or shorten its input or reply (`route_drop`). After refusal before work, one retry may omit my choice, keeping Settings and cited words. An OpenRouter key at its spending limit gets no automatic retry, fallback or summary in this unanswered round.

`state/route_health.json` keeps key, payment or access refusals for up to 64 connections until success or a connection change. `inspect_route` shows them, the rules and their authors, and recent calls by cause: lost connection, Stop, Restart, host timeout, unknown. It counts accounting errors after replies separately.

Code: `openrouter_routing.py` (the sources), `serving_preferences.py`, `openrouter_serving_fit.py` (giving way), `llm_fallback.py`, `response_limits.py` (length of a reply), `route_health.py`, `capability_breakage.py`, `route_inspection.py`.

### Usage ledger substrate vs. accounting policy

**Money.** The sole ledger `state/usage.sqlite`, written only by `usage_store.py`, holds one row per request to a provider, per delegated run and per run of a skill that can reach a provider outside my metering (`external_unmetered`, calls and cost unknown). Fields: [USAGE_STORE](../USAGE_STORE.md).

**A failed reply can cost money.** A valid bill is booked even if the call failed or was cancelled, and it gives no permission to send again. If the amounts contradict each other or are incomplete, the attempt stays unresolved. Without an amount, zero is assumed only if the refusal shows that no work was done.

**An unknown price stays unknown.** Only a missing amount may be estimated, from the text tokens that the reply reported, and an estimate is never final. A subscription, audio and images get no such estimate. The built-in local model is free.

Code: `usage_ledger.py` (rules of a row), `usage_accounting.py` (reserve and settle), `usage_admission.py` (limits), `pricing.py`, `manual_pricing.py`, `_usage_settlement.py`, `_usage_response.py`, `store.py`.

### Caller-owned subscription model calls

**My request, my subscription, the engine only carries it.** A model named `claudexor::<source>=<model>` is one model call, carried by the engine as an operation, not an agent run. I write the whole request, and the engine adds no prompt and no tools. `claudexor@<engine>::<source>=<model>` names a server engine, and such a choice is never moved to another. Codex can answer so and, once my human has switched it on (on this computer `OUROBOROS_CLAUDE_MODEL_SOURCE`, after Restart Claudexor), Claude Code. The host copies no sign-in; it names only the account profile.

**An operation is created once and generates once.** After a lost reply the host rejoins the operation or says that the outcome is unknown. Of all refusals to create one only `model_request_invalid` proves that no operation exists. Only my loop may later start a new attempt, and not while an accepted operation can still be read or the outcome of a create with credits is unknown. After a restart the host reads the kept answer or the operation, and creates nothing.

**A refusal of content** is final for this round: no send of the round asks the same model again, on any account, and no last answer is bought on that route. A new round or my human's later choice may ask it again.

**What it costs.** The price stays unknown unless the engine states a charge or its own estimate, and only an exact charge is final.

**Paying with account credits.** Credits pay for a task's text call to Codex on this computer only if my human has switched on a grant for the account (on Auto, any account with a grant can pay) and the money check allows it. The approval is saved beside the request and serves one send on one route. By contract the engine checks the consent again, uses the included quota first and never turns to an API key; nothing is bought or reset. The request is withheld if the approval cannot be saved, the check no longer allows credits or I now wait on my primary and the call is for its role; a Stop counts before all this. The call may then go once more without credits, or the round ends (`host_dispatch_withheld`). If the reply to such a create is lost, the operation is only looked up and never created again, because a second one could be paid twice.

Code: `llm_claudexor.py`, `gateways/claudexor.py`, `claudexor_credit_dispatch.py`, `claudexor_model_recovery.py`, `claudexor_model_source.py` (Claude Code), `effort_evidence.py`, `llm_substitution.py` (the notice of a refused route), `tools/arg_feedback.py`.

### The live turn slot

Codex holds the state of my turn and returns it as an opaque token. My loop keeps the one from the latest reply, or none if it brought none, beside the conversation, so no fold of my context brings back an old one. A refused token is dropped, and the request normally goes once more without it. No checkpoint stores it, so a restart begins without one.

If a connection keeps its name but reaches another engine, a conversation bound to the old one is refused before the upload (`model_turn_engine_changed`); a new task can work there.

Code: `llm_claudexor.py` (`ModelTurnState`), `loop_llm_call.py`, `physical_attempt_context.py`, `supervisor/events.py`.

### Roles, accounts and context

**Eight roles** use `OUROBOROS_MODEL_ACCOUNTS`, `OUROBOROS_MODEL_PROCESSING_PREFERENCES` and `OUROBOROS_MODEL_CONTEXT_WINDOWS` (§7). Besides Main and its followers below, they include deep self-review (set by its reviewer, §6.5), Web search (tier only) and fallbacks. Blank account and zero window mean Auto or inherited.

**Who follows whom.** Light, Vision and Consciousness follow Main unless they name a model or take their own local lane. They never inherit its account or Ultrafast. Blank Safety follows Light then Main, including account and Ultrafast.

**Fast and Ultrafast** need the chosen payer (§7.1), even for work, agents and checks. Match the API revision, subscription harness and engine (including trusted recipient), or local inference. Main and Main chat Ultrafast also bind model, lane and profile or Auto. Standard and Economy travel.

**A root fallback** takes the first applicable tier from the work, fallback row and primary role (Consciousness on a wake). Unproven acceleration stays saved but inactive.

**A subscription pin** forbids substitution or Auto. A source or engine mismatch fails before dispatch (`connection_unavailable`). A saved window sets how much context fits, even above the catalogue or account limit. It usually becomes Auto across sources or engines if either route is a subscription.

**Each call** rereads models and routes. Following work sees a new Main on its next call. Cleared keys disappear at once.

**On Auto** the engine picks an account. The host usually prefers the last to answer here for its warm prompt cache. After quota refusal it asks for another up to eight times or until all refuse. If another model answers, no tools run. After at most `OUROBOROS_SERVED_MODEL_REDOS` retries (§6.12) the host reports `model_substituted`.

**Access checks** name my installation as a credit payer only at dispatch. Waits check included quota alone to avoid resuming at my human's expense.

**Diagrams.** Before words of mine are shown, the host may make one call to the model that wrote them to repair broken `mermaid` diagrams. If that fails, the words go out as I wrote them.

Code: `model_slots.py` (who follows whom), `route_choice.py`, `credential_refusal.py`, `failure_classification.py` (quota and overload), `llm_capability_policy.py` (access), `mermaid_check.py`, `mermaid_repair.py`.

### Configured routes and primary return

**When the acting route fails,** configured fallbacks take turns unless the work is bound to one route or waiting on its primary. Usually the first to answer takes over. If it later fails, the host tries the primary first.

**One automatic return, off by default.** Settings › Models › Fallback models has the switch `Return to the primary model after overload` (`OUROBOROS_RETURN_AFTER_OVERLOAD`) for new work. On an integrating turn, Claudexor must report a received overload of the primary with a positive Retry-After and no evidence of work, and an automatic fallback must answer. A lost connection, an account's quota and a failure on the spare alone do not qualify. The clock starts at the refusal. No timer starts a call.

The next eligible new round at or after that time tries the same primary first (§6.12). An explicit route choice or a change of binding cancels the plan. Auto stays Auto; the account that served one request is not a pin. The work stays on the spare until the primary returns a usable whole reply. Progress names the trial and its result; `primary_return_results` keeps the link to the original refusal. Code: `loop_trial.py`, `primary_route_observation.py`.

**My choice.** `switch_model` moves my work between the models of Main and Light. Another model needs my human's cited words or, in Cyber Pro, `primary="set"`. `primary="return"` sends the next request to the primary. `primary="wait"` holds the work there: overloads are repeated, a refusal of access waits on a card, a refusal of content ends the work, and only another failure, such as a malformed request, goes to the fallbacks. The hold survives a restart. In Cyber Pro a primary of my own never replaces a model that my human chose for this very work, nor overrides rules that keep the work on this computer.

**When a direct API refuses a key or a payment** and no fallback takes over, the work as a rule waits on a card with Retry, Switch and Stop, if the refusal proves that no work had begun and no earlier send of the call is unresolved.

**Each root** shows its model, chooser and reason for leaving the primary. Only queued or running text roots offer model and tier controls. The card resolves the shown or pending route after releasing Q (§5).

**A video order** names its own route and follows neither Main nor a fallback. One `generate_video` call sends at most one request to create, and a second call is a new paid order. After that the host only reads, and only with the payer, key and address of the order ([VIDEO_GENERATION](../VIDEO_GENERATION.md)).

Code: `loop_routes.py` (fallbacks and return), `route_choice.py`, `tools/control_models.py` (`switch_model`), `owner_model.py` (a chosen model), `lead_fact.py` (which model acts), `video_routes.py`, `video_order_receipts.py`, `gateways/video_api.py`.

### Routing rules

**What they are.** Rules of my human can choose the model of new work (`By my rules` in a chat). A **router** is a skill that reads the rules and the work and names one of the options my human listed, or none. Helpers, outside chats, wakes and my own unscheduled work are never routed.

**When it is decided.** The work is accepted with the chat's ordinary model and the revision of the rules. The worker decides once, before the first request. If the rules have changed or the router fails, is late or cannot be paid, the ordinary model runs, within the limit below. If the rules cannot be read, or the router's model or any option is not confirmed by my human now, the work ends without starting, and my human must send it again. `model_routing_result` says how it ended: `selected`, `default` or `unavailable`.

**Rules that keep the work here.** If every option is the built-in local model, the work may not leave this computer by itself, even if the rules change later: a model elsewhere is refused as ordinary model, as fallback, in my `switch_model` and for Vision. Ollama and LM Studio on this computer count as elsewhere. The limit does not cover the router's own model, which may run in the cloud, nor my helpers and other roles.

**My human approves each option for one recipient,** such as an API connection with its revision; my own sends of the chosen model must go to it. Editing the text of the rules leaves the approval in force. Turning the rules off, removing the last option with this model or changing the recipient or its key ends it, and then the next request is withheld and the work ends without a fallback.

**My human's choice of a model** for the work overrides the rules and ends that limit (a Switch on a card only for its role), but never lifts a Stop. The work pays for its router's model, so it can spend money before its own first request.

Code: `route_rules.py` (the rules and the decision), `routing_policy.py` (what is confirmed).

### Budget tracking

**Attempts** go from `reserved` to `dispatched` just before sending, then `settled` or `unresolved`. Unsent ones become `released` at no charge; after dispatch this requires proof of no send, which a provider refusal cannot give. An unresolved attempt accepts one late receipt. Accounting never resends it. If the loop starts another, both may be billed. Pre-send waits keep the attempt and deadline. The card names each cause, e.g. `launch.lock`.

**What a card says about cost.** An amount without a priced row is unknown and never shown as $0. If some calls have no price, the known sum, with open reservations, is shown as tracked and the total as unknown. The cost of a tree stays open while a delegated run is live or its receipt may still come, and while the work after a root's answer goes on. A run closed without a receipt leaves the total unknown for good. A run on another Ouroboros is left out: that one pays for it.

Code: `usage_accounting.py` (attempts), `_usage_wait.py`, `live_usage.py` (live calls), `cost_projection.py` (fields of a card), `terminal_cost_reconciliation.py`, `supervisor/state.py`, `scripts/reconcile_openrouter_cost.py`.

### Early stops, credits and the last answer

**An early stop.** An ordinary task stops only at its hard limits (next section). A percentage in its contract (`budget_profile.cost_hard_stop_pct`) or an allowance from whoever started the work adds an earlier one, which helpers inherit; a percentage of 0 switches both off. As a rule the host compares known spend with it after each unfinished round. Work that can be saved then pauses, without a paid last answer, but a wake of my own clock usually ends (§6.13). Work that cannot pause ends, and only at a percentage stop may the host pay for one last answer, unless its known price exceeds the money left.

**Before account credits are used,** the host compares known spend with every limit and reads a Stop. If a limit is reached or cannot be read, the credits are left out, and a model call may still go on the included quota. A delegated run already prepared with credits is refused (`credit_dispatch_not_admitted`). A charge that the engine does not report is in no sum, so no local limit can hold it.

Code: `task_pacing.py`, `loop_budget.py`, `usage_admission.py`, `_usage_cache_splits.py` (price of the last answer).

### Monetary authority and projections

**The total budget** is `TOTAL_BUDGET`. As a rule every process reads it from Settings at each decision about money, so a changed limit reaches running work without a restart. Zero or less means no limit, and without a usable value it is 200 dollars.

**A limit for each month** (`OUROBOROS_MONTHLY_BUDGET_USD`) takes its place while my human has one set, and what is said here of the total budget then holds for it: only this month's money counts. The month turns at midnight in the zone where the sum was first saved. The clock is asked at each decision, so nothing has to run on the first ([USAGE_STORE](../USAGE_STORE.md#11-local-days-and-the-month-a-limit-counts)).

**Two kinds of limits refuse in two ways.** Known spend is what has been settled, estimates included. When it reaches the limit of a tree or of a whole work, every call charged there is refused, whatever it costs, and so, as a rule, is every new delegated run. When it reaches the total budget, only a call that needs **paid admission** is refused: one with a price above zero, one to an API whose price is unknown, or one of a model that has already cost money, even if it now looks free. Any other call known to cost $0, a subscription held by the engine and a local model go on. The Z.ai Coding Plan and Kimi Code are reached with an API key and have no known price, so they are refused.

**Spend can pass a limit.** Open reservations are shown apart as exposure and bring no limit closer, because a hold is not a bill. So calls that run at the same time and late charges can go above it, and the next call meets the rule.

**One work has one budget.** Every attempt of a task carries the id of the first root (`billing_group_id`), so a Continue and its helpers count against the same limit. `set_task_cost_cap` only raises the cap and keeps what was spent. It needs my human's cited words or, in Cyber Pro, my own judgement up to a maximum they may have set. When nobody can say which group pays, the call is refused (`BillingAuthorityUnavailable`).

**Views decide nothing.** `state.json`, results, `llm_usage` events, `/api/state` and `/api/cost-breakdown` are views of the ledger; added up they count a charge several times.

**Before work opens,** the host applies the same rule to its first route, so work whose first call would be refused does not start. Work that goes on from a saved state usually pauses instead, or that state would be lost. As a rule waiting work that never ran or was saved waits for Resume, and other work ends with `budget_exhausted`. Raising the total budget resumes nothing by itself: only Evolution, my wakes, a sleep that is due and work paused by a technical fault check again. What the monthly limit stopped goes on by itself (§6.8). An unreadable ledger is never taken for a spent budget.

Code: `settings_setup_contract.py` (the total), `usage_accounting.py`, `usage_admission.py`.

### Where prices come from

The host reads the live lists of OpenRouter and Cloud.ru, and the public LiteLLM list for DeepSeek and live voice, and keeps a good one for `OUROBOROS_PRICING_TTL_SEC`. If a list does not say clearly what the endpoint that may answer costs, the price stays unknown. For most other API routes my human can write a tariff in `OUROBOROS_MANUAL_PRICING`. It prices no special tier, paid extra or media. It is copied onto each request when it is built, a later edit never reprices a call, and an amount that the provider reports wins over it.

At a spent total budget a call that carries media priced apart is refused even if the model's text is free, because its price is unknown. A price list that cannot be read makes a free API route count as paid.

Code: `pricing.py`, `pricing_catalog.py`.
