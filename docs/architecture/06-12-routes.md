# 6.12 Agent Core — Routes & Cache

How my requests are shaped, cached and retried.

### One history, a copy for each provider

My conversation and my tools are stored in one shape, as ordinary messages and function calls. Every send works on a copy shaped for its route, so a change of provider leaves my words, my calls and their results as they are. When a focus moves to another model, the native form of its earlier replies is removed from the history for good, and for a model of another family their reasoning too.

**Providers keep some habits of their own.** As a rule the direct Anthropic API gets back, unchanged, its replies that called a tool, and OpenAI's Responses API its finished ones, but only over the endpoint, API and model that wrote them. A turn that was edited, folded or cut, or whose results are out of order, goes as text and calls even there. A direct OpenAI connection on Chat may refuse functions together with reasoning. So when I ask for reasoning, the host sends my tools there first as custom tools, then as functions, and gives up the reasoning only if the refusal still speaks of the effort. It remembers none of these steps. A description too long for a custom tool is shortened, and I can read the parameters whole with `enable_tools(tools="…", schema_only=true)`. On public OpenRouter the gateway's compression is switched off, because it could shorten my input silently.

**What reaches a provider.** Only system messages at the very beginning govern. A later one travels as a user message marked `[SYSTEM NOTICE]`, because strict templates accept no other place for it. The host's own fields are removed from the copy by name. So a new field of the host must be added to `HOST_ONLY_MESSAGE_KEYS`, or it is sent to the provider. It belongs in `ROW_ONLY_HOST_KEYS` instead if a provider may use the same name inside a block. The final copy proves which parts were in a request whole (MODEL_SEND_OBSERVABILITY §4).

**When a provider refuses the shape,** the host corrects the copy and sends it again on the same route. It first checks that the refused request did no work, so that nothing is paid for twice: a reported cost, tokens or output, a stream that had begun and an unknown outcome rule the repeat out. This works for Chat Completions, Responses and Messages, and as a rule not in a call that may be sent only once. If the effort was refused, the host as a rule takes the next lower level the provider lists or, without a list, goes one step down, not below `low`. As a rule a correction that brought a usable reply is kept for that route for 14 days, without any key or account name, in `state/request_wire_compatibility.json`. The words of an error may change the request, never the route. `usage.request_wire` shows what was asked for and what was sent.

Code: `llm_messages.py` (the copy), `llm_openai_compatible.py`, `openai_chat_custom.py`, `anthropic_native_custody.py`, `openai_responses_custody.py`, `request_wire_recovery.py` with `request_wire_prework.py`, `request_wire_attempt.py` and `request_wire_refusal.py` (repairs), `context_assembly_trace.py` (the proof).

### Prompt caching

A provider charges less for the beginning of a request that it has read before, if this beginning is the same to the byte. So what changes least is placed first. The letters are the names of the blocks in the code:

| Place | Block | What it holds |
|---|---|---|
| 1 | | The tool definitions. |
| 2 | A | My system prompt, the Constitution and the Body Map. |
| 3 | D | The whole Development handbook, only if the task requires it. |
| 4 | B | What seldom changes: my helpers and reviewers, identity, skills, rules, the address of my last deep review and connections, then my story. |
| 5 | C | What changes: the overview, the indexes of knowledge, a Project's own pages, DESIGN, my marks, the room and other conversations, then the world map, my scratchpad and the facts of the moment. |
| 6 | | The assignment and the conversation. |

News arrives as new rows at the end. After a change inside what was sent, everything from that place on is read again, and where writing the cache costs money, as at Anthropic, these tokens cost more than plain input. An entry kept for an hour, the default (`OUROBOROS_PROMPT_CACHE_TTL`), costs twice the plain price. So sent history changes only at the boundaries that DEVELOPMENT "Cache-friendliness invariant" lists. A change in B, such as a new MCP server, as a rule waits for the next start.

**The order of my own requests follows the cache of the route.** Where a provider may read cache marks, as Anthropic does, the host sets up to four, at the ends of parts that later requests or other focuses repeat. OpenAI and Claudexor look a cache up only where a message ends, so there each stable block is a message of its own. Through OpenRouter, Gemini's cache can be shared reliably only up to a completed turn, so there the host closes the stable part with a short exchange of its own. Through Claude Code a request can say how many of its messages will be repeated. After a long round this place moves on in steps, because the provider looks only a little way back from it for what it has stored. If the engine also offers to cache C apart, C goes out as the last opening system message, and its `[SYSTEM NOTICE]` says that this place gives it no authority. A fold changes only what follows, so C can still be read from the cache. After the first accepted answer C keeps its place until the start of the work is built anew, because a move would write C and the whole conversation again. My human's own server as a rule gets one opening system message and may get the changing part of my context in pages (§6.16 "Local servers: what they can reuse"). The built-in model and native Ollama get no marks.

A key or an id in the request asks that equal beginnings reach the same provider. Through Claudexor all my work with one model shares one key in one data folder, so a helper can find the common beginning from its first round; reviews have keys of their own.

Code: `section_floor.py` (the blocks), `context_fit.py` (the marks), `llm_messages.py`, `llm_openai_compatible.py`, `local_request_pages.py`, `request_wire_google.py`, `claudexor_model_source.py` and `llm_claudexor.py`, `openrouter_attribution.py`.

### How tokens are counted

The host starts at four characters per token, 2.7 on Claude, with a fifth more tokens through Claude Code. It adjusts by the provider's count for the refusal being retried, else this focus's last accepted request on that model, else a comparable one on this route. A wrong refusal count would misprice every later request, so it corrects only that retry. Accepted counts follow the model and server across accounts. For money the host keeps the plain estimate to avoid reserving too little.

To spare the built-in server a counting pass, an owner-selected Nano start may reuse a comparable accepted start's counts and recount only changed text.

**The memory meter** in Settings → Models shows lasting memory used and available in a small Main Nano start beside fixed texts, tools, reply and work. It never limits writing. Numbers require verified counting on my human's Qwen 3.5 or Gemma 4 server.

Code: `context_anchor.py`, `density_identity.py`, `local_index_form.py`, `llm_local.py`, `memory_budget.py`, `nano_budget_reference.py`, `web/modules/settings_main_memory.js`.

### How long a reply may be

Main normally asks for 65,536 tokens (§7 "LLM output token budgets"). Reasoning can use them all, so it asks for up to 131,072 when the stated maximum and known room after input allow it. Only an API with a higher owner maximum can ask for more, up to that maximum. Claudexor reserves space without sending a limit.

A longer reply never displaces input. Owner maxima always precede catalogue maxima, which expire after 24 hours. A refusal solely of a length above 131,072 naming the maximum usually gets one retry within it. Size refusals normally cost reply space above 65,536 first, then parts of my view (§6.6 "When a request does not fit").

`inspect_route` reads saved window records (including OpenRouter's catalogue) for role, reserve and input room. On fallback `retry_target` shows where Return goes now, including wait choices and held load. A fresh unique sign-in on a pin can locate one past accepted input even after its model's entry expires. Another model lends no size. Auto counts past sign-ins and shows up to four anonymously. Another spelling is history only. Ollama keeps this work's load and role cap apart from the next load, dated model maximum and owner confirmation. A switch remeasures, may shorten history and can be refused.

Code: `route_window.py`, `llm_helper_window.py`, `context_budget.py`, `llm_attempt.py`, `local_model.py`.

### When a reply is no answer

A reply is judged by how its provider ended it, never by its words. One that failed or was refused gives, as a rule, no result.

- **Cut at its output limit:** it starts none of its calls (`NOT STARTED`), because their arguments may be cut as well. If one ran, it could store half a report as if it were whole. The one exception is a complete call to finish that stands alone in a forced last call.
- **Text cut off:** the text is kept and I am told, and the next round goes on. If that one is cut too, the focus ends as incomplete.
- **Cut before any answer:** I am told and try once more. Then one smaller request may follow, then each configured route once, unless the focus is bound to one or waits for its primary. After that the focus ends as incomplete, and my human can continue it.

If the app went down during one of these requests, it is not repeated and the focus ends, because nobody knows whether an answer came.

Code: `_usage_response.py`, `loop_output_exhaustion.py`.

### When a model call fails

What may follow depends on what is known about the failed call.

- **Never sent.** It cost nothing and may be sent again if the caller allows it. A remote Claudexor may still have received the input.
- **Refused.** The provider answered, so usually only a receipt tells the price. If it refused only a preferred tier before work began, the request may go once more as Standard. The answer says `Retried on Standard`.
- **Outcome unknown** (`provider_outcome_unknown`). No final answer came. The provider may still finish and charge for the request. Silence after Stop, Panic or a crash proves nothing. Never start the same generation twice. Only the same Claudexor create may repeat, by key (§6.2).

The focus reports the unknown outcome and ends without a new request if part of an Ollama reply arrived, a Claudexor create is unconfirmed or carried my human's credit approval, or reports of a tier refusal conflict.

Otherwise, once the call ends and cannot be rejoined, a new request may follow. It names the old attempt and states that its outcome and any unreported cost stay unknown. It goes to a configured route or, after a probe that generates no text gets a reply, to the same provider. A program on my human's computer must prove it holds the model. One that cannot, such as a gateway, gets no new request this way.

A fallback notice can name a usage limit, a missing account or, when both Claudexor receipts agree, Claude Code's cause. It changes no charge. A pool refusal caused by quota, alone or with missing sign-ins, is not repeated at once, with or without a date.

Tool results that arrived are kept, and only an accepted reply starts more tools. A helper that supervises a delegated run and loses its own answer waits while that run lives and buys no new reply. Work an older version paused in such a round gets one new send, only by my human's explicit Resume.

Code: `usage_accounting.py`, `transport_custody.py`, `loop_transport.py`, `delegate_hold.py`.

### Who may send a request again

Nobody repeats on top of a running attempt.

| Who repeats | Where | How often and what |
|---|---|---|
| Client libraries | `net_transport.py`, `llm_routing.py`, `llm_anthropic.py`, `llm_gigachat.py` | No hidden paid retries (`max_retries` 0). Redirects or GigaChat token renewal can resend within one attempt. |
| Repair of the shape | `request_wire_recovery.py` | The corrected request, at most `_MAX_COMPOSED_ACTIONS` times a call. |
| Same-model repairs | `llm_fallback.py`, `llm_anthropic.py`, `llm_claudexor.py`, `llm_ollama.py` | Once each before output: omit the refused part, use Standard, shorten or try another endpoint. Claude Code may also repeat once per round after losing a complete reply in transit. Outside my loop, rebuild the first request once per call if the engine changed before upload. |
| My human's turn needs the local engine | `model_concurrency.py`, `llm_attempt.py` | A background request gives way and is sent again behind that turn; never one that may be sent only once. |
| Burst on the same model | `loop_llm_call.py` | `OUROBOROS_TRANSIENT_RETRY_MAX` attempts as a rule, at least three in my loop, after a temporary error or an empty reply. |
| Walk over configured routes | `loop_model_call.py` | Each other model and account once a walk, `OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL` attempts each, one or two. |
| Waiting and asking again | `loop_transport.py`, `unsent_fallback_wait.py` | Until the deadline, the budget, the task's lifetime or Stop. |
| Another model answered | `llm_substitution.py` | Discard the reply if Claudexor reports a mismatch. Retry up to `OUROBOROS_SERVED_MODEL_REDOS` times per model per round, elsewhere per call including waits. Never retry a pin. |
| The account cannot do it | `llm_substitution.py` | Once on another account with an engine grant before generation. Never retry a pin. |
| An account's quota is spent | `llm_substitution.py` | Once per account refusing before generation, at most eight. Never retry a pin. |
| A reviewer | `review_substrate.py`, `review_native_episode.py` | Begins at most twice in a review of a change, else once; never again after an unknown outcome. |

See also size (§6.6), images and originals (`vision_routing.py`, §6.14, drop unconfirmed originals first unless the engine named an image), access waits (`model_wait.py`, §6.8), Safety (`safety.py`, §6.1), web search (`tools/search.py`) and final answers (`loop_forced_finalization.py`, §6.1).

**Waiting for a model.** If all routes fail, wait for remote non-delivery, a lost reply, a long `Retry-After` or temporary refusal under `primary="wait"`. The last two exclude pinned helpers and outside chats. After a model error, retry only fallbacks the network blocked. Unless final, the error allows one more send to that model once a free probe reaches it or a fallback gets through. Otherwise expect `provider_unavailable` (§6.8 for access and helpers without readers).

Pauses grow from 4 to 60 seconds, up to 30 minutes after repeated losses since retries may cost money. No attempt cap. Mail, questions or Hurry can end a pause. Only model or account changes lift `Retry-After` early. No summary on exit.

**No walk starts** for a single-route helper. With `primary="wait"`, none follows a temporary or content refusal, loss or spent access. A reachable primary goes first after the first loss. A full local queue or a silent or busy local engine before create keeps its route. Other failed starts and remote expiry follow ordinary rules. Skip OpenRouter if its recipient preferences are unreadable. Safety chooses separately (§6.1).

**Proven non-delivery** allows same-model retries. An open reservation bars automatic alternatives and recaps this round. This check treats the same source and model as one route across accounts and named engines. My human can switch models, including through Settings the work follows. If Wrap up interrupts an accepted but unstarted operation, I return what I have without a final call. Auto Max can use Low. Stop may wait for release.

### The connection

TCP keepalive notices a dropped line within about six minutes, so a model that reasons in silence is not taken for dead. It works on Linux and macOS for OpenAI's and compatible APIs reached without a proxy. Elsewhere a dropped line hangs until `OUROBOROS_LLM_TRANSPORT_READ_TIMEOUT_SEC`, the longest silence allowed on a socket unless a call sets its own (not at Anthropic's own API). A shorter value also cuts a model that reasons in silence, and the new request may be charged again.

Code: `net_transport.py`.

### Small calls beside my work

Some calls serve my work without being part of it: names of works, translation of the interface, reading a verdict, the repair of a diagram.

As a rule they ask for the effort `low`, and on a model my human runs for `none`, because there reasoning would fill the short reply and hold the place my own turn waits for. A diagram is repaired with the model and effort that wrote it. On the built-in model all work of my mind turns thinking on at every effort except `none`, because some templates have it off by default; there `low` and `max` mean the same.

**The name of a work** is asked for once, when a turn in Main first uses a tool. The call carries my human's words, up to 4,000 characters for a card and the whole opening request for a chat that becomes a Project. So it must not drift to another provider: if the saved settings show that Light's connection has changed since it was read, nothing is sent. Translation has no such check. The turn never waits for its name. No call is made where Light would take the turn's place on the same local engine; then the name stays as it is, or the first words of the request serve as one.

**Whose model is borrowed.** If the connection of Light's network route is not set up, translation and memory drafts may use a configured network fallback, then Main. If Main is the built-in model, it serves only translation. A route that lacks only my human's consent is never replaced (§7 "The model of a role that nobody chose").

Code: `project_naming.py`, `llm_openai_compatible.py` (the effort), `provider_models.py` (borrowing), `ui_translation.py`, `consolidator.py`.

### The view of a live call

A live voice call (§13.1) shows me the same memory, folds and protected words as text. But the provider holds the history of an open connection, so some changes wait for a new one.

Rows count as shown only when they were delivered before a usable answer; a prepared request proves nothing. My human's recognised speech counts as their words, but not in an outside call or where sound of a meeting can be in it. What anybody else says is an observation: I may use it, and it grants nothing. My own reply counts as said once the other side confirms that all of it was played.

A fold is applied when the call is quiet and the connection can be renewed, because otherwise a turn could be lost or a tool parted from its result. News of the notes I hold open travels with something else that is due and never causes an answer of its own.

A delegated run I start from a call with my human is supervised by the room's model. If it has none, and in scheduled, outside and my own calls, the role the call was opened with supervises. I may instead name a helper's row with an API model.

Code: `live_context_view.py`, `supervisor_route.py`.
