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

The host estimates tokens from characters and corrects the estimate by what a provider counted before: as a rule for the refusal it is recovering from, else for the last accepted request of this focus on the same model, else for a comparable request on this route. Without a count the estimate stays cold: one token for every four characters, for every 2.7 on Claude models, and a fifth more tokens through Claude Code. Only an accepted request corrects later estimates. The size that a refusal states corrects its own retry alone, because a wrong number would misprice every later request. Counts belong to what turns text into tokens, the model and its server, not to an account. The budget reserves money by the plain estimate, because for money too high an estimate is the safer error.

On the built-in model an exact count costs a pass on the server that also writes my replies. So a start in a Nano my human chose may reuse the counts of a comparable accepted start and count anew only the text that changed.

**The memory meter** in Settings → Models shows how much space my lasting memory takes in a small Nano start of Main, and how much it may take beside the fixed texts and tools, the reply and the work. It informs and never limits what I write. It gives numbers only where the host has verified how my human's own server counts a Qwen 3.5 or Gemma 4 model.

Code: `context_anchor.py`, `density_identity.py`, `local_index_form.py`, `llm_local.py`, `memory_budget.py`, `nano_budget_reference.py`, `web/modules/settings_main_memory.js`.

### How long a reply may be

Main normally asks for 65,536 tokens (§7 "LLM output token budgets"), and as a rule for up to 131,072 where the route states such a maximum, the window is known and the input leaves the space. With only 65,536, reasoning alone can fill the reply and leave a task without an answer. More than 131,072 is asked for only on an API and up to a maximum my human entered for this route. Through Claudexor no limit is sent; the number only keeps space free.

A longer reply never takes space from the input. A maximum my human entered counts however old it is and comes before a catalogue's, which counts for 24 hours. If a provider refuses only a length above 131,072 and names its highest, the same request is as a rule sent once more within it. A request refused for its size usually gives up any reply length above 65,536 first, then parts of my view (§6.6 "When a request does not fit").

Code: `llm_helper_window.py`, `context_budget.py`, `llm_attempt.py`, `local_model.py`.

### When a reply is no answer

A reply is judged by how its provider ended it, never by its words. One that failed or was refused gives, as a rule, no result.

- **Cut at its output limit:** it starts none of its calls (`NOT STARTED`), because their arguments may be cut as well. If one ran, it could store half a report as if it were whole. The one exception is a complete call to finish that stands alone in a forced last call.
- **Text cut off:** the text is kept and I am told, and the next round goes on. If that one is cut too, the focus ends as incomplete.
- **Cut before any answer:** I am told and try once more. Then one smaller request may follow, then each configured route once, unless the focus is bound to one or waits for its primary. After that the focus ends as incomplete, and my human can continue it.

If the app went down during one of these requests, it is not repeated and the focus ends, because nobody knows whether an answer came.

Code: `_usage_response.py`, `loop_output_exhaustion.py`.

### When a model call fails

What may follow depends on what is known about the failed call.

- **Never sent.** It cost nothing and may be sent again if the caller allows it. A Claudexor on another computer may nevertheless have received the input.
- **Refused.** The provider answered, so as a rule only a receipt tells the price. If it refused only a price tier that was a preference, before any work, the request may go once more as Standard, and the answer says `Retried on Standard`.
- **Outcome unknown** (`provider_outcome_unknown`). The request was sent and no final answer came. The provider may still finish it and charge for it; silence after a Stop, a Panic or a crash proves nothing. The host never sends this same request again.

After an unknown outcome a new request may follow once the old call has ended and cannot be joined again. It names the old attempt and says that its outcome and any unreported cost stay unknown. It goes to a configured route, or to the same provider once a check that asks for no text sees it answer again. A program on my human's computer must prove that it holds the model; one that cannot, such as a gateway, gets no new request this way. No new request follows where part of an Ollama reply had arrived, where my human had approved paid credit for a Claudexor request, or where the reports about a refused tier contradict each other. Then the focus ends and says that the outcome is unknown.

Tool results that have arrived are kept, and only an accepted reply starts more tools. A helper that supervises a delegated run and loses its own answer waits for that run while it lives and buys no new reply. Work paused by an older version with such a round gets one new send, and only by my human's explicit Resume.

Code: `usage_accounting.py`, `transport_custody.py`, `loop_transport.py`, `delegate_hold.py`.

### Who may send a request again

Several places may start another attempt, each with its own bound. Nobody may add a repeat on top of a running one.

| Who repeats | Where | How often and what |
|---|---|---|
| Client libraries | `net_transport.py`, `llm_routing.py`, `llm_anthropic.py`, `llm_gigachat.py` | Never (`max_retries` 0), so that no billed request is repeated unseen; a redirect or GigaChat's renewed token may send twice inside one attempt. |
| Repair of the shape | `request_wire_recovery.py` | The corrected request, at most `_MAX_COMPOSED_ACTIONS` times a call. |
| Repairs on the same model | `llm_fallback.py`, `llm_anthropic.py`, `llm_claudexor.py`, `llm_ollama.py` | Once for each kind, before any output: without the refused part, as Standard, shorter, or at other endpoints of the same model. Through Claude Code also once in a round the same request, when a whole reply was written and then lost on the way; outside my loop once in a call its first request, built again if the engine was replaced before the upload. |
| My human's turn needs the local engine | `model_concurrency.py`, `llm_attempt.py` | A background request gives way and is sent again behind that turn; never one that may be sent only once. |
| Burst on the same model | `loop_llm_call.py` | `OUROBOROS_TRANSIENT_RETRY_MAX` attempts as a rule, at least three in my loop, after a temporary error or an empty reply. |
| Walk over configured routes | `loop_model_call.py` | Each other model and account once a walk, `OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL` attempts each, one or two. |
| Waiting and asking again | `loop_transport.py` | Until the deadline, the budget, the task's lifetime or Stop. |
| Another model answered | `llm_substitution.py` | If Claudexor reports it, at most `OUROBOROS_SERVED_MODEL_REDOS` times for each model in a round of my loop, else in a call with its waits; never for a pinned account. Its answer is not used. |
| The account cannot do it | `llm_substitution.py` | Once on another account, if the engine allows it and nothing was generated; never for a pinned one. |
| An account's quota is spent | `llm_substitution.py` | Once for each account that refuses before anything is generated, at most eight; never for a pinned one. |
| A reviewer | `review_substrate.py`, `review_native_episode.py` | Begins at most twice in a review of a change, else once; never again after an unknown outcome. |

Other sections own the requests after a refusal for size (§6.6), for pictures and originals (`vision_routing.py`, §6.14; a retry drops unconfirmed originals first unless the engine named a picture), after a wait for access (`model_wait.py`, §6.8 "Quota and auth waits"), of the safety check (`safety.py`, §6.1), of web search (`tools/search.py`) and the final summary (`loop_forced_finalization.py`, §6.1).

**Waiting for a model.** When no route answers, the round waits if a request to a server elsewhere never left, if an answer was lost, if the provider named a long `Retry-After`, or if the focus was told to wait for its primary and the refusal is temporary. The last two cases do not apply to a helper bound to one route or a turn in an outside chat. Spent quota and sign-in have a wait of their own (§6.8). Any other failure of every route as a rule ends the focus as `provider_unavailable`. The pause grows from 4 to 60 seconds, and after many lost answers up to 30 minutes, because every new request may be charged. The number of tries has no limit. A message, a question or Hurry can end the pause, but never before the time in `Retry-After`; if my human picks another model or account, that clock no longer holds. A wait that ends buys no summary.

**No walk starts** for a helper bound to one route. If my human or I chose to wait for the primary (`primary="wait"`), none follows a temporary refusal, a content refusal, a lost answer or spent access. After a first lost answer the primary, if a check reaches it, is asked again before any walk. A full local queue or this computer's Claudexor still silent before dispatch keeps the route: no model request went out. The local engine waits within the call's deadline, interruptible by Stop or Pause (§9); a failed local start or an exhausted wait on a remote engine follows the usual failure rules. If saved preferences for OpenRouter's providers cannot be read, nothing is sent there, because they may limit who receives my messages; the other routes are still asked.

### The connection

TCP keepalive notices a dropped line within about six minutes, so a model that reasons in silence is not taken for dead. It works on Linux and macOS for OpenAI's and compatible APIs reached without a proxy. Elsewhere a dropped line hangs until `OUROBOROS_LLM_TRANSPORT_READ_TIMEOUT_SEC`, the longest silence allowed on a socket unless a call sets its own (not at Anthropic's own API). A shorter value also cuts a model that reasons in silence, and the new request may be charged again.

`OUROBOROS_EXTRA_CA_BUNDLE` adds certificates to the standard ones; model clients then ignore those of `SSL_CERT_FILE` (§6.16 "Proxies and certificates"). First-party HTTP and SDK clients reuse a process-scoped TLS context for the default roots and file-backed bundles (§6.16) so short-lived clients do not re-parse the CA store. A file that cannot be used raises `ExtraCaBundleError`, because a silent fallback would repeat the failure it was set to cure.

Code: `net_transport.py`, `net_tls.py`.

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
