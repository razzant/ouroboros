# Naming and boundaries

Rules keeping the body legible from outside: naming, dependency direction, CLI contract, cognitive quality, LLM-first affordances, book placement, incident anti-patterns, external wire facts and provider independence. Each rule names its enforcement or marks it review-only and cites ARCHITECTURE for mechanism.

- English only in code, comments, docstrings, commits and UI strings; non-English installs use translation memory, never repo locale files (ARCHITECTURE §10 invariant 29).
- PEP 8 names (`snake_case`, `PascalCase`, `UPPER_SNAKE_CASE`) matching observable authority. Prefer function modules over stateless classes: contracts are typed shapes, managers require lifecycle/mutable state, and tools stay thin `{verb}_{noun}` wrappers (validate input, call owner, format result)—no universal `{Domain}Service`, `{Platform}Gateway` or class layer.
- Dependencies run UI/CLI → inbound gateway → domain owner, and runtime policy → host-owned contract → outbound adapter (ARCHITECTURE §1 "Gateway Boundary v1"); provider/transport details never enter core policy.
- Producers stamp chat authorship before persistence and replay; never infer it from text or promote host-selected intermediate output to a model final (`tests/test_terminal_provenance.py`).

Enforcement: CHECKLISTS item 11 `development_compliance` (a)/(b); `.github/workflows/ci.yml` "Guard extracted transport imports stay out of core"; rest review-only.

### CLI and headless work

- CLI commands parse input, call the shared gateway/scheduler and emit text or typed JSON/JSONL/SSE—no second state machine, scheduler or file manager (ARCHITECTURE §1 "CLI / Headless Boundary").
- External workspaces change `ToolContext.active_repo_dir()`, never governance's system repo; every path crosses the single guard/handler resolver, refusing outside relative paths before sanitizing.
- Project focus sets only the default target (`ouroboros/tools/github.py` prefers it over ambient `GH_REPO`); advisory, reviewed commit, rollback, promotion, restart and runtime control keep system-repo contracts.
- Process cwd resolves relative paths, never write authority; never infer permission from command words or guessed effects (ARCHITECTURE §6 "Safety and runtime mode"), nor promise an SSH/OS sandbox.
- Credential authority comes solely from `credential_shapes.owner_credential_locations` (ARCHITECTURE §6 "Credential mutation and diagnostic redaction"), never directory names; never refuse owner input on filename suffixes or words (dotenv spellings are the sole tail rule).

Enforcement: `tests/test_headless_cli.py`, `tests/test_external_workspace_access.py`; no-second-scheduler review-only; mechanics: ARCHITECTURE §6 "Tool capability and execution".

### Cognitive quality

Never lower model quality, reasoning effort, output budget or context breadth for latency or cost; intentional narrowing requires recorded plan, docs, tests and evidence under BIBLE P1. Review-only: CHECKLISTS items 10 and 7 (accidental narrowing).

### LLM-first affordances

Never fix semantic tool-choice mistakes with `prompts/SYSTEM.md` keyword hints or freeze reasoning, dialogue or collaboration for testability—SYSTEM accretion overfits incidents, bloats the prefix and forks authority. Prove a missing capability, info gap or independent requirement, then fix the schema or affordance at point of need.

Notifying the owner, retrying, waiting or substituting is model/prompt judgment, never thresholds, timers or counters, whoever proposes them (BIBLE P5); numbers bound physical, safety, budget, transport and expiry limits only. `send_user_message(destination="main")` gives registered Project or host-attested owner-origin roots a Main channel; no chat id, Main's included, proves owner identity.

`prompts/SYSTEM.md` (tier-0 across profiles/modes) holds how Ouroboros decides: identity/tone, decision loop, cross-capability judgment, once-stated prohibitions/safety invariants and the memory contract (ARCHITECTURE §6 "Durable memory and project focus"):

- Put capability mechanics (parameters, recipes, statuses, costs, recovery, quirks) at the choice site: surviving schema leads (the only host text that may recommend its own tool), typed results/refusals, or conditional host text (code-rendered prose included, stating facts and role duties only, never which choice to make).
- Keep a capability clause in `SYSTEM.md` only as last home while the thinnest supported request (Nano, parameter-prose-free projection, bookless child) cannot choose without it, leaving missing carriers visible and naming the gap in the commit. New tools need no mention; removals name the line readers still read. Every prompt change reports before/after byte size in the commit or PR. `devtools/reask.py` shows on recorded calls what new words, a removal or another order change. Use it by judgment; it is never owed.

Recoverable failures are next-turn evidence, never host recovery workflows: return a typed redacted failure naming stage, completed effects and repair hint (host owns deterministic integrity, authority boundaries and truthful receipts only). Values meaning omission, or single-meaning extra keys, take that path and disclose; values asking for more or ambiguous keys refuse typed at the earliest entitled layer, naming field, value and repair in one reply—restated rules invite unchanged retries (`tools/arg_feedback` docstring).

Producers publish known failures typed (`tool_result._publish_tool_result` or leading `⚠️ IDENTIFIER`); identifier-less `⚠️ prose` or `ERROR: ...` records as success in `tools.jsonl`, outcome classifier and result subject, hiding failures. Wrappers preserve inner failures; supervising wakes ACK `supervision_wake_id`, never tool name (ARCHITECTURE §6 "Delegated subagents").

Enforcement: CHECKLISTS item 14(a); `tests/test_typed_tool_refusals.py` (shrink-only lint over `ouroboros/tools/` literals; per-file allowlist discloses the identifier-less residual); owner-judgment and recoverable-failure rules review-only.

### Documentation contract

`docs/ARCHITECTURE.md` is the present-tense BIBLE P6 map (what/where, flows, why); `docs/DEVELOPMENT.md` states one rule per change class, naming its invariant home (home test or owner, never one test file per rule), gate/CI lane or review-only. Cite ARCHITECTURE, CHECKLISTS, BIBLE, DESIGN and `config.py` instead of restating them; ARCHITECTURE's settings and endpoint tables are registries, not second authorities. Tests check that ARCHITECTURE names every runtime module, every HTTP endpoint and every setting with a default, but not that it explains them well (`tests/test_docs_sync.py`).

The two books are the full reference of the body as it is now. They tell each fact once, in the chapter that owns the part, and any other chapter names that place. Write for a reader who has no code at hand. Use whole sentences that say who does what and why. Put an exception beside its rule, and a name in backticks after the words that explain it. The order of steps, a lock, a stored field, an edge case or a refusal belongs in the chapter as soon as somebody outside the module can meet it, or needs it to decide, to review or to find a failure. A docstring may say more, but it does not stand in for the chapter. Before you tell a mechanism, search both books for its names; if another chapter owns it, give the address. When a change adds a condition to a rule, rewrite the sentence of the rule so that it is true again, and do not put a second one beside it. The words of both books are explained in ARCHITECTURE §10 "Words used here", and a new inside word there or where it is first used. Only review checks the language (CHECKLISTS item 5 `architecture_doc`). In `§1.1` and the browser list opening §3, use one line per entry (address, capability, cross-module grep targets, owning section; §3 implicit there) while subsections hold rationales. Replace the descriptions a change touches in the same commit, keep chapter H1 intros accurate (an Architecture chapter's rides every request in the Body Map), and place other material by kind:

- Code, docstrings, tests alone: steps that nobody outside the module can meet or rely on.
- Git/README: release history; commits/PRs: decision codes, batch answers, reviewer-round labels.
- Issues: follow-ups; state a limitation once where it prevents wrong action (open ones may cite `(issue #NNN)`).
- Probe dates and measurements: only where "External facts: unknown is not no" puts them.

Track only continuing-purpose assets (product, contributors, verification, legal, public-claim evidence); keep plans, backlogs, review packets and run receipts in the external work area or durable task evidence, not git (presence tests confer no product role) and retire finished campaign tooling. Name new test modules by behaviour or owner, never round, batch, issue, PR or version (review-enforced; no auto-delete or filename matching). Never cross-import test modules; share fixtures in `tests/_*.py`, which select importers in the commit gate.

Each book pairs an entrypoint (H1, intro, flat ordered `## Chapters` list, Architecture's Reference Atlas; nothing beyond chapters/specs, since Architecture's intro and Atlas ride every request in the Body Map) with one chapter per subject under `docs/architecture/` or `docs/development/` (authored H1 intro required—H1 directly before a subsection fails; an Architecture chapter's intro is what the Map shows of that part: what it gives me, how I reach it, which limit changes a choice). `.gitattributes` pins `docs/**/*.md` to LF for stable digests/offsets. Readers use `load_governance_doc`, `context_layout.book_navigation`, `reference_books.book_path_role` and `tests/_governance_docs_shared.py`, never `read_text()` (entrypoint substring pins pass vacuously). Enforcement: `tests/test_reference_book_validation.py`; review judges entrypoint facts (`architecture_doc`); `tests/test_docs_sync.py::test_resident_docs_residue_only_shrinks` (Cyrillic included).

**Size rule.** Two totals are compared with the commit a change started from, and neither may end larger: the first request a mind is sent, and the prompts the measured request does not carry. No number is stored between checks, so what one check found saved pays for nothing in the next.

The first total is the request a mind receives when a task begins. The size lane builds it for one small task on Ouroboros's own repository, `messages` and `tools[]` together, in each of the three context modes (Low, Max and Nano), and each revision builds it with its own code (`tests/_first_request_budget.py`). It is one sample: a fresh install without a GitHub key, an external coding session or a skill. What only a configured install carries, such as `github_read`, the full schemas of the delegation tools and the skills' own cards, is not measured here. Each mode is held by itself. `BIBLE.md`, `prompts/SYSTEM.md`, the Body Map (Architecture's introduction, the opening of each of its chapters, the Reference Atlas, and Development's chapters by title and path), the design bible and the headings of `docs/DESIGN.md`, the tool descriptions and the lines the host writes are all parts of this request, and no part has a limit of its own.

`BIBLE.md`, `prompts/SYSTEM.md`, the Body Map and the design bible and headings of `docs/DESIGN.md` stand in all three modes, so a sentence added to one of them is paid by obsolete or repeated text that leaves something all three carry: one of these texts, a line the host writes, or the description of a tool whose schema stands in Nano (`tool_policy.NANO_STANDING_SET`). Of every other tool Nano carries only the name. A shorter description of such a tool counts in Low and Max, where it can pay for another tool's text, and it cannot lengthen `BIBLE.md`. A payment needs nobody's permission, and it is never a fact a mind still needs ("Paying down a size cap" in the next chapter).

The second total is the four prompts the measured request does not carry: `prompts/SAFETY.md` goes to the Safety check, `prompts/CONSCIOUSNESS.md` to a wake, `prompts/FOCUS.md` to a conversation in a place and `prompts/FIRST_MEETING.md` to a new owner's conversation until Ouroboros has first written to them. Any new `prompts/*.md` counts here too. Words moved out of `prompts/SYSTEM.md` into one of them cost nothing: this total may grow by as many bytes as that file lost in the same change, whether or not those bytes also paid for another part of the first request. Nothing else that leaves the first request pays for this total.

The repository owner's `book-growth` label on a pull request lets that change make either total larger, and it means nothing else.

A book chapter is read on demand, so its limit is what one default `read_file` returns: a source of at most 2,000 lines and 80,000 characters. A chapter that outgrows it is split by subject with its reasons kept, and one that cannot be read is unmeasured, never within the limit. Whole books and the other large documents (`docs/PERSISTENCE.md`, `docs/CLIENT_CONTRACT.md`, `docs/CREATING_SKILLS.md`, `docs/CHECKLISTS.md` and the prose of `docs/DESIGN.md` outside its design bible) have no limit. The headings of `docs/DESIGN.md` stand in the first request with their line numbers, so a new heading there, or a number that gains a digit, counts.

The sizes of `BIBLE.md`, `prompts/SYSTEM.md`, the other prompts together, the Body Map, both books and the other large documents are shown in `codebase_health`. An edit and the diff pulse reviewers read show those a change touched, and so does `preflight_review(deterministic_only=True)`; asked without paths, it shows both books, the Body Map, `BIBLE.md` and the prompts. Each comes with its change against HEAD and against the commit the contribution started from (`reference_books.book_balances`). A commit that lacks the text, or has it and cannot be read, gives no number, and the line says which. Tool descriptions and the host's lines are counted only by the size lane. No growth stops a local commit, in a checkout of the official repository or of a fork.

In the official repository the check after a merge compares both totals with the commit before the merges it covers, and hands a growth to its author as a red test that names the parts that moved. Several merges it covers together are measured as one change: what one of them saved pays for another, and the label on one lets a growth by another pass. A side that cannot be built or read has an unknown size, and the check fails and says why. A release run spans many changes and a manual run of `ci.yml` names no starting commit, so neither compares the totals, and the check of a change before its merge (`change-check.yml`) does not run this lane. To know before a merge, run it with `OURO_SIZE_RATCHET_BASE_REF` naming the commit or the branch the change started from (the command is in `CONTRIBUTING.md`, "Verify the Change"). It measures from the point where the change left that branch, and a name this clone does not hold skips the comparison and says so.

Two other checks bound the same texts with numbers of their own. `scripts/nano_reference_capacity.py` keeps `BIBLE.md`, `prompts/SYSTEM.md` and the Body Map together within a fixed number of tokens (`GOVERNANCE_LIMIT`), which leaves a small local model room for its memory and its work, and keeps Nano's whole first frame near the measured one (`FRAME_REFERENCE`). `tests/test_two_part_brief.py` pins what a reviewer without tools is delivered at measured sizes. When `BIBLE.md`, the checklist, the design bible or a chapter that packet carries outgrows them, the change measures them again and says why.

### Generality and emergence (P13)

Non-trivial changes patch cases, solve their class or build speculative frameworks: avoid the first (fossilizes) and third (invents cases). Shared structure needs a demonstrated invariant or stable boundary; imagined consumers are not a class. In doubt, generalize meaning and authority while keeping mechanism minimal and local until a second real consumer arrives. Reviewer findings are evidence, never policy. Review-only.

### Pricing and admission

Never add static model-price tables, prefix tariffs or numeric fallbacks—they go stale silently. Keep `cost=None` and `cost_final=false` until a live exact-route source answers; the one owner-set exception is `OUROBOROS_MANUAL_PRICING` (`ouroboros/manual_pricing.py`): a tariff the owner wrote for a route no catalog prices, selected by its most specific key (`kind@name::model`, then `kind::model`, then any other key, a literal full model id: `openai/gpt-x` never prices the direct `openai::gpt-x`; an invalid selected entry stays unknown) and pinned to each physical attempt, so reservation, settlement and Costs read one tariff; never a search leg. Unknown price is neither free nor an admission veto, while known budget limits bind (`pricing.py`, `llm_pricing.py`, `tests/test_pricing.py`, `tests/test_budget_limits.py`; ARCHITECTURE §6 "Budget tracking").

### Anti-pattern: content-derived identity for host-minted records

Capture host-minted record identity at ingress and pass it by value (`origin_message_ref`), never re-querying text hashes, equality or prefixes, which post-ingress edits break (content hashes remain valid for integrity checks or content-addressing only). Consuming seams require the typed ref or closed absence enum, raising on omission (`bind_task_to_project(..., *, origin)`, `tests/test_projects_v6640.py`); for fuzzy entities sameness is the mind's judgment, never string equality, but distinguish shared work identity from provenance: moving one task moves no siblings from its message (ARCHITECTURE §6 "Project placement"; `tests/test_one_work_placement.py`).

Exception: ingress-less verification receipts reconcile by one typed `(kind, value)` key, never cross-kind, since per-component fallbacks are order-dependent, not an equivalence relation; keying fails safe (`ouroboros/_outcome_receipts.py`, `tests/test_v678_receipt_reconciliation.py`). Generalizing rules (review-only): report via the deciding projection; keep closed-kind properties in total lookups raising on gaps; drive comparison, hashing, counting and projection from one canonical derivation; version stored rendering changes and reason both ways, since unknown must not clear a red.

A check whose command could hide its exit code, for example behind a pipe, follows a rule of its own. It needs a later clean check with the same criterion, or any later clean check if it named no criterion. Its command cannot serve as the key, because the clean command has to differ from the one that could hide the code. What a reviewer is shown of a receipt is not compared: the host compares the one key (`ouroboros/_outcome_receipts.py`).

### Anti-pattern: an open default behind a closed exception list

Never rebuild producer classification in consumers with "on by default except these names" lists, which go stale silently. Derive presence from what the record holds (`web/modules/chat.js::blockVisible`), stamp special verbs from the owner table (`tool_capabilities.ROUTING_VERBS` → `routing_action`, `routing_tool_calls`, `typed_routing_action`) and render typed reasons verbatim (`project_dialogue.routing_refusal_cause`; ARCHITECTURE §3.1 "Chat and Projects"). Owner-side closed vocabularies (`tool_capabilities.OBSERVE_WORLD_MUTATION_TOOLS`) remain valid because new read tools default cleanly to Observe (ARCHITECTURE §6 "Background consciousness and Evolution").

### Task-authored messages are never owner text

Host code mints routing speaker identity by value (`control_routing._routing_issuer`); never re-derive it from chat-only contracts, empty client ids, chat ids or lanes, or expose it as a tool argument.

- Task speech uses `KIND_TASK_MESSAGE` (`independent_task`), never `KIND_OWNER_TEXT`, across `owner_mailbox.TASK_MESSAGE_PROVENANCES`, `deliver_task_message` and `loop_round_limits` and outside owner corpora (`owner_source_sha256`), blocking self-authored asks (`tests/test_task_authored_messages.py`; ARCHITECTURE §6 "Owner routing verbs").
- Host-held owner rows stay my human's across the tree by ingress possession, never task text's say-so: context/precedence for non-addressed targets (never acceptance criteria or reply debt), delivered verbatim to addressed live tasks at their next input boundary (`tests/test_helper_owner_words_flow.py`).
- Name the task or program that wrote a card when known. A press is an act, not owner text; keep typed comments verbatim (`tests/test_press_is_an_act.py`). Accounts (notes, plans, briefs, labels) carry author and timestamp (or `"not recorded"`; `context_compaction.note_written`), never posing as a person's words; host frames state who/when/route without interpreting intent—what a person meant is theirs to settle. Rest review-only.

### The owner corpus archives inputs; the owner door's stamp is the only authority

Task-authored objectives copy only the retained owner corpus, never drafts; other runs log their first user turn for the corpus and Safety, labelled by host facts (`loop_messages._initialize_owner_directives`). `dialogue_provenance.run_origin` stamps `owner_ingress` once from door-stamped turns—never lanes, client ids or inherited stamps—and that stamp is reserved on `/api/tasks` and schedule templates; accepted work follows the contract and owner answers, never labels.

### Anti-pattern: a chat id tested for truth

Chat ids are typed values, not booleans: `HIDDEN_CHAT_ID` (`0`) is the hidden partition, `None` is absence, negative ids are synthetic A2A traffic, so `if chat_id:` misroutes hidden notices to Main. Use only `message_bus.notification_chat_route` (routing) and `message_bus.coerce_chat_identity` (row addresses), stamping `log_addressing.ingress_chat_id` once at admission (never inferring provenance from task type; ARCHITECTURE §5, §12). Enforcement: `tests/test_chat_id_truthiness_guard.py` (allowlist states each exception's reason).

### External facts: unknown is not no

Inputs, capacity, prices, IDs and availability change independently. Use exact-route metadata, refusals, dated wire probes or explicit owner settings; never infer from names, prefixes, families or other routes. Unknown leaves inputs, tools and explicit requests intact. Disclose wire changes and preserve saved choices. Repair the refused attempt; durable absence requires scoped evidence. Identify Ouroboros's own transport limits to the model at the enforcing lane.

Keep a wire exception's source, date if known, exact scope, evidence kind (live or docs-only), recheck and risks of stale support and stale absence at the code that enforces it. Read that record before editing. Distinguish requested, sent and provider-reported values. Provenance grants no runtime authority.

Remember a cache-hint refusal only after the repaired call succeeds, for that route profile until expiry (`request_wire_recovery.py`). Direct Z.ai sends requested `medium` as `high` (`reasoning_effort_clamped`); success tests `high`, not `medium`. Omitting the tier on GLM-5.3 can bill at max. Public OpenRouter validates `reasoning.effort` against a fixed gateway enum without `ultra`, so public OpenRouter sends requested `ultra` as `max` (`reasoning_effort_clamped`, preserving custom/private proxies; evidence at `OPENROUTER_REASONING_EFFORT_ALIASES` in `provider_models.py`).

Guards: `tests/test_image_capability_contract.py` keeps images for unseen models; `tests/test_model_name_invariance.py` checks name-independent payloads absent evidence; `tests/test_tristate_truthiness_guard.py` bans implicit truth tests on tri-state facts; withhold input only on confirmed absence (`is False`).

Where to look under `ouroboros/`:

- Requests: [image contracts](../IMAGE_GENERATION.md#direct-api-contracts) (`tools/imagegen.py`, `gateways/image_api.py`), DeepSeek Search query limits (`gateways/search_api.py`), schema ceilings (`provider_models.py`). A shared Go session ID mixes conversations (`opencode_go.py`); QwenCloud's region, token, effort and quota rules (`qwencloud.py`); Kimi Code membership and Open Platform Chat (`kimi_code.py`, `kimi_payg.py`).
- Cost and turn state: cache boundaries (`llm_attempt.py`), shared Codex prefixes with per-conversation turn state (`llm_claudexor.py`), live tariffs for cost and budget accounting (`pricing.py`, `llm_pricing.py`).
- Effort/history: tiers (`provider_models.py`), forced calls vs thinking (`llm_openai_compatible.py`), signed prefixes (`transcript_prefix.py`), key-bound and sealed replay (`reasoning_artifacts.py`), Z.ai 1214 (docs, 2026-12-22: `request_wire_recovery.py`).
- Routing and choices: filters can limit failover (`llm_route_options.py`); stale Ultra support can hide or send a tier (`transport_custody.py`). ID aliases and migration of retired defaults must preserve saved choices (`provider_models.py`, `server_runtime.py`).

### Provider Independence

One configured provider suffices for loop, commit review, scope, safety and context/memory—no hidden OpenRouter or second provider (SSOT for ARCHITECTURE and CHECKLISTS item 11(h)). Tool schemas are provider contracts: validate the shipped registry against JSON Schema and its cross-provider subset, and run bounded Main canaries; bad arguments/schemas stay red (no prose parser, provider hop or unbounded retry); PR jobs stay secretless (ARCHITECTURE §8 "CI topology").

A provider change covers credentials, readiness, exact model-id migration, Main/Light/Fallback and review-pool defaults (keeping explicit choices), canonical tool/reasoning/image/cache intent in `llm.py` with leaf wire projection/recovery, nullable pricing, honest capability gaps, review/scope routing, sourced context windows and direct/single-provider tests using real redacted `tests/fixtures/llm_wire/` streams (handmade fixtures prove no dialect). Local-only installs keep local routes; unauthored slots are proposed blank. Window size and reading coverage never change review authority (BIBLE P3; DEVELOPMENT §5).

Keep model ids/defaults in code/config. `provider_models.ACTIVE_MODEL_SETTING_KEYS` serves active consumers; `LEGACY_MODEL_SETTING_KEYS` is migration-only. `OUROBOROS_MODEL_HEAVY` + `USE_LOCAL_HEAVY` seed an API actor only with no canonical list, never a slot, readiness signal, probe or fallback. `-pro` is an OpenRouter slug (direct OpenAI uses plain Sol and its connection API); prefixes grant no admission. Non-OpenRouter Chat normally sends `reasoning_effort` (projections and fixed-effort Kimi omissions: ARCHITECTURE §§6.2, 7); direct Anthropic and OpenAI Responses keep native transcripts, with no synthesized effort-to-`budget_tokens` policy (§7 "LLM output token budgets"). Missing optional features degrade explicitly without crashing or rerouting.

Canonical history and tool schemas stay function-shaped, never a second stored transcript per dialect; static normalization precedes request-wire binding, and learned request-shape adaptation uses `ouroboros/request_wire_contract.py` (exact route, closed actions, shared TTL, no provider prose or route switches, explicit `none` never durable).
