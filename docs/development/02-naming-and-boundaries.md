# Naming and boundaries, prompts, books, records, providers

Read this before you name something, connect two modules, change a command, a tool, a prompt, a price or a provider, or write in ARCHITECTURE or DEVELOPMENT. The rules keep Ouroboros readable to somebody who did not build it.

**Write in English,** in code, comments, commit messages and the interface. Never add a language file for the interface: each installation keeps its own translations (ARCHITECTURE §10 invariant 29).

**Name a thing for what it answers for,** not for the technique it uses, and spell it by PEP 8. A tool is named `{verb}_{noun}`, like `read_file`, or as its family is, like `knowledge_read`.

**Prefer functions in a module to a class without state.** A tool stays a thin wrapper: it checks its input, calls the module that owns the work and formats the answer.

**Dependencies run in one direction.** The page and the command line call the inbound gateway (`ouroboros/gateway/`), which calls the module that owns the decision. The host, the program around the mind, bases its rules on contracts of its own, and outbound adapters (`ouroboros/gateways/`) fulfil them. What one provider or transport needs never becomes a condition of a shared rule (chapter 13). Many core modules still import from `ouroboros/gateway/`; add no other. `tests/test_domain_manifest.py` fails on a new import direction between two domains, a growing cycle, a changed late import and a function body copied across domains (chapter 01).

**Record who wrote a chat row where the row is made,** in its `role` and before it is saved. The last text of a task also carries `terminal_origin`: `model_final` for the answer the model chose, `host_salvage` for text the host kept from work that broke off, `host_notice` for the host's own. Never guess the author from the words, and never present a text the host picked as the model's final answer (`task_finalization.py`, `tests/test_terminal_provenance.py`, `tests/test_host_message_voice.py`; DESIGN "Chat authorship and System rows").

Review enforces the rest (CHECKLISTS item 11 `development_compliance`).

### CLI and headless work

**A CLI command is a client of the gateway** (`cli.py`). It keeps no task states, no scheduler and no file manager of its own (`tests/test_headless_cli.py`). Only `ouroboros server` and `--start` start the server.

**Another folder changes where work happens, not where the rules come from.** A task in an external workspace or a Project folder starts there and keeps its facts and journal, but not its scratchpad, by that place. `BIBLE.md`, the prompts and the review rules still come from Ouroboros's system repository. The place takes no tool away. The GitHub tools take the repository of the selected place, unless the call names another, and ignore `GH_REPO` (`tools/github.py`, `tests/test_external_workspace_access.py`). Every action that changes or controls Ouroboros itself, such as the reviewed commit, rollback, promotion and restart, stays with the system repository or the task's private copy of it.

**Resolve every path that a tool receives in one place,** `build_resolved_resource_binding` in `tool_access.py`, so the guard and the tool judge the same file. Never cut off the leading slash of an absolute path first, because the path would then name another file inside the root (`tests/test_file_resource_consistency.py`; ARCHITECTURE §6.1 "Resource roots and physical file identity").

**The right to write comes from the task's access and the target, never from the look of a command.** The words of a command prove neither a write nor its absence. Outside Cyber Pro, the widest access mode, the host looks for a target in them only to refuse a write (`tools/registry_guards.py`, `tools/shell_guards.py`). Below Pro a guess is enough to refuse a write to a protected file. For leaving its folders a guess stops only a helper, a task that another one delegated (`tests/test_shell_write_fence_principals.py`). None of these checks limits a program once it runs, so never promise a sandbox, neither here nor over SSH (ARCHITECTURE §6.1 "Safety and runtime mode").

**A secret is known by its place, not by a word in its name.** Two lists name the places: the owner's credential stores (`credential_shapes.py`) and those in Ouroboros's data folder (`tools/core_secret_paths.py`). Never refuse an owner's file, such as a public certificate, for a word or an ending in its name (`tests/test_credential_shapes.py`). There are two exceptions. Outside Cyber Pro a live environment file, such as `prod.env`, but not a template such as `.env.example`, is not attached to a task, handed over as a result or, while untracked, captured with a change (`workspace_patch_rules.py`). Of a file that ends in `.env` or is named like `credentials.json`, reviewers of a change are sent only the diff, with the few lines around it; other live files, such as `.envrc`, they get whole (`tools/review_file_pack.py`). **A live `.env` still travels** with a delegated run that has a private copy of its own in a Git project, and to another computer, unless Git ignores it and nobody names it as an input (`subagent_worktrees.py`; ARCHITECTURE §6.9 "Runs on another computer"). Code navigation still breaks the rule: it skips a file such as `design-tokens.json` for its name (`code_intelligence.py`).

### Cognitive quality

Never lower model quality, reasoning effort, output limits or context breadth to save time or money, because they decide how well Ouroboros understands and how much it remembers (BIBLE P1). An intended narrowing is a decision recorded in the plan, the books, the tests and the evidence. Outside Cyber Pro only the owner makes it, and the proposal says what is lost and puts the option that keeps full quality first. Tests pin the main output limits (`tests/test_max_tokens_constants.py`) and the default effort (`tests/test_settings_effort.py`); the rest is for review (`capability_regression`).

### LLM-first affordances

**When the model picks the wrong tool, do not add a hint to `prompts/SYSTEM.md`.** It makes every request longer and competes with the tool's own description. Nor does one mistake justify a new rule in the host. First show that a capability or a piece of information was missing, or that the requirement holds without the incident. Then repair the tool, its schema or the information where the choice is made. Do not prescribe how the model reasons, talks or works with others only to make something testable.

**When to tell the owner, try again, wait or take a substitute is for the model to judge** (BIBLE P5). No threshold, timer or counter decides it. A number in code only sets a limit: a physical one, or one of safety, money, transport or expiry. A threshold may inform the model, but it states its fact once and gives no advice (`task_pacing.py`). Where no model can judge, as when a provider fails, the host acts by itself (ARCHITECTURE §10 invariant 20).

**If the model has no means to act on its judgment, add the means.** One such means is a notice to Main, the owner's own chat. The host decides from its own records who may send it: a task of a Project, one the owner started or one that serves an outside chat, never a helper or hidden work (`tools/control_runtime.py`). No chat id proves who the owner is, not even Main's, because self-started work runs there too.

**`prompts/SYSTEM.md` says how Ouroboros decides,** and only that, because it goes whole into every turn, helper and wake (a turn that Ouroboros starts by itself), in every context mode. Each prohibition and safety rule stands there once. The list of files critical for safety stands there on purpose (`tests/test_packaging_sync.py`).

- **How one capability works is told where the model sees it when it needs it, and each fact stands there once.** The head of the tool's description holds what the model needs to choose the right tool and to avoid a step that cannot be undone, because on one route to OpenAI the rest may be moved or cut (`openai_chat_custom.py`). A parameter's description holds what gets its value right. Everything else stands in the typed result or refusal, or in a text of the host shown only while the capability is on.
- **Only a tool's own description may say when to choose it.** Host text that is shown at times states facts and a role's duties, never which choice to make. A description speaks as the mind does ("I", "my human"); a notice, a result or a refusal speaks to it ("you", "your human").
- **A sentence about one capability stays in `prompts/SYSTEM.md` only while a model that gets the smallest supported request could not choose without it:** a request in Nano, the smallest context mode, on that OpenAI route, or of a helper that cannot open the books. The commit names the place that lacks the fact. If you remove a sentence still needed, say there or in the pull request where its readers find the fact.
- **State a prompt's size in bytes before and after every change,** in the commit or pull request.

**Hand a failure back to the model.** Write no recovery plan into the host. Return a typed result: a status and a code beside the text, with secrets masked, the stage that failed, what had already taken effect and a way to repair it.

**Follow an argument whose meaning is clear, and refuse an unclear one in one complete reply.** If a value, or an extra field that the tool declares, has exactly one meaning, act on it and say so in the result. If it asks for something the call cannot give, or can be read in two ways, refuse before anything happens (`tools/tool_resolution.py`). The reply names each field, the value of a declared one and the repair, or the model sends the same call again (`tools/arg_feedback.py`).

**A tool that knows it failed says so in a typed result** (`tools/tool_result.py`). An older tool's plain text counts as a failure only if it is JSON with `"ok": false`, or if its first line is `⚠️ IDENTIFIER` with an identifier the host knows, such as one that holds `_ERROR`, `_BLOCKED` or `_TIMEOUT`, but not `GIT_ERROR` or `REVIEW_BLOCKED`. Any other text, `ERROR: ...` included, is recorded as success. For a skill's tool only the JSON form counts, and for a tool of an MCP server only the protocol's `isError` (`mcp_client.py`). A wrapper that adds words uses `append_published_text`, or the type is lost. `tests/test_typed_tool_refusals.py` finds a built-in tool's text that opens with `ERROR:` or `⚠️` but has no identifier. It misses plain prose, an unknown identifier and a text held in a variable; its list of exceptions stays empty.

Review checks the rest (CHECKLISTS item 14(a)).

### Documentation contract

**Two books describe Ouroboros.** ARCHITECTURE is the map of the body, Ouroboros's own code: what exists and where, how it flows, and why (BIBLE P6). DEVELOPMENT says how to change it. Each rule there names what enforces it: a test, a function, a gate, a CI lane, or review alone.

ARCHITECTURE tells the main line of each mechanism in the present tense. DEVELOPMENT, and §10 and §11 of ARCHITECTURE, tell what a change must keep: rules that span modules, edits that belong together, places that refuse when in doubt, and what other programs rely on. Nothing they leave out is a gap by itself: the code, its docstrings and tests hold the rest. Both books tell each fact once, in the chapter that owns the part, and any other place gives the address. They also cite, and do not repeat, what `BIBLE.md`, CHECKLISTS, DESIGN, PERSISTENCE, CLIENT_CONTRACT and `config.py` (the defaults) own.

**A page answers six questions:** what happens, from the cause to the result a person sees; who decides and where the truth is kept; what survives a crash, a restart or an update; the limits and what happens at them; why it is so and not otherwise; and where to look. Leave out how one module does its own work, conditions few will ever meet, names nobody outside the code meets and what another place already tells, unless without them somebody loses data, money, privacy or control. Registries (modules, endpoints, tools, settings, stored files) stay complete, one short line a row. A sentence that was true with its exceptions stays true without them: write "as a rule" rather than "always", or name the class of the exceptions. Use whole sentences that say who does what and why, and put a name in backticks after the words that explain it. Before you tell a mechanism, search both books for its names. When a change adds a condition to a rule, rewrite the rule's sentence instead of putting a second one beside it. Explain a new term at first use or in ARCHITECTURE §10 "Words used here". Review checks how a chapter is written (CHECKLISTS item 5 `architecture_doc`).

**Name a file in the section whose rule its reviewer needs, and nowhere else.** Reviewers of a change to the body get the sections of DEVELOPMENT that name a touched file, as far as they fit, and some reviewers can open nothing else.

**Replace what a change makes wrong** in the same commit, the opening of the chapter included. The openings of the ARCHITECTURE chapters stand in the Body Map, which as a rule goes into every request of Ouroboros. They say what the part gives Ouroboros, how it is reached and which limit can change its choice.

**The lists of modules** are in ARCHITECTURE §1.1 to §1.3 (Python) and at the opening of §3 (browser). A row there names the files of one family, says what it does and gives the section that tells the mechanism; a name without a folder takes the last one shown before it. The first words of each file say what that file does. File names in both books as a rule leave out the folder `ouroboros/`: `gateway/router.py` is `ouroboros/gateway/router.py`.

**What does not belong in a chapter has its own place.** History is in Git and the README, decision codes and labels of review rounds in commits and pull requests. Work still to be done is an issue; the book states a limitation once, where it prevents a wrong step, with its `(issue #NNN)`. Dates and measured numbers stand beside the code they justify. A choice that was turned down for a reason that no single file owns goes to ARCHITECTURE §10 "Closed roads".

**Git tracks only what has a continuing purpose.** Plans, backlogs, review packets and run logs stay outside, and one-off tools leave once their work ends.

**Name a new test module after the behaviour or the module it protects,** never after a round, a batch, an issue, a pull request or a version. **Never import one test module from another:** put what tests share into `tests/_*.py`, or the commit gate can miss a test that a change reaches. Only review enforces both.

**A book is one entry page and one chapter for each subject.** The entry page holds a title, an introduction and `## Chapters`, one flat list with one link in each item, in ARCHITECTURE also the list of the other manuals, and no fact of its own. Each chapter begins with its title and an opening paragraph. **If one chapter has no opening or the list is broken, the whole book does not load,** and the next request goes out without it or is refused if it needs the book. Without the heading `## Chapters` itself, the entry page silently passes for the whole book.

A heading is an address that code and other chapters cite, so it occurs only once in a book, and a chapter keeps its title (`tests/test_reference_book_migration.py`). A new or split chapter of ARCHITECTURE needs its row in `[references]` of `domains.toml`: `python scripts/check_domains.py` checks that, the commit gate does not.

**Never read an entry page with `read_text()` to learn what a book says.** It contains no chapter, so a test that looks for words of the book there can pass and prove nothing. Use `load_governance_doc`, in tests `governance_doc_text` from `tests/_governance_docs_shared.py`.

`tests/test_reference_book_validation.py` checks the shape of both books. `tests/test_docs_sync.py` checks that ARCHITECTURE names every runtime module, HTTP endpoint and setting with a default, and refuses traces of history and Cyrillic letters in most sections of both. When only a chapter changes, the commit gate runs neither these two nor the one for titles: run all three yourself.

#### Size rule

Two totals are compared with the commit a change started from, and as a rule neither may end larger: the first request a mind is sent, and the prompts that this request does not carry. Text added to one of them is paid for in the same change by at least as many bytes that leave the same total. The repository owner's `book-growth` label on a pull request lets either total grow in all merges checked together with it, and means nothing else.

**The first request** is that of one small task on a fresh install, in each of the three context modes, Low, Max and Nano, each compared by itself (`tests/_first_request_budget.py`).

- Text that stands in all three modes counts in each of them, whether added or removed: `BIBLE.md`, `prompts/SYSTEM.md`, the Body Map, the design bible and the headings of `docs/DESIGN.md`, a line of the host that every mode shows, and the description of a tool whose schema stands in Nano (`tool_policy.NANO_STANDING_SET`).
- A shorter description of any other tool pays nothing in Nano, and the parameters of a tool that has to be fetched first pay nothing at all.

Never pay with a fact that a mind still needs (chapter 03, "Paying down a size cap").

**The other prompts** are `prompts/SAFETY.md`, `prompts/CONSCIOUSNESS.md`, `prompts/FOCUS.md`, `prompts/FIRST_MEETING.md` and any new `prompts/*.md`. This total may also grow by as many bytes as `prompts/SYSTEM.md` lost in the same change.

**A book chapter must fit one default `read_file`,** which holds at most 2,000 lines and 80,000 characters. One past the limit is split by subject with its reasons kept. Whole books and the other handbooks in `docs/` have no limit.

**Who checks.** The `size_ratchet` lane compares the totals. In the official repository the check after a merge runs it and reports a growth as a red test and usually an issue. The check before a merge does not. CI started by hand or for a release runs it without this comparison. No growth stops a local commit. To know before a merge, run the lane with `OURO_SIZE_RATCHET_BASE_REF` naming the commit or branch the change started from (chapter 14, "Pytest marker lanes").

Two other checks have numbers of their own: `scripts/nano_reference_capacity.py` for what a small local model can hold, `tests/test_two_part_brief.py` for what a reviewer without tools is delivered.

### Generality and emergence (P13)

A nontrivial change can patch one case, solve the class the case belongs to, or build a framework for cases that do not exist yet. Solve the class. Shared structure needs proof that the class is real: an invariant that several real cases show, or one boundary that is already stable. If in doubt, generalize what a thing means and who decides it, and keep the mechanism small and local until a second real consumer arrives. A reviewer's finding is evidence for this judgment, never a rule by itself (BIBLE P3).

### Pricing and admission

**Never write a model's price into the code,** neither as a table, nor as a guess from its name, nor as a fallback, because it goes stale unnoticed. Take it from the provider's reply or a catalog read for the exact route (`pricing.py`, `llm_pricing.py`, `pricing_catalog.py`). Until one of them answers, the call keeps `cost=None` and `cost_final=false`. An estimate leaves `cost_final=false`, because it is not a bill. A local call costs a known zero.

**The one exception is a tariff the owner sets,** `OUROBOROS_MANUAL_PRICING` (`manual_pricing.py`), for the text tokens of a route that neither a reply nor a catalog prices. It never prices a special service tier, a paid extra, media, or a local or subscription route. The most specific key that matches counts, and if that entry is invalid, the price stays unknown (ARCHITECTURE §6.2 "Budget tracking").

**An unknown price is neither free nor a reason to refuse.** By itself it blocks no model. A limit that is already spent still binds, even on a call to an API whose price is unknown (ARCHITECTURE §10 invariant 28; `tests/test_pricing.py`, `tests/test_budget_limits.py`).

### Anti-pattern: content-derived identity for host-minted records

When the host records something that arrives, it fixes the identity of the record at that moment and hands it on by value. For the owner's message this is `origin_message_ref`. Do not look for the record again by its text, a hash of it or its first words: text is routinely rewritten on the way. A hash may check a record you already hold; it may find one only for an old address without a reference (`project_dialogue.py`).

**Make the consumer ask for the reference.** `bind_task_to_project(..., *, origin)` in `projects_registry.py` takes the reference, or one of a closed list of reasons for its absence, and raises otherwise. A stored reference is never replaced (`tests/test_v6730_origin_invariant.py`, `tests/test_projects_v6640.py`).

**Neither likeness nor a common origin makes two things one.** Whether two loosely named things are the same is for the model to judge, never string equality. The message a task came from says where it began, not which work it belongs to (ARCHITECTURE §6.15 "Project placement"; `tests/test_one_work_placement.py`).

**Records of checks are the exception: their identity comes from their content.** The host matches these receipts by one typed key, never across kinds, or a pass that names only a command could clear the failures of two different criteria. Only a failure that names nothing is cleared by any later success (ARCHITECTURE §10 invariant 16; `tests/test_v678_receipt_reconciliation.py`, `tests/test_v647_megacommit.py`). Three rules of `_outcome_receipts.py` hold wherever records are compared:

- Where the kinds of record are a closed set, keep their properties in one table (`IDENTITY_KINDS`), and let a missing kind raise.
- Work out the identity once, and use that one result to compare, count and show which key decided.
- When you change how a stored text is written, store a version with it (`check_rendering`) and think through an old failure with a new pass and a new failure with an old pass. What is unknown must not clear a failure.

### Anti-pattern: an open default behind a closed exception list

A consumer never rebuilds with a list of exceptions what the producer already knows, because a new name would silently get the default. It decides from what the record holds, as `blockVisible` in `web/modules/chat.js` does, or reads a fact that the producer stamped from its own table, as the host stamps `routing_action` from `ROUTING_VERBS` in `tool_capabilities.py`.

A list of exceptions is right where the module that owns the fact keeps it and a new name should get the default. `OBSERVE_WORLD_MUTATION_TOOLS` in `tool_capabilities.py` names the built-in tools that a wake at the lowest level, Advises, as a rule does without. **A new tool that acts is open to such a wake until you add it there,** and `tests/test_consciousness_authority.py` catches a forgotten one only if its entry is marked `mutates_worktree`.

### Task-authored messages are never owner text

Who speaks decides what a message may do, so the host records the speaker and nobody works it out again. When a turn starts a work or writes to one, `_routing_issuer` in `tools/control_routing.py` names the owner only if the turn runs directly in the chat and was stamped by the owner door, the code that takes in the owner's own messages. Otherwise a task speaks. Never infer the speaker from a chat id, an empty client id or a direct turn alone: a wake is one too. Give the model no tool argument to claim the owner's voice with.

- **What one task tells another** travels as `KIND_TASK_MESSAGE` with a provenance that says whose words it holds, or as the note in a relay (`owner_relay.py`). It is never `KIND_OWNER_TEXT`, or a task could write its own request in the owner's name. The words of an independent task, of a peer or of the reader's own helper are context and stay out of the owner corpus, the list of inputs that a task keeps and is judged by. What a parent tells its helper, or passes on from another helper, does enter the helper's list, marked with its author (`tests/test_task_authored_messages.py`, `tests/test_peer_task_provenance.py`).
- **A new provenance** touches three places in `owner_mailbox.py`: `TASK_MESSAGE_PROVENANCES`, or the message is not written; a branch in `deliver_task_message`, or a wrong author is named; and, unless it carries an instruction, `CONTEXT_ONLY_TASK_PROVENANCES`, or it is taken for one.
- **The owner's words stay the owner's** wherever the host carries them, and no text is the owner's merely because a task says so. Every unfinished task of a work must be able to take the exact row, word for word, at its next step. For a helper that the owner did not write to, they outrank its assignment but add no acceptance criterion and no reply that it owes (ARCHITECTURE §10 invariant 26; `tests/test_helper_owner_words_flow.py`).
- **A card belongs to whoever wrote it.** Name the author of its question and labels whenever the host knows it. A press on an option is the owner's act and counts as their answer, but the label is not their words. A comment typed beside it is (`tests/test_press_is_an_act.py`).
- **Whatever retells is signed.** A note, a plan or a brief names its author and time, or says that they were not recorded, and never passes for a person's words. Host text never says what a person meant. Only review checks this.

### The owner corpus archives inputs; the owner door's stamp is the only authority

A row of the owner corpus proves only that the task received those words, and its label states what the host knows of their source (`loop_messages.py`). An objective that another task drafted for independent work never becomes a row, nor does a note from a program, which Safety reads under the program's name. No label decides acceptance: the task contract (or else the plan's `done_when`) and the owner's recorded words and choices do.

Whether the owner opened a task is one recorded fact, `owner_ingress`. Only the stamp of the owner door (`server_owner_routing.py`) proves it, never the way a turn runs or a client id, and a program's note does not count even with the stamp. Read it with `run_origin` (`dialogue_provenance.py`). No caller can supply the stamp. A task that the owner's turn starts with `start_task` inherits it, except with `mine=true`, but speaks as a task (`tests/test_run_origin_provenance.py`).

### Anti-pattern: a chat id tested for truth

A chat id is a value and not a boolean. `0` (`HIDDEN_CHAT_ID`) is a real address, the hidden partition. `None` means that there is no address, and a negative id is synthetic traffic between agents. So `if chat_id:` drops a notice for the hidden partition or sends hidden work to Main.

`supervisor/message_bus.py` has a function for each question: `notification_chat_route` (where does this notice go?), `row_chat_identity` (which address does this record keep?) and `coerce_chat_identity` (what does this value say? Main, if it is unreadable). Headless work gets its address once, at admission (`supervisor/log_addressing.py`; ARCHITECTURE §12 "Chat-id delivery").

`tests/test_chat_id_truthiness_guard.py` enforces the rule in `supervisor/` and `ouroboros/gateway/` with the exceptions in its list `ALLOWED`, but misses a default such as `or 1`, which `resolve_reply` in `chat_references.py` still has.

### External facts: unknown is not no

What a model or a provider accepts, holds, costs and is called all change without a release of Ouroboros. Decide from evidence about the exact route: its own metadata, its refusal, a dated probe of that route or an explicit setting of the owner. A name, its beginning, a family of models or another route is not evidence.

**Unknown changes nothing.** Without evidence the owner's input, the tools and an explicit request go out as they are, and the route answers for itself; an attachment has more conditions (ARCHITECTURE §6.14). A function that reads a capability returns `True`, `False` or, when nothing is known, `None`, and only `is False` means no.

**A refusal is about one request.** Repair that attempt, unless the refusal reports work or a charge, say what you changed in the request as sent, and leave the owner's saved choices alone. Record a lasting no only after the repaired call has succeeded, for the exact route the evidence covers, and until the record expires (`request_wire_recovery.py`; ARCHITECTURE §10 invariant 13).

**What was asked, sent and reported are three values.** Direct Z.ai is sent `high` when `medium` was asked for, so a call that succeeds says nothing about `medium`; without the field Z.ai bills it at `max`.

**A rule that names a provider or a model needs a record** beside the code that enforces it: the source, the date if known, the exact scope, whether it was seen live, how to check it again, and what goes wrong if it is out of date. The rule for GigaChat's effort (`llm_gigachat.py`) still has no source or date.

Test with `tests/test_image_capability_contract.py` and `tests/test_model_name_invariance.py` (`MAPPED_EFFORTS` for exact model and route effort maps, `DECLARED_EXCEPTIONS` otherwise). Add capability readers to `TRISTATE_READERS` in `tests/test_tristate_truthiness_guard.py`.

| What the record says | Where |
|---|---|
| what the image APIs take and return ([contracts](../IMAGE_GENERATION.md#direct-api-contracts)) | `tools/imagegen.py`, `gateways/image_api.py` |
| the same for video | `gateways/video_api.py` |
| picture limits and which adapters carry original audio, PDF or video | `vision_image_limits.py` |
| length of a DeepSeek Search query | `gateways/search_api.py` |
| tool schemas and efforts a provider takes | `provider_models.py` |
| old spellings of ids, former defaults | `provider_models.py`, `server_runtime.py` |
| OpenCode Go: an id for each conversation, or two can mix | `opencode_go.py` |
| QwenCloud: region of a key, limits, efforts, quota errors | `qwencloud.py` |
| Kimi's two products | `kimi_code.py`, `kimi_payg.py` |
| Hopscotch: cache of five minutes, no `medium` for GLM | `hopscotch.py` |
| Ollama and local reply grammars | `llm_ollama_wire.py`, `local_reply_grammar.py` |
| where a cached prefix may end | `llm_attempt.py` |
| Codex: a cached prefix shared by conversations | `llm_claudexor.py` |
| Claude Code: its cache marks and how far back they reach | `claudexor_model_source.py` |
| live tariffs | `pricing.py`, `llm_pricing.py` |
| DeepSeek: a forced tool call only without thinking | `llm_openai_compatible.py` |
| when signed reasoning is dropped | `transcript_prefix.py` |
| reasoning bound to a key or an endpoint | `reasoning_artifacts.py` |
| Z.ai's error 1214 | `request_wire_recovery.py` |
| a filter leaves OpenRouter fewer endpoints | `llm_route_options.py` |
| where the tier `ultrafast` can be sent | `transport_custody.py` |
| OpenAI's refusal of Flex without an error code | `llm_attempt.py` |

Smaller records are in `openai_chat_custom.py`, `openrouter_attribution.py`, `request_wire_google.py`, `search_routes.py`, `size_refusal.py` and `zai_chat.py`.

### Provider Independence

**One configured provider is enough** for the agent loop, Safety, context, memory and commit review with its coupling question. None of them may quietly need OpenRouter or a second provider.

**Tool schemas are a contract with every provider.** `tests/test_provider_contract_catalog.py` checks every tool that ships against the subset of JSON Schema that all providers take, and a release run of CI (`scope=release`) also sends each route it tests as many of them as it takes. Wrong arguments and a refused schema stay red: never make them pass with a parser of prose, another provider or retries without a limit.

**A change of a provider covers the whole route:**

- credentials, the check that the route is ready, and the migration of saved model ids to the exact new ones;
- the proposals for the Main, Light and Fallback models and for the review pool, which never replace a choice the owner saved;
- tools, reasoning, images and caching, in one common form in `llm.py`, the wire form in the provider's own module, repairs of a refused request in the shared `request_wire_recovery.py`;
- a price that may stay unknown, missing abilities named as missing, the routing of reviews, and context windows with a source;
- tests of the direct route and of an install with this provider alone, which replay a real stream from `tests/fixtures/llm_wire/` with its secrets removed.

**A local install stays local.** Light and Fallback models that nobody chose are proposed blank wherever no route serves the shipped defaults, and while Main runs on a Claudexor or Kimi Code subscription, so that there a key added for another purpose never becomes a role's paid route; beside a local Main it can (`server_runtime.py`, `tests/test_server_runtime.py`; ARCHITECTURE §7, "Main on a subscription").

**Model ids and defaults live in code and configuration.** A new reader of the model settings takes `ACTIVE_MODEL_SETTING_KEYS` from `provider_models.py`. The retired pair `OUROBOROS_MODEL_HEAVY` and `USE_LOCAL_HEAVY` may only seed one row of the owner's list of helpers (`OUROBOROS_SUBAGENTS`) on an install that has saved no such list. It is never a role, a sign that a route is ready, a probe or a fallback; `safety.py`, `pricing.py` and `subagents.py` still break this.

**A model's name is no permission.** Its beginning never shows that the model may be used on a route, and an ending such as `-pro` can mean something to OpenRouter alone (`deep_self_review.py`).

**Effort and the limit on output are separate controls,** so never work out a thinking budget (`budget_tokens`) from the effort (`tests/test_anthropic_native_custody.py`). When a provider lacks an optional feature, the loop as a rule says so in the call's marks or usage and goes on without it, on the same route.

**Keep one history and one set of tool schemas,** in the form of function calls; no dialect gets a second stored transcript (ARCHITECTURE §6.12 "One history, a copy for each provider"). **Learned repairs go through one contract,** `request_wire_contract.py`; the size of a window is learned in `window_learning.py`. A repair holds for one exact route, belongs to a closed set and expires; one that sets the effort to `none` is not kept. The provider's words can select one, but they are never carried out as instructions and never change the provider, the API or the model.
