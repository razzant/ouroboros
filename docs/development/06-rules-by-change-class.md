# Rules by change class: tools, skills, outside chats, body, Android

Find the section for the kind of change you are about to make and read it first. Helpers, delegated runs, Stop and Settings are in chapter 06.1, and model calls, lost answers, waits, the loop, result review and the code of reviews in chapter 06.2. Each section names the tests or functions that enforce its rules, or says that only review checks them, and leaves mechanisms to ARCHITECTURE (chapter 02, "Documentation contract"). Reviewers score a change by one checklist, `docs/CHECKLISTS.md`; its item `development_compliance` brings this handbook's rules into review. The words of both books are explained in ARCHITECTURE §10 "Words used here".

### Tool registration and guard surfaces

**Give a tool one entry and one policy.** The `get_tools()` of its module exports a new built-in tool as a `ToolEntry`. Its safety policy stands there or in `TOOL_POLICY` (`ouroboros/safety.py`), never in both, and says whether Safety, a separate check by a model, reads a call before it runs. `skip` is only for effects that the host, the program around the mind, already contains; other tools take `check`. `check_conditional` is for file editors and tools that run commands: it passes what the host can prove harmless, and everything when Safety is set to Light. If some values of the `action` of a `skip` tool change something, name them in `CHECKED_ACTIONS`. `tests/test_safety_policy.py` refuses a tool with no policy or with two.

**Say what kind of tool it is** in `ouroboros/tool_capabilities.py`. A file editor joins `FOREGROUND_MUTATIVE_TOOLS`, so that a later call waits for its write. A tool that starts work or changes anything outside Ouroboros's own memory joins `OBSERVE_WORLD_MUTATION_TOOLS`, or background consciousness, the thinking that Ouroboros starts by itself, may call it even at its lowest level, Advises. Each list for helpers, tasks that another task started, gets a tool only if that kind of helper needs it.

**Make a writer known to the guards.** A writer that is missing from their lists is still offered and called, only without their checks:

- **A file editor** joins `_ROOT_ARG_REPO_WRITE_TOOLS`, `_PATH_NORMALIZED_TOOLS` and `_TARGET_BINDING_OPERATIONS` in `ouroboros/tools/tool_resolution.py`, and `_payload_write_paths` must return every path its call will touch.
- **Every tool that changes a repository,** an editor too, joins `_REPO_MUTATION_TOOLS` in `ouroboros/tools/registry_core.py`, by which the access mode Light protects the body and a managed deployment its code (`docs/DEPLOYMENT.md`).
- **A tool that always changes the body and takes no `root`** also joins `_SYSTEM_INTRINSIC_REPO_MUTATION_TOOLS`.

A tool that writes to the body also needs a private copy of it first ("Own-body candidates and adoption"). Test a new writer through a real dispatch, with a `root` and without (ARCHITECTURE §6.1 "Tool capability and execution").

A tool reports a missing target only after every other check, or a miss could hide a refusal (`tests/test_discovery_miss_warnings.py`). A wrapper that forwards a call takes its own parameters positional-only (`/`), or a tool's argument of the same name breaks the call (`tests/test_pause_forwarding_names.py`).

**Decide who sees new data and who digests it.** Whoever adds a memory or data file decides in the same change whether it enters the model's context (`ouroboros/context.py`). Whoever adds or lengthens a part of every request names who digests it into something shorter, and when, because a part that only grows is a defect (BIBLE P1). Only review checks this.

**Ask the one function that decides.** `ToolRegistry._builtin_hidden` decides whether a task sees a built-in tool; rewrite the list that `tests/test_tool_visibility_golden.py` compares only for a change you intended. `workspace_copies.protected_write_admitted` decides by the access mode whether an editor, `vcs_restore` or an applied patch or copy may write a protected file of the body. Outside Cyber Pro an acting helper, one that may write, also needs its own right to such files, because a patch's author lends it none (`tests/test_isolated_copy_corrections.py`). The editors, `vcs_revert` and the commit gate admit the task that resolves an official update in every mode.

**Git in a shell command** may change any repository except the body and what lies inside the installation's data (`ouroboros/git_shell_policy.py`, `tests/test_git_shell_policy.py`). The body is committed with `commit_reviewed`. An acting helper with its own copy of the body may use Git only to read that copy, because the parent commits. Cyber Pro lifts these limits.

**A renamed or merged tool must not undo an old restriction,** which a saved contract keeps under the old name. If the old name should still work, set `ToolEntry.alias_for`. If only saved records use it, add it to `TOOL_NAME_ALIASES` (`ouroboros/contracts/task_contract.py`), and a ban on it, or a permission, reaches the successor by itself. Every other pair, one with `alias_for` included, goes by hand into `_disabled_tools` (`ouroboros/tools/registry_guards.py`): in both directions when the two do the same, only from old to new when the new one does more. Where the old tool covered a part of the new one, withhold that part. The pair `inspect_subagent` and `inspect_route` is still missing there. A permission must not grow either (`tests/test_presence_tool_renames.py`, `tests/test_tool_facade_boundaries.py`).

**A tool is replaced only when its successor does the whole job.** Prove with a lasting test that it reaches the same result for every kind of target; dropping one needs the owner's consent that names what is lost (CHECKLISTS item 7 `capability_regression`).

### Which Python or Node a command runs

`ouroboros/process_interpreters.py` replaces only a bare name such as `python` or `node`, never a path or a version. Choose Python before the guards, so that they judge what will run. Choose Node only after the shell guard and the safety check, because testing a planted `node` would run it for a call that they refuse (ARCHITECTURE §2 "Interpreters").

### Capability placement

Before you build a new capability or control, compare it with the best that the existing pieces can do together, and weigh the gain against what the change costs to keep.

**Offer the lowest rung that gives the gain,** whoever asks and even if the request names the core:

1. a setting;
2. a skill that is installed or that `skill_search` finds;
3. an arrangement of existing pieces;
4. an entry in a skill's manifest (`contributes`);
5. a skill's code: routes, tools, providers, page modules;
6. a seam in the core, where skills can attach.

Go higher only if the person who asked knows the lower rung and still wants the higher one. An update leaves a skill alone, but a private edit of the core must be merged again.

**Read a catalog skill before you adopt it.** Propose first what is the owner's choice: a skill from a source marked `review`, which means a paid review, one that needs keys, a sign-in or background processes, and one for outside chats. Install any other and report if the owner asked for it, or if it is light, comes from a `trusted` source and serves the task; else propose it too.

**The core is open for extension and closed for features.** It keeps the seams and the floors, what every rung relies on, such as Send and authorship, sign-ins, Panic and recovery. Other code for one vendor or feature is a defect there unless the plan names the floor it serves.

**A seam comes with its first consumer,** in the same change, and is not shaped for that one alone. The core reads the contract and never asks for a skill by name, though a few old places still do. A contract for several providers never falls back to another one silently.

All this is judgment, not a gate (CHECKLISTS item 28 `capability_placement`). Mechanisms are in CREATING_SKILLS and CLIENT_CONTRACT §11.

### Skill repair and payload lanes

A skill's payload is the folder of its files (ARCHITECTURE §13, §6.5 "Skills and extensions").

**A repair is ordinary work on one chosen skill.** The press of "Ask Ouroboros to fix" is the owner's, but the host writes the prompt it sends, so never quote it as the owner's words (`tests/test_ui_repair_owner_intent.py`).

**Switching a skill on in a task with a chosen skill or `allow_enable=false` needs the owner's request:** the source that the call names, else the owner's message that started the task, else the recorded press of that button. A client's flag `allow_enable` never replaces it. If the owner has since switched the chosen skill off, only a newer request counts (`tests/test_skill_lifecycle_actions.py`).

**Check the revision before every write and command.** If somebody else has changed the payload, the host refuses the call (`SKILL_REPAIR_STALE`), and only a new repair may go on. Nothing is rolled back (`ouroboros/skill_repair_admission.py`).

**Let one resolver find the folder:** `resolve_skill_payload_base` in `ouroboros/skill_payload_binding.py`. If the task has a chosen skill, a call that names another folder is refused (`tests/test_skill_payload_binding.py`). A bundled skill (`native`) can only be read and reviewed under `root="skill_payload"`; its source is edited in the body.

**Keep the gates of a skill apart.** Review, grants, package readiness, the switch and a run are separate facts, and none proves another (ARCHITECTURE §10 invariant 8). Whatever admits exactly these files, such as a review or the owner's Skip, also admits the packages they declare (`ouroboros/skill_dependencies.py`).

**Send every action through one function,** `run_skill_action` in `ouroboros/skill_lifecycle_actions.py`, when a person or a tool grants access, switches a skill, skips its review, deletes it or connects its MCP server. The form for a secret has its own, `grant_from_secret_form`. The owner's own press or command needs no proof. When a task asks for something only the owner may decide, its call names the exact skill, revision and items, and points to the owner's words. The host checks that this source is real and the owner's, Safety checks the call, and the mind judges whether the words mean it. A repair by itself grants no access, skips no review and deletes nothing.

**Test what was installed.** After every review and correction run the installed thing itself, and look at a screenshot of a widget.

**Raise a version, or old installations never see the change.** A change to a bundled skill's files raises the version in its manifest (`tests/test_builtin_skill_source.py`). A change to what startup does with the bundled skills raises `RECEIPT_SCHEMA_VERSION` in `ouroboros/skill_builtin.py` (`tests/test_builtin_skill_platforms.py`).

### Extension dispatch and isolated dependencies

**Run risky extensions outside the server.** An extension, a skill with `type: extension`, adds tools, routes and widgets through `plugin.py`. If it declares something that the host installs by itself, such as packages or a download, or holds a native library, neither `server.py` nor a worker imports that file. `ouroboros/extension_process_runner.py` runs it in short-lived child processes. Only other extensions are loaded in the process itself (`ouroboros/extension_loader.py`). The child contains a crash but admits nothing: outside Cyber Pro the review refuses any file of machine code (`ouroboros/skill_review_packs.py`).

A failing child is an ordinary error, never a reason to import its code into the process (`tests/test_extension_process_runner.py`).

**Only a worker reuses a registration,** never a failed one, and only while all its inputs are the same: the code, the grants, the settings and the environment. The server registers anew at every load (ARCHITECTURE §13, `tests/test_extension_boot_cache.py`).

### Declared skill resources and builds

**One installer runs what a manifest declares,** `ouroboros/marketplace/isolated_deps.py`. A build step or check is a list of arguments, never a shell line. Downloads, steps, checks and opted-in builds run only while the review gate admits exactly the files that declare them, and the installer asks again before each, because files can change during a download.

**Only a declared check proves that the result works,** not the exit code of a package manager. **Nothing is built unasked.** Python packages come as wheels only and npm runs no install scripts, unless an entry opts in and declares a check (ARCHITECTURE §13, `tests/test_skill_install_resources.py`).

### Task contract resource policy

**Some files may be run but not opened.** A task's contract can list them in `resource_policy.protected_artifacts`. A file with the default `role`, `black_box_reference`, may be executed, but not read, copied, hashed, inspected, traced, debugged, changed or deleted. A record can carry a list of its own instead, `allow` or `deny`; with another role and no list it forbids nothing. A tool that writes files asks `write_block_reason` (`ouroboros/tools/core_secret_paths.py`) for every target before the first write. No central gate checks opening or sending files, so a tool that does either must ask `block_reason_for_path` in `ouroboros/protected_artifacts.py` itself; the `send_*` tools do not yet. In Cyber Pro shell commands and declared outputs are exempt; the file tools still refuse (`tests/test_protected_artifacts_policy.py`).

**Acceptance claims are advice.** `acceptance_claims` say what the task should achieve. Never turn them into a gate, and let no host code grade them. A helper receives only the claims its parent passes on (ARCHITECTURE §6.7 "Result review"; `tests/test_acceptance_claims_wiring.py`).

### Presence in outside chats

Presence is Ouroboros's work in outside chats. A skill, the connector, only connects a place, such as a Slack workspace or a Telegram group, and states facts about it (ARCHITECTURE §12).

**A place belongs to the owner.** What the owner chooses for it stays with the host (`ouroboros/places.py`), never in the skill's folder, so an update does not change it. The host learns who somebody is and what wakes Ouroboros from typed facts, never from a message's text.

**Work in a place has the authority of background consciousness:** the same autonomy level, allowance and Safety setting. Only an independent task it starts on the owner's cited words, choice or answer is the owner's work. One guard, `dispatch_refusal` in `ouroboros/place_guard.py`, judges each call of an extension or an MCP server by the effect the tool declares. It refuses a write into a Silent or Paused place, and at the level Advises it lets only declared reads through. So declare every new tool's effect and target, and add no second check beside it. A tool without an effect counts as a writer, and a writer whose target cannot be told is refused while a place of its connector, the owner's own bot aside, is Silent or Paused. The guard does not judge built-in tools; at Advises `OBSERVE_WORLD_MUTATION_TOOLS` holds back those that change something. An automatic answer passes the same conditions and Safety in `place_reply`.

**The host admits each event.** A connector's token reaches only that connector's places, and the provider, account, conversation and thread of an event must match the place (`ouroboros/presence_admission.py`).

**Build no scheduler, memory or outbox for a single connector** in the core, and no agent that lives on across rooms, because one mind works in all places (BIBLE P1).

**New work keeps the link to its place.** Every way to start independent work for the place must hand on `presence_root_carrier`, which says which conversation the work answers; a helper gets only the connection. `start_task(destination="owner", owner_quote=...)` begins private work for the owner. It is refused unless `owner_quote` names the owner's answer to a private question that this work, or the one it continues, asked for this place. A delegated task cannot use it, and the private work has neither the place's authority nor its voice.

**A place may write to any work but cancels only its own.** A note reaches any listed work of the owner, signed with where it comes from (`ouroboros/note_signature.py`), and is context there, never an order. Cancelling is narrower, or somebody in that chat could stop the owner's other work: `cancel_task` reaches only the tree of tasks the turn has started and independent tasks that began in its own connection or with the owner's answer to its question. A helper, or a turn at Advises, reaches only the first. A turn may list, read and delete only follow-ups linked to its connection, while `get_task_result` opens any task. Old work that still carries a ceiling, a frozen limit of its rights, may do less than this section says and hands the ceiling on whole.

The tests are `tests/test_place*.py`, `tests/test_note_signature.py` and `tests/test_presence_*.py`.

### Devtools isolation

`devtools/` holds operator tools, the benchmarks among them. The runtime, `server.py`, the web client and the build scripts never import them, and `pyproject.toml` packs the runtime without them. A tool writes its output outside `repo/` and the live `data/`, unless its job is to regenerate a tracked file. `tests/test_devtools_benchmarks.py` checks the imports in `ouroboros/` and `server.py`, and where benchmarks write (`devtools/benchmarks/common/run_roots.py`).

### Live E2E stand (`devtools/e2e_live/`)

The stand gives real isolated servers work an owner would ask for. With a provider key it spends real money, so it runs only on demand, in CI only on a dispatch with `e2e_live=true`, and never from the ordinary tests or an evolution cycle. With `--stub` it is free but tests only the path. Four things hold (`devtools/e2e_live/README.md`, `tests/test_e2e_live_*`):

- A pass rests on saved records and what a real client saw, never on the model's words or an HTTP 200 alone.
- Every server runs a clean copy of one commit, never with the owner's live settings.
- A sum spent that cannot be read is unknown, never zero (`devtools/e2e_live/budget.py`).
- A scenario that changes the body must also prove that its server restarted on the changed code.

### Light mode and external deliverables

**Light forbids changes to Ouroboros itself, not work for the owner.** In this mode the tools refuse to change the installation's data folder and, except for the task that resolves an official update, the body (`LIGHT_MODE_BLOCKED`). The owner's files, those opened from chat included, skills except the bundled ones, and memory are written as usual, each by its own tools. A change to a gate must keep both, the refusal and this ordinary work (CHECKLISTS item 15 `light_external_artifacts`).

**The gate judges a call and does not confine a running program.** A script can still write into the checkout; the host at most reports this (`LIGHT_MODE_REPO_CHANGED`) and never undoes it. For a change of Ouroboros itself read the mode with `task_runtime_mode` (`ouroboros/consciousness_authority.py`), not with `get_runtime_mode` (`ouroboros/config.py`), because a turn of background consciousness is held to Light unless its level is the highest, Changes itself. The refusals are in `registry_core.py`, `registry_guards.py` and `registry_guard_process.py` in `ouroboros/tools/`, and in `ouroboros/body_candidate.py`.

In every mode a task may read the installation's data by an absolute path, within its own limits (`ouroboros/tool_access_reads.py`, `tests/test_canonical_runtime_reads.py`).

**A result is captured, not only written.** A result in `user_files` can be overwritten, so it is also copied into `artifact_store` and registered there. `write_file`, `edit_text`, `edit_batch` and `apply_patch` do this, and the host does it for the paths a command declares in `outputs`. If the capture fails, the tool says so; the file itself may still be there. A new tool that makes files for a person must do it too. Never pass a result through the uploads folder, a skill folder or the owner's state.

**What a person's file held is kept before the first change.** These four tools save it with `previous_versions.keep`, unless this work wrote it itself or its Git project has it committed. The host does the same for a declared output file, not a folder, that already stands outside the command's Git checkout. If the copy cannot be made, the tools write nothing and answer `PREVIOUS_VERSION_ERROR`. In Cyber Pro they write all the same, and a command always runs; then the result says that nothing was kept. What a command changes without declaring it is not kept, and of what a service changes nothing is (ARCHITECTURE §6.14 "Files: what a read returns").

**A result can be a whole dataset.** So copy and hash task files with `ouroboros/artifact_storage.py`, and never hold one whole in memory. In the gateway use `run_sync_to_completion` (`ouroboros/gateway/_helpers.py`), which finishes even when the client has gone. Name captured folders and the copies behind `send_file` after their content, so that a link sent earlier never shows a later version. Of a file captured again only the last five earlier versions are kept.

**Scratch is not output.** `scratch=[...]` names throwaway files, `outputs=[...]` results. An unchanged scratch file stays out of the task's patch (`ouroboros/artifacts.py`), but not out of `commit_reviewed`, so delete it before you commit.

The `outputs` of a service (`ouroboros/tools/services.py`) are captured once its stop is confirmed, and one kept alive beyond its task still owes them (`ouroboros/tools/kept_service_outputs.py`). Panic, a shutdown and an update capture nothing.

The tests are `tests/test_docker_declared_outputs.py`, `tests/test_v674_light_mode_cwd.py`, `tests/test_tool_api_v2_public_surface.py` and `tests/test_deliverables_layout.py`.

### Own-body candidates and adoption

A body candidate is the private copy in which a task changes the body. Adoption is the restart that switches the serving checkout, the one the server runs from, to one commit of that copy, a reviewed one unless the mode is Cyber Pro (ARCHITECTURE §6.4 "Own-body candidates", §2 "Body switch at entry").

**One folder is the body.** Code that works on the body takes its folder from `ctx.repo_dir` or `system_repo_dir_for`, which both name the candidate if the task has one. Only what describes or protects the running code reads `serving_repo_dir_for` (`ouroboros/body_candidate.py`): the rules reviewers judge by, the restart, the rollback and the guards of the serving checkout. Never treat a candidate as an external workspace (`workspace_mode`): protected paths and body review apply to it as before (chapter 08).

**The copy exists before the first write,** with the few exceptions that `authoring_seam` names. A new tool that writes to the body joins `_ROOT_ARG_REPO_WRITE_TOOLS` (`tool_resolution.py`) or `BODY_WORKTREE_TOOLS` (`git_pr.py`). Work that begins with a command calls `prepare_self_change` first, because nobody guesses whether a command writes. A candidate passes to another task only by Continue or an explicit `resume=`, once its task has ended and no process recorded for it or its helpers may still run. What cannot be read counts as running.

**A process in the copy never runs on the live settings and data.** Ask `process_environment` in every new way to start a process: it gives a home, a data folder and settings of its own without the keys it knows, or refuses the process (`CANDIDATE_ENVIRONMENT_UNAVAILABLE`); a key that the tool call passes comes on top.

**A candidate is removed only after its unique work is saved,** however old it is. `unique_work` finds what exists nowhere else and `_preserve` saves it in a private commit, so teach a new kind of work to both at once. If the save is incomplete, the folder stays. Files that Git ignores are only listed, not saved.

**A stopping server only arms the switch** (`arm` in `ouroboros/body_adoption.py`) and never writes to the serving checkout itself. Add no wait, no process check and nothing to Panic, because a hanging stop must not hold the owner.

**What counts as adopted.** The next server records `adopted` only once it is ready and has checked, before any other import, that the checkout stood at this commit. After a crash the host begins no adoption, but finishes an armed one (`tests/test_body_restart_boundaries.py`).

**Code that runs before the body.** The hook at the top of `ouroboros/__init__.py`, all of `ouroboros/body_switch.py` and the Panic reader in `ouroboros/installation_stop.py` import only the standard library, because they run while the checkout may be half switched. The switch that runs is a copy saved by the version before, so a change to the hook or the saved handoff must work with older copies.

**Add no general reset after a switch,** because the files may hold later work.

**Pushes and versions.** The host never pushes a candidate's commit before its adoption. An automatic push sends the branch and at most the tag this operation created, and nothing after an adoption without a full test run. An ordinary commit on the serving checkout must be a release (`neutral_allowed` in `ouroboros/commit_admission.py`, CHECKLISTS item 12 `version_bump`).

The other tests are `tests/test_body_*.py` and `tests/test_windows_restart_native.py`.

### Runtime cleanup and retention

**One setting says how long disposable data stays,** `OUROBOROS_GC_RETENTION_DAYS` (PERSISTENCE "GC retention"). A cleanup takes its term from `get_gc_retention_days()` unless a subsystem has its own, and its date from `age_cutoff` (`ouroboros/retention.py`, whole days only), never by hand. In the call 0, a negative or an unreadable value means no waiting; only the setting is clamped. A new `OUROBOROS_<SUBSYSTEM>_RETENTION_DAYS` goes into `SETTINGS_DEFAULTS` and is clamped with `clamp_retention_days`.

**Where a cleanup runs.** Work that grows with history is a step of the maintenance child, a process of its own (`ouroboros/maintenance_retirement.py`, `tests/test_maintenance_child.py`), or it would slow down every request. Only what needs the live queue or the running engine, Claudexor, or must run before any task starts, stays in `ouroboros/server_maintenance.py`.

**A cleanup says what it kept,** or a pass that never removes anything looks healthy. Each server pass in `PASS_JOBS` (`ouroboros/storage_removers.py`) records what it released and kept, with the reason, when that has changed (`ouroboros/maintenance_jobs.py`). An item that cannot be read or whose lock is busy is kept. A new server pass also joins `SERVER_RETIRERS` in `tests/test_persistence_lifetimes.py` and gets a test that sees it release one item and keep another (`tests/test_retirer_holds.py`).

**What never expires.** Projects that a helper built from scratch (`OUROBOROS_SUBAGENT_PROJECTS_ROOT`) are results, and the saved model calls in `observability/` are evidence, so age removes neither.

**Review continuations,** from which a later task resumes a blocked review, are deleted only by a commit that lands for their task. Age archives them, once the task has ended, no duty in them waits for a commit and they were last saved `RETIRE_SETTLED_CONTINUATION_AFTER_DAYS` ago. Two gaps are open: a record with an unreadable date counts as old, and an unreadable review state hides a duty (`ouroboros/task_continuation.py`, `tests/test_context_drive_state.py`).

### Android platform development

The phone host in `android/` runs the ordinary core on a rooted phone and follows the body's rules. See ARCHITECTURE §1 "Android host (experimental)", `docs/ANDROID_INSTALL.md` and `docs/ANDROID_RECOVERY.md`.

**Claim only what was seen on a phone.** Call the host experimental, for ARM64 phones rooted with Magisk and tested on the Pixel 10a only. Never make that phone a condition (`android/install.py`).

**Every installation signs its app with its own key,** made at the first installation, and Android refuses an update signed with another. So restore a lost key from the backup and never let code make a new one for an installed app; `android/bootstrap/update-host` stops without the old one. The APK of a release carries the publisher's signature and cannot update an installed app.

**A release carries** tracked source, the Git bundle and the reference APK, never a private key, credentials, memory or a phone's files (`scripts/build_android_release.py`). The installer checks the download against GitHub's attestation or a digest the owner gives before it uses it. Never fill a release's component lists (SBOMs) from one phone's `installation.json`, or the reverse.

**One recipe for the phone's dependencies.** Change them in `android/provision/` (Node in `ouroboros/claudexor_runtime_pin.json`), not in the installer alone, because `ensure_platform` (`android/provision/runtime.py`) applies the recipe to installed phones too.

**A native change is adopted when a phone runs it.** Before each start of the core `update-host` builds and installs a changed app, reads the installed file back and only then writes the receipt `data/state/android_host.json`. If a step fails, the core still starts, but an official update is rolled back (chapter 07) and an adoption stays unconfirmed. So before you claim an adoption, take a real phone through the whole path. Try the bad cases too: a failed build, an older seed with newer source, a personal change merged with an official one, a change to the entry scripts alone, a return to older source, which needs a higher `versionCode`, a lost bridge, and an automatic start after Panic, which must stay stopped. Report an unfinished check as unfinished (`update-host --check`, `external_host_restart_smoke` in `supervisor/update_merge.py`).

**No access rules of its own.** A delegated run, the session of an outside agent, uses the shared ones (chapter 06.1, "Live subagents"). If a phone cannot create Codex's sandbox, report the run as failed, never as a success or a silent retry.

**Tests on the phone** can use up its memory: measure what is free first, and never provoke a kernel panic on purpose.

**What the automatic checks prove.** `pytest tests/`, the commit gate and a CI run with `scope=tests` leave `android/tests` out, so after a change in `android/` run `python scripts/run_tests.py android/tests tests/test_android_release.py` yourself. They prove nothing about a real phone. Only the job `android-build`, run for tags alone, reads the publisher's signing secrets (`ANDROID_KEYSTORE_*`, `ANDROID_KEY_ALIAS`), so no other green job is a signed release.
