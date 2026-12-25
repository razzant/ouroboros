# 2. Startup / Onboarding Flow

I read my boot path before I change launch, onboarding or first settings, because a mistake there can leave me unable to start. It runs from the launcher, or straight from `server.py`, to a page that answers, a supervisor and workers. Setup, the checkout of my code, the rescue of unsaved edits and an update that is still open are told here too. After a Panic only my human may start me ([DEPLOYMENT](../DEPLOYMENT.md#containers)).

**Words of this chapter** (others: §10, "Words used here"):

- The **launcher** is the desktop app around the server, the **server** the process `server.py`, and the **supervisor** a thread in it.
- **Main** is the chat with my human, the window that shows it, and the role of the model I think with; the other roles are Light, Vision, Fallbacks, Consciousness and Safety (§7).
- **Setup** is the wizard of a first start, **Finish** its last step, the button Start Ouroboros.
- The server puts **copies** of the settings into its own environment (§7.1). What reads settings at boot, in Setup (`skill_environ`) or in Colab skips them, because a copy would pass for a choice.
- The **seed** is the copy of a release that a packaged app carries.
- An **update** is Smart, which joins the official version with my own commits, or Replace, which puts it in their place. A Smart update with conflicts is **assisted**: a task of mine, the **resolver**, solves them. **Restore** goes back to an earlier version (§8).
- **Reset** empties the profile of an installation (PERSISTENCE §2), but to reset the tree is to put the files of my checkout back to a commit.
- The task store is **published** when it is whole and every part of the server may use it.
- In **Evolution** I change my own code in repeated cycles (§6.13). The **adoption** of a body candidate puts it in place of the running code.

**A start belongs to my human** unless it says otherwise: `--launch-intent automatic` for the launcher, `OUROBOROS_LAUNCH_INTENT=automatic` for a server without one; a launcher ignores the variable. Whatever starts me at sign-in or as a service has to say that it is automatic, or it counts as my human and may wake me after a Panic.

A Panic leaves a record in `state/panic_stop.flag`. While it stands or cannot be read, an automatic start ends at once with code 0 and leaves it in place (`launcher_bootstrap.automatic_launch_allowed`). A start by my human goes on, holds the work that Panic stopped until they decide, and empties the record (§9 "Panic path").

### Boot order

1. **The launcher** takes the lock that allows one running copy (`ouroboros.pid`), checks who asked for the start and listens for a second launch, on Windows with its icon already shown. It prepares Git, the Python environment and my checkout, may hand over to newer code of itself (**Packaged seed and managed checkout**) and starts **the server**, which answers first and does everything else in the background.
2. **The supervisor** starts once a model provider is configured (`has_startup_ready_provider`), after the chat has opened. It brings the checkout into order, which as a rule resets the tree (**Rescue and dependency sync**), reads the saved queue, starts the workers, takes up delegated work and reviews, reports on interrupted tasks, resumes what may be resumed, and starts Consciousness.

**Before the launcher installs anything** it chooses between a window and, on Linux without a usable one, the browser. If Windows cannot load the library that draws the window, the start ends with a system message that names the log and advises a fresh download.

**Git.** `git_selection.py` names in `OUROBOROS_GIT` a Git that runs, the system's before the bundled one. It uses only the standard library, because after a handover the Python of an older app has to load it. The launcher searches the server's `PATH` (`launcher.check_git`), which begins with the usual tool folders, so that an app opened from Finder finds Homebrew's Git; the packaged command line (`packaged_cli`) searches its own `PATH` before these folders.

Without a Git, a page tells my human how to install one and installs nothing. A Git that hangs for ten seconds counts as broken. If the whole search runs out of time before one has answered (`GitUnverified`), the page advises to try again instead of calling Git missing, and the details go to the terminal.

**Commands the launcher runs before the server is there** end with the launcher: on its exit, on Quit and on Panic. On Windows a Job holds them, a group the system ends as a whole. Elsewhere a launcher run from source gives each a pipe that ends it when the launcher dies; the packaged app only finds them by process group and token, so a command can outlive a launcher killed outright.

**The first server.** `launcher_readiness.py` waits until its child answers `/api/health` with 200, without a limit while the child lives, because stores may have to be imported first (§1). If the child ends before that, the launcher shows the page Startup Failed or, without a window, prints the same text to stderr. It starts another server only after exit code 42, a request for a restart; after a Panic it ends too.

The page names the log files, `launcher.log` and the server's `agent_stdout.log`, the exit code or signal if the server ended by itself, and the last output of this start, secrets masked, if it could be captured and masked. It can open the log folder and copy the details; once the cause is repaired, reopening the app tries again.

**When a later server fails.** Once a server of this launcher has served, any later one that ends unasked is started again. At the fifth such end or failed start within 120 seconds the launcher stops restarting (`MAX_CRASH_RESTARTS`, `CRASH_WINDOW_SEC`), and the page of a stopped server appears (§9 "Closing the desktop app"); without a window it ends with code 1. A restart that I asked for with exit code 42, or that applies my human's choices from Setup, does not count. Before each new server the launcher waits until the previous one is surely gone, trying again every three seconds, then checks whether a Panic stands.

**When Setup is due,** the launcher opens `/onboarding`. Neither start nor opening writes `settings.json`, because its absence marks a new installation. An older server without this page answers 404, and `/` is tried; after two 404s a plain notice appears, and dismissing it ends the start. Before there is a supervisor the server already answers `/api/*`, except what needs one (503), so my human can sign in to a subscription here. The access mode is the one choice of Setup that a running server cannot take over: after Setup in its window the launcher starts a new server, while a browser tells my human to restart.

Setup can also be finished in a browser, which the desktop does not notice, and a restart may move the server to another port. So the launcher keeps asking for the serving address, passing over failed starts, until it has one, has given up on the server, or my human closes the app. Main opens at that address and allows native actions only for it; after giving up, it shows the page of a stopped server.

**A dead renderer on Linux (`desktop_renderer.py`).** WebKitGTK draws the page in its own process, the renderer, which can die while the server lives. Native controls then replace Main, Setup or a notice shown during the start (Git Required, the one after two 404s, Startup Failed), and WebKit is not started again; a crash of the launcher itself is not covered. For Main, and for Setup while its server answers, they offer the server's current address for a browser. The launcher proves that the server is its own child before it offers the address, and again, off the window's thread, before it opens a browser, because a server about to end gives up its port first. An older server keeps no record of its addresses; for it a freshly written port file counts as proof.

The launcher opens the browser by itself only once, for the address it saw when the renderer died; after that my human opens it. The three notices offer no address: no page of mine could open there. The notice that another copy is running is not watched: if its renderer dies, it stays empty.

### The server comes up

Before the server answers a page it does only what an answer needs (`server.py`, the lifespan). Run as a program, it first raises its limit of open files, except on Windows, because I follow every delegated run over its own connection (`server_process.raise_open_file_limit`). It claims the data folder against any second server, applies the saved settings, the choice of page and the access mode, starts the WebSocket's heartbeat and has the stores opened (`store_switch.start`). After an interrupted Reset there are no stores and no supervisor, only the heartbeat and the controls that finish it: the boot says `failed`, asks my human to confirm Reset all data again in Settings, and tries again only the stops still owed from the last run. A settings file that is there and cannot be read holds the boot in the same way (`server_boot.hold_boot`; `server_runtime.start_settings` is the one read a start goes by). Nobody has chosen the defaults, so no store, no extension and no work begins, whatever the environment gives; the boot says `failed` with the reason, Setup does not open over the file, and only a restart begins again.

Everything else follows in the background (`server_liveness.py`, `server_boot.py`). The stores, the chat and the supervisor open on their own threads. Beside them a row of steps runs: the stops still owed from the last run (§9), the Node this version pins, skills, Projects, background services, the addresses for companions and linked installations, extensions and MCP. A shutdown or a Panic ends the row between two steps. A failed extension is recorded and the start goes on; a task store that cannot be opened or a supervisor that cannot start makes the boot `failed`. `server_boot.mcp_startup` makes the server process the one that lists MCP servers and drops those that are gone, off the main thread; a settings save or a worker's event repeats this (§6.5).

**`/api/health`** answers 200 from memory, which proves only that the process lives. Beside the versions it carries the same `boot` object as `/api/state` (`gateway/health_contracts.py`):

- `phase`: `starting`, `serving`, then `ready` or `failed`;
- `dialogue_ready`: a message can be saved;
- `tasks_ready`: the queue is recovered, though perhaps no worker is free;
- the steps of the start with their times and the background jobs. Of the times `logs/supervisor.jsonl` keeps only the import of the stores and the server's age when it became ready.

**The chat opens before tasks:** with a provider configured, when the task store is published (`store_switch.when_ready`), before the repairs and before the pool takes tasks. Until then an ordinary message or command is refused with `initialization_notice` and not saved; Panic and Restart work, and the history is read separately (§3.1). The money index may still be incomplete then ([USAGE_STORE](../USAGE_STORE.md#6-one-time-import)): the cost check at the start reads what is there, within the time a page may take, and leaves its baseline unknown when the store is busy.

**Workers wait for four things:** a published task store, the saved queue applied (below), the end of the step that loads the extensions (`_extensions_ready`), and a model reachable in principle. An extension registering after the supervisor's first tick, such as Telegram, would miss an overdue reminder sent by it. `server_runtime.has_startup_ready_provider` judges the model from the settings alone: a known connection that is filled in, a subscription for Main, or local routing for Main, Light or a fallback. It tries no network, key, entitlement, model or process, so a wrong key shows only at the first call. `LOCAL_MODEL_SOURCE` alone is not enough, and `USE_LOCAL_HEAVY` is read only to migrate old settings.

Without a provider there is no supervisor. The chat stays closed, and `POST /api/tasks`, which looks for the pool itself, refuses, though the queue is recovered and `tasks_ready` turns true. When my human saves a provider, the supervisor starts in the same process, unless the boot has failed; then only a restart begins again. Meanwhile ordinary maintenance imports old chats that still wait (a new installation has none), checks the Project registry again and repeats what met a busy store.

**The saved queue** may hold paused work, so it is read until that succeeds, and applied once. What the start waits for stands in the running step of `/api/health`, and in Main when only my human can end the wait (CLIENT_CONTRACT §5). A shutdown ends it too (PERSISTENCE §2).

**Colab** waits until the chat is open or the boot is ready. `ouroboros run --start` from source waits for `tasks_ready`, but only for a server it has started itself, and shows the steps that need my human; for an older server without this sign an open chat or a ready boot is enough. Both stop waiting when the boot fails or the server exits, and without a provider they go on and say so.

### Stores and older files at boot

**Opening the stores** (`store_switch.py`). `store_switch.start` first takes up a rollback or a return to an older version that was interrupted during the handover of the stores, and restarts once it is carried out (§9). Otherwise it prepares the task store (`startup_migrations.prepare_startup_state`). If this is published and clean, one read transaction without history is enough; of the helpers' stores, which lie in data folders of their own, only the headers are read, and only where a check is due ([USAGE_STORE](../USAGE_STORE.md) §1). An empty derived column (`store_import._flags_need_derivation`; the tasks concerned are read), a missing or old schema, or a folder mounted differently than before takes more work.

`job:current_store_import` imports the helpers' stores in the background; a first write into one imports it too, a read never does. A store that is missing although a record says it was complete is reported as `StoreLost`, not begun empty, because empty lists would hide the loss and new work in it would make the recovery harder; reading never creates a store. A new store is written whole under another name, with its schema, header and first rows, and only then gets its name (`store_import._build_and_publish`). The commit of the code that opens a store (`body_sha`) is noted but does not decide how the store writes its journal: `store.connect` chooses that for a new store and keeps it for an existing one, and every connection writes with `synchronous=FULL`.

**Until the store is published,** writes and the reads that need it are refused with 503 `migrating`; the interface repeats such a read after 700 milliseconds, but not a write. Readiness and the recovery of the queue wait for it too. `POST /api/tasks` answers that the supervisor is still starting. If the import of this store fails, writes stay refused until the next start, and tasks can be read only if the store had been published before.

Once my human's chat is known, `startup_notice` reports a version change that was refused, failed or did not take place, each outcome once (`switch_progress.json`); a crash between the message and the note that it was sent can repeat it. A finished update has a message of its own.

**The audit of old model request records** never runs by itself at the start; started by my human, it ends like a maintenance child (`finish_maintenance_job`).

**Is this installation new?** When both copies of `state/state.json` are missing, the host writes a fresh state only if there is surely neither the mark of a finished first start nor a trace of earlier use (`state_initialization.supervisor_evidence`): a saved queue, an Evolution campaign, task bindings to Projects, task results, rows in `state/dialog.sqlite`, or a chat file with content if the installation never moved to that store. Looking creates no store and starts no import.

**When my human went back to an older version** and returned, new facts may lie in files that this one no longer reads. So the opening of the stores compares the commit that ran last (`state/state.json.current_sha`) with the one that last used the store (`meta.last_store_body.sha`). If they differ, or one is missing or unreadable, maintenance imports such files once for this change (`legacy_reconcile`, `store_import.run_legacy_reconcile`, [PERSISTENCE](../PERSISTENCE.md)). The supervisor waits for the opening (`_run_supervisor`, `require_published`) before it overwrites `current_sha`, or the comparison would find no difference.

Every start also looks for the chat of questions that an older version asked my human without noting where. A history with skipped rows never decides it, and a question counts as missing only from a complete history, its older, compacted part included. Once the record of a task's questions can be read again, each question without a chat is marked for itself and no longer holds up the whole task. If the history could not be read, maintenance tries once more, then notes that the task store has to be built anew (`python -m ouroboros.startup_migrations`).

### An update that is still open at boot

After an update the new code has to prove itself before it stays (DEVELOPMENT §7). The **finalizer** sees to this in the background (`server_boot.py`, `gateway/update_progress.py`). It shares one stop signal with the wait for the saved queue, and both belong to one start of the web application. A second start in the same process inherits neither the finalizer nor the proof that a resolver may run.

**A merge with conflicts** goes to the resolver once a provider is configured, the queue is recovered and the loop that assigns tasks is alive. The host waits for this outside the update lock and the handover of the history. The Updates page names the wait; without a provider it points to Settings, where naming one starts the loop. Once tasks can be assigned, a ready worker of the kind that serves Projects is still needed; if there is none within 300 seconds (`WORKER_READY_CEILING_SEC`), the wait ends, and the saved merge stays as it is for the next start.

The finalizer counts an attempt only if this is still the same update and my human has neither stopped nor paused it. An update is rolled back at the second start in which its code does not get ready, a merge with conflicts at the fourth start that finds it unfinished.

My human's Stop, or withdrawing the update, ends the wait. If they stopped the resolver before the host could queue it again after a restart, the update is rolled back, no new task is made, and the resolver's edits stay in the rescue. The ordinary check of the new code and a rollback need neither a resolver nor a model, so an installation without access can still go back. An unreadable record of the update is read once more under the lock; only one proved to be damaged may be set aside.

If the finalizer is still waiting or ended without an answer, the server reports `boot_deferred`: no verdict on the update and no attempt spent. Colab, too, decides later (§8). A refusal that the finalizer did return shows in Updates instead. A boot that is shutting down reports nothing.

Before a rollback restarts the server, the finalizer gives loaded connectors up to five seconds in all to save the existing notice locally (§13). It never waits for the network and stops waiting on Stop or Panic. Telegram sends the saved notice on the next start, since the restart could cut off a send made now.

### Onboarding wizard and completion

Setup is the page `/onboarding`, whether it lies over the interface or is opened in a browser; reading it writes nothing (routes: §4). Which page opens, where an interrupted Reset leads, and how a page made by somebody else saves, hands over and is refused: CLIENT_CONTRACT §2 and §4. The wizard takes its first language from `i18n.js bootLanguage`; one picked in Summary is applied only after Finish has saved, because an earlier write would create `settings.json` and the installation would no longer count as new. The first choices for Consciousness and Skills travel with Finish, never as a `/bg` command. The launcher's dialogs, its text on Linux without a window and the Colab notebook are in English. So is the wizard at a first setup, because it is translated from the dictionary the installation already has.

**Finish sends the ticked skills** with the sources the page had shown. If a source has changed, nothing is saved; the wizard returns to Skills and keeps the rest of the draft. While a hub of skills has not been read and no tick was changed, it sends neither ticks nor sources, and the default list is taken.

After a Reset the skills are chosen anew: by Finish in an open page, or by the start itself, which takes the default skills when a provider is ready and Setup is skipped. Both write under the settings lock, and the first to save wins: a later Finish with a choice is refused, and a page loaded again offers none. If completed settings survived the Reset, the installation goes on with the choice saved for this Reset; without one it counts as an upgrade (PERSISTENCE).

The context mode is not part of Setup (DESIGN). Accounts uses the connection editor of Settings. With the Test of a named key, at the preview and at Finish, Setup sends the revision of the list of connections it has read; if the list has changed since, the form must be loaded again before it can test a replacement key or clear one (CLIENT_CONTRACT §4). The server checks its rows with `settings_setup_contract.validate_setup_choices`, `gateway/secret_rows.py` masks the keys (CLIENT_CONTRACT §4), and `compatible_endpoint` finds key and address of the built-in OpenAI-compatible connection for a draft, for Test and for the model search. When the login cards or the engine's state (`onboarding_agents_step.js`) show a subscription, `subscriptionsConnected` tells the server to look up what it offers.

`initialState.automaticModels` lists the roles that neither the saved file nor the environment sets. Of these, Main, Light, Vision and Fallbacks take the defaults of the connected keys (§7), unless a subscription that can serve models is connected: then the preview and the chosen Main decide. With subscriptions alone an untouched Main, Light and Fallbacks stay blank until the preview proposes the subscription's models, for Main its default one, because the shipped defaults need a key. With Main on the local model an automatic Vision stays blank and a chosen one is kept.

**The preview** (`POST /api/onboarding/subagents/preview`) proposes models, helpers and reviewers for the draft in the form and saves nothing. The server fills the roles the page names (`propose_models`), or without that list any the catalog proposes, then builds the list of helpers and reviewers and the note of which costs the spending limits cannot count. Roles that an earlier preview filled are asked for again only when the server will look at the connected subscriptions and Main is blank or came from a preview. If the wizard will keep other models or processing tiers than the answer was built for, the page asks once more with them before it uses the answer. A model edited while a preview runs leads to one new request after it, if the step is still visible and nothing newer has replaced it. An engine that did not answer stays shown as such.

**Apply maximum**, the button beside Max output tokens, works at once for a role on a subscription or on another computer's engine. For an API connection the saved address, region or plan must be the one in the form, for the local model the saved file and port: a check of the running model confirms them while it is ready, the settings while it is off or has failed.

**Finish.** `POST /api/onboarding/complete` (`gateway/onboarding.py`) saves in one write (§7.1) the checked form, the access mode for the next start, the preset and the fact that Setup is complete. Values that are in force now but were not saved may belong to this launch alone, so it does not save them. The built-in keys are the exception: what the form shows of them is stored even when it came from the launch (CLIENT_CONTRACT §4). If the settings file or the connections, checked again under the lock, are no longer those it decided on, it refuses and writes nothing (`onboarding_state_changed`). What follows the write works with the settings as installed, not with the draft, because inherited rows and roles can differ. A new settings file gets Safety's defaults (§7).

**A first meeting** is owed when Finish has created the first state of an installation: I write to my human first, in Main, in a turn admitted at most once, across restarts too (`supervisor/first_meeting.py`, CLIENT_CONTRACT §4). `context_first_hour.py` adds `prompts/FIRST_MEETING.md` to my request while the state records that Finish began this installation and I am known not to have written to my human yet.

**When Finish fails** after the write, the answer says that the settings are saved and names the step. After a timeout my human can press Check status, and the page asks `onboarding_host.py::api_onboarding_attempt` what became of that attempt.

### Install-time agent presets

From what my human has connected, a **preset** (`subscription_install_presets.py`) proposes my models and my list of helpers (`OUROBOROS_SUBAGENTS`): the outside agents and models I may start work on, reviewers among them. Finish applies it (`preset_eligible`) only where the settings before it named no ready provider, Setup was never completed, no preset was ever made and there is no `settings.json`, so it never replaces helpers that somebody has chosen.

Saving looks at accounts and models only when the page has said that a subscription is connected (`subscriptionsConnected`, `gateway/onboarding.py`). An account counts if it is a subscription, not an API key, and is switched on and verified, whatever its quota, because a spent window comes back and the choice is made once. A Codex model counts when its account counts, or when it is listed without one.

Each connected coding agent (harness) gives one helper, not tied to an account. The agent has a list of preferred models for this helper and, where it can review, another for its reviewers; the first model that the live catalog has is taken. If the catalog has none, the preset is refused and Finish saves nothing. When a later model of a list was taken, the preview says so, and so does the receipt of the operation that chose it. Nothing is exchanged while a helper runs. New reviewers carry `review_eligible`, and a generated list without a reviewer gets the factory's API reviewers, if Main can be reached (§7).

For Light the preset takes Luna, OpenAI's light model, from the source of the proposed Main, or else that source's default. Safety stays blank and so runs on Light, the role that also condenses my memory (`consolidator.py`).

Finish adds reviewers from a subscription only to an automatic list that is not empty and has none, unless my human has confirmed that nobody shall review (`allow_empty_review_pool`; `gateway/onboarding.keeps_posted`, §7).

**A login that runs helpers does not always give a model,** so Accounts asks separately which sources do (DESIGN), and a connection that only runs agents never invents a Main. On a first installation Consciousness takes the default model of Main's source and Vision the first model listed as reading images, and Finish saves both as choices; other roles that nobody chose follow §7.

**The preview and Finish** use one table of offers (`gateway/onboarding._offered_models`). The wizard sends every role it shows, so Finish fills only what a request without the page left out and, on a first run, an empty Main with the empty Light, Vision and Consciousness beside it.

A Light or Fallbacks that nobody else has set and that still equals the proposal is not saved (`_left_to_access`), so it goes on following the access. Fallbacks also follow the box that adds the local model, if my human ticks it later. If the local model alone was chosen as Fallback (`localFallbackOnly`, §7), the list stays blank until my human edits it, and Finish keeps the choice as Settings does (`_local_fallback_kept`).

**Roles that no proposal replaces** are those already saved, even blank, and those that an operator's environment sets (`_held_roles`). But a Main saved blank names no model, so a proposal may fill it, and a role saved for the local model holds only while the form still sends it there, because its name means nothing on the network. With Main on a subscription, a Light already on the same engine and source is not replaced by that subscription's default.

Both kinds of automatic list can get a fast scout, a helper on Light: the factory list only when Light can be reached and differs from Main (`subscription_install_presets.factory_actor_rows`), a list built from subscriptions even when both are the same. Helpers picked by hand stay.

**When the automatic assignment fails,** Setup stays open until my human tries again or presses Skip agent defaults (CLIENT_CONTRACT §4). The marked reviewers of an automatic list then run on Main, without another look at the engine; a saved list stays as it is (`gateway/onboarding.review_rows_on_main`). Their number and names stay, as do the other helpers, and their effort unless Main's model name already carries one. They take Main's processing tier unless that is Ultrafast. The move is refused when Main has no access, runs on another computer's engine, or pins an account although its model comes from no engine. The next Finish saves this list and completes Setup without recording a preset.

### Provider defaulting

Main, Light and Fallbacks that nobody has set get a proposal at every read, so that they follow the access as it changes (`server_runtime.provider_slot_proposals`). Nobody has set a role that is neither saved nor in the environment my human gave. A **direct provider** is one maker of models reached with its own key, a **compatible endpoint** any other address that speaks the same protocol. The **shipped** value of a role is the default in my code (§7). The proposals by access:

- One direct provider and neither OpenRouter nor a compatible endpoint: all three take that provider's own models (§7). A local model or a key of QwenCloud, Kimi or Hopscotch beside it changes nothing.
- Several direct providers or a compatible endpoint (the older pair of settings included) without OpenRouter, or the local model alone: Main runs the shipped value, but in the first two cases the wizard shows it blank and my human chooses. Light and Fallbacks stay blank, because their shipped models need OpenRouter, and a blank Light follows Main. While Main is not local, a Light or Fallbacks whose own box sends it to the local model is not blanked.
- Main on a subscription: Light and Fallbacks come from `subscription_slot_defaults` (§7).
- Main on a removed connection, or on the local model while the provider has several named keys and no built-in one: Light and Fallbacks stay blank, so that no other key is drawn in.
- Otherwise the shipped values count.

**Saved values** win over the environment, even a former default, a blank or a route that cannot be reached. When a single direct provider is connected, by its built-in key, Main, Light and each entry of Fallbacks are rewritten in its spelling (`openai/x` becomes `openai::x`, the same model); Vision, Consciousness and Fallbacks that go to the local model stay as written. A blank Main runs the shipped model (`model_slots._main_model`).

**Only three things** turn a proposal into a saved choice or write an automatic list of helpers: an edit in Settings, the wizard, and Colab (`unedited_unauthored_slots`, `repropose_unedited_catalog`). The card of a work that waits for a model changes only that work and, when my human ticks Also save this role in Settings, that role's route. For a setting missing in the document on Google Drive, Colab reads the environment my human gave (`config.settings_of_document`). Like Finish it does not save a Light or Fallbacks that still equals the proposal.

### Packaged seed and managed checkout

**The seed** is a Git bundle with a manifest (§8). It is never rebuilt or relabelled, because an installation without a checkout gets my code from it, and every start checks the manifest's `schema_version`, `source_sha`, `bundle_sha256`, `managed_remote_branch`, `app_version` and `release_tag` (`launcher_bootstrap.py`). The app version must be the launcher's or, when `--seed-bundle` names the seed, the one in the `VERSION` file beside it, as on Android and in the managed container image. The tag must be empty or `v<app_version>`, and the hash that of the bundle file. If a check fails, the launcher ends without starting anything, and the reason stands in `launcher.log`.

`ensure_managed_repo()` makes **the checkout** only when there is none yet: it clones the bundle into a temporary folder, has Git confirm that the commit named in the manifest is there and checked out, sets branches and remotes and moves the clone to `repo/`. A folder there without a repository is first moved to `archive/managed_repo/` in my data; at a mount point nothing is moved and the start is refused. An existing checkout is usually newer than the app, which is no fault. In it this step changes no branch and no file, only the launcher's metadata, the address of the remote `managed` and my commit name there; but a little later an ordinary start rescues unsaved edits and resets the tree (**Rescue and dependency sync**). After a new clone, and when a new app brings another seed, it also installs the packages; if that fails, its log says so and the start goes on.

**A restart picks no code of its own** and asks for no update. It only puts in place what was decided before: an approved commit of an official version (`supervisor/git_ops.checkout_and_reset`, §8), or a body candidate awaiting adoption. Only when my code cannot be imported does a start go back to the recovery point (`ouroboros-stable`) by itself. A checkout that the launcher does not manage is kept as it is; if its packages cannot be installed or its imports fail, the restart is refused before anything stops.

On a restart (exit code 42) the launcher refreshes the metadata and, unless a deployment policy is set (DEPLOYMENT), installs the packages. If pip fails, `launcher.py` says so in its log, tries once more, then starts the server all the same, because a computer without a network may already have its packages.

**The launcher of an app or container image can hand over** to newer code of itself in the checkout. On a cold start it compares `launcher.py`, `ouroboros/` and `supervisor/` of the checkout with the seed, after exit code 42 with the modules it has loaded; a change of `server.py` alone never counts. If they differ, `exec_source_launcher` lets the newer files take over, but only after a trial has imported them; `--seed-bundle` tells them where the seed lies. In the macOS app, whose folder `Frameworks` holds links, a loaded module is matched with its file by the name it was loaded under or by the path it resolves to.

On macOS the app's signed entry starts the newer code (`MACOS_SOURCE_ENTRY_PROTOCOL`), so that the app keeps its identity, WebKit profile and Python environment; with a window open this happens on the main thread (`launcher_window_chrome.py`). The entry runs the launcher with the package's Python, so it keeps the option `--runtime-venv`, which chooses another Python for my server. Every other successor, the import trial and the server are started with that other Python itself, without the option, which an older launcher might not know.

A Quit or a Panic can still prevent the handover. The icon is removed before the lock is released. If the successor cannot be started, the old launcher takes the lock back and goes on, or ends if another copy has it. Once the successor runs there is no way back, and the lock is not released again.

**A new download** repairs what an update inside the app does not: a launcher that cannot adopt newer code on a cold start, a Windows launcher that breaks paths at spaces and a macOS app without the signed entry.

File names from Git stay bytes until they become names of the file system. Other output of programs is read as strict UTF-8; a damaged byte in a message of Git or of the trial is shown escaped.

**On Windows** newer launcher code shows the seed's icon, and an installation registered by Windows Setup borrows identity and icon of its Start menu entry. After a restart inside the running app, older launcher code can show Python's name and icon until the app is started once from the Start menu. When an old windowed app has started newer code with a visible console, `rehome_legacy_handoff` starts that code again without it. This is untested under Windows Terminal and ConPTY, as is the app's name on Linux after a handover.

If Windows has marked the libraries of pywebview 5.4 as downloaded, Edge does not load them. Then, for Edge only, the two pinned copies from the seed are used, both or neither, while marks and ordinary search stay as they are (`launcher_windows_runtime.py`). If the handover finds another copy busy, a system notice says so.

The bootstrap creates `memory/WORLD.md`, my picture of the computer, when it is missing; `verify_system_state` refreshes only its measured part (§6.15).

### Built-in skills at boot

A new installation gets the starter skills chosen in Setup that run on its system, computer use and `ui_design` among them (`skill_builtin.py`). An upgrade installs each new default once, without asking, and switches it on as soon as its review, permissions and packages allow it; what was switched off or removed stays so. Finish saves every default it offered, ticked or not. When an interrupted installation is repeated from this list, the defaults of a newer version are left to the upgrade.

**When a built-in changes,** the version in its manifest must rise, because by it the start knows to replace the copies that I installed and nobody edited; whether they are on is kept. Permissions carry over only from a proven earlier release of the same built-in that asks for the same things. An edited copy waits for my human's choice, if the edit can be recognized: an old copy whose original was never noted can be replaced although somebody edited it.

A built-in that is no longer shipped is uninstalled after a pass without errors when nobody changed it, and its permissions are kept; an edited one becomes my human's own skill. If the choice of a starter in Setup cannot be withdrawn first, nothing is removed, the copy stays marked as mine and the next start tries again; if the removal is refused for another reason, the copy becomes my human's. On Windows an old copy of `unix_computer_use` that was switched on and whose manifest named no system still works for remote computers (`legacy_remote_platform=win32`), unless only the launcher had switched it on (§13.1).

**The server prepares the skills** in the background of every start, never the launcher in the app: those that are on or are to be switched on and whose files the review admits. It installs missing packages, finishes the switching on, also for a skill without packages, and then loads an extension again. What fails is tried again at the next start.

`state/native_seed.json` names the committed state of the folder `skills` for which the built-ins were last brought up to date. If it still matches and the tree is clean, reading it and two questions to Git are all the work on the shipped copies; the pass that installs packages and switches skills on runs in the background either way. A changed or unknown state removes the file before the work begins. A complete pass writes it again if the folder is clean and its committed state is known, even if packages could not be installed or a skill could not be switched on, but not while a new default still has to be installed: then the next start tries again (§13).

### Rescue and dependency sync

**Unsaved edits,** those that no commit holds, are the supervisor's first work on the checkout at an ordinary start, before the queue and the workers (`server.py`, `_bootstrap_supervisor_repo`). In a checkout that the launcher manages it goes one of two ways:

- Ordinarily it uses `rescue_and_reset`: it copies the edits into a **rescue** and puts the tree back to the last commit of my local branch, not to `managed/<branch>`, so the edits live on only in the copy. Then it installs the packages and, if that worked, tests the imports. After a failed installation the server still comes up, but this step counts as failed without an import test, so no update and no adoption is confirmed. Only a failed import test leads back to `ouroboros-stable`, my recovery point. My human is told of either (`server_restart._noticed_bootstrap`). If the recovery point cannot read my present stores, the start fails and points to Restore in Updates (`git_ops_reset._recovery_checkout`), because only a version change that my human asked for writes the stores out for older code first (§9).
- While Evolution has an uncommitted change or an update is under way, it uses `rescue_and_block`. With a clean tree the start goes on as usual. When there are unsaved edits, a merge still being resolved, commits that the update would leave behind, or a state that cannot be read, it makes the copy and leaves the tree as it is; then this step counts as failed, no packages are installed, and Evolution is paused.

While an adoption is open, and in a checkout that the launcher does not manage, nothing is reset.

**The rescue** (`git_ops_rescue.py`; §10, invariant 9) lies in a new folder under `archive/rescue/` in my data and follows no links. It holds:

- the status, the state of an unfinished merge and a list of unpushed commits;
- `changes.diff`: all changes with their raw bytes as the files stand on disk, conflict marks included;
- a stash ref, if one can be made;
- `untracked/`: the regular untracked files with names and bytes, up to 200 files and 12 MB together.

The reset at a start and every other move of the checkout, except the way back from a failed update, is refused when the rescue could not be made, when its diff or untracked files are incomplete (`rescue_meta.json`), or when a file's name or content has changed since. A start then goes on with the files as they are. An untracked link, an unreadable file or more files than the rescue takes make it incomplete; my human is told at each start until those files are moved away or committed. A failure to save the state of an unfinished merge or the stash is only a warning, although without the stash a staged version that differs from the file can be lost. An old `index.lock` is not removed for its age, because it may still protect a writer; the Git command that meets it fails and says so.

`git stash -u` can change names and bytes and leaves nothing behind to copy. So a Smart update of a tree with edits first makes a raw copy tied to this attempt, and Evolution makes one when there are untracked files. Somebody else's write can still slip in after the last check.

**Ignored files** stay in place, outside the rescue. A move can still overwrite them, or expose them: if a rule that hid them changes, even for a moment, Git treats them as ordinary files and may stage or delete them. So the host checks each step of a move: the staging for the preview, the HEAD of the local branch, the target of a Restore, the partial steps of a stash and the merge that a Smart update has built. Except on the way back from a failed update, it refuses the move at a risk or when it cannot tell.

It also checks the links behind which Git's configured lists of rules may lie. If the path to such a list cannot be followed and there are ignored files, it asks for a direct path or for moving these files out of the checkout; if a link may change, for keeping the link or moving the files.

An assisted update also checks the merge attributes in force and the index newly made for the merge, and tries beforehand what each solution of a conflict between such rules would expose. The rules for a file lie in the folders from the top down to it. For each such chain of folders it tries at most 16 combinations of each of three kinds: of the ways to solve the conflict, of rule files only partly removed, and of rule files only partly returned. If a chain needs more, nothing is proved there, and the move is refused when ignored files are in danger (`update_merge_plan.py`, `git_ignore_transition.py`).

**Edits that an update had set aside.** The host tries to put back the stash even after a refusal or a rollback. Edits cleared by an ordinary start stay in the rescue. Before restoring edits or advising Evolution, the host checks the current checkout. A completed rollback offers `git stash apply` only when a fresh check shows that nothing came back, including files Git now ignores. An interrupted or partial restore gets no such advice. Clearing the marker on a later start never renews it. Stashes are kept, and Details names the folder with the raw copies.

**pip runs** when requirements, interpreter or target folder have changed, when the record of the last installation is missing or unreadable, and after a failed import test, which removes that record. A clean start that passes this test leaves a **receipt**, `state/git_bootstrap.json` (`git_ops_reset._bootstrap_snapshot`), by which an identical start skips checkout, reset and test. Unsaved edits, an unknown state, an open transaction, an adoption, an uncommitted Evolution change and everything that moves the checkout make it invalid.

### An interrupted update and the way back

**When the merge of an assisted update is still in the tree** at a start, it stays, even if the status is clean because our side was chosen everywhere; but the fourth start that finds it rolls the update back, not counting starts under a Pause. When HEAD, the state of the merge, the status or the conflicts cannot be read, those of the version files included, nothing is rolled back, set up anew, admitted or counted, and the next opening of the app tries once more. A Stop or a Pause stays in force (`update_merge.py`, DEVELOPMENT §7). When the merge is proved to be gone, it is set up anew and its conflicts are read afresh; earlier edits are not replayed.

Before the merge is set up anew, and before an emergency rollback, the resolver's edits are rescued once more. A status that cannot be read counts as changed, `rollback_rescue` avoids a second copy of the same state, and the copy is not linked to a running change of Evolution, because that would mark the change as given up. Neither a gap in the copy nor a risk to ignored files stops the new setup of the merge or the rollback, because the way back to working code must stay open. The gaps are reported, but a failed diff or stash only in `rescue_meta.json`. An emergency rollback then deletes the untracked files that the copy left out.

- When the tree is proved to be at the target of a rollback already, nothing destructive runs; only putting back the stash may still wait for a held lock.
- A Replace refused before it touched the tree drops only its own saved plan; local files, the rescue and the refs stay. Once it has changed anything, the rollback stays in charge.
- When the first reset of a Restore meets a held index lock, the Restore is refused and the server goes on without a restart. When its outcome cannot be verified, the workers stay stopped until a restart.

An update already in place may still pass its check when the start's work on the checkout fails afterwards; a body candidate is confirmed only when all of it has succeeded.

### Which checkout may be changed at a start

Before Git may change anything at the start, `git_selection.checkout_for_boot` checks the working folder and Git's own folder separately, keeping names with line breaks intact. If `.git` is a file that names another folder, that folder must confirm this one by a small regular file that points back here, or by its setting `core.worktree`. If the environment moves Git's folders, the proof fails or no valid HEAD can be read within five seconds, everything that depends on Git waits (§8), because I could otherwise reset somebody else's project. The environment is not changed, the server still starts, and Updates says that nothing was checked or recorded.

Source from an archive may be turned into a repository in place only when there is provably none. That first writes `.git/ouroboros-source-bootstrap-pending`, before it stages, commits or creates the refs for recovery. After an interruption the index and later edits stay, and somebody has to repair the repository to a valid HEAD before removing that file.

**A start may throw files away** only when the launcher has set `OUROBOROS_MANAGED_BY_LAUNCHER=1` in its environment and `OUROBOROS_MANAGED_REPO_DIR` names this checkout; if the second is missing, the launcher's metadata in the checkout has to prove it. Everything else counts as a development checkout: a start from source resets nothing and shares the packages and the receipt of a clean start. Of the programs I start only my own workers may inherit this right: `runtime_environ`, `ProcessContainer.spawn`, `claudexor_daemon._daemon_env` and the server's restart remove both variables. The engine also loses the server's other `OUROBOROS_*` variables and my live code from its `PYTHONPATH`; it gets only three addresses: my data folder for the test evidence, the port file and the pinned Node.

**Another checkout over the same data,** one that is not the checkout this launch was started with (`launch_roots.foreign_checkout`), neither uses nor changes this receipt, the Git facts, the package record or the update cache in that data folder. A check for updates that would fetch fails before it repairs a remote or fetches, and no adoption is settled from there. So a second copy needs a data folder of its own: two launches that were each set up on purpose with the same one share all of this, even the handover of an adoption.

`OUROBOROS_PYTEST_ACTIVE=1` only stops the installing of packages. Under a deployment policy there is no checkout, reset or fallback (DEPLOYMENT).

`ensure_repo_present` repairs a detached HEAD only in a clean source checkout that the launcher does not manage, on a commit of a known remote development branch; an open Git operation, adoption or change of Evolution, or any doubt, prevents it. One prepared Git transaction (`update-ref --stdin` with `symref-update`) creates the missing branch and attaches HEAD, but only if it finds HEAD still detached under the locks of the refs. Files and index stay untouched, and a success is logged. Otherwise it changes nothing, goes back to no earlier version and only names the `git switch` to run, without force.

### Interpreters

As it starts, before workers or reviews, `server.py` puts its own Python into `OUROBOROS_AGENT_PYTHON`. The isolated tests before a commit use that one, then `sys.executable`, then `python3`.

When a tool starts a process for a task, `ouroboros/process_interpreters.py` decides which interpreter its command gets (DEVELOPMENT "Mutation Attribution Rule"). A bare `python` or `python3` is resolved once, before the fixed rules look at the command, so that the tool runs exactly what they have checked; finding it starts nothing: for a reviewed skill the Python of its own packages, in a project that of its virtual environment, everywhere else the one named above. Only a bare `python`, `python3`, `node` or `nodejs` is replaced, in `run_command`, `run_script`, `start_service` and the checks of `verify_and_record`; a path, `python3.12` and the text of a shell command stay as written. In a container or on another computer `python` becomes `python3`. Without a usable Python the tool refuses the command, except in a project and in my human's files: without an environment of their own these run the original command. A bare `node` is resolved only after those rules have let the command through, because finding out whether a Node works means running it; without a usable one the command runs as written. When the `PATH` has no working Node, the folder of the bundled one is put first on it, also for `npm`, `npx`, `pnpm`, `yarn` and `corepack` and for a shell command that names one of them. None of this installs anything.

### Body switch at entry

An adoption happens only at a restart that names the commit of the body candidate (§6.4 "Adopting a candidate"). So every entry into my code first runs a small hook at the top of `ouroboros/__init__.py`. It uses only the standard library and, when no adoption is waiting, costs one failed attempt to open a file in Git's folder.

A waiting adoption is carried out by code of the version that was running, kept in `state/body_adoption/` (`body_switch.py`). It replaces the files one by one, then the index, and moves the branch last, and only if it still points to the expected commit. An interrupted switch goes on by comparing contents. Then the packages are installed, if the change asks for that, and a new process starts with the new body: through exit code 42 under a launcher, otherwise in place on POSIX and as a child on Windows.

**When something does not fit:**

- If HEAD had moved before the switch began, the adoption is given up for good and the start goes on; the change has to be prepared again on the new commit.
- A file that matches neither version is never overwritten; it keeps the foreign edit. Before the branch has moved, the other files return to the old tree; afterwards the new tree stays.
- If HEAD or the branch is unexpected in the middle of a switch, or the kept code cannot be used, the start ends with exit code 3, because a mixture of two versions must not be loaded. The message says whether the next start tries again by itself. If not, my human decides what the tree should be and removes the file `ouroboros-body-adoption` in Git's folder; the next start then takes the tree as it is.
- Without a launcher, a failed package installation sends the files back, while some packages may stay changed; with one, the new body starts all the same.
- Under a deployment policy nothing is switched: a waiting adoption is dropped untouched (`managed_by_deployment`), an interrupted or unreadable one ends the start with exit code 3.

If the checkout cannot be verified after the switch, or HEAD cannot be read, the adoption stays unconfirmed. The managed start after a switch, whether finished, returned or still open, neither resets nor cleans the tree (`holds_checkout`), so that later edits survive; once the outcome is recorded, the next start resets as usual.
