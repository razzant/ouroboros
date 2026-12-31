# 2. Startup / Onboarding Flow

I read my boot path before I change launch, onboarding or first settings, because a mistake there can leave me unable to start. It runs from the launcher, or straight from `server.py`, to a page that answers, a supervisor and workers. Setup, the checkout of my code, the rescue of unsaved edits and an update that is still open are told here too. After a Panic only my human may start me ([DEPLOYMENT](../DEPLOYMENT.md#containers)).

**A start belongs to my human** unless it says otherwise: `--launch-intent automatic` for the launcher, `OUROBOROS_LAUNCH_INTENT=automatic` for a server without one; a launcher ignores the variable. Whatever starts me at sign-in or as a service must say that it is automatic, or it counts as my human and may wake me after a Panic, the emergency stop. While the record of a Panic (`state/panic_stop.flag`) stands or cannot be read, an automatic start ends at once with code 0. A start by my human goes on, holds the work that Panic stopped until they decide, and clears the record (§9 "Panic path").

### Boot order

On Windows the admitted server checks the bounded local process ledger once before serving, outside the active Panic path. An incomplete inventory still defers recovery of earlier task files. See [Windows process recovery](../WINDOWS_CUSTODY_RECOVERY.md).

1. **The launcher**, the desktop app around the server, prepares Git, Python and my checkout, may hand over to newer code of itself and starts the server.
2. **The server** answers first and does the rest in the background.
3. **The supervisor**, a thread in the server, starts once a model provider is configured. It brings the checkout into order, which as a rule resets the tree ("Rescue and dependency sync"), reads the saved queue, starts the workers, resumes what may be resumed and starts Consciousness if it was on.

If neither the system's Git nor the bundled one runs, a page tells my human how to install one and installs nothing.

**The first server** may take any time to answer while it lives. If it fails before it answers, the page Startup Failed names the logs (`launcher.log`, `agent_stdout.log`) and, if it can, shows the last output; my human repairs the cause and reopens the app. **A later server** that ends unasked is started again. At the fifth such end within 120 seconds the launcher stops trying and shows the page of a stopped server. A restart I asked for (exit code 42) does not count.

**When Setup is due,** the main page puts `/onboarding`, the wizard of a first start, over itself, on the desktop in its one window. An interface of my human's own shows no Setup, so there that window opens the wizard itself. Neither the start nor opening or leaving Setup creates `settings.json`, because its absence marks a new installation. A new access mode needs a new server: the page asks once for the restart of a first setup; on an installation in use, or under such an interface, my human is told to restart.

Code: `launcher.py`, `launcher_readiness.py`, `launcher_bootstrap.py` (who may start), `git_selection.py`, `desktop_renderer.py` (when the page's process dies on Linux).

### The server comes up

The server claims the data folder against any second server (§1), applies the saved settings and has the stores opened. The chat, the supervisor, skills, extensions and MCP follow in the background. A failed extension is recorded and the start goes on. A settings file that cannot be read stops the boot, because nobody has chosen the defaults: no work begins, Setup does not open over the file, and only a restart tries again. My human has to confirm an interrupted Reset, which empties this installation's profile, again in Settings.

**`/api/health`** answers 200 from memory, which proves only that the process lives. Its `boot` object says how far the start is: `phase` (`starting`, `serving`, then `ready` or `failed`), `dialogue_ready` when a message can be saved, `tasks_ready` when the queue is recovered.

**The chat opens before tasks.** Until then a message is refused and not saved; Panic and Restart work. The workers wait for the stores, the saved queue, the extensions and a model provider. Whether there is one is judged from the settings alone, so a wrong key shows only at the first call. Without a provider the chat stays closed and `POST /api/tasks` refuses; when my human saves one, the supervisor starts without a restart, unless the boot has failed.

**The stores.** Until the task store is ready, writes are refused with 503 `migrating`; the interface repeats a read, but not a write. If the import fails, writes stay refused until the next start. A store that is missing although a record says it was complete is reported as `StoreLost`, not begun empty, because empty lists would hide the loss and new work would make the recovery harder. When my human went back to an older version and returned, the host sees this by the commit that ran last and imports once what that version wrote into its own files. So the supervisor may note the new commit only after the stores are open.

Code: `server.py`, `server_liveness.py`, `server_boot.py`, `gateway/health_contracts.py`, `store_switch.py`.

### An update that is still open at boot

After an update the new code has to prove itself before it stays (DEVELOPMENT §7). It is rolled back at the second start in which it does not get ready. A merge with conflicts goes to the **resolver**, a task of mine, once a model provider is set up; the update is rolled back at the fourth start in a row that finds it no further along. A start under a Pause, or one that puts the check off (`boot_deferred`), does not count. When the state of the merge cannot be read, nothing is rolled back or counted, and the next start tries again.

My human ends the wait for the resolver with Stop or by withdrawing the update. If they stopped the resolver before it could be queued again, the update is rolled back, and the resolver's edits stay in the rescue. A rollback needs no model, so an installation without access can still go back.

Before an emergency rollback the resolver's edits are rescued once more. Neither a gap in that copy nor a danger to ignored files stops the rollback, because the way back to working code must stay open; it then deletes the untracked files that the copy left out.

Code: `server_boot.py`, `gateway/update_progress.py`, `supervisor/update_merge.py`.

**Interrupted rollback.** This revision can read `rollback_handoff` in `.git/ouroboros-update-tx.json` but does not write that phase. Only for that marker, quit the app and launcher and keep every profile using the checkout stopped. Use Python 3.10+ and a separate clean copy of a trusted revision containing the command. Offline, a local clone of the preserved `failed-update-…` branch can supply it if you verify the revision first. Preview with the installation’s five absolute launch paths:

```sh
python -I -B /clone/scripts/finish_rollback.py --app-root /app --repo /app/repo --profile /app/data --settings-path /app/data/settings.json --pid-file /app/ouroboros.pid
```

Review `local_work` and `export_gaps` (counts of unavailable copies or failed best-effort transfers), then repeat with `--apply <preview_sha256>`. A checkout shared by two profiles can have the same branch and commit in both. An Update from before durable progress links, including 7.7.1, cannot authorize completion from those facts alone. Under launcher, server, Update and bootstrap locks, the command verifies the profile, attempt, export or compatible readers, any stash pin and a clean tree and index on the original branch and commit. It archives evidence, removes only that marker and never moves Git, applies a stash or starts work. On refusal or interruption keep the files and check `archive/rollback/<first 40 hex digits of preview_sha256>/README.txt` under the data root if present. Retry the preview only after resolving the reported problem. Retrying `rolling_back` can erase later edits.

### Onboarding wizard and completion

Setup is the page `/onboarding` (CLIENT_CONTRACT §2 and §4), one sheet of four steps: how I begin to think, my first skills, my limits, a review. The way my human pressed last is my Main; what a subscription added for helpers proposes never replaces it. Where Setup ran before, only what was changed in it is sent. The **preview** proposes models, helpers and reviewers for the draft and saves nothing.

**A key typed in Setup** is tried with its provider before it is used. Only a key that the provider calls invalid stops my human; after any other answer, or none, they go on. A key that this installation sends to an address of its own is not tried, because Setup does not show that address.

**Finish** (`POST /api/onboarding/complete`) saves in one write the checked form, the access mode for the next start, the proposed helpers and the fact that Setup is complete. Values in force but never saved may belong to this launch alone, so it leaves them out, except those the form shows. If something Setup checks, such as the connections, the saved helpers or the source of a ticked skill, has changed since it was read, it saves nothing; other values of the form replace what was saved meanwhile. When a step after the write fails, the answer says that the settings are saved and names the step. After a timeout the button Check status tells what became of the attempt.

**A first meeting:** when Finish has created a new installation, I write to my human first, in Main, at most once.

Code: `gateway/onboarding.py`, `gateway/onboarding_host.py`, `gateway/secret_rows.py`, `setup_bootstrap.py`, `web/modules/onboarding_*.js`, `web/modules/setup_restart.js`, `supervisor/first_meeting.py`, `context_first_hour.py`, `prompts/FIRST_MEETING.md`.

### Install-time agent presets

Finish applies a **preset** only without prior settings or access. Each enabled program with an enabled, verified subscription offers one unpinned helper, even with quota spent. Its first preference listed by such an account or in a flat list wins. Agent-only accounts cannot supply Main.

After reading accounts, Preview and Finish name the programs whose list is empty, unreadable or incompatible. On the Review step my human can retry, go on without them if another program still gives a helper, else without all of them, and take that back until Start. Sign-ins and chosen models stay. A saved or operator list stays too, and its programs are not asked: the engine then only proposes models. A Main on a plan nobody is signed in to any more is refused first, whatever is left out.

Finish saves the list shown, even empty, and checks generated lists after omissions. With all programs left out a first setup saves Main's OpenRouter panel, beside the helpers its key runs, or one Main reviewer; it needs no posted list or marker, and reads the engine only for a Main on a plan. With no reviewers Main reviews alone.

Code: `subscription_install_presets.py`, `gateway/onboarding.py`.

### Provider defaulting

Main, Light and Fallbacks that nobody has set get a proposal at every read, so that they follow my human's access as it changes:

- One maker of models with its own key, and neither OpenRouter nor another compatible address: all three take that maker's models.
- Several such makers, or another compatible address, without OpenRouter: the wizard leaves Main to my human. Light and Fallbacks as a rule stay blank, as they do with the local model alone, because their shipped models need OpenRouter; a blank Light follows Main.
- Main on a removed connection, or on the local model beside several named keys of a provider: Light and Fallbacks stay blank, so that no other key is drawn in.
- Main on a subscription: Light and Fallbacks take its defaults.
- Otherwise the defaults of §7 count.

Saved values win over the environment, even a blank or a route that cannot be reached; a blank Main still runs the shipped model. A proposal becomes a saved choice only through Settings, the wizard, Colab or `switch_model`.

Code: `server_runtime.py`, `subscription_install_presets.py`.

### Packaged seed and managed checkout

**The seed** is the copy of a release that a packaged app carries, a Git bundle with a manifest (§8). Every start checks it; if that fails, the launcher ends and `launcher.log` names the reason. `ensure_managed_repo()` makes the checkout from it only when there is none.

**A restart picks no code of its own.** It puts in place what was decided before: an approved commit of an official version (`supervisor/git_ops.checkout_and_reset`, §8) or a change of my body awaiting adoption. Only when my code cannot be imported does a start go back to my recovery point (`ouroboros-stable`) by itself. If pip fails under a launcher, the server starts all the same, because a computer without a network may already have its packages; a change of my body is adopted only if the server's own check of them passes.

**The launcher hands over** to newer code of itself in the checkout, after a trial has imported it. A new download repairs what this cannot: an old launcher that cannot adopt newer code, or a macOS app without the signed entry that the newer code needs.

Code: `launcher_bootstrap.py`, `launcher.py`, `server.py`, `launcher_window_chrome.py`, `launcher_windows_runtime.py`.

### Built-in skills at boot

A new installation gets the starter skills chosen in Setup, or the defaults without Setup, if they run on its system. An upgrade installs each new default once, without asking, and switches it on as soon as its review, permissions and packages allow it; what was switched off or removed stays so. When a built-in changes, the version in its manifest must rise, because only a new version makes a start replace the copies nobody edited; permissions carry over only if the new one asks for the same. An edited copy waits for my human's choice, unless it is so old that its original was never noted: then it can be replaced. The server, never the launcher, prepares the skills in the background of every start; what fails is tried again at the next (§13).

Code: `skill_builtin.py`.

### Rescue and dependency sync

**Unsaved edits.** In a checkout the launcher manages, an ordinary start copies them into a **rescue** and puts the tree back to the last commit of my local branch, so they live on only in the copy. Then it installs packages if something changed and tests the imports; a failed test leads back to `ouroboros-stable`, and my human is told. If that version cannot read my present stores, that version is not started, and the message points to Restore in Updates. While an update or an uncommitted change of Evolution (§6.13) is under way, the edits stay in the tree.

**The rescue** lies in `archive/rescue/` in my data: `changes.diff` with the changes to tracked files, the status, and untracked files up to 200 files and 12 MB. A stash, if one can be made, stays in Git. If the changes or the untracked files cannot be copied whole, the reset is refused and the start goes on with the files as they are; my human is told until the files in the way are moved or committed. Only the way back from a failed update and setting up its merge anew go on in spite of a gap. Without a stash a staged version that differs from its file can be lost.

**Ignored files** are in no rescue. A move of the checkout can overwrite them, or expose them when an ignore rule changes, so the host refuses a move that risks this or that it cannot judge, with the same two exceptions.

**Edits an update had set aside** the host tries to put back, also after a refusal or a rollback. Stashes are kept, and Details names the folder with the copies.

An installed Python package skips Git and pip and only checks its imports (DEPLOYMENT).

Code: `server.py`, `supervisor/git_ops_rescue.py`, `supervisor/git_ops_reset.py`, `supervisor/update_merge_plan.py`, `supervisor/git_ignore_transition.py`.

### Which checkout may be changed at a start

An ordinary start may throw files away only when the launcher has marked its server so (`OUROBOROS_MANAGED_BY_LAUNCHER=1`) and the checkout is the one it manages. Everything else counts as a development checkout: a start from source resets nothing, unless an update or a Restore is still open. Of the programs I start only my own workers may inherit this right. Before Git changes anything, the working folder and Git's own folder must prove that they belong together, because I could otherwise reset somebody else's project; without the proof the server still starts, and Updates says that nothing was checked. A second checkout needs a data folder of its own. Under a deployment policy there is no checkout, reset or fallback (DEPLOYMENT).

Code: `git_selection.py`, `launch_roots.py`.

### Interpreters

A bare `python` in a command of a task is resolved once, before the rules look at it, so that the tool runs exactly what they have checked: for a reviewed skill the Python of its own packages, in a container or on another computer `python3`, in a project that of its virtual environment or else the one on the `PATH`, elsewhere the server's own. Without a usable one the tool as a rule refuses the command. A bare `node` is looked for only after the rules have let the command through, because testing it runs it; on this computer the bundled one steps in when the `PATH` has none that works.

Code: `process_interpreters.py`, `server.py`.

### Body switch at entry

A change of my body that I prepared apart (§6.4 "Adopting a candidate") is put in place only at a restart that names its commit. A hook at the top of `ouroboros/__init__.py` lets the version that was running do it: files first, then the index, the branch last. An interrupted switch goes on at the next start. Until the outcome is recorded, the start does not reset the tree, so that later edits survive.

- If HEAD had moved before, the adoption is given up, and the change has to be prepared again.
- A file that matches neither version is never overwritten.
- If the state is unexpected in the middle, the start ends with exit code 3, because a mixture of two versions must not be loaded. The message says whether the next start tries again. If not, my human puts the tree in order and removes the file `ouroboros-body-adoption` in Git's folder.

Code: `ouroboros/__init__.py`, `body_switch.py`.
