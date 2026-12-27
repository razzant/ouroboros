# 13. External Skills Layer

Skills give me new tools, scripts and screens. I find them with `skill_search`, add them with `skill_install` and have them checked with `skill_review`. Switching one on is neither a review nor a grant.

A **skill** is a folder with a manifest, `SKILL.md` or `skill.json`. I follow its instructions, run its script with `skill_exec`, or it is an **extension** that adds tools, routes or parts of the interface. `list_skills` shows what is installed, also what is off or broken. [CREATING_SKILLS](../CREATING_SKILLS.md) tells how to write one, §13.1 covers Telegram, desktop actions and live calls.

Code: `skill_catalogue.py` (the list), `tools/skill_exec.py`.

### Skill gates

An installed skill usually runs only when every gate is open: its manifest is valid, its exact files are accepted, no skill that is on conflicts with it, what it asks for is granted, its packages are installed, and it is switched on. A key of my human's own that they have not decided about closes no gate once the files are accepted without blockers: the skill can run without it.

Once the files are accepted, the setup installs the packages and, while automatic grants are on (`OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS`, the default), **grants the keys and permissions the manifest asks for without asking my human**. While they are on, it also switches on a skill I wrote whose switch nobody has set. One whose installation asked for it is switched on even without them, if nobody has switched it off since. A custom key or a first MCP server that my human adds later still waits for their grant. A verified repair or Cyber Pro alone grants nothing.

Switching off, withdrawing a grant or editing a file takes effect at the next queued job or skill call. A switch is saved with who set it (`enabled.json`) and as a rule logged (`skill_enabled_changed`). Installs, reviews, grants, switches and removals go through one queue. A deployment policy can overrule a saved Off (DEPLOYMENT).

Files lie in `data/skills/<bucket>/<name>/` or stay in their connected folder, records in `data/state/skills/<name>/` (PERSISTENCE).

Code: `skill_loader.py`, `contracts/skill_manifest.py`, `skill_readiness.py` (what is missing), `tools/skill_exec.py`, `extension_liveness.py`, `extension_loader.py`, `skill_lifecycle_queue.py`, `skill_review_history.py`, `skill_conflicts.py`, `skill_peer_inventory.py`, `skill_discovery_reuse.py`.

### Skill review authority

The reviewers check exact, frozen files; if no reviewer is set, my main model reviews an installed skill alone. A reviewer who may write can run the skill's code in a private copy, which is no sandbox: with full access, the default, the code reaches whatever my own programs reach.

The work that installs a skill pays for its review; a review started on the Skills page counts as my human's. The number of paid rounds is limited (§7).

| What is known of the files | Installed while its source required a review | Any other skill, such as one I wrote |
|---|---|---|
| No findings, or warnings | admitted | admitted |
| Blockers | not until my human skips the review or a review finds none | admitted: I decide whether to use it |
| Changed since, or no verdict | not without a new review or a Skip | admitted if I accept them myself after an earlier, finished review |
| Failed preflight | not admitted | not admitted |

The preflight is the check that needs no model. A preflight failure stays `PENDING`, never overridable `BLOCKERS`, because it is a fact about the files, not an opinion. My human's Skip leaves out the reviewers, never the preflight. "Update without review" moves a skill to the right-hand column until its next release. In Cyber Pro the gate informs me and stops nothing, not even a failed preflight (§6.1).

An edit voids the acceptance and usually the grants, because both count for exact files. After a repair my human started, whose text edits the host verified, the files stay accepted; once a review finds no blockers, the keys that my human granted explicitly and the skill still asks for stay granted, but no permission does.

Code: `skill_review.py`, `tools/review_skill.py`, `skill_review_status.py` (`gate_for`), `skill_owner_attestation.py` (Skip), `skill_identity.py` (the digest), `skill_grant_follow.py`.

### Replacing a skill while the old one works

I can have a replacement reviewed while the installed version goes on working. `skill_update(mode="activate")` then switches to it. It needs a PASS or FAIL review with an independent answer from somebody who could read all files; what a FAIL allows is in the table above. A saved Off stays. If the packages fail, the old version comes back. After a crash the next start completes or reverts the switch, and the skill does not run before that (`activation_unsettled`).

Code: `skill_candidate.py`, `skill_candidate_activation.py`.

### Sources, installs and dependencies

**Sources** are what the app brings, OuroborosHub (Official and Community), ClawHub, folders and Git repositories. My human keeps the list; I change it only on their word or, in Cyber Pro, on my own judgment, but not when I run on my own, limited to `Observe` or `Act` (§6.13). Unless they choose otherwise, what the app brings and Official are trusted and install without a review; all others need one. A change of trust counts only for later installs and updates. ClawHub gives no digest of its archives, so only the encrypted connection proves their origin.

I first read github.com over HTTPS without the GitHub token from my settings or environment; a login saved on the computer may still apply. If GitHub refuses or finds no such repository, I retry once with that token alone and without the credential helper. Other addresses use the computer's logins.

My first request carries a short index of skills on offer; a skill missing there may still exist. `skill_search(id=...)` shows a skill's manual, permissions and names of secrets before an install; for ClawHub, or beside an `about_error`, an empty list of permissions does not mean that it needs none. A helper can search but not install.

**Packages** are installed only for admitted files. A package changed by hand is not noticed. The app adds no new built-in skill whose name is taken, because two skills of one name disable each other.

**After a Reset** a skill's files are still there, but its rights are not (CLIENT_CONTRACT §15).

**Updates** from a hub, Git or ClawHub are installed only on request. **Replace** keeps the old files as `.previous`, **Keep** skips this release, **Merge** has me join it with local changes; ClawHub offers only Replace. An update that needs a review is put in place before it, so outside Cyber Pro neither version runs until the new one is admitted. `pending_update` names the release, and the old files and their state are kept separately. If the review refuses the update, the old version returns, and `update_rejected` names the reason. If the app stopped while the new files were being put in place, the start restores the old version, its files and its records. A release accepted without a review stays installed even if its packages fail, but does not run.

**Removing.** Uninstall is for a skill from a source, Delete for one made here. State and grants belong to the name: Uninstall keeps the grants, which count only for the same files, and Delete keeps nothing. Delete refuses if the name exists twice. In the queue and under the sign-in lock it unloads the skill and removes its files, its state, its own sign-ins and the OAuth clients that it had handed over to the host. It calls no provider and leaves no deferred cleanup. While a connection the skill made in another program still runs its script, removal is refused. Neither removing nor Forget, which clears only the local record of a publication, takes back what was published.

Code: `skill_sources.py` (the list), `skill_source_search.py`, `skill_source_catalog.py`, `skill_source_tools.py`, `skill_source_git.py`, `skill_source_install.py`, `skill_dependencies.py`, `marketplace/isolated_deps.py`, `marketplace/install_specs.py`, `marketplace/provenance.py`, `skill_uninstall_state.py`, `skill_builtin.py`.

### Extension import and isolation

An extension is normally loaded into the processes of the app. If it brings packages of its own or native modules, each call runs in a child process instead, because native code could crash the server. Such a child cannot supply a voice engine, subscribe to events or do long work; for the last two it declares a **companion** (§12).

Asynchronous handlers of routes and WebSocket messages run on the server's own loop, where blocking work stops everything. If an extension holds a model provider's key, the host records a possible cost before it calls a handler.

Code is imported from a complete copy under `__extension_imports/`, and a running app removes none of an installed skill's copies, because a worker may still need an older one; the next start clears those it does not load. A script, a live call or a call in a child process holds its skill until its cleanup is done, so `skill_update(mode="activate")` answers `skill_in_use`. Panic waits for none of this.

**A repair** is bound to the exact files it was admitted for. If the host finds that somebody else changed them, it refuses all further writes (`SKILL_REPAIR_STALE`) and restores nothing. A change during a long command of the repair goes unnoticed.

Code: `extension_process_runner.py`, `extension_registry_state.py`, `skill_repair_admission.py`, `skill_payload_binding.py`, `tool_result_delivery.py` (the host's notes in a result).

### Model routers and work sources

An extension can choose the model for new work, as a **model router**, or ask a model from within its own tool. The host makes the call, charges it to the work that asked, and sends text only to the recipient my human confirmed: this model over this saved connection. Changed code or a new key needs a new consent.

As far as my human allowed it, such a tool reads the calling work's material, such as its room's messages and Project notes. Called by a helper, it gets only the helper's files and these notes. This way it can neither search other rooms nor name a path; outside a router a tool can read the memory of all rooms with `read_memory`.

Code: `extension_routing.py`, `work_sources.py`; §6.2 "Routing rules".

### Service sign-in

My human signs in on the skill's card, for exactly the scopes shown there. The host keeps the tokens. The skill gets only a short-lived access token through the Host Service (§12), never the refresh token or the client secret, and at each request the host checks that it is switched on, admitted and signed in for these scopes.

**Disconnect** deletes the sign-in on this computer and tells nobody. **Revoke** deletes it only after the provider has confirmed the revocation of every token; otherwise it stays, and my human checks at the provider. Before a skill uses an older sign-in of its own, it has to read the note that both leave (`sign_in_withdrawn.json`).

Code: `service_sign_in.py`, `oauth_engine.py`.

### Scheduled reads through a skill

A schedule can ask a skill whether something has changed, without a task of mine. The tool must be declared as a pure read. If its files, grants, sign-ins or settings change, the reads stop until they match again or the schedule is bound again. A skill that holds a model provider's key cannot be watched. That the tool really only reads rests on the review of its code; no sandbox enforces it (§6.5).
