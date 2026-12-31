# 3.2 Settings and Accounts

My human sets my limits, models, keys, accounts and reviewers here.

### Settings and onboarding

First start is in §2. Choices usually save on press and text on blur. Forms such as Your rules have Save. Escape restores saved text, then leaves the page. Drafts usually last until reload, which asks first for unsaved Your rules. Opening Access, lowering Safety, sharing the server, automatic grants and using Claude Code for models ask first. List edits guard a fresh read. Agent edits keep fresh switches, marks and tiers but replace the rest of that row, including what a different window saved earlier. A tier pick guards the original row’s tier revision too.

**What decides my rights** has server routes of its own (§4): Access (what I may change), Safety (checks of risky acts) and the automatic grants for accepted skills. Safety has one level for the work my human gives me and one for what I do on my own. Your rules holds my human's own rules. Second check names a further model that looks only at an action the Safety model has flagged; its verdict then replaces that of the Safety model.

**Showing a secret** reads the value in use. Anyone who may use the app over the network can do this, even if no password is set. Only a value fixed by an organization is never shown.

**Models.** A list of models only suggests: it does not prove access, and an unknown id can be typed. A role that my human never chose follows the server's changing proposal or another role (§7). Rules can choose the model for new work, and each skill can have one model for its own tools; before confirming, my human sees which provider would receive which text. If web search goes through a skill that has changed, or to an address my human has not confirmed, Save asks first.

Under Fallback models, the switch for a single return after overload (§6.2) saves separately from the list. It applies to new work and leaves the order and accounts alone.

**Test** beside a key sends a real, small request, which may cost something. It uses no fallback, repeats no failed request and saves nothing it learns. Setup sends the same request by itself for a key typed there (§2). With a direct OpenAI key up to two more requests may follow, each because the provider refused the format of the last.

**Forms for providers** fill in what is known of QwenCloud, Kimi and Hopscotch (§7.1). The two plans of Kimi, Membership and Pay as you go, are separate keys, and the label says which plan pays.

**When setup is broken,** `/onboarding?builtin=1` opens the built-in setup page and `/auth/login?builtin=1` the built-in sign-in page, also when my human uses another interface.

Code: `web/modules/settings.js`, `settings_pages.js`, `settings_home.js`, `section_levels.js`; `settings_rows.js`, `settings_controls.js`, `settings_ui.js`, `settings_policy.js`; `settings_safety.js`, `settings_models.js`, `model_roles.js`, `model_role_values.js`, `settings_catalog.js`, `settings_model_rules.js`, `model_chooser.js`; `llm_probe.py`; `qwencloud_preset.js`, `kimi_code_preset.js`, `hopscotch_preset.js`; `web/modules/provider_return.js`.

### Agent accounts

The engine, Claudexor, runs outside coding agents and keeps their accounts. It owns the credentials; the page never shows one. It uses the accounts of a family, such as all Codex accounts, in turn; an account that is off gets no work but stays signed in. "Signed in here" and "confirmed by the vendor" are separate facts, and neither proves that a run will work.

**What starts the engine.** A sleeping engine is started by opening the page of an agent program, by a button for this and by Connect, which also installs what is missing. Regular polling never does. Only Refresh asks the vendors about quota.

**ChatGPT** can be signed in by its ordinary page, which comes back to the computer I run on, or by a one-time code from any device. The desktop app starts with the page, every other window with the code.

**An early quota reset** is sent only after my human confirms it. The request is saved in the browser with its key first, so a retry cannot use up a second reset. Refresh never uses one.

**Paid credits.** For each Codex account my human decides whether text requests, background work included, may use paid credits once the subscription is used up, and can withdraw that for new requests at any time.

**Restart Claudexor** replaces the engine after my human has confirmed what will end. The app's own Restart asks the runs of my works to stop, but as a rule the engine, reviews of interrupted work and the runs of other programs go on (§9 "Shutdown doors").

**Claude Code** can be a source for the Main model; its page has the switch.

**Other computers.** Before an engine on another computer is added, my human must trust it. A small read-only test session, which uses the quota of its account, must also answer, unless no agent program was found there. An agent there uses only that computer's accounts. A silent period says how long a new session there goes on after losing contact with this computer.

Code: `harness_accounts.js`, `account_resources.js`, `account_credits.js`; `harness_login_cards.js`, `harness_login_observed.js`; `claudexor_observation_reads.js`, `claudexor_status_store.js`; `harness_maintenance.js`, `claudexor_restart.js`; `settings_engine_connections.js`, `computer_test_session.js`, `remote_sessions.js`, `silent_period.js`.

### Available subagents and the review pool

**Agents** edits one roster for helpers and reviewers (`OUROBOROS_SUBAGENTS`). A row holds the model, the account, the effort, Access and a description that I read when I choose a helper. With Auto the effort follows the work within the room's range; a review as a rule takes the top of it. Two equal rows are as a rule refused, but not two equal reviewers, which buy a second run, not another independent opinion.

**Who reviews.** The review pool is every switched-on row marked Reviewer. It keeps reviewing when the switch Subagents, which stops new delegation, is off. My human must confirm each save that leaves agents but no reviewer; without a reviewer the main model alone looks over the work. Only in Cyber Pro may a review ask for an effort outside the room's range or replace a pinned one; it never replaces a level in the model's name.

An agent of the engine is called available only if the engine has confirmed exactly this program, model and account; Claude's window of a million tokens (`[1m]`) can still be unconfirmed.

**May helpers change files?** `OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS` is Off, On or Auto. With Off new helpers change no project. On does not widen Access. Auto follows Access: in Light it allows work in other projects but not on my own code (§6.3).

Code: `subagents_settings.js`, `agents_list_view.js`, `agent_reasoning_facets.js`, `config.py`.

### Settings save effects

`GET /api/settings` says for each setting when a change usually takes effect. Work that follows a role's model uses the new one from its next request, work given a named model keeps it, changed agents apply from the next task, and the switch Subagents applies at once, but only to new delegations. Otherwise running work as a rule keeps the settings it began with; a wake keeps its autonomy and budget. No save changes a request already sent.

Access and the main address, among others, wait for a restart. A new skills folder is loaded by the server at once but perhaps not by every worker, so this change needs a restart too. In Cyber Pro I may myself change the settings for Context, for review and for the Safety model while I work.

If two windows save the same secret under Other keys, the last write wins.

Code: `server_process.py`, `extension_reconcile_queue.py`.

### Host computer

This page says when the app starts and keeps running, from where it can be opened and with which password. On Windows it also prepares the computer for connections from my human's other computers (§12.1).

**Set up**, among other things, installs the OpenSSH server of Windows, opens it to home and work networks and adds the key that my human pastes; Windows asks at most once for administrator rights. If somebody else has configured a server there, its service, configuration and firewall rule are not touched. A server that it installed starts only after a check that it listens on port 22 alone and that Windows Firewall does not admit it from public networks; if this cannot be judged, it stays stopped. Other firewalls, later rules and address translation are outside this check.

**Accept connections from my other computers** is a separate switch, which also lets them send me letters, installs the command `ouroboros` and makes the app start at sign-in and run on without its window. Switching it off leaves the command and both settings as they are and does not cut off a computer that is already linked; my human removes that one on the page Circles, and its SSH key here.

**Approval.** A change runs only after my human has approved its preview, once and for the state it describes, in the native dialog of the desktop app. With a passkey added before, a browser can approve only changes to the SSH keys of an account without administrator rights and to the passkeys themselves. The passkey works only at the page's exact https host name and port. The first passkey is confirmed on the host computer; removing one also cancels its unused approvals.

**Undo setup** puts back what Set up recorded, except a firewall rule that was changed since; then the SSH key of a standard account can stay too; a server that Set up installed stays, stopped and turned off. If a script ran but left no result, its outcome is unknown: my human settles that before any further step with administrator rights begins.

Code: `settings_win_hosting.js`, `settings_win_hosting_passkeys.js`, `win_hosting_consent.py`, `win_hosting_passkeys.py`, `win_hosting_keys.py`.
