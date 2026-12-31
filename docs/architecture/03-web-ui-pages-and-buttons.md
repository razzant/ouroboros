# 3. Web UI Pages & Buttons

My human sees and steers me on one web page, in the desktop app, browsers, Docker, Telegram and on phones: Main, Projects, Circles, Files, Widgets, Dashboard (logs, costs) and Settings. It has no build step. What it shows, the host decides: where a message belongs, how a work ended and whether it still runs.

```
web/modules/ — the browser modules by what they do; my tool `query_code` gives the complete list (`module_map`)

Rooms and their feed (§3.1)
  chat_history.js, chat_history_reveal.js, chat_history_replay.js, chat_render_batch.js — read, find and draw history
  chat_reading_position.js, layout_batch.js, chat_row_sleep.js — keep the reader's place
  chat_row_placement.js, chat_preview.js, room_archive.js, welcome_preference.js, host_notice_text.js — helpers' words, a saved preview, messages to read only, the empty Main, notices
Replies, search and actions on a message
  chat_reply.js, chat_reply_quote.js, chat_reply_excerpt.js, chat_search*.js — quotes and search
  chat_row_receipts.js, chat_media_rows.js — saved addresses of rows and pictures
  chat_attachment_receipts.js — what of each file reached the answering model, live and on replay (DESIGN "Chat attachments")
  chat_relay_deck.js, earlier_words.js — notes between works; earlier messages in Main
  chat_row_menu.js, row_menu_gesture.js, message_actions.js — the menu of a row
  routing_receipt.js, text_fit.js — where a message went; fitting text
Writing
  composer.js, composer_model.js, chat_model_routes.js, composer_subagents.js, capsule_fit.js — the input and its choices
  swarm_presentation.js, window_file_drop.js, composer_paste.js — the label Swarm; dropped and pasted files
  contributions.js, composer_plus.js, composer_chips.js, host_modules.js, holds.js — what skills add; modules held after a crash
Voice
  media_capture.js — microphone, camera, shared screen
  speech_providers.js, voice_recorder.js, dictation.js, voice_controls.js, dictation_chooser.js, read_aloud.js — dictation and reading aloud
  conversation_controls.js — the live call (§13.1)
Works, questions and cards (§3.1)
  chat_decision.js, question_presentation.js, main_waiting.js — questions and what waits
  secret_hitl.js, panic_recovery.js, task_phase_chip.js — a secret's form; works held by a Panic; the phase
  work_portal.js, task_episodes.js, project_handoff.js, project_answer.js — a Project's work in Main
  task_map*.js, child_lineage.js, helper_words.js, tool_steps.js, helper_facts.js — the map of a tree, its teams, what each helper said and did last, its time, tokens and price
  chat_cards.js, card_components.js, card_frames.js — living cards and their apps
  project_reference.js, task_reference.js — links to a Project or a task
  project_activity.js, work_status.js, status_mark.js, room_work.js — marks and lists of works
  project_read_state.js, chat_header.js, consciousness_status.js, model_wait.js — what was read; Panic and Restart; Consciousness; a wait for a model
  delegated_activity.js, verification_presentation.js, task_activity_types.js — an outside agent's work; failed checks
  review_command.js, review_presentation.js, review_opinions.js, review_record_card.js, review_dom_patch.js, plan_record_presentation.js — reviews and plans
  harness_presentation.js, executor_card_facts.js — names of outside agents; who does a work
  acceptance_incident_presentation.js, project_create.js, project_pin.js — a note in old records; New Project; Pin
Pages
  dashboard.js, live_pages.js — the Dashboard and pages shared with Settings
  library_pages.js, library_reader.js, library_reader_text.js — private reading sheet, catalogue and document search
  logs.js, task_checkpoints.js, cancel_presentation.js, worker_sha_presentation.js — Logs
  costs*.js, cost_month.js, cost_levels.js, cost_project_days.js — Costs
  files.js, files_say.js — Files
  extensions_sheet.js, connections.js, service_*.js, section_levels.js, skills.js, skill_*.js — Extensions
  mcp_*.js — MCP servers
  widgets.js, widget_*.js, masonry.js — Widgets
Settings and accounts (§3.2)
  settings_ui.js, settings_home.js, settings_rows.js, settings_controls.js, settings_policy.js — the pages, search and saving
  settings_provider_cards.js, settings_catalog.js, settings_connections.js, *_preset.js, connection_*.js — providers and keys
  settings_secrets.js, settings_github_origin.js, settings_autostart.js — secrets, GitHub copy, autostart
  settings_local_model.js, local_model_status.js, settings_win_hosting.js, settings_win_hosting_passkeys.js — local model, Windows as a host
  settings_models.js, model_roles.js, model_role_values.js, model_chooser.js, model_routing.js, settings_model_rules.js, web_search_choice.js — models, roles, rules, web search
  subagents_settings.js, agent_reasoning_facets.js, subagent_status_primitives.js, route_editor_primitives.js — Agents
  harness_account*.js, account_resources.js, account_credits.js, harness_login_{cards,facts,observed,steps}.js, harness_profile_names.js, claudexor_status_store.js, claude_model_source.js — accounts of outside agents
First start (§2)
  onboarding_sheet.js, onboarding_way.js, onboarding_language_chip.js, onboarding_overlay.js, setup_restart.js — the sheet of setup, who thinks, the frame, its restart
  onboarding_signin.js, onboarding_agents_step.js, onboarding_key_check.js, onboarding_local_model.js, onboarding_starter_skills.js, onboarding_connection_card.js, qr_svg.js, onboarding_limits.js, onboarding_summary.js — its steps
Shared
  page_header.js, ui_interactions.js, scroll_fade.js, utils.js, ui_primitives.js — headers, dialogs, menus, helpers
  i18n.js, i18n_keys.js, i18n_phrases.js, i18n_locale.js, settings_language.js — translation of the interface
  layout.js, layers.js, keyboard_viewport.js, drawer_drag.js, host_telegram.js, telegram_reopen.js — wide or narrow; layers; keyboard; drawer; Telegram
  place_window.js, shell_motion.js, motion.js, room_retire.js, page_places.js — the window a page opens in over the room; moving between places
  page_icons.js, fluent_glyphs.js, segment_fill.js, ui_hint.js, toast.js, toast_geometry.js, api_client.js — icons, hints, notices; calls to my server
```

### SPA shape and host bridges

The page learns from the server what a press achieved; its own timers and lists prove nothing (§4).

**The language.** The interface is written in English, and `i18n.js` translates it on display from `state/i18n/<tag>.json`; a phrase without a translation stays English. My human's own wording of a phrase replaces any other (§10 invariant 29).

**The desktop app** gives the page a bridge, `window.pywebview.api`. It asks in a native dialog before Access is raised or automatic grants for reviewed skills are changed, before a skill gets a key or permission in Skills, before Consciousness is switched on again after a Panic and before a prepared Windows hosting change. It also saves files from my server and opens them, shows alerts and offers Panic, which needs no server. A chat's document opened in another program gets one lasting copy in `data/opened_files`; one my human changed is never cleaned up.

**In Telegram** the page comes through the bridge of the Telegram skill, which marks its requests (`X-Ouroboros-Telegram-MiniApp: 1`). The mark proves nobody's identity, but limits this surface: among other things, the bot's owner and its server cannot be changed from there, and setup refuses the token or code of a connection card. Only a marked request from this computer can prepare a message for Telegram's share dialog.

A live call goes on while its room or window is hidden, but dictation stops (§13.1).

Code: `web/app.js`, `i18n.js`, `i18n_memory.py`, `ui_translation.py`, `launcher.py` (the dialogs), `desktop_files.py`, `launcher_background.py`.

### Navigation and shared UI contracts

The sidebar gets a limited number of Projects from `/api/state`, always with pinned rooms and rooms that wait for my human; `project_catalog.js` pages older ones on demand. The width of the window decides between a wide and a narrow layout (DESIGN §10).

**What a restart of the app keeps.** Every `webview.start` passes `private_mode=False`, because pywebview's private mode erases the data of the page each time a window opens. On macOS the data also belongs to the identity of the app, so newer launcher code must keep that identity (§2).

**Dialogs.** Questions of the page as a rule go through `openConfirmDialog`. Cancel, the backdrop, Escape, Back and a newer dialog never confirm. The native `window.prompt`, `window.confirm` and `window.alert` are forbidden in `web/modules`: they block the page.

The Restart buttons warn, among other things, of an outside conversation that would be cut off; Restart in Updates sends its command without this dialog (§9). An unconnected page never sends such a press later, but a typed `/restart` can wait and be sent.

Code: `pages.js`, `projects_nav.js`, `project_catalog.js`, `panel_widths.js`, `layout.js`, `web/style.css`, `web/ui.css` (design tokens); `launcher_window_chrome.py`, `launcher_appearance.py`; `confirm_dialog.js`, `layers.js`, `ui_interactions.js`; `chat_activity.js` (Restart); `api_types.js`, `ui_helpers.js`, `desktop_shell.js`, `chat_markdown.js`.

### Theme, frames and alerts

My human chooses Light, Dark or System, and only that choice decides the base theme. As a rule a cookie named after the installation keeps the choice, so it survives a change of port. A skill's frame gets neither my design tokens nor this choice unasked, only a light or dark colour scheme.

Adding or removing a module's stylesheet repaints charts, diagrams and app cards. The page saves URLs only on exit to leave room for edits. The next load waits up to a second before paint, skipping held modules (`?hold=all` skips all).

One subscription for the whole page raises the alerts. It hears only live messages, so neither history nor a reconnect raises one. The desktop app offers each alert to the system first; if the system certainly did not take it, the page shows it. An accepted alert does not prove that it was shown, because macOS can accept one that it hides.

Code: `web/theme.js`, `web/early_looks.js`, `theme_palette.js`, `host_modules.js`, `notifications.js`, `web/app.js`.

### Files

Files shows one root folder, `OUROBOROS_FILE_BROWSER_DEFAULT` or else the home folder; from another computer it works only if the setting is filled in, but through the Telegram bridge always (§4). My human can view pictures, text and, in a sandbox, PDFs, edit text, and create, copy, move, download and delete. Files are uploaded only by dropping them on the page. **Open externally** opens the file itself, not a copy.

Save is offered for a new draft and for a text that was read whole and exactly as UTF-8. If the file has changed since, the server refuses and the page asks before replacing it. While a work of mine runs, and once after it, the page keeps an open file up to date, but never touches a draft. The server decides which paths may be reached and refuses some protected files even to my human (§4 "Routes: files and uploads").

Code: `files.js`, `files_say.js`.

### Extensions and Widgets

**Extensions** in Settings is one sheet of what I am connected to. A service is one row there: the skills and MCP servers that name it in their `destination`, or belong to such a skill, with its sign-ins and its chats; nothing joins by a title alone. Its page switches all of them off and on, one part after another. The skills have a page of their own beside *Browse*, which shows a saved catalog and live registries and leads to Sources; the row *All MCP servers* leads to their list. Install checks that a catalog's release is still the one on the card and refuses files that do not match its digest; a registry gives none. Why an MCP server does not work is judged once, from its status, so its page, the list and Ouroboros's card in Settings show the same cause and the same button.

Merge, Replace and Keep (answers to a skill's update), Skip review, a grant of access and the deletion of a skill made here apply only to the exact files that were shown; if these have changed, the server refuses. So does my page's switch when it turns a skill on, and its Uninstall, which is sent when its notice leaves, so `Undo` on that notice sends nothing; from elsewhere both may name only the skill, and Repair also its folder (CLIENT_CONTRACT §11–12). Changes to skills wait in a queue; a later Off from my human wins over a waiting turn-on, not over an installation and its grants.

Code: `extensions_sheet.js`, `connections.js` (which parts are one service), `service_switch.js`, `skills.js`, `mcp_recovery.js`, `host_modules.js` (held page modules).

#### Widgets page

The board shows live widgets of skills and pinned cards; reading its list starts nothing. A widget's page or script runs in a frame that never gets `allow-same-origin`, so it cannot itself reach my page or its session.

A widget that the page draws itself always starts when shown. For a widget in a frame, the first of these that applies decides if it starts: my human stopped this copy on this device; the page did not survive the widget's last start; my human's saved choice; the author's `render.start`. Without any, it waits for Start. The first two keep it off until Start, Auto or Keep running is chosen; new files of the widget also end the second. Leaving the board ends a widget unless it is set to keep running. The widget **Beautiful Context** opens a report of a request to the model, as the host prepared it.

Code: `widget_card.js` (starting), `widget_list.js`, `widget_job.js`, `widget_module.js`, `masonry.js`, `extension_ui_validation.py`; `context_attempt_reader.py`, `context_report_archive.py`. Rules: WIDGET_HOST_PROTOCOL.

#### Declarative widgets

A skill can describe a widget from the parts in CREATING_SKILLS instead of programming it. What a widget draws from live events never contains active controls, so events cannot slip in unvalidated ones.

In a message, copies of one widget card share the latest edits to each field (never passwords) and each part’s answer and job until reload. A changed declaration keeps only compatible fields. Another widget or `input` starts clean.

Code: `card_components.js`, `widgets.js`, `widget_memory.js`.

#### Module widget bridge

With `entry_type: module` a widget's script is a real module with a finite list of `assets`, captured in one step, so versions never mix. A **lease** is an address with a token through which a frame reads its files or the skill's own routes, by GET and HEAD and without needing cookies. Whoever copies such an address can read with it while the lease lasts. The policy of a module's frame allows no other connection, but cannot stop a navigation; a page from a skill's route keeps the policy of its skill. A widget in a message receives the card’s optional `input` only over its own verified channel, so another card of the same tab can open a different object (WIDGET_HOST_PROTOCOL §9).

Code: `gateway/widget_assets.py`, `widget_assets.js`, `widget_frame_bridge.js`, `widget_frame.js`.

#### Author UI kit

Authors can build with the installed `web/ui.css` and `ui_primitives.js` (`server_web.py`, DESIGN §8).

#### Out-of-process extension responses

The answer of a skill's route that runs in its own process is streamed. The size of a chunk and the time of cleanup are limited, the duration is not.

Code: `extension_route_stream.py`, `runtime_limits.py`.

### Circles

Circles manages the outside conversations that are connected to me (§12.1) and the links to my human's other installations.

Code: `circles.js`, `place_connect.js`, `connector_places.js`, `place_history.js`, `peer_intro.js`, `own_ouroboroses.js`, `peer_links_api.js`, `peer_letter_card.js`.

### Dashboard

Consciousness, Evolution, Costs, Updates and Storage also open from Settings.

**Consciousness** shows its state and up to 50 wakes (§6.13) of the last 48 hours that called a model. A held wake offers Stop now and Resume or, after its deadline, Close instead; while a wake of my own clock is held, the clock starts no other.

**Logs** joins live rows with the last 150 of each log; older rows are in the files or, for progress, in `state/dialog.sqlite`. Clear empties only the view.

**Library** opens over Logs, leaving the full window available to the text instead of nesting a second sidebar. Context reads a selected saved request (§4, MODEL_SEND_OBSERVABILITY); the separate Windows window and Beautiful Context widget keep their existing sources. Memory offers the running Constitution, Identity, World, Scratchpad, global knowledge including archived notes, and Chronicle publication history. People collects `people/` and person-typed notes from anywhere on that shelf. Chronicle shows individual records with their decisions and corrections; it does not reconstruct the selected story or validate the sources of a retelling. Neither library reads even titles until its own warning is accepted. Leaving clears the view. See CLIENT_CONTRACT §5.

**Activity** shows the queue, what tasks left running, and schedules. It follows the queue by itself while something of mine works. A partial answer does not mean idle.

**Costs** shows confirmed and estimated spend, what is reserved and calls without a price. It names the groups, such as Agents or Web search, whose spending the limits cannot fully count. While my human has a limit for each month, the page opens on that month: its money and when it starts over. Everything else stands a level further, in Full breakdown, where a door or a search row that names one of its settings lands. A new total budget or monthly limit applies at once; a new limit per task, which covers its helpers, applies only to tasks started afterwards; a Continue keeps the limit of its work, and a lower new one holds for it too. It counts the work that waits for that month's money and goes on by itself. Raising any other limit resumes no held wake.

**Storage** lists what can go, and *Remove* deletes the items chosen in this ordinary list, after checking each again; what it could not delete is named, and only what already lay in the trash is tried again. Stop asks the removal to end and brings nothing back. Two other choices accept a loss, so only my human can make them, not my tool `free_storage`: discarding something by hand, and the saved groups, kinds of saved work that are never removed automatically.

**Evolution.** Stop campaign cancels the cycles and, once none is alive, closes the campaign for good. Start is disabled while Access is Light (§6.13).

Code: `live_pages.js`; `consciousness_dashboard.js`, `consciousness_held_wake.js`; `logs.js`, `log_events.js`, `logs_raw.js`; `activity.js`, `activity_clock.js`, `activity_watch.js`; `costs.js`, `cost_levels.js`, `limit_words.js`; `storage.js`, `storage_free.js`, `storage_removers.js`; `evolution_history.py`.

#### Updates

A failed or missing check is never shown as "no update". My own commits and changed files are a caution beside Update and do not take it away.

**Describe this update** starts at most one Main task. Update shows effects on work, engine and data. Failed or unknown checks never block it or count as passed. Git sets edits aside and restores them after a healthy restart; conflicts on return stay in the stash. When commits conflict, patch matches (ignoring whitespace) or the same title and author time may predate reverts. Choose a reviewed merge (both tasks use model calls) or confirm Replace separately for the same commits. Replace drops local work from the checkout (§2).

**Going back.** If the last attempt to update was applied, Restore previous version returns to the version before it; Recovery also restores recent commits and tagged versions. Save recovery point moves the branch `ouroboros-stable` to the last commit of the working branch. If that branch cannot be imported, a start as a rule falls back to it; a successful start of a clean checkout moves it too (§8). An installation managed by an administrator offers neither Update nor Recovery.

Code: `updates.js`, `update_status.js`, `update_announcement.js`, `update_letter_view.js`, `update_impact.py`, `gateway/update_progress.py`, `update_generation_facts.py`, `git_observation.py`.
