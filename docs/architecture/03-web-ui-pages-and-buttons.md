# 3. Web UI Pages & Buttons

I serve one page to app, browsers, Telegram and phones; the server decides what is true.

Where a message belongs, how a work ended, whether it still lives and what a press achieved, the page learns from the server. Its own text, timers and lists prove nothing.

```
web/modules/ — the browser modules by what they do; my tool `query_code` gives the complete list (`module_map`). Chat: §3.1. Settings: §3.2. General words (room, work, helper, Main, Project, Panic): §10.

Rooms and their feed (§3.1)
  chat_history.js, chat_history_reveal.js, chat_history_replay.js — reading pages of history, finding a row in them, drawing them again
  chat_reading_position.js, layout_batch.js, chat_row_sleep.js — keeping the text in place while somebody reads; reading the layout in one batch; rows out of view keep their size
  chat_row_placement.js — which words of a helper go into its card and which notices are shown separately
  chat_preview.js, room_archive.js — a saved preview while a room loads; saved messages, to read only, while the list of Projects cannot be read
  chat_render_batch.js — drawing many keyed lines at once and marking gaps
  welcome_preference.js, host_notice_text.js — the empty Main (`welcome`); the host's own notices in the reader's language (`host_notice.py`), old ones without the pictures at their start
Replies, search and actions on a message (DESIGN "Replies")
  chat_reply.js, chat_reply_quote.js, chat_reply_excerpt.js — quoting a row, showing the quote, quoting selected words
  chat_row_receipts.js, chat_media_rows.js — the saved address of a row, and of a picture
  chat_search*.js — search in a room
  chat_relay_deck.js, earlier_words.js — notes between works as cards and stacks; a work's earlier messages folded into lines in Main
  chat_row_menu.js, row_menu_gesture.js, message_actions.js — the menu of a row, how it is opened, its actions
  routing_receipt.js, text_fit.js — where a message was routed; text that fits its width
Writing
  composer.js, composer_model.js, chat_model_routes.js, composer_subagents.js, capsule_fit.js — the composer and the choices above its field
  swarm_presentation.js, window_file_drop.js — the label Swarm (many helpers at once) and its receipt; files dragged over the window
  contributions.js, composer_plus.js, composer_chips.js, host_modules.js, holds.js — what skills add: items under "+", chips, page modules, and the record of modules, widgets and app cards that are not started again by themselves after they froze or crashed the page (CLIENT_CONTRACT §11; DESIGN "Skills in the page")
Voice
  media_capture.js — the one place that hands out the microphone, the camera and a shared screen, changes the device and releases them
  speech_providers.js, voice_recorder.js, dictation.js — the engines that turn speech into text or read text aloud, recording (Opus, AAC, WAV), dictation that can be cancelled, its words in the draft
  voice_controls.js, dictation_chooser.js, read_aloud.js — the dictation button, "+" → Add dictation…, Read aloud (DESIGN "Voice controls")
  conversation_controls.js — the live call beside the composer (§13.1)
Works, questions and cards (§3.1)
  chat_decision.js, question_presentation.js, main_waiting.js — questions and decisions, their wording, the counter of what waits
  secret_hitl.js, panic_recovery.js, task_phase_chip.js — the form for a secret, works that a Panic holds, the phase on a card
  work_portal.js, task_episodes.js, project_handoff.js — a work's card in Main that leads to its Project, the works that Continue started after it, the receipt that a work was moved to a Project
  project_answer.js — rows about Projects in Main with the folded answer
  task_map*.js — the map of a tree and the Team list (DESIGN §5)
  chat_cards.js, card_components.js, card_frames.js — cards that update while shown ("living cards") and the sandboxed frames of their apps (CLIENT_CONTRACT §5)
  project_reference.js, task_reference.js — the one way to a Project from any place of the page, and from a page to the card of a task (DESIGN)
  project_activity.js, work_status.js, status_mark.js — the marks and words for rooms, from the server's `rooms` and `works`
  room_work.js, project_read_state.js, chat_header.js, consciousness_status.js — the list of works under the header, what was read, Panic and Restart, the mark that shows whether Consciousness, my running without being asked (§6), is on, and the panel ("shade") it opens
  model_wait.js — what my human can do when a work waits for its model (§6)
  delegated_activity.js, verification_presentation.js, task_activity_types.js — what an outside agent does (§6); failed checks, live and from history (`ToolVerificationFact`, §6.1)
  review_command.js — `/review`
  review_presentation.js, review_opinions.js, review_record_card.js, review_dom_patch.js, plan_record_presentation.js — reviews and plans on a card, to read only
  harness_presentation.js, executor_card_facts.js — the only place that gives outside coding agents ("harnesses") their names and marks; who carries out a work
  acceptance_incident_presentation.js — the note about a failed preparation of evidence in an old record, to read only; nothing writes one now
  project_create.js — the New Project dialog
Pages
  dashboard.js, live_pages.js — the Dashboard, and pages it shares with Settings
  logs.js, task_checkpoints.js, cancel_presentation.js, worker_sha_presentation.js — Logs, checkpoints, how a Stop went, which code a worker runs
  costs*.js, cost_project_days.js — Costs, and days by room
  files.js, files_say.js — Files, and its status lines
  extensions.js, section_levels.js, skills.js, skill_*.js — Extensions: skills, their cards and publishing
  mcp_settings.js, mcp_header_fields.js, mcp_import_dialog.js, mcp_receipts.js, mcp_recovery.js — MCP servers in Extensions: editing, importing, recovering
  widgets.js, widget_*.js, masonry.js — the Widgets board, its frames and its columns
Settings and accounts (§3.2)
  settings_ui.js, settings_home.js, settings_rows.js, settings_controls.js, settings_policy.js — the pages, the searchable home, the rows, how they save, which settings a deployment prescribes
  settings_provider_cards.js, settings_catalog.js, settings_connections.js, *_preset.js, connection_*.js — providers, their models, keys and ready-made forms
  settings_secrets.js, settings_github_origin.js, settings_autostart.js — secrets, the GitHub copy of my code, starting with the computer
  settings_local_model.js, local_model_status.js — the local model; its status is shared with setup
  settings_win_hosting.js, settings_win_hosting_passkeys.js — preparing a Windows computer for connections from other computers
  settings_models.js, model_roles.js, model_role_values.js, model_chooser.js — models, roles and web search
  model_routing.js, settings_model_rules.js — which model opens a work, my human's rules, models for tools of skills
  subagents_settings.js, agent_reasoning_facets.js, subagent_status_primitives.js, route_editor_primitives.js — agents for work and review
  harness_account*.js, account_resources.js, account_credits.js, harness_login_{cards,facts,observed,steps}.js, harness_profile_names.js, claudexor_status_store.js, claude_model_source.js — accounts of outside coding agents, their quota, their sign-in
First start (§2)
  onboarding_agents_step.js, onboarding_starter_skills.js, onboarding_summary.js, onboarding_connection_card.js, qr_svg.js — steps of setup, the connection card and its QR code
  onboarding_overlay.js — the sandbox of the setup frame, the one place that sets it
Shared
  page_header.js, ui_interactions.js, scroll_fade.js, utils.js — headers and tabs, dialogs and menus, the fade at an edge, small helpers ("Navigation and shared UI contracts")
  i18n.js, settings_language.js — translating the interface and nothing else: no messages, logs, code or names
```

### SPA shape and host bridges

`web/app.js` switches between pages, Projects and the phone's drawer. Each view in `web/modules/` draws itself and returns a function that ends everything it started (DEVELOPMENT "UI resources carry a disposer"). On Linux without the desktop window the page opens in my human's browser. Rooms and pages work the same there; only what the bridge below offers is missing. The browser is theirs, so I never close it (§1).

All rooms share one WebSocket; durable facts are read over HTTP (§4). A page can outlive the server it came from, so `utils.loadVersion` reads the version from `/api/health` at the start and at each opening of the socket.

**The language.** The interface is written in English, and `i18n.js` translates it when it is shown. An interface in another language reads the translations of this installation from `state/i18n/<tag>.json`. An English interface reads only `en.json` in the same folder, which holds only my human's own wordings. A phrase without a translation stays English. `ouroboros/i18n_memory.py` keeps these files and `ouroboros/ui_translation.py` makes the translations (§10 invariant 29).

**The desktop app** gives the page a bridge, `window.pywebview.api`. Its class `MainApi` (`launcher.py`) asks in a native dialog before Access, the limit of what I may change (§6.1), is changed, before automatic grants for reviewed skills are switched on or off, before a skill gets a key or a permission, before Consciousness is switched on again after a Panic, and before a prepared change of the Windows hosting. It opens the logs folder, also from the page that the desktop app shows while my server is stopped (`open_logs_folder()`). It saves and opens files and opens web addresses (`download_file_to_downloads`, `open_file_with_default_app`, `save_bytes_to_downloads`, `open_external_url`). The file helpers accept only addresses of my own server under `/api/files/download`, `/api/extensions/...` and `/api/tasks/...`.

Its base class `DesktopApi` (`ouroboros/launcher_background.py`) adds Panic, which needs no server (`panic_stop`), facts about the app (`shell_info`), alerts (`request_attention`, `notify_owner`, `request_native_notifications`, `show_native_notification`, through `desktop_notifications.py`), the look and size (`set_native_appearance`, `set_interface_size`) and a separate local window for a report (`open_local_context_report`, which answers only whether the window opened).

**In Telegram** the page comes through the Telegram skill's bridge, which marks its requests with `X-Ouroboros-Telegram-MiniApp: 1`, and `server_web.make_index_page` then adds Telegram's script to the page. The mark proves nobody's identity. It does limit what this surface may do: the bot's owner and its Bot API server cannot be changed from there, and setup does not accept the token or code of a connection card. A message can be prepared for Telegram's share dialog only by a request that carries the mark and comes from this computer.

**Live calls** come from the skill `live_conversation` (§13.1, DESIGN "Voice controls"). Once my human has switched Calls (beta) on and the model catalog has a model for them, it shows Talk in place of Send while the composer is empty, except in Telegram. It also manages the local devices. Which calls are offered, and whether the model that speaks may see pictures, depends on the server's catalogs and grants. A call continues while its room or window is hidden, whereas dictation stops when that happens. A call ends on End, Stop or Panic, when the page is closed, when the microphone is lost, when Calls are switched off or when the skill is unloaded. If the camera or a shared screen is lost, only that share ends, and a failed settings read ends nothing. In a call I greet once. The connection is renewed at a quiet moment, and the languages of my human and of guests are recorded. The call ends after my goodbye has been played. For these steps I use tools that exist only in the call.

### Navigation and shared UI contracts

**Theme.** My human chooses Light, Dark or System, and only that stored choice decides the palette. `web/theme.js` reads it before any stylesheet loads, so the page never flashes in the wrong colours. The built-in interface keeps the choice in a cookie named after this installation (`server_web.appearance_scope`), which survives a change of port. While that cookie is absent, an older choice that the browser stored for this address (`ouroboros.theme`) is taken over once. The older store stays in use where there is no such cookie: in the Telegram Mini App, in an interface served from a directory of my human's own, before the installation has an identity, and in a browser that refuses cookies.

System follows Telegram's own scheme inside the Mini App and `prefers-color-scheme` elsewhere. The control (`[data-theme-control]`) is not part of the settings form: it has no `s-` field and sends nothing to the server. Charts and other mounted views listen for `ouro:theme-changed`, which fires only when the painted palette changes. A move from Dark to System on a dark computer fires nothing.

**The window around the page.** On macOS Light and Dark force the window's appearance, and System leaves it to the Mac. `launcher_window_chrome.py` does this. It also reads the page's `ouroboros-window-chrome` meta tag, with which a page asks to run under a transparent title bar, and reports how much space that bar takes in `data-window-chrome` and `--window-chrome-*` (CLIENT_CONTRACT §2). On Windows only the light or dark tint of the caption follows the palette, and High Contrast switches the tint off. Calls to `set_native_appearance` can arrive out of order, so `launcher_appearance.py` keeps the one from the page that was loaded last and, within a page, the one with the highest sequence number. How the caption tint looks on Windows 10 has not been verified. `fit_to_work_area` lets a window on Windows open no larger than the usable screen.

**What a restart of the app keeps.** Every `webview.start` passes `private_mode=False`, because pywebview's private mode erases the data of the page, such as the theme, each time a window opens. On macOS that data also belongs to the identity of the running app, so when the app hands over to newer launcher code, the identity must stay the same (§2). Data saved under an older plain Python launcher is left alone and never merged with the app's. Whether the data survives on Windows has not been verified.

**Frames.** The frame of a skill gets neither my design tokens nor my human's theme choice, only the light or dark colour scheme of my page. A module frame, and a route page that loads the bridge, can ask it for the current theme, and `render.appearance` records what its author intends (CREATING_SKILLS).

**Notifications.** A closed room hears nothing, so `notifications.js` holds one socket subscription for the whole page, outside the rooms. It hears only live messages of the socket, so neither history nor a reconnect raises an alert (DESIGN §9). A frame's facts about the start and end of work, and its `system_type`, decide what kind of event it is. A frame with a chat number of zero or below is traffic of my own and raises no alert. Any other frame counts as Main's unless it is stamped for a Project or its chat is a known Project's (`mainThreadAccepts`). When it is stamped for a room the page has not learned yet, `app.js` reads the state once (`onUnknownRoom`) and the frame is tried once more.

A click on an alert finds the Project in the full registry. It never guesses from the size of the chat's number and does not rely on the sidebar, which shows only some rooms. If the lookup fails, the view stays where it is and the page says so. A notice about a message from a chat that is part of Main, such as my human's private Telegram chat, opens Main.

The desktop app offers each alert to the system first. Before that the page reads `shell_info().native_notifications` afresh, because macOS can accept an alert that it will not show. If permission is missing, or the system did not take the alert, it appears in the page instead. So an accepted alert does not prove that it was shown, and an alert whose delivery is unknown may still appear. In both cases the page plays no sound of its own. It plays my soft tone only when the system definitely failed to take the alert and a fresh read then shows that both permission and sound are on. Each client has its own volume and its own Preview for this tone.

**Places.** `pages.js` registers the places of the interface: Main, Circles, Files, Extensions, Widgets, Dashboard and Settings. Extensions has no row of its own in the sidebar and opens from Settings. `syncNavigationState()` in `web/app.js` paints the open page, the open Project and the drawer together, so two places never look chosen at once. The widths of the sidebar and the Project panel belong to the installation, not to the device: `panel_widths.js` saves them through `/api/ui/preferences`. A `#<page>` in the address is read once at the start and never written, because the desktop window has no address bar and Telegram loads `/`.

Projects are listed in the sidebar, the one `<nav>` that leads between places (`projects_nav.js`). `/api/state` sends a limited number of them, but pinned rooms and rooms that wait for my human are kept beyond that limit. Older rooms are loaded on demand with `GET /api/projects?all=1`. `PROJECT_NAME_MAX` limits the length of a name. A room that is being deleted closes at once and cannot be opened from the sidebar unless the registry shows it active again.

**Layout.** `web/theme.js` chooses between a wide and a narrow layout by the width of the window, and other modules read the choice through `layout.js`. In the wide layout `style.css` puts Main in the second of two grid columns (track 2 of 2), beside the sidebar. With a mouse an open Project lies over Main as a panel; where a finger is the main input it fills Main's track. In the narrow layout there is one column, Main takes track 1, the sidebar becomes a drawer and a Project fills the content area. The behaviour is in DESIGN §10 and the code in these modules:
- `layers.js`: what lies over a page and how Escape, Back or a close control dismisses it.
- `host_telegram.js`: Telegram's header, Back button and safe areas.
- `keyboard_viewport.js`: fitting a room above the on-screen keyboard.
- `drawer_drag.js`: the drawer that follows a finger.
- `shell_motion.js`: the motion from one place to another.
- `motion.js`: when a motion has ended, and whether my human asked for less motion.
- `room_retire.js`: keeping a room that my human has left, whole but inactive, until they return.
- `page_places.js`: the scroll positions of what is hidden.

**Shared modules.** Their look is in [DESIGN](../DESIGN.md) §4 and §10, their meaning in [CLIENT_CONTRACT](../CLIENT_CONTRACT.md).

*Parts of every page:*
- `web/ui.css`: the design tokens and the shared parts.
- `theme_palette.js`: repaints mounted charts from the `--chart-*` tokens and keeps the data and options their caller set.
- `page_header.js`: page headers, tabs and segmented fields.
- `page_icons.js`: the helpers that draw icons on a 20×20 canvas; `fluent_glyphs.js` holds their paths, copied from the Iconify `fluent` set.
- `segment_fill.js`: the fill that travels to the chosen option of a strip.
- `ui_interactions.js`: focus and key handling for dialogs, menus and popovers, and the Send key. Each binding returns the function that removes it. In a popup that scrolls, the body carries the fade, not the shell.
- `ui_hint.js`: the floating hint of a control (DESIGN "Hints").
- `status_mark.js`: the marks that show what a work or a room is doing.
- `row_menu_gesture.js`: a long press, a right-click or a key that opens the menu of a row, such as a Project's.
- `gesture_tail.js`: swallows the click that a browser may still send after a swipe, a drag or a long press (DESIGN §10).
- `toast.js`: short notices (DESIGN §4).

*Calls, host and skills:*
- `api_client.js`: the calls to my server.
- `api_types.js`: the limits that the page shares with the server and the version of the release, which is kept in this file for older updaters. `place_contract_types.js` and `task_activity_types.js`: the types that only the client describes, in JSDoc (§11.1).
- `ui_primitives.js`: safe form fields, escaping, and helpers for tones and statuses.
- `ui_helpers.js`: action rows under System messages, the clipboard, finding the bridge to the desktop app (`shellBridgeApi`), also from the setup frame, and fallbacks for a desktop app that is too old to have a method (§2).
- `desktop_shell.js`: what the desktop app says of itself in `shell_info()`. It keeps the installed version apart from the loaded one, and a failed read never means that something is unsupported.
- `interface_size.js`: the size of the interface, through `ouroInterfaceSize` and, on a touch screen, `ouroViewportScale`.
- `client_surface.js`: raw facts about the window a message was sent from. It names no device type.
- `skill_card_renderer.js`: the cards of installed skills.
- `skill_presentation.js`: words and markup that all Skills pages share.
- `skill_sign_in.js`: signing in to the services a skill declares.

*Reading and evidence:*
- `chat_markdown.js`: sanitized Markdown with KaTeX, Mermaid and charts, from text that `chat_markdown_source.js` prepares. The libraries are listed in `web/vendor/VENDOR-MANIFEST.md`.
- `selection_lifecycle.js`: keeps selected text through a repaint, delays redrawing the selected text until the selection is released, and clears a stale selection on a press of a mouse or another fine pointer. A selection made by touch and a selection still in use are left to the browser.
- `document_reader.js`: reads at most `DOCUMENT_READER_MAX_BYTES` of a document within `DOCUMENT_READER_TIMEOUT_MS` (DESIGN §5 "Document reading").
- `effort_evidence.js`: the reasoning effort that was asked for, the one that was sent, and the one the model reported. A report that did not come is shown as unknown.

*A settled task and its controls:*
- `settled_card.js`: `syncSettledItems` updates the Files, Continue, model handover (`model_handover.js`) and review (`review_gate_card.js`) parts of a card from one task detail.
- `result_files.js`: the Files row. Files from earlier copies are listed one by one, even if the ZIP of their folder cannot be built. When the newest saved copy is missing, the row says so and puts them first. A file whose POSIX name is not valid text is shown without a link, and a question shows only the materials that have an address.
- `history_retention.js`: how far the history of a task has been saved, for Chat and Logs. A storage problem is shown on the card; ordinary saving stays in the details and never changes the outcome of the task.
- `task_continue.js`: Continue, as the host's `continuation_offer` allows it (§6). Each task has one stored nonce, so a retry cannot start a second successor. After `hard_limit_reached` there is no Continue, so no press can buy another model call.
- `task_control_menu.js`: the controls of a work, for Chat and Activity alike. **Wrap up** asks for a final answer and then stops, **Hurry up** asks the work to finish soon, **Pause** holds it until **Resume**, **Stop now** ends it at once, **Stop earlier attempt** ends helpers that an earlier attempt still owns, and **Close** ends saved work whose deadline has passed.

**Task controls.** For a work that the server lists, the page offers only the controls listed with it. `task_control_menu.js` holds their endpoints and the stop policy, and shows a refusal in the server's words. A press repeated after a lost answer carries the same id, so it stays one action: Hurry up and Pause send it as `request_id`, Wrap up and the Stops as `stop_action_id`. Only a root can be paused, and its helpers with it. The Pause keeps its id while the answer is uncertain or says `latch_pending` (saved, not yet in force), until the Pause is confirmed or a Resume is accepted.

The page marks work that Close can end as `Deadline expired` (`ouroboros/gateway/task_close.py`). Close is sent and retried with the `close_expired` token of its offer, never with the id of a Stop, and it has nothing to do with Panic (§9).

**Dialogs.** Browser dialogs go through `confirm_dialog.js::openConfirmDialog`. A confirmation returns true or false, a dialog with a field returns `{confirmed, value}`, and an alert has one button. Cancel, a press on the backdrop, Escape and a newer dialog never confirm. The native `window.prompt`, `window.confirm` and `window.alert` are forbidden in `web/modules`: each shell draws them differently, they block the page, and in the macOS app `prompt` silently returns nothing.

The Restart buttons in the header, in Settings, on the Consciousness page and beside a failed start share `chat_activity.js::confirmAndSendRestart`. It reads `/api/state` afresh and asks for confirmation in one dialog, which warns of a Pause that is not in force yet, of a conversation in an outside chat that would be cut off, and of a state it could not read. Then it sends `/restart` with `queue:false`, so a disconnected page does not send it later (§9). Restart in Updates sends its command without this dialog.

**Choosing a model.** `model_chooser.js` suggests models but keeps the field editable, so an unknown id can stay or be typed. Its list and the live list of model sources share one way of placing a popup. In the model editors some choices from a fixed set, such as the account, are native selects.

### Files

Files shows the folders and files under one root folder, the one in the setting `OUROBOROS_FILE_BROWSER_DEFAULT` or, if that is empty, the home folder. From another computer Files works only if the setting is filled in (§4). My human can view pictures, text and, in a sandbox, PDFs. They can edit text, upload and download files, and create, copy, move and delete files and whole folders. For a file that the page cannot show, it says so and offers to download it or to open it outside. Downloading works the same way on the desktop and on the web. **Open externally** hands a copy saved in Downloads to the default program, which needs the desktop app; in a plain browser the same button downloads the file. On a narrow page an open file covers the list as a layer.

Save is offered for a new draft and for text that was loaded completely. The page asks before unsaved changes would be lost: when my human selects another file or folder, starts a new file, uploads, pastes, deletes or closes the page. A draft survives a visit to another page. `files_say.js` writes the status lines from fixed templates, so they can be retranslated while names and error texts stay as they are (CLIENT_CONTRACT §10). Only the server decides which paths may be reached (§4 "Routes: files and uploads"); it also refuses some files inside the root, for my human as well: the settings, secrets and permissions of skills, which have their own controls, the notes that say where a skill came from, and packages that a deployment requires.

### Extensions and Widgets

**Extensions** (`extensions.js`, the place `skills`) holds four views: Skills, MCP servers, Browse and Sources. A link in the chat opens an MCP server by its id. For such a server the page reports the sign-in and the listing of tools as two separate results, whichever way my human returns from the sign-in (`mcp_recovery.js`), because a server can accept the sign-in and still show no tools.

*Skills* (`skills.js`) joins the list of installed skills with the state of the change queue. If a read fails, the list stays, and details that arrive later leave buttons and focus alone. If my human switches a skill off while a change is still queued, the server makes sure that Off wins. *Sources* is read separately. Facts about a page module that failed or was held back are shared by the cards, the list of skills that need something from my human (*Needs you*) and *Browse* (`host_modules.pageModuleFacts()`), and a held module can be started only while page modules are running (`startHeldModule`). *Browse* shows a saved catalog, while Install checks that the release is still the one on the card and refuses files that do not match its digest. An installed copy keeps the review it was installed with. *Sources* shows health and trust separately. When a read fails there, the head of the list says so and the sources from the last good read stay. The search for secrets before a publication (Betterleaks) never runs while a list is loaded. Merge, Replace, Keep, Skip review, a grant of access and the deletion of a skill made here apply only to the exact files that were shown; if these have changed, the server refuses. Enable, Uninstall and Repair name only the skill (§13, CLIENT_CONTRACT §11–12).

*Links that leave the page.* For a link marked as external, `i18n.js` looks up a translation under two labels: the current one and the older one that ended in a typed `↗`. This also works for a label inside a sentence with numbered placeholders. Among translations, my human's own wording wins over an imported one, and an imported one over a generated one; at a tie the current label wins. The drawn arrow replaces a typed one at the edge of a label, never one inside the words. No other text is looked up under a second form.

**Circles** (`circles.js`) manages places. Here a place is an outside conversation that is connected to me (§12.1), not a location in the interface. `place_connect.js` adds one, and `connector_places.js` opens them from a skill's card. Links to my human's other installations are made and renewed there (`peer_intro.js` with **SSH name**, `own_ouroboroses.js` with **Reconnect**, `peer_links_api.js`), and `peer_letter_card.js` shows a letter that one of my works wrote to another installation, with its state and the answer, in the room of that work (CLIENT_CONTRACT §5). `consciousness_api.readPlaceConnector` rejects a connector's answer if it concerns another account; while a place is being added, no account has been chosen yet, so all accounts of the connector are read. For my human's own Telegram bot a mismatch with a known reason is shown, so that the page can say that the bot has changed. `place_history.js` pages through the conversation in its original language (§12.1) and through the rooms of works that came from it. Retry continues from the same position. If the saved history has changed since the last page, it is read again from the newest messages, and the page says so. Back and Escape keep drafts, status, open sections and focus, and closing aborts the reads (DESIGN "Circles", CLIENT_CONTRACT §11).

#### Widgets page

The board shows the live widgets of skills and the cards that were pinned. It reads `GET /api/widgets`, which starts nothing. A skill's widget comes with a `revision`, which stands for its files, and a `generation`, which changes each time the skill is loaded; a pinned card has only the `revision` of the card. The board, Costs and the cards in the chat read the list again when something about a skill changes, after a reconnect and on Retry; there is no polling (`widget_list.js`, `widget_job.js`). An unchanged card keeps its frame, a changed one is stopped before it is mounted again, and if a read fails, the last good list stays.

`widget_module.js` runs a widget's page or script in a frame without an origin: `allow-scripts allow-pointer-lock allow-downloads` and never `allow-same-origin`, so it cannot reach my page or its session. `extension_ui_validation.py` checks the sizes a widget declares. `masonry.js` moves and resizes the cards without moving a frame in the document, because that would reload it. If a widget is set to keep running (`retain`), `style.css` hides its frame without removing it from the layout, where that is possible. Order, sizes and my human's start choices are stored with the preferences.

**When a widget starts** (`widget_card.js`): a widget in a frame stays off if my human stopped it on this device, until they press Start, and if the page did not survive its last start, until they press Start or its files change. Otherwise my human's choice decides, then the author's `render.start`, and without either it waits for Start. It starts when its card is put on a visible board, if that choice says so. A widget that the page draws itself always starts when it is shown. A widget with `render.page: costs` also runs on Costs, in the same order (`widget_order`), as a separate copy with its own Stop and a link to its card on the board (`costs_widgets.js`). A running widget ends by Stop, when it leaves the list, when my human leaves the Widgets page unless it is set to keep running, for the copy on Costs always when Costs is left, when its `revision` changes (for a script module also when its `generation` changes) and when the page is closed (WIDGET_HOST_PROTOCOL §6).

The chart library is bundled with the app (`web/chart.umd.min.js`) and never loaded from elsewhere. The rules are in CREATING_SKILLS, DESIGN "Widgets board" and DEVELOPMENT ("Embedded surfaces declare geometry and refresh semantics", "Declarative widgets").

**Beautiful Context** is an optional widget (`beautiful_context`). Its window shows my human what a request to the model contained: my human exports a request as a JSON file with the command `python -m ouroboros.context_attempt_reader` ([MODEL_SEND_OBSERVABILITY](../MODEL_SEND_OBSERVABILITY.md)) and opens that file in the widget. The widget shows `context-report.html`, a page without an origin and without a bridge, whose scripts are fixed by their hashes. It stays English in every language of the interface, except that its dates follow the device. In the desktop app on Windows, **Open recent requests** in Logs opens the recent requests of a room without an export, in a separate local window (`context_report_archive.py`).

#### Declarative widgets

A skill can also describe a widget instead of programming it, from the parts in `docs/CREATING_SKILLS.md`, among them `group`, `metric` and `callout`. One validator walks the whole tree, limits its size and names the path of a fault. New data updates the parts in place, so an input keeps its identity, its selection and a password being typed.

A card with such parts in the chat keeps what was typed when its tab changes or a compatible version replaces it, and remembers which fields began empty (`card_components.js`). A field that was removed or changed its meaning starts empty, and a proposal that my human edited is sent as one whole value (CLIENT_CONTRACT §7). What a widget draws from live events (`subscription.render`) never contains active controls, at any depth, because an event could otherwise introduce controls that nobody validated. Each value is escaped for the place where it is shown.

#### Module widget bridge

A widget's script normally runs as one inline script, even if its name ends in `.mjs`. With `entry_type: module` it is a real module with a finite list of `assets` (`extension_widget_assets`). All of them are captured in one step with a check of the release digest (`extension_contributions.capture_browser_sources`), so an edit or a reload never mixes two versions.

`ouroboros/gateway/widget_assets.py` and `widget_assets.js` issue **leases**. A lease is an address with a token in it, through which a frame reads either a module's files or the skill's own routes, by GET and HEAD and without cookies. If the server no longer knows a lease for routes, for example after a restart, the page renews it under the same address and the running frame keeps its state; a lease for files ends the widget with it. The frame can neither renew nor revoke a lease, and a read needs nothing but the lease (§4). So anyone who copies such an address can read with it while the lease lasts.

`widget_frame_bridge.js`, which `widget_frame.js` writes into the frame and which a route page may load from `/api/widget-bridge.js`, sends my page one end of a `MessageChannel`. `widget_module.js` accepts it after checking which window sent it and a proof: the one-time value written into a module frame, or the lease in the address of a route page. Modules and passive files are loaded by their lease addresses, and in a module frame my policy closes every other connection (`default-src 'none'`, no `connect-src`), while a route page keeps the policy of its skill (WIDGET_HOST_PROTOCOL).

#### Author UI kit

Authors can build with my own controls: `server_web.read_author_kit_assets()` gives the installed `web/ui.css` and `modules/ui_primitives.js` (§4). There is no route, cache or state for this; recipes are in `docs/examples/author_ui_kit/`. An author can override the kit or omit it, and if it fails to load, only that app is affected (DESIGN §8).

#### Out-of-process extension responses

The answer of a skill's route that runs in its own process is streamed (`extension_route_stream.py`). The process and the loaded version of the skill stay in use for it from start to cleanup, and blocking work is kept off the server's loop. `runtime_limits.py` limits chunk size and cleanup time, not the duration of an answer (§13).

### Dashboard

The Dashboard shows its list with a page beside it: Activity at first, later the page that was open last. On a narrow screen it opens as the list alone. The Dashboard's list shows one line of status beside each page. While Costs is open, its line repeats the meter of that page, with the spend and the limit if there is one; otherwise it shows the budget from the last state. The line for Storage repeats the last answer of that page, or else what Settings read last.

**Pages in two places.** Consciousness, Evolution, Costs, Updates and Storage exist once and are shown under the Dashboard or under Settings. Once such a page has been left and its frames have stopped, `live_pages.js` moves it to the other place, for Costs together with its Refresh button, and it remembers separately for the Dashboard and for Settings how far the page was scrolled there. It tells a page `shown('opened')` when it was asked for or got its container back, `shown('returned')` when my human comes back to the Dashboard or to Settings and it is still the open page there, and `hidden` once, when it is left (`watchLivePage`). None of these, nor `livePageShown`, says that the page is really drawn, so `costs.js` (`pageDrawn`) and `updates.js` (`readInView`) check for themselves. Its row in Settings repeats what the page says while the page is on screen or waits for a restart; otherwise the row says what Settings read last (`liveAnswer`). If a link leads to one row of such a page, or to its top, this waits until the page has arrived, and it is dropped if my human has gone elsewhere in the meantime (`landLivePages`). A link from one of these pages to another stays in the Dashboard or in Settings, wherever my human is; a link from any other part of the app, for example from Chat, opens the page under the Dashboard.

**What the Updates line says.** The version in the sidebar, the page Updates and Settings share one status. An answer that was asked for earlier never replaces a later one, and an older check never replaces a newer check of the same installed commit and channel. While the page Updates is open, its line in the list says what the page says. While it is closed, a pending restart and a running attempt take precedence over the latest check of the channel, and an attempt that has ended or vanished takes precedence over an older record of it. If nothing else orders two facts, the later request wins. "Not checked", "the check failed", "a later read failed" (with the last confirmed facts and Check again) and "no update" are four different states. An answer that is loading, unread, unchecked or without a channel withdraws neither a known check nor a known failure for that commit. If the server cannot confirm that its folder is my own Git checkout (§8), the page says that updates are waiting for Git, and the old offer is withdrawn everywhere, even if the answer names no commit and no check time. After the first failure the state is no longer "Not checked" but "the check failed", and the next successful check clears that failure with its details. When the channel changes, old answers and replies still in flight are discarded, and the visible page reads once; naming a channel for the first time changes nothing. A language change only rewords the same facts (CLIENT_CONTRACT §15).

**The pages:**

- **Consciousness** (`consciousness_dashboard.js`): its state, its own tasks and **wakes**, the runs that start without a message from my human, with times from the server (`consciousness_words.js`). A wake that is held has its own controls (`consciousness_held_wake.js`; DESIGN "Dashboard › Consciousness"; CLIENT_CONTRACT "Recent wakes", "Places").
- **Logs** (`logs.js`, `log_events.js`): live rows and history without duplicates. Clear empties only the view, and Raw opens the saved row (`logs_raw.js`). The rows of one Stop are joined by task and request (`cancel_presentation.js`): the reason for the Stop and its result are shown rather than the row that merely frees the worker, late rows are painted in place, and if rows are missing, the last known state stays. If the history is incomplete, look in `logs/supervisor.jsonl` with both ids. The filter Errors follows a row's recorded failure, not its colour (`logRowFailed`): a work that was cut off is labelled Stopped there, and one that lost files is labelled Done with warnings, with the cause named first. When Raw is on as well, the filter keeps the last failure and does not label a pending Stop as Failed.
- **Activity** (`activity.js`; CLIENT_CONTRACT §6, DESIGN §4): the queue and the state from the same read. A partial answer does not mean idle, and an unreadable one does not mean empty. A task has two clocks, the time since its start and the time it really ran. After the reason for a wait `activity_clock.js` names both if they differ. Alarms and schedules fail independently. *Background* lists what tasks left running (`/api/services/kept`). Stop ends one of them, and Save outputs collects files still owed by one that has ended; what cannot be read is shown as unknown. Changes of a schedule go through `POST /api/schedules/{id}/action` and are recorded. Cards of helpers that wait to be admitted to a Project check the queue again (`/api/tasks?queue_only=1`, `refreshChildProjectHolds` in `chat.js`); a helper that is paused, stopped or ended is shown as such and not as waiting, and an unreadable queue does not prove that the wait is over.
- **Costs**: confirmed and estimated spend, what is reserved, calls without a price or without an ending, whether the total is final, four breakdowns, and days by room in UTC. *Period* shows credit options separately from bills ([USAGE_STORE](../USAGE_STORE.md)), and *Subscriptions* counts accounts by their quota. A new total budget applies at once; a new task limit applies from the next root (§7). For Consciousness it shows spend, model, the reason for a pause, when money will be available again and what a Resume may cost; raising the limit resumes nothing. Advice is translated as whole sentences here, on the Dashboard and in the header's shade, so the amounts in it are not changed and the keyboard focus stays where it is.
- **Storage** (`storage.js`, `storage_free.js`, `storage_removers.js`, `storage_deleted.js`, `storage_payloads.js`; DESIGN §5): Refresh measures sizes in a separate process that is gentle on the disk and can be stopped. The action Free first lists what can be deleted; measuring is optional, with one exception: a copy that my human can only delete by hand is not offered until every folder inside it has been measured, because the loss must be named in full. The exact ids are sent once. The server checks each item again when it deletes it, but without the waiting time that the automatic cleaning keeps. Stop ends only the removal that is running (§9). A group in which only a part can go, and a removal that succeeded only in part, are shown as such. Discarding work files leaves out a trash folder that another cleanup is working on, and what cannot be removed stays in the list. My tool `free_storage` uses the same list and the same proofs (CLIENT_CONTRACT §15).
- **Evolution**: Pause, Run review and one Start dialog, which is disabled while Access is Light and while the state is unknown. A cycle that waits for money points to the budget until it is resumed in Activity. `evolution_history.py` provides the saved history.

**Schedules that watch.** A row under Activity → Scheduled shows the condition, the interval, how many tasks the watch may start, how often it has fired and when it checked (`activity_watch.js`). The details add the tool and the field it watches and, for a watch over time windows, how many windows it may use. Only `trigger` and `watch_status` are public; `detail` is meant for programs. Next and due times are shown only for an active watch that has been checked since the server started; after a failure they are the last known ones, and an edit needs a fresh check. A watch that has ended, or has reached its limit of tasks or of windows, moves to the history and cannot be switched on again.

#### Updates

In an installation that can be updated from the app, pressing the version in the sidebar checks for updates. While there is something to show, a mark beside the version opens Updates instead, and the version itself is plain text. It always is where the app offers no updates. `update_status.js` paints both. `update_announcement.js` makes sure that one browser shows the notice of a build once and in one of its windows: it claims the notice atomically in IndexedDB and keeps 32 builds plus the last one of each channel. Without that store each window remembers for itself, until it is reloaded. Each saved [background check](05-supervisor-loop.md#maintenance-and-custody) makes open pages read again, even if the build is the same.

**What the page offers.** `updateVerdict` names at most one action from what is known locally, without asking the network; "Up to date" needs a successful check. Check again is shown beside Update. **Describe this update** asks me to write what the offered update brings, without a new check (`request_offer`). **Check and describe** lets the server check first and then asks me about the update it found (`request_latest`). A press starts at most one ordinary task in Main, with its model calls. A description belongs to one step, from the commit with which the server started (`server_process.capture_server_source_baseline`) to the offered commit, and Main saves it with `record_update_description` (PERSISTENCE). My own commits, changed files and other local work (`git_ops_updates.local_changes_since_shared_base`) do not take the button Update away; they stand beside it as a caution. A failed check stands beside a button for the next check, and a needed restart beside Restart now, except where only quitting and reopening the app helps. An update that failed and was undone is named under Last attempt.

If the saved description covers only an earlier part of the offered update, the page says that the later changes are not in it (`update_letter_view.js`). The confirmation shows only a text that belongs to exactly this update. The panel and the confirmation both show the review history in the details, and the confirmation also shows the receipts ([CLIENT_CONTRACT §15](../CLIENT_CONTRACT.md#15-updates-and-core-control)). When my human confirms Update, Git applies it, uncommitted files are set aside and put back, and the server restarts. If the update conflicts with my own commits, I resolve the conflicts first in a reviewed task in Main, which costs model calls. For the confirmation, only what the last check saved about these commits is read; nothing is fetched or written (`update_qualification.preflight_description`). Four things are kept apart: a merge without a receipt, that is, without the record of its checks and its review in the commit message; what the author of a merge only declared; what the review said, and about which state of the change; and the results of GitHub's own runs. What is unavailable never counts as passed, and it does not stop the update either. A commit whose own run on GitHub was skipped, cancelled or never started counts as covered only if a later finished run measured a range of commits that includes it. Incoming and local work are shown separately.

**While it is applied.** `ouroboros/gateway/update_progress.py` keeps the attempt in `state.json`, and `update_generation_facts.py` measures the server before and after the update, for example its memory, its processor time and the time to the first model call, and gives the page and me the same numbers. If they cannot be saved, it tries once more. After the reconnect the page stops showing "Restarting" as soon as a status from that connection, read by the page itself or by another part of the app, shows that the start is done with the update. A refused checkout counts as such a status, an unreadable one does not. §4.1 "Reconnect and recovery" covers when the page reloads.

**Going back.** Restore on the card returns to the base of the last applied update; from the list under Recovery my human can restore one of the last 30 commits or of the 20 newest named versions. The official releases below it are only listed. A recovery point is saved as `ouroboros-stable` (§8). An installation managed by an administrator offers only Restart. Git is read through `git_observation.py`.
