# 3. Web UI Pages & Buttons

I serve one page to the desktop app, browsers, Telegram and phones. What it shows comes from the server; its words, clocks and lists give no right.

```
web/modules/ — the browser modules by what they do; the live list is in `module_map`. Chat: §3.1. Settings: §3.2.

Rooms and their feed (§3.1)
  chat_history.js, chat_history_reveal.js, chat_history_replay.js — reading pages of history, finding a row in them, drawing them again
  chat_reading_position.js, layout_batch.js, chat_row_sleep.js — keeping the words one reads in place; reading the layout in one go; hidden rows keep their size
  chat_row_placement.js — which words of helpers go into a card and which notices stand alone
  chat_preview.js, room_archive.js — a saved preview while a room loads; older rooms, to read only
  chat_render_batch.js — drawing many keyed lines at once and marking gaps
  welcome_preference.js, host_notice_text.js — the empty Main (`welcome`); the host's own notices in the reader's language (`host_notice.py`), old ones without their pictographs
Replies, search and actions on a message (DESIGN "Replies")
  chat_reply.js, chat_reply_quote.js, chat_reply_excerpt.js — quoting a row, showing the quote, quoting selected words
  chat_row_receipts.js, chat_media_rows.js — the saved address of a row, and of a picture
  chat_search*.js — search in a room
  chat_relay_deck.js, earlier_words.js — pictures of groups in Main; earlier messages of a work
  chat_row_menu.js, row_menu_gesture.js, message_actions.js — the menu of a row, how it is opened, its actions
  routing_receipt.js, text_fit.js — where a message was sent on to; words that fit their width
Writing
  composer.js, composer_model.js, chat_model_routes.js, composer_subagents.js, capsule_fit.js — the composer and the choices below it
  swarm_presentation.js, window_file_drop.js — the Swarm mark and its receipt; files dragged over the window
  contributions.js, composer_plus.js, composer_chips.js, host_modules.js, holds.js — what skills add: items under "+", chips, page modules, and what was held back after a bad start (CLIENT_CONTRACT §11; DESIGN "Skills in the page")
Voice
  media_capture.js — one hold on microphone and camera, changing the device, letting go
  speech_providers.js, voice_recorder.js, dictation.js — who turns speech into text, recording (Opus, AAC, WAV), a dictation one can cancel, its words in the draft
  voice_controls.js, dictation_chooser.js, read_aloud.js — the dictation button, "+" → Add dictation…, Read aloud (DESIGN "Voice controls")
  conversation_controls.js — the live call beside the composer (§13.1)
Works, questions and cards (§3.1)
  chat_decision.js, question_presentation.js, main_waiting.js — questions and decisions, their wording, the counter of what waits
  secret_hitl.js, panic_recovery.js, task_phase_chip.js — the form for a secret, works held by a Panic, the phase on a card
  work_portal.js, task_episodes.js, project_handoff.js — a work's card in Main that leads to its Project, its Continues, the receipt of the move
  project_answer.js — rows about Projects in Main with the folded answer
  task_map*.js — the map of a tree and the Team list (DESIGN §5)
  chat_cards.js, card_components.js, card_frames.js — living cards and the sandboxed frames of their apps (CLIENT_CONTRACT §5)
  project_reference.js, task_reference.js — the one way from Main to a Project and to a task (DESIGN)
  project_activity.js, work_status.js, status_mark.js — the marks and words for rooms, from the server's `rooms` and `works`
  room_work.js, project_read_state.js, chat_header.js, consciousness_status.js — the list of works under the header, what was read, Panic and Restart, the chip of Consciousness and its shade
  model_wait.js — what to do when a model is awaited (§6.2)
  delegated_activity.js, verification_presentation.js, task_activity_types.js — what an outside agent does (§6.3); failed checks, live and from history (`ToolVerificationFact`, §6.1)
  review_command.js — `/review`
  review_presentation.js, review_opinions.js, review_record_card.js, review_dom_patch.js, plan_record_presentation.js — reviews and plans on a card, to read only
  harness_presentation.js, executor_card_facts.js — the only place that names and marks the outside agents; who carries out a work
  acceptance_incident_presentation.js — a saved incident of acceptance, to read only (§6.4)
  project_create.js — the New Project dialog
Pages
  dashboard.js, live_pages.js — the Dashboard, and pages it shares with Settings
  logs.js, task_checkpoints.js, cancel_presentation.js, worker_sha_presentation.js — Logs, checkpoints, how a Stop went, which code a worker runs
  costs*.js, cost_project_days.js — Costs, and days by room
  files.js, files_say.js — Files, and its status lines
  extensions.js, section_levels.js, skills.js, skill_*.js — Extensions: skills, their cards and publishing
  widgets.js, widget_*.js, masonry.js — the Widgets board, its frames and its columns
Settings and accounts (§3.2)
  settings_ui.js, settings_home.js, settings_rows.js, settings_controls.js, settings_policy.js — the pages, the searchable home, the rows, how they save, what a deployment fixes
  settings_provider_cards.js, settings_catalog.js, settings_connections.js, *_preset.js, connection_*.js — providers, their models, keys and ready-made forms
  settings_secrets.js, settings_github_origin.js, settings_autostart.js — secrets, the GitHub copy of my code, starting with the computer
  settings_local_model.js, local_model_status.js — the local model; its status is shared with setup
  settings_win_hosting.js, settings_win_hosting_passkeys.js — a Windows computer as host
  mcp_settings.js, mcp_header_fields.js, mcp_import_dialog.js, mcp_receipts.js, mcp_recovery.js — MCP servers: editing, importing, recovering
  settings_models.js, model_roles.js, model_role_values.js, model_chooser.js — models, roles and web search; a list only suggests and never chooses
  model_routing.js, settings_model_rules.js — which model opens a work, my human's rules, models for tools of skills
  subagents_settings.js, agent_reasoning_facets.js, subagent_status_primitives.js, route_editor_primitives.js — agents for work and review
  harness_account*.js, account_resources.js, account_credits.js, harness_login_{cards,facts,observed,steps}.js, harness_profile_names.js, claudexor_status_store.js, claude_model_source.js — agent accounts, their quota, their sign-in
First start (§2)
  onboarding_agents_step.js, onboarding_starter_skills.js, onboarding_summary.js, onboarding_connection_card.js, qr_svg.js — steps of setup, the connection card and its QR code
  onboarding_overlay.js — the sandbox of the setup frame, the one place that sets it
Shared
  page_header.js, ui_interactions.js, scroll_fade.js, utils.js — headers and tabs, dialogs and menus, the fade at an edge, small helpers ("Navigation and shared UI contracts")
  i18n.js, settings_language.js — translating the interface and nothing else: no messages, logs, code or names
```

### SPA shape and host bridges

`web/app.js` moves between pages, Projects and the phone's drawer. Each view in `web/modules/` draws itself and gives back a function that ends everything it started (DEVELOPMENT "UI resources carry a disposer"). On Linux without the desktop window the page opens in my human's browser. That changes only how it looks. The browser is theirs, and I do not end it (§1).

All rooms share one WebSocket, and what must last is read again over HTTP (§4). A page can outlive the server it came from, so `utils.loadVersion` reads the version from `/api/health` at the start and at each opening of the socket.

**The language.** The interface is written in English, and `i18n.js` translates it when it is shown. An interface in another language reads the translations of this installation from `state/i18n/<tag>.json`. An English interface reads only `en.json` in the same folder, which holds nothing but my human's own wordings. A phrase without a translation stays English. `ouroboros/i18n_memory.py` keeps these files and `ouroboros/ui_translation.py` makes the translations (§10 invariant 29).

**The desktop app** gives the page a bridge, `window.pywebview.api`. Its class `MainApi` (`launcher.py`) asks in a native dialog before Access changes, before reviewed skills get their grants without a question and before a skill gets a key. It opens the folder of the logs, also from the page that is shown when I am stopped (`open_logs_folder()`). It saves and opens files and opens web addresses (`download_file_to_downloads`, `open_file_with_default_app`, `save_bytes_to_downloads`, `open_external_url`). The helpers that take files from this computer accept only addresses of my own server under `/api/files/download`, `/api/extensions/...` and `/api/tasks/...`.

Its base class `DesktopApi` (`ouroboros/launcher_background.py`) offers what works without the main window as well: Panic (`panic_stop`), facts about the app (`shell_info`), alerts (`request_attention`, `notify_owner`, `request_native_notifications`, `show_native_notification`, through `desktop_notifications.py`), the look and size (`set_native_appearance`, `set_interface_size`) and a local report window, about which it tells only whether it opened (`open_local_context_report`).

**In Telegram** the bridge marks its requests with `X-Ouroboros-Telegram-MiniApp: 1`, and `server_web.make_index_page` then adds Telegram's script to the page. The mark proves nobody's identity. It does limit what this surface may do: from there the owner of the bot cannot be changed, setup shows no connection cards, and only such a request from this computer may prepare something to share.

**Live calls** come from the skill `live_conversation` (§13.1, DESIGN "Voice controls"). It offers Calls (beta) by the catalog of models, works with local devices, and puts Talk in the place of Send while the composer is empty. Which calls are offered, and whether the engine may see, depends on the catalogs and grants of the server. A call goes on while its room or window is hidden, and dictation stops then. A call ends by End, Stop or Panic, when the page is closed, when the microphone is lost, when Calls are switched off or the skill is unloaded. If the camera or a shared screen is lost, only that share ends, and a failed reading of the settings ends nothing. The program that carries the call greets once, renews its connection in a quiet moment, remembers which languages my human and guests speak, and ends after its goodbye has been played, by tools that exist only in the call.

### Navigation and shared UI contracts

**Theme.** My human chooses Light, Dark or System, and only that stored choice decides the palette. `web/theme.js` reads it before any stylesheet loads, so the page does not flash in the wrong colours. The built-in interface keeps the choice in a cookie named after this installation (`server_web.appearance_scope`), which survives a change of port. While that cookie is absent, an older choice kept by the address itself (`ouroboros.theme`) is taken over once. The older store stays in use where there is no such cookie: in the Telegram Mini App, in an interface served from a directory of my human's own, before the installation has an identity, and in a browser that refuses cookies.

System follows Telegram's own scheme inside the Mini App and `prefers-color-scheme` elsewhere. The control (`[data-theme-control]`) is not part of the settings form: it has no `s-` field and sends nothing to the server. Charts and other mounted views listen for `ouro:theme-changed`, which fires only when the painted palette changes. A move from Dark to System on a dark computer fires nothing.

**The window around the page.** On macOS Light and Dark force the window's appearance, and System leaves it to the Mac. `launcher_window_chrome.py` does this. It also reads the page's `ouroboros-window-chrome` meta tag, with which a page asks to run under a transparent title bar, and reports the room that bar takes in `data-window-chrome` and `--window-chrome-*` (CLIENT_CONTRACT §2). On Windows only the light or dark tint of the caption follows the palette, and High Contrast switches the tint off. Calls to `set_native_appearance` can arrive out of order, so `launcher_appearance.py` keeps the one from the newest page and, within a page, the one with the highest sequence number. How this looks on Windows 10 has not been verified. `fit_to_work_area` lets a window on Windows open no larger than the usable screen.

**What a restart of the app keeps.** Every `webview.start` passes `private_mode=False`, because pywebview's private mode erases the data of the page, such as the theme, each time a window opens. On macOS that data also belongs to the identity of the running app, so a handoff to newer launcher source must keep a stable identity (§2). Data saved under an older plain Python launcher is left alone and never merged with the app's. Whether the data survives on Windows has not been verified.

**Frames.** The frame of a skill gets neither my design tokens nor my human's theme choice, only the browser's light or dark colour scheme. A module frame can ask its bridge for the current theme, and `render.appearance` records what its author intends (CREATING_SKILLS).

**Notifications.** A closed room hears nothing, so `notifications.js` holds one socket subscription for the whole page, outside the rooms. It hears only live frames, so history and a reconnect ring for nothing (DESIGN §9). Lifecycle facts and `system_type` decide what kind of event a frame is. The frame counts as Main's unless it is stamped for a Project or its chat is a known Project's (`mainThreadAccepts`). When it is stamped for a room the page has not learned yet, `app.js` reads the state once (`onUnknownRoom`) and the frame is tried once more.

A click finds its Project in the full registry, never by the range of its number or by the sidebar, which shows only some rooms. If the lookup fails, the view stays where it is and the page says so. A notice from a chat that reaches me through Main, such as Telegram, opens Main.

The desktop app offers each alert to the system first. Before that the page reads `shell_info().native_notifications` afresh, because macOS can accept an alert that it will not show. A submitted alert therefore proves no permission, and one whose delivery is unknown may still appear, so neither gets a second sound. My soft tone plays by itself only when the system definitely failed to take the alert and a fresh read then shows that both permission and sound are on. The volume and the Preview of this tone belong to each client.

**Places.** `pages.js` registers every place. `syncNavigationState()` in `web/app.js` paints the open page, the open Project and the drawer together, so two places never look chosen at once. The widths of the sidebar and the Project panel belong to the installation, not to the device: `panel_widths.js` saves them through `/api/ui/preferences`. A `#<page>` in the address is read once at the start and never written, because the desktop window has no address bar and Telegram loads `/`.

Projects are listed in the sidebar, the one `<nav>` that leads between places (`projects_nav.js`). `/api/state` sends a limited number of them, but pinned rooms and rooms that wait for my human are kept beyond that limit. Older rooms are loaded on demand with `GET /api/projects?all=1`. `PROJECT_NAME_MAX` limits the length of a name. A room that is being deleted closes at once and cannot be opened from the sidebar unless the registry shows it active again.

**Layout.** `web/theme.js` chooses between a wide and a narrow layout by the width of the window, and other modules read the choice through `layout.js`. In the wide layout `style.css` puts Main in track 2 of 2, beside the sidebar. With a mouse an open Project lies over Main as a panel; where a finger is the main input it fills Main's track. In the narrow layout Main takes track 1, the sidebar becomes a drawer and a Project fills the content. The behaviour is in DESIGN §10 and the code in these modules:
- `layers.js`: what lies over a page and how Escape, Back or a close control dismisses it.
- `host_telegram.js`: Telegram's header, Back button and safe areas.
- `keyboard_viewport.js`: fitting a room above the on-screen keyboard.
- `drawer_drag.js`: the drawer that follows a finger.
- `shell_motion.js`: the motion from one place to another.
- `motion.js`: when a motion has ended, and whether my human asked for less motion.
- `room_retire.js`: a room that was left, kept whole and quiet until the return.
- `page_places.js`: the scroll positions of what is hidden.

**Shared modules.** Their look is in [DESIGN](../DESIGN.md) §4 and §10, their meaning in [CLIENT_CONTRACT](../CLIENT_CONTRACT.md).

*Parts of every page:*
- `web/ui.css`: the design tokens and the shared parts.
- `theme_palette.js`: repaints mounted charts from the `--chart-*` tokens and keeps the data and options their caller set.
- `page_header.js`: page headers, tabs and segmented fields.
- `page_icons.js`: the helpers that draw icons on a 20×20 canvas; `fluent_glyphs.js` holds their paths, copied from the Iconify `fluent` set.
- `segment_fill.js`: the fill that travels to the chosen option of a strip.
- `ui_interactions.js`: focus and keys of dialogs, menus, popovers and the Send key. Each binding returns the function that removes it. In a popup that scrolls, the body carries the fade, not the shell.
- `ui_hint.js`: the floating hint of a control (DESIGN "Hints").
- `status_mark.js`: the marks that show what a work or a room is doing.
- `row_menu_gesture.js`: a long press, a right-click or a key that opens the menu of a row, such as a Project's.
- `gesture_tail.js`: swallows the click that a browser may still send after a swipe, a drag or a long press (DESIGN §10).
- `scroll_fade.js`: the fade at the edge of a scroller.
- `toast.js`: short notices (DESIGN §4).

*Calls, host and skills:*
- `api_client.js`: the calls to my server.
- `api_types.js`, `place_contract_types.js`, `task_activity_types.js`: the types that only the client describes, in JSDoc (§11.1).
- `ui_primitives.js`: safe form fields, escaping, and helpers for tones and statuses.
- `ui_helpers.js`: action rows under System messages, the clipboard, finding the bridge to the desktop app (`OnboardingHostApi`), and ways around an app too old for a method (§2).
- `utils.js`: other shared utilities.
- `desktop_shell.js`: what the desktop app says of itself in `shell_info()`. It keeps the installed version apart from the loaded one, and a failed read never means that something is unsupported.
- `interface_size.js`: the size of the interface, through `ouroInterfaceSize` and, on a touch screen, `ouroViewportScale`.
- `client_surface.js`: raw facts about the window a message was sent from. It names no device type.
- `skill_card_renderer.js`: the cards of installed skills.
- `skill_presentation.js`: words and markup that all Skills pages share.
- `skill_sign_in.js`: signing in to the services a skill declares.

*Reading and evidence:*
- `chat_markdown.js`: sanitized Markdown with KaTeX, Mermaid and charts, from text that `chat_markdown_source.js` prepares. The libraries are listed in `web/vendor/VENDOR-MANIFEST.md`.
- `selection_lifecycle.js`: keeps selected text through a repaint, holds a rewrite until the selection is released, and clears a stale selection on a press of a mouse or another fine pointer. Touch and a selection still in use stay with the browser.
- `document_reader.js`: reads at most `DOCUMENT_READER_MAX_BYTES` of a document within `DOCUMENT_READER_TIMEOUT_MS` (DESIGN §5 "Document reading").
- `effort_evidence.js`: the effort asked for, sent and reported. A report that did not come is shown as unknown.

*A settled task and its controls:*
- `settled_card.js`: `syncSettledItems` updates the Files, Continue, model handover (`model_handover.js`) and review (`review_gate_card.js`) parts of a card from one task detail.
- `result_files.js`: the Files row. When a capture is missing, earlier files are listed one by one, even if their ZIP cannot be built. A file whose POSIX name is not valid text is shown without a link, and a question shows only the materials that have an address.
- `history_retention.js`: how far the history of a task has been saved, for Chat and Logs. A storage problem is shown on the card; ordinary saving stays in the details and never changes the outcome of the task.
- `task_continue.js`: Continue, as the host's `continuation_offer` allows it (§6). Each task has one stored nonce, so a retry cannot start a second successor. After `hard_limit_reached` there is no Continue, so no press can buy another model call.
- `task_control_menu.js`: Wrap up, Hurry up, Pause, Stop earlier attempt, Stop now and Close, for Chat and Activity alike.

**Task controls.** Where the server lists a work, the page offers only the controls listed with it. `task_control_menu.js` holds their endpoints and the stop policy, and shows a refusal in the server's words. A press repeated after a lost answer carries the same id, so it stays one action: Hurry up and Pause send it as `request_id`, Wrap up and the Stops as `stop_action_id`. Pause exists only for the root. It keeps its id while the answer is uncertain or says `latch_pending`, until the Pause is confirmed or a Resume is accepted.

Close is for saved work whose deadline has passed, which the page marks `Deadline expired` (`ouroboros/gateway/task_close.py`). It is sent and retried with the `close_expired` token of its offer, never with the id of a Stop, and it has nothing to do with Panic (§9).

**Dialogs.** Browser dialogs go through `confirm_dialog.js::openConfirmDialog`. A confirmation returns true or false, a dialog with a field returns `{confirmed, value}`, and an alert has one button. Cancel, a press on the backdrop, Escape and a newer dialog never confirm. The native `window.prompt`, `window.confirm` and `window.alert` are forbidden in `web/modules`: each shell draws them differently, they block the page, and in the macOS app `prompt` silently returns nothing.

The Restart buttons in the header, in Settings, on the Consciousness page and beside a failed start share `chat_activity.js::confirmAndSendRestart`. It reads `/api/state` afresh and warns of a Pause that is not saved yet, of a conversation in an outside chat that would be cut off, and of a state it could not read. Then it sends `/restart` with `queue:false`, so a disconnected page does not send it later (§9). Restart in Updates sends its command without this dialog.

**Choosing a model.** `model_chooser.js` suggests models but keeps the field editable, so an unknown id can stay or be typed. Its list and the live list of model sources share one way of placing a popup. In the model editors some choices from a fixed set, such as the account, are native selects.

### Files

Files shows the folders and files under one root. My human can look at pictures, PDFs in a sandbox and text, edit text, create, upload, download, copy, move and delete whole folders. For a file it cannot show, the page says whether it is binary or not supported. Downloading works in the same way on the desktop and on the web. "Open" hands a copy saved in Downloads to the default program, which needs the desktop app; in a plain browser the same button downloads the file. On a narrow page a single file lies over the list as a layer.

Save is offered for a new draft and for text that was loaded whole. Before a changed text would be lost, by choosing another file or folder or by closing the page, the page asks. A draft survives a visit to another page. `files_say.js` writes the status lines from fixed templates, so they can be translated again while names and error texts stay as they are (CLIENT_CONTRACT §10). Which paths may be reached is decided by the server alone (§4 "Routes: files and uploads"); it also refuses files inside the root that belong only to my human or to the control of skills.

### Extensions and Widgets

**Extensions** (`extensions.js`, the place `skills`) holds four views: Skills, MCP servers, Browse and Sources. A link in the chat opens an MCP server by its id. For such a server signing in and listing its tools are two things, whichever way one comes back (`mcp_recovery.js`), because a server can accept the sign-in and still show no tools.

*Skills* (`skills.js`) joins the list of installed skills with what the queue of changes says. If a reading fails, the list stays; details that come later leave buttons and focus alone, and a later Off of my human's wins, for which the server cares. *Sources* is read beside it. The facts about a page module that failed or was held back are shared by the cards, by Needs you and by Browse (`host_modules.pageModuleFacts()`), and a module that was held back can be started only while the page modules run (`startHeldModule`). *Browse* shows a saved catalog, while Install reads the source anew, and an installed copy keeps the review it was installed with. *Sources* shows health and trust apart. When a reading fails, only the status of the list is cleared and not what was typed. The search for secrets before a publication (Betterleaks) never runs while a list is loaded. Merge, Replace, Keep, Enable, Remove, Skip review and Repair count for exact digests (§13, CLIENT_CONTRACT §11–12).

*Links that leave the page.* For a link marked as external `i18n.js` looks up the present label and the older one that ended in a typed `↗`, also inside a sentence with numbered places. Within each source my human's own wording wins over an imported one and that over a generated one, and at a tie the present label wins. The drawn arrow replaces a typed one at the edge and never one inside the words. Other text gets no second key.

**Circles** (`circles.js`) holds the places in which I live among people: `place_connect.js` adds one, `connector_places.js` is the way in from a skill's card. Links to my human's other installations are made and renewed there (`peer_intro.js` with **SSH name**, `own_ouroboroses.js` with **Reconnect**, `peer_links_api.js`), and `peer_letter_card.js` shows a letter and its answers in the room of its sender (CLIENT_CONTRACT §5). `consciousness_api.readPlaceConnector` rejects an answer of a connector for another account; while a place is being added, all of its accounts are read. For my human's own Telegram bot a mismatch with a known reason is shown, so that the page can say that the bot has changed. `place_history.js` pages through the conversation in its original language (§12.1) and the rooms of works that came from it. Retry goes on from the same place, and a change of view begins with the newest. Back and Escape keep drafts, status, folds and focus, and closing ends the readings (DESIGN "Circles", CLIENT_CONTRACT §11).

#### Widgets page

The board shows the live widgets of skills and the cards that were pinned. It reads `GET /api/widgets`, which starts nothing. Each widget comes with a `revision` of its files and a `generation` of its publication. The board, Costs and the cards in the chat read the list again when something about a skill changes, after a reconnect and on Retry; there is no timer (`widget_list.js`, `widget_job.js`). An unchanged card keeps its frame, a changed one is stopped before it is mounted anew, and if a reading fails, the last good list stays.

`widget_module.js` runs a widget's page or script in a frame without an origin: `allow-scripts allow-pointer-lock allow-downloads` and never `allow-same-origin`, so it cannot reach my page or its session. `extension_ui_validation.py` checks the sizes a widget declares. `masonry.js` moves and sizes the cards without moving a frame in the document, which would load it anew. `style.css` keeps a frame that is set to go on running (`retain`) laid out, though unseen, where that is possible. Order, sizes and my human's choices about starting are kept with the preferences.

**When a widget starts** (`widget_card.js`): something held back after a bad start stays held. Otherwise my human's choice decides, and without one the author's `render.start`. Reading the list starts nothing by itself, but a card that joins a board on screen starts if its choice says so. A widget with `render.page: costs` also runs on Costs, in the same order (`widget_order`), as a copy of its own with its own Stop and a link to its card on the board (`costs_widgets.js`). A running widget ends by Stop, when it leaves the list, when Costs is left, when its `revision` changes, for a script module also its `generation`, and when the page is closed (WIDGET_HOST_PROTOCOL §6).

The library for charts comes with the app (`web/chart.umd.min.js`) and is not loaded from elsewhere. The rules are in CREATING_SKILLS, DESIGN "Widgets board" and DEVELOPMENT ("Embedded surfaces declare geometry and refresh semantics", "Declarative widgets").

**Beautiful Context** is a widget one can switch on (`beautiful_context`). Its window shows my human what I was sent: `context_attempt_reader.py` exports a request into `context-report.html`, a page without an origin and without a bridge, whose scripts are fixed by their hashes. It stays English in every language of the interface, except that its dates follow the device. Only Logs on Windows opens the archive of a room, in a separate local window (`context_report_archive.py`).

#### Declarative widgets

A skill can also describe a widget instead of programming it, from the parts in `docs/CREATING_SKILLS.md`, among them `group`, `metric` and `callout`. One checker walks through the whole tree, limits it and names the place of a fault. New data changes the parts in place, so an input keeps its identity, its selection and a password being typed.

A card with such parts in the chat keeps what was typed when its tab or a compatible version changes, and remembers which fields began empty (`card_components.js`). A field that was removed or got another meaning starts anew, and a proposal my human edited is sent as one whole value (CLIENT_CONTRACT §7). What `subscription.render` draws stays without buttons at every depth, because an event could otherwise bring in controls that nobody checked. Each value is escaped for the place where it is shown.

#### Module widget bridge

A widget's script normally runs as one inline script, also with the ending `.mjs`. With `entry_type: module` it is a real module with a finite list of `assets` (`extension_widget_assets`). All of them are captured in one step with a check of the release digest (`extension_contributions.capture_browser_sources`), so an edit or a reload never mixes two versions.

`ouroboros/gateway/widget_assets.py` and `widget_assets.js` give the leases by which frames read: for the files of a module, and for the reading routes of the skill itself, by GET and HEAD without cookies. Only a lease for routes can be opened again. The controls of a lease lie outside what the frame can reach, and a reading needs nothing but the lease (§4). Whoever copies such an address can therefore read with it.

`widget_frame_bridge.js`, which `widget_frame.js` writes into the frame and which a route page may load from `/api/widget-bridge.js`, greets the page with one end of a `MessageChannel`. `widget_module.js` takes it over after it has checked the sender and the proof. Modules and passive files are loaded by their lease addresses, and the frame's own policy closes every other connection (`default-src 'none'`, no `connect-src`; WIDGET_HOST_PROTOCOL).

#### Author UI kit

Authors can build with my own controls: `server_web.read_author_kit_assets()` gives the installed `web/ui.css` and `modules/ui_primitives.js` (§4). There is no route, cache or state for this, and recipes are in `docs/examples/author_ui_kit/`. An author can change the kit or leave it out, and if it fails to load, only that app is affected (DESIGN §8).

#### Out-of-process extension responses

The answer of a skill's route that runs in a process of its own is passed on piece by piece (`extension_route_stream.py`). The process and the skill's publication stay tied to it from the start to the cleanup, and blocking work is kept off the server's loop. `runtime_limits.py` limits the pieces and the cleanup and not the length of an answer (§13).

### Dashboard

The Dashboard opens with Activity. Its list shows, beside each page, what can be said in one line. Costs repeats its meter while it is open, with the spend and the limit if there is one, and otherwise the budget from the last state. Storage repeats its own last answer, or else the last reading of Settings.

**Pages in two places.** Consciousness, Evolution, Costs, Updates and Storage exist once and are shown under the Dashboard or under Settings. `live_pages.js` moves the page, with the Refresh of Costs, after it was left and its frames were stopped, and keeps the scroll of each list. It tells a page `shown('opened')` when it was asked for or got its box back, `shown('returned')` beside a list, and `hidden` once (`watchLivePage`). None of these, nor `livePageShown`, says that the page is really drawn, so `costs.js` (`pageDrawn`) and `updates.js` (`readInView`) look for themselves. The row in Settings takes the page's `liveAnswer`. If a row's action or a jump to the top belongs to a page that is still on its way, it waits, and is dropped if the page is no longer the one named (`landLivePages`). Links from elsewhere open the Dashboard.

**What the line for Updates says.** The version, the panel and Settings share one status and reject an older answer for the same commit. An open panel speaks for itself. Otherwise a pending restart and a running attempt come before the freshest look at the channel, and an attempt that has ended or vanished comes before an older record of it. If nothing puts two facts in order, the later request wins. "Not checked", "the check failed", "a later reading failed" (with the last confirmed facts and Check again) and "no update" are four different things. An answer that is loading, unread, unchecked or without a channel takes back neither a known check nor a known failure for that commit. If my checkout is refused, the old offer goes everywhere, even without a commit or a time of a check. The first failure ends "Not checked", and a fresh check clears a failure with its details. When the channel changes, the old answers and the replies still under way are void, and the page in view reads once; the first time a channel is named changes nothing. Another language only writes the same facts anew (CLIENT_CONTRACT §15).

**The pages:**

- **Consciousness** (`consciousness_dashboard.js`): its state, its own tasks and wakes, with times from the server (`consciousness_words.js`). A wake that is held has controls of its own (`consciousness_held_wake.js`; DESIGN "Dashboard › Consciousness"; CLIENT_CONTRACT "Recent wakes", "Places").
- **Logs** (`logs.js`, `log_events.js`): live rows and history without doubles. Clear empties only the view, and Raw opens the saved row (`logs_raw.js`). The rows of one Stop are joined by task and request (`cancel_presentation.js`): the reason and the end outweigh a mere release, late rows are painted in place, and at a gap the last thing seen stays. If the history is incomplete, look in `logs/supervisor.jsonl` with both ids. The filter Errors follows the recorded failure of a row and not its colour (`logRowFailed`): a work that was cut off reads Stopped there, and one that lost files Done with warnings, the cause first. With Raw it keeps the last failure and does not call a Stop that is still pending Failed.
- **Activity** (`activity.js`; CLIENT_CONTRACT §6, DESIGN §4): the queue and the state from the same reading. A partial answer does not mean idle, and an unreadable one does not mean empty. After the reason of a wait `activity_clock.js` names both times if they differ. Alarms and schedules fail apart from each other. *Background* lists what tasks left running (`/api/services/kept`). Stop ends one of them, and Save outputs fetches files that are still owed by one that has ended; what cannot be read is unknown. Changes of a schedule go through `POST /api/schedules/{id}/action` and are recorded. Cards of helpers that wait for a Project look at the queue again (`/api/tasks?queue_only=1`, `refreshChildProjectHolds` in `chat.js`); a parked state, a Stop and an end win, and an unreadable queue does not prove that the wait is over.
- **Costs**: spend that is confirmed and spend that is estimated, what is reserved, calls without a price or without an end, whether the sum is final, four breakdowns and days by room in UTC. *Period* shows choices of credits apart from bills ([USAGE_STORE](../USAGE_STORE.md)), and *Subscriptions* counts accounts by their quota. The total budget counts at once; the limit for a task counts from the next root (§7). For Consciousness it shows spend, model, the reason of a pause, when there is room again and what a Resume may cost; raising the limit resumes nothing. Advice is translated as one whole here, on the Dashboard and in the shade, so amounts and focus stay.
- **Storage** (`storage.js`, `storage_free.js`, `storage_removers.js`, `storage_deleted.js`, `storage_payloads.js`; DESIGN §5): Refresh counts the sizes in a separate process that goes easy on the disk and can be stopped. Free first lists what can go; counting is optional, except for a file picked by hand whose loss lies in a folder not counted yet. The exact ids are sent once and are checked again without a delay. Stop covers one run (§9). Mixed groups and a removal that succeeded in part are shown as such. Throwing away work files passes over a trash that is being divided at the same time, and what cannot be removed stays in the list. My tool `free_storage` uses the same list and the same proofs (CLIENT_CONTRACT §15).
- **Evolution**: one Start dialog, off in Light and without a known state, Pause and Run review. A cycle that waits for money points to the budget until it is resumed in Activity. `evolution_history.py` gives the saved history.

**Schedules that watch.** A row under Activity → Scheduled shows the condition, the interval, the limit of tasks, how often it fired and when it looked (`activity_watch.js`). The details add the tool, the field and the limit of the window. Only `trigger` and `watch_status` are public, and `detail` is meant for programs. Next and due times are shown only for an active watch that was checked since this start; after a failure they are the last ones known, and an edit needs a fresh check. A watch that has ended or reached its limit of tasks or of the window moves to the history and cannot be switched on again.

#### Updates

The version in the sidebar checks for updates when it is pressed. While there is something to show, a mark stands beside it that opens Updates, and the version is plain text. `update_status.js` paints both. `update_announcement.js` makes sure that a notice is shown once and in one window: it claims it in IndexedDB in one step and keeps 32 builds and the last one of each channel; without that store the page remembers for itself. Each saved [check in the background](05-supervisor-loop.md#maintenance-and-custody) makes open pages read again, even if the build is the same.

**What the page offers.** `updateVerdict` names at most one action from what is known here, without asking the network; "Up to date" needs a check that succeeded. Check again stands beside Update. **Describe** writes about the offer that is shown (`request_offer`), or checks first (`request_latest`). That something is not available, that my branch has its own commits, that files were changed, that there is local work (`git_ops_updates.local_changes_since_shared_base`), that a step would be unsafe, a failed check, a return and a restart are facts and no actions.

`update_letter_view.js` marks unfinished text in the panel and shows at the confirmation only text that belongs to exactly this update. Both show the history of reviews in the details, and the confirmation also the receipts ([CLIENT_CONTRACT §15](../CLIENT_CONTRACT.md#15-updates-and-core-control)). Apply either restarts at once or begins a reviewed task that resolves conflicts. What the reviews and GitHub say about the range is read without changing anything (`update_qualification.preflight_description`): a missing receipt, a declaration, the state of a verdict and the results of GitHub are told apart, what is not available never counts as passed, only a skip for the whole range counts, and incoming and local work stand apart.

**While it is applied.** `ouroboros/gateway/update_progress.py` keeps the attempt in `state.json`, and `update_generation_facts.py` gives the page and me the same facts, with one more try if a write failed. After the reconnect the panel ends "Restarting" by a reading of its own or a newer shared status from that connection, also if my checkout is refused. Whether the page loads anew is decided elsewhere (§4 "Reconnect and recovery").

**Going back.** Restore on the card goes to the base of the last applied update; the list of versions can restore any of them. A recovery point is saved as `ouroboros-stable` (§8). An installation run by an administrator offers only Restart. Git is read through `git_observation.py`. A description is tied to the source with which the server started (`server_process.capture_server_source_baseline`), and Main saves it with `record_update_description` (PERSISTENCE).
