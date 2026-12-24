# 3. Web UI Pages & Buttons

I serve one page to the app, browsers, Telegram and phones; the server decides what is true.

```
web/modules/ — the browser modules by what they do; my tool `query_code` gives the complete list (`module_map`). Chat: §3.1. Settings: §3.2. General words: §10.

Rooms and their feed (§3.1)
  chat_history.js, chat_history_reveal.js, chat_history_replay.js — reading pages of history, finding a row in them, drawing them again
  chat_reading_position.js, layout_batch.js, chat_row_sleep.js — keeping the text in place while somebody reads; reading the layout in one batch; rows out of view keep their size
  chat_row_placement.js — which words of a helper go into its card and which notices are shown separately
  chat_preview.js, room_archive.js — a saved preview while a room loads; saved messages, to read only, while the list of Projects cannot be read
  chat_render_batch.js — drawing many keyed lines at once and marking gaps
  welcome_preference.js, host_notice_text.js — the empty Main (`welcome`); the host's own notices in the reader's language (`host_notice.py`), without the emoji that older ones begin with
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
  speech_providers.js, voice_recorder.js, dictation.js — the speech engines, recording (Opus, AAC, WAV), and cancellable dictation into the draft
  voice_controls.js, dictation_chooser.js, read_aloud.js — the dictation button, "+" → Add dictation…, Read aloud (DESIGN "Voice controls")
  conversation_controls.js — the live call beside the composer (§13.1)
Works, questions and cards (§3.1)
  chat_decision.js, question_presentation.js, main_waiting.js — questions and decisions, their wording, the counter of what waits
  secret_hitl.js, panic_recovery.js, task_phase_chip.js — the form for a secret, works that a Panic holds, the phase on a card
  work_portal.js, task_episodes.js, project_handoff.js — a work's card in Main that leads to its Project, the works that Continue started after it, the receipt that a work was moved to a Project
  project_answer.js — rows about Projects in Main with the folded answer
  task_map*.js — the map of a tree and the Team list (DESIGN §5)
  chat_cards.js, card_components.js, card_frames.js — cards that update while shown ("living cards") and the sandboxed frames of their apps (CLIENT_CONTRACT §5)
  project_reference.js, task_reference.js — the one way to a Project from anywhere on the page, and from a page to the card of a task (DESIGN)
  project_activity.js, work_status.js, status_mark.js — the marks and words for rooms, from the server's `rooms` and `works`
  room_work.js, project_read_state.js, chat_header.js, consciousness_status.js — the list of works under the header, what was read, Panic and Restart, the mark showing whether Consciousness (my unasked runs, §6) is on, and its panel ("shade")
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
  layout.js, layers.js, host_telegram.js, keyboard_viewport.js, drawer_drag.js — wide or narrow; what lies over a page and how Escape, Back or a close control dismisses it; Telegram's header, Back button and safe areas; a room above the on-screen keyboard; the drawer that follows a finger
  shell_motion.js, motion.js, room_retire.js, page_places.js — the motion between places; when a motion has ended and whether my human asked for less; a room that was left, kept whole but inactive; the scroll positions of what is hidden
  page_icons.js, fluent_glyphs.js, segment_fill.js, ui_hint.js, toast.js — icons as SVG on a field of 20×20 and their paths from the Iconify `fluent` set; the fill that slides to the chosen option of a row; floating hints; short notices
  api_client.js, ui_primitives.js, skill_card_renderer.js, skill_presentation.js, skill_sign_in.js — the calls to my server; safe form fields, escaping, tones and statuses; the cards of skills, their words, signing in to the services they declare
```

### SPA shape and host bridges

The page needs no build step, and it is the same in the app, a browser and Docker. `web/app.js` switches between pages, Projects and the phone's drawer. Each view in `web/modules/` draws itself and returns a function that ends everything it started (DEVELOPMENT "UI resources carry a disposer"). On Linux without the desktop window the page opens in my human's own browser, which I never close (§1); only the bridge below is missing there.

All rooms share one WebSocket; durable facts are read over HTTP (§4). Where a message belongs, how a work ended, whether it still lives and what a press achieved, the page learns from the server; its own text, timers and lists prove nothing. A page can outlive the server it came from, so `utils.loadVersion` reads the version from `/api/health` at the start and at each opening of the socket.

**The language.** The interface is written in English, and `i18n.js` translates it on display from this installation's `state/i18n/<tag>.json`; a phrase without a translation stays English. For English, `en.json` there holds only my human's own wordings. `ouroboros/i18n_memory.py` keeps these files and `ouroboros/ui_translation.py` makes the translations (§10 invariant 29).

**Links that leave the page.** `i18n.js` looks up the label of an external link in two forms, the current one and the older one that ended in a typed `↗`, also inside a sentence with numbered placeholders. My human's own wording wins over an imported one, and an imported one over a generated one; at a tie the current label wins. The arrow that the page draws replaces a typed arrow at the edge of a label, never one inside the words. No other text is looked up under a second form.

**The desktop app** gives the page a bridge, `window.pywebview.api`. Its class `MainApi` (`launcher.py`) asks in a native dialog before changes to Access (what I may change, §6.1), to automatic grants for reviewed skills, or to a skill's keys and permissions. It also asks before Consciousness is switched on again after a Panic and before a prepared Windows hosting change. It opens the logs folder, even while my server is stopped (`open_logs_folder()`), and handles files and web addresses (`download_file_to_downloads`, `open_file_with_default_app`, `save_bytes_to_downloads`, `open_external_url`). The file helpers accept only addresses of my own server under `/api/files/download`, `/api/extensions/...` and `/api/tasks/...`.

Its base class `DesktopApi` (`ouroboros/launcher_background.py`) adds Panic, which needs no server (`panic_stop`), facts about the app (`shell_info`), alerts (`request_attention`, `notify_owner`, `request_native_notifications`, `show_native_notification`, through `desktop_notifications.py`), the look and size (`set_native_appearance`, `set_interface_size`) and a separate local window for a report (`open_local_context_report`, which answers only whether the window opened).

**In Telegram** the page comes through the Telegram skill's bridge, which marks its requests with `X-Ouroboros-Telegram-MiniApp: 1`, and `server_web.make_index_page` then adds Telegram's script to the page. The mark proves nobody's identity. It does limit what this surface may do: the bot's owner and its Bot API server cannot be changed from there, and setup does not accept the token or code of a connection card. A message can be prepared for Telegram's share dialog only by a request that carries the mark and comes from this computer.

**Live calls** come from the skill `live_conversation` (§13.1, DESIGN "Voice controls"). Once my human has switched Calls (beta) on and the model catalog has a model for them, the skill shows Talk in place of Send while the composer is empty, except in Telegram. It also manages the local devices. Which calls are offered, and whether the model that speaks may see pictures, depends on the server's catalogs and grants. A call continues while its room or window is hidden, whereas dictation stops when that happens. A call ends on End, Stop or Panic, when the page is closed, when the microphone is lost, when Calls are switched off or when the skill is unloaded. If the camera or a shared screen is lost, only that share ends, and a failed settings read ends nothing. What happens inside a call is in §13.1.

### Navigation and shared UI contracts

**Theme.** My human chooses Light, Dark or System, and only that stored choice decides the palette. `web/theme.js` reads it before any stylesheet loads. The built-in interface keeps the choice in a cookie named after this installation (`server_web.appearance_scope`), which survives a change of port. While that cookie is absent, an older choice that the browser stored for this address (`ouroboros.theme`) is taken over once. Local storage still holds it where the cookie cannot be used: in the Telegram Mini App, in an interface from my human's own directory, before the installation has an identity, and when cookies are refused.

System follows Telegram's own scheme inside the Mini App and `prefers-color-scheme` elsewhere. The control (`[data-theme-control]`) is not part of the settings form and sends nothing to the server. Charts and other mounted views listen for `ouro:theme-changed`, which fires only when the painted palette changes.

**The window around the page.** On macOS Light and Dark force the window's appearance, and System leaves it to the Mac. `launcher_window_chrome.py` does this. It also reads the page's `ouroboros-window-chrome` meta tag, with which a page asks to run under a transparent title bar, and reports how much space that bar takes in `data-window-chrome` and `--window-chrome-*` (CLIENT_CONTRACT §2). On Windows only the light or dark tint of the caption follows the palette, and High Contrast switches the tint off. Calls to `set_native_appearance` can arrive out of order, so `launcher_appearance.py` keeps only the newest. How the caption tint looks on Windows 10 has not been verified. `fit_to_work_area` makes sure that a window on Windows opens no larger than the usable screen.

**What a restart of the app keeps.** Every `webview.start` passes `private_mode=False`, because pywebview's private mode erases the data of the page, such as the theme, each time a window opens. On macOS that data also belongs to the identity of the running app, so when the app hands over to newer launcher code, the identity must stay the same (§2). Data saved under an older plain Python launcher is left alone and never merged with the app's. Whether the data survives on Windows has not been verified.

**Frames.** The frame of a skill gets neither my design tokens nor my human's theme choice, only the light or dark colour scheme of my page. Such a frame can ask my page for the current theme ("Module widget bridge" below), and `render.appearance` records what its author intends (CREATING_SKILLS).

**Notifications.** A room that is not open on the page receives nothing from the socket, so `notifications.js` holds one socket subscription for the whole page, outside the rooms. It hears only live messages of the socket, so neither history nor a reconnect raises an alert (DESIGN §9). A message's facts about the start and end of work, and its `system_type`, decide what kind of event it is. Which room it belongs to is decided as in §4.1 "Frame addressing" (`mainThreadAccepts`); my own traffic, with a chat number of zero or below, raises no alert. If a message is stamped for a room the page has not learned yet, `app.js` reads the state once (`onUnknownRoom`) and the message is tried once more.

A click on an alert finds the Project in the full registry, never guessing from the size of the chat number or relying on the partial sidebar. If the lookup fails, the view stays where it is and the page says so. A notice about a message from a chat that is part of Main, such as my human's private Telegram chat, opens Main.

The desktop app offers each alert to the system first. Before that the page reads `shell_info().native_notifications` afresh, because macOS can accept an alert that it will not show. If permission is missing, or the system did not take the alert, it appears in the page instead. So an accepted alert does not prove that it was shown, and an alert whose delivery is unknown may still appear. Neither an accepted alert nor one whose delivery is unknown makes the page play a sound of its own. It plays my soft tone only when the system definitely failed to take the alert and a fresh read then shows that both permission and sound are on. Each client has its own volume and its own Preview for this tone.

**Places.** `pages.js` registers the places of the interface, pages of mine and not the outside places of §12.1: Main, Circles, Files, Extensions, Widgets, Dashboard and Settings. Extensions has no row of its own in the sidebar and opens from Settings. `syncNavigationState()` in `web/app.js` paints the open page, the open Project and the drawer together, so two places never look chosen at once. The widths of the sidebar and the Project panel belong to the installation, not to the device: `panel_widths.js` saves them through `/api/ui/preferences`. A `#<page>` in the address is read once at the start and never written, because the desktop window has no address bar and Telegram loads `/`.

Projects are listed in the sidebar, the one `<nav>` that leads between places (`projects_nav.js`). `/api/state` sends a limited number of them, but pinned rooms and rooms that wait for my human are kept beyond that limit. Older rooms are loaded on demand with `GET /api/projects?all=1`. `PROJECT_NAME_MAX` limits the length of a name. A room that is being deleted closes at once and cannot be opened from the sidebar unless the registry shows it active again.

**Layout.** `web/theme.js` chooses between a wide and a narrow layout by the width of the window, and other modules read the choice through `layout.js`. In the wide layout `style.css` puts Main in the second of two grid columns (track 2 of 2), beside the sidebar. With a mouse an open Project lies over Main as a panel; where a finger is the main input it takes Main's place. In the narrow layout there is one column, Main takes track 1, the sidebar becomes a drawer and a Project fills the content area. The behaviour is in DESIGN §10; the modules are listed above under "Shared".

**Shared modules.** Their look is in [DESIGN](../DESIGN.md) §4 and §10, their meaning in [CLIENT_CONTRACT](../CLIENT_CONTRACT.md). `web/ui.css` holds the design tokens and the shared parts. The list at the beginning of this chapter names all modules; the ones below carry a rule.

*Parts of every page:*
- `theme_palette.js` repaints mounted charts from the `--chart-*` tokens and keeps the data and options their caller set.
- `ui_interactions.js`: focus and key handling for dialogs, menus and popovers, and the Send key. Each binding returns the function that removes it. In a popup that scrolls, the fade belongs to the part that scrolls and not to the frame around it.
- `gesture_tail.js` swallows the click that a browser may still send after a swipe, a drag or a long press (DESIGN §10).

*Calls and host:*
- `api_types.js`: the version of the release, which is kept in this file for older updaters, and the limits that the page shares with the server. `place_contract_types.js` and `task_activity_types.js`: the types that only the client describes, in JSDoc (§11.1).
- `ui_helpers.js`: action rows under System messages, the clipboard, finding the bridge to the desktop app (`shellBridgeApi`), also from the setup frame, and fallbacks for a desktop app that is too old to have a method (§2).
- `desktop_shell.js`: what the desktop app says of itself in `shell_info()`. It keeps the installed version apart from the loaded one, and a failed read never means that something is unsupported.
- `interface_size.js`: the size of the interface, through `ouroInterfaceSize` and, on a touch screen, `ouroViewportScale`.
- `client_surface.js`: raw facts about the window a message was sent from. It names no device type.

*Reading and evidence:*
- `chat_markdown.js`: sanitized Markdown with KaTeX, Mermaid and charts, from text that `chat_markdown_source.js` prepares. The libraries are listed in `web/vendor/VENDOR-MANIFEST.md`.
- `selection_lifecycle.js`: keeps a selection through a repaint, postpones redrawing selected text until release, and clears a stale selection on a press of a mouse or other fine pointer. A selection made by touch and a selection still in use are left to the browser.
- `document_reader.js`: reads at most `DOCUMENT_READER_MAX_BYTES` of a document within `DOCUMENT_READER_TIMEOUT_MS` (DESIGN §5 "Document reading").
- `effort_evidence.js`: the reasoning effort that was asked for, the one that was sent, and the one the model reported. A report that did not come is shown as unknown.

*A settled task and its controls:*
- `settled_card.js`: `syncSettledItems` updates the Files, Continue, model handover (`model_handover.js`) and review (`review_gate_card.js`) parts of a card from one task detail.
- `result_files.js`: the Files row. Files from earlier copies are listed one by one, even if the ZIP of their folder cannot be built. When the newest saved copy is missing, the row says so and puts the files from earlier copies first. A file whose POSIX name is not valid text is shown without a link, and a question shows only the materials that have an address.
- `history_retention.js`: how far the history of a task has been saved, for Chat and Logs. A storage problem is shown on the card; ordinary saving stays in the details and never changes the outcome of the task.
- `task_continue.js`: Continue, as the host's `continuation_offer` allows it (§6). Each task has one stored nonce, so a retry cannot start a second successor. After `hard_limit_reached` there is no Continue, so no press can buy another model call.

**Task controls** (`task_control_menu.js`, for Chat and Activity alike). **Wrap up** asks for a final answer and stops, **Hurry up** asks to finish soon, **Pause** holds the work until **Resume**, **Stop now** ends at once, **Stop earlier attempt** ends an earlier attempt's leftover helpers, and **Close** ends saved work past its deadline. For a work that the server lists, the page offers only the controls listed with it, and it shows a refusal in the server's words. A press repeated after a lost answer carries the same `request_id` or `stop_action_id`, so it stays one action. Only a root can be paused, and its helpers with it. The Pause keeps its id while the answer is uncertain or says `latch_pending` (saved, not yet in force), until the Pause is confirmed or a Resume is accepted.

The page marks work that Close can end as `Deadline expired` (`ouroboros/gateway/task_close.py`). Close is sent and retried with the `close_expired` token of its offer, never with the id of a Stop, and it has nothing to do with Panic (§9).

**Dialogs.** Browser dialogs go through `confirm_dialog.js::openConfirmDialog`. A confirmation returns true or false, a dialog with a field returns `{confirmed, value}`, and an alert has one button. Cancel, a press on the backdrop, Escape and a newer dialog never confirm. The native `window.prompt`, `window.confirm` and `window.alert` are forbidden in `web/modules`: each shell draws them differently, they block the page, and in the macOS app `prompt` silently returns nothing.

The header, Settings, Consciousness and failed-start Restart buttons share `chat_activity.js::confirmAndSendRestart`. It reads `/api/state` afresh and asks for confirmation in one dialog, which warns of a Pause that is not in force yet, of a conversation in an outside chat that would be cut off, and of a state it could not read. Then it sends `/restart` with `queue:false`, so a disconnected page does not send it later (§9). Restart in Updates sends its command without this dialog.

**Choosing a model.** `model_chooser.js` suggests models but keeps the field editable, so an unknown id can stay or be typed. Its list and the live list of model sources share one way of placing a popup. In the model editors some choices from a fixed set, such as the account, are native selects.

### Files

Files shows the folders and files under one root folder, the one in the setting `OUROBOROS_FILE_BROWSER_DEFAULT` or, if that is empty, the home folder. From another computer Files works only if the setting is filled in (§4). My human can view pictures, text and, in a sandbox, PDFs. They can edit text, upload and download files, and create, copy, move and delete files and whole folders. For a file that the page cannot show, it says so and offers to download it or to open it outside. Downloading works the same way on the desktop and on the web. **Open externally** hands a copy saved in Downloads to the default program, which needs the desktop app; in a plain browser the same button downloads the file. On a narrow page an open file covers the list as a layer.

Save is offered for a new draft and for text that was loaded completely. The page asks before unsaved changes would be lost: when my human selects another file or folder, starts a new file, uploads, pastes, deletes or closes the page. A draft survives a visit to another page. `files_say.js` writes the status lines from fixed templates, so they can be retranslated while names and error texts stay as they are (CLIENT_CONTRACT §10). Only the server decides which paths may be reached, and it refuses some protected files inside the root even to my human (§4 "Routes: files and uploads").

### Extensions and Widgets

**Extensions** (`extensions.js`, the page `skills`) holds four views: Skills, MCP servers, Browse and Sources. A link in the chat opens an MCP server by its id. Whichever way my human returns from signing in, the page reports sign-in and tool listing separately (`mcp_recovery.js`), as a signed-in server may show no tools.

*Skills* (`skills.js`) joins the list of installed skills with the state of the change queue. The server lets a later Off from my human win over a queued change. If a page module failed or was held back, its card, the list of skills that need something from my human (*Needs you*) and *Browse* all say so (`host_modules.pageModuleFacts()`); a held module can be started only while page modules are running (`startHeldModule`).

*Browse* shows a saved catalog, while Install checks that the release is still the one on the card and refuses files that do not match its digest. An installed copy keeps the review it was installed with. *Sources* has a read of its own and shows health and trust separately. In *Skills* and in *Sources* a failed read leaves the last good list on the screen, and in *Sources* that list gets a note at its head. Details that arrive later leave buttons and focus alone. After a reconnect *Sources* ignores its older reads. Loading a list never starts the search for secrets (Betterleaks); only Publish does.

Merge, Replace, Keep, Skip review, a grant of access and the deletion of a skill made here apply only to the exact files that were shown; if these have changed, the server refuses. Enable, Uninstall and Repair name only the skill (§13, CLIENT_CONTRACT §11–12).

#### Widgets page

The board shows the live widgets of skills and the cards that were pinned. It reads `GET /api/widgets`, which starts nothing. A skill's widget has a `revision` for its files and a `generation` that changes at each load of the skill. The board, Costs and the cards in the chat read the list again when something about a skill changes, after a reconnect and on Retry; there is no polling (`widget_list.js`, `widget_job.js`). An unchanged card keeps its frame, a changed one is stopped before it is mounted again, and if a read fails, the last good list stays.

`widget_module.js` runs a widget's page or script in a frame without an origin: `allow-scripts allow-pointer-lock allow-downloads` and never `allow-same-origin`, so it cannot reach my page or its session. `extension_ui_validation.py` checks the sizes a widget declares. `masonry.js` moves and resizes the cards without changing where a frame sits in the document, because such a change would reload the frame. Where possible, `style.css` keeps the hidden frame of a keep-running (`retain`) widget in the layout. Order, sizes and my human's start choices are stored with the preferences.

**When a widget starts** (`widget_card.js`). A widget that the page draws itself always starts when it is shown. For a widget in a frame the first of these that applies decides:
1. If my human stopped it on this device, it stays off until they press Start.
2. If the page did not survive its last start, it stays off until they press Start or its files change.
3. My human's saved choice.
4. The author's `render.start`. Without it the widget waits for Start.

A widget that may start does so when its card is put on a visible board. A widget with `render.page: costs` also runs on Costs, in the same order (`widget_order`), as a separate copy with its own Stop and a link to its card on the board (`costs_widgets.js`). A running widget ends on Stop, removal from the list, a change of `revision` (for a script module also of `generation`) or closing the page. Leaving the Widgets page ends it too unless it is set to keep running, and leaving Costs always ends its copy there (WIDGET_HOST_PROTOCOL §6).

The chart library is bundled with the app (`web/chart.umd.min.js`) and never loaded from elsewhere. The rules are in CREATING_SKILLS, DESIGN "Widgets board" and DEVELOPMENT ("Embedded surfaces declare geometry and refresh semantics", "Declarative widgets").

**Beautiful Context** is an optional widget (`beautiful_context`). It shows what a request to the model contained. My human exports a JSON file with `python -m ouroboros.context_attempt_reader` (`context_attempt_reader.py`, [MODEL_SEND_OBSERVABILITY](../MODEL_SEND_OBSERVABILITY.md)) and opens it in the widget. The widget shows `context-report.html`, a page without an origin and without a bridge, whose scripts are fixed by their hashes. In the desktop app on Windows, **Open recent requests** in Logs opens the recent requests of a room without an export, in a separate local window (`context_report_archive.py`).

#### Declarative widgets

A skill can also describe a widget instead of programming it, from the parts in `docs/CREATING_SKILLS.md`, among them `group`, `metric` and `callout`. One validator walks the whole tree of parts, limits its size and names the path of a fault. New data updates the parts in place, so an input keeps its identity, its selection and a password being typed.

A card with such parts in the chat keeps what was typed when its tab changes or a compatible version replaces it, and remembers which fields began empty (`card_components.js`). A field that was removed or changed its meaning starts empty, and a proposal that my human edited is sent as one whole value (CLIENT_CONTRACT §7). What a widget draws from live events (`subscription.render`) never contains active controls, at any depth, so events cannot slip in unvalidated controls. Each value is escaped for the place where it is shown.

#### Module widget bridge

A widget's script normally runs as one inline script, even if its name ends in `.mjs`. With `entry_type: module` it is a real module with a finite list of `assets` (`extension_widget_assets`). All of them are captured in one step with a check of the release digest (`extension_contributions.capture_browser_sources`), so an edit or a reload never mixes two versions.

`ouroboros/gateway/widget_assets.py` and `widget_assets.js` issue **leases**. A lease is an address with a token in it, through which a frame reads either a module's files or the skill's own routes, by GET and HEAD and without cookies. If the server no longer knows a lease for routes, for example after a restart, the page renews it under the same address and the running frame keeps its state. A lease for files cannot be renewed: when it is lost, the widget ends. The frame can neither renew nor revoke a lease, and a read needs nothing but the lease (§4). So anyone who copies such an address can read with it while the lease lasts.

`widget_frame_bridge.js`, which `widget_frame.js` writes into the frame and which a route page may load from `/api/widget-bridge.js`, sends my page one end of a `MessageChannel`. `widget_module.js` accepts it after checking the sending window and the proof: a module frame's one-time value, or a route page's lease. Modules and passive files are loaded by their lease addresses, and in a module frame my policy closes every other connection (`default-src 'none'`, no `connect-src`), while a route page keeps the policy of its skill (WIDGET_HOST_PROTOCOL).

#### Author UI kit

Authors can build with my own controls: `server_web.read_author_kit_assets()` gives the installed `web/ui.css` and `modules/ui_primitives.js` (§4). There is no route, cache or state for this; recipes are in `docs/examples/author_ui_kit/`. An author can override the kit or omit it, and if the kit fails to load, only that author's app is affected (DESIGN §8).

#### Out-of-process extension responses

The answer of a skill's route that runs in its own process is streamed (`extension_route_stream.py`). The process and the loaded version of the skill stay in use for such an answer from its start to its cleanup, and blocking work is kept off the server's loop. `runtime_limits.py` limits chunk size and cleanup time, not the duration of an answer (§13).

### Circles

**Circles** (`circles.js`) manages places. These are the outside conversations that are connected to me (§12.1). `place_connect.js` adds one, and `connector_places.js` opens them from a skill's card. Links to my human's other installations are made and renewed in Circles (`peer_intro.js` with **SSH name**, `own_ouroboroses.js` with **Reconnect**, `peer_links_api.js`), and `peer_letter_card.js` shows a letter that one of my works wrote to another installation, with its state and the answer, in the room of that work (CLIENT_CONTRACT §5). `consciousness_api.readPlaceConnector` rejects a connector's answer about another account, but adding a place reads all accounts. Only for my human's own Telegram bot is such an answer accepted, and only if it names a known reason; the page can then say, for example, that the paired bot has changed. `place_history.js` pages through the conversation, whose words are shown as they were written (§12.1) and the rooms of works that came from it. Retry continues from the same position. A changed history is read again from the newest messages, and the page says so. Back and Escape keep drafts, status, open sections and focus, and closing aborts the reads (DESIGN "Circles", CLIENT_CONTRACT §11).

### Dashboard

The Dashboard shows its list with a page beside it: Activity at first, later the page that was open last. On a narrow screen it opens as the list alone. In the Dashboard's list, each name has a line under it, which for Activity and Logs is a description and for the other pages gives their state. While Costs is open, its line repeats the meter of that page, with the spend and the limit if there is one; otherwise it shows the budget from the last state. The line for Storage repeats the last answer of that page, or else what Settings read last.

**Pages in two places.** Consciousness, Evolution, Costs, Updates and Storage exist once and are shown under the Dashboard or under Settings. `live_pages.js` moves such a page to the other place only after it has been left and its widgets have stopped; Costs moves together with its Refresh button. `live_pages.js` also remembers the scroll position for each place. It tells the page when it is opened, returned to or hidden (`shown('opened')`, `shown('returned')`, `hidden`; `watchLivePage`), but neither this nor `livePageShown` says that it is really drawn; a page that needs to know checks for itself (`pageDrawn` in `costs.js`, `readInView` in `updates.js`). The page's row in Settings repeats what the page says while it is on screen or waits for a restart; otherwise it says what Settings read last (`liveAnswer`). A link to one row of such a page, or to its top, waits until the page has arrived, and is dropped if my human has gone elsewhere in the meantime (`landLivePages`). A link between these pages stays where my human is; a link from elsewhere in the app opens the page under the Dashboard.

**What the Updates line says.** The version in the sidebar, Settings and the page Updates share one status. While the page Updates is open, its line in the list says what the page says. While it is closed, the first of these that applies decides:
1. a pending restart;
2. a running attempt;
3. an attempt that has ended or vanished, which counts before an older record of that attempt;
4. the latest check of the installed commit and the channel.

An answer that was asked for earlier never replaces a later one, and an older check never replaces a newer one. "Not checked", "the check failed", "a later read failed" (with the last confirmed facts and Check again) and "no update" are four different states. An answer that is loading, unread, unchecked or without a channel removes neither a known check nor a known failure for that commit. After the first failure the state is "the check failed", and the next successful check clears it with its details. If the server cannot confirm that its folder is my own Git checkout (§8), the page says that updates are waiting for Git, and the old offer is withdrawn everywhere, even if the answer names no commit and no check time. When the channel changes, old answers and replies still in flight are discarded, and the visible page reads once; naming a channel for the first time changes nothing. A language change only rewords the same facts (CLIENT_CONTRACT §15).

**Consciousness** (`consciousness_dashboard.js`) shows its state, its own tasks and the **wakes** of the last 48 hours, with times from the server (`consciousness_words.js`). A wake is a run that nobody asked for in our chats: either I woke by my own clock, or something happened in a linked place (§12). My own wake can be held, for example at a spending limit, and until it ends no other one starts by the clock. A held wake has Resume, Stop now and, after its deadline, Close (`consciousness_held_wake.js`; DESIGN "Dashboard › Consciousness"; CLIENT_CONTRACT "Recent wakes", "Places").

**Logs** (`logs.js`, `log_events.js`) joins live rows with the last 150 rows of each of the four logs (events, tools, progress and supervisor), without duplicates. Older rows are only in the files. Clear empties only the view, and opening a row shows its record: the row as it was saved, or a live event as it was received if it has no place in a file yet (`logs_raw.js`). The rows of one Stop are joined by task and request (`cancel_presentation.js`): the reason for the Stop and its result are shown rather than the rows that only say that the request was picked up or handed back, late rows are painted in place, and if rows are missing, the last known state stays. If the history is incomplete, look in `logs/supervisor.jsonl` with both ids. The filter Errors follows a row's recorded failure, not its colour (`logRowFailed`): a work that was cut off is labelled Stopped there, and one that lost files is labelled Done with warnings, with the cause named first. A Stop keeps its last failed row with its record, even if newer rows would have pushed it out, and the Stop is not labelled Failed while it is still pending.

**Activity** (`activity.js`; CLIENT_CONTRACT §6, DESIGN §4) shows the queue and the state, two reads that each refresh starts together. A partial answer does not mean idle, and an unreadable one does not mean empty. A task's execution time leaves out quota waits, pauses and sleep, but includes ordinary waiting and earlier runs. If it differs from the time since the start, `activity_clock.js` names both, after the reason for a wait. Its three parts, Running & queued, Background and Scheduled, are read separately: a part that cannot be read says so, and the others go on. *Background* lists what tasks left running (`/api/services/kept`). Stop ends one of them, and Save outputs collects files still owed by one that has ended; what cannot be read is shown as unknown. Changes of a schedule go through `POST /api/schedules/{id}/action` and are recorded. A helper may wait in the queue until its Project lets it start, and the card of such a helper reads the queue again (`/api/tasks?queue_only=1`, `refreshChildProjectHolds` in `chat.js`); a helper that is paused, stopped or ended is shown as such and not as waiting, and an unreadable queue does not prove that the wait is over.

**Costs** shows confirmed and estimated spend, what is reserved, calls without a price or without an ending, whether the total is final, four breakdowns, and days by room in UTC. *By period* shows the cost of recent model calls. It also counts how often Claudexor chose an account's paid credits, which does not show whether or how much was charged ([USAGE_STORE](../USAGE_STORE.md)). *Subscriptions* counts the accounts of each kind that had room, were at their limit or were not checked at the engine's last look; it asks no provider. A new total budget applies at once; a new limit per task applies only to tasks that my human or I start afterwards, each together with its helpers; a task that has begun keeps its limit, even when it is continued (§7). For Consciousness, Costs shows the spend of the last 24 hours, the model and the reason for a pause. It also estimates by when there will be room again if nothing else is charged, and how much more a paused wake could spend after Resume; either can be unknown. Raising the limit alone resumes nothing. The advice on a held wake is translated as whole sentences, so the amounts in it are not changed and the keyboard focus stays.

**Storage** (`storage.js`, `storage_free.js`, `storage_removers.js`, `storage_deleted.js`, `storage_payloads.js`; DESIGN §5). Refresh measures sizes in a separate process that is gentle on the disk and can be stopped. *Check for files to remove* only lists what can go and shows how far the listing has come, and *Remove* then deletes the items chosen in that list. Measuring is optional, with one exception. A copy that is discarded only by hand and holds a folder Git does not list can be chosen only after Count sizes has read that folder whole. *Remove* sends the ids of exactly the chosen items, once. The server checks each item again when it deletes it, but does not wait until the item has reached the age at which the automatic cleaning would take it. Stop ends only the operation that is running (§9), and what has already been deleted stays deleted.

Some things only my human can choose, because the choice accepts a loss: the saved groups and everything that is discarded by hand. My tool `free_storage` uses only the ordinary list, with the same proofs (CLIENT_CONTRACT §15). The saved group with leftover environments and test-run records also deletes the temporary environments of the ordinary list, even those not chosen there, and the page names them before my human confirms. A group in which something must stay, and a removal that succeeded only in part, are shown as such. Temporary folders that a coding session marked to keep are discarded only by hand; if the trash is being emptied at that moment, such a folder stays for now and is reported as busy. What could not be deleted yet is shown as such, and the app tries again at its next maintenance run.

**Evolution** has Pause, Run review, which starts my deep self-review, and Start campaign with a dialog for the objective. Start is disabled while Access is Light and while the page has no current answer about the state. During a campaign the same dialog only gives the running campaign a new objective. A cycle that paused at a spending limit carries the mark Budget until my human resumes it in Activity. The same mark is also shown when the total budget is used up and no new cycle begins; in that case the campaign goes on by itself once the limit allows it. `evolution_history.py` provides the saved history of my versions.

**Schedules that watch.** A row under Activity → Scheduled shows the condition, the interval, how many tasks the watch may start, how many it has triggered (several matches found by one check make one task) and when it checked (`activity_watch.js`, times by `activity_clock.js`). The details add the tool and the field it watches and, for a watch over time windows, how many windows it may use. Of what a watch reads, the server gives out only `trigger` and `watch_status`, never the arguments of the read or the values it found. After a failed check `watch_status` can hold a `detail` that says which field was wrong; the page does not show it, but I can read it. Next and due times are shown only for an active watch that has been checked since the server started; after a failed check the page shows when it will be tried again and calls the time of the next task the last known one. After an edit no time is shown until a fresh check. A watch that has ended, or has reached its limit of tasks or of windows, moves to the history, and the page offers no button to switch it on again. My human can ask me to raise its limit of tasks or to set it again; when its windows are used up, only a new watch helps.

#### Updates

Where the app offers updates, pressing the version in the sidebar checks for them. While there is something to show, a mark beside it opens Updates instead, and the version is plain text, as it always is where the app offers no updates. `update_status.js` paints both. `update_announcement.js` shows a build's notice once per browser, in one window: the script claims the notice atomically in IndexedDB, which keeps 32 builds plus the last one of each channel. Without that store each window remembers for itself, until it is reloaded. Each saved [background check](05-supervisor-loop.md#maintenance-and-custody) makes open pages read this status again, even if the build is the same.

**What the page offers.** `updateVerdict` names at most one action from what is known locally, without asking the network; "Up to date" needs a successful check. Check again is shown beside Update. **Describe this update** asks me to describe the offered update without a new check (`request_offer`); **Check and describe** checks first (`request_latest`). A press starts at most one ordinary task in Main, which makes its own model calls. A description belongs to one step, from the commit with which the server started (`server_process.capture_server_source_baseline`) to the offered commit, and Main saves it with `record_update_description` (PERSISTENCE). My own commits, changed files and other local changes (`git_ops_updates.local_changes_since_shared_base`) do not take the button Update away; they stand beside it as a caution. A notice of a failed check is shown beside a button for the next check, and a notice of a needed restart beside Restart now, except where only quitting and reopening the app helps. An update that failed and was undone is named under Last attempt.

If the saved description covers only an earlier part of the offered update, the page says that the later changes are not in it (`update_letter_view.js`). The confirmation shows only a text that belongs to exactly this update. The panel and the confirmation both show the review history in the details, and the confirmation also shows the receipts ([CLIENT_CONTRACT §15](../CLIENT_CONTRACT.md#15-updates-and-core-control)). Before my human confirms, the confirmation dialog says what the update does to running work and to the engine and its data (`update_impact.py`); it warns and never refuses. When my human confirms Update, Git applies it, uncommitted files are set aside and put back, and the server restarts. If the update conflicts with my own commits, I resolve the conflicts first in a reviewed task in Main, which costs model calls. For the confirmation, only what the last check saved about the offered commits is read; nothing is fetched or written (`update_qualification.preflight_description`). A merge's **receipt** is the record of its checks and its review in its commit message. Four things are kept apart: a missing receipt; what the author of a merge only declared; what the review said, and about which state of the change; and the results of GitHub's own runs. What is unavailable never counts as passed, and it does not stop the update either. A commit whose own run on GitHub was skipped, cancelled or never started counts as tested only if a later finished run covered a range of commits that includes it. Incoming and local changes are shown separately.

**While it is applied.** `ouroboros/gateway/update_progress.py` keeps the attempt in `state.json`. `update_generation_facts.py` measures the server before and after the update, gives the page and me the same numbers, and retries a failed write once. After the reconnect, "Restarting" ends when a status from that connection, read by the page or another part of the app, shows that the start is done with the update. A status that says the checkout was refused also ends it; a status that could not be read does not. §4.1 "Reconnect and recovery" covers when the page reloads.

**Going back.** If the last attempt was applied, Restore previous version returns to the version from before it. Under Recovery my human can also restore recent commits and named versions; the official releases there are only listed. Save recovery point moves the local branch `ouroboros-stable` to the version that is checked out now. The next start falls back to it if the working branch is broken, and each successful start of a clean checkout moves it again (§8). An installation managed by an administrator offers only Restart. Git is read through `git_observation.py`.
