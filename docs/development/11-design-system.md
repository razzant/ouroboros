# Design System

Read this before you change what the owner sees, in `web/` or in a message that the host sends.

`docs/DESIGN.md` says what a size, a colour or a word of the interface means to the owner. This chapter says how the code keeps that meaning. Scripts named without a folder are in `web/modules/`, Python files in `ouroboros/`. The app (`web/index.html`) and first-run setup (`web/onboarding_template.html`) load `web/ui.css` before the sheets of their pages.

### Tokens and primitives

**Change the part, not the screen.** A part is what many screens share, such as a button or a field. `web/ui.css` draws the parts, `ui_primitives.js` holds their code, and a page's sheet only arranges them. A copy of a part in a page's sheet or script is a finding in review, and so is a rule that restyles a part through the page around it (CHECKLISTS item 26).

The register, a comment in `web/ui.css`, lists each part, its states and what a page may not change. A new part needs an entry (`web/tests/ui_primitives.test.js`). When you change a part, name every screen that uses it in the commit or review note.

**Size a control through its tokens,** the CSS variables that hold shared values. In our own pages `web/ui.css` locks the sizes of buttons, tabs, filter chips and segments with `!important`. Instead set `--control-h` or another token that the comment above the lock names.

**A colour on a button means something,** such as saving or deleting. An ordinary command is neutral (`.btn-default`).

**Show the result of an action beside its control,** with `setResult`. A toast, a short notice that goes away by itself, is only for passing news. A failure that can be tried again stays beside its control, and an outcome still open stays in the view that owns it. For a failure give `setResult` the whole answer of `errorWords(err, { authored: 'server' })` (`true` for a skill's), so that the raw text stands behind Details. A warning or a failure stays until the next result or an edit in the same form (`clearResultOnEdit`).

**Keep `ui_primitives.js` free of the app,** because a skill may load this one file into its own page. It imports nothing, makes no network calls and does not touch the document on load.

Code: `web/ui.css`, `web/style.css`, `web/settings.css`, `ui_primitives.js`, `toast.js`, `ui_helpers.js`; `tests/test_design_system_css_static.py`.

#### Text and colour

**Give a text its size and its colour as tokens.** A rule with a size (`--type-*`) and no colour takes the colour around it, so a side note looks as important as the value beside it. Only review finds that. Tests refuse a font size written as a number below 12 px, capitals made by CSS and a second `'SF Mono'` font list beside `--font-mono` (`tests/test_web_typography_static.py`, `tests/test_design_system_css_static.py`).

**Leave no variable without a value or a reader.** An unknown name silently takes another value. Repair it with an existing token, and never redefine a shared palette name for the whole app or an ordinary page. Only a surface with a strong colour of its own, on which text, marks or the focus ring would vanish, sets the names it needs on its own selector.

**The theme belongs to the client, not to the server.** `web/theme.js` alone keeps the choice of Light, Dark or System. It is never saved with the server's settings, so two devices may differ (`web/tests/theme.test.js`, `tests/test_appearance_scope.py`).

**A fixed colour is right in one theme only.** Take tokens for status texts, warnings and charts. CSS cannot read a variable inside a `data:` URL, so cut an SVG's shape with `mask-image`; only `--select-arrow` keeps a whole URL for each theme. A drawn chart follows the theme through `onThemeChange` (`theme_palette.js`); release that subscription with the view (`tests/test_appearance_static.py`).

#### Windows and early pages

**Start every window with `webview.start(private_mode=False)`,** because private mode erases cookies and local storage, and so the theme. Add a new launcher module to the list in `tests/test_appearance_static.py`. Quit and reopen the built app to see whether the choice persists.

**The frame of the window follows what the page declares.** Add no frameless window, which loses the system's buttons, and no unmeasured gap for a title bar.

**A page that must answer before any file can load,** such as login, is built by `ouroboros/standalone_page.py`.

Code: `launcher_appearance.py`, `launcher_window_chrome.py`; `tests/test_launcher_appearance.py`, `tests/test_launcher_window_chrome.py`, `tests/test_window_chrome_browser.py`, `tests/test_theme_before_interface_browser.py`.

### Layout and containment

**One header for every page.** `renderPageHeader` draws it for a page and for a Project's room, and the page's commands, Refresh included, go into it. A page that passes its own `leadHtml` must put the empty place for Back into it (`data-page-return`). A jump to another page goes through `showPage` in `web/app.js`, because the page that is left may refuse.

**The pages of a section are a vertical list; a few short choices are a strip of segments.** `bindTabStrip` owns the selection and focus of Dashboard's list; destroy the binding with the page. Take a strip from `renderSegmentedField` or a `strip` row in Settings, and never measure it. Build nothing on `renderTabStrip`.

**A list editor keeps the owner's place** (DESIGN "List editors"). Reveal and focus an added entry with `revealNewRow`, and after a removal its neighbour or, in an empty list, Add. As a rule a fault appears only when the owner presses a button that needs the entry, such as Save. Patch marks, switches and open sections in place, and keep focus and reading place when a saved list is drawn again. Never count on a click to focus a button, because in WebKit it may not.

**What scrolls fades at its edge,** except the Widgets board and the feed of a room. Put `.scroll-fade-y` or `.scroll-fade-x` on the scrolling body, never on the box around it.

**Never move a card whose widget runs in an `<iframe>`.** A moved frame loads again and starts from the beginning. `applyMasonry` closes the gaps between cards without moving one.

**Keep the look out of scripts and markup.** A script changes the look only through classes, state attributes, tokens and `hidden`. A new or changed fixed `style=""` or `.style.<property>` is a fault to remove before the commit; review only advises, and no test checks it. The exception is a value known only while the page runs, such as a measured size, in a custom property like `--chat-input-height`.

Code: `page_header.js`, `page_navigation.js`, `ui_helpers.js`, `masonry.js`; `web/tests/page_header.test.js`, `web/tests/segmented_field.test.js`, `web/tests/scroll_fade.test.js`, `web/tests/masonry.test.js`, `tests/test_segmented_layout_browser.py`, `tests/test_available_subagents_ui_static.py`, `tests/test_ui_smoke_agents_panel.py`.

#### Width, overflow and WebKit

**Let the container decide, not the window.** A page sits beside the sidebar, so the window's width does not tell how much room a column has. Never let a control widen its column: let grid tracks give way with `minmax(0, …)`, and let what does not fit wrap. Where the layout must change, use a container query, because `tests/test_design_system_css_static.py` refuses new `max-width` media queries. Only the switch between sidebar and page follows the window.

**Wide content scrolls in its own box.** Code, tables and long filter rows take `overflow-x: auto` themselves, never the page body. `overflow-y: auto` makes the other axis `auto` too, so one wide line can scroll the whole page.

**Two repairs for WebKit stay,** though Chromium does not show what they are for. WebKit is the engine of iPhones and of the macOS window.

- `select.ui-control` clips its value, or a long value makes the page scroll sideways.
- A grid that is itself a size container never uses `auto-fit`, because older WebKit gives such columns no width there. Use `auto-fill` if every column is filled, else make the element around the grid the container.

**Use `:has()` only on the element the rule styles,** never `.a:has(.b) .c`, or WebKit can re-check the whole document on every change. As slow are two forms: a combinator inside `:is()`, `:where()` or `:not()` in its argument, and `:has()` on an element that holds the rows of a room, `body` and `:root` included. Never test `:empty`, `:focus` or `:focus-within` inside `:has()`, because WebKit keeps its first answer. The same static test refuses them all.

### Words and values

The overlay (`i18n.js`) translates the English words of the page where they stand. It asks for a translation of every text with words in it that carries no mark, and what it has asked for stays in the dictionary. So a name or an error text that you leave unmarked ends up there as if it were a label (ARCHITECTURE §10 invariant 29).

- **A fixed label** needs nothing, except in chat, cards, logs and file views, which the overlay skips: there use `tx`.
- **A phrase that holds a value** goes through `fmt('Use {name} in rotation', { name })`, and you escape the result as usual. If the value is itself a word of the page, pass it as `{ date: { own: '3 Nov' } }`, or it stays English.
- **A phrase next to other words** is joined to them by ` · `, is a sentence of its own or stands inside one more `fmt`; otherwise the whole line counts as a new label. A plain sentence beside it goes through `tx`; inside another `fmt` pass it as `{ own: … }`, between ` · ` as it is.
- **A bare name, path, id or error text** stands in an element marked `data-i18n-authored`, also inside a sentence. `setResult` takes `authored`, and `showToast` takes `translate: false`.
- **An answer of the server** stands in an element marked `data-i18n-server` (`setResult` takes `authored: 'server'`, `showToast` `translate: 'server'`, a phrase takes `failureValue(err)`). It is translated only if the host's own files spell the whole of it, so one with a name in it stays as it came. An answer of a skill keeps the mark `data-i18n-authored`.
- **A name in the `title`, `aria-label` or `placeholder`** of an element whose own words are translated needs `data-i18n-skip-attrs` on that element.
- **Words that a screen composes itself** and says again when the language changes stand in an element marked `data-i18n-skip`. Its `title` and `aria-label` are still translated.

With `web/tests/helpers/overlay_page.js` the test of a screen reads what is asked for and what is not.

### Chat surfaces

These rules bind the web code and the Python code that sends messages to Main or a Project's room. How the data flows is in ARCHITECTURE §3.1 "Chat and Projects".

#### Controls, questions and results

**One intent, one control.** Whatever the owner may want to do has one control, built by one module wherever it appears. Call the function that builds it, or write that function before the intent appears in a second place. So only `project_reference.js` builds the link to a Project (`web/tests/project_reference.test.js`).

After you add or change a control's text, run `python scripts/regenerate_inventories.py`, read the neighbouring rows of `docs/inventories/UI_CONTROL_TEXT_INVENTORY.md` and name them for the reviewer. `tests/test_generated_inventories.py` refuses a stale list, but only review judges whether two controls mean the same.

**A question from a Project appears whole in Main.** Build the copy with `buildQuizCard`, which builds the original too, and never as a shorter form. A copy leaves Main only while nothing of it is in view, and the original never leaves the Project.

Add a new state of a question to the browser (`question_presentation.js`), to the host (`project_dialogue.QUESTION_STATUS`) and to `web/tests/fixtures/question_presentation_parity.json` in one commit. Answering and closing go through `POST /api/decisions`. Only `showSecretHitl` asks for a secret, such as a key. Its answer is refused there and goes, like its cancel, to `POST /api/decisions/secret`.

**The host decides what waits for the owner.** Read `requires_owner_action` on a wait for model access, never the displayed reason. Ask `ouroboros/work_stop.py` whether stopped work can be resumed and why it stopped. A technical reason why saved work cannot go on is recorded with `refuse_continuation` and read with `continuation_refusal`, never as a stop.

**A Project's result in Main** (DESIGN "Project completion mirror"). The row in Main carries the mind's final answer whole or, above a size limit, not at all. Give it no expand button and no file list, because the complete answer and its documents open in the Project. That a file can be opened never proves that the owner has received it.

Three rules keep a question or a result from being lost or shown in the wrong room:

- Save the room of a question, or of a result's copy in Main, before anybody sees it, and keep it if the work later moves to a Project.
- Count delivery as done only once the row is stored in chat history and a result's sending is confirmed. Until then the task record keeps the complete message, because the bounded list of retries may drop it.
- If nobody can tell whether the first sending of a result succeeded, record that and do not send again.

**The reader for files and pictures** never reads a path on the disk, only the message's own copy (DESIGN "Document reading").

Code: `chat.js`, `chat_decision.js`, `main_waiting.js`, `project_answer.js`, `work_portal.js`, `routing_receipt.js`, `document_reader.js`; `tests/test_main_decisions.py`, `tests/test_main_question_lifecycle.py`, `web/tests/main_decisions.test.js`, `web/tests/question_mirrors.test.js`, `tests/test_main_shared_state_browser.py`, `tests/test_project_completion_mirror.py`, `tests/test_quiz_delivery_recovery.py`, `tests/test_main_terminal_delivery.py`, `web/tests/document_reader.test.js`, `tests/test_ui_document_reader_browser.py`. No CI job runs `tests/test_main_answer_census_first_browser.py` and `tests/test_main_materials_browser.py`, so run them yourself.

#### What messages, cards and the header say

**Who speaks.** Python code that sends a chat message stamps its author before saving or replaying it: `role="system"` for words of the host, with a `system_type` for their kind. Nobody infers the author from the text or the kind. Classify a new kind or a new sender in `tests/test_host_message_voice.py`. Review checks this too, because the test cannot follow every call.

**A fact of the host about a task belongs in that task's card,** never in a bubble of its own, except the incident that ended a root task. While there is no card, it stands alone as a System row; only a stopped service or a progress note of the host can open a card. Stamp it with `card_row` (`timeline` or `reviews`) and a stable `card_row_id`, and `chat_row_placement.js` places it, live and from history alike. Add no list of row types in the browser.

**Narration leads, routine evidence stays compact.** Of the notes about a task only narration, what the mind says about its work, may become the card's title or the line of a closed card. Its producer marks it, and the model's thinking never becomes either. Ordinary tool calls fold into one row, while a failed step, a wait or a review keeps its explanation and controls. When several snapshots of one turn arrive, a missing field is unknown, not zero, so the shown value stays.

**How a task ended** is decided once on the host (`ouroboros/outcome_ending.py`) and once in the browser (`log_events.js`). A new axis, status or reason goes into both and into `web/tests/fixtures/outcome_phase_parity.json` in one commit. Whatever shows an outcome takes its word from there, through `project_dialogue.outcome_phase` or, in the browser, `taskTerminalPhase` and `taskPresentation`.

`Stopped` covers a stop that somebody chose and a cut by a cause outside the work, so ask the classifier (`FELL_SHORT`, `taskFellShort`) which of the two it was, never the word or its colour. A diagnostic that ends nothing never changes the state of the task, and an unknown event gets no severity in chat from words in its name (BIBLE P5).

**Who did the work, and on which model.** Never fill one of these facts from another or from prose, or a model that was only asked for would pass for the one that did the work.

- `executor_observation` is what a delegated run, the work of an outside agent, last reported while it was running.
- `execution_evidence` and `actual_substrate` are what the records of the runs prove. If they are missing, they leave open whether a run took place; with `evidence_read_failed` the recorded starts are only a minimum.
- `model_execution` names the task's own models, not an outside agent's: the one asked for first and the one that gave the last usable answer, not who worded the final text. Later updates of the same attempt keep it.

Names and icons of outside agents come only from `harness_presentation.js`.

**The chat header** shows running work only when `/api/state` names it; a frame of the socket never does that. A failed task does not by itself mark the header, raise a toast or count as unread. A toast needs a typed incident. Only a new message that stands on its own in the conversation counts as unread, never a row inside a card.

**Room work status.** The host decides the state, controls and mark of each work and of the room, and every surface shows that one decision. Derive none of them in the browser, which adds only the few facts it alone knows, such as a lost connection. Add no second tree of cards, no polling and no store.

Code: `work_status.js`, `room_work.js`, `task_phase_chip.js`; `tests/test_progress_narration_voice.py`, `web/tests/chat_activity_block.test.js`, `tests/test_executor_observation.py`, `tests/test_task_model_execution.py`, `web/tests/task_result_reconciliation.test.js`, `web/tests/harness_presentation.test.js`, `web/tests/chat_header_census.test.js`, `web/tests/work_status.test.js`, `tests/test_floating_material_static.py`, `tests/test_work_list_panel_browser.py`.

#### Keeping the reader's place

**Chat viewport invariant.** The line the owner is reading stays put, and a reader at the end keeps following new messages. `chat_reading_position.js` alone keeps this promise. For all other code it means:

- **Change the feed only through the room's `withStableViewport`** (`chat.js`), late additions such as finished Markdown included.
- **Inside such a change, read the layout before the first write**, or ask for it through `measure` in `layout_batch.js`. A read after a write makes the browser lay out the whole page again (`tests/test_chat_history_paging_browser.py`).
- **Add no scroll correction of your own.** The reading position notices unannounced growth and takes the shift back. A jump that the owner asked for is no such correction (`land` in `main_waiting.js`).
- **Read no layout while a scroll event is handled.** Read it in the next animation frame, or WebKit can lose the place of a box.
- **Test in Chromium and in WebKit,** because the feed switches off their own anchoring (`tests/test_feed_session_replay_browser.py`).

Code that keeps a reading position never writes it while the owner's own scroll still moves the box, or WebKit leaves an empty band; only following the newest message writes at once. Such code moves a box to a position (`scrollTo`), never by a difference (`scrollBy`), because under a page zoom WebKit moves the screen by the wrong distance.

The composer, the field in which the owner writes, lies over the end of the feed. One empty flex item (`::after` of the feed in `web/style.css`) keeps the last message clear of it. Never replace it with bottom padding, because WKWebView can leave that out of the area that scrolls. Playwright shows none of these three faults. After a change here test on a Mac: scrolling in a WKWebView window with a page zoom, the composer with the check in `devtools/macos_wkwebview/README.md`.

**History pages and reconnect.** A read of the history updates the rows on the screen and does not draw them anew, so a selected or opened element stays the same element. History rows never mark work as running and never overwrite a newer live ending. Judge how complete the history is by the stretches really delivered, never by dates, shared ids or a cursor that has run out (`web/tests/chat_history_integration.test.js`, `web/tests/chat_history_loading.test.js`, `tests/test_history_room_pages.py`).

### Responsive and accessible behavior

Look at navigation, headers, controls and dialogs at their narrowest width, and at long names between phone and desktop. Text must keep its space, the focus its order, and every action must work with pointer and keyboard.

A native control that spills out of its column shows only in WebKit (`tests/test_ui_settings_overflow_browser.py`), a grid in every engine (`tests/test_ui_settings_grid_tracks_browser.py`). Check the scroll container's `scrollWidth`, because `documentElement` hides inner overflow. `tests/test_design_system_gate_browser.py` fails if any page scrolls sideways.

A visible change needs pictures of the real flow in its changed state with realistic data, and somebody who has looked at them (CHECKLISTS item 11(i) and item 26).

### Browser dialogs

In `web/modules` ask the owner through `openConfirmDialog` from `confirm_dialog.js`, never through `window.prompt`, `window.confirm` or `window.alert` (`tests/test_web_dialogs_static.py`). Check the confirmed result itself: an input dialog returns `{confirmed, value}`, which is truthy even after Cancel. Pass the dialog into the function of a critical action, as `confirmAndSendRestart` in `chat_activity.js` does, so a test can supply each answer.

`ui_interactions.js` owns the focus of dialogs, the menus, the place of popups and the Enter key of message fields:

- Mount a `.ui-popup` outside every element that would clip it.
- Release a binding before you remove its element, and close a menu before its action opens a dialog.
- Bind a message field to its Send button with `bindEnterSubmit`, and add no second way to send, so that a held key sends once. The composer passes its own send, so `/panic` goes out even while the button is disabled.

Tests: `web/tests/ui_interactions.test.js`, `tests/test_ui_quiz_comment_only_browser.py` (no CI job runs it).

### Declarative widgets

A declarative widget is a list of components that the app draws, a module widget runs its author's script in a frame, and a route widget shows a page of the skill in a frame. `docs/CREATING_SKILLS.md` says what an author may declare, ARCHITECTURE §3 "Extensions and Widgets" how the app shows it. For the components that the app draws:

- Every component keeps one identity, and new data updates elements in place, so what the owner typed survives.
- Whatever a component starts, such as a timer or a stream, ends with the one function that the mount returns.
- What an event draws through `subscription.render` only shows data. The validator refuses every active component there, or an event could inject an unchecked control.
- A password stays in its field and never enters the values the page keeps.
- Escape each text and attribute for the place where it lands. Media come only from a route of the widget's own skill or from a base64 `data:` address of a listed type.
- Every chart gives its numbers as a table too.
- When the widget list cannot be read, keep the cards and offer Retry. Never remount the whole board: every running widget would start over.

Code: `widgets.js`, `widget_render.js`.

### Widgets in a frame

Every frame has an opaque origin, never `allow-same-origin`, so skill code cannot read the app's page, cookies or storage.

A native module (`entry_type: module`) loads only the files its widget declares, as the host captured them and checked them against the reviewed release. The frame reads them through a lease, an address that expires unless the page around it renews it. Keep lease controls out of reach of the bridge, through which the frame talks to the page. When a module is published anew, end the old mount before you start the new one. Test with relative imports, behind a password and from a non-loopback address, because loopback bypasses the password gate.

In a module widget a click handler on a link that calls `OuroborosWidget.openExternal(url)` or `window.open(url)` must also call `event.preventDefault()`, or the link is requested twice. Both refuse a link without a fresh press of the owner, so call them before awaiting anything.

Code: `widget_module.js`; `web/tests/widget*.test.js`, `tests/test_widget_esm_browser.py`, `tests/test_widget_asset_leases.py`, `tests/test_widget_route_leases.py`, `tests/test_widgets_ui_browser*.py`.

### Optional author controls

`web/ui.css` and `web/modules/ui_primitives.js` are also a kit that a skill may use on its own page, so a change in either changes those pages the next time they are opened (ARCHITECTURE §3 "Author UI kit"). A skill serves both through its own route with `ouroboros.server_web.read_author_kit_assets(request.app.state.repo_dir)` at each GET, never when it registers. Give this function no cache, no endpoint in the core and no way around the sign-in. The kit stays optional, and an author may override any part of it (`tests/test_author_ui_kit.py`, `tests/test_author_ui_kit_browser.py`).

### Invariant: notifications ring for live events only

`docs/DESIGN.md` §9 decides when an alert calls the owner back. The page has one notifier, and `web/app.js` attaches it once, to the socket that all rooms share; the code of a room never attaches one. Only a frame that arrives live can ring. Code that reads history, catches up after a reconnect or paints again never calls the notifier.

Hidden traffic, other agents' traffic, live events of a known helper and frames of a Project that stays unknown are silent. Give each ending of a task one key, so that it rings once. A click on a notice from a Project looks the room up in the full registry, never in the sidebar.

Keep the preferences in this browser, outside `/api/settings`. A live alert never asks the system for permission; only the owner's own switch or test may. For a live alert the app's own tone plays only when the system's alert has definitely failed, and only if the system allows alerts and their sound. When the system does not answer, show nothing more, because its alert may still appear. Add no field for importance, no matching of words and no model call.

Code: `notifications.js`, `chat.js`; `web/tests/notifications*.test.js`, `tests/test_notifications_browser.py`.
