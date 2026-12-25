# Design System

Read this before you change what the owner sees, in `web/` or in a message that the host sends.

`docs/DESIGN.md` says what a size, a colour or a word of the interface means to the owner, and this chapter says how the code keeps that meaning. It states rules, not values, because values live and change in the stylesheets. Dialogs are covered in ARCHITECTURE §3 "Navigation and shared UI contracts", the loading of a page and themes in §3 "Theme, frames and alerts".

The app (`web/index.html`) and first-run setup (`web/onboarding_template.html`) both load `web/ui.css` before the sheets of their pages.

### Tokens and primitives

**Change the part, not the screen.** A part is a piece of the interface that many screens share, such as a button, a field, a switch or the line with an action's result. `web/ui.css` draws the parts, `web/modules/ui_primitives.js` holds the code for fields, states and results, and page stylesheets such as `web/style.css` and `web/settings.css` only arrange them.

The register, a long comment in `web/ui.css`, lists each part, its states and what a page may not change. `web/tests/ui_primitives.test.js` compares it with the sheet both ways, so a new part needs an entry. When you change a part, or answer a remark of the owner about one, name every screen that uses it in the commit or the review note, because the change reaches them all. Which screens need screenshots depends on the risk (CHECKLISTS item 11(i)). When you change cards, `python -m tests.card_gallery_stand serve` shows them in their rare states.

A copy of a part in a page's sheet or script is a finding in review, and so is a rule that restyles a part through the page around it (CHECKLISTS item 26). Tests refuse only some copies, a switch or a Back button of your own for example, so review looks for the rest (`web/tests/ui_primitives.test.js`, `tests/test_design_system_css_static.py`).

**Size a control through its tokens,** the CSS variables that hold shared values. In the product's own documents, whose root element has the class `ouro-ui`, `web/ui.css` locks the height, padding, border, corner and text size of `.btn`, `.app-tab`, `.filter-chip`, `.theme-choice` and `.ui-segment` with `!important`, so a page's sheet can change nothing there. Set a token from the comment above the lock instead, on the control or around it: `--control-h`, another `--control-*` or `--button-font-size`. A `.ui-segment` keeps `height: auto`, takes `--control-h` as its least height and has fixed padding above and below.

**One button in three tones** (DESIGN principle 4). An ordinary command is neutral, `.btn.btn-default`. It is filled with a colour only where the colour means something, such as saving or deleting (`.btn-primary`, `.btn-save`, `.btn-danger`, `.btn-warn`), and a quiet command has no body at all (`.btn-ghost`).

**Show the result of an action beside its control.** `setResult` writes it into the `.ui-result` line, after the control in a `.ui-action-row` or, in Settings, under its row. A place without such a line uses the shared toast, a short notice (`showToast` in `web/modules/toast.js`), but only for passing news, because a toast goes away by itself. A failure that can be tried again stays beside its control, and an outcome that is still open in the view that owns it. For a failure pass `errorWords(err)` to `setResult`: it takes the sentence from the server's answer, or else from the error's status and code, and the raw text goes behind Details. With `ends: true` a plain acknowledgement, such as Saved, ends by itself. A warning or a failure stays until the next result or, through `clearResultOnEdit`, until an edit in the same form, because the owner may not have read it yet (DESIGN §4). Use the same working, warning, error and destructive tones on every page. `web/tests/ui_primitives.test.js` pins these functions; review checks that the pages agree and that a toast was the right place (CHECKLISTS item 26).

**Keep `ui_primitives.js` free of the app,** because a skill may load this one file into its own page. It imports nothing, makes no network calls and does not touch the document on load (`web/tests/ui_primitives.test.js`). `ui_helpers.js` and `utils.js` re-export only a few helpers, so import `setResult`, `clearResultOnEdit` and `errorWords` directly.

#### Text and colour

**Give a text its size and its colour as tokens.** A rule with a size (`--type-*`) and no colour takes the colour around it, so a side note looks as important as the value beside it. Only review finds a missing colour. `tests/test_web_typography_static.py` and `tests/test_design_system_css_static.py` read all our sheets. They refuse a font size below 12 px written as a number in `px`, `rem` or `em`, capitals made by CSS and a second `'SF Mono'` font list beside `--font-mono`, which the reader for files and the code editor share.

**Leave no variable without a value or a reader.** The first of these tests also checks that each `var(--x)` of the app and setup is declared in that document's sheets or written by a script, and that each `:root` token of `web/ui.css` has a reader. An unknown name silently takes its fallback or an inherited value, and a token nobody reads is a sign of values written by hand. Repair an unknown name with an existing token, and never redefine a shared palette name for the whole app or an ordinary page. Only a surface with a strong colour of its own, on which the usual text, marks or focus ring would vanish, sets the names it needs on its own selector. Such are `.nav-ouro`, `.nav-row.active` with its pin and menu, and the dark room bars.

**The theme belongs to the client, not to the server.** `web/theme.js` alone keeps the choice of Light, Dark or System and its control. The choice is never saved with the server's settings, so two devices may differ (`web/tests/theme.test.js`, `tests/test_appearance_scope.py`, `tests/test_theme_browser.py`).

A fixed colour is right in one theme only, and CSS cannot read a variable inside a `data:` URL. So for an SVG written into a sheet, keep the whole `data:` URL in a token of each theme, or cut its shape with `mask-image` out of a background that takes a token. Take tokens, never raw colours, for status texts, selected controls that warn and charts the app draws. `tests/test_appearance_static.py` checks the SVGs, the status texts and the charts. A drawn chart must follow a theme change, so subscribe with `onThemeChange` (`web/modules/theme_palette.js`) and release the subscription with the view.

#### Windows and early pages

**Start every window with `webview.start(private_mode=False)`,** because private mode erases local storage, including the theme, whenever a window opens. `tests/test_appearance_static.py` checks the launcher modules that it lists, so add a new one there. After changing a launcher, quit and reopen the built app, because only that shows whether the choice persists.

**The frame of the window follows what the page declares.** On Windows the caption is light or dark after `theme.js`, never in the exact colour of the page (`ouroboros/launcher_appearance.py`, `tests/test_launcher_appearance.py`). On macOS the title bar is transparent, with measured room for it, when the page has the meta tag `ouroboros-window-chrome` (`ouroboros/launcher_window_chrome.py`, `tests/test_launcher_window_chrome.py`, `tests/test_window_chrome_browser.py`). Add no second theme store, no frameless window, which loses the system's buttons, and no unmeasured gap for a title bar.

**A page that must answer before any file can load,** such as login or a launcher window, is built by `ouroboros/standalone_page.py` with `theme.js` and `ui.css` inlined (`tests/test_theme_before_interface_browser.py`). A window's first frame and the page Telegram shows while connecting cannot load even those files. They restate a few palette tokens, which `tests/test_appearance_static.py` compares with `web/ui.css`.

### Layout and containment

**One header for every page.** `renderPageHeader` (`web/modules/page_header.js`) draws the header of a page and of a Project's room, and the body scrolls below it. Give the header the page's commands, Refresh included. A simple page such as Files passes them as `actionsHtml`. Settings, Dashboard and Extensions show a list beside the open page, so their controls and the place for Back go into `leadHtml`. A Project's room passes its buttons as `trailingHtml` (`web/tests/page_header.test.js`).

Without `leadHtml` the header leaves an empty place for Back. A page that passes `leadHtml` puts this place into it, `<span class="app-page-return" data-page-return></span>`, or Back has nowhere to stand. `bindPageBack`, which `web/app.js` calls once for the whole app, fills it with the way back from the topmost open page. A jump to another page goes through `showPage` in `web/app.js`. It first asks the page that is left, which may refuse, and then opens the new page and its way back in one step (`web/modules/page_navigation.js`).

**Dashboard's list is a vertical list of tabs.** `bindTabStrip` in `page_header.js` owns its selection, ARIA states and keyboard focus, and the page's own callback loads and shows the chosen panel. Destroy the binding with the page. `renderTabStrip`, which draws a horizontal strip, has no caller. Build nothing on it: the pages of a section are a list (DESIGN "A section with pages").

**A few short choices are a strip of segments.** Take its markup from `renderSegmentedField` in `page_header.js` or, in Settings, from a `strip` row, and not by hand as some modules still do. `web/ui.css` makes each option as wide as its word and wraps the strip, so write only the markup and never measure the strip or set its layout. Keyboard focus draws its only ring, and hover changes just the colour. The tests are `web/tests/segmented_field.test.js` and, in Chromium and WebKit, `tests/test_segmented_layout_browser.py`.

**A list editor keeps the owner's place.** In a list editor the owner adds and edits entries in place, such as agents in setup or MCP server headers (DESIGN "List editors"). Reveal an added entry and focus its first field with `revealNewRow(row, field)` from `ui_helpers.js`, or the button that opens it when the list shows only names. After a removal do the same with the entry that took its place, else the one before it, or the Add button in an empty list.

A new entry is an invitation, not an error. Give it a neutral hint, and show a fault only when the owner presses a button that needs the entry, such as Save, Test or, in setup, Finish. The exception is a duplicated agent: its card names the agent it repeats until the two differ.

Patch marks, switches and open sections in place. When Settings redraws a saved list, keep focus and reading place, and reopen sections by row key across reloads too (DESIGN §§6, 10; `tests/test_available_subagents_ui_static.py`, `tests/test_ui_smoke_agents_panel.py`, `tests/test_subagent_card_quiet_browser.py`, `tests/test_account_resources_browser.py`). To find a jump, hold a press on a control far down a long list across a poll of the server, and compare the control's place before and after. Do not hover or scroll first, because scrolling the target into view hides the jump. Neither a test nor the code may count on a WebKit click giving a button the focus.

**What scrolls fades at its edge.** Put `.scroll-fade-y` or `.scroll-fade-x` on the scrolling body, never on the box around it, or that box's corners and shadow fade too. The Widgets board and chat messages have no fade. A text that is cut until the reader opens it gets the same fade at its lower edge through `data-fold-clipped` (DESIGN principle 9). The navigation column follows DESIGN §10 "Navigation", and `web/tests/scroll_fade.test.js` refuses an edge drawn in another way.

**Never move a card whose widget runs in an `<iframe>`.** A moved frame loads again, and the widget starts from the beginning. `applyMasonry` (`web/modules/masonry.js`) therefore orders the cards of the Widgets board and of the Browse page without moving an `<article>`. It writes only `--masonry-*` properties, by which a style rule closes the gaps that grid rows leave under short cards (`web/tests/masonry.test.js`; ARCHITECTURE §3 "Widgets page").

**Keep the look out of scripts and markup.** A new dimension becomes a CSS variable that a shared class reads, and a script changes the look only through classes, tokens and `hidden`. A new or changed fixed `style=""` or `.style.<property>` is a fault that the author removes before the commit and that review reports as advice, while unchanged older ones are debt and no example (CHECKLISTS "Pre-Commit Self-Check" item 12, and item 26). The exception is a value known only while the page runs, such as a measured size, a count, a share or the number of a row. It goes into a custom property named for it, like `--chat-input-height` or `--share`. No test checks this.

#### Width, overflow and WebKit

**Let the container decide, not the window.** A page sits beside the sidebar, so window width does not tell how much room a column has. Never let a control widen its column. Let grid tracks give way with `minmax(0, …)` or, unless the grid itself is a size container (see below), with `repeat(auto-fit, minmax(min(100%, Npx), 1fr))`, and let what does not fit wrap at the width of its container. Where layout must change, use a container query, because `tests/test_design_system_css_static.py` refuses new `max-width` media queries. Review catches what tests miss: fixed minimum widths that fit only thanks to an old media query, and buttons that keep full width and squeeze main text. Only the switch between sidebar and page follows the window (DESIGN "One layout switch").

**Wide content scrolls in its own box.** Code, tables and long filter rows take `overflow-x: auto` themselves, never the page body. Setting `overflow-y: auto` makes the other axis `auto` too, so one wide line can scroll the whole page. Keep both width and height on the global `::-webkit-scrollbar` rule, or the bottom bar gets the thick default.

**Two repairs for WebKit stay,** though Chromium does not show what they are for. WebKit is the engine of iPhones and, as WKWebView, of the macOS window.

- `select.ui-control` clips its value, or a long value makes the page scroll sideways.
- A grid that is itself a size container never uses `auto-fit`, because older WebKit gives such columns no width there (WebKit bug 256047, `tests/test_design_system_css_static.py`). Use `auto-fill` if every column is filled, else make the element around the grid the container.

**Use `:has()` only on the element the rule styles,** never `.a:has(.b) .c`, or WebKit can re-check the whole document on every change and make a busy chat paint in jerks. Two more forms are as slow: a combinator (space, `>`, `+` or `~`) inside `:is()`, `:where()` or `:not()` in its argument, and `:has()` on an element that holds the rows of a room: the feed, a room's panel, the chat page, `body`, `html` or `:root`. On one message `:has()` is allowed. Never test `:empty`, `:focus` or `:focus-within` inside `:has()` either, because WebKit keeps its first answer when content changes. `tests/test_design_system_css_static.py` refuses all four forms and shows how to rewrite them. No browser test shows these faults, because none measures cost and Playwright's newer WebKit does not keep the old answer.

### Words and values

The overlay (`i18n.js`) translates the English words of the page where they stand. It asks for a translation of every text with words in it that carries no mark, and what it has asked for stays in the dictionary. So a name or an error text that you leave unmarked ends up there as if it were a label (ARCHITECTURE §10 invariant 29). What you do depends on the text:

- **A fixed label** needs nothing. Its numbers become slots by themselves, and a line of facts joined by ` · ` is translated fact by fact.
- **A phrase that holds a value** goes through `fmt('Use {name} in rotation', { name })`, and you escape the result as usual. Its template is what gets translated, wherever the phrase stands. When the language changes, the phrase is said again in place if it stands whole: alone, between ` · `, or inside another `fmt`. If the value is itself a word of the page, pass it as `{ date: { own: '3 Nov' } }`, or it stays English inside the phrase.
- **A phrase next to other words** is joined to them by ` · `, as a sentence of its own or inside one more `fmt`. Joined in any other way, the whole line counts as a new label. A sentence of the page that stands beside a phrase as a sentence of its own goes through `tx`; inside another `fmt` pass it as `{ own: … }`, and between ` · ` leave it as it is.
- **A bare name, path, id or error text** stands in an element marked `data-i18n-authored`, because its text alone does not tell it from a label. `setResult` takes `authored` for this, and `showToast` takes `translate: false`. A name in a link or in bold type inside a sentence gets the mark too. Put no unmarked phrase made by `fmt` there, or the overlay never asks for the words around it.
- **An answer of the server** stands in an element marked `data-i18n-server`. `setResult` takes `authored: 'server'` for this, `errorWords` hands it on, and `showToast` takes `translate: 'server'`. Inside a phrase it is the value `{ own: text, said: 'server' }`, which `failureValue` makes of an error. The page asks for such a sentence as the server's, and the server gives it to the translator only if the host's own files spell the whole of it. So a fixed refusal is translated, and one with a name in it stays as it came. An answer of a skill keeps the mark of the item above.
- **A name in the `title`, `aria-label` or `placeholder`** of an element whose own words are translated is left alone if you mark that element `data-i18n-skip-attrs`, which covers all three at once.
- **Words that a screen composes itself** and says again when the language changes stand in an element marked `data-i18n-skip`. The `title` and `aria-label` of that element are still translated.

With `web/tests/helpers/overlay_page.js` the test of a screen reads both sides, what is asked for and what is not.

### Chat surfaces

These rules bind the web code and the Python code that sends messages to the chat of Main or of a Project's room. How the data flows is in ARCHITECTURE §3.1 "Chat and Projects", and what a room, a work, a helper and a delegated run are in ARCHITECTURE §10 "Words used here".

#### Controls, questions and results

**One intent, one control.** Whatever the owner may want to do has one control, built by one module wherever it appears (DESIGN "References and actions"). If the interface already has it, call the function that builds it instead of drawing a second one. If not, write that function before the intent appears in a second place. Sharing the button class is not enough, because each caller would still choose its own words, icon and place.

The link to a Project shows how. `project_reference.js` alone builds it and raises `ouro:open-project`. The caller chooses one of two layouts and what a press opens in the Project, a question, an answer or a work, and never passes a label or a class. The row around the link gives it spacing and room for the focus ring, so never give the shared button a margin of its own. The link stands, for example, under System rows, which are messages of the host, under answers copied from a Project (`createSystemMessageActions` in `ui_helpers.js`) and at the end of the line that says where the owner's message went (`routing_receipt.js`). It also comes first on a work portal, the card that stays in Main when its work has moved to a Project (`work_portal.js`).

After you add or change a control's text, run `python scripts/regenerate_inventories.py`, read the neighbouring rows of `docs/inventories/UI_CONTROL_TEXT_INVENTORY.md`, which is sorted by text and holds only static strings, and name them for the reviewer. `tests/test_generated_inventories.py` refuses a stale list, and `web/tests/project_reference.test.js` refuses a second module that raises the event. Only review judges whether two controls mean the same (CHECKLISTS item 26).

**A question from a Project appears whole in Main.** When a task in a Project asks the owner something, Main at once shows a copy of the whole card, with a link to the Project (DESIGN "Project question mirror"). Build this copy with `buildQuizCard` in `chat_decision.js`, which builds the original too, and never as a shorter form. The copy comes as a `project_question_pointer` row, live or from history, or as the `required_question` of a work in `/api/state`. The list `current_questions` in `/api/state` puts no copy on the page, because the feed, the column of messages in a room, already places the questions. The page uses the list only to confirm the copies it already shows. When the list leaves out a copy that the page shows, the copy is removed only if a newer question has replaced it. Any other copy stays, but it takes no answer until the page has read that question itself again. One thing does get a copy from the list: the amber pill at the composer, the field in which the owner writes. The pill counts what waits for the owner, and when the owner presses it, a question that lies outside the loaded history gets its copy from the list.

Once an answer or a closing is recorded and delivered, the copy stays in Main for at least five seconds. Then it leaves through `releaseMessageNode` in `chat.js`, and only while the feed rests and nothing of it is in view, so no line moves under the reader. The original card in the Project never leaves (ARCHITECTURE §3.1 "Main rows and host-stamped card rows").

The words for a question's state are kept once in the browser, `STATUS` in `question_presentation.js`, and once on the host, `project_dialogue.QUESTION_STATUS`. Add a new state to both with a case in `web/tests/fixtures/question_presentation_parity.json` in one commit, or card and host disagree. Answering a question, closing it and removing an answer whose delivery is unknown all go through `POST /api/decisions`. Only the answer to a question that asks for a secret, such as a key, is refused there and goes to `POST /api/decisions/secret`, which also serves the cancel and the status of that form.

**The host decides what waits for the owner.** It stamps `requires_owner_action` on a wait for model access, such as an account needing a new sign-in. Read this field, never the displayed reason. `main_waiting.js` owns the amber pill and the System rows of works that cannot go on without the owner. A wait that ends by itself gets no such row. On the host, ask `current_stop` and `stop_presentation` in `ouroboros/work_stop.py` whether stopped work can be resumed and why it stopped. If saved work cannot go on for a technical reason, record that in `continuation_refusal` and never as a stop.

The tests are `tests/test_main_decisions.py`, `tests/test_main_question_lifecycle.py`, `web/tests/main_decisions.test.js`, `web/tests/question_mirrors.test.js` and, in Chromium and WebKit, `tests/test_main_shared_state_browser.py` and `tests/test_main_answer_census_first_browser.py`. No CI job runs the last one, so run it yourself (chapter 14, "Pytest marker lanes").

**A Project's result in Main.** When a root task in a Project ends and the Project still has its room, Main gets a row about it in two cases: the work ran in the worker pool, or it began in Main as a direct turn, an answer given in the chat itself, and moved to the Project. A copy that is already owed is delivered even if the Project is deleted meanwhile. An ordinary reply in the Project's own room stays there, and a run that finished without a message tells nobody (DESIGN "Project completion mirror").

If the mind wrote a final answer, the row carries it whole in `completion_answer` or, above a size limit, not at all. `appendProjectRow` in `project_answer.js` adds it with `addMessage` like any other message of the mind. Only `decorateProjectRow` in the same module adds what surrounds the text: the link to the Project, the fade with which the style sheet cuts a long answer, and, when the ending was not clean, the reason from `completion_reason`. Give the Main copy no expand button and no file list, because the complete answer and its documents open in the Project. This concerns the copy of a Project's result only. A task card keeps its Files section, and the files that belong to a question may be opened from its card in Main too. That a file can still be opened there never proves that the owner has received it.

On the server three rules keep such a message from being lost or shown in the wrong room (ARCHITECTURE §3.1 "Main rows and host-stamped card rows"). Save the destination room of a question or result before anybody sees it, and keep that room if the work later moves to a Project. Count delivery as done only once its row is stored in chat history; until then the task record keeps the complete message, because the bounded list of retries may drop it. If nobody can tell whether the first sending succeeded, record that and do not send again.

The tests are `tests/test_project_completion_mirror.py`, `tests/test_quiz_delivery_recovery.py`, `tests/test_main_terminal_delivery.py`, `web/tests/chat_plain_system_rows.test.js` and, for the way from Main into the Project, `tests/test_main_materials_browser.py`, which no CI job runs.

**The reader for files and pictures.** `document_reader.js` opens a text file or a picture over the chat (DESIGN "Document reading"). It never reads a path on the disk, only the message's own copy: the content sent with it live, a saved artifact of the task, the owner's upload as it is stored now, without a new hash, or the source that a picture's tile shows.

- If the server says why a text cannot be read, say it in words.
- A picture that fails to load from a URL always offers Retry, even after a 404, because the browser hides why it failed.
- Render Markdown with `mountChatMarkdown(…, { softBreaks: true })`, because single line breaks do not start new lines in a document.
- Close aborts active reads and loads so late replies paint nothing.
- Mark name, size and text with `data-i18n-authored` so interface translation leaves them alone.

The tests are `web/tests/document_reader.test.js` and `tests/test_ui_document_reader_browser.py`.

#### What messages, cards and the header say

**Who speaks.** Python code that sends a chat message stamps its author before saving or replaying: `role="system"` for words of the host, with a `system_type` for their kind (DESIGN "Chat authorship and System rows"). Neither server nor browser infers authorship from text or kind. A new place that sends host words, or a new kind, fails `tests/test_host_message_voice.py` until you classify it there. The test reads the source code and cannot follow every indirect call, so review checks this too (CHECKLISTS item 26). `tests/test_progress_narration_voice.py` checks that progress notes keep their voice into history.

**A fact of the host about a task belongs in that task's card**, never in a bubble of its own. The code that sends it stamps `card_row`, with the value `timeline` or `reviews`, and a stable `card_row_id`. One function in `chat_row_placement.js` puts the row into the card, live and from history alike. If the task has no card yet, only two rows create one: a stopped service's `task_checkpoint`, and a host progress row (`is_progress`) with `timeline`, a `card_row_id` and no `project_mirror`. Any other, `reviews` and `model_capability_notice` included, then stands alone as a System row. Do not add browser lists of row types, because the next type would be missing (chapter 02, "Anti-pattern: an open default behind a closed exception list"). Only `model_capability_notice` and that `task_checkpoint` are still placed by type. A fact of the host about a task without a placement is a finding of review (CHECKLISTS item 26).

**Narration leads, routine evidence stays compact.** Narration is what the mind says about its work while it works. Of all notes about a task only narration may become the card's title or the line that a closed card shows (DESIGN "Conversation activity block"; ARCHITECTURE §3.1 "Direct turns and the activity block"). The producer marks such a note with `narration`, so never guess it from the text. Rows saved before this mark existed count as narration. A note that is also marked `reasoning` holds the model's thinking and never becomes either. Ordinary tool calls fold into one row of the card, however many there are, while a failed step, wait or review keeps its explanation and controls. When several snapshots of one turn arrive, merge them field by field: a missing field is unknown, not zero, so the shown value stays. Before you call a change here done, look at a card under a long burst of tool calls, closed and open (`web/tests/chat_activity_block.test.js`).

**How a task ended** is decided once on the host, by `outcome_ending` in `ouroboros/outcome_ending.py`, and once in the browser, by `taskOutcome` in `log_events.js`. An outcome is judged on several axes, such as execution and review. When you add an axis, a status or a reason, change both and add a case to `web/tests/fixtures/outcome_phase_parity.json` in the same commit, or chat and host would disagree. Whatever shows an outcome, be it a card's chip, the final message, a replay from history or a helper's card, takes its word from `project_dialogue.outcome_phase` on the host and from `taskTerminalPhase` and `taskPresentation` in `log_events.js` in the browser.

The word `Stopped` covers two endings. A stop was chosen by a person or by the author of the work. A cut ended the work before its result, by a cause outside it. To know whether a cause has to be shown, ask the classifier (`FELL_SHORT` on the host, `taskFellShort` in the browser), never the word shown or its colour. In the browser only `taskReasonDetail` words that cause; its twin on the host is `project_dialogue._completion_verdict` (ARCHITECTURE §3.1 "Task cards, errors and reason lines").

A diagnostic that ends nothing, such as one failed step, never changes the state of the task. An unknown event gets no severity in the chat from words in its name (BIBLE P5).

**Who did the work, and on which model.** A card can hold several facts about this (ARCHITECTURE §3.1 "Child cards and executor presentation"). Never fill one from another or from prose, or a model that was only asked for would pass for the one that did the work.

- `executor_observation` is what a delegated run last reported while it was running. Keep it with its own event and its own attempt.
- `execution_evidence` and `actual_substrate` are what the records of the delegated runs prove. They come only with the end of the task, and while they are missing nobody knows whether a run took place.
- `model_execution` names the model asked for first and the one that gave the last usable answer to the task. A later call that only words the ending does not change `model_execution`, which therefore does not say who wrote the final text. Keep it intact in the saved result, in the copy back from a helper's own record, in history and through every later update, even one that brings only the cost.

All of them travel in WebSocket frames and existing history rows and results, so a card needs no new polling or store. Names and icons of outside agents, such as Codex, come only from `harness_presentation.js`. A chat card, which also shows the model, uses `executorIdentityMarkup`, while Logs, Reviews, setup and the list of agents use `harnessIdentityMarkup`. The counters of started helpers (`task_finalization.build_swarm_efficiency`) count requests and intervals, never how many helpers ran at once (`tests/test_executor_observation.py`, `tests/test_task_model_execution.py`, `web/tests/task_result_reconciliation.test.js`, `web/tests/harness_presentation.test.js`).

**What the chat header says.** The header, which DESIGN calls the room bar, shows running work only when the list of works in `/api/state` names it (ARCHITECTURE §3.1 "Liveness census and the chat header"). A frame never does that: a typing frame only confirms that a message was received and triggers a state read. That a task has failed does not by itself mark the header, raise a toast or count as unread. A toast needs a typed incident (`task_incident`). Only a new message that stands on its own in the conversation counts as unread, also a System row such as the incident of a failed root task, but never a row inside a card (DESIGN "Unread"). `web/tests/chat_header_census.test.js` pins the header.

**Room work status.** The host decides the state, controls and mark of each work and of the room, and the header, its work list, the sidebar and cards all show that one decision (DESIGN "Room work status"). `work_status.js` puts it into words and `room_work.js` draws the list. The list has a row for each work, for each message of the owner that is still being sent and for each open question that no row of a work leads to. After an incomplete read or a lost connection a listed work stays, as unconfirmed, and the room of a Project without work shows its latest card. Reuse `task_phase_chip.js` for words, `openWorkControls` in `work_status.js` for controls, `revealQuestion` in `chat_decision.js` to reach a question and `chat_reading_position.js` to bring the owner back. Derive no state, control or destination in the browser: it adds only the five facts that it alone knows, such as a lost connection (`roomStatusView`). Add no second tree of cards, no polling and no store. Row order is for display only and never decides the room's word or mark. The list has its own opaque backing and takes no paint from the header or room, or words under it would show through. `web/tests/work_status.test.js` pins the words, `tests/test_floating_material_static.py` the material of floating surfaces and `tests/test_work_list_panel_browser.py` the backing.

#### Keeping the reader's place

**Chat viewport invariant.** The line the owner is reading stays put, and a reader at the end keeps following new messages. `chat_reading_position.js` alone keeps this promise (ARCHITECTURE §3.1 "Timeline ownership and ordering"). For all other code it means:

- **Change the feed only through the room's `withStableViewport`** (`chat.js`), late additions such as finished Markdown included. It decides before the write whether to follow the end or hold the visible message, card or review, because new content shifts the end afterwards.
- **Inside such a change, read the layout before the first write**, or ask for it through `measure` in `layout_batch.js`. A read after a write makes the browser lay out the whole page again, so one read for every row costs hundreds of layouts on a page of history. Skip reads whose answer changes nothing; `tests/test_chat_history_paging_browser.py` limits the layouts of one page.
- **Add no scroll correction of your own** for something that grows, and keep no list of what may grow. The reading position notices unannounced growth, such as a loading picture, and takes the shift back. A jump that the owner asked for is no correction: `land` in `main_waiting.js` shows how to claim the feed, stop following, move and report the new place.
- **Read no layout while a scroll event is handled**, not even in a capture listener on the document or the window. Read it in the next animation frame. A browser may send several scroll events in one frame, and WebKit can stop holding the place of a box that is laid out inside such an event.
- **Test in Chromium and in WebKit.** The feed switches off the browsers' own anchoring (`overflow-anchor: none` in `web/style.css`), so no engine repairs a mistake. `tests/test_feed_session_replay_browser.py` replays recorded sessions in both.

Two more rules bind code that keeps a reading position. Never write the scroll position while the owner's own scroll still moves the box (a key's page, a finger, a wheel or the glide of a trackpad): the write stops the animation or crosses a step that the page has not heard of yet, and WebKit then leaves an empty band. Shift the content visually and write the position once the feed rests. Only following the newest message writes at once, and that begins within 48 pixels of the end. And move a box to a position (`scrollTo`), never by a difference (`scrollBy`): under a page zoom, such as Interface size in the desktop app, WebKit moves the screen by the unzoomed difference, and the screen and the page disagree until the next scroll. Playwright shows neither fault; a WKWebView window with a page zoom does.

In Main and in Project rooms the composer lies over the end of the feed. One empty flex item that never shrinks (`::after` of the feed in `web/style.css`) keeps the last message clear of it. The item takes its height from the measured composer, also while the phone keyboard is open. Never replace it with bottom padding, because WKWebView can leave that out of the area that scrolls. Playwright's WebKit does not show this fault, so after a change here run the check in `devtools/macos_wkwebview/README.md` on a Mac.

**History pages and reconnect.** A read of the history updates the rows and cards on the screen and does not draw them anew, so a selected, focused or opened element stays the same element (ARCHITECTURE §3.1 "History reads and the SSE v2 transport"). History rows never mark work as running and never overwrite a newer live ending.

On the server a page of history counts the rows of its own room, and whether more remains (`has_more`) follows the conversation, not the progress notes. There are two exceptions: a batch of notes that is delivered in part goes on, and a read that asks for no messages pages the notes. Judge how complete the history is by the stretches really delivered, never by dates, shared ids or a cursor that has run out (DESIGN "History edges"; `web/tests/chat_history_integration.test.js`, `web/tests/chat_history_loading.test.js`, `tests/test_history_room_pages.py`).

### Responsive and accessible behavior

Look at navigation, headers, controls and dialogs at their narrowest width, and inspect long names and texts between phone and desktop too, because zero overflow does not prove readability. Text must keep its space, the focus its order, and every action must work with pointer and keyboard. Use a shared part that already adapts before you write a layout for one page.

Match the browser engine to the risk:

- A native control that spills out of its column shows only in WebKit, because Chromium clips a native `<select>` by itself (`tests/test_ui_settings_overflow_browser.py`).
- Grid tracks wider than their column show everywhere, so Chromium suffices (`tests/test_ui_settings_grid_tracks_browser.py`).
- Measure style cost in system WKWebView, because Playwright's WebKit is newer.

For the first two, check the scroll container's `scrollWidth`, because `documentElement` hides inner overflow. `tests/test_design_system_gate_browser.py` opens every page and fails if any scrolls sideways.

A visible change needs pictures of the real flow in its changed state with realistic data, and somebody who has looked at them; a saved screenshot alone proves nothing (CHECKLISTS item 11(i) and item 26 `web_design_system`).

### Browser dialogs

In `web/modules` ask the owner through `openConfirmDialog` from `confirm_dialog.js`, never through `window.prompt`, `window.confirm` or `window.alert` (`tests/test_web_dialogs_static.py`). The macOS window shows nothing for `prompt`, so the control looks dead, and the other two ignore our design.

Keep the question and the effect of a critical action in one function that receives the dialog as a parameter, as `confirmAndSendRestart` in `chat_activity.js` does, so a test can supply each answer and verify the effect. Some actions, in `updates.js` and `skills.js` for example, still call the dialog directly. Check the confirmed result itself: an input dialog returns `{confirmed, value}`, which is truthy even after Cancel.

`ui_interactions.js` owns the focus in dialogs, menus, popup placement and the Enter key of message fields.

- Mount a `.ui-popup` outside every element that would clip it.
- What Escape or Cancel means stays with the dialog that asked, in its `onEscape`.
- Call the function that releases a binding before you remove its element. For `bindEnterSubmit` that is needed only if the field outlives the binding, because its listener lives on the field.
- Close a menu before its action opens a dialog, so the dialog can return focus to the control that opened the menu.
- Bind a message field to its Send button with `bindEnterSubmit`, and add no second way to send and no handler for all text fields. The checks behind the button then decide what goes out, and a held key sends once. The composer passes its own send function so `/panic` goes out even while the button is disabled. Multiline fields that are not messages keep Enter for a new line (DESIGN §3 "Controls and editable choices").

`web/tests/ui_interactions.test.js` pins keys, focus, geometry and cleanup, and `tests/test_ui_quiz_comment_only_browser.py`, which no CI job runs, types into real fields.

### Declarative widgets

A declarative widget is a list of components that the app draws, a module widget runs its author's script in a frame, and a route widget shows a page of the skill in a frame. `docs/CREATING_SKILLS.md` says what an author may declare, ARCHITECTURE §3 "Extensions and Widgets" how the app shows it.

#### Components that the app draws

`widgets.js` mounts the widget and keeps its state, and `widget_render.js` turns the declaration into markup.

- Every component keeps one identity, the author's `id` or its place in the tree. New data updates elements in place, so what the owner typed or selected survives.
- Whatever a component starts, whether a timer, listener, observer, stream or chart, ends with the one function that the mount returns.
- What an event draws through `subscription.render` only shows data. The validator refuses every active component there, such as a form, action or poll, or an event could inject an unchecked control.
- A password stays in its field and never enters the values the page keeps.
- Each form, action and job shows its own progress, result and error.
- Escape each text and attribute for the place where it lands. A picture, sound, video or file comes only from a route of the widget's own skill or from a base64 `data:` address of a listed type.
- Give every chart its numbers as a table too.
- When a read fails, keep the cards and offer Retry beside them. Never remount the whole board, because every running widget would start over.

### Widgets in a frame

Every frame has an opaque origin, never `allow-same-origin`, so skill code cannot read the app's page, cookies or storage (`widget_module.js`). `entry_type: module` does not change that. It loads the entry as a native module, while without it the entry runs as a classic script, even if its file is called `.mjs`.

A native module loads only the files its widget declares, as the host captured them when it published the widget and checked them against the reviewed release, so no edit or reload mixes two versions (ARCHITECTURE §3 "Module widget bridge"). The frame reads them through a lease, an address that expires unless the page around the frame renews it. Keep lease controls out of reach of the bridge, through which the frame talks to the page. When a widget in a frame is published anew, end the old mount before you start the new one, on the board and in the chat. Test changes here with relative imports, behind a password and from a non-loopback address (`tests/test_widget_esm_browser.py`). Neither a bundle nor loopback proves enough, because a bundle has no imports to resolve and loopback bypasses the password gate.

In a module widget the bridge opens an outside link by itself, unless a handler has already dealt with the click. A click handler on a link that calls `OuroborosWidget.openExternal(url)` or `window.open(url)` must therefore also call `event.preventDefault()`, or the link is requested twice. Call either during the click, before awaiting anything, because both refuse a link without a fresh press of the owner.

The tests are `web/tests/widget*.test.js`, `tests/test_widget_asset_leases.py`, `tests/test_widget_route_leases.py` and, in a browser, `tests/test_widgets_ui_browser*.py`, which every official release runs with the whole `ui_browser` lane (chapter 14, "Pytest marker lanes").

### Optional author controls

`web/ui.css` and `web/modules/ui_primitives.js` are also a kit that a skill may use on its own page, so a change in either changes those pages the next time they are opened (ARCHITECTURE §3 "Author UI kit").

A skill serves both files through its own route, reading them with `ouroboros.server_web.read_author_kit_assets(request.app.state.repo_dir)` at each GET, never when it registers. Give this function no cache, no endpoint in the core and no way around the sign-in.

The kit stays optional, and an author may override any part of it. An open frame keeps the files of the kit it was loaded with: the app neither looks for newer ones nor reloads the frame for them. A switch of the theme does reach an open frame that asks for it with `OuroborosWidget.onTheme`. `tests/test_author_ui_kit.py` and `tests/test_author_ui_kit_browser.py` prove that the files come from the installed source and that the examples work in real frames, not that the kit fits the Content-Security-Policy or the application of any author.

### Invariant: notifications ring for live events only

`docs/DESIGN.md` §9 decides when an alert calls the owner back. This is how the code keeps to it. The page has one notifier, and `web/app.js` calls its `attach()` once, on the socket that all rooms share. The code of a room, `web/modules/chat.js`, never attaches one, because a Project room may never have been opened and a room that was left no longer receives ordinary messages for display. Only a frame that arrives live can ring. Code that reads history, catches up after a reconnect or paints again never calls the notifier, so old messages return in silence and nobody has to store which alerts were shown. An event during a broken connection does not ring at all.

Hidden traffic, other agents' traffic and live events of a known helper stay silent. An ordinary reply in Main counts as a helper's only by the mark `delegation_role: 'subagent'` on the frame itself. A frame from an unknown Project makes the page read its state once and try the frame once more; if the Project is still unknown, it stays silent. Give each ending of a task one key, so that it rings once in whatever shapes it arrives; the ending of a direct turn rings as an ordinary reply, unless the turn was handed to the pool and ends as background work. A click looks its room up in the full Project registry (ARCHITECTURE §3), never in the sidebar, which is a bounded list. If the room is not found, the page says so and stays where it is. A click on a notice from Main opens Main. A later click overtakes a lookup that is still under way. And only a click starts a lookup: neither the loading of state nor the reading of history does.

Decide with functions that need neither the page nor the socket, so that a test can check them. Keep the preferences in this browser, outside `/api/settings`. A live alert never asks the system for permission; only the owner's own switch or test may. When the system refuses, fall back to a banner of the browser or a toast in the app. The app's own soft tone plays only after a definite failure, and only if a fresh read shows that the system allows alerts and their sound. When the system does not answer, show nothing more and keep the target of its click, because its alert may still appear. Add no new field for importance, because `proactive_message` and `main_notice` already say it, no matching of words and no model call. The mechanics are described at the top of `web/modules/notifications.js`, and the tests are `web/tests/notifications*.test.js` and `tests/test_notifications_browser.py`.
