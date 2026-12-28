# Ouroboros Design System

Normative authority for the **visual and interaction semantics** of the Ouroboros
UI: what a size means, what a colour claims, what a chip is allowed to say.

Authority split:

- **This file** decides semantics — type scale, hierarchy, foreground and state
  colour, status conventions, card/row anatomy, density.
- **`docs/DEVELOPMENT.md` → `## Design System`** decides the engineering rules
  that keep those semantics intact — where values may live, which component is
  the SSOT, what counts as review debt, how a visual change is verified.

Shared values and control recipes live in `web/ui.css`, loaded before page
styles by both the SPA and the served onboarding document. Page styles own
composition, not a second shared palette. This file names roles, not an inventory.

## Design bible: "Airy dopamine"

This distils the interface Ouroboros already has into rules, so every agent extends
it the same way. Every rule below derives from these lines and holds in both themes and at the size real installations reach (their counts, longest names and largest amounts);
a component that needs its own exception is a design defect. A rule names a role (whose
object, what is chosen, what is primary); how a theme draws that role is its seed below,
so a recipe is written once for both themes and a theme differs only in its token
values (the few older light-only rules in style.css stay as they are and are not a
pattern to copy).

**In one sentence (for a designer).** A light, borderless soft UI in two themes: a
plain room (white, or deep graphite with glass where controls float over content); voice-coloured objects, each one
flat fill resting on a soft shadow; everything pressable a capsule (a card when it carries a paragraph) standing on that
shadow in one of three tones, whose states change its colour, never its height, as on macOS; one crimson accent and
candy-coloured status words and marks; Apple system type in four sizes. iOS airiness with Material 3 tonal colour; no
gradient behind content or on an object, and no glows, textures, outlines or neumorphism.

**Principles**

1. **The room is plain.** Page, sidebar and panel backgrounds are the room colour or
   one step off it. Never a decorative gradient, glow, wash, texture or animation behind content.
2. **Objects rest; they are not outlined.** A bubble, card or group is one flat fill
   on the *rest* shadow: no gradient on it and no light along its edge. What floats over moving content (the work list, menus, the
   composer field, dialogs, the drawer, ↓ latest) takes the *float* shadow. Inside an object a
   group or row is a *tray*, a soft neutral fill without a shadow, and fills never
   stack. Only fields keep a hairline, because an editable box must read as editable;
   the composer's field floats instead, and focus gives it the field's ring. On a dark
   room a shadow barely shows, so each neutral height is also a lighter surface: a white
   veil over whatever lies under it (room, object, capsule). Room capsules use the neutral veil. Inside the dark
   Ouroboros voice, trays and capsules use opaque lighter steps of that voice, with opaque readable ink. What floats
   over moving content wears its own material, whatever its ARIA role or parent bar. The work list (owner 2A, 25.10),
   menus, popovers and the shared modal dialogs (confirmations, an import, a skill's details) have an opaque neutral
   backing so underlying words cannot bleed through. The rest keep their own paint: the composer field, a note over
   the transcript (the voice offer), toasts and float capsules stay glass, and the document
   reader and file dialogs keep their near-opaque modal sheet over a scrim. The toast, a file's preview, the drop card,
   the restart card, the file dialog, the document reader and the Project panel rest on the one float shadow, and a
   staged file on the rest shadow; the veils behind the setup wizard, a files drop and an open Project soften with one
   faint filter (`--scrim-filter`), so the room behind them still reads. During a file drag the window softens around
   the receiving room's field.
3. **Colour says who and what.** Each voice colours its own objects: the owner blue,
   Ouroboros rose (its answers, its work cards and its card in the sidebar alike), System amber (gold on dark), a
   Project fuchsia. A role keeps its hue family in both themes and the theme gives it its
   material: on white a pale
   tint of the hue, on a dark room a deep opaque colour of it, because a tint of the same
   hue over black turns brown or ash. Yellow, amber and orange turn olive or brown whenever
   they fill a dark surface, so there they never fill: they are the name and the
   word's ink on a neutral body (System, the owner's turn, money, a warning), and a state's
   green or red draws the same way on dark: a row whose light body is tinted keeps a neutral
   body there and its words take the hue (`--status-warn-word` / `-error-word`); status words retain their hue over
   the room's neutral or voice-local backing. Each theme has
   one ink polarity, dark text on every light surface and light text on every dark one;
   a light room's one dark surface is the strong crimson. A state is a tone with its own ink, or a status mark and a word. Hue says identity and fill strength importance, so a
   mark that only identifies stays quieter than the name it marks. Crimson is the one
   brand accent: what is chosen (principle 4), the primary action, a room's live word, and *new for
   you* on a status mark. Amber is the owner's attention (§4 Status marks). Colour lives
   on objects, never on the room.
4. **One control, three tones, one height.** Everything pressable with a body is a
   capsule standing on the rest shadow in every state (on the float shadow when it
   flies over moving content, like ↓ latest): *neutral* (the capsule surface)
   or *tonal* (its hue's fill and that fill's ink, Material 3's filled and tonal steps:
   crimson for what is chosen and for a count, green for save, red for danger, amber for the
   owner's turn, which on a dark room are a neutral body with their hue's ink, principle 3). A chosen
   thing is crimson, never a neutral, grey or black plate, in either theme: strong for where you are
   and for the primary action, soft for every other choice (a sidebar section's open page, a tab, a
   segment, a filter, an option), the faint wash for a menu's chosen row and for the thumb of a composer
   capsule's open strip; a switch that is on is green because it reports a state, a settled answer and a
   level with its own colour keep theirs, and hover or open is never drawn as chosen. Where you are is
   its fill alone, with no stripe, rule or mark at its edge. A
   *quiet* control (a link, a filter, an icon, a navigation row) has no body and never
   stands. A state changes colour, never height: hover deepens the fill, a press
   deepens it again, a chosen or switched-on capsule takes its tone and keeps standing.
   Inactive controls lose their shadow. A settled answer is a record: its chosen option keeps its theme's
   answer colour (in dark with its lift) and an explicit `Your choice` label; other options lie flat. No outlines. Shape follows content: a
   one-line control is a capsule; a choice that carries a paragraph (an offered answer)
   is a card with the object radius, standing like every other. A label that acts takes the
   primary ink; a capsule's name or an unchosen option the secondary ink; a setting's
   value the meta ink, never the darkest; a chosen state its tone's ink, on the fill or, for a
   control that stays bodiless when chosen (Read aloud while it speaks, a mark), as a word on
   its own (`--tone-crimson-word`); on a menu's chosen row the word is crimson, and a selected file
   keeps its own ink on that wash. A status chip lies flat: standing on a shadow means pressable.
5. **Air is spacing, never paleness.** Text keeps reading contrast; lightness comes
   from room between and inside objects and from the absence of lines. Nothing is
   faded to say "not yet known"; it says so in words or with an unlit mark.
6. **Colour answers touch.** A press answers with the capsule's own colour, never a
   sink or a lift; live work loops as three moving dots, the one status motion; a
   loader that is not work (history, reconnecting, a widget refreshing) keeps its own
   progress signal; nothing else animates by itself, and a state change never moves a
   neighbour, resizes a bar or changes a height. Fresh data rewrites only what changed and holds
   the reading place: the row being read, focus, an open menu or disclosure and a half-typed value
   stay where the reader left them while they still exist, whatever arrives around them.
7. **Words serve the next step.** The main view says the state and what its reader
   needs to understand or do next, in owner words. A phrase or a number stays there only if
   without it its reader would understand or act differently. A gap that changes either stays
   visible (an unconfirmed Panic; a message not confirmed as saved, beside Send again);
   provenance, caveats, codes and any gap (`not recorded`, `not declared`,
   `not confirmed`) that changes neither are facts of the record and of details that pointer,
   touch and keyboard open, never hover alone. A host notice says what happened in one phrase of
   owner words, then the owner's next step when there is one (a control, a place in Settings, or that
   Ouroboros retries by itself once the retry is scheduled); its codes, raw errors, paths, worker slots
   and commits are its details, behind Details for the owner and beside the phrase for the mind
   (together with any literal `instruction` command). Standalone System rows stay visible to all
   integrating foci per owner decision 1A (mechanics: `docs/architecture/06-11-memory.md`). A thing with an accepted name in the field keeps
   it (subagents, MCP servers, context window, max output tokens, worktrees, fallback models), the
   product's own things keep the product's names (rooms, places, wake-ups), and a plainer paraphrase
   replaces neither. Clarity comes from placement, never from
   smaller text or a line quota. This book keeps principles and roles; exact strings,
   templates and their history live in the code, its tests hold their facts and places,
   a decision the product's owner makes about this system becomes its rule here, cited in the change
   that writes it, and an installation owner's taste lives in that installation's knowledge.
8. **One of each.** One job has one shared part (a search field, a switch, Back, a tab strip, a
   section's list, a navigation row, a limit's card, a glyph; `web/ui.css` lists the parts it draws
   in its register of parts), and one quantity on one screen is
   read from one snapshot and written one way; a new part appears only when the old one cannot do
   the job, and then replaces it everywhere.

9. **A continuation fades at the edge.** Content fades past bars, strips, sheet heads and menus; long descriptions fade before disclosure (short names and excerpts keep ellipsis). One shared transparent fade on the one edge curve (§10 "One edge"), only where more waits; one float glass; the Widgets board (20.10) crisp, a room's feed (21.10) unmasked.

**Seed (light | dark)**

| Role | Light | Dark |
| --- | --- | --- |
| Room · sidebar | `#ffffff` · `#fafbfc` | `#0f0f11` · `#0f0f11` |
| Object · tray | `#ffffff` · neutral 3 % | white 5.5 % · white 4.5 % |
| Capsule (hover) · float · sheet | `#ffffff` (`#f5f6f8`) · `#ffffff` · `#ffffff` | white 9 % (13.5 %) · `rgb(32 32 34 / .92)` · white 9 % on `#0f0f11`, opaque |
| Glass on controls and sheets over content | none | `blur(18px)` |
| Owner · Ouroboros · task card | `#e9eef9` · `#fdf2f4` · `#fff8f9` | sapphire `#103e7f` · cherry `#76162b` · cherry `#76162b` |
| Note between works (its ledges) | the work card's rose `#fff8f9` under its own token (the accent at 10 % · 14 % over the room) | the cherry mixed 74 % toward the room, hover 84 % (that mixed again, 84 % · 66 %) |
| System, resting like every voice and without an edge | amber 12 %, name `#805000` | white 5.5 %, a gold name `#f7cb58` |
| Ink on every surface | dark (`#20232b`) | light (`#efeff2`) |
| Crimson word · ink on its fill · without a fill | `#bf2f40` · `#b52b3b` · `#b52b3b` | `#fe7d85` · white · `#fe7d85` |
| Crimson fill, strong · soft (hover) | solid crimson (`--tone-crimson`) with white ink · crimson `#c93545` 10 % (14 %) with ink `#b52b3b` | `#d32d43` (deeper, `#c32a3f`) · `#872236` with ink `#ffdfe1` |
| A warning or failure on a row whose body cannot show it | the row's tint, its words in their own ink | a neutral row, its words in the hue's ink |
| Green, red, amber fills (hover) | the hue at 14/22, 10/16, 18/26 % | white 16/20 % (green), 9/13.5 % (red, amber), each with its hue's ink (red `#fe9498`, a step lighter than the crimson word) |
| Success word · its dot, track and switch (thumb: opaque white) | `#176b49` · `#22c55e` | leaf `#83e499` · `#2fd359` |
| Inside the Ouroboros voice: ink · secondary · meta · disabled | the room's inks (its prose `#35272c`) | `#fcf9f9` · `#ebd9da` · `#f2e4e5` · `#e1cbcc` |
| Inside the Ouroboros voice: capsule (hover) · tray, also the bodies of its tones, status chips and Project capsules | the room's | opaque `#8f263a` (`#9e3044`) · `#832336` |
| Inside the Ouroboros voice: crimson and failure word, link and focus · live word · Project ink · information ink | the room's | `#ffc2c6` · `#ffb3b7` · `#f6c4fc` · `#b6d4ff` |
| Inside the owner's voice: link, focus and quiet words | the room's | the owner's blue `#a0c6ff` |
| Chosen answer: fill · ink · detail · lift; its `Your choice` word | the green fill · its ink · meta · flat; in the accessible name only | sapphire `#235193` · white · `#dce9fc` · rest shadow; shown |
| Recorded answer: `You answered` word · its dot; the recommendation | meta · green; `#176b49` | the owner's blue `#a0c6ff` · `#a0c6ff`; `#ffc2c6` |
| Controls held while an answer is sent · a message awaiting its echo | 75 % · 78 % opacity | full ink; their words carry the state |
| Rest shadow | `0 1px 2px rgb(28 33 51 / .05), 0 6px 18px rgb(28 33 51 / .06)` | `0 1px 2px rgb(0 0 0 / .4), 0 6px 20px rgb(0 0 0 / .28)` |
| Float shadow | `0 2px 6px rgb(28 33 51 / .06), 0 18px 44px rgb(28 33 51 / .11)` | `0 2px 8px rgb(0 0 0 / .45), 0 18px 44px rgb(0 0 0 / .5)` |
| Press · on a solid fill under white | `brightness(.95)` · the same | `brightness(1.12)` · `brightness(.9)` |

- Radii by role, both themes: capsule `999px` (every one-line control and chip) · object `18px`
  (bubbles, cards, groups, menus, answer cards) · inner `12px` (trays and rows inside an object) ·
  sheet `24px` (the work list, the composer's field).
- Type: the system face (SF Pro on Apple), 12 / 14 / 16 / 24; weight 400 to read,
  500 for a status word, a child/portal title or a setting's name, 600 for a root
  work card's title, labels, controls and a setting's value.
- Space: 4 / 8 / 12 / 16 / 24; 14 between messages; 12 x 18 inside a bubble.
- Motion: 120 ms for colour and shadow (`--motion-tone`); no press motion; the
  three-dot loop only while work runs. A surface that comes, goes or fades rides one
  curve, `--ease-sheet`, for `--motion-open` (340 ms, coming in), `--motion-close`
  (280 ms, going out) or `--motion-fade` (180 ms: a menu, the work list, a section's page
  arriving beside its list, a strip's fill travelling to the new choice; what leaves eases
  in); it moves by position, opacity and a small scale, never blur. Five folds change a
  height: the capsule row, the reply strip and a record's box on that curve, a stack of notes between
  works and a work's earlier message in Main at once, inside the reading write, while the rows glide
  on that curve (a stack's ledges are part of its card's own box). The handover between rooms
  keeps its own beat (`web/modules/shell_motion.js`); the expensive write of a change
  waits for its motion's end (`web/modules/motion.js`).
- Where it lives: the values are `web/ui.css` tokens, dark in `:root` and light in
  `:root[data-theme="light"]` (`--elev-*`, `--radius-object` / `-inner` / `-sheet`,
  `--surface-object` / `-object-opaque` / `-capsule` / `-float` / `-tray` / `-side`, `--glass`, `--scrim-filter`, `--voice-*`, `--relay-ledge-*`,
  `--tone-*` with `--tone-crimson-ink`, `--tone-crimson-soft` / `-soft-ink` and `--tone-crimson-word`,
  `--status-warn-word` / `-error-word`, `--press` / `--press-solid`); the light
  block restates its own values of the hues and tints the dark seed sets differently, and the dark voice materials
  follow it (one rule for the Ouroboros voice, one for the owner's) restating the roles they change; the recipes are ui.css "One
  control, three tones" and
  style.css "Airy dopamine", written once for both themes. A page maps its own
  elements onto these roles and adds no recipe.

## How to build a screen

A screen is the shared parts in one order. Each step names the rule that owns it, so building and reviewing a screen
take the same steps; its quantities follow.

1. **Header.** The one header (`web/modules/page_header.js`, §10 "Page header"): Back named by where it leads, the
   place's name and status, its actions at the end, all on the band's line (in the macOS window, the lights' row). A
   page has no caption line.
2. **Body.** A place with pages is one section list (§10 "A section with pages"). Every control comes from the register
   of parts in `web/ui.css` (principle 8); a part that cannot do the job changes there, every consumer named.
3. **First row and edges.** The first row starts under the band (in the macOS window under the lights' row, §10 "Page
   header"; in a room it clears the bar, "A room's edges"). Content passes under the one edge where more waits, a long
   description folding on it, its door outside (principle 9, §10 "One edge").
4. **States.** Each place draws its reading, empty, partial and failed states in its own words, at the counts and the
   longest names real installations reach; what is unknown is said, never drawn as zero (principles 5 and 7). Parts
   growing apart (a work's words, its team) are checked together: smallest non-empty against longest, then swapped, on
   both sides of each breakpoint.
5. **Messages.** News is the toast, a place's state stays in the place, a decision is its question card or dialog (§4,
   the channel table beside the notices rule); what may cover what is in §10 "Layers and dismissal".
6. **Frames.** A visible change is looked at before, through and after on the flows it touches (CONTRIBUTING's
   evidence); a frame nobody looked at verifies nothing. `devtools/ui_physical_checks.py` measures the band's line, the
   scale and what a notice, a floating command, a menu or a sheet lies on, on the finished screen; it judges and
   blocks nothing.

### Quantities

Each quantity is one record in a style sheet; the book names its role and points to the record.

| Role | Record |
| --- | --- |
| Type sizes · line heights | `--type-*` · `--line-*` (`web/ui.css`) |
| The one large sum, what is left of the month | `--sum-size` (`web/ui.css`) |
| Ink: primary, secondary, meta, disabled | `--text-primary`, `--text-secondary`, `--text-meta`, `--text-disabled` (`web/ui.css`) |
| Spacing | `--space-*` (`web/ui.css`) |
| Corner radii by role | `--radius-object`, `--radius-inner`, `--radius-sheet`, `--pill-radius` (`web/ui.css`) |
| Rest and float shadows | `--elev-rest`, `--elev-float` (`web/ui.css`) |
| Glass over content · the veil behind a sheet | `--glass` · `--scrim-filter` (`web/ui.css`) |
| An edge: its curve, its default length, a room edge's two blur steps | `--edge-curve`, `--edge-length`, `--edge-blur-soft`, `--edge-blur-deep` (`web/ui.css`) |
| Control heights · a finger's reach | `--control-h`, `--control-h-sm`, `--control-h-float` · `--touch-target-min` (`web/ui.css`) |
| A page band's row and inset | `--page-header-row-h`, `--page-header-padding-x` (`web/ui.css`) |
| The macOS window's band: the lights' centre, its row, the clearance past the lights | `--window-chrome-mid`, `--window-chrome-row`, `--window-chrome-clearance` (`web/style.css`) |
| A check box's glyph | `--checkbox-size`, `--checkbox-radius` (`web/ui.css`) |
| Motion | `--motion-tone`, `--motion-open`, `--motion-close`, `--motion-fade`, `--ease-sheet` (`web/ui.css`) |

## Appearance

**Settings → Appearance → Light / Dark / System**: new clients start on System;
explicit Light or Dark remains pinned. The shared semantic
palettes in `web/ui.css` preserve geometry and status meanings. Both themes follow
the design bible above; neither has a decorative background.
On Windows the desktop window keeps its ordinary system caption, buttons, Snap and
resizing; only their light or dark tint follows the painted palette — the system
tint, not the page's colour — and a High Contrast theme keeps its own colours.
On macOS the main window is one surface: the page reaches the top edge under a
transparent title bar and every header stands on the real traffic lights' line where the row has room for its
controls: the page's band is the lights' row, as much air under their line as above it. Empty parts of that row drag
the window, and a double-click follows the Mac's setting:
Zoom, Minimize, Do Nothing or Fill. Fill relies on an available undocumented native
action, not an imitation by Zoom. Its appearance follows Light or Dark and inherits
under System. In full screen the bar hides until the pointer reveals it; the
notice and error windows and a UI that does not declare it keep the ordinary title bar. A
browser, another OS or a desktop app without the integrated bar reserves nothing; an older integrated desktop app,
which reports no centre for the lights, keeps the whole band as the page's row.

A screen that cannot read the choice follows its host (owner 26.10, #1111 A). Main and
setup open at once: the Mac's room colour, Windows' app mode, or GTK's theme until its
WebView takes the matching room. The page then paints its saved choice; showing waits
for no page. Pre-server windows (already running, Git required, startup failed) keep the
host. A Windows contrast theme keeps main dark, others white. Native samples cover
Windows 2025/WebView2 and Jammy GTK/X11; Windows' dark held-canvas provenance and packaged
startup remain unqualified. Login uses this browser's saved choice, else the device;
Telegram connecting uses the Mini App's, else Telegram's palette. Login/pre-server pages
inline `theme.js` and `ui.css`; Telegram restates room and ink. Frozen launchers need a new
app; source-handoff shells take source updates. Login/Telegram take an ordinary update.

**Interface size** (Settings → Appearance, under Theme) is one slider that makes
everything larger or smaller, per device (owner 23.10). Whoever
owns the viewport applies it, never the page by scaling itself: the desktop app
zooms its own window as a browser's Cmd+ does (50–200 %, ⌘/Ctrl + − 0 in tens
and, on a Mac, the View menu; its next window opens at the same size); a touch screen lays the page out at
another width (from 75 % up to the size that still leaves 320 CSS px); a browser
on a computer keeps its own zoom, which no page can set, and the control names
its keys; where neither exists (a Mini App in Telegram for Android, Telegram
Desktop) the size stays 100 % and the control says so. A size applies when the
slider is let go; a size the device cannot keep lasts until the page closes, and one the
desktop window has not taken (on its way, refused or unanswered) stays the owner's choice on
the slider, which says so and can be chosen again. Ouroboros sees the size in the owner's
surface fact (the desktop window's once it took it) and can say where to change it, never changes it.

Appearance belongs to one installation in one browser profile or desktop client on
one host name, never an account or server, and stays when the server moves to another
port (owner 27.10, #1111 A); another installation, profile or device keeps its own;
`localhost` and `127.0.0.1` are two host names, and the Telegram Mini App keeps the
choice of its own address. A choice an address saved before this rule carries over
once, when that address next opens, unless the installation already keeps one, and is
then removed there: an interface directory or an older build on that address, as after
a rollback, reads System until the owner chooses again (owner 28.10). Clearing site
data returns the choice to System; clearing only cookies does too, except at an
address whose older choice has not carried over yet. A browser that refuses cookies
keeps the choice for its address only and says so; refusing storage as well, it lasts
until the window reloads. The installation scope is the theme's alone: a touch screen's
Interface size and the notification choices (§9) stay with each address. Switching repaints
mounted charts and diagrams without rebuilding views or losing drafts, and so does a skill's
stylesheet that comes or goes ("Skills in the page"). A chart the host
draws (widgets, living cards) gives its series four default colours in one order,
deeper in Light (#474); Markdown charts and iframe interiors keep their author's
colours. Keeping the choice through a desktop quit needs an app (launcher) from
7.2.0, whose WebView storage persists; in-app updates replace the core, never that
app, so Settings → Appearance names an older app by its version and says its choices
reset at restart. Only a full quit and relaunch proves survival, never a server
restart. Mechanism: ARCHITECTURE §3 “Theme, frames and alerts”; the desktop
window and a restart of the app: §3 “Navigation and shared UI contracts”.

---

## 1. Type scale

Four sizes. There is no fifth.

| Token | Value | Role |
| --- | --- | --- |
| `--type-meta` | 12px | Labels, notes, chips, timing/quota lines, captions |
| `--type-body` | 14px | Default reading text, values, controls, row titles |
| `--type-section` | 16px | Section and card titles |
| `--type-page` | 24px | Page / wizard step title, and display text (a login code) |

Line heights: `--line-meta` (1.35) for short meta lines, `--line-body` (1.5) for
prose, `--line-title` (1.3) for headings. Small text meant for several lines (a caption, a note, help) is never led
tighter than `--line-meta`: its rule states that leading where it sets the size, or keeps the looser one its context
gives. A one-line label keeps its control's leading, even when a long name wraps. A rule that sets the small size
states its leading.

Rules:

- A value with no exact token **rounds to the nearest token**. It never mints a
  fifth size. 13px becomes `--type-body`, 15px becomes `--type-section`, 11px
  becomes `--type-meta`.
- **No new raw `10px` / `11px` text on a migrated surface.** Below 12px the
  dark theme forces a choice between illegible and glaring, and the glaring
  option is what produced the owner's "too much small high-contrast white text"
  report. `tests/test_web_typography_static.py` enforces this.
- Control chrome keeps its own dimension tokens (`--button-font-size`,
  `--pill-font-size`). They are control geometry, not the reading scale; do not
  replace them with type tokens or vice versa.
- **The one reading exception: a full rich chat answer.** A chat bubble whose
  message is rich Markdown (an answer, the Project completion mirror, a
  `markdown: true` System row) is long text at the bubble's 16px reading
  size. Its headings step up from that text: `--md-heading-major` (1.25em,
  20px) for `#` and `##`, `--md-heading-minor` (1.125em, 18px) for `###`,
  the reading size for deeper levels; its tables read at that size too. The
  steps are relative to the reading text, not UI sizes, and only the rich
  answer's heading rules read the two tokens (§5) — they and a delivered
  document in the reader (§5 "Document reading"). Nothing else changes
  size: controls, labels, cards and page chrome keep the four sizes, and so
  do the compact surfaces (a Skill Review report, a task timeline) and the
  other rich-content cards (the question card, the update description).

## 2. Hierarchy rule

**In any row, card or field, exactly one thing is primary.** Everything else
steps down. Concretely:

- **Label** → `--type-meta` in `--text-meta`, sentence case.
- **Value** (the thing the owner came to read or change) → `--type-body` in
  `--text-primary`.
- **Meta** (last run, quota, effort, timing, provenance) → `--type-meta` in
  `--text-meta`.
- **Section title** → `--type-section` semibold; **subsection heading** →
  `--type-body` semibold. A bare `<h3>`/`<h4>`/`<strong>` that inherits the
  browser default is a defect: it lands at bold 16px full white and ties with,
  or beats, the content it introduces.
- A Markdown heading is a subsection heading too — a `--type-body` semibold
  label in a Skill Review report, the question card and the update description,
  and its row's own size in a task timeline — except inside a full rich chat
  answer, which is reading text and follows the §1 ladder instead.

**The 12px UPPERCASE label pattern is retired** on migrated surfaces. All-caps
at a small size costs legibility, widens every label, and when a panel repeats
it dozens of times the labels collectively out-shout the values they describe.
Authored label strings should read as sentence case; CSS must not manufacture
caps with `text-transform`.

**A secondary page orders by meaning, not paint** (audit №9, owner
2026-10-28T22:09Z). Costs leads with the known spend and, in that card,
whether it is final, its unresolved upper bound and what is unknown; composition,
hold and technical counts follow, quieter. Under a monthly limit the month's calendar stands before them (§5 "A limit's card"). Budget leads with the limit in force (Total budget, or This month under a monthly
limit) and Consciousness, last 24 hours (§5 "A limit's card"), then the limits' edit rows; a card whose limit holds a wake names it with its door and “If its
charges stay as they are, there is room again by HH:MM ZONE” (rounded up, zone named, else unknown). New own-clock
wakes that hit the limit in force or the 24 h consciousness allowance end cleanly as `Stopped` (keeping their unseen
observation window for the next scheduled wake once there is room again); if a pre-upgrade or per-task-cap wake
is held on a budget card, that card names it with its door, no control, since raising the budget alone resumes nothing (a wake the monthly limit stopped goes on by itself, and the line says so)
and Resume and Stop now stay on its card and block. Activity names a
work whole in primary ink above its facts; a duration reads in seconds below a minute, then minutes, hours or days;
missing time is absent, never `0s`. A running queue row shows elapsed time alone unless counted execution reads
differently. Then it names both, noting earlier runs only when execution reads longer.
A narrow temporary-space tray puts a qualified size under its group's name. A widget
card's ⋯ menu and move handle are one quiet pair at its head's end; lifecycle controls wrap below. Costs shows a
placed widget whole and a chosen room's daily spend (owner 2026-11-22), the pair a door to Widgets, content the
author's, order the owner's.

## 3. Foreground and state colour

| Token | Meaning |
| --- | --- |
| `--text-primary` | The one thing this row/card is about; the label of an action |
| `--text-meta` | Real secondary content: labels, notes, hints, meta lines |
| `--text-secondary` | A quieter step below meta: a dense repeated field; a setting's name or an unchosen option on a capsule |
| `--text-disabled` | Genuinely inert or incidental content only |

`--text-muted` is a legacy alias of `--text-disabled`; new work names
`--text-meta` or `--text-disabled` so the intent is readable in the diff.

`--text-secondary` is a real fourth step, not an alias: it sits between meta
and disabled and is written at ~50 call sites. Reach for it only when
`--text-meta` is genuinely too loud — a value repeated on every row of a dense
list, a chip's supporting word — and `--text-disabled` would be unreadable.
The criterion is the same one that governs the whole table: **if the owner has
to read it to act, it is `--text-meta` or brighter.** A load-bearing caveat, a
one-off note, a hint that explains a control: those stay at meta. A control's own
label is not content: it follows bible principle 4 (an action's label is primary, a
capsule's name or an unchosen option secondary). A tone or an
unclassifiable ink is what produced the original "too much small
high-contrast white text" report from the opposite direction, so a rule that
declares a size and no colour is still the worst of the options.

Two failure modes this table exists to prevent, both observed in this codebase:

- **Secondary content parked at the disabled foreground.** A load-bearing
  caveat rendered at `--text-disabled` reads as greyed-out chrome and gets
  skipped. If the owner is meant to read it, it is `--text-meta`.
- **Secondary content with no foreground at all**, inheriting `--text-primary`.
  This is the loudest of all failures because it is invisible in the CSS — the
  rule simply declares a size and says nothing about colour.

### Brand accent

The brand red is **one value**, `--accent`. Every appearance of it is either
that token, the named roles built on it (`--accent-light` for accent text, the crimson ink on light,
`--focus-accent-border` / `--focus-accent-ring` for focus), or a rung of the accent alpha ladder
(`--accent-08` … `--accent-55`, fills included; in the light theme the crimson tone
and its hover are `--accent-10` and `--accent-14`, while the dark theme's crimson tones are opaque fills of their own,
listed in the seed table).
A new alpha is a rung added to the ladder, never an `rgba()` literal in a rule:
the ladder is what makes "make the accent calmer" a one-line change instead of
a grep in the light theme. The dark theme's crimson roles (the tones, the crimson word, the
focus border and ring) are values of its own seed rather than rungs of the ladder, so a new
accent rewrites those few tokens there too.

The app and first-run wizard consume the same palette source. A shared accent
change updates its named roles and alpha ladder there; neither page shadows
those roles with its own values. `tests/test_web_typography_static.py` checks
the actual stylesheet links, nonempty shared roles and per-document variable
resolution. The SM1 browser oracle also checks both rendered documents after
restart, so a missing link or a page-local override cannot pass as consistency.
A wizard-only layout token is fine; a second value for a shared role is not.

### Focus

Keyboard focus, including a return, has **one** appearance:

```css
outline: 2px solid var(--focus-accent-border);
outline-offset: 2px;
```

`outline-offset: -2px` serves a control in a strip clipping an outer ring.
A Project transcript uses two gutter corners (owner 28.10), quiet after a
pointer until a key; forced colours use an inset system-colour ring. No blue
or green ring in ordinary themes, no `box-shadow` outline or colour matched
to the control. Pointer returns restore focus without a ring.

**Hover paint is not a focus ring.** A rule written as
`.x:hover, .x:focus-visible { background: … }` gives a keyboard user exactly
what a mouse user gets by accident and nothing that says "you are here". Where
a control wants both, the shared paint stays in the hybrid rule and the ring
goes in a `:focus-visible`-only rule of its own.

Text fields keep their own idiom:
`border-color: var(--focus-accent-border)` plus
`box-shadow: 0 0 0 3px var(--focus-accent-ring)`. A field already has a border
to recolour, so an outline outside it would be a second frame.

### Controls and editable choices

Text, number, password, select and multiline fields use the same `.ui-control`
family; `.ui-switch` acts at once, `.ui-checkbox` on its form's Save. `.ui-field` groups a
label, control and optional `.ui-field-help`. A placeholder is an example,
never the field's only name; guidance that needs several lines stays readable in the field's description while the
person writes. An empty multiline field shows no sideways scroll bar under its placeholder, at any
Interface size; a field that takes one value per line does not wrap its lines. Help and validation belong to that field without
changing the alignment of neighboring controls and their actions.

**Three choices, three controls.** Pick one is `.ui-radio`, tick any is
`.ui-checkbox`, an on/off that acts at once is `.ui-switch`. Every check box is
`.ui-checkbox`, and it is round: an input the product draws, with one size
(`--checkbox-size`), one shape (`--checkbox-radius`, the single value that
would make every box square), one white mark on the accent (a white bar on the
accent when mixed), an edge that holds 3:1 on its surface, one focus ring and
one disabled look. Under a finger the glyph keeps its size, and a person can
reliably select each box or radio by a target of its own at least the touch
minimum tall: the label row that holds it, or the space a lone box keeps around
it, never a strip of its neighbour. A box stands one `--checkbox-gap` from
its words, which wrap beside it, and sits on their first line. A form's boxes,
a menu row's, the Panic list's and setup's are inputs; a share part's box and
an authored task's mark, in the chat and in Share's part picker, are drawn
marks wearing the same class, the task's state apart from the part's
inclusion. The exported share card draws a task as document content. Under
forced colours an input is the system's own box and a drawn mark takes the
system's colours. A radio is the same glyph, always a circle, a dot when
chosen. A page places a box and its words, never sizes, recolours or reshapes
it, and no style sheet styles a checkbox or radio input of its own. New
project's Initialize Git says what it does in a help line under the box,
readable before the choice on every surface.

**A search field has one look across the app**: a capsule a row high in the composer field's material, the search
glyph at its start and a placeholder that names what it searches (`Find a project`, `Search settings`, `Find a
skill`), no hairline; an action that belongs beside it (the sidebar's +) stands beside it at the same
height, never inside. What the field matches and what it does with the words is its owner's (Navigation, §7
"Settings").

**Secret visibility has one meaning across Settings.** Show reveals the complete
current value as selectable, read-only text in the masked field's own place,
never as a second field; long values wrap within the column. A typed value is
shown as typed; an untouched saved value is read only when requested.
A prefix or a configured-value placeholder is never a successful reveal. Hide
brings back the unchanged masked field and what was typed; typing a new value starts
with Hide or Clear. Viewing changes neither the value nor what a save or Test
sends. Clearing, renaming the entry, reloading or leaving the
page closes the reveal, and a late read cannot reopen it. Built-in, custom,
skill-requested and MCP header fields use the same interaction; loading Settings
keeps saved secrets masked. Pending reads and failures are shown at the field.

A few short options share a wrapping strip: each as wide as its word and at least a touch target.
Soft crimson slides to the chosen word (`web/modules/segment_fill.js`); composer capsules use the same thumb.
Choices needing a line each form a list (Access). Many or long labels use a native select, clipped within
its column; the platform popup shows the full label. Model Source (§7) uses a live menu instead.
Inherit is a real choice; focus wears one ring.
Model selection uses the shared editable chooser: suggestions assist typing
without becoming an allowlist. A saved unknown model remains editable; a
catalog refresh preserves the real input, selection and composition. Escape
or blur closes suggestions without assigning a value. Selected, hover, focus,
disabled and invalid states have different meanings and remain distinguishable.
Availability never rewrites a selection: a Claude `[1m]` variant whose base
model a usable account lists reads Available, noting that the engine checks the
variant at session start, and an unread catalog reads Not checked. Max output
tokens sit beside the context window as Auto or a whole number for this
exact model, server and account. Apply saves it separately from the role's Save.
While it is pending, the editor leaves fields editable and sends no second Apply
for that route. An earlier read cannot replace a confirmed Apply. Settings reads
the new maximum when its route selection changes. Setup can keep an unapplied
number in its field across an inherited route change (§7); it still belongs to
the route read when it was entered. A late confirmation applies only to the
edit and route that were sent. Web search is its own Source and Model:
Auto lists the routes it may use, a chosen source is strict, and skills, MCP
and browser tools stay independent. A skill's search service can be the Source:
it takes no Model (the saved one is kept) and gets queries only once the owner
confirms its destination.

Tabs are views of one page, never a section's pages, which are its list
(§10 "A section with pages"); they expose one selected view and one keyboard entry point. Arrow keys and
Home/End move through available tabs; a tab strip is a strip, so it wraps and never scrolls, and a restored
tab is already in view. Menus and
editable suggestion lists share viewport placement, not keyboard semantics:
a menu moves focus among actions, a chooser keeps it in the input. Dialog
focus stays in the modal context and returns on close when the caller remains
available. Popups sit outside decorative clipping and fit the usable viewport.

A **message field** — the Main and Project composer, a question's own answer —
sends with Enter by pressing its own Send action, whose validation, disabled
and pending state decide what is sent; a message is sent once. Shift+Enter
breaks the line; Ctrl, Cmd or Alt with Enter send like Enter. Enter sends
nothing when it commits an input-method composition or the field is empty,
disabled, read-only or settled, and once when held; a rejected answer keeps
its draft. A message field grows with its text or placeholder to one cap, then
scrolls; touch keyboards are asked for a Send label (support varies). Under a touch
keyboard the room gets shorter in either layout, and docked the sidebar stays beside it: the
composer caps at a quarter of the visible height, keeps a line and 60 px of
feed; a shorter room sheds air and the capsule row, then feed. A docked room too short for its bar
and one line of its field stays as tall as the window and leaves the typed line to the browser. The composer never rises over the
bar: its staged files give way and scroll, in one sideways row in a short room, where a staged
reply scrolls with them above the field's line. A taller room whose composer cannot hold its staged
files (and reply), a line and those 60 px is short for them while they stay and keeps the 60 px.
What floats above the composer stays below the bar: a voice offer too tall for the band keeps to it;
where the band cannot hold ↓, none shows until the band returns or the keyboard goes down. Reading back puts the keyboard
away; it asks for prose (capitals, autocorrection, spelling), which may correct code too. Every
other multiline field — file editors, JSON, settings and widget forms — keeps
Enter as a line break.

### Composer owner controls

Each composer saves its room's **Model**, **Subagents**, **Context** and **Effort** through the owner endpoints,
in that order after Ouroboros's picture, with Model first. Main supplies a one-time copy of Model (its tier too), Subagents, Effort
and saved Context to new Projects; later changes stay in their room. A new room's Model is concrete, the one its start
gave it, else the one new work in the Main chat would run on then; one that follows Main says so (name `Main`, value
Main's model).
Readback comes from Main state or the named Project, never another room. Saves apply
to new participants; running work retains its choices through Resume. A refusal
keeps the saved value and says why. No scope selector or extra settings row.

**Model is the model the next work here starts on, kept until its owner changes it** (owner 26.11). Its glyph is the
mark of the source that model is reached through (its own known mark; a held record's program, an explicitly unbound
record the generic harness mark — never a letter or an invented logo), lit only while the room has its own; then the
name is that source. Closed, it always shows the room's choice, never a running work's model, and wears no mark for one;
a tier other than Standard follows the model in the accent's word (`gpt-6-astra · Fast`). The Main chat's capsule is a
room's: its pick is what new work in Main and a new room start on. It moves no existing room, running
work, wake of consciousness or role: Main the role is Settings › Models' to change. One running work changes on its card; many, or Main's own model for new work again, by words to Ouroboros.

**A pick of another model makes the next message a new task.** In the window that made it Send reads `New task` and the
empty field `New task...` until that message goes: it starts its own work on it; no running work
takes it. Back on the room's model (for a follower Main's as it is now), or after a tier alone, it is ordinary; a
host command and a Reply to a work's card or a row inside it go their own way and spend nothing. Any other Reply is
the host's to place (its work takes it; a plain quote starts the task): Send stays `Send`, the field says both, and no
Reply is held back. The message names the saved choice, never a model, and the host assigns from what is saved. Where
another window changed the model first, nothing goes on either, the pick falls and the words stay in the field (a
refusal returns plain ones there): the next Send is ordinary.

**A press opens the Model sheet** (never hover), the one exception to inline capsules: a floating sheet above the row
(a modal bottom sheet in the stack layout: its scrim's press or Back closes it first) that never moves the composer
and leaves with its room. From the top: the field (`Model or source`), its help (the editable chooser's sentence: a
model ID the source supports can be entered), `Main` (`Follows Settings › Models · gpt-6-astra`, Main's
pinned account after it; in both Project rooms and the Main chat so a detached Main chat returns to Main in one tap), `By my rules` where offered (§7 "Settings"), one line on a pick's effect (new tasks take it on Auto with its own window, in a room maybe
smaller than Main's; running keep theirs; the Main chat's, said while it follows Main, first names where that is set
and pinned), `Pinned`, `Recent` (the room's model now first), then the sources that can lead a work (those Settings
offers the Main role, never agent sessions; a connected computer's own, `Codex on build-box`, wears the server glyph):
one source's models at once, several under `All sources · Codex, OpenRouter + 7`. Only `Main` follows Main, live; any
other row is that route, so the model a following room runs on becomes its own when pressed. The choice current now
changes nothing, but a server engine's, pressed again, asks for the confirmation it lacks here (§7).
A row is one model through one source, however many accounts list it, never an account: the source, whether it is a
subscription or paid by key (in its place the price a role's line says, §7, where the tier this pick
would run on here is Standard: `OpenRouter · $4 in / $20 out`), its window when known, `Unavailable`
when no account can serve it now; where a line cannot hold both, the facts go under the model's name, which keeps its
line, and wrapped facts read from the same start. Its Pin (the Projects' glyph) keeps that route, unlisted ones
too, in `Pinned` for every room and window; it chooses nothing, writes no recent and leaves the sheet open; a mouse
sees an unpinned row's Pin on hover or focus, a finger always. The field drives the list as a grid: Up and Down
move among rows, then Right and Left between that row's model and its Pin (until then the caret), Enter presses
either; the active row stays its model's. Tab leaves for the tier. Search spans the sources, a model once per provider; a key that cannot send keeps Settings'
"(no key)", "(off)", "(removed)"; where only Main can lead, the list says so and leads to Settings › Accounts and keys.
The catalog suggests and never admits: any id can be used as typed. It is read when the sheet opens, never polled.
Under a finger opening raises no keyboard: the field takes focus on its own press; the list keeps at least one row, and
a sheet shorter than its parts (a phone held sideways, a help in two lines) scrolls. Escape clears the field, then
closes. A pick posts at once and closes; Send waits for it, Panic never does.

**The tier strip** at the Model sheet's foot offers Flex (`economy`), Standard, Fast and Ultrafast for the current
model, transport and account: a follower reads Main's pin or Auto on opening, unknown until confirmed; an own model uses Auto.
Partial evidence reads “some accounts” or “not confirmed”, dotted; a tier the host transport cannot carry, “not sent”.
Offer new Ultrafast only on a transport known to carry it. Keep saved choices and distinct inherited tiers. Hide
Standard alone only when inherited processing already means Standard. An own choice is filled, with Default beside
it; an inherited one wears a ring. With no tier requested the route decides (OpenRouter: its workspace default).

Below, say who takes the choice: a room's new work at admission (the Main chat's too),
a card's work from its next call, and new subagents without their own tier. Hover or focus
previews in space kept for the longest explanation. A key's rate or range needs a complete priced endpoint list for
that model and tier, else “Price unknown”. A press saves in place; a proven refusal before generation can continue on
Standard, and the card shows the receipt.

**Ultrafast asks first** with model, account, price or uncertainty and scope. Main's (enabled or moved, Settings › Models): Main,
inheriting work and fallbacks, new helpers, direct Main review and Safety falling back to Main unless overridden; before rollback
choose Standard or Default; a changed route, pin, account or key voids it; Auto follows its pool; confirm in Models or switch the
waiting task. The Main chat's binds new work at admission, past later chip picks: Auto follows its pool; a named profile follows
its name, so a later sign-in can pay, said first. A replaced API connection leaves old work at its ordinary tier, even
if confirmed for new work. No room copies Ultrafast (a new room copies Main Chat's visible ordinary tier once — including Main's ordinary tier when Main Chat follows Main — and drops that copied seed on model change or return to Main). A role hides
redundant Standard-only processing, not overrides or distinct inherited defaults. Blank Consciousness, Light and Vision inherit Main's ordinary tier and window, not its account. Blank Safety inherits route, account, window and tier via Light then Main. An explicit model or local-lane break ends inheritance. Show known effective windows inline, explain them in More and distinguish them from settings in summaries (ARCHITECTURE §6.2).

Each is a neutral **capsule** of the pills' height — glyph, name, value: `Main gpt-6-astra`, `Subagents Auto`,
`Context Max`, `Effort X-High`; the name in secondary ink at 500, the value in meta ink at 600,
and only the ring's lit arc or Model's mark coloured (crimson; Low neutral ink, Nano the Project's): a level is never amber.
Subagents is no exception: closed, Off is muted and Auto and Swarm read like the others' values; its lit network
tells them apart, and Swarm never fills the capsule (owner 28.10).
Until the room's values arrive the ring stays unlit and the value secondary,
never a faded capsule. Closed, Effort names only the primary level; its ring (a 300°
arc: band minimum..maximum, dot primary) and the button's name carry the range.
Context's word/arcs show its root works' observed modes, not the setting or subagents (owner 08.11).
Its dot marks the chosen arc when they differ; `Mixed` lights the observed modes, unseen is `—`.
Never a fill level. Subagents' network (owner 27.10, G) joins Ouroboros to three subagents: Off lights none,
Auto one subagent/thread, Swarm all subagents and their connecting threads.

**Subagents, Context and Effort open inline, never as a dropdown/panel, one at a time** (owner 11.10; panels tried 26.10,
withdrawn 27.10; Model's sheet is the exception above); its value yields to the strip. Context: Nano · Low · Max under a glass thumb: the strip's
crimson wash, Nano its Project's; Low keeps its neutral word on that wash, since a level the owner chose is never
a grey plate; choosing posts at once, then waits for the answer. Subagents: Off · Auto · Swarm, likewise, Off on
the same wash. Open, one
hint ("Hints") above it (owner 28.10) gives the mode's meaning (hovering another previews it), Context's
dated observation/cause, and «Applies to new steps; running work finishes.» When Settings turns subagents off or they are not set up yet, Subagents says `Off` with a lock; open, Auto
and Swarm are disabled and the hint says why with `Open Settings`, the keyboard's next stop after the strip; the room
keeps its own value. Effort's seven levels carry
a primary pill and two subagent bounds; the primary may lie outside them. A
segment is its word plus `--capsule-seg-pad` a side; the pill covers its segment;
band, pill and brackets share one vertical inset. The primary and subagent bounds never
move each other; the brackets cannot cross. A level tap sets primary; each bracket
has its own handle. A drag keeps its grab offset on whole levels. A stored `minimal` shows at Low until its handle moves.

**A mark keeps from a rounded end the clearance it keeps from the straight edges.**
A pill (the thumb, the recommended pill) is concentric with the capsule, so the band
inset suffices; a square bracket at the last level would graze the curve, so
Effort's end gutter also clears it. The gutter is measured into the fit and outlasts
scrolling and dragging.

**The open strip stays on the composer's line**: beside the others when it fits
(padding down to `--space-1`), else alone while they step aside (down to 3 px, the
pill's corners tightening; the name and divider yield first), last scrolling inside
itself, faded where levels hide. A closed line too narrow drops the names, then
ellipsizes the longest values; before that cut reaches Model's value, Subagents, Context and Effort
fold to their glyphs, which still say their values; folded under a coarse pointer they stand at their 44 px reach
apart, and if that line still wraps they take the ordinary gap, where neighbouring reaches may meet by at most 6 px,
before Model's value is cut (owner 10.11; council 16.11). All is measured, so no breakpoint (`web/modules/capsule_fit.js`).

**It opens in place.** Beside the others the strip grows by its width. Alone, its
glass grows from the closed capsule to the whole line in 300 ms on the iOS sheet
curve, the ring riding on the glass's leading end, while the controls that step
aside fade where they stood (110 ms) and the levels appear one after another;
closing runs back in 220 ms. Only opacity, a clip and the ring's offset move, so no
frame wraps (`web/modules/capsule_morph.js`); reduced motion shows the strip at once.
Inside Telegram a level the finger reaches, and another level or mode pressed, ticks
(§10, Haptics).

**On a phone the row folds while the owner reads back.** Reading back through
history folds the capsule row away: its line collapses, the capsules fade and Ouroboros's picture
waits on the field's last line, beside "+". Scrolling toward the latest, reaching
it, the field's focus or another layout brings it back; writing, a worked capsule
or the field's focus keep it, but a keyboard room too short for a line of history
beside it (under Telegram fullscreen's band) folds it until the keyboard goes down
or the room grows, unless a capsule is open (owner 9.11). Only the owner's own
scroll decides, as with Safari's bars: history paging in or out, rows arriving or
growing, a swipe begun in a card's frame and the app's own jump (the waiting pill
to a question) move nothing (`web/modules/composer_fold.js`; owner 19.10).

**Hover is an accelerator; the press always works.** With a hovering fine pointer an inline
capsule opens ~160 ms after arrival (not while the other is open) and closes
~300 ms after it leaves its zone (the capsule, its hint and the corridor between,
a few px wider; never the message field) unless a press pinned it; the press unpins;
a mouse arriving after Escape opens it as hover, not keyboard.
Touch and keyboard use the press: Enter or Space opens onto the recommended handle
or the chosen mode; arrows step a handle (PageUp/PageDown too) or choose the next
mode, Home/End reach the ends; Esc closes and returns focus to the head; an outside
press closes. Handles are sliders naming their level; closed, they leave the tab
order. An effort change saves when the gesture ends, saves run in order (last wins),
and Send waits for every pending capsule save; a refused
save keeps the draft, says why and returns to the saved value — unsaved values are
never shown as saved.

**What Swarm leaves behind.** An owner message the host accepted while its room was on Swarm says `Swarm`
before its time: a request, never proof that subagents ran. A Swarm root's card says one line, first in its foot,
from its receipt: subagents started (counted from recorded starts, a child's own runs with that child), `N subagents requested ·
K started` where requests outnumber starts, or while none is recorded the subagents requested, with `none started` only
from a receipt that knows its whole tree; then every refused start (`N subagent starts failed`) and every start nobody has
confirmed or denied that no started subagent holds (`N subagent starts unconfirmed`), side by side with the starts, or
`subagents unknown`; then models, `$X known + N not final`, subscription sessions; never minds, waves, families, peaks,
percentages or one sum the facts do not make, and an unknown amount is a word, never $0. Only a root the record proves
tried no subagent has no line and adds nothing to its foot: no fan-out observed and a receipt that knows its whole tree
(complete coverage, its actors, the refusals it read) holding only the root and its reviews. The observation alone, an
older or partial receipt is no proof and keeps its line; a later read that proves it takes the line away
(`web/modules/swarm_presentation.js`). Scheduled work runs on Auto whoever wrote the schedule, so it carries no Swarm line
at all (owner 03.11).

**"+" holds the composer's actions.** Where the paperclip stood, "+" (More actions, a
finger-sized target that keeps the row's height) opens a menu sheet above itself: Attach
file first, then the sections later controls add, each under its label, and a pointer
that opens it from the field leaves the focus in the field. Pasted images and dropped
files stage in the room. During a file drag only the receiving field lights and names
its room; a dialog takes no attachment.
The dictation mic has a slot between the field and Send that takes no room until an
engine is chosen. Contributed chips have a slot at the end of the capsule row that takes
only the room the capsules leave (never a second line: the chips that do not fit fold
into one "+N" whose list holds them) and steps aside with them. A room has no engine choice of its own and the header
no engine switch: a model a server engine answers says it after the model (`gpt-6.2-astra ·
build-box`), never This computer, and yields last.

### The composer field

**One object whose corner never grows.** The field is one floating object: a staged
reply (Replies) is its first line, and the text row with "+", the words, the mic and
Send its last. Its corner is the sheet radius, half its one-line height, and stays as
the words grow from a capsule to a card. "+", mic and Send ride on the last line.
The reply panel is concentric (sheet radius less 8 px), without a hairline; the text
row has no surface of its own (where a staged reply scrolls under it, it wears the field's).
Float and focus shadows add no height (owner 20.10, 1C).
After Quit, the same room, profile and origin restore saved draft text only;
refused writes keep the field. Restoring never sends.

**A Send rises into the feed.** An accepted Send lifts a copy of the new bubble from
where the draft stood, its words on the draft's, to the bubble's place in 340 ms on the
iOS sheet curve: its box moves and resizes, never a scale, while the field's surface,
corner and shadow turn into the bubble's, and its sender line grows in; the bubble
shows as the copy lands. A bubble that moves under the flight (a phone's keyboard going
down after a tap on Send) is followed to its place; a room that goes away (the drawer
over it, a closed Project) ends the flight at once. Reduced motion, a hidden page or a
bubble outside the feed's view: it simply appears (`web/modules/send_flight.js`; owner
20.10, 2A).

### `.muted`

`.muted` is a **colour-only utility**: `color: var(--text-meta)`, nothing else.
It must never set `font-size`. It is written at ~50 call sites that already
sized themselves, and a size here would silently resize all of them. A scoped
rule (`.some-context .muted`) still wins on specificity where a surface needs a
local variant.

### Dark-theme contrast

WCAG 4.5:1 is a **floor, not a target**. On near-black, pushing small text
toward pure white causes halation — the glyphs bloom, and because everything is
maximally bright, nothing is emphasised. The result is a screen that is
simultaneously harder to read and flatter in hierarchy.

**De-emphasise the secondary rather than amplifying the primary.** When
something needs to stand out, drop the ink around it, do not raise its own. All
Primary (16.7:1), meta (9.6:1) and secondary (6.8:1) clear the 4.5:1 floor against
`--bg-primary` with room to spare. `--text-disabled` only just clears it (4.7:1) and is
therefore reserved for genuinely disabled or incidental content; it must never carry
meaning a reader has to obtain.

### A selected state is not exempt from contrast

A **status hue** and a **status foreground** are different values, and the
selected state of a control must use the foreground: a selected control takes a tone, a fill
with its own ink that each theme defines (a chosen option the soft crimson, `--tone-crimson-soft`
with its `-soft-ink`); a status colour reaches a control only through the `--status-*-fg` / `-bg` /
`-border` triple, also defined per theme, and never through the raw hue token, which is not. A
setting value carries no status tone at all (Status marks). Under system colours, which drop fills,
a chosen label is underlined.

The same reasoning covers images. A colour baked into a `data:` URI cannot be
themed, because a custom property cannot be interpolated into the URI string —
which is why the select chevron was a pale `#e2e8f0` on white. **The whole
image is the token** (`--select-arrow`), overridden per theme, not the colour
inside it. `tests/test_appearance_static.py` holds both facts.

## 4. Status and chips

A status has **an explicit foreground/background pair**, never a foreground
derived from whatever generic opacity sits on the element.

A live socket proves only transport. Chat shows `Starting…` until chat can durably save
messages, then `Chat ready` until the server confirms task readiness. It shows the first named
running step (`· waiting for the saved queue` outranks `· loading extensions` or
`· starting executors`), or `· finishing startup` once chat is ready. `Start failed` shows the cause
instead. The room list shows all running steps, causes and whether messages are saved, without
hover. Settings gives the status and step or cause, with Restart on failure. Name required
backup restores. If a damaged queue is set aside, Main history names the copy and the risk to
saved work.

A ready generation losing its task core ends and restarts (ARCHITECTURE §9, Fault
door): one `supervisor_failure` Main row, then the startup notice. `Online` means
ready and idle; known queued, active or finalizing work keeps its label.
Acceptance proves neither task start nor model receipt.

The Update indicator is a flat capsule (a shadow made it look lower than the adjacent version), trailing in the version row and centred on the Settings gear. Green means offered, amber local changes, error failed/refused/rolled back, neutral other states including restart. A short word names the control (`Update`, `Updating…`, `Restoring…`, `Restart`, `Unfinished`, `Failed`, `Unclear`); the tooltip explains it. A stopped resolution shows a bell with no close. Failed or unconfirmed attempts have a separate ×: dismissing hides only that attempt in this browser and reveals any waiting offer.

Announce each build (Development too) once per browser profile and address: a visible toast with its action or an enabled Update in view on Updates. Opening Updates from either list dismisses the toast; so do × and supersession. Without shared storage only this page remembers. Toast and capsule open Dashboard › Updates; neither installs. Drawer dot: §10.

What's new leads with the description or its state: missing and unread differ. A failed check gives its reason; saved words may still be shown as last known. Label earlier prose as partial in the panel; confirmation shows only its exact range. On both surfaces review history belongs only in Details, where it cannot be mistaken for the description: count and name the range's observed merges and locally recorded commits over FAIL or no verdict, even without prose. Don't count earlier PASS or absent receipts; name the number of unread older receipts, and never imply clean from silence.

Confirmed success stays in Updates until the next admitted attempt, with saved-work references and accessible diagnostics, never on the indicator or over a newer offer. A refusal before admission stays with the request; busy work offers explicit retry, not delayed restart. Connection and version prove no success. Update and Replace confirmations say which tasks return, stay paused/held or don't continue, before interpreter and engine facts; the engine's count is engine work. Restart's Details note that sleeping tasks need Resume and that the tasks' Claudexor runs end. The startup notice counts restored rows by automatic return, Resume and Pause using the work projection, keeping just the count for unreadable rows.

Status, owner action, and urgent notification are separate product concepts:

- **Status** states a fact about the affected object, never implying that the
  owner can or must act. Task status uses one factual word family, `Working`,
  `Done`, `Done with warnings`, `Failed`, `Stopped`, shared by host task rows in
  Main and the Project thread (`OUTCOME_PHASE_HEADLINE`). `Done` says the turn ended, not that its goal was
  met. `Failed` is only a result that was checked and not accepted. Work that ended before a result reads
  `Stopped`, whether a person, its author or a cause outside it ended it (a provider, an internal error, a limit,
  an empty answer, a helper that never started); the cause beside the word tells them apart, and only a person's
  direct Stop may stand without one. Short lists (recent wakes, a linked place's work, a team's count) say the word
  alone: its cause is on the card they open. Files lost beside a delivered answer read `Done with warnings`.
  A model's final answer delivered before a stop cut its task's finalization
  is not a failure of the work (owner 15.11, A): its status is `Done` unless another
  fact of the record fails or warns, with no warning mark; the cause sentence, on the
  collapsed line like any cause, names what was not stored, and the record stays
  failed. An answer the host salvaged, one not yet delivered when the record was
  written and one whose origin was not recorded read `Stopped`. Stop now reads `Stopped` whatever it kept (answer and files stay shown);
  a Wrap up reads `Done` over its final answer and `Stopped` without one; the cause names the button.
  Explicit `task_completion/author_stop` reads `Stopped`, keeping its cause and Continue. Saved records read alike.
- **Owner action** exists only when the responsible domain exposes a current
  concrete continuation, such as Resume, Retry, Connect, Repair, Grant access,
  or Restart: a real adjacent control, which severity alone never manufactures.
- **Urgent notification** is a rare, time-sensitive interruption. It uses the
  product's explicit incident/notification seam, not a red status or a failed
  task as a proxy.

A status names who or what ends it; needed facts stay in their owning view. News (a read failed, a restore landed
inexactly) is the one toast, never a chip or row of its own; a place's state (a gap, an upgrade in progress) stays
there. A toast announces news once: its words are read and selected and ignore presses, its visible
keyboard-reachable × only hides it, an action (Open, a way back) is its own button under the words, and its time runs
only while it shows whole, without hover or focus. The page's stack stands `--space-2` under the bar in view or a
row it would cover (`noticesBelow`), right in an LTR interface, clears a docked room's sidebar and ends above a composer
it crosses, scrolling there; a blocking surface (the document reader, a file dialog, the Model sheet) shows its own
notices; the page's wait, their time held, behind it or where a notice's close and first line cannot fit. What a page of
Settings can undo (a skill removed, a chat switched off) is one line at its foot, with `Undo`: the page ends above it. A toast wears
the shared float material without a rim; its tone is its words' ink; its × is small and plain, no plate, in its top
corner, one line of words centred on it, and under a finger the ×'s reach and the action's never meet.
The problem, needed restart or unconfirmed outcome stays in its authoritative view (a card, Updates record or
in-feed history edge) until it changes or the owner resolves it. Dismissing a notice hides it per browser,
never its record (the Update indicator). A plain acknowledgement in
place may end by itself, but where the line is its fact's only home (a setting's row) an error, a warning or a
needed restart stays until the row's next result, an edit or leaving its page. A current fact ends with its fact; unread ends when the message
is shown; a retained record (Updates, history, `Input saved`) lives with its record, with
no timer. Older toasts and statuses are checked against this when touched.

Beside the toast for news, the other channels:

| What happened | Where it is said | What ends it |
| --- | --- | --- |
| An action succeeded and its result shows anyway (saved, copied) | A short mark at the element, or nothing | Itself |
| An action failed and can be tried again | A line where the action lives, with its retry; the words stay in their field | The next result, an edit, a cancel or leaving the page |
| The owner must decide | The question card in the feed, or a dialog; a notice may remind of it, never replace it | The answer |
| A state of a room (starting, reconnecting, a list still being read) | Its status in the room's header, its details in the work list | The state passing |
| An event that explains what follows (a setting changed elsewhere, a work stopped) | A System row in the feed | It stays in the history |
| The program retries by itself | One phrase in the status while the person has something to wait for; otherwise nothing | Success, or the move to failed |

Activity rows separate schedule lifecycle (`active`, `disabled`, `consumed once ·
history`, `ended · history`, `withdrawn`, `deletion pending · work in flight`) from actions
(Disable/Enable, Restore, Delete) and the last run's outcome. The run shows its
stored `completed`, `failed` or `cancelled`, `ran · no message` if it told nobody, or
`outcome not observed yet` until read. Its line is the host notice, else the
whole authored sentence or answer's end. A legacy report has no excerpt; the
door opens that run's card in its actual room, and Details reads the saved
report on demand without posting it. A recurring row says `until` its end, or
`no end` (`until unreadable` if the host cannot read it); on a bounded row, an
ambiguous end or next run adds its UTC offset. Without a named zone, the row labels server cadence and
viewer times separately. Only the host's observation says `previous run still open`.
One-shot history implies no result. The row's name
heads a readable, touch-expandable instruction. A Consciousness wait keeps Disable and explains Off, Panic or
an unavailable reading inline. Details names the assignment, including unknown, separately from a known wait
on an older task. Ordinary controls keep the assignment; the separate, confirmed “Make it my assignment”
changes future runs only.
Consumed and withdrawn rows remain actionable under Finished and Withdrawn. A withdrawn
row says who withdrew it, when and why, and keeps Restore through the retention
window when the host offers it. Restore cancels the withdrawal, never re-arming a fired
one-shot; past a series' end it reads `Restore to Finished`.
Finished rows keep Delete and any saved hold's release, which starts no run and preserves a
withdrawal. An unsaved restriction on an ended row is never `pending`. If a series is extended
since its history-only Restore was shown, Activity explains the refusal and reads the current
actions. A withdrawn row with work known to be in flight stays in the standing list and says so.

A record of what the owner did earlier is history, not status. A skill's
OuroborosHub submission (the version it sent and its PR link) lives in the
card's details disclosure without a tone; it never claims the PR merged or gates
or replaces the card's current action, and forgetting it is an explicit local
choice, not the way to unlock one.

A task-bound `Reviews` history row may be its owner's only retained fact: it
keeps a neutral owner anchor visible but hides task status and typing until a
real task status or activity arrives; review presence alone never means
`Working`, `Done`, or owner attention.

A plan review only awaited when its task ended is not a warning: the task stays
`Done`, its result keeps the host's typed disclosure that the review was still
open (`terminal_host_notice`, read by the CLI and by parents), the card states it
as its cause sentence, and no second chat bubble carries it; a card that reads
`Done with warnings` or `Failed` for another reason keeps that reason, with the
open review stated beside it when the result records it. A result Ouroboros
accepted without its reviewers' approval (failed, degraded or still running)
always reads `Done with warnings`, its reason in the cause sentence (owner,
8 Nov 2026); an accepted revision of a version they passed reads `Done`. A real
outcome keeps its word: no reviewer quorum, a failed, refused or unresolved
slot, a collected blocking finding, a reviewer verdict nobody closed, a rail or
a blocking exit still read `Done with warnings` or `Failed`; a limit that left no
answer reads `Stopped`.

A reviewer panel that settles after its task already ended adds one System row
naming the reviewed version (delivered, different, or delivery unknown) before
its verdict. Its reviewer lines name the model that answered as an engine
reported it (else the requested one, labelled so: a direct API route's own
target is a request, not a report; two seats of one model stay two lines) and
say each outcome in words: passed it, rejected it, inconclusive, still awaited,
outcome unknown, not sent, unavailable, or answered without a readable verdict;
an unavailable reviewer's cause is quoted as the delegated engine's report,
never as the provider's. A reviewer's shortened note, like an engine cause the
host's own bound shortened, says only that it was shortened; the row offers the
exact applied record as a download once the host stored it, and a cut of the
whole row names that record only then, never a guessed link. Slot ids, verdict
tokens and omission markers stay in that record and the model's mailbox. The row
lands inside the finished card (its Reviews group carries the note, the timeline
keeps the row); a standalone row appears only when the task has no card here.
A late PASS of exactly an answer delivered before its reviewers answered clears
only that wait's warning. The existing late-review event carries the current
outcome to the finished card; history reads the same outcome beside the original
ending row. Newer card facts win over older outcomes. Title and meta stay. Saving and showing
late criticism does not replace passing it to Ouroboros: the host owns sources
and fact delivery; Ouroboros judges the evidence, explains it and chooses any
further work on an admissible turn. The untyped terminal host notice and the
origin-addressed routing notices stay ordinary rows by design. Local diagnostic
failures stay inspectable in details and Logs but do not relabel the whole
still-working task. A child keeps its own word and cause (`Stopped` when it was cut off or never started)
inside its parent while the root continues under its own authoritative status.
In root ending summaries, episodes and Main completion rows, a typed cause
without a sentence reads "The recorded reason has no description yet", with
its exact code in accessible details. Authored warning prose and raw host text
stay intact; never infer meaning from spelling. The loop's forced-finalization rails
(round limit, deadline, grace window, context, unabsorbed children) and the
supervisor's timeout reaper (maximum running time, deadline)
keep typed codes on the record and incident key, and the
card, the reaper's grace toast, kill notice and salvage line, and the loop's own
fallback text all say the one sentence from the shared table
(`project_dialogue.TASK_CAUSE_PHRASES`, whose browser twin lives in
`task_reason_words.js`). The routing receipt under an owner message is such a surface:
a refused addressing act carries the host-composed `cause` sentence
(`project_dialogue.routing_refusal_cause`, one host table for the receipt line,
the System row and the picker toast), a landed act carries none, and an unknown
reason stays raw. A picked choice the queue still holds reads `Queued, not confirmed
yet`, live and after a reload, never as a failure. A provider failure quotes only the provider's own sentence (a
long one, or one its producer already cut, shortened in words beside the Logs
pointer); a fallback notice names the failure class first (owner decision 25.10).
A terminal row without one names the host's classification (beside an
engine-relayed error code and parameter, as the provider's) and points at the
Logs, which keep the host's record (a stream error's sentence as an excerpt):
neither an exception's text nor an engine's composed diagnostic reaches the
owner's row.
Host text speaks only for the host's own actions, counts and signed quotes; a
source it could not read is unknown, never zero. A terminal whose preserved
output was never reviewed shows that output labelled, not hidden: a short
labelled excerpt beside the pointer to the full copy, so a `Stopped` card over
applied work is never a bare headline and never names preserved bytes without a
way to reach them. Where a stop receipt already carries the same text in the
very chat the card is written to, the card keeps the label and pointer alone; a
card in another chat keeps the excerpt.

| Role | Foreground | Background | Border |
| --- | --- | --- | --- |
| Success / connected | `--status-ok-fg` | `--status-ok-bg` | none |
| The owner's attention: the owner's move, or a warning worth reading | `--status-warn-fg` | `--status-warn-bg` | `--status-warn-border` |
| Error / failed | `--status-error-fg` | `--status-error-bg` | `--status-error-border` |
| Neutral / classification | `--status-neutral-fg` | `--status-neutral-bg` | `--status-neutral-border` |

- **Status renders as a mark + text** (Status marks below). The mark carries the
  state at a glance, so the sentence need not shout it in saturated colour and
  sits at ordinary reading contrast.
- **A known outcome owns the status; an unfinished lifecycle stands beside it.**
  When a task's outcome is settled while post-task work still runs, the chip
  states that outcome from the five-word family and `Finalizing…` is a SECOND,
  quieter fact next to it: not a replacement, not a sixth status word, never
  something the card title carries instead. The pair is one accessible name, so
  a screen reader hears the outcome and the hold together. An owner stop
  outranks the hold entirely and speaks for itself. Dashboard → Activity applies
  this to a row's own outcome, never its root's: plain `running` yields to it, a
  queue wait or hold (`pending`, paused, sleeping, held after Restart) stays
  beside it as the second fact, and the row keeps its controls while the task
  still occupies the queue.
- **Neutral is a real state**, not an absence of one. A classification chip
  (which agent, which family) is neutral: a tag, not an alarm. A tone value the
  code emits (`muted`) must have a rule; falling through to a default is how
  chips end up white.
- Chips are `--type-meta`, not smaller, and are not uppercased.
- `--green` / `--amber` / `--red` are the saturated hues, for things that are
  not text: dots, switch tracks, progress. The `--status-*-fg` tints are for
  text on near-black; do not swap them. (A `--tone-ok` / `--tone-warn` /
  `--tone-danger` alias family, plus `--accent-task` / `--accent-system` /
  `--accent-user` / `--accent-project` and `--ui-tone-*`, were named here and
  referenced by nothing, so every surface invented its own literal instead. They
  are gone; the vocabulary above is the whole vocabulary.)

Completion and criticism are separate facts. An informed
author finish may complete the subject while its original review remains
FAIL or DEGRADED; the old critic alone must not paint that completion Failed.
Execution, artifact, verification or publication failures still apply.
Corrections the retired Blocking held without fresh approval and an explicit unfinished stop
remain unaccepted; live `task_completion` / `author_stop` reads `Stopped` unless reviewers rejected the result, keeping its reason and work, never inventing PASS.
An older task-acceptance fail that was only an explicit Advisory host declining a
second panel over an unchanged answer, its verdict short of FAIL, reads `Done with
warnings` with that sentence; the stored fail stays beside it, a published Main row
keeps its words, and any other case stays `Failed` (owner 25.10, A).

### The tone primitive

Two shapes carry a tone, and they are not interchangeable:

- **A status sentence** — `.ui-status[data-tone]`. Foreground only, rendered as
  dot + text. Filling it would turn every inline status into a badge and make
  "connected" the loudest thing on the panel. A room's status beside its title is
  its word and one status mark (the sentence's own green dot only at rest), never a
  filled chip.
- **A status chip** — `.ui-chip[data-tone]`. The full triple, because the chip
  *is* the status and has nothing else to carry it.

Surfaces whose tone is a class suffix rather than `data-tone`
(`.toast-*`, `.widget-table-status`,
`.widget-metric` / `.widget-callout`) name the same tokens. A task card's chip
(`.chat-live-phase`) keeps its phase classes as facts, its tone in the
`data-chip-tone` its painter writes; Logs reuses it for a failure alone (owner 14.11, «переиспользуются»). A surface that
paints only its edge (a card tinted by its state, a callout's left rule) takes
the border and leaves its own background alone; a toast inks only its words: fills
over live content cost contrast.

Adopting these tokens applies the semantic status contract, which already
governs every surface; it is not a token migration of those surfaces and does
not move them into the migrated set in section 8.

### Status marks

Every surface that says what a work or a room is doing draws one small family of
marks (`web/modules/status_mark.js`, the `.status-mark` recipe in `web/ui.css`): a
Project row, Ouroboros's card (Main's), Ouroboros's picture (on his card and where it opens the drawer), a room's status, a work-list row, a
task card's chip, a question's head, a skill's job, a subagent map's token. A mark carries two facts in two
channels, and nothing else draws a work's or a room's status dot, bar or ring (a
status sentence's or a composer chip's dot is its tone, §4; a map's bud is a member drawn small, its mark's shape
and hue painted by `status_mark.js` and standing at rest too, §5).

- **The shape says what the work does.** For projected work the server names it
  (`mark`, `ouroboros/gateway/work_status.py` `mark_of`); the client adds only the
  facts it alone knows (Room work status).
  - *moving* — three 4 px dots 3 px apart in the 1.15 s typing wave (each lifts 4 px and a little larger,
    150 ms after the one before, rising and falling continuously without a shared resting beat): work runs;
  - *still* — the same dots at 40 %: queued, or a wait that ends by itself;
  - *pause* — two 2 × 8 px bars at 70 %: paused, by the owner or by Ouroboros, until Resume;
  - *ring* — a faint 7 px ring: not confirmed (an incomplete read, a closed socket), never a guess;
  - *dot* — a 7 px dot: one fact (the owner's move where nothing moves, new messages where nothing works, an outcome);
  - *none* — rest draws nothing.
  The ring stands at 55 %; new messages lift the still dots and the ring to 60 % and the bars to
  full strength, so the crimson reads.
- **The hue says whether there is something for the owner.** *Ink* is the
  surface's own ink (`currentColor`), a chosen row's selection ink included, so a
  mark follows the name it marks and never out-shouts it. *Amber* (`--amber`) is
  the owner's move: an unanswered question or an action only the owner can take; it
  outranks the other hues. It tints the moving dots, so one mark says that the work
  goes on and that something waits for the owner; where nothing moves it is the lone dot. *Crimson*
  (`--accent`, its light crimson in dark) is new messages: it tints the work's
  shape, or is the dot where nothing works. An *outcome* is a dot beside its word:
  green for Done and Done with warnings (the word says the warnings), neutral for
  Stopped (ended before a result, by a person or a cause), red for Failed.
- **One mark per place.** A row, a bar, a chip or a head carries one mark; the
  owner's move comes first, then an outcome beside its word, then new messages,
  then the work's shape in ink. A lone dot in a list is only new messages or the
  owner's move where nothing moves; Ouroboros's picture, which stands for many rooms
  where it opens the drawer (Main and the Projects), shows the owner's move as the dot,
  and only when no room waits and none is unread does the same dot signal an update
  instead, its own green or failed red (the drawer's fallback, §10).
  On his card the trailing mark is Main's own, so the picture's dot there stands for the
  Projects: one request, one mark.
- **Words carry the meaning.** A mark is decorative (`aria-hidden`); the word
  beside it or the place's accessible name says the same fact ("Working · new
  messages", "Something here waits for you"), so colour is never the only channel.
- **Motion.** Only *moving* loops; reduced motion stops the wave, and the moving
  dots then stand at full strength, apart from the still ones. A mark that changes
  shape on a live chip keeps the moving dots' width, so the word beside it never
  moves. A status sentence's own dot (`.ui-status`, Settings sentences) is drawn by
  its CSS at the same 7 px in the same hues; a room at rest says `Online` beside the
  shared mark's green dot (the amber dot while the room waits for the owner's move, defined next). Both speak only at rest.
- **Amber is the owner's attention and nothing else:** (1) the owner's move — a
  question still unanswered (the ones Main's pill counts, whether its task stands on it, goes on under its
  assumption or has ended, and a Project's answer whose delivery a restart left unknown), or what only the owner can do: sign in, Reconnect a stopped MCP server, a spending limit (work the monthly one stopped goes on by itself: its line names the day, two bars and no amber), Resume after a
  restart, crash or Panic, grant access, a skill review that must run first, local
  changes before an update, an Evolution chip, the consciousness chip or a Consciousness sentence that needs the owner
  or was stopped by a spending limit (new starts refused by its allowance, or its own wake proven held by a limit: its
  allowance, the limit it started with, the total or monthly limit, a cap or limit of its own work), or whose own wake a stop of
  the app or Panic holds for Resume; (2) a warning worth reading — warn toasts and sentences,
  Settings and onboarding notes, warnings inside task timelines and reviews,
  account quota, and a work that went to a fallback route by itself, until that is resolved
  (its card's model fact and the same word in the Main sheet); (3) the System voice (a pale tint in the light theme, its name
  in the dark one), a voice, not a status; (4) a few data categories that are not statuses (Storage
  categories, the fourth default chart series). What goes on by itself or what someone chose — queued, waiting,
  paused, pausing, stopped, unconfirmed, work in flight, a mode, a level, a setting
  value — is never amber; the fallback above is amber because the work then runs on a model nobody chose for it.

A Project row's mark ends with its time, on the end line of every row and Ouroboros's card (Main's count just
before it), and gives way with the time to the row's drawn controls (§10), its words kept in its name; a deleting row draws only `Deleting…`, its census fact kept in the accessible name. An
activity repaint keeps the row and menu nodes. A mark never carries a counter, percent or text animation.

Enforcement: `web/tests/status_marks.test.js` pins the mapping and that only
`status_mark.js` builds the anatomy and writes its shape and hue;
`tests/test_status_marks_static.py` lists every stylesheet rule that paints amber
under one of the four categories above and fails on a new one;
`tests/test_status_marks_*_browser.py` measure the marks in Chromium and WebKit.

### Unread

New messages are crimson, and only where the owner reads. The sidebar has one number,
Main's on Ouroboros's card: the standalone messages not read yet (below), shown while
a Project is the room open over Main (which reads none of its messages meanwhile; a
place over Main changes nothing there), a crimson pill just before the card's mark. A Project row says it
with its mark's crimson tint (its work's shape, or a dot where nothing works), never a
count, and the Projects have no total; where it opens the drawer, Ouroboros's picture carries a
crimson dot while Main or a Project hidden in the drawer has some. The owner’s amber outranks it; only when
neither shows does the dot pass to the update (§10). On his card, Main’s count and each row’s mark say it.
Project names keep one ink. The room’s revision and shared cursor give every device the same count. Main
seeds a never-set cursor from its first known snapshot; later arrivals still need to be shown.

For Main and a Project, the crimson number and mark mean *there is a new message in
this conversation that you have not read*, never *something moved*; work marks,
notifications, toasts, task controls and Stop/Panic keep their own meaning,
unaffected by it.

Unread revisions follow successfully stored conversation rows: a failed write
keeps the existing live-delivery behavior but cannot advance saved history's
revision, so this counter guarantees no delivery durability.

- **Counts:** each new standalone message in the conversation — an ordinary or
  proactive reply, a question, a root task's final answer, a standalone System
  message (a root task's terminal incident included), a delivered photo, video,
  file or link card. A question or a delivery is shown alone and counts whichever
  task sends it, a child task included.
- **Does not count:** anything that changes a task card rather than the
  conversation — narration and progress, lifecycle, incidents raised in a
  task's progress (root worker failures included; they still toast), host rows placed in a card (custody, late
  review results, merge receipts, a child task's terminal incident), and a child
  task's own words and final: a child speaks to its parent, and its card shows
  them. Where a row is shown decides, never its kind: an incident shown alone as
  a System message counts, one shown in a card does not. A placed row is card
  content even where the page has not loaded its card and shows it alone. A note
  between works does not count either: the host saves it without marking the room
  new (`publish_relay` logs it without `feed=True`), so a stack of notes lights no
  crimson number; the card itself is where the owner sees that works are talking.
- **Read:** a covering history read must paint the newest arrival clear of the header,
  composer and covers in the visible room of a focused window: the drawer under a finger or
  springing back, a Project panel sliding in or out, an open modal such as the document
  reader. Credit waits until the cover has gone, then is offered again without another
  history read. Later cards can bury it even at the bottom. An unread opening lands on that message, paging older if
  needed (the page limit bounds retention, not reach); a read room opens at the
  bottom. A gesture (even in an inner box), question, leaving the room or window,
  or page failure (bottom and Retry) ends this intent. Later reads and arrivals
  never jump. A question opened from its Main mirror has priority;
  showing it reads no newer messages elsewhere. Collapsed cards need not open.
  The newest message is the one that arrived last: a late answer keeps its
  written time and chronological place. While reading elsewhere the crimson mark remains
  until that message is shown by scrolling, `Scroll to latest message`, or a
  return to a room left following it, as the app's start, Main pressed again and
  a notification always do; a return to a room left in older history keeps that
  place, ↓ marked, and a window shown again keeps the reader's place and reads
  the message if that place shows it. Opening alone never clears it. Unknown newest
  arrivals (an unfinished line, a damaged row) acknowledge nothing and are never
  searched for; state refreshes recheck an open unread room until history is
  repaired or newer standalone content arrives. A room with no standalone
  message is read at the bottom only once its clean start is reached (by bounded
  search, the opening or `Load more history`). An old child's final whose
  lineage appears only on another page can keep the crimson mark once the room is shown.
- **Several clients** share one read cursor that only moves forward: a room read
  on one client stops showing the crimson mark on the others at their next state
  refresh, and nothing read is shown unread again.
- **Observer views** (`?observer=1`) show unread without creating or moving read
  cursors or recording message reads. The builtin browser uses this mode for
  this installation's UI; scripts opt in. Session storage keeps it across reloads
  until `?observer=0`, and passes it to windows with an opener. Without storage
  it lasts only for the current document: reload needs `?observer=1` again.
  Intentional writes and human views are unchanged.
- **One message in two rooms** counts in each until read, then is read in both
  (owner 28.10, A): shown whole in either room, every part on screen at some moment
  (a long one by scrolling, a wide block by panning it; a folded or hidden part, or
  rows under a notice, a menu or the Project sheet, do not count; history must first take the row, and a moment counts only in a focused paint, so a live frame waits for the read that returns it). Only it: no
  cursor moves, so the other room's unseen messages stay unread and its opening
  lands on its newest unread message instead. Read is not an answer or done.

### References and actions

One owner intent has one control, built in one module. Tokens and primitives
cannot guarantee that alone: every copy of a control can reuse a primitive while
its caller still chooses the words, glyph and class, which is how "take me to
this Project" came to be drawn six ways. The rule is therefore about intents.

- A **reference** points at an entity that exists in the product and goes there
  when pressed. A Project is referred to by the Project reference (the Projects
  glyph, the Project's name, `↗`) and by nothing else, wherever content points
  at it. `project_reference.js` builds it and alone raises `ouro:open-project`;
  a caller chooses a layout (`inline`, `footer`), never a label or a
  class. It names the Project wherever its row carries the name; a Project never
  named, one beside a same-named title, and the owner's routed message (whose
  caption names the destination) read `Project`, never an id. It claims no
  activity (the work card's chip does). Its accessible name says in words what
  the glyph and the arrow say in pixels (`Open project <name>`, or `Open this
  question|answer|work in <name>` where it lands on one); nothing depends on hover.
- A **row link** in Ouroboros's Markdown, `[words](row:<chat>@<ts>#<hex>)` with the address
  `memory_read` prints, refers to that one saved row: in a room's message it is a link (pointer
  and Enter) whose press is a quote's jump, through the row's own room when it lives elsewhere;
  anywhere it cannot be followed (Telegram, a document, a shared file, a Place's history) it reads as its words,
  as does any link whose address a message may not follow.
- **Two forms, one recipe.** The reference is a capsule: it leads a Project-bound work card's action
  row at that row's 28px height and meta size, and sits everywhere else: under a mirrored answer, a
  Main notice of a Project's work or a System lifecycle row (in the shared `createSystemMessageActions` row, token spacing, wrapping,
  focus-ring clearance), ending an owner message's one receipt line ("Passed on to «work…» in": the
  owner asked for it compact on 27.10, the name stays stored whole; "Started as a task in"), and in a
  Main question copy's voice line beside `Ouroboros`, at that line's 28px height and meta size
  (`.ui-hit-area` keeps a finger's target; under a finger the line leaves the head's × its column, so
  neither takes the other's). The whole capsule is the
  target, with one fill whose hover and press deepen the whole capsule; no
  border, ring or hairline, and no width that depends on where it sits. Inside the dark
  Ouroboros voice its fill is that voice's capsule step and its ink a lighter Project ink, so the
  name stays readable at rest, hover and press. Long
  names ellipsize before a portal row's controls shrink, never into smaller type;
  accessible names stay whole.
- A **command** is a button: it changes or confirms something, or goes to a
  place that is not such a reference (`Load older messages`, `Open widgets`).
  Tabs, toggles, menus and the navigation list keep their own roles; a status
  chip states a fact and is not a destination.
- A **task** has an inline door (`.consciousness-inline-link`): `Open in Main ↗`, or `Open run ↗`
  for a known Project. `task_reference.js` alone raises `ouro:open-task`; landing uses that room's history.
- An intent that will be drawn in a second place gets its door first (siblings:
  `docs/inventories/UI_CONTROL_TEXT_INVENTORY.md`).

### Chat authorship and System rows

Voice follows authorship, not severity or transport. Model-authored replies use
Ouroboros's voice; host-composed commands, receipts and diagnostics use
System voice. A **System row** is a chat message with `role="system"`, in the
yellow/amber system treatment or its task-card placement. `role` alone selects
voice; `system_type` names the kind, not the author (the Project question and
completion mirrors are System pointer rows showing model-authored bytes in
Ouroboros's voice). New host producers stamp both fields; relays keep them through
delivery, persistence and history. Model narration, proactive replies and
questions stay model-authored even when typed. A press of a host-drawn control (a button, a Telegram inline
button) is the owner's act and the command it composes is host text: no owner row is written,
and the command's one System receipt (`command_reply`) or the work it starts carries the press;
words the owner typed into the control (an Evolution objective) stay theirs, exactly as typed
(`ui_control`). A forward is the owner's act too: its bubble keeps their sender line, which then names
the words' writer (`Telegram (name) · forwarded from …`, or only `forwarded`); Copy takes the words alone.

A host fact has a subject, and the subject names its carrier: a task's fact is a
row of its card, a fact about the owner's message is the typed annotation on that
message, and a landed act publishes no row (its receipt or card already says it). One exception: a skill's
sign-in offered as a button in a conversation is said there once (`sign_in_connected`), since its card is elsewhere.
The mind's Storage → Free request is reported in Main as a typed System row (`storage_free_notice`).
A standalone System row exists only where nothing else can carry the fact: no mind
can speak, no mind will read the message, the owner's own direct act, the
runtime's state (a settings change saved outside the app: one
`settings_changed` row per save, what changed and who changed it; the app's own
writes publish none), Main's Project lifecycle, or words signed by their author (a reminder, a
skill notice). It is one short typed mark in owner words, never a
paragraph or text written for a model, and a notice's phrase, step and details follow principle 7
(`ouroboros/host_notice.py`). `tests/test_host_message_voice.py` keeps
every host type stamped as a literal at its send site in one of these classes, with
its counted producer sites. Room status carries connection loss; reconnecting adds
no feed row or counter in Main or a Project (`tests/test_reconnect_feed_browser.py`).
Only the first open after a reload onto changed code shows `Restart complete`.

Language follows authorship. Settings → Appearance → Language (`OUROBOROS_UI_LANGUAGE`)
renders chrome and System voice from the install's generated or imported memory,
never a repository dictionary. Status, cause and question state use stable codes
(`tr`), labels and help their English (overlay), relayed host sentences exact text
(`tx`). A notice joins its phrase (fixed text or templates) and step (code) in one
language, in the host for Telegram and in the window for display and Copy. A new
dictionary updates the mounted line. Missing words stay English, never blank or guessed. Durable
rows keep English and codes. Model prose, names, logs and code stay literal.

Authorship also has a time axis. Ouroboros's voice means *the model, now*. Words
the mind wrote earlier for a later moment (a note left with
`schedule_followup(notify=true)`) reach the owner at that moment as a System row
(`system_type="reminder"`), never as a live reply: the host prepends one
signature line, `Reminder · Ouroboros · written <when> · for <when>` (plus
`· delivered <when>` when downtime held it back), and keeps the words verbatim,
never rewritten, summarized or re-timed; the next turn reads the row as a host
fact (type `reminder`), so Ouroboros knows what the owner was shown. A skill
holding the owner's `notify_owner` grant speaks the same way in its own name: a
`skill_notice` System row signed `Notice · <skill>`; under `project_notice`, a `project_notice` System row in the open Project it names; memory reads its words only as that skill's data. The Safety Supervisor does too, once
per work, destination and level: when Ouroboros's identical re-issue goes ahead over a DANGEROUS
reading or a flag marked as an act the owner would stop, a `safety_notice` System row
signed `Safety Supervisor · not Ouroboros's words` names the call, the flag's reason and
quote with its host-verified source, the work and the owner's brakes, and claims no delivery. An external program's note
signs its own name the same way: its row shows the program's literal words under
`agent "<label>" (declared, not verified)` — an author the host recorded but never verified,
never the owner's or Ouroboros's name (`agent_note_received`). The mind's own window keeps the
same time axis (ARCHITECTURE §10 invariant 33).

Formatting is asymmetric: assistant text always uses the sanitized chat markdown
renderer regardless of `markdown`; ordinary System text is escaped unless
`markdown: true`. Owner text stays literal, with each explicit http(s) address
linked. Typed `skill_review` rows keep their own renderer. Voice does not confer
task finality. The untyped terminal-host-notice contract is a documented
exception, not a pattern for new notices.

Built-in chrome uses words and monochrome `currentColor` vectors, not decorative
emoji. System keeps its resting body and amber/gold label without an edge; status stays explicit in
words and the tone primitive. A System row's words, its title and its status sentences read at the voices' 16 px, the
title strong; its name, time and metadata (a place, a count, a row's answer) keep 12. Functional icons keep state and accessible names.
A host notice writes no pictograph. For rows written before notices, known typed host prefixes
are hidden only at display (`host_notice_text.js`) and unlisted or ambiguous records remain
literal. History, keys and exports keep the stored bytes; Copy keeps a notice's line and, for two
older notice types, their translated text. Authored text, quoted evidence, names, documents, logs and author
widget icons/interiors are not chrome and keep their characters.

Main's empty-chat greeting speaks in neither voice: it is host copy in a quiet
`.chat-empty-welcome` placeholder (a `Welcome` label over one sentence), never a
bubble, a history row or a model reply (`web/modules/welcome_preference.js`). It
appears only after a successful recent history read whose own window reports
complete coverage, over a feed with no message or task card (the typing indicator
and the ephemeral `Restart complete` row are chrome, by the same rule that gives an
empty feed its history loading state). Every later read withdraws it while in flight, so
that loading state, then any failure, shows instead; only a complete answer brings
it back, and it leaves with the first message or task card. Project rooms never
show it.

The sentence is a hidden install-wide preference with no Settings control: the
`welcome` key of `state/ui_preferences.json` under the data root
(`~/Ouroboros/data` by default). Change only that key and keep the file's others:

```json
"welcome": {"mode": "default", "text": ""}
"welcome": {"mode": "hidden", "text": ""}
"welcome": {"mode": "custom", "text": "Good morning."}
```

`default` shows the built-in "Ouroboros has awakened", `hidden` shows nothing, and
`custom` shows `text` as plain text, never markup (nonblank, at most 500
characters; other modes retain but do not display valid text). The object has
exactly these two keys. Prefer `POST /api/ui/preferences` with `{"welcome": {...}}`:
it validates and merges the value (400 on refusal, without writing). For a hand
edit, stop Ouroboros, back up the file, and preserve valid whole-document JSON
and neighboring keys. An invalid welcome inside valid JSON falls back to
`default` independently; the next save stores that default. Malformed JSON
instead follows the existing whole-file fallback: all preferences read as
defaults, and a later save may replace the unreadable contents. Main reads the
preference when it opens and on every reconnect; there is no file watcher.

## 5. Card and section composition

- A panel is one `.ui-card`-family surface. A card on the room is an object
  (`--surface-object` on `--elev-rest`, `--radius-object`, no border) and a group
  or row inside it a tray (`--surface-tray`, `--radius-inner`); a tray inside a
  tray drops its fill, never a second border weight.
- A section is: title (`--type-section`) → optional one-paragraph description
  (`--type-body`, `--text-meta`) → content → optional note (`--type-meta`,
  `--text-meta`). The description explains what the section decides; the note
  carries consequences and caveats.
- **Order by importance and expected use.** Put first what a typical install
  needs most often or what matters most, and last what most installs set once or
  never: left to right for tabs, header actions, toolbars and pill rows, top to
  bottom for sections, cards and sidebar entries. Decide from what the control does
  on desktop, browser, Docker and phone installs, not from counts: the UI never
  measures use and never reorders itself. Related sections stay together and move
  as a group. The exceptions: the default tab is first; a setup flow keeps its
  order (connect an account, choose models, assign agents); an ordered scale and an
  owner-defined order (Widgets) are never re-sorted; destructive actions and About
  come last, while an emergency stop (Panic) stays where people reach for it; Send
  and Save keep their usual place. A familiar location moves only for a clear gain,
  and a new section takes the place this rule gives it, not the top because it is
  new.
- Subsections inside a section use a `--type-body` semibold heading and stay
  visually grouped with their own rows, their own add action in the head
  (List editors, below). A heading that floats equidistant between two groups
  belongs to neither.
- **A disclosure shows that it opens.** Its trigger carries a visible open/closed
  marker — the native triangle, the shared caret (§10 "Icons") or button/card chrome —
  and reads as a control: a summary beside a help line at the same size takes
  control ink (`--text-primary`) and its own line; one that already reads as a
  control may stay in meta ink. Overriding `display` on a summary drops the
  native marker, so draw it. What opens has one coherent boundary tied to its
  trigger: what a bar discloses hangs under its capsules as the work list,
  a task card's Details opens its facts and notes under the card's own lines
  and Reviews, before its children (earlier episodes after them), short and
  scrolling inside while it holds children, none folded (audit №3, owner
  2026-10-28T22:09Z), and opening moves no neighbouring target. **Floating chrome stays readable:** over scrolling
  content, closed or open, content never shows through its text, and state tints
  sit on that backing. Text controls in one floating group share height and
  baseline; width, tone and icon shape follow their role. The group reflows by
  its own container's width without losing labels, targets or focus.
- Spacing comes from the 8pt tokens (`--space-*`); a new visual dimension
  becomes a CSS variable before it becomes a page-local literal.
- An item in a popup menu or a picker list highlights with
  `--menu-item-hover`. One gesture, one fill: a menu that highlights at a
  different strength than the menu beside it reads as a different control.
- **Content text is always selectable and copyable.** A control may suppress
  selection (`user-select: none`) only on its own label or chrome, never on
  content it contains. Where content lives inside a click-to-toggle surface
  (a task card's summary), the surface ignores a pointer click whose drag
  produced a non-empty selection; keyboard activation is unaffected.
- **A later ordinary primary mouse/pen press on a fine pointer dismisses an
  existing document selection.** The hit is judged by the gesture target, not by whether its box
  happens to intersect the selection: selectable text keeps native collapse and
  drag selection, while non-selectable controls/chrome (including timestamps,
  links and `user-select: none` surfaces) dismiss before activation. Selectable
  `role="button"` text follows the selectable-text rule. Secondary
  or context-menu gestures, Ctrl/Meta/Alt/Shift modifiers, scrollbar gutters,
  and an editable field's own selection keep native behavior. Touch pointerdown
  remains native for scrolling and selection handles; coarse-pointer pen input
  follows the same native path.
- **A markdown heading inside chat is never a page title.** In a full rich
  answer (§1: answers, the Project completion mirror, `markdown: true` System
  rows) it is a section of the answer and never smaller than the text it
  opens: the §1 reading ladder — `#` = `##`, then `###`, then deeper levels
  at the reading size — semibold, in the bubble's own ink, with clearly more
  space above than below. The compact renderer's surfaces keep their density
  (§2): in a Skill Review report every level is a `--type-body` semibold
  label, and in a task card's timeline a heading renders inline, without
  block margins, at its row's own size, with a copyable line break before
  the following paragraph. Other rich-content cards (the question card, the
  update description) keep `--type-body` semibold labels. Bold text in chat
  Markdown and rich-content cards is semibold, so a bold lead sentence never
  outweighs a heading. The page-size `md-h1` belongs to non-chat surfaces
  only.
- **Rendered Markdown keeps its author's structure and text.**
  - A table stays a grid and fills its column. Cells wrap between words and
    align to the top; the author's GFM column alignment holds (numbers right,
    centred columns centred) with tabular figures; only a link, hash or code
    span may break anywhere. In a full rich answer it reads at the answer's
    text size; compact surfaces and cards keep `--type-body`. A table in
    either renderer scrolls sideways only when its columns cannot fit even
    wrapped, and only then is it a named keyboard region (`Scrollable
    table`) whose hidden sides use the shared fade. No stacked row cards,
    no guessing a table's purpose from its words, no smaller text to make it
    fit.
  - A thematic break is a `--divider` hairline with section spacing.
    Inline code keeps the ink of the text around it on its neutral pill.
  - Code is the author's literal text: a fence or code span shows and
    copies exactly what was written (`&amp;`, `<div>`, `**stars**`
    included), and no formatting rule reaches inside it. A rich answer
    reads code as its Markdown parser does. The compact renderer keeps the
    promise for its own narrower grammar only: a fence opened by three
    backticks, an optional label made of ASCII letters, digits, underscores
    and `+ # . -` (at least one letter, digit or underscore; `c++`, `c#` and
    `objective-c` included), optional trailing spaces or tabs, and LF or CRLF,
    closed by the next three backticks; and a code span of
    one or two backticks around text on one line. Other code forms (info
    attributes after a space, a span across lines, a longer backtick run,
    a `~~~` or indented block) are outside that
    grammar, and the compact renderer does not promise them literal. Rich
    prose reads one stored entity layer (`&amp;` shows `&`); an entity never
    creates structure, and raw HTML stays literal text.
  - A Markdown image is never loaded. It stays a visible reference,
    `Image: <alt>`. In a rich answer it is a link through the chat URL policy
    when its address is allowed, plain text otherwise, and inside an authored
    link that link's own text; the compact renderer links it like its other
    links (a refused address becomes their `#` placeholder). Chat media sent
    through the media path is unaffected.
- **A narrow chat column gives every bubble its full width.** A column of
  620px or less — a phone or a narrow Project panel alike — drops the
  wide-screen gutters; the column, not the viewport, decides.
- **A wide room reads in one column.** Centre the conversation and composer
  together up to `--room-reading-width`: Ouroboros starts at one edge, the
  owner's message ends at the other. The feed scrolls across the whole room.
  Its soft edges span it too. Place both groups of capsules at the edges of
  the room, with the ordinary insets and native window clearances.
- **Task summaries outrank Details.** Activity: `--type-body`; collapsed rows:
  `--type-meta`/`--text-secondary`; expanded: `--type-body`/`--text-primary`.
  Details never exceed summary size; inline labels stay semibold at row size.
  Task-attributed uncommitted work: one short fact on the card; exact paths and HEAD in Details. Main's finished row leaves it here.
  Failed scans say unknown; zero adds no line. Done stays Done; no adoption/publication claim.
  What an evolution cleanup moved takes the same shape: one short fact on the card; the repository, stash,
  branch and restore command in its Details row, which stands alone only where no card
  exists. It names what Git did, never whose bytes they were or how long Git keeps them.
  A failed stash command is read back like any other: the row names what it saved or that
  this is unknown beside the failure, and how to put back what it removed. Its literals keep
  their exact bytes (a code span keeps repeated spaces); a path no span can carry is shown
  escaped with no command to copy, and commands that quote a path declare their shell.
  Moving nothing adds no line; a row landing on a settled card re-reads its stored line
  and never changes the outcome word.
- **A nested child card is subordinate to its root.** Its compact identity row
  shows status, role and `Details`; a short task id disambiguates siblings. On a
  narrow card a long status wraps inside its chip, never narrower than its
  longest word, and the role takes a second line before either is cut; only a
  card too narrow for those beside `Details` and its chevron (a 320px phone)
  moves the two controls under the role, never past its edge (audit №2, owner
  2026-10-28T22:09Z). From Queued on, a session child's compact line shows the executor logo, name and selected model; in flight, its run's observed model precedes it.
  On terminal cards, name the model of a single confirmed successful run; other observations stay in Executor details.
  Without that model, or after a retry until the new attempt reports, show the same executor's selection as `requested …`.
  An API-model child names its solve's observed model, else the recorded execution wording, else its agent model, else
  its selection as `requested …`.
  A line naming anything else keeps the selection in details. Coordinator, its provenance and billing stay
  in details; effort stays visible as the leaf's dispatch choice,
  not a provider echo. Its chip uses the child's own frames: the applied level (`Effort High`),
  the asked level when it differed (`Effort High (asked Ultra)`), then its
  source: a pin glyph before a pinned level, `· model name` for a level the
  model name carries, `(Cyber Pro)` under Cyber Pro, nothing for the owner's
  range. A frame without a level paints no chip; an older frame is never
  back-filled. A child keeps one useful activity line visible, a root its whole
  name and line (owner 30.10, B); empty activity reserves no band, and a duplicate title is not activity.
  Full narration and Reviews expand independently. A completed child's result is
  its report: `Report to parent`, semibold at the row's size and ink, leads its
  collapsed line and replaces `[RESULT]` over full text (owner 25.10, A). A subagent the host could not start has no
  report: its cause leads the line, the host's notice to its parent stays in details; a refusal at admission is its parent's
  row naming the refused selection, never a child's lifecycle. The root keeps primary title
  ink at weight 500, children secondary ink at 400. Nested frames keep real
  ancestry on an opaque secondary surface, so white tints never accumulate.
- **The subagent map** (`task_map.js`). The root's words flow around it (under them on narrow cards); thin curves link a team's centre token to at most four
  rows, order and targets stable. Up to four members stand by name. A larger team names three (the selected member, owner moves, busy branches and
  leads first) and leaves its last row to the rest: `More subagents`, its token `+N`, their states and the mark of one who awaits the owner or failed;
  the names and `N` make `Team N`, and that row opens the same list. A row shows executor logo, state mark and name; a lead adds its team's buds and
  count. Under the name, one line: the member's last words, then its model. The words stand alone while the mark says the rest (work, a plain Done and
  its report: until that is read, Done alone); any other state, a wrap-up too, says itself first, then why, then the words; with no words yet the state's word stands. The model is its name alone: that it was
  only requested is in the token's dashed ring, the accessible name, the list and the card. Words change where they stand: the line is one line high
  whatever it says, cut with `…`, so no row moves and words alone redraw nothing else. The model leaves that line first, whole: the words have 12.5em
  of it before the model has any, and a card up to 560px has none. Namesakes keep the end that tells them apart (a short id, a number) however their name is cut. `Team N`,
  marked when a member awaits the owner or failed, swaps the fork for a full-width list in the card: all descendants with paths at the root,
  direct members and `All` at a lead. It shows states, known settled spend, search from five members, Last/Top on long lists. Rows only select.
  The member read takes the place of the root's words with its own real card (`task_map_face.js`), Details, Reviews, Reply and controls: `‹`, state, time ·
  tokens · price; then name, `Details`, last two steps, words, its executor's mark with the model as its row names it, and commands. The executor's name, `requested`, price, time, effort and tool calls stand in Details.
  The fork stands still, the pressed row stays under the finger on a phone, the card is never lower for a press; the centre is the root's token and brings it
  back, as do `‹`, Escape and the same row. A sibling replaces the member, no step back. A pick from the whole list returns to it, with its query, scroll and
  focus. A lead stays among its siblings: `Team N` on its card opens its own team, whose fork stands under its name; the name and `‹` lead to the lead.
  A landing in the root's words brings them back first; their scroll and selection wait. An earlier episode's map keeps its member under it, with Back, Root and parent.
  Fork and door name helpers; telemetry counts external runs the chip confirms. The named Projects glyph converts the root. Only a gesture (a pick, the door,
  a quote, search row or work reference landing on the innermost member) moves the map. Its card holds position even at the live edge. A press or popup holds
  only helpers' paint, height and count, never their words. A settled tree under a closed root folds behind its door unless a pick holds it open; a working grandchild
  keeps its branch (principle 6's exception).
- **An executor label names the executor and states only exceptions.** The
  ordinary case is the logo and bare name — a selected session before dispatch,
  an assigned route beside `Working`, or every settled run ok; it names the
  selected executor, not proof of current computation. A progress actor adds `last update`; a
  refused pin, no run, runs not settled, failed or unverified runs, unreadable
  evidence and an undisclosed outcome split qualify it. One priority phrase
  stays visible; the detail names the other exceptions. Terminal records of a
  dispatched route without run evidence remain explicitly unknown; no promise of a
  later receipt replaces it. A selection that ended before any dispatch keeps its
  bare name and request: no run was due. Counts, the model and its source (requested, observed or `model unconfirmed`), spend
  and access form one detail sentence that the expanded card prints as text,
  never only a title. Settled observed models are separate historical facts,
  not a claim that their union is the current actor. Missing identity stays
  unconfirmed; marks and configured routes never manufacture execution.

A completion notice distinguishes the task's recorded end from the time the
notification was added, both as absolute local dates outside the answer's
copyable body; an unknown historical end time says so explicitly. Inside the
room, the task card's saved end line keeps its notification time and adds the
same note whenever the recorded end falls in another minute or is unknown;
minutes compare as instants, and two that read alike on the local clock (a
repeated daylight-saving hour) carry zone names. Lines saved before the host
recorded end times stay as they were. Delivery keeps its present place in Main;
an older Failed remains that task's result even after a different task succeeds.

### Document reading

Markdown and plain-text chat files, Ouroboros's or the owner's, open with
`Read` over the conversation (a full sheet on a phone). Photos (also `View`
in their `•••`), owner pictures and delivered PNG, JPEG, GIF, WebP or AVIF
files (`View`) open there too. Other files, SVG included, keep the Open /
Download dialog; the reader keeps both, plus image Copy. Close, Escape or the
backdrop return focus to the opener at the same place. Leaving that chat's
screen (another page, a Project room over Main, a notification) closes the
reader; composer files stay.

- Text uses inline bytes, a delivered artifact or current stored owner-upload
  bytes; uploads are not rehashed per read. Images use their tile's source.
  Text errors explain known refusals. Image errors hide HTTP reasons: URL
  images offer Retry even for 404; failed inline images offer Download.
- The header adds no message. Name/photo caption, type and size stay untranslated;
  controls translate. Titles preserve line breaks and wrap whole in a bounded
  keyboard scroller; actions wrap before squeezing the name. On a phone sheet
  the name keeps its row beside Close and every action stays in sight under it
  in two groups, the view (`Formatted`/`Source`) or image-scene zoom controls
  (`−`/`Reset`/`+`), then the
  file's (Copy, Open, Download): one row when both fit, else a row each; nothing
  goes under a menu (audit №5, owner 2026-10-28T22:09Z). Image-only A Scene is
  the scoped exception chosen by the owner on 2026-11-05: on a coarse phone its
  existing chrome is visible when opened and a tap on the image stage toggles it;
  keyboard focus, Escape and the existing actions remain available. Text readers
  and non-image sheets keep the always-visible rule. This change does not add
  swipe or sibling navigation between images.
- Images open as an image scene fitted to the stage. The scene owns a bounded
  focal zoom with visible minus/reset/plus controls, double click/tap zoom,
  pinch zoom and pan; keyboard arrows pan while zoomed and `0`/Home resets.
  Phone/coarse-pointer chrome is visible when opened and can be toggled by a
  stage tap; keyboard focus, Escape and the existing file actions remain
  available. There is no gallery or sibling-image swipe in this change.
- Markdown follows the reading size and heading ladder of a rich answer (§1).
  Single newlines inside a paragraph are soft; explicit hard breaks stay.
  Raw HTML and SVG stay literal, images stay references and never load, and
  relative links read as words. `Source` shows decoded text unformatted,
  dropping a leading byte-order mark, not a byte view. Nothing is editable;
  all text is selectable.
- Plain text reads monospaced and wraps; only tables and code blocks scroll
  sideways, inside themselves.
- Text reads at most the first 1 MiB. Longer files show that prefix, noting how
  much and that Download has the whole; a character cut by the limit is withheld,
  not called damage. Non-UTF-8 bytes show as � with a note; NUL bytes refuse text
  display. Reads and images unfinished after 30 seconds stop with Retry;
  nothing retries by itself.

### History edges

An initial read shows one disabled `Loading saved history…` pill at the feed edge,
not a header sentence; where this browser kept the room's newest text under the proven
data profile, a bounded preview stands under one `Saved text preview · updating`
line: plain words under their speakers, no times, actions or read credit
(`web/modules/chat_preview.js`). Every Main and Project room read in this browser keeps
such a copy: its newest 80 whole rows within 200,000 characters, all rooms within 1,000,000
(about 2 MB of the origin's storage), the room saved least recently (each newest read
saves it) giving way first. The first canonical page replaces it, a selected passage
staying until released; after a failed read it says `not current` beside Retry, painted
before or after; a refused session or sign-out erases only these copies, and a deleted
Project's copy in its data profile goes once this browser learns of the deletion (a `deleting`
row a state read brings once the socket proved that profile, a lookup of that Project, or the
complete list Find a project and Show more read), staying within the total until then. Task activity remains separate.
A failed read and an inexact restoration are news: each is told once per episode by an ordinary toast, only while
its room is the one shown, and withdrawn when the room is left or covered (§4); the edge keeps the fact, its words and
its Retry while it is true.

A room opens at its newest arrival. Back in the same page session it follows the
fresh end or keeps the older passage, disclosures and selection (unless dismissed),
↓ marked and arrivals unread. A hidden window holds the selected room's deliveries
undrawn and settles send echoes. Main does the same while covered. On show, kept
deliveries appear at once, with Copy and links. A room that stays visible paints even
without focus. Show or returning focus asks history for nothing it did not miss: a
newest read that failed or a quiet one cut short is asked again, the first return reads
what came between the opening page and the first connection, and a connection silent
past the server's 15 s beat has its newest page checked quietly; a break, lost
coverage or unfinished catch-up still needs recovery. One that died within that beat shows
the last known chat until the watchdog closes it, as a room left on screen does; the dispatch
mark of a saved send, which no frame tells, waits for the next page. The first answer, close or
secret cancellation after return reads the current question before sending. An old
routing choice checks its row in this profile. A late read sends only a Retry still in
view (Quiz card); a pending jump to a card waits for the covering read and learns from it.
History owns order, controls and read credit. A mirrored question, exact quote,
search match or work row takes priority: its bounded page becomes the room's
history, `Load more history` goes older, ↓ goes to the present.

A room's pages count its messages, never other rooms' bytes; the newest holds
its newest messages. `Load more history` reads only that room's older messages
(owner 2026-09-14 and 2026-10-05), appearing only while any remain. One press or
positive scroll gesture at the reading edge reads until messages land or the
room begins. Arrivals cannot shift this older cursor; return reads gaps below.
Narration loads alongside conversation; its unread past cannot keep the control
once conversation reaches its beginning. A page around
narration-only work pages its narration.
The floating `Scroll to latest message` (↓) alone returns to the present: it
immediately reaches retained messages' end while fetching fresh history, even
after absence, disconnect or failure. Older loading yields; fresh loading shares
a current read. A confirmed present follows without reading.
Return and arrival reads, automatic too, keep ↓ visible and pulsing like the
history loader. Waiting is no error; empty rooms respond
immediately and land on arrival.
Only a successful, complete covering read begun since the last disconnect
confirms freshness. Retained rows, including a follower's restored place, earn
no fresh read credit. Arrival navigation reaches the covered
newest-arrived message wherever it lies. After a target jump or revisit,
↓ restores the present paging chain even on a partial latest read, keeping useful
partial history accessible.

Failed history reads offer Retry at the in-feed edge. Partial pages show gaps;
Retry never blocks their rows, older history or navigation. An older read refused because the room's
rows changed (`history_view_changed`) starts again in the same gesture around the oldest message shown and
continues older from there, as a landing does (the walk to an unread arrival reads the present again, which names it anew); it says `Loading…` meanwhile, and if that read fails its edge
alone tells why, beside a Retry that starts again so. A newer read so refused, or an older one no message shown can
anchor, offers `Refresh history`.
After an unconfirmed attempt, ↓ stays visible at the retained end as Retry; a bare
disconnect is not a failed read. This Retry starts a cancellable return;
Refresh and other reads' Retry preserve place. New reading gestures,
even in bounded boxes, or navigation supersede pending ↓ or questions.
Failed full-output reads keep capped previews; collapse and expand to retry,
with no Retry control.
Wheels, swipes and keys scroll bounded boxes first. At the live edge, scrolling
down follows replies even within the same frame (on release for drags). Scrolling
up or revealing an earlier control holds that place. A resize alone never starts
following; replies stay below the passage shown at arrival.
Returning to the earlier desktop size before a reply, or bringing back the phone keyboard, restores the held place.
Expansion or full output preserves place; only a newer line moves a card timeline to its end. Pictures grow up above the
passage or down in it.

Reading far back releases newest pages, bounding retention as replies arrive.
Disconnected fragments or uncertain coverage show
`Some saved history is not loaded. Shown messages may have gaps.` at the
in-feed `Load more history` edge heading the window, as do a store being upgraded and Main's unreadable project
list (owner 21.10), never over newest rows (U021).
Bytes added after an empty-source read remain missing until read from its
start. Mixed cards keep one node and this note; dates, shared row IDs and exhausted
cursors prove neither a separator nor full coverage.
`Beginning of saved history` requires complete conversation delivery.
Retained origins say `Saved project context` until a matching canonical row
adopts the node and removes the label; context proves no archive coverage.
On return, a lost place falls back to its card, then the clamped prior position; the edge says so while it holds.
Reconciliation keeps visible rows, card lines, selection, focus and expanded
Reviews in their actual nodes.

### Room work status

The room bar follows its title with a word in status ink and the same mark as the sidebar. A preparing turn adds its step (`Preparing · Building context`); `Thinking` requires a sent model call. At rest the control has no frame; hover/open adds a neutral tint; nothing follows the mark, no caret or ⋯: the capsule itself opens the list. A host-dated silent work leads its quiet line with `No recorded progress since 14:02` (after a recorded Stop), until its own progress. Keep status ink, no amber or new mark.
A work comprises a request, its Continue episodes and live subagents, delegated runs or post-answer upkeep. Bar, work list, sidebar, cards and tray render the server's state; a nested card shows its own member and external work. Activity uses the chip's queue words and the work's controls, never raw codes. Parked helpers, and helpers asleep with nothing left to wake them, close when an ended root's tree falls quiet; a live member can keep them resumable and amber visible. Without a projected state (e.g. Main's owner-action message or an old card), map the recorded census phase through the table pinned to `mark_of`. Show an owner move only on `can_resume`, `requires_owner_action` or the card's own question. The room says its busiest work:
working, then queued, waiting, paused, and its mark is the server's status mark
(Status marks), moving while anything in it runs (a paused work's finishing review too).
While something waits for the owner the mark is amber beside the room's word; a Pause is not the owner's turn. On a narrow bar a question waiting for the owner's answer is
the question glyph in the amber dot's place, in the same hue; moving dots keep their shape and an action keeps the dot. What waits is the server's `turn`: a question
a task stands on (`question`), one still unanswered while its work goes on or after it ended
(`open_question`: the set Main's pill counts, kept across a read that does not vouch against it), an owner
action. Only what the
client alone knows lies over the server's mark: `Reconnecting…` (a ring; `· server answers`
once the core answered and a later attempt still failed: an observation, never a cause),
`Updating…` (a ring) after 300 ms of history recovery, the owner's own unconfirmed send and the
owner's own Stop press (moving), and `Starting…` with the boot phases that refine it
(no work mark; the owner's amber stays). The title
ellipsizes first, and a new word never moves a neighbour or resizes the bar.
The transcript's typing bubble stands under the owner's last message, unless it is in doubt, until its own work
puts words, a question or its card there; another work's card never hides it. Its dots move in a live chip's ink
with that work, else stand grey. Work that answers no message here shows it only while no card runs.
Pressing the status, or ↓/↑ on it, opens that
room's work and only that room's as one floating list under the bar's capsules, the same in every
room (an opaque sheet starting at the status, up to the last control or one reading column, whichever is narrower): one row per work, the owner's unconfirmed sends, and unfinished cards an
incomplete read has not confirmed (shown unknown, without controls). A Project
with nothing else keeps its latest represented root card. Every room's list ends with `Room commands` (§10), so its
status opens it even when nothing is listed, and the list then says `Nothing running or queued.` above them, but only
when the room's current complete read over an open socket proves it: a read without its work, an incomplete or a
failed one says the list may be incomplete instead; a
Project's starts with the room's whole name, wrapped (its title in the bar keeps one line, §10). A row names its work (its
coined name or the request's title, never `Continue: …`, else the owner's
message) in two lines that keyboard focus or open details show whole, with the
state under the name and its quiet line beside it, the row's mark before it (an
outcome is a dot in its tone: Done and Done with warnings green, Stopped neutral,
Failed red). The word is the current episode's alone; the line says its reason, then
what still runs beside it (subagents, external runs, review work beside a task that is not
running, such as the review a Pause lets finish, a run nobody can confirm); a work card's chip says the same word with the same line
beside it (less what a mapped root's map and telemetry say, §5), and the sidebar's name says both. An outcome stays beside `Finalizing…`; `Paused` stays until Resume, its
line saying who or what paused it (the owner's press with its time, Ouroboros, nobody when a press declared no one),
the words the declaring press recorded following its head verbatim whoever declared it (`You paused it: …`); a park
past its hard deadline says `Deadline expired` instead, even for work remaining after an answer, keeping that author,
time, answer and outcome without a wait-to-resume line, while `Close` is a separate neutral offer, once on its exact
task's own row or card, described by that name (a granted Stop stays, Panic selection leaves it out, materials stay);
`Waiting` says what it waits for and goes on by itself when that happens (a sleep: each source it chose, joined by
`or` — the subagent by its name, else how many, its external run, a service, a reviewer, a sender by its name, else a
message — and its time last, in the viewer's clock, a time alone also waking on a message; a record
that saved no choice reads `until it is woken`), unless a subagent its sleep chose is paused: the line then says so and who resumes
that subagent (`… until Ouroboros resumes it` only when this episode may ask for it,
or `until you resume it` after Panic; a Continue's earlier subagent, or one
the monthly limit stopped, is just `paused`), with no new control or turn; subagents an earlier attempt left running
read `Working`, with their count; `Queued` names a listed work holding
its lane (`behind “…”`), never a free worker; an
access wait is not an answer wait, and unknown stays unknown. Under the state a
live work shows its authored focus (`update_focus`: stage · done · left), led by its time,
quiet, at most two lines. A finished row shows the author’s closing sentence (past its abbreviations, never
into the next paragraph), once: an unauthored name that is its first sentence shows it in its place; a held cause wins, else
nothing, never old focus.
The name opens the work's message, even when finished. The visible card or owner
message needs no read. Otherwise a Project looks up its current episode, then the
original work only if no message is saved for that episode. Main looks up the original
work. A landing closes the list; it stays open during the lookup and describes any
absence, move to another room or failed read in Details. `View question`,
at its row's end or under its words in a narrow list, goes to the exact question and answers nothing; every question of the room's turn is reachable: a confirmed work's
row links one, and each further one, one whose work is unconfirmed, or one no listed work holds, has its own row,
named by the question's first words (`Question` when its row carries none) under its card's status word; that row's name goes to the question too. A row offers exactly the
controls the server lists for its work, each at its exact task, on the shared
task controls: Stop ends the whole work (every episode still running, the newest
first), `Stop earlier attempt` only what earlier attempts left running, and
Resume, Hurry and Wrap up act on the current episode. Pause ordinarily acts on
the current episode too; when the current episode holds no work of its own and
one unique earlier root is proven pausable without an ordinary hold or Stop
barring it, Pause acts on that earlier root so confirmed remaining work stays
pausable at its own target. Known refusals hide controls.
An author-stop Continue offer reads saved facts; its press checks money and explains a refusal
(owner 04.11, explicit unfinished work under unchanged limits). A waiting Continue names its wait and starts
when earlier work settles. Running work offers no Resume there. If only recorded unknown starts remain,
its individual Resume asks the server to check. A fresh choice lists the requests. A Continue returning to its
working checkpoint after a plain app stop keeps its earlier choice for the same requests. A
paused or saved Continue resumes into its wait if all earlier work is running or queued (owner 1.11,
«Один Resume возвращает в существующее ожидание»); other unknowns refuse. A newer Pause,
Stop, Panic or the owner's Restart replaces the wait. A
refused Resume stays as dated history beside the stop it answered about, never
the reason, a control or the owner's turn: the line ends `Resume refused at
17:49` (`Resume by Ouroboros refused…` for its own), the card's and row's
details and Main's message give the door's words, and an accepted Resume or a
newer stop, even one pressed while the door still worked, drops it. When that
Continue's own start is refused after its earlier work settled, the line says
`Continue tries to start again by itself · Start refused at 17:49` in place of
the wait, with the words in details, and it starts once that clears. While
open, order and focus hold, and work that ends keeps its row and outcome, without
controls, until close. Escape, an outside press or leaving closes it; `Back to
reading` returns to the passage left, reading its page again if it was let go, or
to the present the reader was following. Navigation never changes the next message's
recipient, opens another pane or manufactures activity.

**A session on another computer** keeps confirmed engine policy apart from the local return receipt. Without confirmed permission, its file receipt remains visible, without session controls. Once one of a card's runs is
elsewhere, each delegated row names the computer its recorded run names (never this computer by absence). Each session has
its own Details, kept once it ended: `Runs on` (server glyph and computer, with the confirmed end or its unknown or
refused state), `If MacBook Pro goes silent` (Stop after the session's period, or Finish on its own). Only the confirmed
choice is selected. After `Applying…`, show a refusal or an unresolved choice; the selected choice can supersede
a pending opposite one. Show an inherited end as such. Name earlier limits and warn when switching back can add time.
No changes during enforcement or after Stop. `Started by` and the files there stay visible (`size unknown`). `Let them go`
confirms discard and names the loss of uncopied files. A stop time requires enforcement for every process. After a page
disconnect or a failed read, label the last known deadline as such: the host may still renew. While its computer is
silent, a stop is unconfirmed or the engine is stopping it, its foot says
so with the ring and the word (`Stop asked, not confirmed`, `Stopping`) and `Check status`, never colour alone
(`web/modules/remote_sessions.js`). A Panic press marks only the sessions then known to it; a new session keeps its own controls.

### List editors

A list editor is a section where the owner adds and edits entries in place: setup's roster and
keys, an MCP server's headers. Settings draws a list as heads (§7 “Settings”).

- A new entry, added from its group's header (§6), appears at the end of its own group, is
  scrolled into view (the shortest distance, without animation) and takes the caret in its
  first field; one saved from its own page is revealed in its list the same way. Remove hands
  the caret to the entry now in its place (the next, else the previous), or to the add action
  once the group is empty, never to the page.
- A freshly added entry is an invitation, not an error: where a list validates in the browser
  (setup's roster) it shows a neutral hint in its meta line until the owner tries to save; the
  error then names the entry and stands beside it (tinted with the status pair, never dimmed),
  the section-level line its summary, and an entry added later is an invitation again.
- A per-entry on/off switch is a `.ui-switch` closing that entry's head and acts at once (a
  `.ui-checkbox` in setup's form), with its own accessible name and target. An entry switched
  off is not dimmed, locked or removed: it stays editable and keeps its own status, and the
  switch never merges into the availability axis beside it.
- **Which entries hold a role** (Settings › Agents › Reviewers) has its own view, offered even when
  none does: those entries without switches, one switched off marked `Off`, under a line that counts
  how many are enabled for it and ends in its one action. That opens a choice over every entry,
  holders on top: a head is its check's label and opens no page, neither a press nor an ordinary
  answer moves a row, and one taken out stays on top for the visit. Count, Cancel and Save float over
  the rows in the menus' opaque material; the first entry, and whatever the keyboard reaches, stands
  clear of them. Save writes the changed marks alone, once, into the list as it stands then (an agent
  taken out of review still takes tasks); a failed Save or a declined question keeps the choice.

### Reviews inside task cards

Reviews belong to their presenting task's or subagent's card (owner 25.10, quiz
answer A: compact opinions under the card, full text in the reader). Harness and
API marks identify delivery beside explicit execution evidence; neither marks nor
reviews create child tasks or prove execution.

- A card's quiet `Reviews N` door is Details' independent twin, in a root's head beside
  it, in a child's foot (owner 30.10, B): no alert, verdict or dollars. It opens flat
  rows named for the reviewed subject (`Code review · goal`, `Plan · revision
  n`), each with its state and a time · tally line; only an opened row takes the
  tray. A reviewer is two lines: model (else the requested one, `requested · not
  reported`), counted or adviser, outcome; then its critical finding (or that it
  is only in the full answer), else a note, else the engine's own cause (a
  reviewer's own first words, or that its answer was empty, where no verdict
  could be read), with Read. A verdict the Light model read from a reviewer's
  story says so, and Read opens the story, then that reading. A reviewer
  Ouroboros wrote to during the review says that too, in a plan's council as
  well. A review Ouroboros itself could not complete (owner 01.11, #2516 taken:
  the review reaches the parent with its cause) says so in one line before its
  reviewers, with Read of its saved note, secrets masked; a reviewer it never
  sent, or whose outcome it lost, then adds no cause line. A narrow card (its own
  width) puts the state under the subject and wraps reviewer lines to two.
- Rows speak one table's words (`review_record_card.js`): `passed`, `rejected`,
  `no verdict`, `not sent`, `verdict not recorded`; a reviewer `passed it` (with
  notes), `rejected it`, `inconclusive`, `outcome unknown`, `awaiting`, `not
  sent`, `unavailable`, `answered without a readable verdict`. Tokens and codes
  (`QUORUM_FAILED`, `DEGRADED`) stay in Record facts and Logs. A state is the
  status sentence in its tone; live work is the moving status mark. Owed seats
  use the host's wait facts and `since` (local 24-hour clock, a date when
  earlier; never inferred), not a second definition.
- A record a commit landed under opens its row with one sentence on that commit
  (owner 29.10, A): which commit (the one the task's recorded adoption took, alone
  or within a later adopted commit, else the newest), whether its tree is the one
  this review read, and what this record's verdict says of it. The author's
  decision is named, its reason quiet below, only for the commit it governed.
  Other code than the reviewed tree means the review covers earlier code, never
  "unreviewed", and the head adds `· earlier version`. The sentence wraps whole at
  any width; the reason may stop at two lines, Record facts keeping each landing
  with its decision and whole reason, and where landings past the panel's bound
  are kept. The closed row, verdict and tone stay the record's; no landing (an
  older record, a failed commit) says nothing. Limits are stated as such: an
  unrecorded tree or a cut adopted range reads as not recorded, and a commit the
  task's record does not name reads only as committed, which denies no adoption
  (one the task failed to record stays unnamed here).
- A merge receipt row in its task's card says the merge's outcome and, unless its
  review passed exactly what merged, a short coverage label; a coverage sentence that
  says more than the label is the row's second line inside the card's Details, its
  codes stay in the receipt, the PR body and the merging agent's result.
  A later FAIL of that record appears below with one retained report link when
  available; it creates no Main row.
- A work whose review returned FAIL or no verdict carries one quiet phrase on
  its card's line, `Review: FAIL or no verdict N× (latest: <reason>) · author
  continued M× (latest: <disposition> — "<head>") · landed over it: K
  commits · skill "<name>" left on over review problems`, a part only when
  recorded (unknown is not zero; a part with no count before it names what it
  went over; a skill left on although no review passed its current files
  reads `over review problems` or `with no review verdict`, several as a count
  with the latest), the first live,
  all on a page load before Details open, running ones too (a Project work's
  portal in Main shows it live and once its Details open), and one Details
  row, `Review returned FAIL or no verdict` (`Skill left on without a passed
  review` when that part stands alone), with the stored heads (300
  characters, an ellipsis when cut; `review_gate_card.js`): counts, never a
  row per decision, no Main row or Telegram message of its own; the Telegram
  completion carries it. It never says merged or running, nor that a skill is
  on now; a child's outcome counts on its root's card, naming the child.
- Read opens the selected saved answer in the document reader (Markdown, Source
  exact; a failure note as plain text) and never regenerates a review or
  switches sources after an update; limits, Download, timeout and focus follow
  Document reading. An unavailable original is named so; normalized saved
  skill/applied detail is labelled so, read through its task's review door.
- One Record facts per row lists the record (label, value): identities, verdict
  tokens, pool, strictness, reason, not-reached causes, a stopped wave's code
  and words, costs (measured, zero, subscription or unknown; wave totals over
  priced seats), failure codes, requested and observed models apart; PASS may
  have findings. It scrolls in its own box; the row's foot says the panel line.
  One unreadable record is a local `could not be read` row beside readable
  neighbours (Logs print it too); older records have a paged Read that keeps the
  task's finished phase (`may be` when a rotated index cannot say); an older
  count alone makes no row or door. A preflight stays one informational seat.
- Start progress labels the frozen model/route/profile as requested; settlement
  reports that same slot's observed execution or says it was not reported. An API
  model sent in a request is not an independently observed provider label, and
  duplicate model slots remain distinct. No global last-run identity fills a gap.
- Disclosure is user-owned: results, retries, failures, task end, reconnect and
  loading update in place, never opening or closing the task, Reviews or a row.
  Keyed updates keep each row's nodes, so focus, an opened Record facts and its
  reading position survive and a word beside a mark changes with it. A failed
  read stays visible on the closed door; an unresolved local warning is one
  sentence inside the opened row. Open rows state exact accounting only where
  the domain proves it, else `Cost unavailable`; closed rows never show dollars.
- The Plan group is the plan record (nobody votes, no verdict word): `N
  objections may hold` (an owner-marked reviewer's, warning tone), `N open
  objections` (added critics' only, warning), `awaiting answers` (working while
  its task runs), `no open objection` (done) or `not asked yet`; `objections not
  projected` (neutral) when the detail lacks the host's fold, which is never
  re-derived. Facts keep the latest revision's goal, `done_when` and earlier
  claims; each ask reads `k of n answered` and lists participants (`counts` or
  `added — never holds`, `awaiting`, `not sent`) with their standing and
  objections (`(not adjudicated)`, `(never holds)`, withdrawn). Partial, missing
  or unrecorded evidence adds one notice, with locators and reasons in Record facts. Attached
  means prepared, not sent or read; legacy gaps never mean complete or empty.
- An earlier-schema plan wave or stored acceptance panel whose reviewers may
  still answer is work in progress only while its task runs (`in progress · k of
  n answered`, or `passed so far` once the quorum is met; awaited reviewers are
  awaiting, not unavailable); after the task it reads `no verdict · k of n
  answered` (neutral), or `passed · …`. A reviewer FAIL reads `rejected · k of n
  answered` in the error tone. A slot neither answered nor awaited (a settled
  failure, expired window, lost custody, refusal) adds `· m unavailable` and the
  warning tone; a settled wave without quorum reads its `no verdict` line in the
  neutral tone (a stored panel keeps the warning tone): `DEGRADED` is the host's
  placeholder and never paints. An expired window is unresolved; an unavailable
  plan reviewer quotes the engine's sentence, the code in detail and Logs.
- A plan wave ordered weaker than the owner's effort setting says so in one keyed
  line per seat (`Reviewers ordered weaker than your setting: s1 low (setting
  xhigh)`), never recolouring the verdict; a seat that did not answer a same-spec
  cycle adds `· did not answer; its earlier finding is still listed` (never sent:
  `· not sent; …`).
- A panel that settled after its task ended stays one attempt row of its group,
  labelled so; its host-composed note (which verdict, which revision, whether a
  reviewer's outcome is still unknown) is printed verbatim first.
- Harness marks are monochrome `currentColor` vectors with adjacent visible
  text, identity only, neutral across states, with a generic text-preserving
  fallback; direct API shows as `API`. Claude, Cursor and OpenCode paths come
  from Simple Icons, Codex/OpenAI from SVGL, Antigravity from Google's own one-colour mark
  (`antigravity.google/assets/image/brand/antigravity-icon__one-color.svg`); names and marks belong to their owners.

### Quiz card

The owner quiz card (`web/modules/chat_decision.js`, `.chat-quiz-*` in
`web/style.css`) is a chat-delivered decision surface. Optional clarification is
fire-and-continue: the task states its assumption. Required waiting keeps the
same card and says explicitly that the task awaits the owner, with Stop and
existing task deadlines still effective; an optional bound on that wait resumes
the task with a host notice and leaves the card open, the notice saying what the
card does (with a stated assumption the task proceeds under it; without one, no
answer is explicitly not consent). Silence is never an answer on either surface.
A card outlives its asking task: after the task finishes, the owner can still
answer, and the answer arrives as their own message in that chat. After
settlement, status and the owner's recorded answer keep both forms readable.
Anatomy, top to bottom:

1. **Head** — one 28px row in every room: neutral `Question` chip (`--type-meta`,
   neutral pair), the status beside it as a 7 px status mark + text, amber while
   Main's pill counts the question (the words say whether its task waits). The row never wraps (a narrow card's long status
   takes two lines in place). The voice line names who asks and a Main copy's
   Project; private Presence questions and reports add the linked place/thread
   source beside the name, outside authored text. The lifecycle family leads with the one
   word that answers "is there an unanswered question for me?":
   `Waiting for your answer` needs positive wait evidence (the task's live wait
   record, or the original required flag before any record exists); a resumed
   wait — owner input or other mail woke the task, or the bound closed — reads
   `Unanswered · task continued`; an open question without any wait evidence
   reads `Unanswered`; `Unanswered · task finished` keeps the neutral dot and
   answerability; `You answered` uses the recorded-answer word and mark
   roles: owner blue in dark, the existing meta/ok treatment in light; unknown delivery retains its owner-action mark;
   `Replaced by a newer question` and `Question closed` use the disabled dot; an unreadable source
   reads `Status unavailable`. A complete Main copy keeps its form disabled while unverified. While the asking task is a paused member of its work
   (the browser's work projection), a waiting question or a saved answer says it is read after Resume; a queued or
   held task keeps the plain words, and nothing resumes it for the owner. No answer-deadline countdown.
   Pressing immediately shows `Sending…` and the brand-marked choice, keeping the
   full form and focus, the head's mark neutral until the answer is confirmed; inert controls are faded in light (in
   dark they keep full ink beside `Sending…`) and submitted fields become
   read-only, also while a press after the owner looked away first reads its question (History edges); unsent, the words
   return editable with a note. Its live announcement adds no line. No success before canonical confirmation. `Not confirmed` means unknown,
   not failed: only then, under the answer, show Forget unconfirmed local answer
   (quiet, first), Check status and Retry same answer, which alone sends: it waits in view
   for a read of its question and room, however slow, then sends the identical bytes once if
   the question is still answerable; meanwhile Cancel retry stands in Check's place, and past 15 s
   Retry can start the read again. Cancel, Forget, switching away, a lost connection or another
   window's word on this answer visibly ends the wait: nothing is sent later. Forget cannot
   retract a server answer; answered-with-delivery-owed remains recorded.
   While the card takes an answer the head ends with one quiet × (`Close question
   without answering`): one tap closes it, no reason to type, and it waits while an
   answer is typed, so a mis-tap never discards the owner's words.
2. **Question** — the one primary thing, by position and ink: readable
   `--type-body` text in `--text-primary`, regular weight. Its emphasis is the
   asker's own (authored headings and `**…**` are semibold), so a question of
   several lines keeps a title instead of reading as one bold block. Its
   paragraphs, lists, checklists, tables and code keep the shared rich-content
   gutter, rhythm and bounded code scrolling. The card never infers a title from
   the first line or rewrites authored Markdown to fit, and the question has no
   quiz-specific length cap. The bubble ends on its time alone: the host's
   sentence (`host_facts`: asking task, run start, the owner's last message) is
   not drawn.
3. **Stake** — optional one-liner (`At stake: …`), `--type-meta`, `--text-meta`.
4. **Options** — zero to six real owner actions: elevated cards (the capsule surface
   on the rest shadow with the object radius; a choice, never a field), the label in
   `--text-primary` at 600; an optional per-option detail steps down to meta ink inside
   the card. After settlement unchosen options lie flat and remain
   readable. The chosen answer uses the chosen-answer roles: sapphire/white with its rest lift in dark, the existing
   green/meta flat treatment in light. Its accessible name identifies it; dark also shows `Your choice`, a tab on its top edge moving no line.
   Recommendation is separate from the owner's answer. Options are capped by the shared Python↔JS constant
   (`MAX_QUIZ_OPTIONS`); with none, the free answer is the whole answer.
5. **Free answer** — while the card is open, the always-visible `Your answer` field
   owns its hairline and focus idiom. The `Send my answer` crimson capsule is a
   separate row right below the field, aligned to its trailing edge, so a multiline
   answer keeps its full measure; it is enabled and standing only once something is
   typed. It is a message field: its words grow to one cap, then scroll; Enter sends and
   Shift+Enter breaks the line (§3 "Controls and editable choices"). No option
   ever has to be the least wrong one: the text rides with an option click as
   the owner's remark, or goes alone as the owner's own answer. It uses the
   card's own ink and surface tokens (never the legacy chat input), takes text
   of any length, as the chat composer does, and disappears the moment the card
   settles.
   Origin-local drafts and frozen attempts survive closure only in a persistent browser
   profile (Appearance above). Restore reads, never resends; storage failure warns, and
   the words stay with the window past their card.
   Emptying the field releases its draft and a refusal note about it, never a sent
   or unconfirmed answer; nothing else clears drafts. Canonical
   settlement clears the copy; winning bytes appear literally as `Owner's answer: …`
   under the options, beside the highlighted choice or as the whole answer if none,
   retaining line breaks (`--type-body`/`--text-primary`). Recorded file outcomes of an
   ordinary answer stand in a separate host-facts block (`--type-meta`/`--text-meta`,
   never under `Owner's answer:` and never a link), one line per file: `📎` and the
   name, or the name and why it never arrived, whether beside words or alone as a
   file-only answer.
6. **Assumption or waiting** — the signature line (`Continuing meanwhile: …`
   for optional clarification, an explicit waiting statement for required input),
   `--type-meta`, `--text-meta`, parted by space. While the card is
   open it names the default path. The optional assumption remains after settlement
   as the record of work continued meanwhile. Required waiting copy disappears
   when the card settles.

Inside a bubble the card adds no box: the bubble is its object. Its × has no body
until hover. The card uses tokens for every
type size and colour, including pill radius and option gap. Focus follows §3 Focus. Component min/max widths keep local literals, as elsewhere in chat.

**Secret request.** A question asked with `showSecretHitl(pluginName, fields)` is the same card with the
same head, status and waiting line; its question is the host's sentence (`Secret needed for <plugin>: <fields>.`).
It has no options, no free answer and no ×: a field list (each id in `--text-primary` at 600, then `Saved in
Settings as <KEY>` in meta ink) and two actions, `Enter secret…` (primary) and `Cancel request`. The form is the
shared modal: title `<plugin>: secret needed`, the sentence `The value is saved to Settings. It is not sent in this
conversation.`, then per field Settings' own secret row (masked `.ui-control.secret-input` labelled by its id,
`Show`/`Hide` of the typed draft only, never a saved value) with `Saved in Settings as <KEY> · not set` or `· a
value is set (hidden)` (`· could not be read` after a failed read), then `Skills that request this setting:`, each
with its On/Off state, what it asks for and, apart, what its grant allows it to read (never inferred readiness), and
`Close` / `Save`. A set key makes the action `Replace` with one warning sentence: other skills' permissions stay the
same, and those already allowed to read it (named) may get the new value. When the status names the asking skill, its
known installation, and keys its grant neither covers nor already awaits, a neutral capsule `Save and allow <skill>`
stands before `Save` (`Save, allow and turn on <skill>` while nothing was chosen for its switch, `Replace …` for a set
key; a long name ellipsizes). `Save` keeps primary and Enter. The note names skill, keys, installation and file
fingerprint. Unadmitted bytes await passing review or explicit acceptance; the press never approves files.
Other grants and Off stand. Extensions › Skills shows an enabled skill's unset (or unreadable) declared secret as one
neutral tray with `Open Accounts and keys`; an unset one puts it first, marked Needs you. The form reads status when it opens and saves with the state it showed: a key set or cleared since is
refused, the form re-renders as Replace or Save and keeps the draft and focus. Close, Escape and a click outside hide
the form, but wait for a save in flight, whose reply settles it (both Close buttons and `Enter secret…` are
disabled while a save or cancel is in flight, for at most 15 s as on a quiz card: a save with no reply or no readable body by then is shown as unconfirmed (Save blocked, `Check status` offered, Close available, nothing resent), a stalled cancel frees the card's actions and a stalled status read offers `Check status`; the call itself is never abandoned, and its late reply still settles the request but never rewrites a form it was not made for); only the card's `Cancel request` cancels. A finished task's card keeps both actions and says that saving
stores the key and resumes nothing. Saving shows `Saving…` with read-only fields; while a save is in flight or of
unknown outcome the head's mark is neutral, as for any answer in flight. A refusal that saved nothing is one
`.ui-status` sentence of fixed copy under the fields (never the reply's own text) and keeps the entries; an unknown
outcome (no reply, an unconfirmed attempt, a value written but not verified or recorded) disables Save and offers
`Check status`, which never says nothing was saved: an unconfirmed earlier attempt allows saving again as a new
request, no recorded save allows resending the same request (it cannot save twice), a recorded result settles the
card. The form belongs to the request: a re-rendered card keeps it, another
window's save or cancel closes it with a toast, and moves focus to the question only if the form held it. Success
closes the form; the settled card separates the saved fields from grant and switch results. The reader lines are
historical snapshots, not current grants or readiness. Allow may be working, waiting on the displayed files, granted,
refused or unknown; an older frame cannot restore waiting or replace the result's readers. Refusal and unknown take
the warn tone.
Values live only in the form's controls, never a draft, storage, toast or card; every close empties them.
A chat transport shows such a request as the host's note on where to enter it, without buttons or a reply prompt.

**Project question mirror.** A Project question's Main copy is its own `buildQuizCard` card, whole as anatomized above, in an assistant bubble at its ask time in the feed, not a section of its own; the Project reference in its voice line opens the exact original, and answers, materials and recovery controls work in Main. It uses the shared ring and `--project` tints; names ellipsize (full titles); the head stays the room's row. History, live pointers and the census share one task/quiz card and lifecycle wording; the canonical current questions only confirm or settle copies the feed holds, never mount them, and an incomplete read withholds only what its typed gaps name. Optional, resumed and terminal-author questions stay answerable until answered or closed; no display/history cap drops them. Replaced questions stay read-only. The owner closes from the card, a model its own or a host-proven continued task line's question, or a finished task's, always with its own reason. Closure records a reason, never an answer/approval. A late answer left delivery-unknown by a restart offers Remove from pending (no resend, never marked delivered). Publication destination stays fixed across Project conversion; current room membership controls display. Explicit materials use registered task artifacts and the existing reader.

A task that cannot continue without the owner is one System message in the feed, stamped when first seen: the task, one sentence (none where its own control already says it: a plain resume pause beside Resume), its own controls (revision-bound model access, Resume/Stop, children's included; activity counts each work once, its subagents within it). Sign-in, unobservable automatic access, disabled automatic continuation, budget pauses and Resume-only holds qualify; viable automatic account/quota recovery, queues, self-waking sleep, background scope verification and own Pause stay quiet. Deduplicate the same quiz/wait identity, not all waits on a task; once a complete census drops the row, its controls go inert and it leaves unseen at rest. Missing action evidence stays unavailable (a row no census names now keeps its message, its controls and Project reference withdrawn); visibility never authorizes login, budget changes or automatic Resume.

Work a Panic stopped comes back only by choice: one System message, `Stopped by Panic`, names every room's such work from the host's census of saved work, each with a check box, none chosen, and the `Stop…` its card had. `Choose all N` counts the rows a read offers now; it and `nothing waits` stand only on today's census saying its list is whole. The host's own word that it is not stands until a read says it is, after the last answer and through a missing read; with no row read Main holds no message: a host still starting is said by its bar's `Starting…`, a saved queue not in the host's custody is quiet (and withdraws a toast standing), and a ready host's failed census read is one toast per episode, claiming no Panic, stop or work, its Retry a read that says so again when the list still is not whole; a host that gives no reason, or one the page does not know, is judged by its word alone. It stands until a whole read or a quiet reason withdraws it, and Main left and returned to, or the tab reloaded, shows it again only on a ready host's fresh word. One the person closed stays closed for that run of the host, whole reads and quiet reasons included; the host's next run tells it again. A host silent on it is taken as neither. `Resume N selected` sends each chosen work's own Resume once, in census order, with the stop it was chosen under; each row says that stop's answer (accepted in its door's words, which is not running; refused in the host's; changed since chosen; no answer, never retried), an answer about a stop since changed reads as the earlier one's, and what was not chosen stays stopped. A work's Stop stands while its card grants it, whatever its Resume answered, and waits only for its own answer. Opening, reconnecting and repainting send nothing; the pill counts the message as one action and lands on its first box. It replaces only an owner-action card offering just that Resume; a card for anything else (a spending limit, a restart, model access) and a work the list cannot name keep their own.

One amber pill among the composer's pills (their row, height and type, at its end; `--status-warn-*`) counts the unanswered questions and owner actions — `1 question`, `3 questions`, `1 action`, `4 waiting` — and shows only while one of them is off screen; a narrow row keeps the glyph and number. The sidebar feed holds the row of a listed Project whose room is the owner's turn for as long as Main's pill keeps its question (the same reads keep and drop both). A press goes straight to a single one; several open as a list, a sheet like Model's: a row for each, oldest first under its day (a question's first line; a work and what it needs), leads to its card. The card head lands under the chat header and the question text takes focus, never the answer field, so no touch keyboard opens; an action's landing focuses its explicit Resume while a press of it would act, and never presses it. A question outside the loaded history mounts at its own date under the existing history note; there is no history seek.

A confirmed answer/closure locks the card at once: the field, its notes and a stale waiting line leave their box to the record, so the press moves no line. At a rest the box opens where that moves no line read; shown, a box the record fits closes to it on the sheet curve first (at once under reduced motion), and a longer record scrolls in it. Main's copy shows its first result five seconds or more, then leaves unseen at rest; the Project card stays. Pending canonical delivery keeps the read-only form and a compact pending fact. Focus remains until the copy leaves, then goes to the next Main question or keyboard owner's composer without summoning a touch keyboard. History, reconnect and stale snapshots cannot resurrect settled forms; a settled pointer never mounts unless its delivery is owed. A question closed before first exposure publishes only its closed state; an old answer without delivery debt creates no new owner turn.

Unavailable canonical refresh retains text, references and drafts but disables affected controls. Missing, failed or wrong-Project reads say `Status unavailable`; absent form text says `Open the original question for its text.` The chip opens the original; owned refresh retries.

**One message in two rooms.** Main is the owner's own conversation. Routine progress stays on the card and focus line, even in Main. A Project room holds its work's whole conversation. What its work says in Main, or answers in the room a note came from, also stands there at its time: the same words, address, Reply and Copy, never a copy or a link, and one notification (owner 28.10, A). Presence's private contact stands there too, never in its place; work a place started answers in its Project too, with its Done row, while the place hears only its own reply (owner 31.10). Host refusals and move receipts stay where issued.

**A work's earlier message in Main.** Once the same work (with the Continues the page knows) has said something newer
below it and the owner has written in Main since, a message stands as one line in its place: its time, the Project's dot
and name (else the place's, else Ouroboros), its first words, a caret; two rows in a narrow column, lines close together,
no plate. It is the same row, with its address and menus. A press opens it there with its own controls; its caret, Escape
or a press outside folds it as it folds a group of notes, and only one stands open. A quote, a row link, search, an unread
opening and a return to the reading place open it before landing. History brings it as a line; what grows old while the
owner is there waits until none of it shows and the feed rests, and while they hold or answer it. A work's newest word,
endings, questions, files, pictures and Ouroboros's own messages stay whole, and so does everything below the owner's last
message (a program's letter is not theirs) and in every other room. A line earns no read (`web/modules/earlier_words.js`).

**Work portal.** Work keeps its Main card at the request’s place after a Project move
(Turn into project, the mind's move, a binding); start/transfer rows name the destination, no second entry. Its portal: status chip and quiet fact, title,
latest line (two lines, cut on a word), the meta line (tool calls · money ·
updated), one action row: the Project reference, then `[Resume] [Stop…]`
with one primary (owner 26.10, B); Reply is the row menu’s. Timeline, Reviews and children live
in the room; the portal summary has no disclosure. Its line, tool calls and `in background`
come from the work census. The last reported count stays through a retry until replaced.
At the end, show the closing sentence unless it repeats the title; a held cause
wins, else nothing. The chip reads typed final outcome
or durable detail. An undurable Main receipt keeps
a dashed border and plain warning; its binding holds. The owner's routing line under his message hides while its portal is in the
feed; later words passed to the work keep theirs. After Continue, one card keeps the work's first name
(its subject, if unnamed). In the Project the card stands at the current attempt's known start without moving other messages,
and its episode line shows that start even before it speaks. If only a retry's ending is known, older rows cannot move
its card back or turn that ending into a start.
In Main it stays at its original place by the request.
Each episode keeps its name, time, outcome and sentence; only the current one owns chip and controls.
Expanded ordinary cards disclose earlier Files, timeline, Reviews, children
in collapsible original-content sections, never duplicate cards.

**Project completion mirror.** Eligible managed/transferred model-authored finals reach Main as host-stamped Markdown in Ouroboros's voice; ordinary Project-native replies stay local. Long answers keep a seven-line footprint whose last two lines fade on the shared edge (a clipped fold), the same in every state (folded, while the width moves, with a limitation under it), so no line is cut through its letters; Project, time and actions stay put. Short answers have no fade. Complete text stays selectable; folded text has no keyboard stops. Its Project reference lands on that answer's own row there, found by its delivery identity (`project_row_address`; an older copy, by the whole answer it kept), never by nearness or words; unknown, it lands on the work the answer ended and says so once, above that room's composer. An ending without an authored answer lands on its work, or says there once that the work could not be shown. The Project holds the complete answer and delivered documents; Main has no expansion or Files inventory. A nonclean final has one compact, wrapping limitation from the recorded outcome/review; a clean final has no status caption. Copy and Reply quote the answer alone. Ordinary document readers, quiz materials and task-card Files stay on their existing surfaces; retained availability is not delivery or owner receipt. Full reviews, logs and progress stay in their sources. Durable rows/wire frames keep System metadata and text; Reply uses the persisted visible answer without changing its address. Telegram status replies reference the work instead. Endings without an authored answer keep System voice: Main shows the work's name, its true outcome and cause on one line, accessible recorded details and any labelled preserved output. The Project is named once by its reference; at that line's end (in a narrow column on a line of its own; the row's height never changes with it) stands `Continue` while the server offers it, one request for the row and its card, and once the work went on `Continued` with the continuation's present state, from facts the page already holds. The attempt's outcome, time and cause stay, and `Continued` alone claims no start. Copy, canonical history and Telegram retain full context. Older rows without these typed facts keep their stored text. A quiet scheduled run (it finished without a message) keeps its internal result and its ordinary card in its own room (`Done · no message` after a clean outcome, `Done` if it answered someone in another place; it leaves none in Main: "Conversation activity block"; its own outcome word otherwise), titled by its schedule's name with its cause, else the run's own sentence, as the line under it; it creates no Main completion summary and sends no finish notification, while a host notice it carries stays visible. One logical identity joins retries/history and keeps one-ending-one-notification; external transport stays at-least-once.

History with no current execution or known outcome keeps its expandable content under `Outcome unavailable`, without a task chip, typing or Stop. Before complete live-source reconciliation, it is `Activity unconfirmed`. Positive current activity restores only its proven controls. A delivery warning may coexist with a preserved result-review PASS. Root and API-child Details label an observed solve `Last solve response`, naming `initial request` only when that call's route changed; a session child attributes solve metadata to its coordinator (`Coordinator`, `Last coordinator solve response`, or `Coordinator model execution` when unobserved), never the delegated run. `Model handover` shows which routes were involved, whether a successor reply was recorded, and what the successor did: an accepted answer choice or a successful tool call other than schema discovery. An incomplete handover establishes no act. After one reminder, the successor can explicitly select the complete answer or its offered hash. An accepted choice clears the handover warning alone; other failures stay visible. Restoring the same task ID can recover a proved choice; a new task ID must select for itself. Files, Continue and `Model handover` follow one settled stored detail: the census read serves the card, a reveal joins it, an incomplete read is topped up once, and a failed review read keeps its ordinary Retry. An exact row jump opens what it lands in; folded children stay unread, retranslation is local.

History placement is separate from the task's outcome: ordinary
`Saving task history` and `Task history saved` appear only in task details and
Logs, and a storage failure adds `History storage problem` to the existing
collapsed-card metadata without changing Done/Failed/Stopped or creating a
chat message (successful retention clears it). Details and Logs name the
recorded failure reasons, repeated ones grouped with their counts; Logs Raw
keeps the complete source/failure facts, and a missing recorded reason is stated
explicitly. Existing task-detail hydration and replay refresh this projection.

### Living cards

A living card is an object Ouroboros made inside its own message (`show_card`), never a host decision: no status
chip, no amber, no answer field. The bubble is the object, so the card adds no box of its own: its title
(`--type-section`, 600) leads, then its body — components drawn as on the Widgets board, a skill's widget, or
an app in a tray — and a foot that says `Ouroboros made this` in meta ink with the card's capsules on the right:
`Keep on Widgets` for a component card (then `Kept on Widgets` with `Undo`, or `Remove` when kept before; on the
Widgets page the kept card says `kept from the chat` and its menu carries `Remove`) and `Make it a skill` for an
app, which only puts a request in the draft. Until the body arrives, the card shows its plain words (the text
Telegram gets) with its loading, retry, unavailable or skill-off line. After a failed read the card stands as it was,
shows the error with `Retry` under its components or its plain words, or, on a `404`, its plain words with the
unavailable line and no `Retry`; CLIENT_CONTRACT §5 ("Drawing a card") says when each applies. A press on a card's
control is the owner's: it says `Sending…`, then `Sent ✓` (`Saved · the task reads it when it continues` until a
paused task reads it) or the honest failure, and a control meant once locks after it counted. An app's frame reads the
theme roles of the material it lies on (inside the dark Ouroboros voice, that voice's inks and surfaces), at mount and
every theme change. A frame in a message (an app, a skill's widget) is from 120 px to 70 % of the window tall, with
`Expand` / `Collapse` beyond (a widget the host draws fades where the cap cuts it); at most three run at once, started
near the view, and a far one rests as its words with `Open`. A running frame has `Close`, which rests it the same way
on this device until the owner opens it again; a frame
held after a start the page did not outlive rests the same way with its one line (Skills in the page). An app's
script error, unhandled rejection or policy refusal shows on the status line (`App error: …`). What an app hands
back lands as one line in the owner's draft: nothing in a card ever sends. Copy takes the plain words, Reply
and the row menu work as on any message, and a card that grows while the room follows its newest message keeps it
in view.

### Chat attachments

The owner's photos and files are part of the owner's message, shown the way
Ouroboros's own deliveries are: one message, one bubble, never one bubble per
file (owner choice 1C/2A/3A/4A/5A/6A with mobile first-class).

- **Order:** attachments sit above the caption inside the owner's bubble; a
  message with no words shows its attachments alone, never an empty text row.
- **Photos are whole on both sides.** One photo keeps its own ratio up to
  `--chat-photo-max-height`, never enlarged; a tiny, very narrow or very short
  one sits inside a `--chat-photo-min-box` box so its `•••` is never clipped
  (either side); several share the existing two-column grid with
  letterboxed (`contain`) tiles, one column in a narrow chat column. Ouroboros's
  own photo tiles letterbox the same way.
- **Video and audio** play in the existing inline players; every other file is
  the existing file card (no PDF viewer). A preview the engine cannot show (HEIC
  in Chromium, an unsupported codec) becomes an ordinary card with Open/Download
  and "Preview unavailable". The inert card shows why a file was not received
  and its size if known. A deleted file or a failed size/mtime check shows
  "Unavailable"; a same-size replacement with restored mtime is not detected.
- **Actions never depend on hover:** the photo `•••` and file cards are always
  visible and finger-sized under a coarse pointer; a long name wraps to two lines
  and the card's dialog shows it whole. Open/Save succeed only when the desktop
  bridge says so; a copied link is a fallback, never reported as opened.
  The photo's Copy to clipboard puts the image itself there, never an address,
  or says it could not (Open in new tab and Download stay).
- **Handing a file to a task adds nothing on success:** it arrives in the task's
  own message. A file the host could not attach is named in one wrapping line
  right under the owner's words ("Not attached to the task: …", from the routing
  receipt); a file an answer's model did not get whole is named the same way
  under the answer's words, one line per file from the accepted sends and tool
  receipts: partly read or seen (pages, frames, sound, span or share; what reached
  a model for this answer precedes a whole only an earlier request had), seen
  only by another model or in an earlier request, only its path, not shown, or
  not confirmed. A long list names its first pages or moments and counts the
  rest, apart from frames whose time is unknown. Keep the reason when known and
  the next step visible; files that share a step say it once.
  A quiet **Files received in full** disclosure names the file and receiving
  model. Live and replay use the same receipt; Telegram and the terminal say it
  in text. A new turn whose every file was refused is the
  System mark "Not started: the attachments could not be staged (N files)",
  except a late answer to a question card, which starts and says why; one that
  starts with only some says so in its own words.
- **The same view everywhere:** the sender's bubble, another tab and the replay
  after reload or restart render the one server view of each attachment. The
  stored text still names the files for the model; only the exact tail the web
  composer generated, on its own row (or text the row marks as host-written,
  `text_placeholder`, such as "(image attached)", a mark the echo carries too),
  is hidden from the caption: the owner's words, even those same ones, and a
  Telegram or skill caption are never rewritten. Every attachment renders,
  however many; only the text tail is bounded. A Project's start message copied
  from Main shows the attachments its row recorded when that row is outside the
  window. History without recorded attachments stays as it was; nothing is
  guessed from a file name.
- **Composer:** each staged image shows a small thumbnail beside its name; the
  field stays focusable (read-only, not disabled) while files upload, so a phone
  keeps its keyboard. `/restart` typed with staged files stays the Restart
  command (the files ride its row); any other words are a message. A sent
  message (words or files, never a bare host command) is not yet saved:
  if the socket closes, or the host refuses the frame, before its "Input saved"
  echo, the bubble says "Not confirmed as saved" with "Send again", which
  resends the same frame and id (the host rejoins it if it was saved after all,
  never a second message), and "Discard", which forgets this tab's copy (never
  an upload); a selected reply, which left the composer when sent, adds "Send as
  new" (below). Nothing resends by itself. In dark, queued bubbles retain opaque readable ink; the queued
  words carry the state. Light retains its existing opacity. The frame is kept, with no count bound,
  until that id's saved echo or history row settles it (a row the running host
  has not yet dispatched keeps it until the host says which): a bubble the feed
  released or rebuilt keeps its frame, and a Project room holding one is hidden,
  not destroyed. The tab's sessionStorage keeps its words, id, routing and
  upload references (never file bytes) across a reload (the asset reload a
  reconnect forces included) and a room's teardown; after a reload the first
  history read settles it or shows the same doubt. A read that fails shows it
  only while the core says, on the connection serving this page's data profile,
  that the room is still one of its ordinary rooms; Send again sends once, only on
  the core's fresh word. When the word lapses or the room is left, the copy
  leaves the feed, kept, until a fresh one. A browser that refuses to
  keep it says so, and Send again then lasts until a reload; a kept copy it
  cannot read back is said too, never silently dropped. A saved row the host
  knows never reached the agent (its write failed before dispatch, in the
  running host) says "Saved, not delivered." and keeps Send again: the host
  hands that row over once. A kept message whose saved row a host process before
  a restart took says "Saved; delivery not confirmed." with Send as new, which
  only puts the words back in the composer, after words already typed, as a
  new message: nothing is replayed. While Send is busy or the composer holds
  a staged reply or file it asks to finish or clear that draft first; a
  selected reply returns with its quote, and only into an empty composer.
  Rows nobody kept stay plain history ("Input saved"). That plain
  saved fact is one quiet tick before the message's time, its words its
  accessible text and a pointer's title: saved, never read or started, so no
  second tick, and a row the host never said is saved shows none; a doubt, an
  action or a destination stays words (audit №6, owner 2026-10-28T22:09Z).

### Replies

Reply quotes a row for Ouroboros to interpret. In the owner’s bundled Telegram chat, a confirmed Project Reply
opens a turn there; other ordinary Replies stay in the physical conversation (`skills/telegram/SKILL.md`). The bridge
owns that turn; the browser Reply below never opens one.
A browser Reply to a row the host links to a work goes to that work’s root, which alone answers: one Reply, one
answerer, no picker. The host decides the link from the row: its card (a child’s card goes to its root), its System
rows and child lines, its summary and relay notes, an ordinary line of any work but an undetached direct turn in Main,
the message that said it was started or told (queued counts), and his earlier Reply to a work. A private contact, a place row and
a host refusal are never linked. An ordinary quote keeps its routing and appearances; a linked row that lost its
addressee is answered by its source room. The quote stays the exact row he pressed, with its own author; a row inside
a card has its own Reply, and Resume, Pause and Stop… stay the card’s own.
The host hands over his words without a new turn: at the work's next step (a long step delays it), at a queued work's
first drain, or by waking an unheld sleeper. Its helpers hear a message to their work and wake; sessions take it live
where supported, else on continuation. Other roots do not wake or answer. A delivered Reply visible in their open
Project reaches their helpers and sessions as room context, even during the root's unheld cold sleep.
If the last drain closed, the work ended, is held or cannot answer, the source room answers from saved facts. In a
Project its observers' trees hear the saved Reply as room context too. Main and uncertain writes get no tree carriage
for observers. Reply lifts no hold: a paused addressee finds the words later; one that reads but cannot answer shares
its quiet copy with helpers only. An unconfirmed write is marked; only that work may still answer. A late quiz answer
is separate. The answer stays beneath the Reply where written; the Reply also appears in the work's room
by the room rule. Each is one row and neither folds away.
Saved bubbles offer Reply beside Copy and in the row menu; work cards and their lines use the menu.
When a shown row is saved, its open menu enables Reply in place and leaves focus on the current command.
Each saved photo or file in a group has its own Reply; the group frame quotes nothing.
An older question card opens its menu at once; its Reply and message actions arrive with the address and any missing text.
They read the question alone. Only the card's field and buttons submit a decision.
Select words in one message for **Reply to quote** beside them or
in the native Mac menu alongside Copy and Look Up. On touch, **Select text** opens native handles.
Selection alone leaves the draft intact. Reply stages a row or passage in the composer; × or Esc cancels and keeps typed words. Send fixes
the words, reply and files before waiting. A send refused before the socket or its queue took it keeps the draft; once taken, it frees the
field for the next message, a passage like any other, and a later draft stays. Its bubble keeps the unconfirmed row: Send again reuses
the message ID, and a passage's Send as new puts its words and quote back into an empty composer.

Bubbles, strips and relays share quote glass with a 2 px bar and the quoted author’s tint over the
bubble’s graphite in dark mode. Ouroboros quoting Ouroboros uses its capsule step and readable
author ink. Whole-row replies show the host preview. Passages label the sender’s selection and name
the source author, including for screen readers. Show all expands the text. Photos lead with a thumbnail. Pressing a quote loads the exact row’s
bounded page here if present, otherwise in its home. Timelines open and scroll to the focused row
below the header. A passage also highlights its saved range; if it changed, a notice explains why
only the row is marked. Cards, portals and retained copies cannot substitute for a row. A work-card quote
lands on that work’s shown card in this room, including its portal in Main. A failed jump keeps
the view and newest-following intent; its toast offers Try again only for retryable failures.
New gestures or navigation cancel the read. Only the quoted stream loads: its sibling stays
unloaded down that chain until `Scroll to latest message`. Reading an old source reads no newer
messages. Ouroboros quotes its addressee unless directly above, ignoring its own card.
The answer to a new work replies to the selected row. A saved question answer lands on its recorded
choice when present, otherwise on the answer line. An owner answer shown as its own bubble with no
Reply of its own (a late answer delivered once the asking work ended, or a Project’s bound opening
from a saved question answer) shows its question’s first line above it by its recorded link, never a
guess. Built on display without rewriting history, it appears on older saved answers too whenever the
question is available; otherwise no quote appears and the answer stays readable. It is no explicit
Reply. Pressing it opens the original question card in its recorded state, and from another room Back
returns to the answer. Unlike Ouroboros’s quote of its addressee it stays when the question’s card
stands directly above: that card may be only a Project question’s Main copy, and the press opens the
original, which changes the visible page and where the question stands. Only this quote names the
question’s other room in its head, with ↗.

A relay is a note one work leaves another (`tell_task`), drawn so a reader sees at once
that it is not a reply and which room wrote to which (`chat_relay_deck.js`):
a card of Ouroboros's voice one quiet step back from a reply, on its own token in both
themes (dark: the cherry mixed 74 % toward the room; light: the work card's rose as a
value, never that card's token), narrower than a reply (680 px, 72 % of a wide column,
full width in a narrow panel and on a phone), the object radius, the rest shadow. Its head
is an address: the sender (a Project's reference built by `project_reference.js`; `Main`
from a work's room; `Another Main work` when a Main work writes where the reader is also
in Main; a place's own room name, then who opened the turn that work comes from: `· you` by
the host's word alone, a name somebody chose in quotes, on a closed stack only where every
note shares it; `Another work` for a note saved before rooms were recorded), a decorative arrow,
the receiver (`this work` in a work's room; in Main the work's display name, its
suggested name else its title, as the host stamped it when the note was written, so a
renamed work keeps the old name on old notes; `this work` for rows before the stamp or a
work without a readable name; on a closed stack `N works` when its notes address several
and the one name only when every note names it), and the time at the right edge. The
teller's line for the owner (`summary`; without it the note's first words in meta ink)
ends with one `more` control, which opens
the note as written in a tray, its Reply and Copy, and every quoted owner message whole;
`less` folds them. Consecutive notes, from any sender and with or without his words, lie
as one stack the way grouped notifications do: the newest card in front, up to two older
cards peeking BELOW it as ledges inside the card's own box (12 px narrower per side, 8 px
lower and fainter per level), ordinary air above and below and nothing drawn above the
front card; other visible row kinds end a run, hidden rows and typing stay transparent.
The closed front card speaks for the stack: the time range (a shared day said once), `and
N more rooms` when several rooms wrote, and the capsule `N notes` with the time as one
right-hand unit that wraps whole. Pressing the capsule or the face fans the stack
downward into a column in time order; in a Project, `Show less` on the first card folds it. In Main the
column has one quiet head (`N notes`, the time range and shared caret): the head or an unclaimed
Escape folds it. A plain press outside folds it after the target acts (one gesture with a group it opens), holding its navigation's landing or the row pressed; one that leaves Main folds it where it lies, as Escape
does for a group the keyboard left out of sight. A quote's or a row
link's jump folds nothing until the next plain press: its row lands in sight, in a group or past one. A drawn open
disclosure (details, reviews, a full note), a field in use inside the group or a selection keeps it open; while a
menu, a dialog or an open capsule is drawn, and on open search, a staged reply's strip or a layer's scrim, a press
folds nothing (elsewhere in the composer it folds as outside).
His words are the blue quote component, two lines until the note is opened; a folded
stack whose tucked cards carry them adds the blue mark `Your words in N earlier notes`
under the excerpt (singular for one; N counts cards, not quotations), so his words stay
prominent while tucked (16 Oct rule). A relayed form separates the owner's act, independently entered words, and the host's account; exact submitted values are available under Submitted fields and never count as quoted words by themselves. A jump to a tucked row opens its stack before landing on it. Motion: the stack's height lands at once inside
the reading write; fanning out, the front card glides from where the stack lay (never
from below its place), the older cards emerging from there, all on
`--ease-sheet` and nothing overshooting (owner, 25 Oct); in a Project folding moves no card, only the
ledges settle under the front card, while in Main every row in sight glides on one clock from where it is drawn
(reversals and pictures on their way included, held while pressed): tucking cards slide under the front card as pictures riding the feed's scroll, fading on arrival, and the closed
card's picture rides under the opening one, so no gap opens between rows; a new note slides 24 px in from the side its room
lies on (Main from the left, a Project arriving in Main from the right); reduced motion
fades and lets nothing travel. The capsules are real buttons with the touch hit area, the
face is not a second tab stop, focus follows the stack's one control only when it had it,
the ledges are hidden from assistive technology, and a column fanned at the bottom of a
room that does not fit scrolls its first card under the header, folding returning to the
front card (a follower of the newest message keeps following it). Owner's choice, 25 Oct 2026: «Стопка как принято», not the 24 Oct upward edges.
Telegram receives only a relay that passes his words, as plain text. Main keeps
its one receipt line. A letter to the owner's other Ouroboros stays in its work's room with one state line and unstacked
notes. The row menu (right-click, Shift+F10, ContextMenu on the focused
row, long press on touch) offers Reply, Copy, Open project and a work card's
Turn into project, Resume, Pause and Stop… exactly when the card does (Turn into project
is gated by the server's `convertible_to_project` rule on unbound convertible Main roots). Esc/outside press closes it
and returns focus. Links, selected words and fields keep their native content menu;
the desktop shell removes only commands that cannot work there (navigation away, stalls or no-ops).
On touch the row sinks a little while held and lifts over the dimmed feed while its
menu is open; a line with its own Reply inside a card takes the quiet tone instead, since the card clips a lift.
A line waiting for its save owns its menu. A line with neither a saved address nor a pending save opens its nearest card's
controls without Reply and does not swipe.

The row menu offers a whole Reply on each open part of a letter, older letters too: the outgoing
letter, the other Ouroboros's question, this side's answer to it, and the reply it gave, empty included. An open part
waiting to be saved enables Reply when its row receipt arrives. Long words open for Reply after **Read letter** or
**Read full reply** succeeds; held words need a release. The composer says **Reply here** for local delivery and
**Quoting** before the writer's name. Sending to the other installation takes an explicit ask. The quote shows
the selected part's author (this Ouroboros, or the other by its place name) and words; pressing it lands on that row and
part, even with several questions on one letter. Copy remains; passage quotes and extension message actions stay off.

Reading, setup and dialogs support familiar host actions to copy links and selected text and edit fields
(owner, 2 Nov 2026); a disabled native menu is insufficient. Text buttons share one clipboard path,
image copy writes the image; both report refusals and outcomes. Text fallback preserves focus and selection.

On phones a replyable row swiped left follows the finger, fills a right-edge mark toward 56 px and, released
past it, replies as Reply does, settling back either way with a rubber band past the point
(`chat_row_swipe.js`). Rightward gestures are the drawer's; fields, sliders, selections, horizontal scrollers
and open menus keep theirs.
One registry supplies saved-reply actions: named icons between Reply and corner Copy; words after the row's
own menu doors; active ones name their state in crimson (Stop while reading aloud); work cards offer none.
Share previews one answer (mirrored Project answers too) or living card, never its question or metadata.
Text keeps URLs and code; pick parts or exact words in its preview. PNG Card refuses unsupported or oversized
content without cropping or shrinking. File is the whole source as an offline page: tabs as sections, empty
inert controls, an app stateless in its sandbox behind its words until it runs. Live skill widgets offer Text.
The preview is the file. Only actual Copy/Download/Share show: Telegram's Text picker, else a supported system
sheet; no Download in Telegram. Nothing leaves before a press; cancel is quiet, other outcomes explicit.
Room closure, Escape, Back and Panic close the sheet (`message_share.js`).

### Search in a chat

Cmd+F on a Mac (Ctrl+F stays the field's), Ctrl+F elsewhere, searches the saved messages of the room in front: Main, or
the Project over it; elsewhere, and in a dialog or menu, the key stays the page's. A finger opens it from "+" → Search
this chat, or from `Search this chat` in the room's list, whose status then takes the focus back. One sheet floats under the room's bar at the column's trailing edge (the bar's
width on a phone), in the menus' material: the field with its count, ↑ newer, ↓ older and ×, then the matches newest
first, each its author, time and a
snippet with the words in the crimson word. Its corner is the composer field's sheet radius: half its height around the
field alone, a capsule; matches or a note (searching, a failure, how far it read) make a card with the same corner,
never an oval. Words match as shown: through bold and links, never a link's hidden address or a diagram's or chart's
contents; code literal; a formula by its characters; a file by its name and caption, a photo or video by its caption;
a settled question's recorded answer files by their shown names and host failure wording;
System words in the chosen language; any case, accents kept, white space as one space; never attachments, file contents,
narration or other rooms (Main's copy of a Project's question is the Project's). Enter or ↓ lands on the next match,
older, Shift+Enter or ↑ the previous, a press its match: the exact row through a quote's landing, its first matched
words between the sheet and the composer, each room marking only its own, the keyboard staying in the field. Hidden
words are explained; a folded answer points to its Project. A phone folds the list over the landed row until the field
is touched. The host reads the room in bounded pages: a search with no match yet reads on to its first match or the
room's beginning; `N found` only for the whole room, `N+` while older messages remain (`Search older messages`);
unreadable or still importing history is said, never "no match". Esc or × closes it and returns the focus, the draft
untouched; a room leaving the screen closes its search. When a new dictionary can change the words shown, keep the
query and focus, clear stale matches and counts, and offer to search again.

### Skills in the page

A skill adds controls only where the host opens a place (the composer's "+"
menu and capsule row, a saved reply's actions), and the host draws them: the
skill's label verbatim, one glyph from the host set, the host's capsule or
icon control, never the skill's markup. Connector icons may supply reviewed SVG geometry, painted by the host in monochrome currentColor with a fallback glyph and an adjacent visible label. In "+", after Attach file, each skill
has a section under its name with its items in the owner's order; the host's
own items close the menu under Add to composer: Add dictation… while no
engine can dictate here, and Make a button…, which starts a request in
the draft for the owner to finish and send. A chip is one of the row's
capsules: the skill's name, then the value its source answers in the meta ink
(24 characters; the rest and its description on the chip's title), with a dot
when the value has a status tone. It is read on its own refresh (15 seconds at
least) only while a room shows it on a visible page; a source that fails says
"—" with the reason and is asked again later, less often. "+N", the narrowest
capsule, lists what folds; with no room even for it (a phone's row, which Ouroboros's picture
leads), each chip is listed in "+" under its skill's name. A skill's trusted page module works
only through its small context (its provider, a notice, words into the draft,
its own stylesheet) and never draws into the composer or the feed. Before first paint a reload requests
the previous page's active sheets. Shipped colours may show first after recovery, in a new window, while skills
load, if storage is full, the browser cannot wait or a sheet takes over a second. A module that fails is off for
this page and the rest of the page keeps working. One ordinary notice names it
once and leaves by itself; the module stands as a case: a row on the card that
starts Extensions › Skills and an entry on Ouroboros's card in Settings, each
with Open to its skill, counted on Settings' Extensions row (`1 needs you`).
The owner hides or shows each placed control (chip, "+" item, reply action) in the skill's Details or its card's ⋯ menu, one saved choice for all windows; skill and card stay, and Stop / Start is separate.

**A start the page did not outlive is not repeated by itself.** A page
module, a skill's module or route frame and an app card are code the core did
not write; on WebKit (the macOS app, iPhone, Telegram on iOS), Android WebView
and Firefox they share the page's one thread, so one that loops or blows up at
its start takes the whole page with it, and no menu inside that page can be
pressed. The host writes each start to a ledger on this device before the code
runs and clears it once the page outlived the start; whatever the next open finds
there is not started by itself. A held card rests as its words with Open, a held
widget as its facade with Start, both with the one line `Held back: the page
stopped while this was starting last time.`; held page modules are named once in
one ordinary notice with Start it, and each stands as a case in the same places,
with Start it while the page runs and Open after its Panic. The owner's press starts it (an app without the state it
saved, which may be the cause), and a new revision of the code starts as usual.
Code that stops the page later than a second after its start is not held; Close,
Stop or the skill's switch stops it. The way out of a page that froze is the
surface's own: quit or close it and open it again. Opened with `?hold=all`, a page holds every such item for that
load (`Held back: this page was opened with everything held.`), each released by
its own control, and shows no skill's stylesheet: the way back from a look that makes the page unusable. Ouroboros reads the fact in one System row in the chat that
owns the item.

### Sign-ins on a skill's card

A skill that declares a service to sign in to is painted from one status read. Its
card's who block ends with one meta line, `Signed in to Google: a@x · b@y` or `Not signed in to Google`, that opens
the skill's sheet at Sign-ins; one tray, within the card's two, shows only while an enabled skill's sign-in needs the
owner (a refused refresh, a permission withheld or newly asked for, a required service with no account). On the sheet
each service is a group whose head holds `Add account` (`Sign in` for a one-account service) and `Clients…` above a §6
row per account: the account, `via` its client, a status word, what is and is not allowed, `Sign in again` when
needed and a ⋯ menu with Sign in again, Disconnect here and Revoke at the provider. The sign-in and clients editors
open in place under the head, never as a modal: choose among clients with a known return address before opening the provider. Prefer the account's own client,
then one a sibling skill used for that address, then the sole eligible client. Show the literal scope words with each permission before the sign-in page opens; the press answers for exactly what was shown (those words and the saved client's registration, or the provider's address for a client the host registers), so a client, provider or permission changed meanwhile says so and starts nothing. A skill whose current bytes may not act now (off, no review that lets them run, not run here) starts no sign-in: its sheet says why in place of Sign in, and Disconnect and Revoke stay. The loopback note (the sign-in comes back to the computer where Ouroboros runs) shows exactly when the page is not
on a loopback host and the client returns to loopback, by its rule or by an exact loopback address; a client secret is a password field sent once, never shown
back. Disconnect and Revoke ask in place first and answer for the consent shown (a token refresh keeps it, a new sign-in changes it). Disconnect forgets the sign-in here and says the provider keeps its permission until it is removed in the provider's account. Revoke names the sibling sign-ins it may end and forgets the sign-in only once the provider confirmed; when it did not, or was not asked, the sign-in stays and the result sends the owner to the provider's account settings and then to Disconnect, with no retry offered. A refusal the provider returns is worded as the provider's; an answer that never arrived never says nothing changed, names the one next step and sends its one-time code only once (a saved answer is read again by Finish sign-in, on the return page only by the owner's press). A result stays on the
line of its control (the group head's once its row is gone), and the skill's own words (service label, permission
labels, notes) stay as written.

In a conversation the mind offers this card as a button of its links row (a place, never an address); once a sign-in
offered there completes, one System row in that conversation says the skill is signed in, naming no account. Telegram,
where a sign-in that returns to the computer cannot finish, says instead where to finish it (owner, 2026-11-27).

The same kind of button can open an MCP server. Read the current connection before offering a sign-in. When a
program or a skill manages access, show where to repair it. Report sign-in and tool discovery separately on the
server card and on the provider return page. Telegram gives the path and the Server ID. How a server that does not
work says so: §7 “Settings”.

### Dashboard › Consciousness

The switch is one (owner 15.11, 5A): its name stays Consciousness, glossed “When Ouroboros acts”, and its positions
are named by meaning, “Only when you write to it” off (“… or your Ouroboroses ask for work” while one may)
and “Also on its own and in places” on (“Also on its own” on an
install with no place). The headline card says the gloss over the position, the host's state line beneath it, and the
switch as “Turn off” / “Turn on”. Every turn in the app (this card, the chip's Shade, Activity's row) is one part
(`consciousness_switch.js`): before turning either way (the owner chose both, 17.11), when the install has places, a
dialog names what changes from the install's facts: the busiest places by name and how many, the people who wrote
there in the last 7 days, what it asks to stop and what keeps working, every place behind its one disclosure. While the preview is read the
button says “Reading…” (on a large install the first read takes seconds). With no place to name the turn goes at once;
a preview or a place list that cannot be read, or a preview not answered within 15 seconds, does not hold the switch
(the dialog says so and still offers the turn). Turning on says where it may answer and that at its first wake it sees what is unread there
and decides what to read and answer. After Panic the desktop app's Turn on (or, once consciousness is already on in a new run with Panic-stopped work waiting,
“Allow Panic resume”) uses one native OS confirmation dialog, places or none: nothing starts right now, and in this run wakes may
choose which shown Panic-stopped tasks to resume (even one Panic was pressed for) until Off or restart, while separate Stops/Pauses
and limits hold. Elsewhere Turn on sends the plain /bg, which hands over no choice, and “Allow Panic resume” says it needs the
current desktop app (never promising restart updates an old shell); manual Resume stays (ARCHITECTURE §9). The words are the host's (`consciousness_view`): the app shows them from the
server's answers, and the /bg replies (every surface, headless included) and the mind's own fact come from there too.

The headline reports server state apart from wakes, with the host sentence as its only clock. A past next attempt says
“Due since” the known appointment, or “Due” without one. A live/held own wake
shows no deadline. “Its own wakes” precedes “Wakes in places”, sharing 50 ledger
roots over 48 h, with unused share reassigned. Each list has its own empty line:
“No own wakes with a recorded model call in the last 48 h.” / “No wakes in places
in the last 48 h.” Unavailable reads retain rows with an authored warning; neither means Off.
Coverage or a read failure appears once above both lists. Coverage says “wakes that
reached a model call in the last 48 h”; a full page names the 50-row cap for one kind
or the actual counts of its own wakes and wakes in places when both occur.

Rows: time, Own time/house mark or place, phase, duration, edge cost in card words.
Account: “as {label}”/“as you” by the place; absent adds nothing.
Summaries wrap whole; else the note's first words lead one CSS-ellipsized meta line,
else counts.
The owner chose this fallback on 25 Oct 2026. Native “more” opens “Its own note”
via chat Markdown renderer/enhancer, counts, checks and task door;
stored words are never clipped, repaired or replaced with a preview.
Notes wrap on phones; wide Markdown owns its scroller.

Working, Waiting, Queued, Paused and State unknown stay distinct. “Done · no message”
requires silent finish, no accepted owner message or host notice, no answer to anyone in another
place (that reads “Done”), and a clean outcome;
a quiet run that ended with warnings, failed or was stopped keeps its own outcome word
here and its cause on its card. Holds are not chosen silence. Checks name subjects; warned, held and allowed-despite-check
facts get amber chips. Details distinguish allowance from a confirmed action. “Not checked” proves no exemption or
Supervisor state.

The 24-hour spend beside the allowance is money beside a limit (§5 "A limit's card"): at the allowance's own
precision, the spend rounded up and what is left rounded down, less than $1 said in words, an unknown amount a
dash, never $0. A wake's own money keeps the task card's scope and its cents: confirmed zero is `$0.00`, an
unavailable amount is “spend unknown”; known parts retain “Tracked:” and “up to”.
Open accounting keeps “so far”; it is no final total.
The allowance's “Some calls have no price” and “next check at” promise no admission.
Visible and accessible words agree. Edit the allowance only in Costs › Budget; its row opens that page.
The Safety row opens Permissions and checks. The + Commands caption names selected commands and edits; it does not promise inspection of files a command loads or limits on program access.

A held own wake is its own block, apart from the switch: a tray directly under the headline card's head, which keeps
the position, money and Turn off and leaves the held wake's state to the block (`consciousness_held_wake.js`; the chip's
Shade draws the same block under its header). New own-clock wakes stopped by the total or monthly limit or the 24 h
consciousness allowance end cleanly as `Stopped` without parking here (preserving their unseen observation window for the
next wake once there is room again), while explicit owner Pause, Restart, Panic, per-task cost caps, sleeps, technical
holds, and pre-upgrade held wakes render here. Its head is “Own time”, the wake's start in the viewer's clock and its
mark and word by the cause its records prove: a spending limit, or a stop of the app or Panic that only the owner's
Resume releases, is the owner's amber dot (Paused), a Pause two bars, a sleep or a wake queued for a worker the still
mark (Waiting, Queued; queued only when its queue row holds nothing), a technical, unreadable or unproven hold a ring;
past its hard deadline the shared “Deadline expired”. Then the host's sentence, without an id or a clock: what holds
it, every proven cause named (only an unproven one keeps “paused or waiting in the queue”), and beneath it, quieter,
its next step (that raising a limit alone resumes nothing, or, of one the monthly limit stopped, that it goes on by itself, its mark two bars; that Stop now frees the clock; that only the next own wake
waits, wakes in places being separate) and what the same state says now: Resume's estimated room at an allowance, as
Costs and its Main card say it, and whether the limit in force, named as the total or the monthly one, has room
(none left: raise it in Costs, then Resume; room: Resume continues it). A passed deadline drops those sentences, that advice and the Costs door. Its controls are exactly those its
work's projection offers, on the shared task controls: Resume, Stop now after the shared confirmation, Close for a
passed deadline. They stay, disabled, while the socket is closed or the newest state read failed, and a press of one
disables the others until it settles; a press made on another surface shows at the next state read, and every press
checks again. The `Costs` door stands while the next step is a limit Costs edits (the allowance and the limit in
force open their rows; the limit it started with opens the tab; a work's own cap is raised in chat); while the limit in
force holds it with nothing left that door is the primary and Resume a neutral capsule that stays pressable, and with room again
Resume leads. The task door “Open in Main ↗” ends the row; the controls wrap and, under a finger, each reaches the touch
minimum. A keyboard opening of the Shade lands on the block's first control, and its confirmation keeps the Shade open.

“Open in Main ↗” lands on the card Main draws, else finds it through around-history; a focus door
opens its captured conversation in the sheet, Back returns. An unowned room disables
the door with a reason. Refresh keeps open nodes, disclosure, focus, selection and
position until closure. Host words use `tr`/`fmt`; summaries, notes and names use
`data-i18n-authored`.

#### Circles and Add

Circles (first tool) is the one home of places; Dashboard, Settings and a connector's Skills sheet
point to it. Your Ouroboroses heads it: rows oldest first; its conversation opens in the place sheet's
reader, where it wrote while nothing has arrived. Each side asks who can log in to the other Ouroboros’s computer:
Only me permits its work requests here, Other people too permits messages only. The sheet names both directions;
the other side’s choice at introduction is not live permission. Its suggested rule is Ouroboros’s until edited;
the later switch changes work requests without gating messages. A linked Ouroboros also appears in its assigned
circle; the rule edit keeps the draft and shows the saved rule if it changed elsewhere. Open work opens the room the
latest accepted work’s record names. Introduce has one optional SSH name: filled, it connects over
the owner's own ssh and shows both computers' codes, They match confirming both only while they agree (a code it
cannot read there holds They match); I have an invitation asks for it when the invitation comes from
another computer. Either computer may run macOS, Linux or Windows. A cross-machine row adds Channel above Link,
with Reconnect when the channel is not up or its
last check failed. Channel reports transport, not permission or a Stop receipt; a receiver
says its letters door is listening. Pause holds letters and new work; a confirmed channel stays, opening at
launch or by Reconnect unless Panic holds, for Stop of accepted work and its state-only read-back. Then one
card: circles in the owner's order, one open, then “Not in a circle” (open while
no circle exists). An open circle shows its words in their author's voice (owner tint for
the owner's only), three lines fading on the shared edge while they run longer, with More beside them to read them
whole in place; then Edit (name, the whole words, model, Delete), Add a place and its rows; Delete names how many
places keep their connection and lose its words. No feed, summary or wake list: Main holds attention.
A circle may have a model, in the place sheet's own chooser: its places think with it unless one has
its own, and without one they use the consciousness model; the head names it only when it has one
(“model glm-5.3”), and the open circle says how many of its places keep a model of their own. A count the
name's line cannot hold (a long model name, a long circle name) goes under the name, at the line's end, and
wraps there; a row's facts wrap the same way, and nothing is ever wider than the head or the row.

A row: mark, the place's own name, service, state word (a cause that keeps the place quiet replaces it, in the host's
words, with the muted dot: the switch off, Panic, the allowance spent, Advises; the stored choice stays the sheet's;
on a place no cause keeps quiet and not Paused, “· no wake kinds checked” and the muted dot when no kind is checked),
readiness only when not simply on, the last captured event beside the service (“no captured event”, never “no
activity”), its model only when the place overrides, and the optional description,
ellipsized: its own field, empty until written, never a note's first line; purpose, not a rule.

Add asks “What is this place, and what am I here for?” (its first note) and the optional
description, then where: each connector says its state with Connect, “Choose where” or “Enable in
Skills”; one without instances or places connects its whole account at once. A connected place shows its
notes and saves only the ticked changes under its revision; a repeat writes nothing twice. Add
writes Silent atomically and says so in the host's words for the switch as it stands (off: it only hears there until
consciousness is on). Declared writes/delivery are held; the sheet retains the
scripts/browser/unintegrated-code disclosure. Paused stays connected without new foci.

Connectors supply names/monochrome marks; technical ids stay in details unless two rows would read
the same. Readiness: “Connector on”, “Off in Skills”, “Review required”, “Connector not running” or
“Connector unavailable”. Status supplies setup facts; neither Active nor marks prove readiness.
Names, status and labels are authored.

“Where” keeps declared instance labels/identities: no list, no chooser; empty,
“None offered yet” with settings; unreadable, “Could not read the connector’s list”
with “Try again”. “Whole account” stays separate; missing instance accounts never
imply it. An existing identity says “Connected” under its name, with “Choose”. Narrower places never relabel broad ones.

Telegram Groups has one door: choose the paired bot or another with its own name. The choice stays put when facts
change. The latter still offers its other chats and Whole account separately. Setup elsewhere in the app returns to the
same circle, words, description and bot choice; the draft stays in this page’s memory and never copies keys. Groups turn
on/off for the named personal bot; Off stops messages and new replies, not private chat. Only choosing one offered
group and connecting it makes a Silent place. Saved groups count as connections, not live bots. A saved Active group
keeps its choice and shows its own bot's Off state separately. Wait for the personal bot's group intake before asking
for the first message. If a write cannot be confirmed, Check again reads the same consent or place; Back keeps the draft
and never makes that Connect eligible to be sent again.

##### Place sheet

Title: the row's name; meta: service and state. First the context: the circle as a choice (a
change moves the place), the door “Edit in circle”, its words in two lines with who wrote them and who
placed the place (an Ouroboros placement offers “Keep it in {circle}”), the place's own notes in
brief in their authors' voices and the description; then “Open conversation”, three recent rows,
“All N”. More › Model holds only the place's own model: empty, its placeholder and help say what
it uses, “Uses {circle}'s model: {model}” or “Uses the consciousness model: {model}”, and clearing
the field returns the place to that.

“Your accounts here” uses status: “It writes here as {label}
· reads as {labels}”. Only users match confirmed accounts: unconfirmed senders
offer “This is my account” via “This is me”; confirmed senders say “It writes here as
you ({label})”, revoked by account-list Remove. It takes back the pressed confirmation alone: one person
on one account. Someone confirmed for several accounts has a row for each, then named with its account,
and the done line says so when they still count here. Bots say “It writes here as the
Ouroboros bot ({label})”, never “as you” or the confirm action. Pending/failed/
malformed/undeclared identity adds nothing; reader-only names its readers. A confirmed
account saved without a name shows the provider's name its senders here carry (username
or display name), else its id; a saved name is never replaced. An account another place of the same bot or app
confirms reads “you · confirmed in {place}” (“and {count} more”), without Remove or “This is me”: it is removed
where it was confirmed.

Empty notes ask: “Who am I here? What may I do? What calls me at once? What matters
here? What must I never do? What do you want to see afterwards?” Hints are never saved.
Below notes, say Ouroboros reads the words every time. The Supervisor reads them during outgoing checks (Outgoing)
or outgoing and selected command and edit checks (+ Commands); Off says it is off. All add “Silent and Paused are locks;
words are not.” With no known level, explain what Ouroboros reads without naming a Supervisor state. Notes retain authorship.

“What calls it here” lists supported kinds, connector suggestions at Connect and each saved kind with its author:
“A checked kind calls it here at once, when <Service> reports it.” A saved kind can be unchecked; one no longer
offered is not offered again, nor a signal of a connector not on (listed, held).
Sheet/reader prefer status over manifest labels, then core words. Signals keep declared labels/settings.
Beside the kinds, explain an unfinished import or older choice with unchecked suggestions; offer
“Add the suggested kinds” (if all save now) and “Keep my current choice”. Either saves it for this connection.
Checked kinds apply equally to text from people and bots. The bot kind adds every bot message and is required
for voice calls from bots. At its own wake the mind decides which other events to read.
A cause that keeps the place quiet (the host's `quiet`: the switch off, Panic, the allowance spent, Advises) is the
meta line's state and one sentence under the state strip with its door (`Consciousness`, or `Costs` for the
allowance; no second switch); the strip keeps the stored choice chosen, the wake note says nothing here wakes it
while consciousness is off, and the conversation's state card says the same sentence. With no kind checked Active's
note claims no wake; the wake note and state card say an ongoing conversation can still wake it (owner 16.11: the full
repair). Paused keeps its words.
Conflicts: “Changed elsewhere; your text is kept”. Resave uses fresh facts.

Reader out rows say “as {label}”/“as you”. Heard chips accompany reasons with
sheet labels or fact words; hide `any_message`. Whole held replies follow System,
authored and labelled “held, unchecked”. A reaction or wordless fact (`place_history.reaction`, `non_text`)
adds one meta line, a translated prefix (“Reaction: …”) before its authored words, no bubble:
reactions are context only and wake nothing. Words a receipt sent beside it stay its speech; failed and uncertain
receipts and the late notice while Silent keep their System rows. An unrecorded author is said so; other missing
fields add nothing.

### Voice controls

Dictation and Read aloud are host controls over engines that skills provide;
an engine is never chosen or replaced silently, and each one names where its
audio or text goes: On this device, On this computer, On your Ouroboros
server (its host), or Goes to the vendor it names. The composer has no mic
until a speech-to-text engine is chosen and can run here; until then "+"
offers Add dictation…, a sheet of the live engines, built-in Browser speech
(free; the skill's own words say which vendor hears the audio in each
browser; choosing it turns it on, or finds it in Browse while it is not
installed) and Whisper from OuroborosHub (its Skills entry when installed,
the Browse search when not). The mic is a quiet
finger-sized control between the field and Send; its chevron lists the
engines with their destinations, Get another engine… and Turn off dictation.
While recording, the slot holds a level dot and the time, Stop in the mic's
place wearing the crimson tone, and Cancel; the draft stays visible. Stop
transcribes; the words go in at the caret saved at Stop when the draft has
not changed since, otherwise a sheet above the composer holds them with
Insert and Copy. Dictation never sends. Esc, Cancel, the page's Panic, a
hidden room and the engine leaving end a recording; a chosen engine that
cannot run here is named with its reason in the chooser. Read aloud is a saved
reply's action (Replies): the reply's words with code announced, not read; one
reply at a time, Stop on the one being read; the page's Panic and leaving it
stop it. With no engine chosen it uses one on this device. The row menu's Read aloud
voice… lists Automatic (a voice on this device) and every voice, "On
this device" only when the browser marks it local, otherwise "Online voice".

Live Conversation keeps the glass wave, phone controls and collapsed transcript.
The call's status line says "Speaking" from an answer's first sound to its end,
pauses included; after about a second of silence inside it, a person who talks
is shown instead. An interruption shows in the next frame. The clock and the
start of the wave keep their place as the speaker changes.
Talk occupies empty Send only when Calls (beta) is enabled and the server confirms
the selected engine is loaded and its credential grants are current. Until a page's
first read answers, the answer this device last got stands from the first frame; a
device without one (new, or its storage blocked) shows Send until that read. Text or
a file restores equal-width Send; empty Enter never calls. The dictation mic hides
during the call and returns with the draft intact. The glass keeps the composer's
fixed corner as it becomes a card; End remains visible in phone and keyboard
views. Show is hidden where nothing can be captured (the Telegram mini app, the Linux desktop app, a
browser with neither screen nor camera capture); a model without vision keeps it and has `vlm_query`
describe the saved pictures. A hidden room's mark names and reopens it; docked, it clears the version's touch targets.

Calls (beta) settings default to Gemini, with calls off independently of keys.
Engine, model and voice choices come from loaded catalogs; an unavailable choice
is named, never replaced silently. A conflict with the selected engine's key source
gets an inline explanation here, even with calls off, and clears when resolved.
Pause, interruptions, thinking and search appear only where the selected model
honours them; otherwise its catalog explains why. Instructions apply to the
next call. Engine help names who receives audio, supported frames and context
(including the memory and room messages in the call), or says the destination
is undeclared. Its accessible description keeps any key conflict alongside
that help. The memory
window per session, including the source and whether it has been measured,
stays with the note below. Microphone, speaker, camera and echo/noise/gain
choices stay on this client and reach an active call immediately. Local device
tests release capture on leaving Settings and never take it from a live call.

Calls retain microphone, playback and socket when the room or document is hidden,
where the platform allows; dictation still stops on hide. End, Stop, Panic,
pagehide, device loss, unload and a successful Calls-off read end them. A call
the room's context cannot fit into the selected engine's window leaves one System
line and nothing else: the engine, what the room needs (or at least needs, when
memory was not measured) and what the engine takes; the stage, window and
reserve behind Details (the catalogue is credited only with the number it declares,
any other window with its own source and date, or as unrecorded), with the parts when the room's own context was refused,
and the request measured whole with the call's instructions and tools when the
call's setup was; the Calls (beta) settings as its step. Its sheet says so
calmly with Open Calls. An End pressed while the call prepared stays the
owner's End: before the call opened it reads "Call ended before it started." on
the room's row and on every connected sheet. Failed
configuration reads keep the last good value; mount, focus, visible return and
successful Settings saves refresh it. There is no call time cap or separate
per-call reserve; the ordinary shared spending limit applies. The feature's
instructions keep the ordinary identity, memory and tools. It greets once per
call, never on reconnect. `set_call_languages` records recognition languages for
the owner or Presence binding; an engine that can takes them in place (a code it
does not take leaves the call detecting each utterance, the list kept for later calls;
another refusal renews at the next quiet moment; a written update never acknowledged
switches to a fresh connection at once), one that sets them only at setup takes them from
its next fresh connection or call, never through a resume;
`end_call` is silent and ends only after the goodbye has played.

### Conversation activity block

A task's activity block is in the transcript exactly when the record already
holds something to show — one predicate (`web/modules/chat.js::blockVisible`),
re-read at every mutation, with no sticky flag: no kind is shown
unconditionally (a Presence turn and a consciousness wake-up are direct turns
and follow the same rules as any other); open owner attention (a model wait, a
pending stop, a host-attested Stop the record still offers — the same reading
the control uses, so a block never stands on a Stop it hides); a child card; a
review group; a content row (including a saved schedule report reached via `Details` → `Show full`);
a terminal outcome other than Done. A bare completion note is not content: a turn without activity
that finishes Done leaves no block, live, on reload or on reconnect.

Main keeps no card of work no conversation began (Ouroboros's own wake, a turn a place
called, a schedule's run) that told nobody anything and ended clean: history brings none.
One its reader saw end, or came to by a door, a quote, a link, search or Back, stands at
its place until none of it shows and the feed rests, and a return to Main shows none. A
late warning, a hold or an open review brings it back by itself; a card that holds an
earlier attempt always stands, what broke with what came of it. Every other room keeps
its cards (`web/modules/task_origin.js`).

Narration leads; routine execution evidence stays compact; exceptions keep their
explanation and controls. The block's title, collapsed activity line and
timeline carry the turn's own narration (progress frames the model authored,
typed `narration` at that one producer; an untyped frame is legacy narration)
and whatever needs the owner's eyes: a failed or timed-out step, a wait, a
review, a child. Provider reasoning, typed `reasoning`, stays whole and
model-authored inside Details, root and child, and never reaches the title, the
collapsed line or the census `last_line` (owner 01.11 10:53, A). Host notes on
how the turn runs (a checkpoint, a model fallback, a review verdict, a nudge) are
visible timeline rows that never claim the title or the collapsed line, so a
turn with only host notes keeps its coined or task name and an empty activity
line. An unnamed root takes its newest authored headline by that narration's
own event time (owner 26.10, #1992 A; physical history order breaks equal-time
ties), even when newer execution or a terminal outcome arrived first, and a
root's collapsed narration follows the same clock. Once a closed card has
narration, a late live row is dropped and renames nothing; a saved narration
still competes, because history adds its row to the timeline. This never
changes the earliest transcript anchor, explicit name, child identity or final
lifecycle.
The collapsed line names the recorded cause in the same words as the durable row and expanded body, so `Done with warnings` never stands beside an unrelated last action. A clean ending's summary replaces the last narration (owner 01.11 10:52, A). A fact that asks nothing of a person (nothing examined the result, a recorded check did not pass, a helper's result has no decision, only an earlier version was approved) takes neither that line nor an earlier episode's: the expanded body says it, where the card has one (owner 24.12, A). The badge means “look at this”. A loud leftover is an undelivered effect, a Safety-stopped send or command, a failed tool of unknown kind (including MCP/extensions), or a command killed by a signal or missing its declared output. Failed `PURE_READ_TOOLS` reads, commands that failed or timed out, argument refusals, unknown tools, and a failure its tool later got past where the record cannot say whether that was the same act (ARCHITECTURE §6.1) stay in details. A handled Git/review refusal shows its own warning detail without adding an error. `tool_error_words` names the first loud failure (step noun and what happened, not a tool name, raw result or path) and counts the rest; a row predating the flags keeps its recorded word. For a failed check show its cause as in its “Check did not pass” row if the receipt supports it, and the number of later passes. That row includes the command, if any; file observations have none. Disclose what an older record cannot tell. Successful calls fold
into ONE evidence row per block (`N tool calls`, `N tool calls · M errors` once
a call failed) at the first call's position and time, patched in place; its Details
shows per-tool counts (`read_file ×3 · web_search`), and the phase (`calling`
while a tracked call runs, `warn` once one failed, `result` otherwise) shows in
ink, not words. Count a failed or timed-out call once and keep its recorded
diagnostic. A plain late failure may have only a count. A completed check
command whose recorded criterion did not pass
keeps a separate expandable warning, “Check did not pass: …”, adding no call
error or task failure; its first sentence tells the check process from its
criterion, and its details name both and disclose bounded output. Live,
post-terminal and replay share that invocation-bound row; a later passing check
does not erase the earlier failure, and a comparison without a verdict is
unconfirmed, not a proven mismatch. On replay, recorded call times place the
evidence row before its diagnostics; a missing start permits only an
observed-time or legacy carrier fallback, not a reconstructed first call. Wait
end and operation settlement are independent: settlement retires the
provisional notice; either the journal or the host can attest “wait ended” on
the evidence row. A late failure keeps its error in either arrival order. A historical start
alone means outcome unknown, never Running or Failed.
`toolEvidenceView` gives the card and Details one count for the work, live and
on replay. Retry drops the old estimate but keeps observed calls. Identify
lower bounds on both faces; explain gaps and partial sources in Details.
Invocation IDs join start, wait and settlement. Exclude unstarted calls. Keep
unidentified legacy observations separate even with matching names and arguments.
Host metrics fill absent counts field by field. Bounded reads state coverage;
history and reconnect fold later settlements. Missing evidence never proves success.
The row and compact line retire a counted wait error on success of the exact
invocation named in the attempt's `wait_ended_invocation_ids` (inherited calls
too; `[]` names none). With a complete journal matching the count, all settled,
the row also discounts superseded host errors and, for older counts without
that field, successful waits. A numbered attempt's line keeps those errors and
shows at least the observed failures. Typed tool evidence after task
terminal updates counts and diagnostics on root and child cards, keeping the
terminal task phase and controls. The row keeps its live position; history
admits carrier evidence before summaries, progress or references choose their
presentation. Block presence is consistent across reload and reconnect. A moved
work lives in its Project, its Main card the work's portal ("Work portal").
`N notes` (timeline items, the evidence row among them) is in the `Details`
button's name, not its row. A threshold crossing names its bound and threshold without strategic
advice; distinct bounds and thresholds get distinct rows, and historical
producers without a named bound keep their old label.

A delegated executor keeps its attributed voice in the root or child timeline:
messages lead, thinking folds into its details, technical events count with
detail under the line's Details. On a helper's card its newest message is the card's
line too, so its row's on the map; a root's line stays its own. Problems, unread
ranges and omitted previews stay visible with their source. Overlapping reads show each sequence once and keep an unseen
tail's notice. An engine-keyed utterance shows once where it began: its complete
text replaces the draft (`Updated`, with its source, if changed), an abandoned
draft is marked, equal words never merge. The typed final answer is an `Answer`
disclosure: folded after its actor's words, open alone (`Updated` and `Answer`:
owner 27.10, A). A stream end before the observed cursor is unresolved coverage.
Live, reconnect and replay agree; Telegram's speech preview leaves room for
problems, gaps and the task reference.

`web/modules/chat.js::blockHasWork` governs chrome from work, not open
attention or a bare outcome (owner 16.09: real work is a card, a greeting is
nothing). Reviews, children, evidence, narration or tool errors give managed
roots and direct turns the same card: a coined name or narration headline
(`Task activity` when finished without either; untitled while Working), status,
host-attested Stop, and server-gated `Turn into project` (`convertible_to_project`) on unbound convertible Main roots. A naming refusal
explains why and leaves the card and button for explicit retry. Bound turns route
later rows like `move_to_project`. The foot holds metadata and one action row:
`Team N` if any, Turn into project, Resume, Stop…, one primary (Reply in the row menu). On a root the row wraps whole at right
(owner 30.10, B); beside a taller fork, under the facts; under 29rem `Team N` ends the
model's row, the rest the telemetry's. Nested children stay inside their root, carry
no root control, and convert with it. Attention-only blocks and workless non-Done endings have
status and wait controls but no title or conversion until the first work row
adds one.

**A work's model on its card.** The live root's own slot (`data-live-model`) shows the server's `lead` fact from work
or direct activity. An undecided queued start shows `By my rules` without a model or computer. Once decided, the face
names the basis and Details › Agent model keeps the reason, also on reopen. If consent for a live lead is withdrawn,
show the refusal and next step; keep the recorded choice. A gap parts this slot from the wrapping telemetry line,
whose repaints leave it and any open anchor alone. A finished card or child names its known model in telemetry. A Main portal
leaves those details on the work's card in its Project room. The fact shows the source's brand mark and the
short model name; it adds source words on the collapsed card face only when the mark alone cannot uniquely identify
the provider and access lane (Local, `openai-compatible` gateways, icon-less providers, unknown harnesses, cross-lane
mark collisions such as OpenAI API beside Codex subscription, connections that cannot send, or two routes on the same
line sharing one short model name). Full `Provider · connection · model [· on Computer] · basis` always stands in the
Model sheet, the card's existing `Agent model` row in Details, and the button's `aria-label` (starting with the
visible pill words in order for Label in Name). When the route runs on a remote server engine, its server mark and
name stand inside the fact beside the model; a non-Standard tier on a non-fallback card is one word inside it (`· Flex`,
`· Fast`, `· Ultrafast`). Gaps part a choice, what a fallback left and its tier, and a pending switch. The newest call's
receipt (`asked Fast · sent Fast · served Standard`) is never on the face: it is Details' `Processing` row and the sheet's
held line (a longer report scrolls without moving the choices), and proves no retry, charge or generation. Only a repeat
the server proved (strict `standard_retry: true`, one physical attempt's by its own `task_attempt`, never inferred from
a receipt or price) says itself on each card from its own state (a child's, or a paused or leadless root's, from its member), live, after Done, after a
late outcome and after a reload: the flat word `Retried on Standard` in the telemetry line beside the model, not
pressable, changing no phase, offer or place and lent to no other attempt: a newer attempt's start or own state retires it. Details' `Retry` row says one call of the work (a search too), not necessarily the last that
`Processing` holds, was refused at the requested tier and ran again on Standard. A reply with no card on screen carries
it as a quiet note; a Place history row, as `Ouroboros retried on Standard` on the incoming event that opened the work.
In this band a growing fact can wrap and move
`Stop…` down rather than clip. An inherited basis (`follows Main`, `this room's initial model`, `follows Consciousness`)
is the sheet's head, the accessible name and Details' `Agent model` row. The sheet quotes
the citation after `you asked for it` (owner's words) or `you pressed this option` (label), the primary's too while
the work runs elsewhere. The pending arrow marks a primary awaiting application. Authored text keeps its exact case
and whitespace and is never translated. CSS alone clips a long quotation, the shared `Show all` / `Show less` control
exposes the complete published span by press or tap, and an excerpt marked by the server is labelled as an excerpt.
When the next step will run on another route the fact shows both, `→ glm-5.3 at the next step` (`when it starts` for
a queued work), qualifying both sides with short source names when they share one short model name. Where the server
offers the `model` control, the fact is the shared quiet control `.btn.btn-sm.btn-ghost` (words on the card's column,
a body only under the pointer; `.btn-warn` on fallback; `Stop…`'s 28 px, 44 px under a finger by the shared hit area,
16 px coarse row gap and 8 px top clearance) opening the anchored Model sheet without moving the transcript: acting
model first, then the field, list and tier for the next route and its account, if known. Only the Main row follows
Main (`this work will follow Main`; `this work follows Main` on a follower). The route it is on is no move, but a
server engine's is sent again: it asks for a confirmation this work lacks there (§7) and, like any pick, becomes its
own choice; `Keep` on a remote fallback route uses the same confirmation dialog (`Confirm and keep`). A pick or a tier
is one act, and its answer says when it applies: `Switches at the next step; the running call finishes.` or, for a
queued work, `Applies when it starts.`; a tier act moves nothing else (its fallback, wait, account and window stay);
new subagents without a tier of their own take the tier the work runs on, Main's included, started ones keep theirs. A
refused act is said in the popover by the server's reason; when only its delivery failed, `Retry` sends the same
request. Without the offered control the fact is plain text: a control is the server's decision and is never guessed.
On a narrow card any shown source prefix gives way before the model's name. An owner move on a wait card uses ordinary
ink, names the unchanged primary it left, and offers the ordinary model list; a pending line appears only when the
published fact carries one.

**A work on a fallback is amber until that is resolved**: its pressable capsule uses `.btn-warn` (`--tone-amber`,
`--status-warn-fg`, `--elev-rest`, wrapping as a rounded inner rectangle rather than clipping; plain amber text when
uncontrolled) and reads `fallback from Settings claude-opus-5.5 since 02:14`; what it left (`left gpt-6-astra`) and
any non-Standard tier follow outside it, parted by gaps, wrapping, never clipped. Its popover says when it left
and why — in the wait card's own words where it has them for that condition (`Sign-in required`, `Waiting for quota`,
`Key unavailable`), where this computer refused to send `Sending to the server engine is not confirmed here`, a refusal in words, else the
server's code — and offers **Return** (back to the model it left, at the next step), **Wait** (wait for that model, no
paid calls until it answers — omitted when the control sets `can_wait: false`, e.g. Presence turns that cannot park on
a wait card) and **Keep** (the fallback becomes the work's own choice). Amber ends when the server's fact says so,
never on a timer here; nothing about it is written to the Main chat; the amber line carries no money figure (one money
line per card; per-route spend is in Details).

**Window panel.** `Window` in a task's card opens two pictures, Live and the Guide: side by side, or one below the
other at a phone's width. Live says `Live` only while the capture confirmed it within 3 s, else its age. The Guide is
a dated snapshot with a mark and the words to it. Take control asks first and names the app. While the person holds
it, the same place says that they can type and offers Give back. The closed button adds `you have control` only for a
hold that a read has confirmed; while that is open it says `check control`. A command that got no answer is called
unknown; nothing repeats itself. A browser tab shows a note instead of the pictures.

The compact meta line (`--text-secondary`, `tabular-nums`, with tool errors in `--status-error-fg`) names
executor/model (roots: observed solve model, else agent model; a Claudexor route by its model; omitted on live roots
while the model fact names it), duration, cost, exceptions (tool errors only under a chip that warns or fails;
under Done the block's own rows name them) and running narration's `updated` (in a root's head).
One positive task-local tool-call count joins that line and remains after Done
(owner 22.10, A). Subagents are not aggregated. Rounds (usable solve responses)
and known zero calls stay in Details, making no work or footer row; missing
counts stay absent. Session nanny counts appear only in `Supervision` (footer and
Details), apart from unreported executor counts. Portals keep one count. Model provenance, origin and a finished card's update time stay in Details; work a place started adds one meta line under a root's or Main portal's name: the place unless the name is it, what called it in its connector's declared words, and who (owner 16.11, 1). A root's Details add `Spent on` and `Ran on`, its read-time cost breakdown by purpose and by the route that
served the rows: each line in the card's money words beside the model calls, sessions and tokens the ledger
recorded, omitting unrecorded parts. The one amount (owner 02.09) stands on the meta line, in Details beside its explanation while a fork or
Team list is open; its wording never prices an unknown: `$0.00` only where priced rows evidenced that zero,
`up to $1.20` while the tracked subtotal is inexact, `Tracked: $1.20` when part
of the same scope has no price (`Tracked: up to $1.20` when that subtotal is
inexact too), `Cost pending` while accounting is open without a tracked amount,
and `Cost not priced` once settled usage has no tracked price. An
empty, intact ledger clears an earlier money line; a newer start may show
`Cost pending` again. An integrity gap or a run settled without its cost record
reads `Cost unknown`; neither proves a free result. The chip's short word (`Sending`,
`Queued`) and `Tracked:` are explained in the card's details (exact phase;
`some steps have no price`), not a tooltip; real ` · ` text separates meta parts
for copies and assistive technology. The host's `_is_direct_chat` fact keeps its
host jobs (routing, census `kind`, Stop custody, terminal rows); the client
draws no chrome or status from it. A block that existed only for open attention leaves when it
closes: a wait-only block when its wait resolves, and the resolved
episode's no-reopen ledger stays with the record, so a stale revision cannot
revive it. Host waits name the resource (for example `launch.lock`, accounting,
control storage or Safety). They describe how the host ran. Each kind has
one receipt row per block, live while one
is open, then their count and the longest measured one, so a wait never makes or
keeps a block, live or on reload; Logs keep every phase, and the model's progress
window folds them the same way (`checkpoint_waits`); an open Safety check also shows a quiet still-mark line under a
closed card's current action.

An addressing call (`start_task`, `move_to_project`, `tell_task`: the
routing-verb family `ouroboros/tool_capabilities.py::ROUTING_VERBS` owns) is
stamped by the host on its live tool-call frames (`routing_action`) and counted
in the task metrics (`routing_tool_calls`); its receipt is the typed routing
annotation on the owner's message. Such a call is a receipt row: it renders
inside a block that exists for other reasons but is never content the block
stands on, and the evidence row of a turn whose calls were all addressing calls,
without error, is a receipt row too (live from the stamped frames, on reload
from `routing_tool_calls`). So a turn that only addressed work («turn this into
a project») draws no block: the annotation on the owner
message and the managed root's own card are its whole record (owner decision
11.09). Successful local completion acts get the same receipt semantics through
the host's `completion_control` fact and `completion_tool_calls` aggregate,
keeping their actual call count without manufacturing work. A failed completion
or addressing call is an error row and therefore content, as is any recorded
tool error. A REFUSED addressing act is told where
the work lives and never in Ouroboros's voice (owner 16.09): the receipt line
states the cause in the owner's words. A call refused before it was sent stays
the error row inside the block, its result carrying the typed reason; a start or
note refused after it was queued comes back to the work that sent it; once that
is over, to a turn in its room if it was my human's own and ended normally, else
to the unread mail in its result. The cause (and any repair the producer holds)
comes along, so the model narrates; no host bubble interrupts it. When the host
itself issued the act (a skill-card repair, a picker click), a turn that such a
refusal opened did (it opens no other), or a refused steer of my human's words
carries no owner-message receipt, the host states the refusal as ONE typed
System row (`task_not_started`, `task_start_unconfirmed` for unconfirmed
admission, or `steer_not_delivered` for steering) in the issuing chat, keyed to
the named target; for a start of a place's ended turn it stands in Main, led by
the conversation where it may have been promised (my human's private work is
named alone), as it does for that turn's message that did not arrive: whom it was
for, its first words, the cause. The Project start row
appears once the task is really queued. A refusal receipt with neither options
nor a cause sentence reads «Not routed», never «Choose a target». No client list
of tool names decides
presence (`docs/development/02-naming-and-boundaries.md`, "an open default
behind a closed exception list"), and no client reading of a note's text decides
whether it is narration. A change that draws one row or line per event is judged
at a realistic burst size (a multi-call turn, collapsed and expanded, at desktop
and phone width), never at a two-event fixture.

### Subscription waits inside task cards

Quota exhaustion and a confirmed need to sign in again use the same component,
`model_wait.js` with `model_wait.css`, inside the turn's existing host: the task
card of a turn that has done work, the bare block of one that has not. Each
waiting role has its own row; model, account and reason are separate facts, and
the controls stay visible when the task's timeline is collapsed. Waiting carries
a quiet status, still dots and no computation animation, typing, activity counter or
invented progress; it is amber only when the wait needs the owner (the host's
`requires_owner_action`: sign-in, automatic continuation turned off, access that
cannot be observed, an account not proven, the cases of the owner-action System
message under Quiz card), never while it goes on by itself. Completed steps remain intact; a held worker slot and its
effect on the queue are stated only when the host reports that fact.

Quota waits offer auto-continue (on by default) and show the reset or say it is unknown.
Sign-in opens Accounts locally or the named remote engine's page. API key and billing
refusals name the connection and open Accounts without login or a reset promise.
Each supports Retry and the shared model/account editor; Stop uses the
work's existing controls. A replacement affects the named role until its task or review operation
ends; an unchecked "Also save this role in Settings" checkbox separately
requests persistence. Fallback Local stays shared by its Settings group:
changing Local for one waiting fallback makes the replacement task-only, its
persistence checkbox cleared and disabled with an explanation while Apply
remains available. Model and account changes can still be saved when the shared
Local value is unchanged; permanent group-wide Local changes remain in Models.
A work on a model of its own (its room's, or one the owner gave it) waits on no
role of Settings: its row is named `This work's model` and offers no "Also save
this role in Settings".

A pool confirmed to contain both accounts requiring sign-in and accounts waiting
for quota says "Waiting for access" and names both causes. It keeps automatic
continuation and opens the sign-in page with no profile chosen or login started.
A dated pool refusal without a confirmed cause says "Waiting for an account",
retains the engine's reset forecast and keeps automatic continuation without
claiming quota exhaustion or guaranteed availability. It never offers sign-in.
Only confirmed quota pauses the execution clock; authentication and unconfirmed
availability waits consume it. Calendar deadlines remain fixed. Configured
fallback routes are tried before a wait card is shown. Work continuing on a
fallback is not a wait: nothing claims the primary recovered, the mind or the
owner returns it (the owner from the card's amber model fact: Return, Wait or
Keep), and only the primary's own accepted reply
counts as a return.

A pending action awaits application, shown separately from its Settings save.
A losing press explains its refusal beside the winner until it applies or is retired;
a retry's delivery error is separate. On resolution a failed or unconfirmed save
gets one toast; leaving is silent. Retries keep the exact request and payload.
Revisions reject older rows; resolved waits never reopen. An accepted, unapplied
command offers Retry request after failed delivery or on a card that did not send
it, except after an unconfirmed-save refusal.
When an author ends, only exact live paid reviews retain controls, without
reviving the author.
The current task attempt selects live actions; a previous attempt's retained pause
never makes a new working attempt appear to wait. Updates and history rebuilds
preserve the same keyed editor, its draft, persistence checkbox, focus and
reading position. Wait pickers omit Context controls on every render: their
action changes model/account only. Closing the chat disposes view resources
without claiming it stopped the task; continuation requires the Ouroboros
process to keep running.

A self-started run (a wake, a schedule-born root) keeps the ordinary task card (owner 28.10, 1A 2A): its accepted summary is the whole head (owner 01.11 10:52, A) when the run has no authored name (a wake), else the line under the schedule's name; either way it leads Details as “In its words” (unless that episode's own heading already carries the phrase verbatim), and the answer remains the run's own note when it finishes silently.
While running, the server supplies Own time, the focus's cause label or the
schedule's name in that slot; no summary leaves the title in place, with no
invented sentence. Model waits, controls and temporary model changes last
until the turn ends; the persistence checkbox still saves the consciousness
role. `Started by: Schedule · <name>` keeps the origin in Details;
`Started by: Consciousness` there and on delivered answers; `Continued by` names its asker.
The summary is authored text, not another message or card.

An already-delivered answer does not close a still-open post-task synthesis.
Consolidation or chooser waits use the same role controls in that task's
existing finalizing card. Pooled tasks, including API-only tasks, keep their
worker slot until post-work settles; the answer arrives early. Ordinary native
chat post-work holds no worker slot; its existing card keeps the same live
post-task model-wait controls after ordinary dialogue admission closes. Both claims follow the host's live owner
and post-task checkpoint, not the presence of answer text or a cost estimate.
Failed or stopped main work keeps its word and says its cause, live and after
history reload, while post-work controls remain live; the unfinished checkpoint
never erases the outcome.

### Widgets board

The Widgets page is a board of live cards. The owner arranges the board; each
widget's content belongs to its author. The board scrolls with crisp edges: its
cards keep their edges rather than taking the shared fade.

- **One surface per card.** A card is its head (title; a framed card's status and
  Start; the ⋯ menu and the move grip) over its content: a frame lies on the card
  itself, with no second box around it, and a stopped frame's facade is a tray in
  its place. A narrow page (a phone, the mini app) keeps nearly its whole width.
- **A masonry in the owner's order.** Cards are packed into columns like a
  Pinterest board: in the order the owner set, every card goes to the lowest free
  place its width fits. The board takes its column count from the list's width and
  the widths its cards ask for; a board where the owner set no width is exactly the
  board before owner widths existed. A card that cannot fit beside the cards above
  it starts below them, and the board never repacks cards out of the owner's order
  to hide the gap. A new widget joins the end of the order; the order is stored when
  the owner moves a card, so after a window reload the widgets added since the last
  move follow the stored ones alphabetically. A widget whose skill is off is not
  drawn; its place in the order (moving the others keeps it) and its size stay
  stored for its return, and nothing is reserved meanwhile.
- **Moving is carrying.** A pointer or a finger on the grip, or a mouse on the
  head, picks the card up: it follows the pointer, the cards after it make room and
  an outline marks where it lands; release puts it there, Escape back, and the board
  scrolls near its edges. The grip's arrow keys and the menu's Move step it.
- **Width is a column span, the owner's over the author's.** A card spans 1,
  2 or 3 columns, or Full width. Until the owner picks one, the author's `span`
  decides, and the board may widen a lone one-column card beside wide ones to fill
  its lane. The board never widens or narrows a width the owner chose, except that
  no card is wider than the board; Full width is always the whole row. Because the
  column count follows the widths the cards ask for, a card's width can make the
  other cards' columns wider or narrower.
- **Height follows content until the owner sets one.** A card is as tall as its
  widget: a table shows every row, a self-sizing frame its reported content, a
  fixed frame its declared height (`docs/CREATING_SKILLS.md`); 320 px is a loading
  height only, held until something is drawn. The owner's height, set apart from the
  width, is the content's height exactly, enlarging or reducing any card: taller
  than the content leaves room below it, shorter scrolls (a frame its own document, a
  host-drawn card its body, never both). A card with more than its height says so on
  one line under it, `Show all · N px more` (N only what the owner's height hides
  under an author's ceiling); Show all lifts it and `Back to N px` returns, in this
  window only, never saved. Natural height and Reset size take the owner's height
  off and measure again from the loading height; a fixed frame or route page takes
  the height as its viewport, and Show all returns its declared height. A frame whose
  document keeps asking for more at every height it is given stops growing where it
  stands and scrolls; the owner can still set any height, and returning to the
  board does not start that growth over. When a card's height changes, the masonry
  packs again.
- **A narrow list is one column.** When the list is too narrow for two 280px
  columns (a phone, the Telegram mini app, a narrow window), the cards stack
  full width in order; widths do not apply, heights do. The list's own width
  decides, not the viewport.
- **Edges, keys and the menu size every card.** The right edge drags the width
  between its steps, the bottom edge the height, above or below the content's own
  (natural again within a few pixels of it, where the board sees it), the corner
  both, each previewed live, Escape cancelling; the edges lie mostly in the gap
  beside the card, leaving its edge content to the widget. On touch screens,
  Resize in ⋯ opens only that card's touch-tall foot: Done and a grip (vertical:
  height, sideways: width). Done, Escape, leaving or an outside tap the board
  hears closes it; scrolling keeps it. Opening and closing save nothing. Edge
  arrow keys step widths and heights. Every ⋯ menu offers Move, Size (1, 2, 3
  columns, Full width, Reset size: author's width, natural height) and Height
  (Natural height and three heights), plus framed cards' launch policy and
  Shown in chat (one checked item per chat control the skill supplies). In narrow
  lists the menu says widths apply when wide. A lone card has no right edge.
- **Arranging never restarts a widget.** Moving, resizing, Show all, Back or a
  change of the column count changes only where and how tall a card is painted; a
  running widget keeps its frame and its state. Keyboard focus keeps the card's
  original position until the window reloads.
- **Each card starts on its own.** Cards start together when Widgets is shown,
  each showing Running or its fault when its own start ends, so a slow widget never
  holds back the others. Leaving Widgets stops the cards that do not keep running;
  one that starts again on return keeps its last height meanwhile (its frame is a
  new document).
- **Stop holds until Start.** A running card's Stop is in its ⋯ menu. A card the
  owner stopped rests as its facade with Start on this device across reloads,
  until Start or a launch policy of Auto or Keep running starts it. A card whose
  start the page did not outlive, or whose files went away, rests the same way
  and says so in one line (Skills in the page).
- **One arrangement per installation.** Order and sizes are owner UI state
  stored on the server, the same for every window and device of the
  installation; when two windows arrange at once the last change wins. A
  size that failed to save stays on screen and says so under the list until
  a later change saves it; nothing retries on its own.
- **Beautiful Context.** Absent from Widgets by default; installing and enabling the optional
  **Beautiful Context** bundled skill shows it as an ordinary widget card for local report import
  and comparison (disabling the skill removes the card). On a supported Windows shell,
  **Open recent requests** lives in Dashboard › Logs and opens a separate local window: choose a
  familiar conversation, see the newest readable request in the offered list and optionally
  compare with the next readable earlier entry. Missing copies are named and remain selectable.
  Local file import and the example remain available; source versions and exact positions stay
  folded.

### Storage

Storage leads with **Space used by Ouroboros**, its count's age and growth
(duration and unreadable items in Details), **Refresh sizes**, the coloured bar and
five-group legend. **Cleanup** starts as a sentence; after checking, **Can be removed**
and the quieter **Selected** remain separate. One
**Remove N selected items** waits for the whole list, not for its sizes, and sends exactly
those ids; hidden rows keep their choice. Sizes not counted are said so, never as zero.
**Count sizes** counts this list alone and is optional; it holds Remove until it ends or
is stopped, and either way the list and every choice stay. A copy whose loss lies in a
folder not counted yet waits for that count. Copies not verified saved, saved groups and the
mind's stored-file proposals each have one compact, deliberately opened row,
unchecked, with loss confirmation; a proposal shows every file, its role and loss, and what
stays. Its files, row, choice and confirmation label file size and on-disk size apart; zero
is a reading, a missing one leaves the total unknown, and shared space is said to stay in
use. **Kept** names concrete causes, each item accessible on request.
An unanswered Remove/Free holds its flow; a lost POST never replays. A refused
plan offers Check again. Say what is unknown, underway or done. After Stop, show
unconfirmed exit beside observed removals. Results lead with problems; every item is reachable.
**Folders**: two columns (one on phones). Each measured place opens to its
reason, removers if any and parts. Model calls have no remover. Free disk space is
secondary, dated separately: a count never promises free space. An environment goes whole.
`Folders of deleted projects`: a read-only fold under the groups, no key, share,
headline or action. Folders sit under their place or outside the total; one row
per shared folder, nested folders join their parent. Keep five answers: not counted
yet, not measured yet, could not be read, not found, never had a folder.
Measure looks at places separately, then counts places and outside folders. First
looks appear under the bar, marked until counted: shared files in each, no sum,
and cut-short rows say not finished. Stop keeps finished results; the rest are
not measured yet. Before the places finish, keep the previous count and the list
under its own start. If saving the list failed, say a restart loses it. Counts
without disk blocks say file sizes in their block. A hung disk can delay the
start or exit after Stop; the Stop request does not wait.

### A limit's card

**A limit is one card.** Its name heads it (`Total budget`, `Consciousness, last 24 hours`), then one line holds
the spend beside the limit (`$42,088 of $42,500`) with what is left at its end (`$412 left`), then a bar of that
share in the crimson, then at most one quiet line `Not counted: …` naming what the spend cannot include (calls
without a known price with their upper bound, calls still open); `Details` and a door to the limit's own page
follow. While a monthly limit is set the first card is `This month`: under its bar one line says how long the rest
lasts and when the count starts over (`Lasts until about Dec 26. Starts over on January 1 (Europe/Moscow).`), and what
was spent in all stays in its fold, named `All time`; work its limit stopped is counted there, with what lets it go on
(`7 stopped tasks go on by themselves then, or as soon as you raise the limit above what is spent.`). Every date of the month is said in the zone the month turns in,
which is named, wherever the reader is. Until the state has said which limit rules, the card is `Spent` and names no
amount; while the days are counted for the first time the row of the monthly limit says so and takes none. Money beside a limit is written at the limit's own precision: a limit set in whole dollars reads in whole
dollars, the spend rounded up and what is left rounded down, so the two add up to the limit and the room is never
overstated; a positive amount below a dollar is said in words (`less than $1`); a limit set with cents keeps cents;
an amount that is not known is a dash, never `$0`. A task's or a call's cost keeps cents (Conversation activity
block). A row that names the limit elsewhere (Settings' Costs, Dashboard's list, Main's bar) shows the same
reading written the same way (`web/modules/costs.js`); under a monthly limit the row of the two lists says until when it
lasts. An emptied field lifts no limit: that is an act of its own
in the row's line, in its own words (`Remove the monthly limit`), there only while a limit is set.

**The month's calendar.** While a monthly limit is set Costs opens on the month (`web/modules/cost_month.js`), and all of the
cards above are its second level, `Full breakdown`, read only while it is on screen; every door or search row that names
a limit lands there on its row, and the band names the level beside its Back. In order: what is left, in the one
large size of the product, `of` the limit; how long it lasts and when it starts over; what is spent so far; Consciousness
in one row with its state, its day and the most that day can take of the month; every day with its sum. Both limits are
numbers in the text: a press turns the number into its field in place, leaving it or Enter saves, Escape gives the old
number back and only the next one closes the window, an emptied field changes nothing, `Undo` stands where the change was
made. A day is filled from below by its share of the month's dearest day; today is the crimson, the day the money runs out
the amber, days to come are white and empty. On a phone a day keeps its number and fill, and the last seven stand under
the calendar with their sums. A pressed day opens a sheet: its four largest works, Consciousness as one row and the rest
as one, adding up to the day in the words shown; a work with a place in the chat is a door to it. Weeks begin on Monday.
The zone is named here only where the month turns at another midnight than the reader's device. A past month says what was
spent and never of what limit, the month to come only its sum; calls without a price, days not yet counted, a day still
being counted and where the counting begins are each said in one quiet line. Without a monthly limit Costs is the cards
alone, with `Set a limit for each month` leading to that limit's row. On either level what stands keeps its place and
height while it is read again; the word of reading stands where it moves nothing, in a card's head or over the calendar.

## 6. Account group / row anatomy

For a repeated identity row (a connected agent account, a subagent row,
a server entry):

1. **Classification chip** — neutral pair, `--type-meta`. Only where the row's
   family is not already expressed by the group it sits in; inside a per-family
   card the chip repeats the header and is dropped.
2. **Name** — `--type-body` semibold, `--text-primary`. The one primary thing.
3. **Identity detail** (email, plan) — `--type-meta`, `--text-meta`.
4. **Status** — dot + a factual label from the status pairs. On Agents cards,
   use one short availability label; its sentence is the title, and is said
   under the head when it adds a specific pin, model or limit. Other row types
   keep the status wording their own contract requires.
5. **Meta line** — `--type-meta`, `--text-meta`, on its own line under the
   name. Quantities are stated in human words ("38% used · resets in 2h"), and
   an instant is humanized. A row never leads with a raw ISO timestamp. In
   Settings → Agents, a head says its source, then the whole rate its key
   publishes (`$4 in / $20 out per 1M tokens`, `free`; never a condition, an
   unknown or a measured review cost), wrapped, never cut; its description is a
   second line.
6. **Actions** — docked right in a slot of their own, legible at rest. An action
   rendered at secondary ink reads as disabled: its label is `--text-primary` (a
   capsule's name and an unchosen option take the secondary ink, bible principle 4).

An installed skill is a row of its column, its name, source, state and switch, that a press opens into its card: marks
and ⋯ join that line, and its purpose (two lines, folded on the shared edge only when longer, whole in Details and the
skill's sheet) and provenance run the card's width below.

**A row's words follow bible principle 7.** Its primary choices and owner actions stay
visible and a value keeps its honest form (`up to`, `Tracked:`, unknown). Accounts keeps
an explicit store failure in view, metrics under Diagnostics and exact program text under
Details.
A rule every row shares is said once for the section, an unsaved draft once by its editor,
and a checked box is not re-said beside it. A conditional line never
moves the control that caused it.

The result of an action sits in the row of its control, right after it, on a line
the row keeps for it, so a late result moves nothing: never glued under the button,
never at the far end; a row too narrow for both gives it its own line, the row's gap
apart. It ends as §4 says, and an edit in the same subject clears it.
Long content stays whole.

Rows of the same kind are equivalent: no row gets extra visual weight for
being first, default, or native. Grouping and section-level actions express
which family a row belongs to, and a section-level action (add, connect)
belongs in its group's header rather than attached to one privileged row.

**A degraded row is emphasised, not dimmed.** Lowering a whole row's opacity
greys out the sentence that reports the problem and makes its still-clickable
controls read as disabled. Tint the row with the matching `--status-*-bg`
instead, and let the status text carry the claim.

## 7. Onboarding density

Accounts is the common connection surface for subscriptions and API keys. An API key is a §6 row of its provider (the built-in Default, then keys added with Add key): name and status, a meta line naming its roles, Test, its on/off and Remove (on Default it clears the key); an OpenAI key's API strip (Chat Completions · Responses; new keys start on Responses) is what Test uses. A compatible key's consent is one `.ui-checkbox`, “Continue via the compatible API without confirmation that history is preserved”, on its page and in setup's rows alike, unticked until given (the unidentified-gateway fork the owner delegated to a multi-model council consensus, 18–19.11.2026). It is offered by the key's saved facts (a private server that named no program), by a Test refused for want of it, and while one stands — a withdrawal pending Save stays visible and reversible — to be withdrawn. Only Settings notes the dated address and key observations, risk and admission. A named program needs no consent; a public address shows neither note nor box. A fresh check withholds its request for old Ollama (give the minimum version) or no identity where Ollama was seen; consent lifts neither. Typing another address clears the box and says saved facts do not apply. Test checks the draft, saves no draft or readiness and reports its own result with any server reason (a withheld request or a pass on an unnamed server warns). A consent the launch environment holds shows as given and withdraws from here. In setup, Back keeps the box as last shown and Start saves exactly that choice (untouched, what is stored), changing no other setting. A key whose last check found Ollama, or named no program at an address where Ollama was seen, asks on its page how long the model stays loaded after a reply: a select that starts at the server's own setting, its line saying what Ollama does by default and that a longer time keeps the model's memory in use. A role names its key; keys never rotate. Open sign-in link hands off to the current desktop, browser or Telegram host, keeping the wizard; Copy is separate. An unavailable host opener reports a retryable failure; a copy fallback says it copied, never an open.
ChatGPT alone signs in by either of two ways, each one press from the other: its ordinary page, which comes back to the computer where Ouroboros runs, or a one-time code. The desktop app starts with the page. A browser, Docker and a phone start with the code, since nothing there proves the page could come back; there the press to the page says where the page works, and so does its link. The other way is offered once the engine has said which way the sign-in goes. The press withdraws the steps of the sign-in it cancels before the other starts; they come back only if that one is known to go on. The engine cannot tell a refused code from an unused one, so a shown code that signed nobody in says only that, or that it ran out, and where ChatGPT turns codes on; its page left unfinished says so too. Try again and the other way stand beside either, the engine's words behind Details; a sign-in that ended before its link or code came keeps the engine's reason in view.

**In setup a key is tried as soon as it is typed in** (owner 25.12): once its value is finished (pasted, its field
left, its API, region or plan changed, Continue pressed), never letter by letter and never for a key the install
already holds, its provider gets the one short request a Test sends. The line under the field says `Checking…`, then
`Works` or one sentence that names the cause, with Try again; it stands from the key's first letter, so nothing moves
under the press that leaves the field. Only a key the provider itself calls wrong frames its field in red and holds
Continue, whose reason is the same sentence; a press of Continue waits for an answer still out and then goes on by
itself, or returns the focus to the refused key. No network, no answer, a limit, no credits or a provider that is down
is said and lets go on, and Summary says it again in place of “configured”. “Configured” stands for access that answered
or was saved. Where the install sends a provider's key to an address of its own, or keeps that key switched off, setup asks
nothing by itself: a Test in Settings does.

Models and Agents edit assignments; connections widen choices. Wizard proposals replace only untouched roles in place; edits keep their input, focus and selection. Apply confirms Max output tokens for the displayed route. A route change keeps typed values for their original route until edited again. For an unconfirmed source, setup disables the maximum and Apply and points to Settings › Models after Start. Context window stays editable. Each role shows its choice and opens a compact Source / Model / Account row (§7 "Settings"). Setup names the role's job below it (contract note, Fallback order), never on hover. Only Settings shows `model_roles.MAIN_FOLLOW_NOTE` under Main before Save. A model suggestion and the line under a role show the catalog's
published price per 1M tokens where it states a whole one the role pays (not on Fast or Flex), never sorting or
filtering the list; an entry priced only for text off-peak says `Estimated for text, off-peak · USD only`, no
figure, except under Vision, whose calls send images; there, as under any API role without a price it pays, the
line says `Price unknown`, and an AI/ML API role with its key, listed or not, on any tier and after a catalog's read note, `Counted when AI/ML API reports a price`. The line also says the model's window in the list's words (`$4 in / $20 out per 1M
tokens · 1M window`): the one its route is sized with, else the catalog's, else none. Under a local route a line of its own says, dated, what its server showed of its chat template (the ordinary request refused and rebuilt; a template without tools, as its server states it, as Ouroboros measured it or by a tool call and its result refused: conversation only) and the one step that removes it on that kind of server (`route_notes`; no model names). In setup the catalog is the draft's own (a key typed
there lists and prices its models before any save); its limits step says Dashboard › Costs' one line:
`Not counted: …`, then `Partly counted: …` with each group's condition. Nothing forecasts a call's tokens or cost. The account is a property of that role: Auto
rotates compatible accounts and an explicit pin stays pinned. A model inherited
from Main remains visibly inherited while its account can be pinned
independently. A route typed or pasted into Model from another source starts without the previous
account and window, as choosing that source does; back on the first one they return. Fallbacks use the same row in their saved order, with adjacent
move/remove controls and the group's Add action.

Accounts has one program row per family, regardless of account count. Installed and
newest versions keep one place; operation state and Details keep another. The engine's
verdict reads “X available”, “Up to date” or “Latest unknown” (absent: a read newest only).
Update is present for newer/unknown versions only; Install for absence, when the engine allows it.
An Install press is an install, never an Update (`latest` updates a program found installed): it
reads that program once more, and only an answer naming it that still finds it absent is sent; a
press under way is rejoined as it was. Nothing updates itself. An
unavailable action or a failed install gives the engine's reason and Check again; by hand only a
verified step for the line the engine runs (OpenCode: `opencode-ai@1`), else the way out. Where the
engine cannot install an absent program, its family promises no sign-in: no Connect or Add account,
its accounts stay, and each saved account's row offers no new Sign in either — Check status (the
shared Refresh path), the Enabled toggle and Remove stay, a sign-in already running keeps its card,
and an open name-a-account face honours the same decision at its submit. When the engine reports that
Google ruled out this location for an Antigravity account (claudexor#793), that account's row says
`Signed in · Unavailable in this location` and shows Google's full sentence. Neither signing in again
nor refreshing is offered as a fix. The list
names each program of the newest answered inventory: one lacked says “Not installed where Claudexor
runs” or the reason, with one press (Install & connect for a family read without accounts, else
Install: no second account). Stopped, it says once that Connect installs a missing program first,
beside the press that starts the agent daemon (refused: the engine's words). Details holds
Check latest, paths, override, command/script evidence, vendor lines, limitations and
release notes through the host opener, keeping the app open. “Ran” appears only if
different from “Command”; show time, never an
operation id. A changed receipt can offer Return to its prior version when supported.
A nonzero installer exit can still mean Updated: retain the limitation sentence.
A package-manager updater's advice remains advice, never an automatic command.

An opened model list shows a non-option closing row per producer: “List from”
when it supplies every suggestion, otherwise the supplied subset with its source label
(e.g. “Claudexor entries supplied by Codex”), then the newest fact and Update when needed.
Every editor built on the shared chooser follows this rule. Closed
editors stay quiet; API-only lists have no such row. The wizard's Accounts step shows the
same line under a family's status, led by its program's version (“Program 0.50.0 · 0.60.0
available”, then Update), only when there is something to act on (an update, a refused update
with the engine's reason, an operation under way or the error of one the owner started) and
the newest-release read has answered; without a Details disclosure. Its silence otherwise is
intentional: an up-to-date program, an engine that is not running or a read the engine
refused say nothing there (under the rows: the list's one line), while Accounts keeps “Program X ·
Up to date”. The row names a missing program and offers Install & connect if it can be installed and
a CURRENT roster read shows no accounts or exactly one account, enabled and not refused in this
location. In the latter case the press signs in that account. A remembered row is no one's choice.
For a disabled account the line installs only. Elsewhere the saved accounts become an explicit choice:
a select names each one, the press starts exactly the account it names, and none is guessed onto it.
The answer is
remembered the moment it is given: a rebuild that replaces the step's DOM renders the account the
owner last chose, never the name an earlier paint happened to save, and an account the roster no
longer offers — removed or switched off — never has another stand in as the answer. The select lists
switched-off accounts among the choices as disabled options — visible, never used or re-enabled by
the wizard. An account refused in this location stays listed without an offer to sign in again.
When nothing usable is left to choose and the program is installed, the row's press is the ordinary
Add another, the separate explicit step to a new account, and those accounts stay listed — while the
program is missing with saved accounts and no single usable default, the row
offers no press at all (the line installs, and an unnamed Connect would create a second account). Uninstallable: the line's reason and
Check again; elsewhere the line installs it, only on a read that stands (none refused, the program
listed; else its reason and Check again). Other programs share one “More programs” line. The
owner's own unresolved press or operation is the exception: its reason and its recovery (Retry
same request, Check operation) stay through a failed read or one that finds no program, and an
Update the engine never received (not submitted) keeps its reason, in warn ink, beside Update, a
new press, while that update is still offered.
After a failed Connect that line is the offer, with no claim about
the cause (owner decision 2026-11-20). A line arriving keeps focus on the control another family
or program line held. Mouse, touch and keyboard Update
keep the list open through progress and result, then refresh its suggestions. Typed
values/carets survive; under an unlisted input its help says that a model ID the source supports can be entered.
Full evidence stays in Accounts. Flex gaps wrap facts without an orphan separator; the
version and the newest fact are one fact, joined by “ · ”, which never starts a line.

Restart Claudexor (Accounts toolbar, after Refresh) asks first in the shared confirm
dialog: its body is one sentence of fact, `Restarting Claudexor ends N runs: X of
Ouroboros, Y of other programs.`, plus any pin warning; the serving and pinned engines,
model calls in flight and the runs open under "Engine and runs". A count that could not
be read is said as unknown, never zero; a preview that changed while the dialog was open
asks again. Show stop and start separately. Follow a recovering start until ready.

Context details show the server-built sourced window line: "set in Settings"
labels a manual value; the Clear confirmation button removes the route acknowledgement.
Account changes withdraw old metadata during pending or failed catalog reads.
Unknown stays unknown. `model_roles.js` and `model_roles.css` own the shared
Settings/wizard editor.

A source is chosen, never spelled. Models roles, Available subagents (including reviewers), setup
and quota-wait offer the same grouped menu. A returned subscription appears in the open list;
keyboard focus and a tap keep their source by value as rows arrive. In order: Subscriptions · models,
API keys (one per enabled, credentialed connection, e.g. “OpenRouter” or “OpenRouter · Claude credits”,
then a disabled pointer to Accounts; a saved “(no key)”, “(off)” or “(removed)” choice stays selectable),
and Agents · sessions where supported. Main's editor alone (and a room's Model) adds `Remote engines`, each trusted
computer's own models named where they answer (`On build-box · Codex`), a disconnected one saying so, and under it
`If build-box is unreachable, Main tries: …` from its fallbacks, or that Main's next turn is refused; the confirming
sheet says the same. An agent's computer is its Engine field, never its source. A selection survives every catalog
arriving late. Each field reads suggestions from its selected source; any model id
can be typed. The composer's Model capsule searches across sources, naming each row's source; place and circle fields also use the whole list. The
stored spellings (`provider::model`, `claudexor::source=model`,
`harness=model`) are serialization authored by the editor: never required from
the owner, never a field placeholder or help-text instruction, never the
primary displayed value; the exact stored id may appear in secondary details
(Agents use Details & history). A configured-subagent reference is the one place a stored spelling
names a thing: a roster row is labelled by its handle — its route target plus
the row's own configured facets, defaults omitted — because a friendlier
stored label rots as soon as the owner re-points the row. The route identity chip names the source (API · OpenAI, API · OpenRouter · Claude credits,
Codex · model, Claude Code · agent), not the channel alone. A last-run receipt is shown
against the route that produced it: when the row's route changed since, the
line says so and names the earlier route.

Subscription model sources and agent sessions never imply each other's model
inventory. Source ids are opaque to access: the model-sources catalog alone
names the credential harness, and a record naming none binds none — but a
saved source is still presented, never judged by that: without a record its
exact known-mark entry names and draws it, any other id the generic mark
beside its own name. Saved subscription-model account pins survive catalog gaps
and unrelated saves; direct API-key models do not offer a subscription-account
pin. Catalog entries are suggestions, not account-specific entitlement or
context evidence. Changing a model or account never changes the delivery kind:
an API catalog row keeps its explicit Native or Packet choice regardless of its
subagent id, while a session row retrieves with its native tools. Session Access
uses the catalog's existing select: Full system access (default), Workspace write,
or Read only. Writable reviewers check worktrees; their outputs remain
evidence without product integration. Access never changes delivery. Catalog refreshes
preserve the edited value, caret, focus, selection and scroll position, assigning no model. Returning to a
reviewer's previous source restores that source's model/account draft; a new
source starts without another source's pin.

The seven wizard steps are Accounts, Models, Choose access, Consciousness, Skills, Review limits, Summary;
Consciousness and Skills only where setup offers them. Codex is the
recommended start without an API key; other connections name their capability.
Signed in reports authentication, not execution, independently of model-source and suggestion reads. Accounts names pending, failed or partial reads and offers a
contextual Retry that keeps the fields. Accounts that could not be read are said once, above the rows, with Try again beside it;
an engine nobody has started, or one still starting, failed no read and offers none. Connected accounts the engine names as agents only read
what they can run and what Ouroboros itself still needs beside Continue, and a healthy read then has
no Retry. A known model source allows
Continue and manual model entry even when its inventory or automatic suggestions
cannot be read; an unknown source explains why not. With a subscription Main,
untouched Light follows Main or takes a model from that subscription's catalog,
and a Vision only the key proposed leaves until Main is back on it; Safety
inherits Light unless set separately. An API key alone adds no Fallback.
Start keeps saved roles a client omits, including empty values.

Review & start computes the skipped model and reviewer steps before showing
Summary. An untouched role may take a proposal there; a role the owner keeps, a
cleared one included, is never proposed over, and a kept Main without access
holds up neither Accounts nor Review & start: Models and Start say what it still
needs. If a program lists no usable models, one row under Subscriptions and
wherever the team appears names each cause with its programs, Try again first,
then Continue without them by name when possible, technical reasons under
Details. A refused Start shows the same choice. A second row names omissions
through Summary and lets the owner undo them. Skip agent defaults on Summary
covers every program. Both choices keep sign-ins, say whose Reviewer marks
were removed from an edited list and reveal the resulting assignments before
a separate Start. Later edits stand. A session or subscription reviewer's row
names the computer and account (pin or Auto). Key and local rows name neither.
Summary leads with the first hour's choices, one row each in the rail's
order: connections, Main by source and model (a pinned account too), Access, Consciousness where offered, Skills with
Change, the limits; where a first state is to come its copy says Start also begins the first conversation. One
«Models, agents and reviewers» disclosure names exactly the assignments the one atomic Finish saves, each role
whole, including deep self-review; it opens itself only when a note under the card starts asking to check them.
Reviewers remain editable with the same controls as Settings. A subscription-only Budget step leads with quota/reset facts and keeps
optional API limits collapsed. "No API key" promises neither free work nor enabled credits.
Budget and Summary explain Auto: included quota, then supported and permitted Codex credits
for the same model, then Fallback if set and a reset wait. Kimi keeps its own wording.

Consciousness is its own step only before a first state exists, on a new data root or after an owner Reset (owner
decision 2026-11-20): one large switch of the wizard's two choices, its positions in Dashboard › Consciousness
words, starting on. Where any state exists the step is absent,
whatever the state says: setup never changes it, so clicking through lifts no owner or Panic stop, and Dashboard ›
Consciousness is the place to change it. Its copy asks what Ouroboros does while the owner is away and says Start
begins the first conversation in either position (owner 2026-11-21); each choice answers under its name: Off works
only on what was asked, connected places heard, not answered; On also wakes within the allowance, even before the
first reply, and answers in places made Active (Advises: its words wait). Beneath, under «While it's on», in meta
size, what it runs under now: the autonomy, the allowance (on a subscription alone, with the quota its wakes use:
said once, together) and the own-task limit; then where to change it later. Review & start lands on it; its Continue goes on
(Skills, then Summary). The choice rides the one save: no command, no row in Main. Summary labels the
model row Consciousness model, so it does not read as this choice.

Skills is its own step after Consciousness (owner 2026-11-21: «показать что есть много крутых скилов анимированным
списком, но юзер может поснимать галочки», which revises his 4A of 2026-10-17, a Summary row), offered only where Finish
honors its ticks: a data root whose starter list never ran. Elsewhere the step is absent and Extensions › Skills is where
skills change, so no tick is shown that Finish would ignore: Summary's Skills row says «Add or remove them in Extensions
› Skills» and keeps the hub's trust sentence with its choices per source, which Finish still applies. It is a list, not cards (his «слишком крупные карточки»
of the same day): one row per skill with no surface of its own, its box, its human title and, muted on one line with
it, what it gives (an author's longer description falls back there) and, quieter, what it lacks in a few words (the
catalog's mark: «· Gemini key», else «· needs setup»), whose whole sentence a screen reader hears instead. The catalog's
pitches are written to keep each row on one line at 980 px; where the step is narrower than 35rem (a phone) every row
takes two, the title and then what it gives with its mark, one rhythm instead of breaks mid-sentence, never cut. The
groups, by category with built-ins first (his 7A of 2026-10-17), flow down two columns where each keeps 400px, each
group whole in its column, and one column below that and on a phone; a group's head is its name only, and categories
of a single skill close the list together as «More». Recommended skills are ticked where the host can confirm them
(voice: its matching key); explicit ticks and unticks stay. Inside a group what works at once leads, recommended first, and what
needs a key or an account comes last; the hub's category order stays. Tick all and Untick all head the list; an empty choice
installs nothing. Under the list one muted line counts the catalog's other skills, «24 more skills in the catalog,
after start» (his 4A of 2026-11-21), from the sources already read; while none is read there is no line. Where the
hub's skills come from and how they install is one small sentence under the list (Official
skills from the hub without a review, the community's reviewed first), its two choices per source behind it in
Settings' words. What is still being read stands under the list too, where the hub's skills join it, so their arrival
moves no row; a refresh keeps the ticks, focus and the row being read. A tick stays bound to the source its row
showed. If a refresh or Start finds a different source, clear just that tick. Explain on its row in the warning's ink:
«The source for this skill changed. Tick it again to install it.» All other choices stay. Entering the step, the rows arrive once in a
short sequence, the owner's «анимированный список»: each comes on `--motion-open` by position and opacity, a 30 ms beat
after the one above it in its own column, so both columns start at once and build at one pace, 700 ms in all; the
boxes answer from the first frame, a repaint or the hub's late list never plays it again, and reduced motion shows the
list as it ends. Review & start passes it. Nothing installs before Start.

A skill that declares a connection card stands first in the step as that card (the Telegram skill's «Phone via
Telegram»; owner 2026-11-21, 3A: the QR right in the wizard), its box the skill's tick, with Connect. Open, it shows the
skill's own steps to get a token, the token field under the last of them (which says what to paste) and, once the
host's identity check names the account, a QR of the skill's link with a one-time code made in the page, the account's
@name, the skill's hint and note (Telegram: scan, press Start; finishing setup now is fine), the same link for this
device and the skill's options (Telegram's «Send results and errors of work here», on for a new connection). On a phone
the Check button sits under the field. The QR is drawn on the device by
the vendored encoder, dark on a white square in both themes, and holds the link alone, never the token; an edit of
the checked token takes that QR and its words off at once, the field untouched. A failed check
says only its own cause («Could not reach Telegram from here, so there is no QR code», «Telegram did not accept this
token»; only the service's refusal says it did not accept), a draft that is no token (a space or line break inside,
more than 512 characters) says so in the page's own words and is never checked, and none blocks Continue or Finish; a
refused token or a non-token is not saved, an unchecked one is, alone. The code is made once per card and goes out only
with the QR and the link that show it: Finish saves the token, and once the QR was drawn the code and the options go
to the skill once it runs, never into Settings; without it no code is armed and the skill's own rule for a bot with
no code applies (Telegram: the first person to write becomes its owner). Where the
install grants skills nothing on its own, the card's outcome line reads «Telegram starts after you allow it in
Extensions» instead of the skill's note, since nothing in the card allows it. Summary
shows the card's row when a token will be saved; it names the account only once the page painted its QR (a check that
answers after the card was hidden or the step left arms no code and says «Token checked · QR not shown yet»). The
card's words, steps, link and options are the skill's declaration: nothing in the step is a service's own. Being a
built-in's, they translate as the catalog's words do; words composed with a name (the service, the account) go
through the composed seam, and an account's @name and the token stay as they are.

The first-run wizard is compact; the step rail alone says which step this is. It names each step by one short word
(`railTitle`), so seven pills keep one line where the window allows; a phone's rail shows the current pill alone, its
number of all and its name, never a clipped neighbour. An
ordinary Accounts state, blank or connected, and the Consciousness step fit a 980×752 client viewport
with every row, the limits warning and Continue in view: subscriptions
are equal rows, two columns where they fit, the warning under them in every state,
before any connection. A narrow or short window, expanded keys, a sign-in or a long
error may scroll; Continue, Back and the reason stay on the bottom edge, and focus
stops clear of them. On Windows the desktop's one window opens no larger than its
screen's working area, so that edge is on screen.

- Step title `--type-page`; card titles `--type-section`; field labels and
  notes `--type-meta`. No display size above `--type-page`.
- A short or narrow window drops ornament (the slogan, the rail's sub-labels), never
  the words a choice or a field is made by and never the size of type. The footer's
  aside leaves only a narrow window, where the pinned footer would take the step's
  lines; a warning it carries (a save whose answer was lost) stays. A line that changes no choice is deleted, not hidden; a taller step scrolls
  under the pinned footer.
- Field labels are sentence case at meta ink: a step shows a dozen at once to
  get one value typed, not to present a grid of headings.

### Settings

**A row is a question with its current answer, and a setting has one row** (§6); its one line says what it
means and what a change did, and a paragraph waits behind `More`; before its value is first read the line says
Reading… (Could not be read after a failed read) and the control waits. Settings is a section with pages (§10): its
list is search, Ouroboros's card and groups of navigation rows (§10), each a page's name over its current answer;
the list and an open page stand together, and a page is always open, Models the first time and later the last
one. A row opens its page or is a door: what lives elsewhere (Main's composer) shows its value here and leads there
with ↗; its accessible name names the destination. Costs, Consciousness, Evolution, Updates and Storage open under the
list that chose them: their fields and live state are one page in both places. A list of entries (agents, MCP servers, keys, fallbacks)
is heads: a press opens the entry's page, Add an unsaved one. The card speaks in Ouroboros's voice: what it has
read that waits for the owner here, each with its one action; a fact it has not read is said by the row it concerns,
never on the card.

**An MCP server that does not work says so with its cause and one button**, alike on the card, on top of Extensions and of its
service's page, first on its own page and on its line of the list; Extensions' row in Settings names it before its counts
(`Slack stopped`) and wears the owner's mark. The cause, in plain words, chooses the button: `Reconnect` when it did not
answer or its list failed (it is asked for its tools again), `Sign in again` when its sign-in ended (`Sign in` for the
first one), `Open` when something has to be corrected, which its own page does not repeat. `Reconnect` is answered in the
same line: that the server is asked, why it did not help, with the button kept, or `Slack answers again` with the count
that list returned, and that only when the server itself gave its list; the first status that says something newer ends
these words. Beside unsaved changes the page offers no `Reconnect` and says to save them first: a Save has it asked. A
sign-in step is answered in the page's sign-in row. A failed list keeps the last tools, so none is said to be lost; their
count, times and codes stay among the page's facts, raw errors behind Details. A server that answers with something
missing from its list is a fact without the mark (`1 failing`), since no press mends it.

**A current choice is its role and its value.** A role that holds one choice (Main model) is a card whose head
names the role and what it does, then one door row: the value in the primary ink at the title size, under it the
mark of its source and `Source · how it pays`, and a chevron; one line under the row says what a change does to
running work. The source's mark is its one picture: no tile, globe or glyph of its own stands beside the value. A
role of a list (Other work) is a row: its name over what it does, its value at the end.

**No page-wide Save, no page draft.** Switches (even in lists), strips and choices write on press; text on blur;
Escape drops it. Show `Saved`, and for non-secrets the prior value and `Undo`. Repeat Remove's warning of a copy
elsewhere even after a lost reply. Name delays as the server does: next model call or wake, new tasks (and next
owned Claudexor start), app or local model restart. Pending restart shows both values. Refusal keeps text and
says why. Ask before raising Access, lowering Safety, opening to the network, enabling automatic grants,
updating the local runtime past the verified version or removing. Multi-field editors, whole lists (§5 “List
editors”) and Your rules keep their own Save.

**Claudexor engines** (a Settings page beside Accounts and keys): an engine runs Claude Code, Codex,
Cursor and subscription models with its own computer's sign-ins; models paid by key use none and are called from this
computer. Add engine stands in its list's head. This computer (`Built-in` with its engine's state as Accounts reads it),
each saved server engine (one server glyph; `Ready · accounts for Claude Code and Codex`) and the engines not built
(`Claudexor app`, `Your other Ouroboros`, a `Soon` chip, secondary ink, no door) are heads. `Ready` means Check found
the engine fit for sessions, not just a tunnel (`Connected`) or a switched-off engine (`Off`). An enabled account is not a verified login. `Default engine for agents` is a separate strip under the order sentence, `Who
decides where it runs: a request in chat first, then the agent, then Settings.`, which an agent's `Engine` field under Source repeats. Its Save applies the form and engine together or keeps both as a draft on refusal.
Add engine checks a host from ~/.ssh/config or user@host: the connection, the engine and whether it keeps a deadline
by stopping the session's Linux cgroup (else it refuses and names why), the accounts there; an empty server offers
`Install Claudexor` under what Claudexor's own preflight read (address, machine, system user, version, folder),
one press without admin rights, then Check. Only a Linux runtime with the default home and no running engine gets
a start command. Check before sign-in; unread stays unknown. An interrupted install reports known facts and offers Check again.
Then `What a session there receives` with its recipient as Check proved it (user@host and the engine's store), `I
trust <name> with this`, a test session, and `Add engine` once it answered; the trust is bound to that store and
covers agents' sessions: their memory can include other rooms', and the card says that Main, a room's or a work's own
model and following roles send there only with their own confirmation. Its page shows `Accepts new sessions`, state with
Check, Accounts, `What goes there` (review and confirm already routed, unconfirmed Main and following roles), connection
fields, Disconnect and Remove. Choose a trusted engine's interval for new sessions (15 min, 1, 2 or 4 h) on press.
Keep the save across navigation. On timeout warn that it can still land. On conflict, reread; keep edits to a replaced
destination apart until `Discard changes`.
Explain that remote work and charges can continue that long from the last renewal, even after a Stop or Panic here
(`web/modules/settings_engine_connections.js`, `silent_period.js`, `settings_computers.js`).

**What goes to a server engine** (`web/modules/recipient_disclosure.js`; rules: `ouroboros/remote_recipients.py`) is
said before it is saved, in the server's own words, never a guess of the page, and only what this change starts
sending. Each recipient is a head (label · user@host · engine home), `Provider there: <source>` and `Engine store
…xxxxxx`, a native disclosure that shows the whole store ID; then one line per thing that starts going there (Main
with the rooms that follow it now, a role with no model of its own, a room, this work's role or its checks) and what
it carries. Main's `Change Main` sheet carries it under the route's facts; elsewhere the shared confirm dialog (`What
goes to a server engine`) asks: a room's pick, a work card's model and a wait card's switch (`Confirm and switch`),
the first-run Start, a Settings save, a trust, a role returning to following Main. When Safety's checks would move
there, `Where Safety checks actions` offers `Keep the checker it has now · <model>` and `Send its checks there too`,
each only where it is open (else disabled, its reason under it), with what is known of that checker (set here,
missing, or unknown); a checker on a server stays only while its checks are confirmed there, and Main's sheet saves
`Send` through Safety's own owner settings. With neither open the dialog only explains and OK saves nothing.
Media sharing in those existing choices opens the same confirmation for adding or removing audio, PDF and video for the selected scope.
Confirming saves the change and its consent in one write; Cancel changes nothing and accepts nothing; a composition that
changed meanwhile is shown again and never sent on unasked. A room's sheet says before the pick, under its head when a
server engine is connected, `On a server engine, this work's context can include other rooms' memory; checks of other
rooms stay where they are.`; its confirmation names that room alone, and a new room begins without one.

**More and Advanced.** A page's rare rows fold under one `More` that names what it holds; what an install rarely
changes is Host computer › Advanced. One word names one thing on a page. Search (the one search field, §3) is literal
over names, old names and keys and ends by handing the words to Ouroboros as a draft in Main; an address no page
registers opens the list with its word searched.

**`By my rules` lets the owner's own words choose which model leads each new task in a chat** (words,
write and states: `web/modules/model_routing.js`; pages: `settings_model_rules.js`). Settings › Models gives the
rules and each skill's tool model a door whose value turns amber when the owner needs to act. One Save binds the
owner's words, allowed leads and their default, and the model the skill may ask. Code, model calls paid by the task,
or both can decide. Abstention uses the default. If the budget bars that choice or routing fails, use the chat's
usual model (local only when required). Missing consent withholds a new start or the live work's next send.
What keeps a saved part from applying stands over its form with the press that answers it (Confirm sends what is
saved, never the draft). A draft keeps its words through fresh state, says beside it a change made elsewhere and never
resends a Save whose answer was lost. The shared dialog names each destination, then separates the router, lead and
ordinary-tool roles and their data. Models reached directly are named by their source. An original video, audio or PDF
for a new task needs a model chosen by name in the chat, even when removed rules leave the chat showing its fallback.

**In a chat the rules are one more choice.** The Model sheet offers them under `Main` with their own mark and facts,
and with `Edit` in the Pin's cell once they are saved. Pressed, ready rules are saved for the room as the sheet showed
them and, like a pick of another model, make the next eligible message a new task; a refusal keeps the room's choice and
typed words and says why. If unset, `Save and use` binds that chat's next task as soon as its own choice is confirmed,
without waiting for the hidden chat to read Settings again. A settings read arms nothing. The closed capsule names
neither a model nor a recipient for an original. Ordinary tiers apply to the chosen lead; selecting rules clears the
chat's Ultrafast for new work. Pending confirmation or unreadable rules keep the capsule amber and withhold new work.
A new room copies only the ordinary choice; removing rules returns future work to that choice.

## 8. Author freedom

An extension may use the optional shared buttons, fields and status functions
inside its own module or route-iframe page, override them, or design a completely
independent interface. `.ouro-ui` supplies font and native dark-control context;
the named classes opt controls into the recipes, with no page-wide reset.
The kit reads the installed source at a new mount; retained frames keep the styling
they loaded. A module may opt into the existing `OuroborosWidget.onTheme` signal
and apply its own `data-theme` rules, but the kit introduces no theme polling,
forced remount or mandatory visual conformance. Author layout, validation, operations and loading feedback remain
author-owned; the small source recipes are in `docs/examples/author_ui_kit/`.

---

## 9. Notifications

This section is the ONE canonical statement of when Ouroboros pulls the owner
back to the interface. `docs/DEVELOPMENT.md` points here and adds only
engineering rules; no second policy list may exist.

**Meaning.** A notification means *come back, there is something here for you* —
never *look, I am still working*. It exists so the owner can leave the window
and still be reached by a question or a finished task.

**Startup & background.** Sign-in startup is opt-in and names the host computer, also in remote clients. OS registration is truth, never a saved-settings guess: another copy, OS-disabled entry and unavailable build remain visible. Automatic startup preserves Panic and saved pauses; an explicit owner start releases Panic. *Keep running when the window is closed* is also opt-in, stored on the host. First close asks once whether to keep tasks, schedules and Telegram running; its answer sets the switch, dismissal quits. macOS uses Keep running/Quit; Windows uses standard OK/Cancel and explains which keeps running. Closing with background on hides only behind a live indicator, so a hidden process always has a visible way back; otherwise it quits. Windows keeps one icon even with background/notifications off: after runtime and PID-lock/automatic-start checks, before Git/bootstrap. macOS shows its menu-bar item and Dock while background is on. The menu names starting, confirmed work, errors, unconfirmed activity or no answer; it offers Open, Panic and Quit. Early Panic stops installation work, including the retained daemon, and persists the stop marker; failed stops/writes are disclosed. Quit, Cmd+Q and sign-out quit unasked. Automatic start hides only with both switches on and a live indicator; opening during boot shows the window. There is no separate start-minimized setting. Linux says background is unavailable and closes to quit. Android retains automatic boot by default with Panic preservation. This card leads Host computer; browser/Docker hosts explain it without offering unsupported controls. Unavailable controls explain why in meta ink, without a warning dot; duplicate reasons appear once after both. Changeable states use warning; failed reads/writes use error.

Panic sends immediately, without confirmation or an ordinary chat bubble. Acceptance clears only unchanged sent command text; unknown/refused delivery keeps it. Newer edits, reply and attachments stay. Desktop uses its independent stop bridge, also while the socket reconnects: no veil covers the app or its Panic. Browser uses its captured socket, never a queue/reconnect. Missing acceptance says “Panic was not confirmed”, pointing desktop to its tray/menu bar and browser to the host computer.

**Telegram completion messages are separate from these client alerts.** The
existing completion toggle Off suppresses every additional terminal line, failures
included; On sends endings, naming material problems before review provenance.
An otherwise finished task with only technical caveats says *finished*, without
a warning or success icon, and points to review and verification details in the
app. It never claims approval. Missing promised output, unresolved work, delivery
uncertainty and unmet or unknown review obligations remain material. This phone
projection never shortens full card reasons or rewrites outcomes. The status-only
Main mirror follows the toggle too, but preserved intermediate content does not.
Ordinary replies, files and questions remain independent. Telegram's Silent Mode sends replies, the final answer and progress, the host's typed technical notes included, without sound and never merges authored messages: only a progress note replaces the one before it, and questions, files, problems (a typed incident among them) and a reply that waits for the owner keep their sound (owner decision 27.10: keep every message, muted). An answer to a question card, tapped or written, is confirmed in that card by the host's record and delivery; only a conflict, an error or a card that could not be updated adds a message (owner decision 27.10: the card confirms, a message says only a problem). A refused request is told once, replying to the owner's message: its target and the host's reason, then any choice of target and the files not attached. Telegram shows the web's System row for it only when no acknowledgement carried the reason; that row answers the owner's message, or none, never the origin of the task it names. An accepted request stays silent. Unrecoverable old mirrors keep their text rather than guessing it is status-only. Channels are not deduplicated.

**Telegram typing means a reply is being prepared for that chat.** It is a
native header cue, not a notification. While a reply the owner asked for is
actively prepared and would reach a Telegram chat under the current mirror
settings (Main and Project replies included), the bridge renews Telegram's
typing action there, once per chat however many tasks back it, every few
seconds at most. Ouroboros's own model and tool work counts; while that work
waits, what it waits on counts when it works: a subagent's own work, a delegated
run the host currently observes running, or a review seat not waiting for model
access. A running run's provider retry inside its engine carries no fact, so it
reads as running. An intermediate message does not end the cue, and work
resuming after a wait brings it back with no new start. By itself a question
waiting for the owner, a wait for model access or for a lost connection to it, a
timer- or mail-only wait, a
run queued or paused on its own question, Pause or Stop now renews nothing; a
handed-off answer stops the subagents too, and background work nobody asked for
and unknown state never count. The chat has no card to say why it fell silent, so
a reply asked for in Telegram says there, and only there, what it waits for (a
quota and its reset, a sign-in, a connection, an engine) and what the owner can
do: at once when it needs the owner or is to last a minute or more, else after a
minute. In a wait already told, a new step is said at once, another cause or a
later reset once it has lasted a minute, or at once before an outage's long pause;
and once that the model answers. Only the owner's private chat names the account
to sign in to. An action sent as the answer leaves may land after it, and Telegram
may show it for five seconds; no message, card, percentage or Stop button is added.

**When the client runs.** Notifications are a property of a running client, and
there is no push channel. On the desktop the Telegram bridge runs inside the same
server, so it reaches the owner while the window is closed only in background
mode; quitting ends it together with the server.

**Focus does not suppress, and neither does a closed room.** While a category is
on, its event notifies whether or not the window has focus and whether or not
the relevant chat is open. A Project's question reaches the owner even when that
Project was never opened in this session — which is the whole point, and the
reason the subscription belongs to the client rather than to a room. That is
deliberate: we measure how it feels before adding exceptions.

**Two authorities, one surface.** Every category is one of two kinds:

| Category | Kind | What decides |
|---|---|---|
| A question or decision is waiting | required | a confirmed lifecycle fact: the question carries a positive wait |
| A task finished or stopped | required | a positive typed terminal fact on a ROOT task |
| Messages Ouroboros sends while working | LLM-first | Ouroboros chose to speak outside the turn's answer (a proactive message in its room or as a Main notice, or an optional question) |
| A note Ouroboros left for this moment, a granted skill's notice, or the Safety Supervisor's notice (same toggle) | LLM-first; owner grant | when it wrote the note, Ouroboros chose to leave these words for this time; a skill speaks only under the owner's `notify_owner` grant; the Supervisor speaks only when a re-issue goes ahead over a DANGEROUS reading or a flag it marked as one the owner would stop; the host only shows the signed `reminder`/`skill_notice`/`safety_notice` row |
| Ordinary replies in Main | separate toggle | an ordinary finished reply in the Main thread |

*Required* means the application asks for delivery from its own state rather
than relying on the model to remember, not that delivery overrides system
permission or platform limits. The separate soft fallback tone's Focus limitation
is stated below.

*LLM-first* costs no extra model call and needs no new host field: the signal is
that Ouroboros already chose to speak outside its answer
(`send_user_message`) or to ask something optional. The decision to send is the
mind's; the client only carries it. The tool contract asks for such a message at
the START of long work as well, so this category means "Ouroboros said something
while working", not that it weighed whether to interrupt you. Judge it by use and
turn it off if it is too chatty.

**What never notifies.** Progress, a transient failure, one tool's error and a
reviewer's finding are not notifications; they stay in the transcript. A child
task never notifies the owner: it escalates to its parent, and only the parent's
own message or the root's terminal can ring, and a run that finished quietly
(`quiet_effective`) does not, unless it publishes a host notice. Machine partitions — the hidden
chat and agent-to-agent traffic — never reach a banner. A Project's room
notifies once this client knows it: a frame from a room it has not learned yet
has the page read its state once and is then tried again. Any other ordinary
conversation, including one arriving over an external transport, is treated as
the owner's exactly as the Main thread itself treats it.

**A terminal is not always an ending.** An update or restart teardown reports a
task as interrupted and then requeues it: no finished task, no notification, so
its real completion still can.

**One ending, one notification.** An ordinary reply and the terminal of the same
task are one event, as are a finished task's several wire shapes: whichever
arrives first rings, and the others collapse.

**System notifications first.** Where the desktop app offers them, an alert is
handed to the operating system's own notifications: sent even while the window
is in front, titled with the kind of event, sounding with the system's own sound,
and kept where that system keeps notifications. The system taking it is not a
promise that anyone saw a banner: its notification settings, Focus and Do Not
Disturb still decide. macOS uses `UNUserNotificationCenter`, whose one permission
question is asked only from the owner's gesture — switching notifications on, or
Test — never by an alert, which falls back while the question is unasked; Windows
shows a balloon on Ouroboros's one notification-area icon, presented as a system
notification on Windows 10/11. The installed app shares its Start shortcut's
identity; a portable copy's handoff can show as Python in the taskbar. Handoff
removes the old tray icon first; a crash can leave a gap or Explorer ghost.
Linux uses freedesktop notifications where available.
Not yet allowed, denied, unavailable or failed is a typed
answer, never silence (an error the system returns instead of asking is that
error, not a denial): that alert falls back to the browser banner or the in-app
toast. One the system took without answering in time may still appear, so
nothing else is shown; its click opens the newest accepted source on that icon.
A window without the system-notification method falls back; Settings names that
missing method, without inferring the app's age or an update remedy.
Android's host keeps its own channel for its own service; its page has no system
notifications and says so.

**One sound.** A system or browser notification owns its sound and volume; the
page adds none beside it. Before native dispatch the page refreshes system
permission, then rechecks its own current choices. A submitted notification does
not prove permission: macOS may accept a request it will suppress. Unknown
delivery may still appear and gets no fallback.
Only a definite failed hand-off, followed by a fresh positive system permission
and sound-setting read, may use the soft app tone when no banner or other sound
was shown. Explicit denial, unasked or unknown permission stays quiet; a cached
grant cannot overturn a refusal. The app tone has its own volume and **may not
follow Focus / Do Not Disturb**. Neither the old Glass sound nor the launcher's
standalone beep is a fallback.

Sound off requests silent delivery, including Windows' `NIIF_NOSOUND` balloon.
Every page-controlled dispatch rechecks current notifications, category and Sound
choices after any wait; a silent decision never becomes audible, and a pending
tone cannot become louder. Already handed-off effects cannot be recalled.
A legacy launcher with only `request_attention` keeps its silent window cue.
One with `notify_owner` but no system-notification method is never asked: its
hidden-window balloon may sound despite mute. It keeps the browser banner or
toast, without the launcher's balloon, Dock mark or window raise.

**Each open window is its own client.** Settings, permission and the
duplicate-collapsing that keeps one event to one notification all belong to one
running page. Two windows of the same device — the desktop shell and a browser
tab — are two clients and can each notify for the same event.

**Click goes to the source.** A notification opens the question or the result it
is about (a toast: Open) — the Project room and the exact question when it
has one, otherwise the conversation. Project identity comes from the full registry, including rooms
outside the sidebar. An unavailable destination leaves the view in place and says
so. A Main-transport notice opens Main, including Telegram; numeric addresses
never imply a Project. A system notification first opens the window, hidden or not,
then the same source. No reply is composed from the banner. Windows names no balloon
in a click (owner decision: one icon), so any balloon click, an older entry in
Windows' list included, opens the newest balloon's source; when that is the
fallback banner the indicator shows for a hidden window (no system
notification shown), the click opens the window as it was left, no navigation.

**Content is private by default.** Only the kind of event shows until the
owner turns message text on: a banner can appear on a shared screen. With it on,
a finished task says its work's name and outcome word (`Release notes · Done
with warnings`) on either wire shape, the word alone without a name, then the
cause its record holds (`Stopped: <cause>`), never the host sentence with its
task id; Telegram's completion line names the work alike, its short id only
when it has no name.

**Deliberately absent.** No numeric badge, repeated reminder, inline reply,
Telegram escalation or attention after quitting. A current desktop launcher may
raise a visible window as fallback, without its own sound. A deliberately hidden
window is never raised by an alert: Windows may show a silent indicator banner,
macOS marks and bounces the Dock icon; the indicator or Dock opens the window.
With browser notifications allowed, the page asks this bridge first because a
browser click cannot unhide the window. A visible window keeps the browser banner.
Attention cues prove no system delivery.

**Settings.** The controls are **Settings → Notifications**, stored per address: the desktop window and each browser keep their
own, another port starts from the defaults, and nothing reaches the server. Under Sound,
**App tone volume** controls only the app tone, never system volume. Automatic
fallback requires a client that can report positive system permission and sound
settings (currently macOS); elsewhere the control affects Preview only. Moving
it is silent; **Preview tone** explicitly plays the chosen tone, even without
notification permission, but not with Sound or notifications off. A test
button shows what this system actually does with a notification, a denied
permission included, and in the desktop app it is the
gesture that lets the system ask. The status line names the surface this client
is using — the system's notifications, a browser banner or the in-app toast —
keeps the system's permission apart from what became of the last alert (taken,
unconfirmed or fallen back), and names a missing desktop method without
prescribing an update or reinstall.

**Known limits:**

- A task retried under the same id has one conclusion as far as notifications
  are concerned; a second terminal for that id stays quiet.
- Duplicate collapsing is bounded (the oldest keys are forgotten after a very
  large number of events in one session), so a frame for a long-past event
  could ring again.
- A child task is recognised from the delegation facts its traffic carries (its
  declared lineage, or the executor enrichment on its own terminal). Nothing on
  the wire declares a task to BE a root, so a task with no such fact is treated
  as one: requiring proof of root-ness would silence every finished task. The
  narrow residual is a child that carries no delegation fact at all and whose
  first observed frame is its terminal — it would notify once.
- An event that happens while the socket is down never rings: reconnect replays
  history, and history is deliberately silent.
- On Windows a balloon stays in Windows' list at most until the app quits;
  nothing is shown again. An exit removes the icon within a bounded wait: a
  shell that does not confirm in time can leave it until the pointer passes,
  and an updated launcher's own icon can briefly appear beside it.
- An alert the system took without confirming in time can stay unseen: it is
  not repeated in the app, and Settings says so. On Linux its click cannot open
  the source, because the server's id for it never came back.
- A system notification clicked after its page reloaded only opens the window:
  click targets live as long as the page that sent them, with no stored ledger.
- What a system notification looks like is the system's choice: macOS's style
  for Ouroboros (banners, alerts or none), Focus and Do Not Disturb, Windows'
  notification settings, and a Linux server's optional actions (without them a
  click cannot open the source) and sound (without it the alert is silent);
  Settings names what that server lacks.

## 10. Shell

One interface serves the desktop window, browsers, phones and the Telegram Mini
App. The phone layout is the same elements arranged by one rule, never a second
set of screens, so a page added for the desktop works on a phone without phone
code of its own.

### One layout switch

The shell has two layouts: *docked*, when the window is at
least 720 px wide, with the navigation column beside the content, and *stack*,
narrower, where the column becomes a drawer. `html[data-layout]` carries the
choice, set before first paint from the one constant `web/theme.js` exposes and
`web/modules/layout.js` reads; shell rules key off the attribute, components adapt
to their own box with container queries, and no page adds a width breakpoint of
its own. The surface fact sent with a message reads the same switch. On docked
with a mouse or a trackpad, the Project panel lies beside Main at its own width
over the dimmed room; its handle resizes it apart from the sidebar's, and it is
never wider than the content area.

### The primary input

The primary input is the switch's one other fact, written with it before
first paint as `html[data-pointer="coarse"|"fine"]` from one `(pointer: coarse)`
query; the shell reads it through the same door. It never moves the columns; it
decides how a room over Main sits. Where the primary input is a finger (a tablet,
a phone held sideways, a Mini App on a tablet) a docked Project takes the whole
content column in Main's place, dressed as the phone's room: no scrim to tap by
mistake (while it leaves, a clear one holds the column), no shadow or edge over the sidebar, which stays beside it and live, no
width handle of its own (it fills the column), and the same bar with its ×. A
desk with a mouse or a trackpad keeps the panel beside Main.

### Resizing

A drag writes the box's width once per frame. The column, dimmed room and
panel follow by layout; a docked RTL Project bar clears the Mac lights
throughout. Release stores the width once.
While a feed's width keeps moving (a drag, a live window resize), the rows far
from the screen keep the size they were last laid out at and only the rows near
it are laid out again; once the width holds, every row is laid out at the new
width and the passage being read stays where it was. A single change of width (a
window jump, a layout switch) is laid out at once.

### One spine of depth

The sidebar lists destinations: rooms (Main and the Projects) and its rail's sections. A section's pages are the
second level and a level inside a page the third; a wide window keeps the sidebar and a section's list beside the
open page, a phone shows one level at a time with one leading control (Ouroboros's picture at a room or a
section's list, Back on a page) and no second header row. In the shell's words a place is Presence's (§5 "Circles
and Add"); a destination is a room or a section.

### Navigation

Destinations come from one registry (`web/modules/pages.js`): it renders the navigation rows, names the titles and
feeds the shell gate, so a new page is a registry row and its module, checked at phone widths with no further work.
The column reads from the top: Find a project, with + (New project) at the end of its row, the column's first row:
on a Mac the traffic lights' row, past the lights where that row has room for it; in the drawer beside its ×. Then Ouroboros's card, which is Main (its picture, with one 7 px amber dot on its rim
while a Project in the list waits for the owner, the card's words for readers saying so, its name with a quiet `Main Chat`,
Main's count and its room's mark on the rows' end line, and under them what Main is doing now, nothing while it rests;
on a narrow card the work takes `Main Chat`'s place, keeping that label for readers and the height at two lines), in the
Ouroboros voice: the strong crimson while Main is where you are, else the voice's calm note tint; then the Projects,
the column's only scroller, down to the version
(no heading, collapse or unread total). Outside the column, at its start, the rail (the room or the drawer's column
gives its width): Circles, Files and Widgets at its top, Dashboard and Settings at its foot, each a glyph whose word
is its accessible name, chosen in the strong crimson. The version is the column's foot line under the Projects, a
rail row tall so its centre is Settings', in the meta ink, the number on the Project names' line, the
Update indicator (§4) ending it, and the update check (no Check button): beside it the check's
glyph turns as it checks, its answer a tick or a warning in that glyph's place, a failure's reason its tooltip and
description (on touch Updates' check); the Update indicator (§4) or an install with no check leaves it plain. A version too long for
the column ellipsizes, the check's name whole. Where the rail's controls do not fit, the rail scrolls with the sidebar
so keyboard focus can reach its foot. Extensions is a page of Settings (the Connections group). A Project row is two
lines within equal insets: the name and its time, then one line with the row's mark (a name with no such line may
take both, centred if markless): the opening words of the question that waits for the owner, or the sentence that
says what waits where it has no words of its own (an action only the owner can take, an answer whose delivery is
unknown), else what its work is doing; the row's name for readers ends with the same words and what
its time is (the newest message, else the room's creation, as its own fact says), in the viewer's calendar and
interface language. The list stands beside the room and is never louder than the
room's own text: a name is the meta ink at the regular weight, its line the secondary ink, or the owner's-turn amber
while it says what waits for the owner, and only the chosen row is strong. Only with a pointer or the keyboard in a row, or
its ⋯'s menu open, do its ⋯ and Pin (no column) take a press and the time's place over the name's faded end; a pen that cannot hover keeps its ⋯ drawn at the row's end, in a column of its own. Its menu opens from its ⋯ (a fine pointer), a right-click, Shift+F10 or a long press;
it first says the row's state as its mark and words and what its time is, then offers Pin or Unpin; pinning neither opens nor reads it. Its Working folder… shows and repairs
missing, unusable or unset bindings. No folder stays until a folder is chosen. It names work keeping
its folder before Save. Closing during Save reports an unknown outcome; reopening reads afresh. Pins lead the one list of rows `--space-1`
apart, one `--space-2` more before the next shown row their only boundary: no caption, tint, rule or column. A pinned
row keeps a quiet pin glyph at rest beside its shifted time where its Pin is drawn, swapping to Unpin in place only on
the Pin's own hover or keyboard focus (mark-only on touch; chosen ink on the active row); its tooltip and accessible
name say Pinned. Within each group the newest message
leads: what Unread (§4) counts, the owner's own, of System rows only a work's end or a reminder; unread only
marks. The list rests on the pins and the fifty newest others, the rest a step away (owner's choice A1): the
field matches every Project's name, older and closed ones too, by its letters (any case or accent, each word
anywhere), and a found name may take three lines; Show more ends a list the state knows more rooms for and adds
the next fifty; a find with no match says no project name contains those words and offers Clear search and Show
all projects. A list that could not be read again says so, with the time of the one shown and Try again; until a
read answers, nothing is called missing. Neither reads a room's history or marks anything read. A browse keeps its
rows, sorting on: off the top the first row in view that kept its place holds the reading place, focus its row; a
find's rows stand while it has words. A Project outside the list opens by its own id; a missing or deleting one
leaves the room on screen and says so. A short window first compacts mouse rows, then scrolls the whole column down to
the version and its indicator. Find a project and Ouroboros's card stay in view if a Project fits below them; the rail stays if its own
controls fit. One room is chosen at a time, also under an open place, which chooses none, its fill alone with no stripe, rule or mark at its edge (under system
colours its name is underlined, a rail glyph edged), and pressing it opens it, never closes it.

### A navigation row

**A row that leads somewhere is one row everywhere**: a glyph, the destination's name over its current answer in
the meta ink (two lines at most in a rail), and an end in one column for its mark and a chevron, or ↗ where the row leads into a conversation
(`.section-row`). It has no body of its own and the whole row is its door (Doors and containers); chosen, it takes
the soft crimson, its glyph and words that tone's ink. The sidebar's Project rows, Settings' and Dashboard's lists
are this row; a list groups it under a quiet group name, on a phone one card of rows per group.

### A section with pages

Settings and Dashboard share a list and page layout. From a 40rem section box, the list is a rail
(`--section-rail-w`) beside its page, whose first card stands level with the rail's first row.
The band holds list controls (Settings' search; on phones, in the list) and
page controls. The chosen row names its page; the heading stays for readers, deeper levels keep their names, and a page reached by a
jump from another place shows its name after the named Back.
A page is always open: initially Models in Settings; later the device's last choice, never one of Extensions after a reload.
Dashboard lists Activity first, open until another page is chosen, and Logs second; both say under their names what they hold.
Extensions is one sheet: a search, what stopped with the button that mends it, then services by what they are for, a row with one fact each.
An address deep in a section lies over the pages it belongs to; Back goes one page at a time, to the control pressed.
Narrower, the list stands under the section name, or the page under Back and its name.
Choosing a row keeps the list's position; the page arrives on `--motion-fade`. Section pages are never tabs (§3).

### The drawer

In the stack layout the room is a card the drawer pushes aside.
The same column lies under the room; opening slides the room right by three
quarters of the screen (never more than 360px), as a card with the screen's
rounded corners, a soft shadow and its words faded, and brings the column up from
under it with a little parallax. Nothing darkens. The quarter of the room left
showing is the way back: a tap or a sideways finger on it closes the drawer. A
Project open over Main is the room then, and moves the same way; on the desk the
column stays docked and nothing changes (owner 19.10). In a room (Main, an open Project) Ouroboros's picture
is the first control of the composer's row, beside Model and under the thumb, and
steps aside with the others while an open capsule has the line alone; an open place lies over the drawer and shows
none. While the drawer is
closed the picture carries one 7 px dot for Main and the Projects, the room on screen
included: amber while one of them waits for the owner, else crimson while one has
unread messages, else the update's green, red after a failed one (§4); its accessible
name says which. The picture on his card carries the amber
dot for the Projects in both layouts, never the crimson one. The
drawer's × caps its rail, on a page header's leading line. The room's quarter,
×, Escape, Back and choosing a place close it. A drag only speeds this up: a
sideways finger anywhere on the room, from the screen's very edge and over its
buttons, links, header and composer, pulls the drawer with the finger, and holds
it while the row under the finger is redrawn, a browser bar changes the window's
height or the thumb drifts up or down (once the drag is sideways, the page cannot
scroll under it); only a field, a slider, media, selected text and anything that
scrolls sideways keep their own finger. Dragging it back closes it
(`web/modules/drawer_drag.js`, switched off by one constant); the room card and its
veil follow the same finger. A menu or dialog that opens under the finger, a long
press's row menu included, ends the drag before it starts. Every gesture has a
visible control, except a Project row's menu on touch, where no hover
draws ⋯: a long press opens it, and the ⋯ and Pin stay in the row for the keyboard
and screen readers, appearing when focused (`web/modules/row_menu_gesture.js`;
a feed row keeps its own press, which sinks and lifts it).

Where the system or the host owns the very edge (Android's back gesture, the
leftmost ~30 pt in Telegram on iOS), its gesture wins; a start a little further in
is the drawer's.

### The drawer's motion

Under the finger the room card moves 1:1 while the
column comes up from under it and the card's words fade; nothing darkens. Pulled
past fully open the card gives like a rubber band, the column's edge filling the
gap. Released, or when the system takes the touch, it settles the rest of the way
at the finger's speed (180–400 ms); Ouroboros's picture opens it in 340 ms and × or the room's
quarter close it in 280 ms, on the iOS sheet curve (`--ease-sheet`). A thumb that
rests before it lifts is no fling. The quarter's clear scrim comes and goes with
it. Reduced motion keeps the finger tracking and drops the rest.

### Moving between places

Settings, the Dashboard, Circles, Files and Widgets open in one window over everything, the icons included:
at most 1104 × 900 px (the board 1408 wide) over a blurred veil, on a phone and in Telegram a sheet from below that a
finger pulls down by its head (`web/modules/place_window.js`). Nothing outside it can be used; ×, Escape, Back or a
press outside closes it, and the room, its draft, caret, marked words and everything opened stand as they were. It
grows out of its icon and folds back into it (340 / 280 ms, the page showing from the first quarter of the way); a key,
a link or a start only fades, and Tab ends the motion. A row inside that leads to another place changes the content of
the same window; one into a conversation closes it first. A running call's mark stands in the strip above it.
On a phone a room picked in the open drawer selects
its row at once (no travelling pill or hold) and changes inside the room card as
the drawer closes: the leaving room's words fade out and the arriving room fades
in with one breath (scale .97 → 1) while the drawer's own close brings the card
home (owner 20.10, 4A; 21.10; `web/modules/shell_motion.js`). Stack, history and Back
change at the tap; the covered room's inert waits for the card, since it restyles
the room. A leaving room keeps its rows and place; task incidents still toast (§4).
Covering a room closes its reader and nothing else. Leaving a Project pauses its media; Main plays on.
Hiding the window does neither. Rooms stay mounted until teardown or Project deletion,
so memory grows with visits. Beyond teardown, preview and draft can keep words.
Main paints live beside a docked Project, and both under a window, earning no read there. Fully covered (a phone's
sheet or card, a finger's docked column), a room holds deliveries until uncovered and shown
(History edges). Docked,
moving between rooms stays instant, and a section's page arrives beside its list on `--motion-fade`; the Project panel comes in from the window's right edge
once its room or its saved text (History edges) has painted (or after a read's 300 ms bound, with its loading row)
and goes back there whole, only its scrim fading (owner 20.10, Q2 A). A leaving Project keeps its place until it has
gone: the place takes no press (in the Mac window not as its title bar either), the Project takes no dropped file, and
a room it covered (a phone's card, a finger's column) waits for the exit to end; a press after the exit meets what is then there, in a narrow bar Main's Panic, which sends at once. A dismissed
toast fades where it stood while the ones that stay glide into its place. Moving
status marks share one document phase while keeping their three-dot delay
(`web/modules/status_mark.js`); repainting an unchanged mark does not restart it,
and under the closed phone drawer they rest. Reduced motion keeps only short fades
(the arriving room, the docked panel) and stops the wave. No veil covers the app
while it reconnects: the room's bar says Reconnecting….

### A repaint keeps the reading place

A page that draws again what it shows (a poll, a reconnect, a saved row)
leaves every box where the owner scrolled it: only the owner, or the page on purpose, moves it, and a page showing
something else there (another folder) sends it to its top itself. It draws in one step: a box emptied now and filled
later loses its place. A row saying the same keeps its nodes, and rows move around a selected one (`kept_rows.js`).
Putting back a box an engine drops is one module's work (`page_places.js`); a room's feed and Logs keep their own
place. In Accounts, More stays put through release, updates and close, even at the list's end.

### Haptics

Inside Telegram (its HapticFeedback; a browser and the
desktop app have none), a few moments are felt, one meaning each: the drawer,
released, latches open or closed (a light impact); a level steps or a mode is chosen (a
selection tick); a long press opens a row's menu, a swipe on a message reaches its
reply point (again after pulling back under it) or a widget is picked up to be moved
(a medium impact); Stop on a work is pressed (a rigid impact, once); the owner's own
action does not go through (its error toast or Send's line: the error notification; a
notice he did not cause stays silent). Sending, copying and other toggles stay silent, as in
Telegram, and nothing depends on a haptic (`web/modules/haptics.js`).

### Layers and dismissal

A jump leaves a named page layer under overlays in `web/modules/layers.js`. Every move except a sidebar/drawer
choice, section list row or tab is a jump, but a place opened from a room: closing it is the way back. Jumps stack;
sidebar/drawer choices clear returns; section choices keep them. Jumps land at their row or top, a key's on its Back; Back/sidebar restore place. Drawer, Project, section levels,
Files' preview and modal windows share this stack. Escape, browser, system, mouse, Telegram and ⌘[ (Ctrl+[ elsewhere)
use one Back: top popup or layer only, a question before its sheet. Each keeps its own dismissal; Escape clears a filled search first.
× and the scrim close their layer; a Project reached by a jump closes by ×, its scrim or Back to where the jump
was pressed. A Project covering Main (phone card or finger's docked column) is modal, with
the docked sidebar live and covered room inert once it arrives. Modal layers make the shell inert, never overlays;
closing refocuses the opener unless focus moved somewhere live. A menu or sheet may cover what lies under it while it
owns the interaction; a notice or a floating command leaves other available controls reachable. One same-address
history entry exists while any layer is open: Back closes it before leaving the app, without address routing. Close
and More use the shared glyphs (`web/modules/page_icons.js`).

### Page header

The shared header (`web/modules/page_header.js`) draws one row, without decorative icons. Its first control is Back,
its destination in its name: the top layer's, peeled one by one (“Back to Settings › Models”). A return to another
place shows that destination after the arrow on a desk, in the same capsule (`‹ Settings`), and the page's own name
follows it (Telegram draws that Back: the page's name stands alone). The page's name and controls win the row: the return yields first, its words ending in an ellipsis, and a
narrow row keeps the round arrow, as do a level's Back, a move inside one place and the stack layout. Two panes put it over the page column. A model role names its destination (Consciousness model), distinct from its
return. Docked, a place the rail names by a glyph alone says its name: Circles and Widgets at the band's start, the
Dashboard over its list; Files keeps its location, Settings its search.
Tabs or Files' location lead its band, actions end it, at one height and shape. A place's head is 58 px, its × at the end, under the window's own top. Rails use the shared fade;
location reveals its folder without widening the rail. Section headings follow
“A section with pages”; a Project shows its name.
Widgets cards end at its named band with crisp edges (owner 20.10), while a room's
feed passes under its bar's frosted edge ("A room's edges"); other moving content fades by principle 9. Empty space in the title band drags the app, over a place's veil too. In stack layout the header is one row of 44px controls:
the round Back when owed, destination name, status, then a room's consciousness chip and Panic. Tabs or filters occupy one line below;
chip rails run to the page's edges (a desk's Logs fades its rail short of Clear), with no outer events panel on a phone. A phone's
capsule (a finger's) shows the room's name and the mark in every state, so its width holds; elsewhere, a desk's narrow
window too, a short row drops the word whole after its start step. With no mark (`Starting…`) the word stays, cut if it
must be; Main's title ellipsizes before its chip or Panic yields (in Telegram's fullscreen a room's row is Telegram's: "Telegram's shared row").
A Project's name keeps one line inside its capsule, at the controls' size and weight (`--type-body`, 600), and ends
in an ellipsis, so its capsule keeps the bar's height (owner 2026-11-01, A·14; it replaces the second line of
2026-10-28). The name keeps its own direction, so a right-to-left interface still shows a Latin name's start. The
whole name stays reachable: it is the title's hover text and accessible name, and the room's work list, which the
title opens even in an empty Project, starts with it, wrapped. Where the room covers Main (a phone, a finger's docked
column) a name still cut leaves the consciousness chip its brain and mark, its accessible name keeping the whole
state. Panic and × never yield (audit №2, owner 2026-10-28T22:09Z; sidebar names wait for the navigation decision).
Beside Main on a desk, alike in every status, only a name showing fewer than three letters and an ellipsis takes the
chip's word, then, if needed, the bar takes the scale's smaller gaps and insets, Panic keeping its word, height and
place (#5001; the three letters are an implementation choice).
Each page owns its actions: `Update N` ends the head of Skills, `Refresh` that of Browse and Sources; MCP controls stay with the server.
Files keeps location and actions in the band, its divider at the window top; the filter and the Hidden files switch
head the list, which scrolls under the shared fade. In the stack layout, outside Telegram's fullscreen row, two rows
stand above the list: the actions and the Hidden files switch end the header's row after its name and scroll sideways
when they do not fit, and the location and the filter share the line under it; a file shown alone has no filter over
it. The list gives the folder's own entries first and its hidden (dot)
ones after them in the meta ink; the switch starts on, and off it leaves those out. Circles ends the band with New circle while its creation form is closed; Widgets' band holds its name alone, as low as the name needs without the macOS band.
Files shows the folder's list and the chosen file side by side while its own width holds both (the `files`
container, 700 px); narrower, the list comes first and a chosen file replaces it with a round Back to its folder, which
keeps an unsaved draft: the file's row says `unsaved` (a new file's draft has its own row at the top) and reopens
it; another page keeps it too (a return says whether the file changed meanwhile); another file or folder asks. The folder's status stands over the list (audit №7, owner
2026-10-28T22:09Z).

### Telegram's shared row

In Telegram's fullscreen Telegram draws its own Back (or Close) and its ⌄ ··· in a row under the status bar. As on the
Mac, where a room's bar stands level with the traffic lights, a room's bar is that row (owner 11.11 «шапка управления
кривовата», 15.11 «просто передвинуть кнопки эти наверх», 17.11 1A): it starts under the status bar, takes the row's
height (a finger's if reported less or not at all), clears Telegram's two controls and centres its capsules on theirs,
at the composer's height with the touch reach. Telegram reports no control widths: the bar keeps a reserve for each
(`html[data-telegram-back]` says whether Telegram draws its Back or its Close, `web/modules/host_telegram.js`). The
status word and Main's title each show whole or not at all: a narrow phone may show the mark alone (from 360 px;
at 320 px it is cut too). `Starting…`, with no mark, keeps its start before a Project's name. The consciousness chip
becomes a row of the work list (below). The room's and the drawer's × give way to Telegram's Back, which closes them
(both are layers). The work list and consciousness sheet hang below at page width. Typing keeps the same row.

### One edge

Everything that scrolls ends in the same edge: one curve, `--edge-curve` (smoothstep from
opaque to clear, flat at both ends, so neither end of a fade reads as a line), in `web/ui.css`. Its length is
`--edge-length` (32 px) by default for vertical lists; sideways rails take a smaller spacing token, a folded answer two
of its line heights, and a room's edges run through their capsules' band ("A room's edges"). A new scroller takes `.scroll-fade-y` / `.scroll-fade-x` (`scroll_fade.js` marks where
more waits), a clipped preview `[data-fold-clipped]`, and a painted fade (a colour into what passes under it) is the
colour masked by `linear-gradient(var(--edge-curve))`; a sheet sets only where an edge is and how long, never a
gradient, curve or blur of its own. The Widgets board stays crisp and a room's feed unmasked.

### A room's edges

The transcript runs to the room's top under the bar and to its bottom under the composer; nothing masks it. At both
ends what floats over it stands on one material, top and bottom (owner 15.11 «прозрачную шапку… градиент затемнения
по нашей библии… и в десктопе», his choice 17.11 1A, 3A): two blur steps, a soft one (4 px) over the
whole taper and a deep one in its depth (12 px in all over the soft), under the room's colour, 72 % at the window's
edge. Blur and darkening each follow the shared edge curve to clear, the deep blur dissolving into the soft and the
soft into sharp text, so the blurred zone ends with no line. It is full from the
window's top, behind the phone clock and the window's lights, down to the capsules, and clears through their band,
ending at their lower side on every layout: nothing of it shows below the capsules. The composer's edge mirrors it from
the capsule row's upper side, whatever the composer holds above that row (a staged attachment or reply). It hides what scrolls behind the bar above the capsules; inside their band the feed comes clear toward their lower side. The capsule row takes presses across its width, so nothing of the feed acts from behind the bar. The first row and every landing clear the bar; a row under it is not
read yet. The top edge is separate from the desktop
title-band strip. A note or the search sheet floats above it as the capsules do (a Project's status note, in its flow,
stands below it). The blur belongs to the edge, not to a chip, so it applies in both themes; without backdrop blur,
or with reduced transparency, a stronger room-colour tint alone fades the edge. While typing, the feed still passes
under both. The newest line and time rest just above the measured composer. Reading history holds the passage in place, as it does in a shorter window, and the feed still scrolls.
In a dark room the bar's capsules are the composer
chips' glass (the capsule's veil over a blur of what passes under it), on the desk as on a phone; light keeps white
capsules at the top as at the bottom. Panic keeps its ink above 4.5:1 on that glass over the reddest card: a lighter
ink over a light veil, still glass beside its neighbours.

### A room's bar is the law of places

A room's bar is the law of places (owner 24.10): it holds what has a state and the emergency exit, and a
command lives under the capsule of the state it changes; there is no separate ⋯ or More: the status opens the room's
list, whose last group, `Room commands`, starts with `Search this chat` in every room.
Main's bar holds its status, the consciousness chip, Restart, Panic and the budget;
whenever the bar itself is narrow, on a phone or in a narrow window, Restart and the budget follow in that group as
`Restart` and `Budget` — the same controls, placed by the bar's width. In Telegram's shared row the consciousness chip joins them as the row `Consciousness`, its
next wake and mark beside the name, before Restart and the budget (owner 17.11, 2A).
A Project's bar holds its name and status, the same chip and Panic
(`web/modules/chat_header.js`); the chip leads the end group, so a status word never moves it. The chip is
the brain and a future next attempt's time (with the allowance spent too: the clock's own next check, never the reset),
or `since HH:MM` only for `due` (appointment, `due` if unknown), with the `still` mark.
Its word uses the viewer's zone and a short date when not today; passed explained
outcomes show no time.
`Evolving` replaces the word during a campaign, even when off; Off is grey.
Running shows moving dots, never a breathing glyph; a held own wake its cause's mark without time (the amber dot for a
spending limit or a stop only the owner's Resume releases, two bars for a Pause, the still mark for a sleep or a queued
wake, a ring when unproven: Dashboard › Consciousness), so Telegram's row never reads a limit as `Consciousness ‖`;
unknown a ring,
failure a red dot, amber only the owner's move (§4). The word stays visible except where a Project's name takes its place
(above); a Project's chip also keeps it in its hover text, after the host sentence.
Its accessible name and the Shade state use the host sentence without adding a clock.
A press opens its own sheet of the work list's material (the Shade), hung under the
capsules, and switches nothing: state, Start/Stop, `$X of $Y in the last 24 hours`, the held own wake's block with
its controls (Dashboard › Consciousness), “Its own wakes” then
“Wakes in places” (three rows each, Dashboard's empty sentences, one coverage or failure above both; a place's row is a
door to that place's sheet (Active · Silent · Paused there), read from the places at the press: a
failed read says so on that line, a place gone since disables its row; an own wake's row is a door to its card in Main),
the doors `Dashboard`, `Costs` while the allowance is the next step and no held wake's block says so,
and, during a campaign, `Evolution`
(`web/modules/consciousness_status.js`). Evolve and Review live in Dashboard › Evolution (`Run review…` opens
`/review`'s picker).
**A computer that stops answering** is said under the bar, in flow on the floating surface, with reserved height, a
server glyph, the time it stopped answering and Check. Distinguish a Panic press from a recorded stop; a renewal in flight
can still land. Keep one line per computer with unconfirmed stops, Finish count and last end only as far as known
(`web/modules/remote_sessions.js`).
In Main and Project, the bar has no continuous backing strip:
the title and status share one floating capsule (`--chip-float`, non-shrinking
mark with inline inset), and each command is its own floating capsule
(owner 21.10). No band, mask or clip is drawn under or between them, so the capsules float over the transcript
(owner 2026-11-01); at the edge the transcript under them is darkened and blurred ("A room's edges"). Nothing hangs under the bar but its lists and search; a page
has no caption line, its sidebar row and its tabs name it.

### Doors and containers

An object whose only job is to take you somewhere is a
door: the whole object is the target and one state layer covers all of it (a file
card, a Files row, a navigation row, a Project reference). An object that carries
reading content or several actions is a container: its body is text and never a
target, and only its own controls react — a message, a question, a Working card
whose "Details" is its one disclosure, a work card bound to a Project whose
capsule is its door. Hover never tints part of an object, and hover paint
applies only where a pointer can hover (`@media (hover: hover)`).

### Icons

**One set, filled for things, regular for actions.** The shell's glyphs are Fluent System Icons, geometry copied
unchanged (`web/modules/fluent_glyphs.js`) and painted in `currentColor` through `web/modules/page_icons.js`: the
filled style for destinations and things (a section, a page's row, a file, a key), the regular style for actions
(Reply, Copy, Back, ×, +, More). No sparkle, star or wand marks AI in the host's chrome. The product's own marks stay
its own: Ouroboros's picture, the Talk wave, the Subagents network, the Context and Effort rings, and the marks of
the sources and harnesses a model is reached through (Reviews inside task cards); a skill keeps the glyph it names
from the published catalog (§5 "Skills in the page").
The shared disclosure caret (`.ui-caret` and `details.ui-disclosure`) uses Fluent `chevron-right`, pointing toward the end of the line when closed (mirrored in RTL) and down when open.

### Touch and containment

Under a coarse pointer every target is at least 44 px (`--touch-target-min`).
Smaller controls and inline links use the invisible `.ui-hit-area` in `web/ui.css`
so their look and line breaks stay the same. A chevron (as on the Reviews door)
is an element, leaving `::after` for the hit area. In rows that wrap on a phone
(a question's recovery, an account's actions), scrolling chip strips and wrapping
filter strips, controls take the minimum height themselves so no reach covers a
neighbour or is clipped (audit №4, owner 2026-10-28T22:09Z). So do disclosure
summaries and fields. Filter chips are also at least that wide.
One exception, the folded composer row's last step before Model is cut ("Composer
owner controls"). In a capsule's open levels on a narrow phone a value
keeps only its drawn height. Touch actions need no hover: hold a Project row for its menu. Lifting after a hold or swipe
activates nothing under the finger; the next tap acts immediately.
A page's strips may scroll sideways inside themselves with the shared fade; code, tables and a bar's
Files location do too. Text wraps before it widens a column. A pinch only magnifies (owner 23.10): while it
holds, the room keeps its size and a sideways finger pans the magnified page instead
of moving the drawer.

### Hints

What a control says about itself on the spot (what a value means, why it is
locked, when a change applies) is shown by the one hint (`web/modules/ui_hint.js`): the
popups' floating material, above its control and over the page (below it where the window
has no room above), never in the flow, the same for a mouse, a finger and the keyboard (a
mouse also previews the value it rests on). It lives inside its control, so the keyboard
reaches its one action right after the control (Tab, or Option+Tab in Safari as for every
button). A hover-only `title` reaches neither a phone nor a keyboard, so it never carries
what the hint says. Nothing a press opens moves the composer: a surface anchored to the
bottom never grows to explain, since a line added under its row lifts the row (owner
28.10); `tests/test_composer_stability_browser.py` presses every control the composer
opens and holds the field, the row and the pressed control still.

### Telegram

Inside Telegram the page announces readiness, fills the screen (fullscreen if granted, the owner's to leave),
and disables swipe-down so lists scroll. Telegram owns Back while a layer is open, Close otherwise; the page
then draws no Back. Its bars take the room's colour; System appearance follows Telegram's theme. Safe areas apply
on all sides (`web/modules/host_telegram.js`). An open place stands under Telegram's row, whose Back closes it; where
that Back does not work the place's own × is drawn. A room's bar is Telegram's row itself ("Telegram's shared row").

**A window left open over a restart** never reconnects: each start of the bridge opens it at a new address, and what was
not sent yet stays at the old one. After 25 seconds without an answer, counted only while the page is shown and the
device is online, one notice says to copy it, close the window and open Ouroboros again from the bot. It is words alone:
Telegram owns Close, and text is copied where it stands. The connection's return takes the notice away. Beside
`Restarting the server…` Updates says to open it from the bot too (`web/modules/telegram_reopen.js`).

Enforcement: `tests/test_design_system_gate_browser.py` visits every registered
page and Settings' home and pages in WebKit and Chromium at 320, 360, 390, a Telegram-like
390 × 780, 719, 720, 721, 1280 and short windows (no page scrolls sideways, coarse
targets reach 44 px, default-width bars stay one row, one scroller per sidebar, Projects
scroll by touch); `tests/test_shell_layout_static.py`,
`tests/test_shell_tokens_static.py`, `tests/test_pages_registry_static.py` and
`tests/test_design_system_css_static.py` keep the one switch, the registry, the
glyph set, the breakpoint ratchet and sentence case; `web/tests/layers.test.js`,
`web/tests/drawer_drag.test.js`, `web/tests/host_telegram.test.js` and `web/tests/telegram_reopen.test.js` pin the
behaviour, and `tests/test_sidebar_short_window_browser.py` the rail and the short window's pinned head;
`web/tests/page_places.test.js` and `tests/test_repaint_keeps_place_browser.py` hold the reading place through a repaint
on every registered page, tab and Settings page.
