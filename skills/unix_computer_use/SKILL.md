---
name: unix_computer_use
description: Local and remote desktop observation and input, with macOS semantic actions, explicit foreground control, screenshot-bound coordinates and honest outcome receipts.
version: 0.11.1
type: extension
destination: host
entry: plugin.py
plugin_api: "2.0"
runtime: python3
os: [darwin, linux]
permissions: [tool, subprocess, net]
env_from_settings: []
tools:
  - name: window_list
    effect: read
  - name: ax_tree
    effect: read
  - name: capabilities
    effect: read
  - name: cursor_position
    effect: read
  - name: list_connections
    effect: read
optional_mcp_servers: [{"id": "mac_window_session", "title": "Local Mac window capture and Accessibility actions (requires begin)", "runtime": "agent_python", "entry": "window_session_server.py", "task_session": true}]
window_preview_mcp_server: mac_window_session
when_to_use: The user asks Ouroboros to inspect a desktop, take a screenshot, act in a named application (click/type/press keys there), drag, or operate a local/explicitly configured remote GUI under human or benchmark supervision.
model_experience:
  what_model_sees: Desktop tools include bounded AX reads, local macOS element_act actions with optional same-window observation, explicit foreground input, mapped display screenshots, capture-only window screenshots, capabilities and connections. Receipts separate dispatch, readback and foreground observations. After the owner connects the window server, `mcp_mac_window_session__begin(app, window)` binds one local Mac window per session. `frame` and `window_tree` observe it. With input=true, `act`, `click` and `computer_execute` can act through Accessibility. `release` ends one session. A local desktop task card can show the image session in Window and `annotate` can mark the served frame.
  token_effect: 25 desktop tool schemas, loaded on demand in Nano. Input receipts grow with commands and output; screenshots add an image and capture metadata. Window lists and AX reads grow with entries and text (limit, app, max_nodes, text_limit); an element_act observation adds its own tree (default max_nodes 600; ax_tree 150). A receipt marked observed_effect also carries that tree and its window text into result review. The connected window server adds the session schemas and their instructions. Each delivered frame adds one image of at most 1280x800 and JSON facts. `frame(after_seq=...)` sends no image when nothing newer exists. A watch can add one contact sheet; tree changes and program receipts vary with the window and steps.
---

# Unix Computer Use

This bundled extension exposes a reviewable computer-use substrate for local
macOS/Linux desktops and explicitly configured remote targets. **All actions are
for supervised, low-risk workflows under human or benchmark observation.** It is
offered and on by default on macOS and Linux (`os`); Windows desktops use
`windows_computer_use`. A previously enabled Unix remote skill stays available
on Windows through later OFF/ON. Actor-less legacy ON is retained too: manual
and early automatic choices cannot be distinguished. This adds no local Windows backend.

Tools:

- `capabilities` reports the platform, display-session type, who is in front
  (local and remote), the OS grants the local process holds (prompt-free
  preflights on macOS: Accessibility, Screen Recording, input events;
  `permission_state_verified` is true only when they ran; a remote machine's
  grants are not probed), whether `app=` targeting works in this session and
  what it is resolved from, and the detected screenshot/input backends plus
  the active connection.
- `list_connections`, `add_connection`, `test_connection`, `activate_connection`,
  and `use_local` manage the local/remote connection registry in skill state.
- `screenshot` captures the main display (or, on macOS with `app=`, the display
  holding that application's front window), downscales the image to fit WXGA
  (1280x800, configurable). When geometry and persistence succeed, it returns
  `mapped_input_available: true` with a saved image-to-input transform and observation ID.
  Otherwise the image remains usable for viewing, but `mapped_input_available: false`
  means no `coord_transform` or `observation_id` is supplied. SSH macOS uses the
  primary display capture and its matching CoreGraphics bounds; it does not map a
  single-screen image against the Finder desktop union. `display.selected_by` says how the
  display was chosen: `default`, `app`, or `fallback` when the named application
  was resolved but its window could not be located (`app_window_unread` says why)
  and the main display was captured instead; the result then carries no `app`.
  Once the display list is read, an `app=` not resolved to one running application
  (not running, ambiguous, or unknown because the helper gave no answer) is refused:
  nothing is captured. If the display list cannot be read, the application is not
  looked up and no app selection is established: the default capture stays
  capture-only (no mapping), with `selected_by: default`, `app_display_unread`
  saying why and no `app`. Linux and the remotes
  capture their one screen and ignore `app=` (the result says so). Pass
  coordinates read off the returned image together with its `observation_id`
  to the input tools; mapping is bound to that captured observation. The result carries the typed `auto_attach_image`
  field, so the host attaches the image to the conversation in the same round;
  an engine that cannot take images receives the path instead (host behaviour),
  so the text facts in every other tool are the way to check without a picture.
  Omit `window` for a display capture. On a local Mac, a denied Screen Recording grant
  refuses before capture; an unread grant still permits the usual capture, but a returned
  image has `screen_recording: unknown` and may show only the wallpaper. Display capture
  on an SSH Mac does not check this permission; a returned image does not prove the grant.
  With `window=` (a positive integer `window_id`
  or a nonblank title string, matched literally even if it is all digits)
  and `app=`, local macOS 14+ captures that one window through ScreenCaptureKit
  in a short-lived helper (`macos_capture.py`), also while other windows cover it,
  without activating anything: the window's own pixels, no cursor, no shadow, at
  its size (downscaled as above), under a new file name each call. Only a window
  ScreenCaptureKit lists for the resolved application's process qualifies; none
  or several (`no_window`, `window_not_found`, `window_ambiguous`) is refused,
  never replaced by another window or a display. `window=` without `app=`, on a
  remote connection or off macOS is refused before anything else runs. Without
  the Screen Recording grant (prompt-free preflight) nothing is asked or captured
  (`screen_recording_denied`). Both ScreenCaptureKit answers share one 5 s budget;
  the helper has 30 s in all, and only its normal end with one complete answer and
  a PNG that decodes at the reported size is a capture. The result is capture-only
  (`capture_kind: window`, `mapped_input_available: false`): no `observation_id`,
  transform or `display`; its `auto_attach_source` names that window, so a newer
  capture of it replaces only that window's older picture in what the model is sent. A window that is not on
  screen (`window.on_screen: false`: minimized, another Space) may come back blank.
- `click` (left/right/middle, double/triple), the thin aliases
  `double_click`/`triple_click` (models call these names unprompted), `move`,
  `left_click_drag`, `mouse_down`/`mouse_up`, `cursor_position`, `type_text`,
  `key`, `hold_key`, `scroll`, and `wait` execute input through platform tools
  when available (on a local or SSH Mac the skill's own CoreGraphics program, so
  nothing is installed there). Pointer coordinates pass through one normalizer that accepts
  the malformations models actually emit (the pair packed into `x` with `y`
  absent or duplicated) and fails loudly on anything ambiguous.
- `activate_app` brings a running application to the front (name, bundle id /
  WM_CLASS, or `pid:<n>` as `window_list` prints it; resolved from the running
  list, never launched) and reports who is in front afterwards.
- `window_list` lists running applications with their windows: who is in
  front, titles, bounds, pid, and on macOS whether the application has its own
  scripting commands (`scriptable`); `app=` filters, `limit` caps the rows.
- `ax_tree` reads one window as text through the Accessibility API, bounded:
  the frontmost application's window, or `app=`'s without bringing it forward;
  `window=` (a window ID or exact title) reads that window instead.
  On local macOS, `until_text="expected text"` waits for that literal,
  case-sensitive substring in a returned title, description, value or URL.
  It rereads the selected window under the same `timeout_ms` and returns the
  last tree with `until_text.status` (`matched`, `not_observed`, or `unknown`).
- `element_act` performs one local macOS Accessibility action on one element:
  `press`, `confirm`, `increment`, `decrement`, `show_menu` or
  `scroll_to_visible` when the element advertises it, text `set_value`,
  or `select_item` (writes `AXSelected` on a writable row, cell or list item
  and reads it back; an already selected item is left alone). It never activates,
  focuses, injects global input, writes the clipboard or falls back to
  pointer/keyboard input. The application itself may still raise a window.
  Standalone `press` keeps its usual behavior when `modal_tracking` is
  omitted. A native menu can take the keys a person types in any application.
  Use `modal_tracking="never"` to refuse a press that may open a menu; an
  explicit `show_menu` needs `modal_tracking="allow"`. A custom control
  can behave differently from its reported role.
- `remote_exec` runs a shell command on the active remote backend only; it
  refuses on local backend. Use ordinary Ouroboros shell/file tools for local
  work.

## Window sessions (opt-in MCP tools)

Use `screenshot(app=..., window=...)` for one image; it needs no MCP connection.
A window session can watch, read and act on one window of a running application
on the **local Mac**, even while the other desktop tools target a remote
computer. Other windows may cover it. The session does not bring the application
forward or post mouse or keyboard events. The application may still raise itself.

**Enable it.** In Extensions → Skills, open Unix Computer Use, press **Connect
tools** and confirm the preview. Ouroboros adds or enables `mac_window_session`
and turns MCP on if necessary. The preview names any other servers that would
start with it. An existing enabled connection follows the installed, accepted
skill version; its saved name may still say "window capture".

In System Settings → Privacy & Security, the owner grants **Screen & System
Audio Recording** for pictures and **Accessibility** for reading controls and
acting. The session checks without requesting consent. A missing grant is
reported as `screen_recording_denied` or `accessibility_untrusted`.

Once connected, a task chooses whether to request input at `begin`. To restrict
this server to observation outside Cyber Pro, use Extensions → MCP servers →
the server → More: tools, schemas → Allowed tools, enter
`begin, frame, window_tree, release` and save. An empty list allows all tools;
Cyber Pro does not enforce this list.

Listing tools starts no capture. One server process serves a task loop;
ending the loop closes it and its sessions. Restart or cold Resume starts
without the old sessions.

**Choose a window.** Tell Ouroboros which application and window you mean.
On the local connection, `window_list` shows available titles and IDs.
`mcp_mac_window_session__begin(app, window, capture, input)` resolves the
running application by name, bundle ID or `pid:<n>`, without launching it.
It requires exactly one matching window and binds it once. A later title
change does not redirect the session.

- `capture="image"` (default; macOS 14+, Screen Recording): give a positive
  integer `window_id` or an exact title string. WindowServer must confirm the
  window belongs to that process. ScreenCaptureKit streams just that window
  (no cursor, shadow or audio; at most 1280x800, 5 frames per second, four
  queued surfaces).
- `capture="none"`: give the exact title. Accessibility holds the window
  without pictures or a Screen Recording grant.
- `input=false` (default) allows observation. `input=true` also requests
  actions. Inspect `capabilities` in the answer for each tool's availability;
  a working image stream alone does not establish Accessibility access.

`begin` returns facts and a `session_id`, no image. Name that ID on later
calls. Sessions on different windows can coexist; a second session on the
same window in the same capture mode is `session_exists`. Only `frame` and
`release` may omit the ID while exactly one session is held.

**Observe.** The following names share the `mcp_mac_window_session__` prefix.

- `frame(session_id, after_seq, wait_ms)` returns the latest complete image
  as an MCP image beside one JSON object. `seq` numbers the session's images and
  `frame_age_ms` is that image's own age (`frame_time_basis`: the stream's display
  time, else when it was received). `stream.last_report` with its age is separate
  evidence: `idle` says the window had not changed at that moment; it is not a newer
  image. Pass the last `seq` as `after_seq` to receive an image only when a newer one
  exists (`wait_ms`, at most 10000, waits for it); otherwise the answer is
  `image: false`, `no_newer_frame`, and the same picture is not sent again. Reset this
  cursor after a new `begin`: sequence numbers belong to that session, not the task's history.
- `window_tree(session_id, base)` reads the window's Accessibility tree,
  including web content. Pass the last complete `revision` as `base` to ask for
  changes. A partial, incomparable or larger delta returns the full read with
  `full_because`; a partial read never becomes a base. Node numbers are not
  handles.
- `watch={x, y, width, height, wait_ms}` on `act` or one action step of
  `computer_execute` (`watch_step`, the zero-based index in `steps`) requests
  a contact sheet around the action. Choose a region inside a current frame,
  at most 320x200 pixels, with up to 2 s of extra wait. Check `watch` and
  `image` in the reply. At 5 fps or less a change can fall between samples.

**Act.** An action needs `input=true`, Accessibility and the host's Stop
check. Use the application's own commands where they express the work.

- `act(session_id, do, select, text, modal_tracking)` performs one of the
  `element_act` operations above. Name the control from a fresh `window_tree`
  by `role`, exact `label` and/or `identifier`, optionally `nth` (one-based).
  Web content is searched unless `select.include_web=false`. `text` belongs
  to `set_value` only; an empty string clears a writable field.
- `click(session_id, click_frame, x, y, modal_tracking)` requests one
  Accessibility press on the control shown at a pixel of the served PNG
  (origin top left). Use the latest image marked `click: ready` and its own
  `click_frame` token. The server rechecks the control, window geometry and
  target pixels; `anchor_scope` says whether it compared the element or a
  neighbourhood of the point. An ambiguous point, missing press action or
  unproved match refuses the press. On `ax_frame_unproven`, request `frame`
  without `after_seq` or use a fresh selector. If the window has moved or
  resized, a frame can say `stale_geometry`; release and begin again at the
  new geometry.
- `computer_execute(session_id, steps, timeout_ms)` runs 1–24 dependent
  steps with one budget (default 8 s, maximum 15 s). A read-only program
  works without input. `match` can branch forward; `wait` polls; `read`
  returns a selected panel. Each selector needs an exact label or identifier.
  An action needs `expect`, the change to observe after dispatch. `select_item`
  requires `state="selected"` on the same selector and skips an already
  selected item. An ambiguous match, incomplete search, unexpected dialog,
  unmet condition or uncertain action halts the program. Inspect the receipts
  in execution order; earlier actions are not undone.

Window `act`, `click` and each program step refuse known menu-opening actions
by default. `modal_tracking="allow"` applies to **one** press or `show_menu`,
when nobody is typing. Naming an open dialog with `modal`
does not grant this opt-in. A known menu-opening step without it can refuse
the program before it starts (`modal_menu_tracking_refused`).

**Check the outcome.** For one action, `dispatched: false` or
`dispatch: not_sent` means that action was not sent. `action_outcome:
completed` or `dispatch: performed` means Accessibility accepted it. Verify
the result in the application. An AX error after dispatch, a lost reply or
an interrupted call can follow an effect: observe again, never replay it
blindly. After any action that was or may have been sent, get a fresh frame
before clicking in any session of that application.

In an image session, a crimson `Ouroboros` arrow can indicate the target on
the Mac's screen. It is a click-through overlay. It hides when it detects an
intervening window or a target that no longer contains its tip, and fades
after 5 s idle. Its `pointer` facts describe placement separately from the
action; a hidden arrow does not prevent the action.

**Stop.** The owner can use **Stop now** on the task. The host checks
immediate Stop while waiting and the server checks before each independent
effect. A Stop can arrive after that check. Closing the session cannot undo
an action already handed to macOS. Wrap up and Pause are separate controls.
Without the host's Stop check the server can read but refuses actions
(`stop_check_unsupported`); an unanswered check also refuses the effect.
`release(session_id)` ends one session. With none held, release is a no-op.
On `stop_unconfirmed` call release again: another image session on that
window must wait for confirmation.

Besides `no_frame_yet` and `no_newer_frame`, `frame` can withhold an image for these reasons:

- `frame_withheld`: macOS supplied no usable pixels (`blank`, `suspended`, `stopped`,
  `invalid_sample`, `callback_error`, or `inactive` on macOS 15.2+). No earlier picture is
  substituted. A new complete frame from the same stream can still be delivered.
- `window_lookup_unavailable`: a window lookup that worked at `begin` now gives no answer.
  No frame is delivered on this call. A later call can check again.
- `window_gone`: WindowServer no longer lists the selected window for its process. The server
  checks during frame requests and while idle (`window_gone_check: window_server`). It permanently withholds frames from this session and asks macOS to
  stop capture, even if no one requests another frame. Reuse of the ID does not restart it.
- `stream_stopped`: the stream ended. See `stop.reason` and, if a native end arrived after
  delivery closed, `stream_end.reason`. Ask the owner before beginning again after `user_stopped`.

For `window_gone` and `stream_stopped`, `cleanup.confirmed` reports whether macOS confirmed
that capture is over. A missing window or image is not confirmation. `release` frees the
session slot, retrying an unconfirmed stop. `window.on_screen: false` by itself means neither
closure nor destruction. A Close button may only hide a window that macOS can still capture.

Session images carry no `observation_id` or display mapping
(`mapped_input_available: false`). Only the session's own `click` accepts
its image coordinates with `click_frame`. The session never retargets the
desktop input tools. A restarted application is no longer the bound one
(`process_changed_or_unknown`). An Accessibility-only session checks its
held element; `window_unlisted` leaves its existence uncertain,
`window_gone` ends the session's use of it. Other platforms return
`unsupported_platform`; pictures need macOS 14+ (`unsupported_os`).
macOS normally marks a running capture with its own indicator. A native
`user_stopped` report ends that stream and the session can no longer act.
The server holds the latest frame and, for an input image session, evidence
for checking the last served image. The host retains requested images
with their call results.

## Window in the desktop chat

Open **Window** on the task card, or select the helper in **Team**. This door
appears for a local, live image session on the desktop Mac. It needs the same
Screen Recording grant and selected window as the session; it cannot start a
capture, display another window, or be opened from a remote browser or place.
An Accessibility-only session still runs without pictures.

**Live** shows the current picture. **Guide** shows the exact earlier picture
the model marked: `annotate(session_id, action="show", seq, x, y, label)` uses
the top-left pixel coordinates and sequence from its own `frame` answer.
`annotate(session_id, action="clear")` removes the mark. The pictures retain
their separate sequence and age. A delayed Live result keeps aging; an empty
Live can still show the Guide it names. Clearing Guide leaves Live in place; closing
Window closes the panel, not the task's capture. Use **Expand** to inspect
more detail. **Point** asks what is at a spot on the selected picture and can
add that reference to a draft reply. It sends no input and does not send the
reply. When a point can no longer be matched, use a fresh picture or selector.
Before delivering either picture, Window checks Screen Recording without a
prompt. Revoking the grant ends the preview. If Window cannot confirm access,
it clears both pictures and any unsubmitted point or crop in the panel.
While Live is open over a window that does not change, the server asks macOS for
one still about every two seconds and drops it; the stream then confirms its own
picture. Where it does not, the caption says how old the picture is.

**Take control** pauses this task's window actions on the application's PID.
Wait for confirmation before typing in the app. Use **Check control** if it is
still pending, then **Give back** to allow new actions. Both apply to the Take
you observed. If another Window took control again, read its current state
before returning control. Even without a Live image, the card names its app
on the control and shows whether the hold can be returned. If the
application closes and macOS reuses its PID here, Give is still required.
The hold covers this worker's window sessions; other tools and tasks, and the
Mac's own input, keep their own controls. Interrupted programs stay stopped;
an already submitted effect may still land. Stop now and Wrap up still work.
If the Window server ends, the next call starts a new one. The old sessions
are gone; your hold stays until **Give back** in a new Window. Starting the app
again may end it sooner. If the new server cannot read what was held, every app
counts as held until its own **Give back**. While pictures are not allowed,
there is no Window to give it back in, and the hold stands until they are
allowed again or the work ends. A cold Resume starts a new tool loop without the
old sessions and holds.

## Choosing a control path

Prefer an application's own scripting commands when they express the task. For
background UI work, use `element_act(app=..., do=...,
select={identifier, role, label, nth}, window=..., text=...)`: name only the
selector fields needed, from a fresh `ax_tree`/`window_list`. `window` is a
window ID or exact title; `identifier` is AXIdentifier, `label` the full exact
title/description, and `nth` is one-based among current matching controls.
Tree IDs and coordinate marks are not reusable element handles. One helper
process resolves the application, finds and revalidates the element, acts and
reads it back; each call pays one helper startup and a bounded walk. Ambiguous
or incomplete selection refuses. `timeout_ms` is ONE budget from the start of
the helper's `element` operation (after its interpreter has started; the
application's resolution included), with or without `observe`: the search gets what is
left, and an element found and checked after it is spent is not acted on
(`budget_exhausted`, `dispatched: false`). The settle and readback after an
action take only what remains; a readback with nothing left is skipped and says
so, and the action's receipt stands. The budget is checked between steps, not a
wall-clock cap: a step already running finishes under its own bound (an
Accessibility call up to 1 s, an `lsappinfo` read up to 8 s), so a call can
outlast `timeout_ms`; the hard stop is the helper's process limit (about
`timeout_ms` + 10 s).

`observe=true` adds `observation`: the same window element read again after the
one action (or after a refusal, read-only), using `ax_tree`'s node shape and
`text_limit`; `window` is an object containing its title and available window ID.
The tree is bounded by this call's `max_nodes` (default 600; `ax_tree`: 150). It spends the same `timeout_ms`: the read gets what is left,
the window's facts included (`budget_exhausted` when nothing is). The
receipt is printed once complete (after the readback and `front_after`) and
before the read starts, so a read that fails, runs out or is
cut off by the helper's timeout (`helper_stopped`) leaves the action's receipt
as it was: the top-level outcome is always the action's. A helper stopped
before that line, with or without `observe`, leaves no receipt: the outcome is
unknown (the action may have run), as below. A call carries one
action at most.

Ordinary desktop tool calls in one response start one at a time in written
order: each starts after the previous call answered or the host stopped waiting
for it (`TOOL_TIMEOUT`). That orders dispatch, not effects: an input left
unknown (an `unknown` receipt, no helper answer, a call still running after
`TOOL_TIMEOUT`) may take effect during or after the next call. When the target
and arguments are already known, group a chosen action and the read of its
result in that response instead of spending a model round merely to request
the read. A **decision** that needs that result belongs to the next round; do
not guess a newly appearing target or stack further inputs whose permission
depends on an earlier result. Do not put dependent calls in an explicitly
parallel batch (a wrapper some clients offer).

For a known semantic target, `element_act(observe=true, until_text=...)` acts
once and waits on the window it acted in, in one helper. After ordinary `key`,
`click` or `type_text`, follow with `ax_tree(app=..., window=...,
until_text=..., timeout_ms=...)` in the same response when the window is
already known. On local macOS the read selects its window when it starts. To
read the same window after input, pass the integer `window_id` from `window_list`.
AX treats a digit-only string as an ID too: for a window titled `"42"`, pass
its listed ID, not its title. Other titles are looked up again and must match
exactly one window at read time. Without `window`, the read takes the app's
focused window (else main, else first), so an inspector that came forward can
satisfy `until_text` instead of the intended document. Choose text specific to the result,
not the search query already echoed in a field: an echo or a nonempty tree is
not readiness.
If no useful text predicate is known, a short bounded `wait(ms=...)` then
`ax_tree` or `screenshot` in that response is available; inspect that result
before choosing more input. Waiting alone does not prove the app finished.

Each call keeps its own receipt: the grouping is not a transaction, and the
following read is not conditional on the action's success. A read describes its
window, not the earlier input: a match does not make an `unknown` action
completed, nor does `not_observed` make it unsent. Check **all** the receipts
before continuing; never blindly repeat an uncertain input.

With `observe=true`, `until_text="expected text"` polls only that observation;
the action, target selection and AX exposure are each done once. The checkpoint
still precedes the first observation. Choose a positive piece of expected UI
text, such as part of the loaded thread, rather than treating a nonempty tree
as readiness. The match is a literal, case-sensitive substring within one
returned `title`, `description`, `value` or `url`; it never joins fields or
matches unseen text beyond `text_limit` (the legacy `label` is not searched).
Use `text_limit` large enough for the expected text and `include_web=true` when
it belongs under an AXWebArea. `matched` returns the read it was found in,
whose `truncated_by`, `errors`, and text length fields still disclose cuts. At
the deadline, `not_observed` means the last read was whole and did not show the
text, not that the app lacks it; any cut (skipped web content, `max_nodes`,
clipped text) leaves `unknown`. A read the deadline or a failed element cut
short, or one that returned nothing, never replaces an earlier read that
finished its walk: that tree comes back with `tree_read`, `tree_age_ms` and
the `latest` read's loss, as `unknown`. A lost window ends with `window_gone`
and no tree, a read that raised with `read_failed`. Without `until_text`, the
single-read behavior is unchanged.

On local macOS, `ax_tree` and `element_act` first request app-local accessibility
exposure with Electron's documented `AXManualAccessibility=true` attribute. The
one attempt runs under the AX messaging timeout before window selection, and
spends the action's existing time budget. `ax_exposure` records its status and
AX error code: `accepted` confirms the request only, `unsupported` is ordinary
for other applications, `unknown` means a timeout, and `failed` retains other
errors. Reads and actions still use their normal selection and verification;
there is no retry, readiness assumption, activation or input fallback. This
changes the target's accessibility exposure, not macOS accessibility settings.
See [Electron's client-side documentation](https://www.electronjs.org/docs/latest/tutorial/accessibility#macos).

The receipt separates `dispatched`, `action_outcome` and `element_after` from
`front_before`/`front_after`. A completed AX call is not proof of the goal;
verify the application's result. `CannotComplete`, a missing helper answer or
a timeout can follow an effect: re-observe, never blindly replay. A failed
readback does not erase an already completed action. Unsupported controls
require a deliberate choice of another method, never a hidden foreground fallback.

For foreground work, announce the handoff before activation. After the one-shot
`activate_app`, use targeted inputs with `raise_policy="never"`: switching to
another app then makes the next call refuse instead of taking the front back.
Wait for the owner's return and obtain a fresh observation before continuing.
Omitted policy remains `allow` for existing explicitly requested foreground
work. Untargeted input is global and belongs to the same announced handoff,
not background collaboration. Existing task Pause/Stop prevents later tool
starts; it cannot retract an admitted OS action. Front checks are not an
exclusive desktop lease, nor a guarantee against a switch during dispatch.

Acting in a named application (`app=`):

- `click`, `double_click`, `triple_click`, `left_click_drag`, `mouse_down`,
  `type_text`, `key`, `hold_key` and `scroll` take an optional `app`: a running
  application's name (case-insensitive), its bundle id or WM_CLASS, or
  `pid:<n>` copied from `window_list`; on X11 and OSWorld also a window's exact
  title or its `0x…` id. Resolution is exact: no prefix or substring guessing
  (on X11 and OSWorld a substring hit is returned as a candidate, so the exact
  name can be given; macOS and SSH answer with the running list; the one
  looser form is the WM_CLASS rule in the X11 row below, where `wmctrl` joins
  instance and class with a dot).
  On X11 and OSWorld the target is a set of windows: the one window for a
  title or id, every window of that WM_CLASS for a class (a process may host
  several classes, as LibreOffice's Writer and Calc do), every window of the
  process for `pid:`; "in front" means the active window is one of them. The
  tool resolves the name against the running list without launching anything,
  with `raise_policy="allow"` brings it forward if needed, then verifies the
  front before input. `never` refuses instead of activating and attempts no
  switch (`target_lost`, or `front_unread` when the front is unread). Two matches are
  a refusal that lists the candidates; an application that is not running is
  a refusal that lists the running applications; one that did not come to the
  front (macOS 14+ may refuse activation from a background process) is a
  refusal that names who is in front; a front that could not be read after
  the switch is the refusal `front_unread`.
  A refusal sends nothing and carries no effect mark (a confirmed switch
  before it keeps its own, `activation_done`). An empty `app` (what a voice model
  sends for an unused optional field) means "untargeted": the input goes to
  whatever is in front, as before.
- A `key` sequence (`'down down return'`) validates every step before input or
  activation, applies the raise policy once, and rechecks the front before
  every later step: when the named application
  (or window) has left the front (a `cmd+tab` in the sequence, the owner
  switching away, a sibling window of the same process coming forward for a
  title-named target, a window of the class that was not listed with a
  class-named target, such as a dialog a step opened) the remaining steps are
  not sent (`target_lost`,
  `steps_done` says how many ran); a confirmed switch before a step that could
  not be sent keeps its mark (`activation_done`). Without `app=` every step
  goes to whatever is in front at that moment, and the receipt names each
  step's recipient when they differ (`steps_delivered_to`, `"unknown"` for a
  step whose front could not be read). `key` asks `get_stop_state` before a
  command that can raise the target and again before each chord. On macOS the
  activation helper also resolves the app. X11, OSWorld and SSH check after
  resolving it, just before requesting the switch. Each chord checks after
  the local front recheck or before the guest's own front probe. A refusal
  returns `status: stopped` with the host's reason. A confirmed switch keeps
  its receipt. The remaining chords stay unsent. Stop can arrive between
  a check and its command. A hold includes the release, and a drag stays whole.
  On a sequence that stopped, `dispatched` describes the attempted or refused
  step; `steps_done` counts the earlier completed steps. A lost reply leaves
  dispatch unknown (`null`) unless a complete refusal proves that step was not
  sent (`false`). A tool's registered budget covers one input's worst case
  (`type_text` 180 s, the other inputs 90 s, `move` and `mouse_up` 60 s), not a
  long sequence: when the host's budget ends a call, no receipt comes back.
- `move` and `mouse_up` never change which application is in front: a drag
  must end where it started.
- Keyboard focus follows the switch and stays there, as if the owner had
  clicked the application; nothing moves it back. Do this only when the owner
  asked for an action in that application (owner decision 27.10.2026).
- Where an application has its own commands (macOS: `scriptable: true` in
  `window_list`; AppleScript/JXA through `run_command`/`run_script`, e.g.
  `osascript -e 'tell application id "com.apple.iWork.Keynote" to show next'`
  while a presentation plays, or `set current slide of front document to
  slide 2` in the editor), prefer them: they do not depend on which window is
  in front and they can read the state back (`slide number of current slide`).
  A keystroke is the right instrument only where no such command exists, and
  the key that means "next" differs per application and per mode (Keynote
  advances on Right Arrow while presenting, Down Arrow in the editor's
  navigator).

Coordinate contract:

- Mapped input requires the screenshot's `observation_id` and coordinates in
  its image space. A missing, expired or mismatched mapping refuses before
  activation/input; there is no implicit raw-coordinate fallback. The binding
  covers the connection, resolved destination, backend and observed geometry,
  not unchanged page content: obtain a fresh observation after UI changes.
  `raw=true` explicitly selects measured native input coordinates and bypasses
  remapping. A coordinate-free `mouse_up` remains usable to release a hold.
- macOS input consumes LOGICAL points while screenshots are physical pixels;
  the stored transform folds the Retina scale in, computed from the captured
  display's own CoreGraphics bounds (a second display no longer stretches the
  scale), including a negative origin for a display left of or above the main
  one (the input events carry those absolute global points, locally and
  on a Mac over SSH; on a Mac negative raw coordinates are valid input, while
  an X11/Wayland desktop and an OSWorld guest, which have no screen space left
  of or above their origin, refuse them before any call, also when a stored
  transform maps a point there: a screenshot of another display or backend,
  so take a screenshot of this desktop first). Missing or non-positive display
  bounds yield a capture-only result, not a guessed Finder-union mapping. SSH Mac
  capture and mapping use the same primary display; unavailable geometry also
  means capture-only. Raw coordinates require independently verified native points.

Input receipts (the same contract on every backend):

- A successful input call returns `observed_effect: true`: the input command
  ran and reported success. It proves dispatch, not that the screen changed or
  that the task's goal was met; the host's task result review reads it as
  work the task produced.
- An input receipt carries place facts where known: `delivered_to` (the
  application or window in front when input was dispatched: app, pid, bundle
  id or class, window id and title where the backend knows them; `"unknown"`
  when no reader answered), `front_before` (the earlier front when switching),
  `front_after` (who was in front when the tool
  read again after the input: present when that is another place than
  `delivered_to` (another window where the backend knows windows, else another
  application) or when `delivered_to` is unknown; an observation, not proof
  that the input caused a change), `target` (with `app=`: what was requested
  and resolved, `verified` in front before dispatch, `activated`,
  `already_front`, `method`, `waited_ms` (on a remote: the host's round trip
  for the switch); `activated` is `null` for an unconfirmed switch: the target
  came forward but the front before was unread, the front after the switch
  could not be read (on a remote, after a switch command that did not fail), or
  on a local Mac the activation helper gave no answer or its System Events
  request was refused, failed or unanswered, even with the target now in front;
  otherwise it is `true` when another place was read in front before and the
  target afterwards, and `false` when the target was already in front or was not
  read in front after the switch), `helper_stderr` when the input helper printed anything, and one
  `note` saying what the tool observed. A front observation never proves the
  focused element took the input.
- `dispatched: false` says the input was not sent: for example a refused combo,
  target check, deadline, failed clipboard write, helper that could not start,
  or helper's explicit refusal before posting a key, text or paste chord. The
  refusal names its reason and, if observed, `front`, not `delivered_to`.
  `dispatched: true` says the attempt ran, not that it succeeded. An incomplete
  result is `ok: false` and names `front_at_dispatch` when observed. A lost reply
  has `transport_failed: true` and `dispatched: null` unless a complete refusal
  establishes that no input went out. For a stopped key sequence, the receipt
  names the last attempted or refused step's dispatch and retains earlier steps.
- A cut reply can still carry complete evidence: posted counts or a chord the
  helper reported, a verified switch (`activation_done`) and a finished clipboard
  write (`clipboard_done`, `clipboard_replaced: true`). These effects survive
  failure independently. No clipboard evidence means its state is unknown; a
  failed write says `clipboard_failed` and no chord was sent. An unknown outcome
  is not safe to repeat. Observe the target again before deciding what to send.
- On a local or SSH Mac, the input program (`input_events.js`) and the paste
  chord program check before posting anything whether the process may post
  input events (`CGPreflightPostEventAccess`, prompt-free; the grant first) and
  whether every key a chord names exists in the active keyboard layout (a key
  sequence looks all its characters up in one call that posts nothing, after
  any switch to `app=` and before its first step, so in the target's own layout
  `key("return Ж")` on ABC sends no Return; a lookup that cannot be read is
  `layout_unread` and sends nothing, as is a layout without key data, for a
  single shortcut and the paste chord too; a switch
  before it keeps its mark, and the front is read again after the lookup, so a
  window the owner switched to meanwhile gets no key, and the receipt names who
  received the first key, or who was in front when it was refused, as read then); either refusal posts
  nothing, warns on stderr and exits 0. Such receipts are `ok: false` with
  `reason: permission_denied` / `untypable_characters` / `layout_unread`, no
  input mark and `dispatched: false` (a completed
  clipboard write or switch before it keeps its own, `clipboard_done` /
  `activation_done`); the error names what was not sent (the input, a shortcut,
  the paste chord). Every refusal for a missing grant carries one structured field
  (input, display and window screenshots, the window session, `ax_tree` and
  `element_act` without Accessibility alike),
  `refusal`: `{"capability_unavailable": true, "permission": "post_events" |
  "accessibility" | "screen_recording" | "automation_system_events",
  "repair": "owner", "where": "System Settings > Privacy & Security > …"}`
  (`reason` stays the string code). Local `capabilities` preflights do not probe Automation or request consent.
  A successful answer names the
  permission the call proved it holds, `permissions_available`: `post_events`
  for input the program reports it posted (its count, or the chord program's
  key line; an exit 0 without either proves nothing), local or on the SSH Mac,
  a key sequence included, `screen_recording` for a live window stream and a macOS
  screenshot whose preflight read `granted` (an unread preflight still captures
  but proves nothing) and for a window capture, `accessibility` for `ax_tree`,
  `element_act` and a window `begin` that read it as trusted. A window session
  the system ends for a withdrawn Screen
  Recording grant (-3801) answers its next frame with the same `refusal`. A local
  display `screenshot` without the Screen Recording grant (read with the display
  list) is refused the same way, `note: "nothing was captured"`, instead of
  returning the wallpaper. With `app=` the switch runs before the input program
  reads the grant, and keeps its mark.
- A macOS receipt names its method: `cg_events` (pointer, wheel, keys),
  `unicode_events` (typed text), `command_chord`, or `paste`. Typed text also
  says `chars_sent`, `chars_total` (graphemes) and `override_only`: characters
  no key of the active layout gives, sent on a neutral key with only their
  Unicode string; an application that ignores an event's string (some remote
  desktop clients, virtual machines, games) drops exactly those, so use
  `via=paste` there. A report from the input program says how many events it
  `posted`: one that posted nothing (an empty text) carries no input mark, and
  one that stopped part-way (its own deadline, a failed post) keeps the mark
  with the counts of what went out. The receipt's `cmd` shows the operations as
  readable JSON, the text as typed.
- A confirmed switch (`activated: true`) before a failed or dropped input keeps
  the mark (`activation_done`): the front changed, which is an observed effect.
  An unconfirmed switch (`activated: null`) carries no mark.
- An input of several steps that fails after earlier steps succeeded returns
  `ok: false` with `steps_done` and keeps their mark. If the interrupted step's
  own SSH probe named the front, `front_at_dispatch` names it separately from
  the first step. Later steps did not start. A refusal, read, `wait` or
  `remote_exec` carries no input mark (an earlier switch or clipboard write
  keeps its own). A helper the
  OS could not start (`helper_not_launched`) never ran: `dispatched: false`. `activate_app`
  carries the mark only for a confirmed switch (`activated: true`); a target
  already in front (`false`) or an unconfirmed switch (`null`) has none.

Observation without images (`ax_tree`, `window_list`):

- macOS: a pure-ctypes Accessibility client runs in a short-lived helper
  process (`macos_native.py`), so a stuck application can be cut off and a
  native fault never reaches the host. Each node is read in one multi-attribute
  call under a messaging timeout set for the whole helper process (through the
  system-wide element, so it reaches every element the walk touches); the walk
  is breadth-first from the focused window (`root=focused` starts at the
  focused element), stops at `max_nodes` (default 150, ceiling 2000) or
  `timeout_ms` (default 3000, ceiling 15000) and names every cut in
  `truncated_by`: a node's children are requested up to the remaining node
  budget plus one, so a wide list is cut by `max_nodes` (named whenever the
  budget left children unrequested, whether or not the visited count reached
  it) and the node records `children_unread`; a node or a children list
  the application failed to answer is a cut too (`read_errors`: that subtree
  is not requested, `errors` counts the failures by attribute); web content (`AXWebArea`)
  is skipped unless `include_web=true`. `app=` is resolved in the same helper
  process. Nodes carry `id`, `depth`, `parent_id` (absent on the root), role,
  `label` (the title, else the description; at most 200 characters and no
  length of its own: the whole texts are `title` and `description`), `title` and
  `description` separately, `value`, `url` (a link's AXURL as an absolute
  string), bounds, `enabled: false` and `focused: true` (only those values), a
  boolean `selected` where reported and `unread` naming failed attributes, all
  from the same one read per node. `text_limit` (default 200, ceiling 100000)
  is the characters kept per title, description, value and url; a cut one of
  those four gives its whole length in `<field>_len`, so a larger `text_limit` (or
  `window=`/`root=focused` to narrow the read) brings the rest. An attribute the application failed to answer
  (an error other than ordinary absence) is counted in `errors` by attribute,
  and an element none of whose attributes could be read is a failed read, not
  an empty node; `marks` number the elements of the marked roles with centre
  points in input space (`raw=true`): a mark is a position, not proof that
  the element reacts to a click. A failed read is `ok: false` with its reason
  (`not_running`, `accessibility_untrusted`, `no_window`, a busy application,
  `accessibility_read_failed` when not one node could be read); it never
  answers with a process list. Measured on 27.10.2026: the old
  AppleScript `entire contents` walk took 18–31 s on a 37-node window; this
  reads it in 1.6 s cold and 50 ms warm.
- `window_list` never renders an unread fact as `false` or `[]`: a window list
  the Accessibility API refused says `windows_unread` (a window attribute it
  refused is listed in that window's `unread`, never shown as `false`; a window
  nothing of which could be read has `unread: {window: <error>}`), an
  unread front leaves the per-row `frontmost` out and says `front_unread`
  (on every backend), a listing that failed is `ok: false`. On X11 and OSWorld
  a row is `frontmost` when it is the active window, not merely a window of
  the active process.
- Linux: no element reader in this skill (`ok: false`, `reason: unsupported`,
  with the window rows); OSWorld remotes return the guest's whole accessibility
  tree (opt-in in the bridge; `app`, `root`, `max_nodes`, `timeout_ms` do not
  apply there); SSH Macs answer `unsupported`.
- Who is in front is read fresh on every call (macOS `lsappinfo`, X11
  `xdotool getactivewindow` matched to the `wmctrl` rows), never from a cached
  AppKit value.

Backend matrix (honest limitations):

- macOS: `screencapture` + `osascript`; `sips` for downscaling;
  `lsappinfo` for the frontmost application; the native helper for windows,
  activation, the element walk, grants and displays. Activation tries AX
  `AXFrontmost`, then `NSRunningApplication`, then System Events, accepting
  each only after a fresh read shows the target in front within `wait_ms` (a
  request the OS accepts and ignores, or completes slower than that, falls
  through to the next). If targeted activation needs System Events, macOS may
  show its Automation dialog. The script waits up to 5 s for a reply; its native
  helper has a separate overall timeout. A timeout does not prove that macOS
  refused or that no dialog appeared. A refusal (`-1743`), failure or unread reply
  withholds the input even if the target is now in front. `activated: null` leaves
  the switch unconfirmed. Let the owner finish any pending dialog and re-observe
  before acting again. There is no automatic retry. If the installed app lacks
  the Automation declaration, only a new signed app build can add it; an
  ordinary core Update cannot. Declaring Automation does not grant consent. A
  successful `activate_app` or targeted input (including a key sequence) reports
  `automation_system_events` only if this call's System Events script succeeded
  and the target was verified in front. An already-front target or a different
  activation method does not establish the grant. Without positive display
  bounds the image is capture-only; Screen Recording evidence remains separate.
  Pointer, wheel, keys and text are CoreGraphics
  events posted by the skill's own JavaScript for Automation program
  (`input_events.js` through `osascript -l JavaScript`, built by `mac_input.py`),
  under the grant to post input events (Accessibility; no Automation grant);
  every event carries the skill's mark in `kCGEventSourceUserData`. `click`
  takes left, right and middle with a real click count (double and triple
  register as such); `left_click_drag` posts the way between its ends;
  `mouse_down`/`mouse_up` take any button, and a `move` while a button is held
  is a drag; `cursor_position` reads the pointer without posting anything;
  `scroll` posts wheel lines at the pointer (up/down/left/right, one line per
  step). The window under the pointer receives them, whichever application
  `app=` verified in front: move the pointer over the window first (`move`).
  `hold_key` holds any key or modifier combo, and on an error or at its own
  deadline (below the helper's timeout) the program posts the prepared release
  of everything it pressed, in its `catch`, last pressed first. In `key` combos
  the base key is tapped while modifiers are held (`cmd+s` = hold cmd, tap s).
  On a local or SSH Mac and on X11 a letter's case under a modifier adds
  no Shift (`cmd+S` = `cmd+s`; Shift is named: `cmd+shift+s`), and a bare `A` is a
  capital. On local/SSH Macs, Command plus one printable character presses the
  key that gives that character under Command in the active layout. One only
  Command and Shift give adds Shift on the key an app reads as it: its
  Command+Shift character, or its Shift character where the layout ignores
  Shift under Command (`cmd+?` on ABC is Command, Shift and /). Name a
  shortcut by that character: under a Cyrillic layout `cmd+g`, while its own
  letters (`cmd+п`) are refused, never typed. A missing key or posting grant
  refuses before posting. An ordinary Command+Shift key also wins over a
  Command-only keypad key. In `key` or `hold_key`, a literal plus is `+` on
  its own or the final key in a combo such as `ctrl++`; for literal text
  use `type_text(text="*+")`. Other combos with a character press the key that
  gives it in the active layout alone, with Shift, with Option or with both
  (those are then added; `å` on ABC is Option+A); a dead key is never that key,
  and a character the layout lacks is refused before anything is posted. For these combos
  and ordinary typing, a non-keypad key wins even when it takes a modifier; to press
  the keypad explicitly, use a named key such as `num-plus` or `num-multiply`. A
  modifier alone (`key("shift")`) is pressed as a modifier, its flag on the way
  down. Named keys are layout-independent virtual key codes (`return`, `tab`,
  arrows, `home`, `end`, `page-up`/`page-down`, `f1`–`f16`, the keypad), posted
  with the class flags a keyboard gives them (arrows Fn and NumericPad, F-keys
  and the navigation block Fn, the keypad NumericPad), which Ctrl+arrow
  shortcuts need, never a modifier someone holds. `mute`, `volume-up`,
  `volume-down`, `brightness-up`, `brightness-down`, `play-pause`,
  `play-next`, `play-previous`, `keys-light-up`, `keys-light-down` and
  `keys-light-toggle` are the system key events a keyboard's media keys send.
  `type_text` sends each grapheme as one key-down/up pair carrying its own
  Unicode string, in any layout and script (Cyrillic under ABC, Latin under a
  Russian layout, emoji, accents), on the key that gives the character when
  the layout has one (a dead key never is: such a character goes on the
  neutral key with its string); a line break (`\n`, `\r` or CRLF) is Return.
  Direct typing uses the original call's first 170 s, including target selection
  and switch, and leaves 10 s of the 180 s host timeout for startup overhead and
  the receipt. After targeting, the text program gets its own size-based budget
  within the remaining time. Optional front reads cannot spend the receipt
  reserve. `typing_budget_exhausted` means no typing helper started; a verified
  switch stays reported. The skill's own
  POSIX commands reach an SSH Mac as UTF-8 bytes on ssh's stdin (`ssh -T`),
  read whole and run by `/bin/sh` whatever the account's shell (tcsh
  included). A `remote_exec` script is ssh's argument, for the account's own
  shell, while the host can start it so (Windows: the quoted command line up
  to 32,767 UTF-16 units; elsewhere an argument up to 128 KiB); a longer one
  goes on stdin, is read whole and then run by the account's own shell, not as
  a login, with its stdin closed, so it keeps its shell's syntax. That shell
  still receives one `-c` argument: scripts that exceed the remote Mac's
  argument-plus-environment limit fail with the system's error. No remote file
  is created to work around it.
  `key(cmd+v)` sends only the shortcut, without changing the clipboard.
  `type_text` with `via=paste` writes the clipboard (`pbcopy`, given
  UTF-8 and told so whatever locale the process inherited, as over SSH) and
  pastes with Command and the key that gives `v` under Command in the active
  keyboard layout, with exactly the Command flag (an `osascript` JavaScript
  program, the same over SSH, posting under the same grant), after the target
  was verified in front. A target refusal leaves the clipboard alone; a paste
  chord refusal can come after the write and the receipt keeps that effect. Use
  paste for long text or an application that ignores typed strings.
  Neither the layout's typed
  `v` nor a fixed US key is that key everywhere (measured on an AppKit Edit
  menu: Russian – PC, Dvorak – QWERTY ⌘, Dvorak); a layout with none
  (Turkmen) is `untypable_characters` and nothing is posted. `helper_stderr`
  names the key sent; a dispatched paste does not prove the focused element
  took it. `via` accepts `type` or `paste`; anything else is refused.
  Not yet measured on a real Mac (the events were checked only against inert
  stand-ins): whether natural scrolling flips the posted wheel direction, and
  which applications ignore an event's Unicode string.
- Linux X11: key/hold validation also requires loadable `libX11` (discovered by
  `ctypes.util.find_library`); missing validation refuses without sending a prefix.
  `xdotool` (input and the active window), `gnome-screenshot`/`scrot`
  (capture), `wmctrl` (window rows and `app=` activation through
  `wmctrl -i -a`, verified with `xdotool getactivewindow` matched to the rows,
  so no `getwindowclassname` is needed), ImageMagick (downscaling). Targeting
  needs both wmctrl and xdotool: without xdotool a switch cannot be verified
  and targeted inputs are refused. A name is matched exactly against the
  WM_CLASS as `wmctrl -x` prints it (`instance.Class`: the whole string, the
  part before the first dot or the part after a dot, so `Firefox` names
  `navigator.Firefox` and `Gimp-2.10` names `gimp-2.10.Gimp-2.10`; a fragment
  between dots never does), the window title or `pid:<n>`/`0x<id>`; a class
  is every window of that class, `pid:` every window of the process, a title
  or id that one window, and a window the X server has no pid for is itself.
  A class that is not in front is brought forward through its first-listed
  window (`wmctrl` lists the oldest first): name a window by its title to
  choose one. Window rows are parsed from `wmctrl` text, so a title that
  contains a newline can forge a row (a web page title cannot).
  Function keys and case-sensitive keysyms are supported (`f5`→`F5`,
  `XF86AudioPlay` as-is).
- Linux Wayland: `ydotool` (pointer + typing; requires a running `ydotoold`)
  or `wtype` (typing only), `grim` or `gnome-screenshot` (capture). `xdotool`
  does NOT work on Wayland. `key`, `hold_key`, `app=` targeting and
  `window_list` are **unsupported** on Wayland (the compositor exposes no
  window list or activation to other programs; with `wmctrl` present only
  XWayland windows are listed, and the result says so); the refusal names the
  session so the owner can bring the application forward.
- Remote OSWorld HTTP: `screenshot` uses `GET <target>/screenshot`; input and
  `remote_exec` use `POST <target>/execute`, matching OSWorld's in-VM
  `pyautogui` channel. The runner writes an `osworld_http` connection before
  each task. `app=` is resolved from the guest's `wmctrl -lpxG` rows (the same
  exact matching as local X11), activated by window id (`wmctrl -i -a`) and
  verified by polling `xdotool getactivewindow` up to `wait_ms`; every input's
  guest program reads the active window (`id|pid|title`, two `xdotool` calls
  per read, a third for a window without a pid, the title base64-encoded so that nothing a window is called can
  look like a marker) before and after the action in the same call and withholds a targeted input
  when the active window is not one of the target's windows (`target_lost`)
  or could not be read (`front_unread`); a switch observed earlier in the call
  keeps its mark. The probe cannot raise: for an untargeted input a probe
  failure leaves the place unknown and never fails the action. A targeted
  `type_text` makes one switch for the whole call; a withheld or refused paste
  is final (never retried by typing); a clipboard program that ran and failed
  (`pyperclip` or `xclip` absent) falls back to `typewrite` once with the same
  switch; a remote call that did not answer (`transport_failed`: the paste may
  have run) is final, nothing is retyped, with or without `app=`. With `app=""`
  the action, its exit-code reading and the clipboard/typewrite routing are
  otherwise unchanged, and two calls the base sent are refused before any
  call: a provided negative point for `mouse_down`/`mouse_up` (the base
  pressed at the pointer) and a point that a stored transform of another
  display maps outside the guest (the base clicked the scaled point); what changed on
  the benchmark path is the probe around the action (markers are stripped from
  the returned output), `activate_app` in the tool list, `app` in the input
  schemas and `window_list` answering parsed rows from a base64-encoded
  listing (the last line before its separator, so a login-shell greeting
  cannot hide the windows; `ok: false` when the guest printed no listing or
  one that does not decode); no text a window
  shows can reach the readers as a separator or a marker. Honesty guarantees on this
  backend: `scroll` clicks are 1:1 wheel detents (not multiplied); non-ASCII,
  angle brackets, multi-line or long `type_text` (or `via=paste`) is pasted via
  the in-VM clipboard (`pyperclip` + `ctrl+v`, ASCII `typewrite` fallback) so
  Unicode is not silently dropped; every action's `ok` reflects the guest
  process `returncode`/`status` (HTTP 200 alone is not success); `key`
  `backspace` presses BackSpace and `fwd-delete` presses forward Delete, and a
  letter reaches pyautogui as written (`ctrl+C` = `hotkey('ctrl', 'C')`);
  screenshots are capped at 20 MB and PNG-validated before use.
- Remote SSH macOS: `screenshot` uses remote `screencapture` + `scp`; input runs
  the same input program's source through the Mac's own `osascript -e` (Command-alone
  shortcuts/paste: the shared chord program), so nothing is installed there; wrapped
  so the same ssh call reads the frontmost
  application before and after and withholds a targeted input when the target
  is no longer in front. `app=` is resolved from the Mac's `lsappinfo list`
  (name, bundle id, `pid:<n>`; nothing is launched) and activated by pid
  through System Events (only the integer pid enters the remote command, never
  the name), verified by polling `lsappinfo front` up to `wait_ms`. A completed
  SSH call can verify the target even if remote System Events failed, unlike the
  local path. If SSH times out, fails or the client is killed, complete front
  observations and any proven switch survive (`activation_outcome_unknown`),
  but any requested input is withheld. Standalone `activate_app` reports the
  switch and fronts without an input-dispatch field. The typing budget leaves 8 s for
  SSH connection setup and 3 s for the front reads and reply; a slower
  connection or stalled read can still cut the answer. A cut reply
  (`transport_failed`, generally `ssh_failed`) keeps complete reports
  from either stream, before shortening the displayed diagnostics: front,
  clipboard write, or input the helper reported posting. It leaves the rest
  unknown (`dispatched: null` unless a complete refusal establishes that nothing
  was sent). A cut layout lookup never starts the key sequence, even if the
  interrupted reply contained a positive lookup. An ssh that exits 0 while the
  remote shell printed none of the wrapper's lines ran no script (ssh gave it
  no stdin, as `StdinNull yes` for that host does): `remote_script_not_run`,
  `dispatched: false`. The programs' stderr is read the same
  way as locally, and the wheel, the middle button and `hold_key` work as locally. `type_text` with `via=paste` writes the Mac's clipboard
  (`pbcopy`, told the text is UTF-8 whatever locale ssh forwarded) and pastes
  with the same chord program through the Mac's own `osascript` in the same
  ssh call. A failed write reports `clipboard_failed` and sends no chord; a
  missing clipboard marker does not show which stage ran. SSH paste refuses
  embedded NUL (`clipboard_nul`) or unpaired Unicode surrogates
  (`clipboard_invalid_utf8`) before switching or connecting. `window_list` and
  targeting read one application inventory protocol on either SSH stream (no
  window titles over SSH); a failed listing is `apps_unread`,
  an unread front says `front_unread`. The remote Mac must have
  Screen Recording, Accessibility (input events, for the process the SSH session
  runs as) and (for activation) Automation grants configured by the owner;
  `test_connection` checks that `screencapture` and `osascript` are there. This skill does not install or store private SSH
  keys.

Connection registry:

- Connections live in `data/state/skills/unix_computer_use/connections.json`.
- Default active connection is `local`.
- `add_connection` can add `osworld_http` or `ssh_macos` connection metadata, but
  it never accepts private key material.
- For SSH, configure `~/.ssh/config`, `IdentityFile`, and/or `ssh-agent`
  yourself. If auth fails, `test_connection` tells you what to fix.
- Agents should add/test/activate connections only when the user or a benchmark
  runner provides an explicit target. They should not scan for arbitrary remote
  machines.
- A disabled active connection FAILS CLOSED: action tools return an error rather
  than silently falling back to the local desktop (an action aimed at a remote
  target must never land on the host).

Permissions note: the remote backends require the `net` permission. This skill
declares `net`, `tool` and `subprocess`. None needs a separate skill grant.
The owner still chooses which MCP server to connect and grants macOS access.
Only use a configured connection to an explicitly provided target as above. An owner who turns the skill off keeps it off across
updates. The reads declared in the manifest (`window_list`, `ax_tree`,
`capabilities`, `cursor_position`, `list_connections`) skip the per-call safety
check and are available to observe-only consciousness (owner decision
27.10.2026); `screenshot` and every input stay checked.

Layout: `plugin.py` (registration, coordinate contract, local input),
`place.py` (targets, activation, the receipt composer `_finish` shared by every
transport, window rows, element reads), `remote.py` (OSWorld and SSH
transports), `macos_native.py` (the helper process), `input_events.js` and
`mac_input.py` (macOS pointer, wheel, keys and text as CoreGraphics events, and
the structured grant refusal), `paste_chord.js` (the macOS paste chord, local and over SSH),
`ax_semantics.py` (verbs, menu rule, selectors), `window_session_server.py` (the MCP server),
`macos_stream.py` (sessions), `ax_window.py` (a window held without capture),
`window_actions.py`, `window_program.py` and `window_changes.py` (actions, programs, tree
differences), `window_samples.py` (stream samples and watches), `window_frame_evidence.py`
and `macos_window_input.py` (image-bound presses), `window_lifetime.py`, `window_stop.py`
and `macos_process.py` (stream end proof, Stop check, application identity) and
`macos_cursor.py` (the pointer). `window_preview.py` serves Live and Guide and
keeps track of who has control. The skill intentionally
does not hide OS permission requirements, and missing backends produce explicit
errors with the capability report instead of guessing. The agent should prefer
semantic application APIs when available and should ask the human before
destructive or sensitive UI actions.
