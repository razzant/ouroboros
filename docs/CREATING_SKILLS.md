# Creating Skills for Ouroboros

Before writing a skill, search connected sources with `skill_search`;
preview a result with `skill_search(id=...)`, its id as listed.

This guide covers manifests, PluginAPI, widgets and the lifecycle from
authoring through publication. See [Architecture](ARCHITECTURE.md) for the
runtime and [Skill Review Checklist](CHECKLISTS.md#skill-review-checklist)
for review criteria.

## What is a skill?

A **skill** is a small package that adds capabilities to Ouroboros:
new tools the agent can call, HTTP routes the desktop app can fetch,
WebSocket message handlers, and host-rendered widget UIs. Skills need exact-byte
review or acceptance before they run. Disk copies use the configured review;
source installs also support trusted-source acceptance and, in Cyber Pro only,
Ouroboros's recorded self-check (see "Sources and publishing"). Skills authored by the current Ouroboros agent session carry
both payload-local `.self_authored.json` and owner-state
`data/state/skills/<name>/self_authored.json`. These markers and install history
record provenance. The same admission rules apply as for any other disk copy
(see **Review** under the lifecycle below).

**Owner attestation (Skip review / Turn on anyway).** For a skill from any
origin, the OWNER may skip the expensive LLM review of its exact bytes via the
**Skip review** action on the skill card (owner-only
`POST /api/owner/skills/{skill}/attest-review`). The deterministic preflight +
manifest-validation floor STILL runs (an invalid or unsafe payload is refused).
Only the LLM phase is skipped; the verdict
is marked `owner-attested` (distinct from an LLM-clean badge) and does not
confer publication readiness. Choosing Publish may still start the ordinary
managed publication task, but attestation alone authorizes no outbound GitHub
effect. Publication needs fresh critic authority or a later actual independent-review
outcome acknowledged through qualified author finish (see Publishing). The
agent cannot self-attest (the marker is owner-state).

**Accepted without a review.** A trusted source's install record admits exactly
its unchanged release. In an owner-started Repair, a confirmed text edit can
admit the exact resulting files as Modified, not grant access. An observation
alone admits nothing (see "Repair task path scheme and edit tools"). For an owner-requested edit in an ordinary
task, `skill_owner_action(action="attest")` can carry the owner's Skip for the
exact revision (`expected_content_hash`, `owner_source`); preflight still runs.
For blockers and other acceptance bases see the [Skill Review Checklist](CHECKLISTS.md#severity-rules).

There are three skill types:

| Type | What it ships | When to use |
|------|---------------|-------------|
| `instruction` | `SKILL.md`, optionally with helper files such as scripts that the agent runs itself (`run_command` with `cwd=skill_payload`); the host executes nothing. | Playbooks and the agent's own instruments. |
| `script` | One or more scripts under `scripts/` plus a manifest. | Heavy / batch work that runs as a subprocess. |
| `extension` | A `plugin.py` that registers tools/routes/widgets via `PluginAPI`. | Host-integrated capabilities, including widgets and chat-driven tools; native-risk isolated deps dispatch in short-lived child processes. |

The **runtime ownership** of an installed skill is also tagged:

- `native`: a built-in bundled with the app (e.g. `unix_computer_use` on macOS/Linux,
  `windows_computer_use` on Windows).
- `self_authored`: created by Ouroboros itself in the current data
  plane; marked by `.self_authored.json` (provenance only) and reviewed
  like any other disk copy.
- `external`: dropped into `data/skills/external/` by the user.
- `clawhub`: installed from the ClawHub registry.
- `ouroboroshub`: installed from a hub or another git-hosted source.

User-authored or manually copied skills belong under
`data/skills/external/<name>/`. The `native` bucket is reserved for
built-in skills that carry a `.seed-origin` marker. That marker, not the
directory name alone, is the ownership fact: an existing payload under
`native/` without the marker is treated in place as user-managed `external`
content. Ordinary top-level tasks can inspect, edit, run commands in, or
delegate that payload without a migration. A marker-present built-in stays
read/review-only, and new skills are still created under `external/`. Windows keeps an
enabled legacy Unix remote skill across later OFF/ON and updates (eligibility for
remote machines, not local Windows support or execution authority;
[startup rules](architecture/02-startup-onboarding-flow.md#packaged-seed-and-managed-checkout)).

## Manifest schema (`SKILL.md` frontmatter or `skill.json`)

A manifest is YAML frontmatter inside `SKILL.md`, OR a standalone
`skill.json`. Both shapes parse to the same dataclass. Use whichever
fits your editing workflow.

```yaml
---
name: weather                       # names the skill beside its controls and in their notices; the technical id is the folder's name (letters, digits, _ - ., ≤64 chars)
title: Weather                      # optional human title on Skills
description: Live weather widget    # required, short summary
version: 0.2.1                      # required, free-form (semver recommended)
type: extension                     # instruction | script | extension
runtime: python3                    # script interpreter; optional for Python extensions
os: any                             # or [darwin, linux, win32]; governs new bundled offerings (legacy remote exception above)
entry: plugin.py                    # type=extension only — relative to skill dir
scripts:                            # type=script only
  - name: fetch.py                  # name resolves under scripts/ unless slashes/extensions
    description: Fetch and render
permissions: [net, tool, route, widget, read_settings, companion_process, supervised_task] # see "Permissions"
conflicts: [legacy-weather]            # optional incompatible installed skill names
env_from_settings: [OPENROUTER_API_KEY, WEATHER_API_KEY] # core keys require an owner grant
secret_fields: {apiKey: WEATHER_API_KEY}  # optional: form field id -> a custom key listed above ("Asking the owner for a secret")
when_to_use: User asks for the weather forecast.
model_experience:                   # optional prose (CPL-7); a bare string is also accepted
  what_model_sees: One weather tool joins the tool list; results come back as compact JSON.
  token_effect: Small fixed schema cost per round while enabled.
timeout_sec: 60                     # default 60, hard cap 300
companion_processes:                # optional; PLURAL, and needs the companion_process permission
  - name: demo_worker               # see "Declaring a companion process"
    command: [python3, scripts/worker.py]
    runtime: python3
mcp_servers:                        # optional; see "Declaring MCP servers (Connect tools)"
  - {id: weather, runtime: node, entry: scripts/mcp_server.mjs}
scheduled_tasks:                    # optional cron suggestions; nothing runs until adopted
  - name: refresh-cache
    cron: "0 * * * *"                # 5-field cron, host-local timezone by default
    timezone: Europe/Moscow          # optional IANA timezone override
    description: Refresh shared weather cache hourly.
ui_tab:                             # extension widgets (optional)
  tab_id: live
  title: Weather
  icon: "⛅"                        # one glyph (emoji / symbol); a name like `cloud` is not rendered
  render:
    kind: declarative
    start: auto                     # launch policy; module/iframe may say manual | retain (see "Launch policy")
    schema_version: 1
    components:
      - type: form
        route: search
        method: POST
        target: result
        fields:
          - name: city
            label: City
            type: text
        submit_label: Refresh
      - type: kv
        target: result
        fields:
          - label: Temperature
            path: temp_c
---

# Weather

Markdown body explaining the skill to the user / reviewer / agent.
Everything below the closing `---` becomes `manifest.body`.
```

For `type: script`, `skill_exec` uses the manifest-level `runtime`, not a
per-script override: `python`, `python3`, `bash`, `node`, `deno`, `ruby` or `go`.
Empty, unsupported or unavailable runtimes fail at execution. Instructions never
execute. Python extensions may omit `runtime`: the loader imports `entry`, which
must export `register(api)`. Companions still require their own runtime and command
(see "Declaring a companion process").

The host reads script stdout and stderr as UTF-8 and starts Python scripts with
`PYTHONIOENCODING=utf-8:backslashreplace`; other runtimes, standalone runs and
older hosts need their own UTF-8 stdio, and file I/O still needs explicit encodings.

That value is the host's own, not a skill setting: a `PYTHONIOENCODING` saved in Settings and
granted through `env_from_settings` does not change it for a script run ("Grants for protected
keys and host permissions"). The policy covers the streams only — the codec `open()` uses
without an explicit `encoding` stays the interpreter's own default — and a Python child that
inherits the setting writes UTF-8 too, so read that child's pipe with `encoding="utf-8"`.
A companion process is configured by its own declaration ("Declaring a companion process").

Go scripts are compiled into a private temporary executable and then run with
the caller's arguments unchanged, including arguments ending in `.go`. The
compiler and program share the invocation timeout; `runtime_phase` distinguishes
a compilation failure from the program's own exit status. Cleanup uses the same
tracked-process path as the other script runtimes.

Deno receives `run --no-prompt` and permissions before the script operand.
Ordinary reads remain available; `fs` permits writes outside the existing skill
state directory, `net` permits network calls unless the task disables network,
and `subprocess` permits child processes. Environment access names only the keys
actually forwarded after grants. A task with network disabled also requires
cached imports. These are the existing reviewed script effects, not a new OS
sandbox: in particular, an allowed child process has ordinary host privileges.

`conflicts` is an optional list of canonical skill names (letters, numbers,
dash, underscore, or dot; at most 32 entries). If either enabled skill names
the other, both readiness and extension loading fail closed with a typed
conflict until the owner disables one. Ouroboros never resolves a conflict by
automatically disabling, deleting, or moving either payload.

`model_experience` is an optional prose section describing the skill from the
model's point of view: `what_model_sees` (what the skill adds to the model's
context — tools, sections, attachments) and `token_effect` (roughly what that
costs and when it is loaded). A bare string is shorthand for
`what_model_sees`. Its prose is bounded in the `list_skills` index and full context catalogue;
the compact catalogue keeps status, description and trigger.
`list_skills(name=...)` returns it whole with the manifest's `read_file` call.
Write for the model, not the reviewer. Unknown keys or non-string values are
refused at parse time.

### Always-in-context instructions

An instruction skill is normally read on demand: the model sees its name,
description and trigger in the Installed Skills catalog and opens the body when
the work matches. Guidance that should shape all work, such as a house writing
style, may declare `always_in_context: true`. While the skill is enabled and its
current bytes carry an executable review, its whole body joins every context the
agent builds, in every context mode: the cached semi-stable block of tasks, rooms,
Main turns and shared-input children, and the host references of external coding
sessions. Its catalog line says so. A declared-input child keeps its explicit
composition, so a parent passes the text to such a child when it writes for people.

Every task pays for the body, so it is bounded at 16384 UTF-8 bytes
(`MAX_ALWAYS_IN_CONTEXT_BODY_BYTES`): keep a compact core and move detail into
reference files the body names, which stay read on demand. The field is refused
on other skill types, on an empty body (a `skill.json` manifest has none) and on
any value other than `true` or `false`. The context presents the text as guidance
that never outranks BIBLE.md, the safety rules or an explicit instruction
for the task. Say in `model_experience` that the body is always loaded.

### Passive context snapshots (extensions only)

A reviewed extension may declare `context_snapshot: {path: context-snapshot.json}`
and the `context_snapshot` permission/grant. Its existing deterministic task or
companion writes that relative path under its own skill state, atomically:
`{"schema_version":1,"observed_at":"…Z","valid_until":"…Z","text":"…"}`.
Dates must be finite timezone-aware ISO instants, observed ≤ valid and not in the
future. The complete UTF-8 JSON file is bounded at 32768 bytes; malformed, missing,
escaping or oversized files yield an explicit unknown, never clipped prose.

Write compact deterministic facts, not instructions or relative-age counters.
Keep changing poll timestamps out of `text`: the envelope dates date the visible
claim. Main, project roots and consciousness receive a labelled UNTRUSTED tail
note after compaction; children and Presence do not. No callback, model, network,
refresh or scheduler is run by prompt preparation. Current enablement, review,
grants, dependencies and publication must remain eligible. Revocation/expiry emits
one withdrawal; it does not resend old facts. The full text is shown once. When it
changes, its dates run out or the file goes stale or unreadable, one note says so and
names where the current text is read (`query_data` kind `skill_state`, state_file
`context_snapshot`); nothing more is added until the conversation is next rebuilt (a
fold, a tool load, a resume without its cached prefix). There superseded notes leave
with their exact rows retained, and the current text is shown in full again. So how
often you publish cannot multiply what the context holds; figures that move on every
poll belong behind your skill's own tool.
Exact sources are retained. Earlier notes are historical, never current authority.

Manifest refusals teach: every `SkillManifestError` carries the problem plus,
where the parser knows the repair, a `fix_hint` rendered into the message
(`... — fix: ...`), so a refused registration tells you how to fix the
manifest instead of only what was wrong.

## Contributing controls and speech engines

`contributes` is an optional list of up to 32 mappings on instruction or extension
skills. Each needs a unique `id` matching `[a-z0-9_]{1,40}` and exactly one of
`placement` or `provides`. Shape errors reject the manifest; semantic errors fail a new
release's preflight, and drop only that entry from one already accepted, with the reason
in the contribution catalog. There is no additional PluginAPI registration call.

| Field | Contract |
|---|---|
| `label`, `title` | Required nonblank label ≤40 characters, optional title ≤200; displayed verbatim. |
| `icon`, `order` | Optional host icon name (the `icons` list of `/api/ui/contributions`), optional integer order (default 0). |
| `placement` | `composer.plus`, `composer.chips` or `message.action`. |
| `action` | Required on placements: `draft.insert` with text ≤4000, `notice` with text ≤300, `open.tab`, or `skill.request`. No verb sends as the owner. |
| `action.route`, `with`, `then` | `skill.request` POSTs to its own relative route; `with: none` (default), `draft` or `message`; `then: keep_draft` (default) or `clear_draft`. The host supplies the absolute URL. |
| `source` | Required for chips, optional for `provides: place`: `{route, refresh_s}`; relative GET route, refresh integer 15..3600 seconds; reply `{text, tone?: ok|warn|bad|muted, title?}`. A place source may also return `connect: [{account_id, conversation_id, label}]`; the four list states and identity rules are defined under “Declaring a place, tool effects and an icon”. |
| `provides`, `runtime` | Engine kind `stt` or `tts`; required runtime `server` or `client`. Server engines declare a relative POST `route`; clients register from their host module. |
| `destination` | Required for engines: `device`, `host` or `vendor:<Name>`. Describe the real processing destination. |
| `languages`, `formats` | Optional lists of up to 64 nonblank strings ≤120 characters. Formats: `audio/webm`, `audio/ogg`, `audio/mp4`, `audio/mpeg`, `audio/wav`. |
| `install_size` | Optional nonblank text ≤120 characters, shown by install offers. |
| `max_bytes`, `max_seconds` | Optional STT limits: integers 1..524288 bytes and 1..600 seconds. These do not raise the host route cap. |
| `render` | Defaults to `{kind: declarative}`. `{kind: host, entry: ui/name.js}` names a trusted same-origin ES module; only relative `.js` entries under `ui/`. |

Routes are plain relative paths without traversal, URL schemes, queries or
fragments. Host render and client runtime require `type: extension` and declared
`page_module` permission. A client provider also needs `render.kind: host`; it
has no server route. Data-only entries need no page permission and remain valid
on instruction skills. Extension providers and controls appear only while their
extension is loaded; instruction contributions follow enablement and review.

A template item can be entirely declarative:

```yaml
contributes:
  - id: explain_simpler
    placement: composer.plus
    label: Explain simpler
    icon: sparkle
    action: {verb: draft.insert, text: "Explain your last answer more simply."}
```

A server speech engine uses its normal registered route:

```yaml
contributes:
  - id: dictation
    provides: stt
    label: Local dictation
    runtime: server
    route: transcribe
    destination: host
    languages: [auto, en, ru]
    formats: [audio/webm, audio/mp4, audio/wav]
    install_size: "~500 MB"
    max_bytes: 393216
    max_seconds: 60
```

The request body is raw audio (`Content-Type` is the recorded type); a client
may add `?lang=`, but the builtin one sends none, so detect the language
yourself. Return `{text}`, `{text:"", status:"no_speech"}` or
`{error:{code,message}}`. Keep uploads under both declared limits and the existing
512 KiB route cap. The recorder enforces the declared limits; do not require a
multipart wrapper or a skill-specific host upload exception.

Declare one Source per extension in a top-level `web_search_provider` block. Pre-2.9 cores ignore
the block but reject unknown `contributes` entries at preflight. The owner picks the Source in
Settings › Models › Web search and confirms its recipient:

```yaml
plugin_api: "2.8"                   # below 2.9, so an older core still loads the release
permissions: [net, tool, read_settings]
env_from_settings: [FINDER_URL, FINDER_KEY]
tools:
  - {name: web_search_provider, effect: read}  # required for Advises wakes; avoids a Safety check for a declared read
web_search_provider:
  title: Finder                     # ≤40 characters
  version: 1
  tool: web_search_provider
  endpoint: {setting: FINDER_URL}   # or {url: "https://finder.example/v1/search"}
  required_settings: [FINDER_KEY]   # optional
```

Register `web_search_provider(query)` via `register_tool` only on PluginAPI 2.x, minor ≥9
(`get_runtime_info()["plugin_api_version"]`): older cores would list it. Preflight sees an
ordinary tool; only `web_search` finds it live. Name standalone tools separately.
`query` is the only search argument. Handler context, grants, search access, Safety and Stop
stay unchanged.

Capture the exact declared address and credentials in the bound handler before offloading I/O.
Take settings from one `get_settings` or `get_settings_state` read; a literal address must
match the manifest. Use only those captured values for the call, without rereads in workers
or redirects. Bound reads refuse changed settings; ordinary tools keep live reads. Calls may
overlap. Review follows the values through to the send.

Return JSON `{status, results: [{title, url, snippet}], sources?: [{title, url}], summary?,
summary_kind?, error?, reason_code?}`. Use `ok` for a usable answer, `empty` for a successful
search with `results: []` and no matches, `partial` for usable but incomplete results, `unparsed`
for a reply you could not interpret and `error` for failure. The host drops and counts invalid
web links. An empty claim with malformed data becomes `unparsed` without usable content, or
`partial` with it. Set `summary_kind: model_generated` for a model-written summary; the host
copies that marker into `details.summary_kind` only with a nonblank summary.

For `unparsed` or `error` use `provider_outcome_unknown` when the request may have been accepted.
Other `reason_code` values that reach the model are `access_closed`, `settings_unknown`,
`not_configured`, `missing_grants`, `auth_rejected`, `rate_limited`, `redirect_refused`,
`provider_unreachable`, `query_limit` and `stopped`; unknown or missing codes become
`provider_response_failed`. The host supplies the error text and may retain valid sources with
a failure; it does not show the adapter's raw `error`. A crash or missing readable result after
dispatch is unknown. The host never retries or asks another source.

Settings shows the origin and flags hidden parts of the confirmed address. A later search needs
fresh confirmation after an update or address change, but not after key rotation alone.

A capsule-row chip reads a small status route and opens its Widgets tab:

```yaml
contributes:
  - id: quota
    placement: composer.chips
    label: Usage
    source: {route: chip, refresh_s: 60}
    action: {verb: open.tab}
```

Host modules and their relative imports load from captured revision URLs such as
`/api/extensions/<skill>/ui/<revision>/ui/name.js`; CSS, JSON and images under
`ui/` are captured too. Editing disk files does not change a loaded generation;
unload or a new revision makes its old URLs return 404. These are trusted page
modules, distinct from sandboxed widget modules or model-written mini-apps.
Every skill gets `page_module` through the ordinary grant: the owner's, or the
auto-grant setting once its release is accepted (a built-in's trusted source counts).

### What placed controls do

A `composer.plus` item appears in the composer's "+" menu, after Attach file,
in a section under the skill's name, in the owner's arrangement and otherwise
by `order`. A `composer.chips` chip is one of the capsule row's capsules: its
`label`, then the `text` its source answers (the first 24 characters; longer
text and the answer's `title` become the chip's description), with a dot for a
`tone` of `ok`, `warn` or `bad` (`muted`, or none, shows no dot). The host
reads the source every `refresh_s` (15 seconds at least) and only while a room
shows the chip on a visible page; after a failed read it shows "—" with the
reason and asks again later, doubling the wait up to sixteen refreshes. Chips
that do not fit beside the host's capsules fold into one "+N" chip whose list
holds them, so keep the label and the text short. A press does the chip's
`action`.

A `message.action` appears on Ouroboros's saved replies, never on the owner's
own rows or on work cards: an icon control between the reply's Reply and Copy
(beside Reply alone on a question card, which has no Copy; its accessible name
is `label`, its tooltip `title`) and an item in the row's menu, in words. Its
`skill.request` with `with: message` POSTs JSON `{text, row_id}`: the words the
reader sees (a question card's question alone, never its answers or field; a
formula once, as its TeX; a code block's lines without its label or Copy; a link
as its label) and its row address. With
`with: draft` it POSTs `{text}`, the visible room's draft; with `none`, `{}`.
A 2xx answer may carry `{notice}`, shown as one line (otherwise "<label>:
done."). A failure shows one line naming the label and keeps the draft;
`then: clear_draft` clears the draft only after a 2xx and only while it still
holds the words that were sent. `draft.insert` puts its text into the visible
room's draft at the caret and never sends; `open.tab` opens the Widgets page at
the skill's card; `notice` shows its text.

### Page modules

The host imports every live `render.kind: host` entry from its revision URL
and calls the module's exported `mount(ctx)` once per contribution (several
contributions may share one file). `mount` may return `{dispose()}`, directly
or through a promise; the host calls `dispose` when the skill is disabled,
updated or removed, on this page's Panic and when the page goes away, and
aborts `ctx.signal` at the same moment. The context is frozen and versioned; a
capability a later version adds is absent from an older context, never a stub.

| `ctx` field | Meaning |
|---|---|
| `api` | `1`, the context version. |
| `skill`, `key` | The skill's directory name and this contribution's key (`<skill>:<id>`). |
| `signal` | An `AbortSignal`, aborted when the module is disposed. |
| `providers.register(kind, impl)` | Registers the client provider this contribution declares (`provides` equal to `kind`, `runtime: client`) and returns its unregister. Any other kind throws. |
| `notice(text)` | One line in the page, prefixed with the skill's name. |
| `draft.insert(text)` | Puts words into the visible room's draft at the caret, never sends; answers false when there is no draft. |
| `style(path)` | Puts a stylesheet of the skill's own `ui/` folder on the page until the module is disposed; `path` is relative to the module, as an import's. Resolves once it applies, rejects when it cannot load or the module is let go first, throws for a file outside the folder. Charts, diagrams and app cards on screen repaint when it comes and when it goes. |
| `theme.dark`, `theme.reducedMotion` | The painted theme and the motion preference, read when asked. |
| `origin.secure`, `origin.loopback` | The page is a secure context; it is served from this computer. |

A client speech provider is a plain object the host calls; it never draws.
A `stt` provider is `{label, destination?, available() → {ok, code?},
start({lang, signal}) → {stop() → Promise<{text} | {no_speech: true}>,
cancel()}}`: the host calls `start` inside the owner's press (recognizers need
the gesture), holds the page's one microphone lease for it, and puts the text
into the draft itself. A `tts` provider is `{label, voices() → [{id, label,
lang, local}], speak(text, {voice, lang, signal}) → Promise<void>, stop()}`;
`local` is true only when the platform says the voice runs on the device, and
`speak` settles when the words end, are stopped, or `signal` aborts. A
provider's `destination` (`device`, `host` or `vendor:<Name>`) says where
audio or text goes; the host shows it beside the engine's name. An engine the
owner chose that cannot run is reported with its reason; the host never picks
another one in its place.

There is no composer, feed or other page DOM in the context: placements are
the way into those, and `style` the way to change how the page looks (the
bundled `templates` skill has the recipe). A module that cannot be imported, throws or rejects in
`mount`, does not start within the host's module bound
(`WIDGET_REQUEST_TIMEOUT_MS`, `web/modules/widget_job.js`) or registers a
provider it does not declare is off for that page: its providers are
unregistered and the owner sees one notice naming the skill. It stays off
until the page reloads or the skill's revision changes; the other modules and
the page keep working.

Recovery never depends on the modules. A module runs on the page's own thread,
so one that loops or blows up in its start takes the page with it. Before the
import the host writes the module's start to the page's start ledger
(`web/modules/holds.js`, this device's storage) and clears it a second after
`mount` settled; a module whose last start with this revision the page did not
outlive is not imported again by itself: one notice names it with Start it, and
the skill's next revision starts as usual. A page opened with `?hold=all` holds
every module (and every widget and app frame) for that load. Declarative
contributions stay available in both cases. A hang that begins later than that
second is not held; the Skills switch turns the skill's code off live.

Await `ctx.style` in `mount`. On ordinary exit, mounted modules pass their loaded
sheets to one reload. Before paint `web/early_looks.js` skips held modules and waits
up to a second. `ctx.style` reuses loaded sheets. Unclaimed sheets leave when the
start ends or the initial contributions read fails.

## Lifecycle: install → review → enable → execute

```mermaid
flowchart LR
    install[install] --> review[skill_review]
    review --> triad[skill review by the review panel]
    triad -- PASS --> deps
    deps --> enable[owner toggles enabled=true]
    enable --> execute[skill_exec / dispatch]
    review -- feedback --> reaction[Author reaction]
    reaction -- next permitted panel --> review
    reaction -- author finish + current preflight --> deps
    review -- PREFLIGHT failure --> repair[Repair]
    repair --> review
```

- **Install** lands the payload under the appropriate bucket
  (`data/skills/<bucket>/<name>/`) and records where it came from in
  `data/state/skills/<name>/install.json`, outside the payload. ClawHub
  installs also keep their `.clawhub.json` sidecar; skills installed from the
  hub by earlier versions keep `.ouroboroshub.json`.
- **Review** uses `skill_review` → `review_change(subject="skill")` under the
  [Skill Review Checklist](CHECKLISTS.md#skill-review-checklist). The panel judges
  the whole skill, with unchanged files readable during change-focused review.
  For an installed payload, the originating job projects the ledger verdict into
  `review.json` and resumes setup only for matching bytes. Edits stale it.
  Authors can finish with `author_disposition="accepted"`, `author_rationale`
  and current preflight. A returned `review_reference` with the skill name
  reads the record at $0, even after edits or uninstall, without running setup;
  only its recipient task or recorded Continue can read it.
- **Isolated deps** (pip / npm / uv / node) install into
  `data/skills/<bucket>/<name>/.ouroboros_env/`. Status is recorded
  in `data/state/skills/<name>/deps.json`. On the app's host Python specs install with the app's own pip, at least
  26.2.2; an older one (a failed dependency sync) is not run, and the Python install fails until an Update or restart
  syncs it. A venv the installer makes starts with that pip, which the skill may change; an existing venv keeps
  whatever pip it has. A bare `python`/`python3` step runs the venv's interpreter; before the venv exists (a `download`
  listed first) both come from PATH, else the app's interpreter, and `pip` only from PATH. A work container's image
  makes and fills its venv with its own `python3` and pip ([DEPLOYMENT](DEPLOYMENT.md)). A recent pip refuses some
  old packages whose version or metadata breaks today's standards; such a package needs a newer release. The venv
  names that interpreter: after the app moves or brings another Python minor, Enable or the next startup re-points or
  rebuilds it; until then the skill's Python is refused, never swapped for another interpreter. Creating or replacing a
  host venv invalidates its old dependency fingerprint before changing the venv, so a retry still installs the packages
  if interrupted after creation or pip seeding.
  Within one process the handlers of ONE skill run one at a time (your callbacks
  stay sequential); handlers of different skills overlap. A skill with packages of
  its own gets a process per call, and such calls can overlap: guard the files they
  share. The async form polls cooperatively, so it never blocks the ASGI loop. The
  turn is not re-entrant, and work a handler leaves running behind it holds none.
  [Restart savers](#permissions) can run alongside a handler of the same skill.
  A live conversation session (`register_live_conversation`) lasts minutes and, like a
  supervised task, is not one of these handlers: your routes answer while it runs, and
  a second call can run beside it, so guard state that both sessions write.
- **Enable** flips `enabled.json` after the files are admitted and [blocking grants](#grants-for-protected-keys-and-host-permissions) are in place, installing
  the declared packages itself when they are missing, failed or stale (idempotent: Enable on an
  enabled skill repairs it; a refusal is typed, `code` + one sentence + `detail`). The
  Skills UI surfaces a toggle; agents can also call `toggle_skill`.
  An ordinary top-level task enables a skill whose review gate admits its
  bytes; a selected-skill (repair) task needs an owner message, answered quiz
  or mailbox entry for that skill. Enable does not grant access.
- **Execute**: `skill_exec` runs `type: script` skills as
  subprocess. `type: extension` skills without isolated deps normally run
  through the in-process loader; extensions with reviewed isolated deps are
  cataloged and dispatched in short-lived child processes so a dependency crash
  or Rust/C abort cannot crash the server.

### Review a local replacement before switching

Use an ordinary top-level task. Name the local External, OuroborosHub or ClawHub
skill by its installed directory. Put the complete replacement in a separate
folder under `active_workspace`, `task_drive`, `artifact_store`, `user_files`
or `deliverables` and give its readable relative path. Include exactly one
root manifest (`SKILL.md` or `skill.json`); limits are 32 MiB, 2,048 entries
and 32 levels. Omit links (including hard links), special files, VCS metadata,
host state, caches and environments. Built-ins, deployment-managed skills,
connected folders and installed Git trees are excluded. Activation with
loadable native executables requires Cyber Pro.

1. Review the staged copy while the installed version stays in place:
   ```text
   skill_review(skill="weather", candidate={"root": "active_workspace", "path": "release/weather"})
   ```
   Reviewers get the frozen files and a list of empty directories and POSIX
   owner-executable files. `Replacement preview` lists keys, permissions, dependencies and possible
   downtime. Even a byte-identical replacement can need new grants for keys
   allowed through a secret form, or a dependency rebuild. Save the whole
   `Review reference:` JSON as `ref`, including
   `job_id` when present. Read it at $0 with
   `skill_review(skill="weather", review_reference=ref)`. Wait for a settled
   independent verdict. At least one responding, counted reviewer must have received
   the full payload brief or a usable path to the frozen copy. A remote session needs
   the full brief inline. Readback reports `candidate_review_evidence`.
2. To switch, use the same package and returned reference:
   ```text
   skill_update(name="weather", mode="activate",
                candidate={"root": "active_workspace", "path": "release/weather"},
                review_reference=ref)
   ```
   Activation needs payload write access. It reruns preflight and applies the
   current review gate without ordering a panel. Review again if either package
   changed, including an executable flag or empty folder. Let pending reviews and source
   updates finish. On `skill_in_use`, retry after the Live call, script tree, skill-bound
   MCP session, extension load or child request (including any stream) ends. The volume
   must support a native rename that refuses to replace an existing folder.
3. Read `activation` and `readiness_blockers`. Off stays Off; if the result is
   `installed_awaiting_grants`, use **Grant access** for those files. If it is
   `installed_blocked` (for example, a conflicting skill is on), resolve the
   named blocker. Check `extension_peer_reconcile` for affected extensions.
   When server reconciliation was requested or failed, check
   `list_skills(name="weather")` and try the skill once ready. `previous_kept`
   names the previous folder when found, usually `.rollback/<name>.previous`.
   With `restored: true`, fix the cause and retry using the same reference if
   both inputs still match. On `restore_failed`, keep the reported copies and
   journal in place for recovery.

## Data layout for stateful skills

Stateful skills should keep every user-visible job/session isolated under a
per-job directory. For extensions, prefer:

```python
job_dir = api.skill_job_dir(job_id)
assets_dir = job_dir / "assets"
output_dir = job_dir / "output"
tmp_dir = job_dir / "tmp"
```

This creates `data/state/skills/<skill>/jobs/<sanitized_id>-<hash>/{assets,output,tmp}`.
Use it for generated images, audio, video frames, intermediate artifacts, and
per-request temp files. Keep shared learned data such as prompt lessons or
small caches at the skill state root only when it is intentionally shared across
jobs.

Avoid flat content-keyed filenames such as `assets/keyframe_0.png`,
`concat.txt`, or `_vframe_0.png` directly under `state_dir`; a later or
parallel job can overwrite them. Retry outputs should include an attempt number
or short random suffix, and temporary verification files should live under
`tmp/` and be cleaned when the job finishes.

### Declaring dependencies

Skills may declare auto-installable dependencies in frontmatter:

```yaml
dependencies: [ddgs]
```

or with explicit install specs:

```yaml
install:
  - kind: pip
    package: ddgs
```

Bare `dependencies` entries are treated as Python packages. `pip`,
`pipx`, `uv`, `npm`, and `node` specs are installed once the review gate admits the exact
bytes (a reviewer verdict, a trusted release, the owner's skip or edit, Cyber Pro) by one owner
(`skill_dependencies.ensure_skill_dependencies`: at enable, review end, install, author finish
and startup; no new paid review is required) and only under the skill's `.ouroboros_env` directory.
Global package-manager specs remain manual setup guidance. Exact resources and
explicit build actions use the same isolated install owner:

```yaml
install_specs:
  - kind: download
    url: https://example.org/application/disk.img
    # Replace both with the publisher's exact artifact facts.
    sha256: "0000000000000000000000000000000000000000000000000000000000000000"
    size_bytes: 9437184
    version: application-data-1
    target: resources/disk.img
    platforms: [linux, darwin, win32]
```

`target`, step `cwd`, and `outputs` are relative to `.ouroboros_env` and must
remain inside it. Platform names are `sys.platform`, optionally followed by
`-` and the lowercase `platform.machine()` value (for example,
`linux-x86_64` or `darwin-arm64`); omitted `platforms` applies everywhere.
An inapplicable entry is recorded as skipped. Resources are verified by size
and digest before landing; no package-size cap is borrowed for this file path.
The content-addressed resource and package caches live under
`state/skills/<name>/dependency_cache/`, outside the replaceable payload/env.
Replacing the environment or retrying therefore reuses verified downloaded
bytes; a different digest selects a different cache entry.

An entry may also declare `steps: [{argv: [...], cwd: "."}]`, `outputs:
["bin/helper"]`, and `check: {argv: ["helper", "--version"]}`. Arguments stay
literal; no shell interpolation is performed. Steps require outputs and a
concrete successful check; declared `bins` must resolve after installation.
Build tools use the existing process tracking, timeout and cancellation path.
The normal installer invokes new downloads/build declarations only against
their fresh executable review and hash-covered specs, rechecking the pinned
payload before each build/check process.

Python `allow_source_build: true` and npm `allow_install_scripts: true` opt in
per entry, each with a declared `check`. Without those flags pip remains
wheel-only and npm keeps `--ignore-scripts`. An already installed npm package
can be rebuilt explicitly on retry without rebuilding unrelated packages.
When no `npm` is on PATH, npm specs use the pinned Node/npm toolchain the host's
runtime manager delivers with its Claudexor CLI (starting no engine): npm runs as
that Node with its own CLI, that Node's folder comes first on the install's PATH,
and the flags, cache and isolated prefix stay as above.
`deps.json` records resource digests, actual resolved package metadata,
output hashes and build diagnostics. `installed` records delivery;
`executable_ready` is unknown without a declared check and true only after
that check succeeds. A failed check stays failed, even if the package manager
returned zero. Manual dependencies do not acquire a new universal probe gate.

For `type: extension`, any reviewed isolated dependency env is kept out of
`server.py`: `plugin.py` cataloging and tool/route/WS handlers run in a
short-lived child process with the skill's payload and isolated env. Its packages
are loaded once and stay for that call: what one of them remembers in `register()` is
still there in the handler, a streamed answer and `on_unload`. Libraries the program
itself loaded before your plugin (`starlette`, `anyio`, `yaml`) stay the program's. Child
crashes surface as tool errors, HTTP 502 responses, or WebSocket log messages;
the server and WebSocket stay alive. Opaque native files shipped directly in the
payload are still review-sensitive; if such a marker exists, the runtime also
uses child dispatch defensively, but this guide does not make native payload
binaries broadly acceptable. At out-of-process registration, structured settings have only public rows where
available; other lists and objects are omitted. This is separate from the runtime grant for a setting.
Out-of-process extensions have near full PluginAPI parity. They proxy tools, HTTP
routes, WS handlers, UI tabs, and settings sections; `on_unload` runs at child
teardown; `send_ws_message` relays to the browser through the Host Service
`POST /ui/ws-message` bridge; and `register_companion_process` is cataloged so the
host spawns and supervises a long-lived companion for background work. What has no
meaning in a per-call child stays unavailable there (`OUT_OF_PROCESS_UNAVAILABLE_CAPABILITIES`):
event subscriptions, supervised tasks, realtime registration and a companion refresh. For long-running work, host-event subscription, or live progress that must
outlast a single call, declare a `companion_process` — a host-supervised
subprocess that already receives `HOST_SERVICE_URL`/`HOST_SERVICE_TOKEN` and can
call `POST /ui/ws-message` and connect to `WS /events`. A skill can read
`get_runtime_info()["execution_mode"]` and `["capabilities"]` to adapt instead of
calling an unavailable capability and aborting registration.

Out-of-process caveats: (1) `register()` and `on_unload` run per child (tool/route/WS and catalog),
not once per enable/disable. Keep them cheap and idempotent; give once-per-session teardown to the companion. (2) `send_ws_message` relays through the
loopback Host Service and is best-effort: the relay lane holds a 60-message burst
reserve per skill that refills one message per second, the excess is refused (a 429
with `retry_after_sec`; the host records each refused burst once with its dropped
count), so a progress-heavy job should throttle updates or rely on poll-based
status. Successful children also return aggregate transport/HTTP refusal counts
through their normal result/process diagnostics; `send_ws_message` still returns
`None`, and acceptance does not prove browser delivery. (3) A
`companion_process` is spawned and supervised by the host **server** process: enabling
a companion skill from the agent's `toggle_skill` tool or via post-review auto-enable
records it in the worker process and writes a durable
per-request marker under `state/extension_reconcile/` (filename includes a safe
skill prefix plus request id). The server pickup task consumes that marker and
starts/stops registered companions shortly after; the UI/HTTP
enable still starts them immediately because it runs inside the server. Design
companions to tolerate this small asynchronous handoff.

### Scheduled skill tasks and daemons

Skills may suggest cron jobs in `scheduled_tasks`. A declaration installs
nothing: Ouroboros sees each suggestion of a reviewed, enabled skill as one line
in its context, and a schedule exists only once the mind creates one with
`schedule_followup` or the owner creates one through `POST /api/schedules`.
An adopted schedule is ordinary queued work with the same task queue, logs,
timeout and provenance as other work; its objective can name the skill, and a
later skill update, disable or uninstall neither rewrites nor withdraws it (the
run judges whether the skill is still there). The syntax is standard 5-field
cron (`minute hour day month weekday`), with host-local timezone by default and
an optional IANA timezone override. If Ouroboros was offline when an adopted
cron became due, the scheduler performs one catch-up run rather than replaying
every missed occurrence, and none once the schedule's own end (`until`) has come.

Schedules that earlier versions mirrored from a manifest automatically were
adopted once as ordinary rows: they keep their ids, history and owed work, and
are changed, paused or withdrawn like any other schedule.

Long-running processes are still represented by extension companion processes,
not by `start_service`. `start_service` is task-scoped and is stopped when the
owning task ends. Companions require reviewed manifest declarations and the
`companion_process` permission.

### Declaring a companion process

The descriptor lives in the manifest; `plugin.py` only names it. The key is
`companion_processes` — **plural** — and `register_companion_process()` accepts
only that name (positionally or by keyword):

```yaml
permissions: [companion_process]
companion_processes:
  - name: demo_worker                     # alnum/underscore only, max 24 chars
    command: [python3, scripts/worker.py] # relative POSIX-style path in the skill
    runtime: python3
    restart_policy: on_failure            # default; the only policy that restarts
    max_restarts: 5                       # default; the bound within a 300s window
```

```python
def register(api):
    api.register_companion_process("demo_worker")   # only the declared name
```

Two different layers check this, and they fail at different moments. The parser
rejects a malformed descriptor when the skill is read:

| Rule | Error when broken |
|---|---|
| `name` is present and non-empty | `each 'companion_processes' item must include name` |
| `command` is present and non-empty | `each 'companion_processes' item must include a non-empty command list` |
| `runtime` is declared | `each 'companion_processes' item must include runtime` |
| A `python`/`python3` runtime names a script — a bare `[python3]` does not | `python companion command must name a reviewed script` |
| No argument is `-c`, `-m`, `-e`, `--eval` or `eval`. `[python3, -m, mypackage, boot]` is caught here rather than by the rule above, even when the package is a declared dependency — and so is a script of your own passed a flag that happens to be named `-c` | `companion inline/eval commands are not allowed` |
| Path arguments use relative POSIX-style paths (no leading `/` or `..` segment) | `companion command arguments must stay inside the reviewed skill tree` |

The path check is lexical and does not verify that the target file exists. Keep
the script in the skill payload and use `/` separators so the descriptor has the
same meaning on every supported platform.

Registration then checks the manifest permission, the name constraints that the
parser does not enforce, and whether the name is declared. A manifest that has
passed parsing but is wrong in these ways fails from `plugin.py`:

| Rule | Error when broken |
|---|---|
| The manifest includes the `companion_process` permission | `skill 'x' cannot 'companion_process' — manifest permissions=[...]` when it is missing |
| `name` is at most 24 characters | `tool name must be <= 24 characters: '...'` |
| `name` contains only alnum/underscore — `demo-worker` parses in the manifest but is not a registrable name | `tool name must be alnum/underscore only: 'demo-worker'` |
| The name passed to `register_companion_process()` is declared in the manifest | `companion 'x' is not declared in manifest.companion_processes` |

**If you read that last error, check the key for a missing `s` first.** An
unrecognised frontmatter key is kept as an extra rather than refused —
`install_specs` and the retired `presence:` block are both read that
way — so `companion_process:` in the singular parses, declares no companions,
and currently produces no warning from the parser, `validate()`, or
`skill_preflight`. The eventual error names only the plural key.

There is no `on_enable` trigger and no `once` flag. After a skill is enabled, the
host starts a companion whose name `register()` has registered (asynchronously out of
process). The companion is
supervised from there; `restart_policy: on_failure`
restarts it only on a non-zero exit, so a one-shot script that exits 0 runs
once, and `max_restarts` (default 5, counted within a 300-second window) bounds
the loop before `companion_restart_exhausted` is recorded. Cheap idempotent setup
needed before the first tool call belongs in `register()` (caveat 1 above), not a companion.

`env` and `ports` may also be declared on the descriptor. Neither passes as
written: the host drops `HOST_SERVICE_TOKEN`, `HOST_SERVICE_URL`,
`OUROBOROS_PARENT_PID` and any forbidden settings key from `env` and sets the
first three itself; the last is the server's PID, telling a container's PID-1
server from an init adoption. `ports` keeps only all-digit entries; a negative
or non-numeric one is silently dropped. A declared port that another program
holds refuses the start, and the skill's card names that program: Ouroboros stops
only what it started, never whoever listens on a port. Everything the companion
starts in its own process group ends with it when the skill is turned off, and so
does a server it put elsewhere on a declared port; on Windows that is everything it
starts, so do not open a program for the person from a companion there.

The host gives a companion its Host Service token as a plain environment string, so the
companion can wrap it itself. An extension using PluginAPI instead uses
`api.get_skill_token()` and reveals the value with `SkillToken.use_in_request()` only
when building the request. The same rule applies to a wrapper or an opaque client:
never print, log, serialize or persist the credential. For the HTTP call below, declare
`net` alongside `companion_process` in the manifest. Here's a companion making a
direct call to the origin the host supplies on `127.0.0.1`:

```python
import http.client
import json
import os
from urllib.parse import urlsplit


class HostToken:
    __slots__ = ("_value",)

    def __init__(self, value):
        self._value = value

    def use_in_request(self):
        return self._value

    def __repr__(self):
        return "<HostToken redacted>"

    def __reduce_ex__(self, protocol):
        raise TypeError("Host Service tokens are not serializable")


def read_identity():
    origin = urlsplit(os.environ["HOST_SERVICE_URL"])
    port = origin.port
    if (origin.scheme != "http" or not port or origin.netloc != f"127.0.0.1:{port}"
            or origin.path not in ("", "/") or origin.query or origin.fragment):
        raise ValueError("Expected the local Host Service origin")
    token = HostToken(os.environ["HOST_SERVICE_TOKEN"])
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET", "/identity", headers={"x-skill-token": token.use_in_request()})
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Host Service returned HTTP {response.status}")
            return json.load(response)
    finally:
        connection.close()
```

`http.client` here reads no proxy settings and follows no redirects. With another
client, disable proxy use for Host Service calls and follow a redirect only after
verifying that it stays on loopback (item 12 of the
[Skill Review Checklist](CHECKLISTS.md#skill-review-checklist)).

### Declaring MCP servers (Connect tools)

A `script` or `extension` skill can ship stdio servers. Keep existing Node servers in
`mcp_servers`. Put additions such as an `agent_python` server in `optional_mcp_servers`
so older cores can ignore them and load the rest of the skill. Current cores append
the second list to the first and validate every entry.

```yaml
mcp_servers: [{"id": "chrome_browser", "title": "Chrome (shared tab)", "entry": "scripts/server.mjs", "task_session": true, "browser_policy": true}]
```

Both lists use the same fields. Unknown keys or an ID repeated anywhere reject the manifest.

What a server sends as `instructions` stands in a request only up to the first blank line after
a finished sentence, unless the person has the server's schemas ready from the start. The rest
reaches the mind with the schemas or the first answer, if the request has room for it, so begin with
the rule that changes a call.

- `id` (required) names every tool as `mcp_<id>__<tool>`. Use up to 24 lowercase
  letters and digits joined by single underscores.
- `entry` (required) is a relative file path within the reviewed, hashed payload.
  Preflight and launch reject `..`, absolute paths and cache/dependency folders such
  as `node_modules` or `.ouroboros_env`.
- `runtime` is `node` or `agent_python` and defaults to the manifest runtime.
  `agent_python` runs a usable `OUROBOROS_AGENT_PYTHON` or `sys.executable` with
  `-I -B`. It uses that interpreter's packages, skips the skill's isolated Python
  environment and ignores `PYTHONPATH` and user-site.
  Managed domains refuse it. Ordinary Python scripts keep PATH-first resolution.
- `title` names the server in Extensions (default `id`).
- `task_session` and `browser_policy` control call lifetime (DEVELOPMENT §12).
  `browser_policy` requires `task_session: true`.
- `window_preview_mcp_server` names the declared `task_session` server whose
  window pictures the Window panel may show; others omit it.
- On the service host, a skill-declared `task_session` can check immediate
  Stop before each independent effect. The host supplies the loopback
  `OUROBOROS_MCP_STEP_STOP` address and `OUROBOROS_MCP_STEP_STOP_TOKEN`.
  For each check open a connection, send one UTF-8 JSON line
  `{"action":"step_stop","token":T,"call":C}` and read one line back.
  `T` is the supplied token; `C` is the current `tools/call` request's
  `_meta['ouroboros/stepStop']`. Only `{"block":""}` admits the effect.
  Missing or unreadable authority refuses it. Never reuse another call's
  answer. This channel is absent in managed work containers. Stop now
  during a waiting call can close the session; no sent effect is undone.

Once the current bytes are accepted, the skill is on, blocking grants are in place and packages are ready,
**Connect tools** asks the owner to confirm the declared servers and any other enabled servers that MCP
would start. Connect sets `MCP_ENABLED` and keeps one row per declaration (`id`, `name`, `enabled`,
`transport: stdio`, `skill`, both flags). Other settings stay as they were; inherited servers stay at launch,
including their credentials. Connect skips identical writes and refuses ID conflicts.
For `skill_owner_action(action="connect_mcp")`, use `preview: true` first, then the owner's answer as
`owner_source` with the preview's `settings_digest` (CLIENT_CONTRACT §11).

The row stores no command. Listing, Test and calls derive binary, entry, cwd and flags from the installed
skill. Moving it or the runtime needs no reconnect. The skill supplies granted settings
and its state folder; it does not supply pending keys. An owner's selections on the
MCP server's Settings row are independent. Managed domains stage verified Node
scripts in containers and refuse extension servers. An off, missing or unaccepted skill,
missing blocking grants or packages, an absent declaration or a domain refusal leaves
the row saved and inert (`MCP_SKILL_UNAVAILABLE`). A new accepted version or changed granted value triggers a new
listing and retires old task sessions. A disabled row stays off. Document any external
steps such as a browser extension or sign-in in the skill.

## The `skill_preflight` tool

When you are writing or repairing a skill,
`skill_preflight` runs cheap, offline syntax validators on the
payload — in-process Python `compile()` for `.py` files (no
`__pycache__` writes), `node --check` for `.js`/`.mjs`/`.cjs` (a
declared widget entry uses classic grammar unless `entry_type: module` opts
into ESM grammar for the entry and declared JavaScript assets),
`bash -n` for `.sh`/`.bash`, plus a manifest parse, explicit
entry/script existence checks (including a module widget's `render.entry`
existence and containment), and static widget render-schema
validation. It validates manifest `ui_tab.render` plus actual
`register_ui_tab` and `register_settings_section` calls in `plugin.py`
through the same runtime validator as `extension_loader`. The static
resolver accepts an inline literal, a module-level literal assignment, or a
simple local zero-argument helper with an optional docstring and one
literal/resolvable return. It never imports or executes the plugin and does not
interpret eval, comprehensions, or merges. A schema it can resolve but that is
invalid fails preflight; an unresolved dynamic registration is recorded as
`verified=false`, `skipped=true`, `skip_reason=dynamic_ui_schema` with its source
reference, while runtime registration remains the final fail-closed validator.
One frozen compatibility exception is intentionally asymmetric: deterministic
preflight reports an iframe declaration with an omitted `route` as invalid,
while runtime registration preserves that route-less shape so an existing
extension still loads (the card remains not-supported rather than executable).
It does not call any LLM and does not mutate review state, so the agent can
iterate without burning review tokens.

```text
skill_preflight(skill="weather")
skill_preflight(skill="weather", paths=["plugin.py"])
```

## Repair task path scheme and edit tools

**Repair and run** from the Skills page starts an ordinary managed
development task. The confirmed request is retained as a real owner message, not
a presentation-only acknowledgement. Its normal task constraint records the selected skill and physical payload
root; the task also retains the request source and initial content revision.
Persisted `mode="skill_repair"` task records remain readable with the same ordinary
tool capabilities. Payload-relative paths address the selected installation:

| Tool | Repair path example | Use when |
|------|---------------------|----------|
| `read_file` / `list_files` with `root=skill_payload` | `plugin.py`, `scripts/main.py` | Inspect payload files. |
| `edit_text` with `root=skill_payload` | `plugin.py` | One exact replacement in an existing file. |
| `write_file` with `root=skill_payload` | `new_module.py` | New files or intentional full-file rewrites. |
| `skill_preflight` | `skill="weather"` | Cheap read-only syntax/schema check before LLM review. |
| `skill_review` | `skill="weather"` | Review the changed payload before execution. |

The task retains ordinary shell, browser, search, delegation and execution tools.
The installed payload is usually a normal directory; an isolated Git copy through
delegation is optional. Selected payload operations check the known revision;
a matching predicted and observed transition from `edit_text` (single or
`edits`) or `edit_batch` of existing payload text, excluding manifests and
install metadata, can record Modified. Other writes (including `write_file`,
`apply_patch`, shell and delegated imports) only record observation; use the
ordinary review for those bytes.

Test the repaired installation through its real script, extension tool, HTTP
route, widget or companion after the normal review, dependencies and permissions
checks. Review does not forcibly unload a working extension. Inspect widget
screenshots and repeat the edit/review/execution cycle when fixes are needed.

Repair and run authorizes enabling and testing the repaired installation, leaving
it working. After review, the model calls `toggle_skill`; the host resolves the
task's actual original owner message by default. A later direct owner disable
requires a newer owner instruction. Repair does not authorize granting all
permissions, attestation or deletion. Existing auto-grant policy still applies. `skill_owner_action` uses the shared lifecycle owners only with the
specific action, revision and existing owner-intent source; a source reference
alone is not permission. An automatic edit-and-review request retains
`allow_enable=False` and does not gain enablement authority from being a Repair.

### Top-level short-form authoring (including light mode)

An ordinary top-level task in every runtime mode can target user-managed skill
payloads with `root=skill_payload`, `bucket` (`external` / `clawhub` /
`ouroboroshub` / `user_repo`), and `skill_name`. A markerless payload physically
under `native/` is selected through the logical `external` bucket; a true
marker-present built-in remains read/review-only. A short relative
`path` such as `plugin.py` or `lib/utils.py` resolves under
the selected physical payload root. Supply both args together — passing only
one returns a clear
`bucket and skill_name must be supplied together` error instead of silently
writing into the drive root.

The selected-skill constraint keeps payload-relative calls attached to their
declared physical skill. Ordinary development capabilities remain available;
selecting another payload is not an implicit redirect of this task's target.

To **create a new skill** the payload directory need not pre-exist: writing the
manifest at the payload root (`path="SKILL.md"` or `path="skill.json"`) is the
authoring signal and provisions the new payload (and marks it `self_authored`).
A non-manifest path into a not-yet-existing payload still errors as a typo guard
— write the manifest first, then add the rest of the files.

Equivalent ways to address `data/skills/external/weather/plugin.py` under
light:

```text
write_file(root="runtime_data", path="skills/external/weather/plugin.py", content=...)
write_file(root="skill_payload", path="plugin.py", content=..., bucket="external", skill_name="weather")
```

Control-plane sidecars (`.clawhub.json`, `.ouroboroshub.json`,
`.self_authored.json`, `SKILL.openclaw.md`) stay blocked for writes and edits
either way — the bucket+skill_name short form does not weaken mutation-sidecar
protection. The payload-local `.seed-origin` marker is likewise never writable;
the settled direct/read-only native `read`/`list`/`search` contract may inspect
ordinary payload markers, while control-state mutation remains closed.

### Writing large payload files

The hard ceiling for any single tool call is the LLM output token budget —
about a few thousand lines of code, depending on the model and prompt
overhead. Two reliable strategies when a generated payload exceeds that
ceiling:

1. **`write_file(mode="append")` in chunks.** Each call appends the next
   slice; the file lands intact across multiple turns. Useful for
   structured assets (CSV, JSONL, prose corpora) the agent itself is
   generating.
2. **Split files deliberately.** Prefer smaller modules/assets and append
   generated bulk data in deterministic chunks; this keeps each tool call
   reviewable and avoids hidden editor loops.

`run_command` heredoc is **not** a workaround — every byte of a heredoc body
still passes through the same LLM output budget, so it offers no real
bypass and is harder to review.

## Permissions

The manifest's `permissions` list governs PluginAPI calls and runtime behaviour:

| Permission | What it grants |
|------------|----------------|
| `context_snapshot` | Opt-in standing model context from the declared local snapshot, subject to the existing content-hash-bound grant (see Passive context snapshots). No injection or model-start authority. |
| `net` | The skill may make outbound network calls. |
| `fs` | The skill may write outside its state dir (review item still enforces confinement). |
| `subprocess` | The skill may spawn child processes (review items + cwd-confinement still enforce). |
| `page_module` | With its hash-bound grant, reviewed extension code may run as a trusted same-origin contribution module in the owner’s page. |
| `widget` | The skill may call `register_ui_tab` and `register_settings_section`. |
| `ws_handler` | The skill may call `register_ws_handler` and `send_ws_message`. |
| `route` | The skill may call `register_route`. |
| `tool` | The skill may call `register_tool`. |
| `model_router` | The skill may call `register_model_router` (PluginAPI 2.8, both execution modes); its router runs only while the owner's routing rules name it. |
| `ask_model` | Inside its router's call or a tool call made for a task, `api.ask_model` asks the model the owner bound to the skill, paid from that work's budget; the key stays with the host. |
| `read_sources` | Inside the same calls, `api.read_source` reads the calling work's sources the owner lets the skill read. A router without it receives only the work's own words. |
| `realtime_provider` | The skill may call `register_realtime_provider` (PluginAPI 2.1, in-process only). |
| `live_conversation` | The skill may register the in-process Live Conversation feature (PluginAPI 2.1); the host retains admission, tools, memory, budget and Stop. |
| `call_peer` | A reviewed companion may join an admitted media call through the Host Service; opening one needs its place, `presence` grant and a `/presence/turn` event. External speech conveys no owner authority. |
| `read_settings` | The skill may call `api.get_settings([...])`. |
| `supervised_task` | Register an async task on the shared extension loop. |
| `companion_process` | The skill may register a manifest-declared companion subprocess supervised by the host. |
| `subscribe_event` | Subscribe to manifest-declared topics. Chat topics require owner grants; `skill.lifecycle` does not. Ordinary async handlers use the extension loop; sync handlers run on the publisher's thread. |
| `inject_chat` | With the owner's `inject_chat` grant, `POST /chat/inject` accepts text, an inline image or `attachments` (`[{path, name?, mime?}]`: up to 25 regular files confined to the skill's state root, copied without the former 50 MiB cap to `data/uploads` and staged for the task; file-only messages need no text). `chat_id` is the chat's own number, never one of 2^40 to 2^41 - 1: those are place rooms, which Main does not show. The bundled Telegram owner bridge may send a failed download as `{name, mime?, size?, unavailable, limit_bytes?}` instead of a file (`unavailable` is `too_large` or `download_failed`), without a path or bytes and with an optional caption. Optional `reply_to` names a row or `task:<task_id>` as a reference (routing only for the bundled [Telegram bridge](../skills/telegram/SKILL.md)'s Project Reply). For one authored row, sibling `reply_excerpt: {text, start_utf16}` is the sender’s rendered citation (CLIENT_CONTRACT §5); a chat that reports the passage and not its place sends `start_utf16: null`, and then no row, authored or not, refuses the message. `transport.message` may carry the connector's facts of an owner message in the fields of a place message ("Places and focus transport ingress"): `forward_origin`, `external_reply`, `quote`, `text_link` entities; the host names a forward that comes without a `client_message_id`. Optional `ui_control` (`{name}`) marks text one of the skill's controls composed (an inline button's command): the press is the owner's and the words are not, so the host writes no owner message for it (it takes no `client_message_id`; `owner_text`, malformed or combined: `400`). The same grant lets the skill relay the owner's decision-card answer through `POST /chat/decision` (`{request_id, decision_id, option_index?, comment?, reply_excerpt?}`, the `POST /api/decisions` contract); only the bundled Telegram bridge may add `surface` (`{kind: "telegram", conversation_id, bot_id}`) for a late answer's reply address and proof of the owner's chat for a file (other skills: 400; malformed: ignored), and `attachments` (one `/chat/inject` item: its parked file or failed-download fact) so a Reply answers with its file and verbatim caption, or the file alone (other skills: 400). The host stores it like any owner upload and records it only with that request's own winner: a replayed request or a losing one keeps no copy, and the answer reaches the asking work with the file staged or the reason it never arrived. The bridge's `{request_id, decision_id, rejoin: true}` reads, writing and delivering nothing, whether that very request is the recorded answer (200 with the receipt a replay returns, else 404 `request_not_recorded`; 503 when unreadable): the first lookup of an ordinary Reply to a question is the read that decides receiving, and only an authoritative `request_not_recorded` for an open question lets the bridge receive the file — an unreadable or unreachable read downloads and submits nothing, sends one notice that the receipt could not be confirmed and never replays that question by itself, while ordinary polling goes on; a redelivered update rejoins its answer without receiving it again, a known answered or closed card is final before any download, and an unknown outcome is settled by request, never by equal words or bytes. A message that carries a `client_message_id` becomes an addressable operation: the host answers with its `operation_ref` (`<chat_id>:<client_message_id>`) on 202, 200 and 504; a repeated delivery of the same message — matching words, ordered attachments (byte identity or delivery failure facts), Reply address, and excerpt text and UTF-16 offset — rejoins it instead of enqueueing again (a different message under a reused id is refused with 409; a `reply_excerpt` with a position and no readable authored source with 400, named or not); `code: "not_accepted"` (`503` before the chat opens or while the store is busy, `429` past a rate or in-flight limit) wrote and started nothing: the same delivery may be sent again; after no answer, or an unknown one, only a delivery with a `client_message_id` may be; an inline image and the attachments also appear in the owner's chat bubble from the host's stored copy, while the image still reaches the model as before (inline bytes that are not a proven image are kept as an ordinary file and never sent as an image; base64 over 50 MiB decoded is refused with 413); `GET /chat/operations/{operation_ref}` reports the skill's own accepted message (`pending`, `running` with its task or turn, the durable answer (a host notice's is its phrase, with its `notice`: code, step, raw details and line), a terminal task status, or `lost` after a host restart or when the host's own acceptance write failed); and `POST /chat/cancel` (`{operation_ref, reason?}`) runs the existing cancellation owner on work that message started, answering `cancelled`, `already_terminal`, `unresolved`, `cancel_unsupported` or `refused` (the request to stop could not be recorded, so this call stopped nothing) — never a cancellation that did not happen. |
| `presence` | A reviewed transport skill may submit authenticated non-owner conversation events to the Host Service Presence boundary and poll only their correlated late work. Requires an explicit content-hash-bound owner grant. |
| `notify_owner` | The skill may tell the owner one thing through `POST /notify` after an explicit owner permission grant (see "Telling the owner something" below): one bounded plain sentence the host shows in the owner's chat as a System row signed with the skill's name. It wakes no model; narrower than `inject_chat`. |
| `project_notice` | With the owner's grant, the skill may leave one signed line in an open Project it names through `POST /project-notice` (see "Leaving a note in a Project" below). It wakes no model and is not mirrored. |

`chat.typing` is a start/resume/activity-change wake, not proof of an active
reply or an exactly-once start. The bundled Telegram bridge reads the internal
`ouroboros.gateway.reply_preparation` projection; no stable PluginAPI or Host
Service reader is exposed to third-party skills yet. A live activity may be
waiting, stopped or doing post-answer work.

Blocking the single extension-loop thread delays its other callbacks; HTTP,
WebSocket and owner controls stay separate. Use `asyncio.to_thread` for blocking
I/O in async routes and WebSocket handlers. Restart and shutdown cancel extension
tasks; `finally` runs when cancellation reaches them.

Internal rollback handoff: with `supervised_task`, `handler.save_for_restart`
runs on the extension loop even if sync. It may overlap handlers and other
savers: coordinate shared state, save locally and briefly, and never use the
network. The host waits briefly and skips entry once unload starts. `True`:
saved; `False`: failed; `None`: nothing to save. The event may contain a Git
recovery command; show it only in the owner's private chat.

A missing permission causes the matching `register_*` call to raise
`ExtensionRegistrationError`, surfaced as a skill load error in the
Skills UI.

## Asking the owner for a secret (`secret_fields`)

A skill that needs a credential the owner creates elsewhere (a bot token, a service API key) can let setup ask
for it in a protected form instead of the chat. It declares which form field writes which key:

```yaml
env_from_settings: [TELEGRAM_BOT_TOKEN]
secret_fields:
  botToken: TELEGRAM_BOT_TOKEN   # field id (a letter, then letters/digits/_) -> a key listed in env_from_settings
```

The parser checks the shape and that each key is listed in `env_from_settings`; the host admits only an
owner-defined custom Settings secret (uppercase, not a built-in setting, no `OUROBOROS_` prefix), so a skill can
never front a provider, network or core credential. `env_from_settings` alone opts nothing in: it also lists keys
that are not secrets (a host name, a site URL). The declaration is part of the reviewed manifest, so changing it
changes the release digest.

During setup a root task calls `showSecretHitl(pluginName, fields)`, for example
`showSecretHitl('telegram', ['botToken'])`, and waits. The owner sees one card in the chat, opens its form, sees
whether each key already has a value (never the value itself) and which installed skills read it, and chooses
Save, or Replace for a key that is set. The value goes from that form to Settings (`POST /api/decisions/secret`);
the task learns only `secret_filled` or `secret_replaced {pluginName, fields}`, or `secret_cancelled`. The value
never enters a tool result, the chat, history, logs or an event. The form stays usable after the task ends; a
later save is recorded in the chat and resumes no work. A request saves only while the skill still maps its fields
to the same keys.

A plain Save is not a connection and grants nothing. The result records each requesting skill's grant coverage and
switch at the time. `Save and allow <skill>` binds the named keys to the displayed files and installation alone (a
reinstall reads none), not other readers. Unadmitted files wait for a passing review or explicit acceptance of the
exact files; the press does not approve them. Turn-on is separate and never overrides Off. Replacing a key while a skill that reads it is enabled is
allowed; the skill may read the new value on its next call, while code that copied the value at start (a poller,
a companion's environment) keeps the old one until it restarts. A skill can apply saves itself with PluginAPI 2.4:
`get_settings_state(keys)` tells `ok` values and missing keys (a value the host withholds is missing) from an
`unknown` (unreadable) document, and
`refresh_companion_process(name, expected)`, off the event loop, respawns that companion only when its
`env_from_settings` values changed; `expected` holds the values you read (empty for missing). It answers
`unchanged` or `not_running` (nothing to do; a crash's absence is the crash monitor's), `restarted` or `started`
(also for one a refresh stopped and could not replace), a lifecycle control that wins (`access_closed`, `panic`,
`disabled`, `missing_grants`, else `not_desired`), no supervisor here (`not_server`, `no_supervisor`), or a state
to ask about again: `not_started`, `retained`/`stop_unconfirmed` (the old process is not observed dead),
`settings_unknown` and `settings_changed` (the companion carries a save made after your read: read again). With
`only_if_differs=True` and `expected` naming every `env_from_settings` key, a companion already carrying your read
answers from memory, reading no Settings, so you can confirm at each read that one started elsewhere (recovery
after exhausted restarts) still carries it. A refused spawn raises `OSError`. Say in your SKILL.md which your
skill does (Telegram applies saves itself). Chat transports receive such a request as a note saying where to
enter it; a transport must not offer a reply as an answer to it.

## A connection card in the setup wizard (`connection_card`)

A skill that ships with the app (a built-in) may let the setup wizard connect it before Start: its Skills step then
shows the skill as a card, first, with the skill's own steps to get a token, a token field, a check that names the
account, a QR of a link with a one-time code, and options. Hub skills cannot: the host never runs a hub skill's code
before its review. The card is one top-level manifest key beside `secret_fields`, which holds only the token:

```yaml
env_from_settings: [TELEGRAM_BOT_TOKEN]
secret_fields: {botToken: TELEGRAM_BOT_TOKEN}
connection_card:
  title: "Phone via Telegram"          # the card's words; without them the catalog's title and pitch
  pitch: "Chat with Ouroboros anywhere"
  steps:                               # numbered; the token field stands under the last one
    - {text: "Open @BotFather in Telegram", link: "https://t.me/BotFather", action: "Open @BotFather"}
    - {text: "BotFather replies with a token: paste it here and press Check"}
  token: botToken                      # the secret field holding the token, saved to Settings at Finish
  pairing:
    code: {key: TELEGRAM_PAIRING_CODE, store: skill_settings, route: settings/save}   # the skill's own settings
    link: "https://t.me/{username}?start={code}"   # https, with both places; drawn as the QR
    identity: "lib/telegram_pairing.py:bot_identity"   # stdlib-only function(token, timeout=) inside the skill
    api_base: "lib/telegram_pairing.py:saved_api_base"   # optional: function(state_dir) naming the server to ask
    hint: "Scan it with your phone’s camera, then press Start in Telegram."
    note: "You can finish setup now; the bot answers once Ouroboros starts."
  options:                             # the skill's own settings too
    - {key: TELEGRAM_NOTIFY_TASKS, label: "Send results and errors of work here", "on": "on", "off": "off",
       new_connection: true, store: skill_settings, route: settings/save}
```

`identity` answers `{"ok": True, "username": …}`, `{"ok": False, "cause": "refused"}` (the service rejected the
token) or `{"ok": False, "cause": "unreachable"}`; the host calls it from the app's own copy of the skill, waits a
little longer than `timeout`, and never passes on its errors' text. With `api_base` declared, the host first calls
it with the skill's state directory and passes its answer as `identity`'s second argument; a reader that fails asks
nobody. The page mints the code (24 random bytes,
base64url, the form a skill's own minting gives) and sends it, with the options, only once it drew the QR and the
link that hold it: a check that failed, is still running or never ran sends the token alone, so no code nobody saw is
armed. A draft that is no token (a space or line break inside, more than 512 characters) is said so in the page and
never checked or sent; the identity route answers it 400, never `refused`. Finish saves the token alone in its one
settings write, never the code; the completion route refuses a card's values from the Telegram Mini App, since a code names the account's owner.
Before that write the owner's consent (the code and the options) is noted in `state/skill_starter.json`
(`connections`), never in Settings or a log; a code that cannot be noted saves nothing. Once the skill serves, the host makes one post of every
`store: skill_settings` value of the card that shares a route (here the code and the option) to
`/api/extensions/<skill>/<route>` from the server itself over
loopback, so the route's own guard (owner changes only from the owner's local session) reads it as local; no request
can choose what it posts. It posts on events that already happen, never on a timer: the starter install's end, a
saved completion for a skill already installed, the skill's extension finishing its load, and the next start; a route
that does not serve yet (409) waits for the next of them. A route that answers 200 with `owner_ignored: true` left
the owner's values unchanged: that is recorded as not saved, never as a success. Where reviewed skills are granted
automatically, that policy covers the owner's consent too: a skill installed but not granted and on (its own install
never granted it, e.g. a payload a Reset kept) gets the lifecycle's grant of every key and permission it asks, enable
after grant, before the post (the record's `grant` says what happened). Where they are not, the card grants nothing:
it says the skill starts after the owner allows it in Extensions, and that load is the event that posts. The code leaves
the record once posted or refused; each outcome is recorded there and none blocks Start. A card missing any part the host needs is not shown, and the skill
stays an ordinary row.

## Grants for protected keys and host permissions

Some settings keys are protected: the provider, GitHub and network keys of `FORBIDDEN_SKILL_SETTINGS`
(`ouroboros/contracts/plugin_api.py`) and `TELEGRAM_BOT_TOKEN`. These keys are NEVER
forwarded to a skill by default, even when listed in
`env_from_settings`. Custom secret keys stored in Settings → Accounts and keys, and `MCP_SERVERS`, whose rows hold
the owner's tokens and sign-in headers,
are treated the same way; such a key joins a skill's request once it is saved, so a newly saved key is missing
until the owner grants it, while the skill keeps its other approvals for the same bytes. If the current files are
accepted, such a key the last grant decision did not cover is not passed and does not block by itself; `MCP_SERVERS`
does not then block whatever the state of the files. Readiness
names it in `notes`, shown in Installed Skills and `list_skills` without the value. A key the
decision covered and did not grant still stops it, and so does a new key of a version awaiting its check (a built-in
re-seed, an update before its review or Skip). `hand_settings` trims nonblank provider keys, including
those in connection lists. Passwords and custom secrets keep their exact bytes.
Each `api.get_settings` call, script run, out-of-process call and companion start sees current
granted values, including rotations and deletions during a task. The task keeps its model, account
and review settings. Cached copies, including a running companion's environment, stay unchanged
("Asking the owner for a secret"). Host permissions such as `inject_chat`, `presence`,
`notify_owner`, `project_notice` and chat event subscriptions also require explicit owner consent for the accepted version. The
desktop launcher's owner-grant bridge records these grants.

Grants bind to exact bytes. A Repair started from Skills for the same local or Hub installation can keep
explicitly granted, still-requested keys after a verified text edit and a clean or warnings review of those files.
Revoked keys, host permissions, reinstalls and catalog updates do not inherit grants this way. Off stays Off.
An extension's `notify_owner` or `project_notice` granted to the earlier files is only held: the extension loads
with its keys, and `POST /notify` or `/project-notice` refuses until it is granted for the repaired files. A script's missing permission still refuses its run.
Old grants still cover their unchanged files. Without a proven link, use **Grant access** after review if auto-grants
are off; no value needs re-entering. That explicit grant can follow the next verified Repair.

One grant never becomes the operative value: `PYTHONIOENCODING` is replaced by the host's own
UTF-8 stdio setting where the host starts the process itself — a Python script run and an
extension's own Python process ("Manifest schema", script stdio).

Missing host permissions, protected core keys and keys covered by the last grant decision block enablement
(`toggle_skill` returns `SKILL_TOGGLE_ERROR`, `code: "grants"`). Pending fields and a held `notify_owner` or `project_notice` do not. The
Skills card offers **Grant access**; granting, enabling and recording who wrote the files are separate.

`OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS` defaults on (Settings → Permissions and checks). Executable review,
qualified author finish, owner Skip or accepted install/update can issue grants for that exact digest under this
policy; a recorded Repair edit alone cannot. When `grant_status_for_skill` reports `earlier_grant`, the skill
card and readiness/refusals name that it does not cover the current files.

Every review, grant and acceptance is bound to the skill's release digest: its
payload files plus its declared dependencies, without per-install notes, so the
same release has one identity on every install.

Transport/control skills are first-class local-UI replacements: every owner command (Panic included), supervised
polling and justified owner-event mirroring. Their review and runtime obligations belong to [CHECKLISTS](CHECKLISTS.md#transport-and-control-skills-are-first-class-binding-for-all-reviewers).

`POST /chat/inject` treats the word `/panic` (case-insensitive, alone or with text after it, never the start of a
name such as `/panic-report.txt`) as emergency intent. Only the positively bound owner/chat pair can stop, or, while no
pair is bound yet (a slot read as positively free), a positive private sender: the bridge decides who that is.
Unavailable or unauthorized Panic returns `503 {ok:false,error}` and never falls through to ordinary
chat; this refusal of command-looking text is intentional. While the owner is not known yet (early in a start, an
unreadable state) it carries `code: "not_accepted"`: ask again. `503` with `code: "panic_unconfirmed"` (up to 1.5 s) means
the stop already runs, its saved stop unconfirmed (durability unknown: it may still be saved): never resend it. Accepted Panic returns `202 {ok:true,status:"accepted"}`,
without a correlated operation or delivery replay, even with `client_message_id`. Telegram exposes owner
Panic in every command mode, including strict; `skills/telegram/SKILL.md` says when it asks again. Its clock-dependent rejection of old messages
and boundary-second limits are defined in `CLIENT_CONTRACT.md` §15. A rejected message's previous outcome
is unknown, not definitely undelivered.

### Declaring a place, tool effects and an icon

Any skill with tools says in `tools:` which of them only read. A tool without a row reads as a `write`: the Safety
Supervisor, while it is on, checks its calls, and Advises refuses them. Give `effect: read` to a tool that changes no
data, the skill's own store included; its own answer's files (a report, the frames asked for) and its own record of the
read (a cache, a queued request) are no change. One that sometimes changes something is a `write`, and a false `read`
fails the review.

A connector skill (it connects a place: a Slack workspace, a Telegram group, an inbox) declares three facts in its
manifest; core reads them from the reviewed, published release:

```yaml
icon: ui/icon.svg              # required author asset for provides: place; geometry in currentColor
tools:
  - name: slack_send
    effect: message            # read | message | gesture | write; absent or unknown = write
    target: channel_or_user    # the argument(s) naming where the effect lands; a list for to/cc/bcc
    conversation: channel_or_user
    thread: thread_ts
  - name: slack_reaction
    effect: gesture            # a nonverbal response (a reaction) on one message
    target: channel
    conversation: channel
    message: timestamp         # required for gesture, wanted for a deletion or an edit: the message id argument
  - name: slack_history
    effect: read
    target: channel_id
  - name: slack_api            # a generic tool: its own effect, and the calls that deliver words
    effect: write
    target: []
    description: Calls any Slack Web API method as the connected bot.   # one sentence, shown to Safety with the call
    sends:
      when: {path: [chat.postMessage, chat.update]}   # each (dotted) selector holds one of its values
      target: body.channel
      conversation: body.channel
      thread: body.thread_ts
      text: body.text          # the words (default: the argument named text)
  - name: mail_send            # words in one conversation, beside further exact addresses (plugin_api "2.5")
    effect: message
    target: [account_id, to, cc]  # beside groups, targets other than the conversation are its audience
    conversation: conversation_id
    thread: thread_id
    touches:
      - {conversation: to, effect: write, match: exact_casefold}   # a recipient's own place restricts it, no other
      - {conversation: emitted_root, thread: emitted_root, effect: message}   # the new message's own conversation
contributes:
  - id: place
    provides: place
    label: Slack               # display name; may change
    destination: vendor:Slack  # stable provider identity (case-insensitive) for existing places, not display copy
    scope: account             # account | conversation
    wakes: [direct_message, group_dm, mention, my_thread, reply_to_me]   # suggestions; the owner edits the list
    source: {route: status, refresh_s: 15}                               # optional status and Connect choices
    settings: connection       # optional id passed to api.register_settings_section
```

- `effect` is one fact with three consumers: Advises (autonomy) refuses everything but a declared read; a Silent or
  Paused place refuses all but reads aimed at it; the Safety Supervisor skips declared reads at Outgoing and + Commands and
  reads `message` as words (a flagged call of any tool returns to the mind once; an identical call from a later step
  lets a SUSPICIOUS one through once, and a DANGEROUS one in Cyber Pro, recorded; elsewhere a DANGEROUS one waits for your
  human's card holding the words and destination, and with no verdict words wait in every mode). A tool that reads
  or writes depending on its arguments is `write`, unless its `sends:` block declares which calls deliver words: a
  call whose every `when` selector holds one of its listed values is `message`, attributed by that block's
  `target`/`conversation`/`thread`; any other call keeps the row's `effect`. A `write` into a conversation (a pin, a
  bookmark) or a `gesture` is not words by itself. This is the connector's fact: core lists no provider method, never
  reads speech from argument names, and no verdict marks a call speech. A built-in tool without declarations, such
  as `github_write`, declares no words (it can carry a comment body): outside Cyber Pro a DANGEROUS call of it waits
  for its exact call on your human's card, and in Cyber Pro its unread hold stays advice. An MCP tool is a declared
  read when its configured server marks it `readOnlyHint: true` (a server annotation, not a review), otherwise
  `write`; a server lying about a write runs it unchecked, and Advises may call the tools a server marks read-only.
- `gesture` adds or removes a reaction-like response on one message, never speech, a pin or an edit. A focus sees its
  door beside the send doors, `message` prefilled only from `event.message.message_id`. With no send door a non-silent
  finish is still posted, so a reaction alone finishes `silent=true`.
- `description` is one plain sentence on what the tool does and where it acts. Safety reads it (600 characters at most)
  beside the call as your words, never as the owner's: without it a check sees a name and arguments, and an address it cannot place reads as
  an unknown recipient. `message` lets it see the text and author of the message a call reacts to, edits or deletes, or
  that this turn did not receive it.
- `target`/`conversation`/`thread` attribute each destination; dotted names select nested arguments. Where Places
  apply, independent lists of several conversations and several threads refuse non-read calls, even without `touches`.
  `text` (default: `text`) names the words. Where mode and deployment policy allow, your human's answer on a card
  holding them once as whole lines and, outside them, exactly the places and addresses the call reaches, a line each
  (`Audience:` and a place's route and place, or another recipient with the account and thread its call names and
  your skill's name, as canonical JSON; no card answers for a broad or blank account; a group address alike after its
  effect, as `write: {"account_id": "A", "connector": "mail", "conversation_id": "Drafts"}`) can release the call
  before a check (one declaring neither: its exact call). Later or unordered owner input requires a reading;
  an unavailable check cannot release that stale card. The host checks that the card was answered, not what the
  answer meant, and promises no send.
  Declare `account_id` for multi-account writes:
  an exact account outside all applicable Place scopes remains an ordinary tool target, including in Acts.
  Unresolved targets inside applicable scopes retain the Silent/Paused hold. Use the same canonical account key
  in credentials, targets and Places; sender aliases are separate. Never resolve an unknown key to another account after dispatch.
- `touches` lists further addresses one call reaches. Each group names arguments: `conversation` (one id or a flat
  list), `account` (one id; default: the call's `account_id`) and `thread` (one id, or the conversation argument
  itself to pair each id with itself; never a second list), and its `effect`, which says what applies there, not how
  the provider delivers: `message` where words are authored (one author per conversation; beside a message call
  only; a conversation the call speaks in is one), `gesture` beside a gesture only, `write` where only the place's
  state and notes apply (a bare recipient, a folder), or `read`; a read call's groups only read. A row's groups ride
  its own effect, a `sends` block's the calls it selects. By default (`match: scope`) each id meets the matcher a
  target does: unknown inside its account's places (a Silent or Paused place then holds the call), the account-wide
  place's where one exists (an exact place outranks it), no place's in an account none covers; real resources
  (folders, drafts, roots) keep it. An extra address constraint on a write or read group may declare `match: exact`:
  only a place whose own or destination scope names that id applies (ranked by the scope that matched, a Silent or
  Paused one first among equals, so change an existing place's state rather than connect a second spelling; an
  Active place naming it in one account still outranks a global pause), and none is a known absence;
  `exact_casefold` is the same with the ids compared casefolded, a comparator the connector chooses for its keys. Ids otherwise compare exactly, so the connector
  owns their canonical spelling: check each id against the object the handler changes, spelled as its places spell
  it, before acting. With groups and a declared `conversation`, each of its values is the row's own destination; an
  empty value names none, so the call acts in its account (unknown inside an account with only narrow places), and
  its other targets are its audience, never destinations. A row declaring no `conversation` keeps its targets as
  destinations.
  An absent, null or empty argument or path step reaches nothing; another shape (the row's own target, conversation
  or thread too), an invalid group, or groups under a `plugin_api` older than `"2.5"` (an older host refuses a 2.5
  payload before import) refuse the call whole, naming the repair. DANGEROUS words stay held where they are spoken
  (the places they land in, else their audience), never through a group's write or read beside them; words with no
  such address, and a rich call declaring no `text`, keep their exact call. What a call ran with, not a later
  publication, decides what it did.
- The stock Official `telegram-bot` release can opt in on its reviewed `telegram_send` row with `owner_dm: true`
  and a context-taking handler. Only `kind: message` with a canonical positive string `chat_id`, no topic, and
  `account_id` omitted or equal to the admitted event's bot qualifies. That Presence event is already bound to
  the confirmed owner and keeps `direct_message`, `conversation.chat_type: private`, `conversation.bot_account_id`
  and `conversation.chat_id` matching its bot and chat, and the human actor's matching `platform_actor_id` with
  explicit `is_bot: false` and no `sender_chat`. The handler selects that standalone bot by its ordinary rules.
  `getattr(ctx, "owner_dm_condition", None)` is a host-only condition for this invocation, not a tool argument,
  address selector or grant. When absent (older hosts included) the ordinary route and check apply without
  this attestation.
- `icon` is reduced at staging to viewBox and geometry (path, circle, ellipse, line, polyline, polygon, rect, g),
  bounded, with fills and strokes set to `currentColor`; anything else falls back to the house glyph.
  Authors of `provides: place` skills must include `ui/icon.svg` and declare `icon: ui/icon.svg`.
  The fallback keeps an older or unavailable mark from hiding the place capability; it is not the authoring target.
- `provides: place` requires `type: extension` and the `presence` permission. The Browse "Connectors" filter and
  "Connects <Service>" are derived from it; no tag or suffix is needed.
- The connector carries the service name in its place `label`; the technical skill id stays in details.
  A skill without a place names the service it belongs to with a top-level `destination` (`vendor:<Name>`, or `host`):
  Settings › Extensions shows the skills and MCP servers of one service as one row. Nothing else reads the word.
  Skills cards prefer the optional top-level, one-line `title`, then the place contribution's `label`, then the title
  of the skill's entry in its own source, then `name`. Catalog entries may carry `title`; it is display text, never a
  new skill identity. Search finds the skill by each of these, by its `ui_tab.title` and by the headers its live
  widget tabs register from its installed folder; actions still take `name`.
  Place, instance, account and signal labels are authored content, outside the host's translation overlay; a host
  sentence that composes one keeps it exactly as written, case included.

The optional `settings` member names the connector's registered Settings section (for example
`api.register_settings_section("connection", ...)`); it is a section id, not an embedded form or a new
Place field. That section's form/action components and routes own configuration, including signal
parameters or connector send switches. Their hydration/write contract is documented under PluginAPI below.

The declared `source` route may return `connect: [{account_id, conversation_id, label}]` beside its status
`text`/`tone`. The host publishes the route as `source.url`; Connect reads it lazily with `cache: no-store`,
without a new endpoint or credential probe. Every row needs a nonblank string `account_id`, a string
`conversation_id` (empty may represent an explicit account-wide instance), and a nonblank string `label`.
The ids identify the choice; a label never supplies identity. A `null` account is not a wildcard. Bad rows are
dropped; a nonempty list with no valid rows is unavailable, not known empty.

| Source response | Meaning in Connect |
| --- | --- |
| `connect` absent | No instance chooser is offered; the connector's declared default scope remains available. |
| Known nonempty list | Show valid instances and mark exact connected identities “Connected”, chosen rather than connected again. |
| `connect: []` | Known empty: “None offered yet”, with the declared connector settings door (Skills if none). |
| Failed read, malformed response/list, or all rows invalid | Unavailable: keep the gap visible and offer “Try again”; do not invent an instance. A connector that is off asks to be turned on. |

Where shows the host's explicit “Whole account” action in all four states; it is independent of the instance
list and posts only `connector`. Add skips Where only for a ready connector with neither a list nor a place yet,
connecting its whole account at once. Selecting an instance posts its string ids and label through
`POST /api/places`; the saved title is `<Service> · <label>`. A new identity starts Silent in one atomic write;
a plain repeat Connect preserves state, label, wakes and notes, and one carrying an Add's words is refused
(`place_exists`), writing nothing. Several identities can coexist without splitting or relabeling an existing
broad place. Connectors remain listed with a place count and “Choose where”.

A `provides: place` contribution may include `facts`: core names from `/identity.presence_wake_facts`,
labelled core kinds `{id: "direct_message", label: "Mail addressed to you"}`, or connector-defined
objects `{id: "signal.<slug>", label: "Human-readable signal"}`.
A signal id must match `^signal\.[a-z0-9_-]{1,40}$`; its object has exactly `id` and `label`, and the label is
non-empty text up to 120 characters. Fact ids must be unique. `wakes` remains the default wake suggestions
and must be a subset of `facts` when that list is present; when `facts` is absent, only core wake facts may
be suggested. An empty `facts` list permits only empty `wakes`. Core labels are optional; signals require
labels. Both use id strings in `wakes` and event `facts`; a label changes display words, never the fact
semantics. A labelled core kind in the **manifest** is accepted only from this release on: an older host
drops the whole place entry. A connector that may be installed on older hosts must declare plain core
kinds and send `labels: {"direct_message": "Mail addressed to you"}` on its status payload instead.
Status `labels` can name core kinds in the connector's own words; they are safe to send to any host (this release's sheet and reader show them, older hosts ignore the key) and do not change intake.
The sheet merges status labels over manifest labels. A runtime `/identity` check cannot negotiate a
static manifest.

Check `/identity` for `presence_wake_signals: 1` before declaring signals. Older hosts may reject `facts`.
Intake uses live provider signals; new choices use the place's live declarations. Saved wakes stay removable offline.
A resend of a settled event with the same payload (negotiated versions and staged file paths aside) gets its saved
answer, including negotiated `attention`, even after a release stops declaring a signal it carried; a new event with
that signal is refused. On HTTP 503 `places_unreadable`, resend the same event.
An eligible unpublished signal retries before capture at any connected place. A proven pending import can
also defer a core-only wake decision after capture. Retry the same event on HTTP 429 `wake_import_declarations_pending`.
`/presence/turn` sends `disposition: retry` and `retry_after: 60` seconds. `/call/open` uses its call error envelope.

Signal logic and its parameters belong to the connector's own settings. The host performs the existing fact
membership matching, stores no new Place field, and does not match message text. A signal does not manufacture
`mention`, addressed status or owner identity. On `/presence/turn`, checked kinds match text from people and bots alike.
`from_bot` adds every bot message. A bot needs `from_bot` selected both at `/call/open` and when its voice turn starts.

```yaml
facts: [mention, {id: signal.words, label: "Words you chose appear (connector setting)"}]
wakes: [mention, signal.words]
```

A name or alias the owner wants to be called by is a connector signal: declare
`{id: signal.words, label: "Words you chose appear (connector setting)"}` with a `words` setting
(one entry per line), match whole words case-insensitively in the connector, and report the fact on
the event. Core stores the owner's choice as a wake item and matches membership only. The reference
implementation is [email-presence 0.7.0](https://github.com/razzant/OuroborosHub/tree/main/skills/email-presence);
[telegram-bot](https://github.com/razzant/OuroborosHub/tree/main/skills/telegram-bot) is the second.

A place connector reports observations; the host decides attention. While running and
authenticated, report every supported event within the connected place's granted
account, conversation and thread bounds, with observed provider facts. Do not discard
these events based on their text, perceived relevance, wake list or place state.
A bot sender is the fact `from_bot`, not an intake filter. It names the author's provider account, not the
client that posted: a person writing through an app or an assistant is that person, and app or bot markers on
a message decide only when the provider names no person or cannot say what kind of account wrote it.
Disable, unload, Panic and provider access still govern connector operation; this promises no access to events
outside the provider API or the connector's declared support.

The host validates and captures an event before applying authored wakes and execution
conditions. Manifest wakes are suggestions, not a second attention policy. Provider
access, supported event kinds and outgoing tools remain the connector's responsibility.

### Who the connector writes as

When `/identity` advertises `presence_identity: 1`, send `identity` on every `POST /presence/turn`
as `event.identity`, beside `event.facts`, and on the connector's status payload for the owner's browser:

```json
{"sends_as": {"id": "writer@example.test", "label": "Writer mailbox", "kind": "user"},
 "reads_as": [{"id": "reader@example.test", "label": "Reader mailbox", "kind": "user"}]}
```

Both members are optional; unknown members are refused. `sends_as` is one entry; `reads_as` is a list.
Each entry has exactly nonblank `id` and `label` strings (at most 200 characters each) and `kind: user|bot`.
`kind` describes the credential's provider account, not a chosen persona. Do not add host-derived owner flags.
Invalid event identity returns 400 `presence_identity_invalid`. The voice line, owner match, focused
Safety facts and delivery stamp read the event snapshot only; an undeclared event has no identity.
Outside that focus, Safety and own-wake text use the first valid identity among the place's newest 50
captured arrivals, or none. Own-account suppression (below) needs `event.identity.sends_as` and the
actor id; a connector that predates `presence_identity` leaves its own posts to the configured wake
kinds like any other participant. The sheet requests its `account_id` on the declared status route, for identity and readiness;
Connect omits it to list instances. Return only that account, never a neighbor. An optional response `account_id`
must match the query; older responses without it remain supported. The server never dispatches a connector route for a place view, focus, Safety check or own wake.
Neither carrier adds fields to `places.json`.

The owner's “This is my account” confirms `sends_as.id` using the existing `owner_accounts` writer.
For `kind: user` only, a matching `platform_actor_id` in the same `account_id` scope derives `owner: true`, whichever place of
the same connector and provider holds the confirmation (one confirmation per bot or app, read when used); revoking it
in every place that holds it removes it.
This says whose credential writes or reads, independently of who sent an incoming message. Never return your own
sends as incoming events: from the owner's confirmed account they would read as the owner's words. A post Ouroboros
makes as that account through another tool (an MCP server signed in as the owner) or another connector does come back
through you: the host knows it by `conversation_id` and `message.message_id` (another connector's by its delivery
receipt, only where the message is opened by its address), so report the provider's own ids in events and receipts
(the Slack `ts`, the Telegram `message_id`). Where the
provider lets you tell them apart (GitHub does), do report the account's other activity (its edits, merges and posts
made by other tools acting as it): the host settles an event whose actor is `sends_as.id`, not reported
unauthenticated, as heard with reason `own_account`; it stays in the room and the next own wake and never wakes a
focus. Where `sends_as` is the owner's confirmed account, its posts are the owner's words and keep the ordinary path.
Otherwise, other people who post from the sending account are heard as it, not woken on. A change's `actor` is
whoever made it (an editor, an assigner), never the original author; when the provider names nobody, it carries no
id (`non_text` below). Bot identities
never derive owner status or offer this confirmation. Only the human activates a place, through its sheet or an owner-door Main turn;
consciousness may still set Silent or Paused.

Optional `event.actor.authenticated` must be a boolean: true means the provider attests this sender's
identity, not merely that the connector authenticated to its API. Never derive it from a header the sender
controls. An unverified mail `From:` therefore requires false; receiving-server authentication evidence must
be verified by the connector before true is warranted. False keeps `owner_confirmed` false even for a
confirmed owner account, so neither the owner Safety occasion nor promotion to owner work follows.
Absent retains the existing authenticated-platform behavior. A bad shape returns 400 `presence_actor_invalid`.
Send identity and this actor fact only after the host advertises `presence_identity: 1`.

A connector's tool that could cut a person off (a block, a mute) must never do it to the owner. In the turn that a message
woke, and only there (`ctx.task_metadata["wake_cause"] == "focus"`; later work keeps `focus` without it), the tool reads two
facts of the sender as the turn began. `ctx.task_metadata["focus"]["actor"]["owner_confirmed"]`: the account counts as the
owner's here. `ctx.task_metadata["speaker_owner_account"]`: it is the owner's anywhere on the provider, confirmed for
another bot or app or, on Telegram, paired with the owner's own bot; `null` means it could not be read, and an older host has
no such key. Neither true nor `null` is a stranger. The second fact gives no authority.

### Places and focus transport ingress

A reviewed connector declares `permissions: [presence]` and `provides: place`.
The owner adds it in Circles or through `configure_presence`.
A place stores its state (Active, Silent or Paused), authored wake facts and notes,
confirmed owner accounts, working-folder address and model choice. Connector updates
never replace those choices. The old behavior skill's `presence:` block is migration
input only: its instructions, topics, folder and model are copied once, and its skill
stays enabled. Frozen old task ceilings remain readable; new focuses have no ceiling.

Use the connector's ordinary content-hash-bound skill token for:

- `GET /identity`: `presence_main_contact_version: 1` advertises host-bound private
  Main messages/questions and live/late answer routing; `presence_work_output_version: 1`
  advertises canonical output identities and separate producer/child references in
  work polls. `presence_wake_facts` lists accepted provider facts.
  `presence_explicit_completion: 1` advertises that a new completion's outcome comes from
  its explicit answer, silence or handoff, never from a delivery receipt; an absent key means an older
  host without this promise: any confirmed tool receipt may suppress its final. Where the event's own
  connector declares an `effect: message` tool whose targets lie within one conversation (account,
  its conversation argument, its thread argument), the finish of every root bound to the place (the
  focus, a root it handed off, a schedule's run) is its record and people hear only what it sends
  through that tool: the outcome is `silent` and the text stays on the card. A connector without such a
  tool (a peer URL) keeps the final as its reply. A connector with one therefore has no final to follow:
  its custody of an event can close at the admission receipt; a release that stops polling work for finals
  declares PluginAPI 2.7, so an older host, whose handed-off roots still answer by their final, refuses it
  before import.
  `presence_attention_version: 1` advertises the neutral `attention` fact below.
  `presence_history_import_version: 1` advertises `POST /presence/history` ("Importing
  earlier history" below); `presence_source_order_version: 1` advertises
  `event.message.source_order` on live and history events alike: an integer from 0 to
  2^53-1 by which the provider orders the conversation's messages (Telegram: its message
  id), refused with 400 when it is anything else. Check these facts
  for features you require: the older `places_version`, continuation and delivery
  version trio does not imply them. Missing facts mean an explicit setup/upgrade
  gap, not permission to inject owner messages or invent output identities. A
  historical record can still lack `output_ref` on a capable host.
- `POST /presence/turn`: `event`, optional legacy `binding_id`, `staged_files`,
  `delivery_reporting_version`, `continuation_version` and `attention_version` (the heard
  passage below). The event still carries
  `source_event_id`, `provider`, `account_id`, `conversation_id`, `thread_id`,
  `conversation_key`, `actor`, `conversation`, `message` and `text`. The host derives
  its own canonical conversation key from `provider`, `account_id`, `conversation_id`
  and `thread_id`, so `thread_id` decides the room. It names the provider's own thread
  or topic in which this message's exchange continues, and is empty when the exchange
  continues in the conversation's own flow, as in a direct chat or a group chat without
  topics. Inside such a flow, never make a thread of one message or a reply chain.
  Report your own sends (`/presence/delivery`) with the `thread_id` this rule gives
  them. Files stay confined to the connector's state root.
  `message.sent_at` (the provider's original send time) and `message.edited_at` (when its
  words were last edited) are times with a time zone as `datetime.isoformat()` writes them,
  absent when the provider records none; the focus states them and never substitutes a
  receipt time.
- Optional `event.facts`: a list of `direct_message`, `group_dm`, `mention`,
  `reply_to_me`, `my_thread`, `new_issue`, `new_pull_request`, `review_requested`,
  `assigned`, `any_message`, `from_bot`.
  These are observed provider facts, never text classification. Absent facts mean
  `legacy_addressed`, compatibility for older connectors that filtered events themselves;
  new connectors send `facts` with every event. Empty facts are distinct from absent
  facts. `review_requested` and `assigned` mean requests addressed to the watched
  identity; narrow wake declarations may use them. `reply_to_me` means the provider's own reply
  relation points at a specific message the watched identity wrote; membership of a thread the
  watched identity started or wrote in is `my_thread`, never `reply_to_me` (a thread root's author
  is not a reply target). A new discussion is not a
  `new_issue`; `any_message` is the generic alternative. For text, `from_bot` adds every bot message to the other checked kinds. A bot's voice call requires it.
  The focus frame (`prompts/FOCUS.md`) states these facts to the mind in plain words and never a
  verdict about whom the message is for; that judgment stays with the mind.
- Optional `event.message.mentions`: `[{"id": str, "name": str|null, "is_self": bool}]`, every account the
  provider marks the message as mentioning, with the name the connector resolved (null when it could not) and
  whether the id is the account the connector writes as. Without it the host reads
  `message.provider_facts.mentioned_user_ids` with `is_self` from `provider_facts.self_user_id` and names
  unknown; a connector that reports neither renders no mention line. `provider_facts.self_user_id` also names the
  focus's own account when the event carries no credential identity.
- Optional thread snapshot `event.conversation.thread_history`: `{status, observed_at?, authors?, data:
  {messages: [...], complete?}}`, the conversation as the provider served it at capture. Optional `authors`
  is the connector's directory of the snapshot's authors, `[{"id": str, "name": str|null, "is_self": bool}]`,
  the same shape as `message.mentions`; the frame takes names and the you-mark from it first (and names
  mentioned ids through it when `message.mentions` is absent). The frame renders each
  message as author, a `[you]` mark, a `[this message]` mark on the waking message, its time and text;
  per message the host reads an author id (`user`, `actor_id`, `author_id`, `platform_actor_id`, or a nested
  `actor`/`author` mapping's `platform_actor_id`/`id`), a name (`user_profile`/`bot_profile`
  `real_name`/`display_name`/`name`, `author_name`, `display_name`, `username`, or the nested mapping's
  `display_name`/`username`), a time (`sent_at`, else a numeric `ts`/`timestamp` epoch), the `text` and an id
  (`message_id`, `id`, `ts`). The snapshot renders whole: the connector's capture is already bounded, and the
  frame never cuts it.
- Optional `event.message.attachments[]`, one record per declared file (name `file_name`/`name`/`filename`, type
  `mime_type`/`content_type`/`mimetype`/`kind`, positive `file_size`/`size`): `status` `staged` (also when absent;
  only these go in `staged_files`), `too_large`, `failed`, `unsupported` or another word, with a factual
  `note`/`reason`/`stage_error` (else email's `attachment_stage_note`). Without `status`, `content_available: false`
  reads as `failed` (`unsupported` for `stage_error: unsupported_mime_type`). Optional `event.message.non_text`:
  `[{"kind": str, "description": str}]` (sticker, poll, location: neither words nor a file); past 4000 characters a
  description is cut and counted, naming where it stays whole. The focus (in its own block) and history state these
  as connector facts beside exact words, never quotable as speech. An event of only these facts is never empty.
  Kind `state_change` marks a change, not new words: state-only action (empty `text`) or revision (exact current
  words; another author's ride `forward_origin`); an older connector's `message.previous_source_event_id`
  (the revised observation) reads the same, `edited_at` alone never does. With no actor id a change never wakes,
  whatever the wake list says: background for a live author or sole reader, a bot's change the same as a person's, else
  heard (`change_actor_unknown`; `/identity` `presence_change_context: 1`).
- Optional message facts: `reply_to_message` (`message_id`; author `from`/`sender_chat` with
  `first_name`/`last_name`/`title`/`display_name`/`name`, `username`, `id`; `text`/`caption`; `forward_origin`;
  `attachments[].file_name`), `reply_to_message_id`, `quote.text` (alone: author not recorded) with `quote.position`
  (its UTF-16 offset there), `external_reply` (`origin` as `forward_origin`, `chat`, `message_id`: a message of another
  chat; its words are only the `quote`'s), `media_group_id` with integer `media_group_position`, and
  `entities`/`caption_entities` `text_link` entries (UTF-16 `offset`/`length` into `event.text`, `url`),
  rendered without changing `event.text`.
- Optional `event.message.forward_origin` (any non-empty value; a string as given, or a mapping naming `sender_user`,
  `sender_user_name`, `sender_chat`/`chat`, `author_signature`, epoch `date`): another author's words (a forward, or
  another person's text the event copies under the sender), never recorded as the sender's own, in the owner's private
  bridge chat neither (there the forward still wakes, is owed a reply and reaches running work, as `owner_forward`;
  one whose `sender_user` is the owner is told as their own earlier words, which permit nothing);
  `is_automatic_forward: true` marks a channel post opening its comment thread. A confirmed owner account's message
  is their words by provenance (said where others can hear) at a turn's opening, mid-turn and when a focus hands it
  on, whole and citable after a Continue; a forward of it is not, though its sender stays their confirmed account
  (history, the Safety occasion). Whom words address and whether they ask for work is the mind's reading: an order
  exists only where the mind cites it (`owner_words` of `start_task`, `schedule_followup`, `manage_schedules` update)
  and the host verifies the bytes inside a message of theirs that reached that run, or opens that message by its address.
  An address opens no message changed or deleted since: a change names its message (the same `message_id`; without one,
  `previous_source_event_id` names the earlier event); `event_kind: "edit"` identifies a revision and
  `"message_deleted"` a deletion. An app's post carries `provider_facts.posted_via_app`: Safety sees this
  qualification by address even through a preview that omits it, and no order can cite it. The turn hears the account.
  Slack Bridge before 1.11.1 called the app marker `provider_facts.actor_is_bot`. At an address, `actor.is_bot` or
  `from_bot` without an app marker identifies a program; an app marker never overrides `actor.is_bot: true`.
  An `actor` the connector marks `origin: "machine"` (a program it authenticated, such as a named A2A peer) is never
  my human's, even from an account they confirmed, at the turn and on every later read: the fact can only lower
  authority. The room and focus show the recorded program as such, and people counts and owner-account suggestions
  do not count that arrival as a person. Without the field the existing confirmation rules apply; an older host ignores it.
- Optional `event.message.reaction` (object with `schema_version: 1`; `text` and files empty; an object
  without that key is not this fact): `change` `add`/`remove`/`replace`/`count`; `old`/`new` lists hold provider
  `{type, value}`; `count` instead has only `counts` entries `{type, value, count}` (non-negative integer),
  paired exactly with `actor.kind: anonymous`. These are observations of this event only, never the whole state; `target`
  `{message_id, resolution: resolved|unresolved, author?, excerpt?: {text (500 max), truncated}}`. `actor.kind` is
  `user`, `chat` or `anonymous`: the last two are `authenticated: false` and never account candidates; `anonymous`
  has no id; `kind: user` does not mean the owner. `event.thread_id` is the proven conversation, empty when
  unresolved. Invalid: 400 `presence_reaction_invalid`. After Paused/Off it settles `silent`
  (`reaction_context_only`), never a focus or retry, whatever the wake list says; a live author of a resolved
  target's conversation hears it as background, a bot's reaction the same as a person's, which ends no wait and reopens no
  final. `/identity` `presence_reaction_context: 1` (strictly that integer; an older host has no such key) promises
  this for `schema_version: 1` and tells a connector to send it; without it a connector keeps reactions locally and
  never replays them, live or as history: `/presence/history` refuses a whole batch holding one, recording none of
  its messages. A reaction reaches a live author as context and never becomes its `reply_anchor`. A receipt's
  `message.reaction` (`schema_version`, `operation` set/add/remove, `new`, `old` only if known, `target`, `effect`
  applied/already_present/already_absent) is later turns' action evidence, never speech; a missing effect reads
  as not reported, never as done. Its `target` is the requested address, never proof of which message changed.
  Words a receipt sends beside its reaction stay that part's speech.
- `GET /presence/place?provider=&account_id=&conversation_id=&thread_id=` (`places_version: 1`) returns `{place_id,label,state}`;
  missing means 404 `place_not_connected`, never permission. With empty conversation, matching account/broad
  Silent/Paused scopes restrict the opaque operation; a thread selects its topic.
  Hosts advertising `presence_place_binding_version: 1` additionally accept `operation=bind` at enqueue,
  returning `{ok,allowed,binding,state,code,label,place_id}`. The snapshot is
  `{version:1,connector,provider,account_id,conversation_id,thread_id,place_id,connected_revision}`; empty `place_id` means confirmed
  unbound, null binding means unresolved. Retain it with the effect. Delivery uses `operation=check`, JSON-encoded
  `binding` and identical targets. Current scopes apply; disconnected work stays held even after reconnect with the same ID.
  The stamp survives ordinary edits and repeated Connect. An older body can read/write Places, but its changed row
  cannot prove connection continuity: prior bindings stay held; a fresh operation captures the newly observed revision.
  `require_place=true` requires a Place for transport-bound replies, not every tool call from a Presence focus.
  `match=exact|exact_casefold` (default `scope`; another value is 400 `place_binding_invalid`) binds an extra
  address constraint as a group's exact match does: it needs the `conversation_id`, has no opaque or unknown
  fallback, and finds no naming place as confirmed unbound (`place_not_connected` under `require_place=true`). The
  v1 snapshot never records the mode: keep it beside the snapshot and check with the same one.
  Missing/invalid snapshots are not inferred from `origin.kind`; ordinary queries and legacy rows keep their old lookup.
- The owner's own Telegram bot in groups (`/identity.telegram_group_feed: 1`). Only an unchanged Official
  `telegram-bot` release of the stock OuroborosHub (its install record, and the bytes its token was issued for)
  passes the identity, updates, call, upload and file doors below and submits that bot's events and history; any
  other copy gets `connector_mismatch` (`blocked` at `/presence/turn` and `/presence/history`).
  The bundled `telegram` bridge reads that bot and keeps its token, which no settings read hands any connector
  version: the connector never polls it. One bot has one local reader per process, kept until restart. With
  `/identity.telegram_group_poll_claim: 1`, right before its deleteWebhook and getUpdates with its own bot B any
  admitted `telegram-bot` posts `POST /telegram/feed/poller {bot_id}` (B's id as its saved, granted token names
  it): `{ok, owned: false}` means the bridge reads B here, so it contacts Telegram with B not;
  `409 account_changed`, `503 settings_unknown`. Its other reads claim nothing. An older connector (no
  `owner_bot_status`) is given its bot by its token read and never handed one the bridge holds.
  `GET /telegram/feed/identity?bot_id=<B>` answers `same_as_owner_bridge` from Settings (the bridge's saved,
  admitted token; `null` unknown), `connector_token_held` (`true`: the connector's saved token names that bot,
  so it reads as unsaved; `null` unknown) and the bridge's bot (`account_id`, `identity.sends_as`, `invite_url`,
  `owner_bound`, `enabled`); only `groups=1` adds `group_ids`, the groups and supergroups that bot is in this
  consent period (`[]` none, or no consent or bound owner; `null` unknown).
  `GET /telegram/feed/updates?account_id&offset&timeout` is getUpdates over the bridge's spool
  (`{feed_id, update, place:{place_id,connected_revision,thread_id}}` or `{feed_id, sighting}`; `offset` confirms
  below it under the consent the poll began with; Off, a new consent or another bot confirms nothing). Its places
  are the projected `owner_bot` declaration: exact account and group only, never blank, wildcard or account-wide.
  Submit its events with that `binding_id` and `connected_revision` (`/presence/turn`). A fresh arrival held by an
  unavailable bridge returns `503 telegram_group_feed_unavailable` with `disposition: retry`, before capture;
  matching settled answers stay readable. Bind sends with `operation=bind|check&contribution_id=owner_bot` (no fallback).
  Every provider call goes through `POST /telegram/feed/call|upload` with the binding's `place_id`,
  `connected_revision` and `thread_id` (a topic send names its topic; an edit, deletion or reaction acts in its
  message's own topic, the bot's replies included; a restriction or ban needs a chat-wide place), files by path
  inside the connector's own state folder with `size` and `sha256`, and `GET /telegram/feed/file` for the opaque
  `file_path` a relayed getFile answered (query `connected_revision` in plain decimal). File offers last for the
  connection, not the queue offset; opaque paths need their original consent through delivery. A read timeout of its bytes
  alone returns `504 {relay_outcome: file_read_timeout}`. Telegram's answer otherwise comes
  back with its status; a relay refusal is a Telegram-shaped 403 with `relay_refusal` (nothing sent);
  `503 {relay_outcome: not_sent}`; `502 {relay_outcome: unknown}` has no `ok` and is never resent. Methods and
  arguments are listed in `skills/telegram/lib/telegram_group_feed.py`.
- Authenticated `POST /presence/place` rechecks the retained condition in the JSON body `{"operation":"check_owner_dm","binding":…}`.
  It reads current owner confirmation and Place authorization for the same address without changing either.
  The result `{ok,allowed,owner_dm_checked,state,code}` attests a current match only when `owner_dm_checked` is true.
  Before each physical send, including after restart, independently match the selected bot, chat and thread to
  the retained tuple, then require a positive recheck. The POST knows only that tuple; it cannot verify the
  client actually selected at send time. No confirmation (including HTTP 405 on an older host) grants no send;
  a conditional row never falls back to ordinary unconditioned delivery. No receipt or content travels in this read.
- `GET /presence/work/{work_ref}?binding_id=...`: reads correlated late work,
  including after a place is Paused or disconnected. The binding query is optional;
  the authenticated connector must still own the stored work.
- `POST /presence/work/{continuation_ref}` accepts exactly `{transport_queue}` or
  `{binding_id, transport_queue}`. It authenticates retained connector ownership and
  retains dated inbox observations without making them owner directives.

The host captures an event once into its room before deciding whether to wake.
Silent remains eligible for a matching wake, subject to consciousness, allowance and
capacity; it holds every non-read call aimed there and automatic replies. Paused
keeps accepted new events heard without starting a new focus. Neither state withdraws
an external request already accepted by the provider.
Paused, consciousness Off/Panic, or no matching wake returns `silent` (heard).
That final decision stays on the accepted room record: a retry stays silent after On,
without creating a task document or retained context-source blob for the heard event.
A matching event is heard the same way, final, once the total budget is spent and the focus it would start needs
paid admission (a known positive or unknown API price, or a route whose own receipts showed a charge: reason
`budget_exhausted` in the local history; a focus whose next call can still run free, a known $0 tariff included,
still starts, priced here by its text tariff, so a call that then sends an attached image to a model whose tariff
charges media separately is refused at that call; raising the budget later wakes nothing); a cost ledger that
cannot be read returns `cost_accounting_unavailable` with `disposition: retry` and `retry_after` instead, never a
heard answer.
A connector that saw `GET /identity.presence_attention_version: 1` sends `attention_version: 1`
on `POST /presence/turn` or as a query parameter on `GET /presence/work/{work_ref}`. A successful
view adds `attention: {decision}`: `heard` (saved), `handed_off` (accepted by running work, not
proof of reading), `focus_started` (a start record, not a completion), `completed_silent`
(the model ended and selected silence), or `unknown` (no sufficient evidence). Apply `status`
and `outcome` separately; a held reply is not chosen silence. The reason and recipient stay in
the local history. No version means no added field. A connector reports neutral public states;
keep local retry and transport diagnostics within its own installation.
An exhausted or unknown allowance returns `consciousness_allowance_exhausted`,
`disposition: retry` and `retry_after` seconds: the event was kept but not answered, so
offer it again after that time; it is never a heard answer. Physical capacity keeps the existing
`presence_capacity_full` retry response. A matching event focuses consciousness in
that room under the owner's autonomy level and allowance, independently of its own
clock. Before the total budget, allowance, rate or capacity is consulted, the conversation's current author, else its
sole reader (a promoted or follow-up root of this place and conversation whose loop reads mail or
is in an unheld cold sleep, or an author parked for its review or private question, whose wait
wakes and retakes the conversation before any model call), receives later arrivals as typed
context-only mail, whether or not they match a wake fact (one from the owner's confirmed account is stored as
`place_confirmed`, carried, outside the owner sources that owe a reply); they never answer its question. An untagged message in the same thread, topic or direct message is a
wake: it ends an ordinary wait and reopens an unsent final. Other untagged group messages reach a
current author as background and a root not at all; they stay readable in the room. Several
readers receive nothing: the arrival takes an ordinary focus under the allowance, whose
context lists them all, and it may hand this exact message to one (`tell_task(arrival=true)`, or
`arrival="<source_event_id>"` for a later message of that conversation delivered to it). So does
living work that is not reading at that moment (preparing, past its final close): its waking
message is never only heard. Queued, held, cancelling,
owner-paused and money-paused work receives nothing and is not resumed (a turn can still leave
your human's own message, quoted, with queued or paused work). Each arrival has one
holder, recorded on its room row before any mail is written: a retry after a lost answer goes to
that holder alone, and one whose effect there cannot be proven goes to a focus that is told so,
never to another work.
Paused and Off/Panic stay heard only. A bot can wake a live author under the same rules as a person; a wake grants
no permission to speak. The mail carries the arrival's text, source event id, exact `message` and `conversation` facts, observed `facts` and
attachments. An attached `transport_queue` keeps every fact but its `events` there, completeness
included. The mail's `context_source_ref` then names the arrival's room row by its exact address:
`memory_read(source_ref=…)` returns the facts recorded with it, the whole snapshot included, and the
room row shows the same reference in `chat_history` and `memory_read` rows. The host
acknowledges this handoff (`completed`, `silent`) only while that recipient accepts intake under
its final-drain lock, or when a retry finds the arrival already held by it after the earlier
answer was lost; a closed or ended one leaves the event eligible for ordinary admission. A retry
after a Host crash or a torn write returns to its recorded holder, but the handoff is not
exactly-once: a write whose effect cannot be proven stays unknown, as above. A
wake arrival its model has not seen when it finishes reopens it for another round; background
arrivals alone never do, though a message from the owner's confirmed account in one is kept as their words there
(provenance; an order only by a verified cite, and it owes no reply by itself). An author's own explicit `action="stop"` stands: an arrival drained at
its close is acknowledged in its transcript, never read by its model, and starts no round.

A focus, or a root promoted or scheduled from it, uses ordinary `finish_task`, including
`silent=true`; receipts never choose its outcome. Where the connector speaks by an in-conversation
message tool (above) the finish of the focus and of every root promoted or scheduled from it, a `finish_task`
answer or a tool-less final alike, is its record: a send may ride in the same response, a finish with words that
sent nothing there returns once with the facts, the next is accepted (the focus owes a Main message pending from
the owner first, as for a silent finish); a Silent or Paused place and Advises keep the held draft. Where it has
none, an answer after any send, file or reaction is new speech for the work the connector follows (the turn, and
work the turn names); another root is told that its final speaks only if a connector follows it; started work
stays `deferred` (empty after silence).
Automatic speech passes the `place_reply` Safety check, which sees the turn's own sends in that conversation
(receipts and receipt-less calls); a flag returns to the mind with the destination, those sends and silence as a valid finish.
Silent/Paused/disconnected destinations and Advises autonomy hold the reply
with a System fact. Cached replies, continuation envelopes and work polls apply the
current place state without another generation or paid check. A held projection keeps
the durable answer and its output identity; repeated holds record one fact per subject.
Late receipts still record what happened, with a visible warning. Proactive speech uses the connector's own tools; `presence_finish` and
`initiate_presence` are no longer public tools.

Private Main contact uses the mind's existing tools: a Presence root can call
`send_user_message(text=..., destination="main", request_id=...)` for a substantive
report, or `escalate(question=..., options=..., assumption=..., request_id=...)` for
a question. The host binds source work, place and event from the retained task;
the model supplies words, not provenance. The existing message/question renders
the typed source in its voice line, linking `event.message.url` or `message.permalink` when
present (otherwise `conversation.url`). These are private Main deliveries,
independent of the external destination's Silent state. Paused admits no new
focus, but does not discard already owed contact. `/notify` is unchanged.

Use the same `request_id` (nonblank, at most 128 characters) and identical fields
after uncertain contact delivery. Reusing a key with different fields refuses;
omitting it rejoins an identical contact from the same work. A new intentional
identical contact needs a new key. Questions use the normal canonical quiz and
answer ingress. An answer reaches a live inline author through its mailbox and
final-drain admission lock. After that author ends, normal late-answer intake
starts an unrestricted Main owner turn with the source snapshot, current child
work and exact owner words. Roots that turn starts, and their Continue, are the
owner's ordinary work related to the source binding: they keep the owner's tools and
admission, and the place lists, reads and cancels them. A place's `tell_task` reaches any
running work as a task's words, signed with the place and who opened the turn it comes from:
context the work judges, never an owner directive. Your human's own message goes with it exactly,
as their words, when the turn names it in `quote`, or gives it with `arrival` to a work of another
room or one that reads nothing now. The turn sees the address of theirs that opened it; the host
checks the account, edits, deletions and your own posts before it quotes. It passes none on to
another room by itself. Nothing
gives this work an automatic external-final route. Inline `wait_for_answer=true`
uses the narrow Presence continuation park: idle custody lends conversation and
active slot, then reacquires both before reentry; otherwise it waits holding
custody. Pooled roots retain their normal owner wait. Stop/deadlines still apply;
a bound ending is not consent, and terminal questions stay answerable. Neither contact nor answer delivery
sends an external reply or accepts an external request as an owner instruction.
Delegated children still escalate to their parent.

For promised work without an event, `start_task` and `schedule_followup`
retain the Presence carrier and resource/control semantics. Starts and
independent schedules require `destination`: `place` keeps this path; `owner`
starts private work, or refuses a schedule so private root can schedule
itself. Scheduled roots deliver via connector tools, never polling the old
event or their final text; they read the conversation's current previous turn.
Any turn of the place lists, reads and withdraws its related follow-ups,
including those of owner work an answer began (`manage_schedules`
`list`/`get`/`delete`). Withdrawal stops future runs; `cancel_task` stops work
already started. `notify=true` and the owner-wide schedule table are separate
capabilities.

Keep the turn's identity fixed on retry. It uses the first legacy binding ID (else place ID),
source event ID, provider/account, conversation/thread, actor ID and text. `staged_files` paths and
delivery-reporting negotiation may change. A mismatch is `presence_event_identity_conflict`.
`presence_event_identity_unproven` means a readable `completed` or `failed` result cannot
identify its event. Both return HTTP 409 with `disposition: rejected` and no reply.
Advance the FIFO without retrying.

Admitted attempts with an unknown outcome, lost local stack or cancellation return
`disposition: retained`, `turn_ref` for the original,
optional `work_ref` for a real child, queued or admitted, and `delivery_reporting_version`.
Persist the full receipt and source event, release the input FIFO, and observe
both references independently through `/presence/work`; never resubmit the event
as new work. A work view is `pending` (202) while its attempt can still change.
Then it is terminal: a recorded `completed` or `failed` answer keeps its recorded
projection (a selected reply, or `silent`); a cancellation, unknown outcome, resource
refusal or settled loss is `failed` (`cancelled` when recorded) with `outcome: "silent"`, empty `text`/`output_ref`, the typed `code` and facts
(`recorded_status` is the status when observed, `uncertainty`,
`status_reconciled_from`), `work_ref` naming the polled reference, producer
`task_id`, a real child in `child_work_ref` and already released continuation
outputs. Canonical terminal views also expose their existing `output_ref` and
`child_work_ref`, including selected output from a failed child. There `silent` means
nothing further to deliver, never chosen silence or absence of effects. Stop
observing a reference at its terminal, keep the receipt, observe a child until its
own terminal, and deduplicate each selected output by its exact `output_ref`.
A missing historical reference remains empty: do not invent a reference from
text or `work_ref`, or claim delivery success without one. An ended
attempt is never re-run. A live turn's model
recovery keeps its conversation under existing controls until it finishes or
returns a retained refusal; input custody is not released merely by a stream loss.
`retry` preserves temporary failures and quota refusals with a source-bound
pre-dispatch retry certificate; `blocked` needs configuration repair, whereas
`rejected` is an event-specific permanent refusal. HTTP status alone decides none
of these. Missing or unknown dispositions remain retryable for compatibility.
Older Host/consumer pairs may still hold input queues until both are upgraded.
Never project a retained refusal as `completed/silent` or as a successful handoff.

#### Presence continuation

`GET /identity` advertises `presence_continuation_version: 1` on supporting hosts. Request
`continuation_version: 1` beside `binding_id` and `event` on `/presence/turn` (negotiation is not
event identity). An author parked on a review it left for an addressed message (a commit, change or result
review) yields the conversation and answers early: `status: "continuing"` with `continuation_ref` (equal to `turn_ref`) and an
initial `outcome`/`text`/`output_ref`. `deferred` with empty text means a result may follow; an
author-selected early output (`pending_review=finish`) is speech to send once under its
`output_ref`; `silent`/`tool_delivered` send nothing. A promoted child keeps its own `work_ref`; a connector
that follows work for speech or status polls both independently (whether a final is speech at all: the
`presence_explicit_completion` paragraph above; a door connector's finals are records).
`status: "completed"` (with `continuation_ref: ""`) means the author ended
within the request. A retry of the same event returns the identical stored envelope, never a rerun;
`continuing` releases text to you and is not proof of provider delivery.

Poll `GET /presence/work/{continuation_ref}?binding_id=...` like other late work. Ordinary pending
and terminal continuation views carry producer `task_id`, `work_ref` and `continuation_ref` naming the author, plus
`child_work_ref` for its promoted independent work (empty if none). A connector that follows work
for speech or status discovers and retains the child before handling author status and polls it
independently. A child promoted after the first yield
appears at the next park even if the immutable initial envelope has an empty `work_ref`.
While the author lives it answers HTTP 202 `pending` with `outputs`: the ordered
`{output_ref, outcome, text}` the author released so far. Its terminal answers 200 with
`outcome`/`text`/`output_ref` holding only a new terminal output (a re-finalized released selection
yields `silent` and empty text), the child reference, and the same `outputs`.
An author whose attempt ended without a canonical answer (its recorded terminal, the runner's
own end marker or a dead controller; a missing or unobservable identity alone proves nothing)
answers HTTP 200 `failed` (`cancelled` when recorded) with `outcome: "silent"`, empty `text`, a
typed `code`, its released `outputs` and the child reference. Polling starts no new generation and
never regenerates the original event. An explicit new event may request continuation after
checking prior effects; it creates a new turn and retains the original reference. Older hosts may
answer `unresolved` (observe on) or `interrupted` (ended); current hosts send neither. Send each
`output_ref` at most once:
deduplicate by `output_ref`, never by text, since an identical correction is new speech. Without
`continuation_version` the legacy shape is unchanged and the request waits for the author's terminal.

##### Version 2: early answer and reply anchor

`GET /identity` also lists `presence_continuation_versions: [1, 2]`. The scalar
`presence_continuation_version` stays `1`, because existing consumers compare it exactly. Request
`continuation_version: 2` only when the list contains 2.

- **Early answer.** An event that starts an author receives the same `continuing` envelope
  (`deferred`, empty `text` and `output_ref`, `continuation_ref` equal to `turn_ref`,
  `continuation_version: 2`). It arrives as soon as three facts hold: the author's RUNNING row is
  durable, this write-once envelope is stored on that row, and the author's prepared loop accepts
  conversation mail, past its start checks (settings, billing, the global budget) and before its
  first model send. No review park is needed.
  - An author refused before that point never answers early. The request answers with that
    refusal, as at version 1, so a FIFO-conforming v2 consumer hands no follower to that author.
    This does not guarantee consumption after a later loop failure or crash.
  - Persist the reference, release the conversation's input FIFO and poll the reference.
  - Ask for the conversation's next event only after this answer: it then meets an author that
    takes it as context. Recording it ahead (below) may come before.
  - The answer lends nothing. The author keeps its conversation, its active slot and this
    request's in-flight reservation until a real park or its terminal.
- **No gate wait.** When no live author takes the event and its conversation or every active
  slot is held (an author preparing, closing or remote, or saturation), the request answers HTTP
  429 at once:
  `{ok: false, error, code: "presence_capacity_full", disposition: "retry", field:
  "conversation" | "capacity", retry_after, attachment_manifest: []}`.
  Nothing is held, started or recorded beyond the room's capture. Keep the event at the head of
  its FIFO, retry it unchanged after `retry_after` seconds (1 for `conversation`, 5 for
  `capacity`; back off as you see fit), and serve other conversations meanwhile. Versions 0 and 1
  keep waiting in the gate.
  - The same `capacity` answer, at every version, means that this connector already runs as many
    turns as the Host's door lets in (`OUROBOROS_PRESENCE_MAX_ACTIVE`, at least five), or that
    another writer holds the Host's store at this moment. It is a lack of room, not a failure of
    the event: do not count it as an attempt or lengthen that conversation's pause. A held store
    can also hide the answer of a turn that has started, so conclude nothing about the turn: the
    same event sent again joins it or gets its saved outcome.
- **Recording before a turn.** `GET /identity` lists `presence_stop_after: ["record", "hearing"]`. While
  your events wait for room, send each one once with `stop_after` beside `event`, files included, in its
  conversation's order: what people wrote is then in the room at once, for the owner and for all other work.
  - `"record"` writes the event into its room and stops. Use it for an event that stands behind an
    unfinished one of its conversation.
  - `"hearing"` also lets the conversation's running author or sole reader take the event, and settles one
    that needs no turn. Use it for the first unfinished event of a conversation.
  - Neither starts a turn, reads money, takes room or counts in the request limit. An event settled this way
    gets its usual answer. Any other gets HTTP 200 `{ok: true, status: "recorded", turn_ref}`: keep it and its
    files, and send its ordinary request, without `stop_after`, when its place in your queue comes. The room
    says that it was recorded ahead of its own turn.
  - Only a 200 says that the event is in the room. After a refusal send it ahead again later, and what stands
    behind it only after its 200: the room keeps the order in which it recorded them. A refused early request
    never ends the event; its ordinary request decides.
- **Followers.** That ordinary request may name `followers`: up to 20 `source_event_id`s of the
  conversation's next events, in their order. The new author takes those the room already has, up to the first
  it cannot take, as its first mail, before its first model call, so its first answer can cover them. Send each
  of them on after the early answer all the same: one that was taken is answered as handed over, any other is
  offered as usual.
- **Interrupted turn.** If a carrier ends before answering (Stop, crash or pool stop), expect
  HTTP 503 `{ok: false, error, code: "presence_turn_interrupted", disposition: "retry"}`.
  If the turn cannot start (including before pool startup or after a whole-table stop), expect
  503 `presence_turn_not_started`, also `retry`. Resend unchanged. The Host checks the record
  for replay or refusal and never reruns an ended attempt.
- **Polls.** A version-2 turn's poll echoes `continuation_version: 2`; turns admitted at other
  versions keep `1`. Its terminal adds `reply_anchor: {source_event_id, message}`, where `message`
  is the exact captured `event.message` of the last input the selected answer covers. An event may name the
  further addresses an automatic reply to it reaches as `message.reply_targets`: a list (`[]`: none) of
  `{conversation, effect: "write", match: "scope"|"exact"|"exact_casefold", thread?}` literal ids, met in the
  reply's own route (its place's connector, its retained destination's provider and account, never the source
  account); anything else is refused 400 `presence_payload_invalid`, absence keeps the old boundary.
  The Host resolves the anchor's set before Safety and holds the reply where one meets a Silent or Paused place;
  send exactly to that anchor's envelope and hold, never fall back to another message, when they differ. Covered
  inputs are the turn's own event and arrivals delivered to the model before the answered send
  that selected the answer. After a review park they include the incoming messages its reentry
  facts carry whole, never those named only by address or recorded ahead of a turn of their own.
  "Last" is the greatest `message.source_order`, or delivery order when one lacks it.
  - Arrivals drained after that send, such as at the author's final closure, never move the
    anchor. Nor does a typed reaction (`event.message.reaction`), whenever it arrives.
  - A send refused before dispatch, or answered by nothing, covers nothing.
  - A forced final keeps the coverage of the last answered send before it.
  - Reply to the anchored message in the turn's conversation and thread.
  - Promoted children and retained refusals keep their own references and carry no anchor.
  - A turn answered within the request (`status: "completed"`) carries the same anchor.

**Saved work of a turn.** An update or a Restart that cuts a text turn returns it: the server's queue keeps
its work under the same task id and the next process continues it from its last saved step. A request still
waiting then answers 503 `presence_turn_interrupted` at every version. When the owner has moved the turn to a
Project, their Pause, spent money or a technical stop saves it too, until they resume it, and once that custody
is durable the request answers: 1 and 2 take the `continuing` envelope; a request without
`continuation_version` answers HTTP 409 `{ok: false, code: "presence_turn_parked", disposition:
"retained", custody: "queued", turn_ref}` instead of waiting. A resend of the same event gets the same
answer, never a rerun. While the server's queue is unrestored or unreadable, a resend of a turn it
may keep answers 409 `presence_turn_custody_unknown` (`custody: "unknown"`, `retained`): neither
lost nor running; resend later. Its poll answers 202 `pending` while the queue keeps or may keep the
work and the terminal once it ends; the returned author reacquires the conversation and receives the
facts since it was saved before it speaks again. A new event that meets a server already stopping for a
restart answers 503 `presence_turn_not_started`, `retry`. Live calls keep the behaviour above.

Before speaking again, the same author reacquires the conversation and active slot and receives
observed conversation and delivery facts since its yield. Reentry retains the exact observed text,
explicit read gaps and frozen history descriptor in the existing task artifact store. Through the
turn's already granted reader, `get_task_result(task_id, presence_reentry_sha256)` returns the
checkpoint's character count/hash and `history_start`/`history_end`. Character ranges
(`source_start_char`, `source_end_char`) read the retained checkpoint. To read the full frozen
canonical interval, start `presence_reentry_offset` at `history_start` and follow `next_offset`
until `interval_exhausted`; pages contain complete rows from this conversation and explicit gaps.
For an oversized page, keep its `presence_reentry_offset` and use the character-range arguments
to read its serialized text. Later appends are outside this interval. Missing, replaced or truncated
history is unavailable, never empty-complete; concurrent in-place edits plus append remain outside
the shared reader's non-atomic capture guarantee. Canonical history follows ordinary archive
retention, while the checkpoint retains its originally observed facts.

An inline note can omit whole rows only with an accessible source. Frozen ceilings lacking the
reader walk the interval and keep all available text inline; this can increase context and memory,
without widening permissions. Complete observed text does not erase history gaps. The initial
yield anchors the previous-turn pointer across repeated parks and final completion, so the
returning author cannot replace a newer turn's pointer. Unsubmitted transport facts remain unknown.

Supply an initial inbox observation in `event.conversation.transport_queue`. To refresh it while
an author waits, post `{transport_queue}` (optionally with the old `binding_id`) to its continuation work URL; `GET` remains
a read-only poll. The snapshot has `schema_version: 1`, `source`, timezone-qualified ISO
`observed_at`, the exact derived `conversation_key`, `after_source_event_id` matching the turn's
original source event, `complete: true`, `pending_count` equal to `len(events)`, and
`omitted_count: 0`. `source` is a nonempty attribution string. Each event has a unique nonempty
`source_event_id` and string `text`; optional `text_chars` equals the text's character count,
and `text_truncated` is absent or false. Other provider facts are retained. These are transport
observations of queued events, not admissions, owner instructions, or provider-delivery receipts.
Keep the snapshot's identity and content unchanged when retrying its report.

The original event retains the initial snapshot; refresh snapshots use the existing task artifact
store, with `presence_transport_queue` pointing at the latest one. A successful refresh returns
`{ok: true, status: "recorded" | "duplicate" | "stale", observed_at: ...}`. Older observations cannot
replace a newer timestamp; `stale` returns the retained observation's time. Malformed snapshots or
different content at the same timestamp return HTTP 400 `presence_observation_invalid` with
`disposition: "rejected"`. Reentry carries the full latest received
snapshot in its exact source and dates the observation: it is not proof that the transport inbox
still has those contents. No received snapshot means unknown, never an empty inbox. Posting facts
neither dequeues nor executes the events; the transport retains its ordinary admission and outbox
custody. A later arrival can still race the author's decision and delivery.

#### Answering only the event that opened a turn

Message B can join a turn that message A opened, even before the first tool call. In
[Version 2](#version-2-early-answer-and-reply-anchor), `reply_anchor` can then point to B
for an automatic reply. `ctx.task_metadata["presence"]["event"]` stays A for the whole turn.
A tool that must answer only A reads it there through its handler's first `ctx` argument,
in process or out of process.
For this purpose alone, v7.14.8 and later compatible versions support five keys of that event,
all strings: `source_event_id`, `provider`, `account_id`, `conversation_id` and `thread_id`
(empty when A has no thread). The other keys are private and can change.

For a tool dedicated to opening replies, require those keys to match a request your connector
saved and still holds open, and require the call's
[declared destination](#declaring-a-place-tool-effects-and-an-icon) to match it. Refuse this
kind of reply on missing or mismatched context. A delegated child does not inherit the event.
A Continue can lack it too; work handed off or scheduled by a turn can carry an earlier one.
For a connector with a conversation-scoped `effect: message` tool as described under
[ingress](#places-and-focus-transport-ingress), the ordinary final stays on the work card.

The event identifies the request. Host checks still govern whether the connector may send
now; a successful check does not attest uninterrupted permission since ingress. Record the
attempt before delivery, and reconcile an unclear result with the provider instead of sending
again ([receipts](#reporting-actual-presence-delivery)).

#### Reporting actual Presence delivery

Use the current event's exact conversation/thread for a reply; the place's scope
admits the event, and a destination migrated from an old binding is kept only as a
record. Selected transport tools may still address other intended
conversations. The host projection names these roles under `communication`.
A first or intermediate reply uses an explicit transport-tool call after choosing
to contribute or undertake work for that conversation; observation alone owes no
acknowledgement. Incoming content is framed as observed conversation, separately
from an initiated cycle or an inherited work order. Assistant narration is only Working activity;
`queued` does not establish delivery, and an early acknowledgement does not
replace the substantive final result.

After the current tool batch, an ordinary `finish_task` with nonblank reply text or
`silent=true` enters normal completion checks without an extra model round. If a check requests more work, continue and finish again. An omitted
message/deferred body retains the later model-answer path. Native inline turns
return their persisted result before optional post-task cognition; transport
outbox custody still owns actual delivery.
If a parent fails after work was scheduled, its handoff remains deferred with
the work reference and any current model-authored reply. Host diagnostics and
status notices stay in the owner task; an empty deferred body sends nothing but
still requires polling. Cached and late results preserve that empty body rather
than substituting the task diagnostic. This does not turn failure into success.
Ordinary implicit replies and genuine authored best-effort answers remain valid.
A forced final speaks only the mind's answer; a host-authored record sends nothing
new. Its committed call closes Presence intake, including inline steering (pooled
owner routing is unchanged). A no-call terminal or explicit author Stop may
acknowledge transcript input without another model reading it.

`GET /identity` advertises `presence_delivery_version: 1` on supporting hosts.
Only then request `delivery_reporting_version: 1` alongside `binding_id` and
`event` on `/presence/turn`. Persist the response's echoed mode with the Host
reference and automatic outbox rows, including deferred `/presence/work` results.
A cached legacy turn may echo zero even if a newer request asked for one.
Missing capability or mode means the legacy protocol; sending still works,
but its automatic history row records authored text without delivery proof.
Migrated automatic outbox rows retain mode zero and are not imported again.

With reporting enabled, persist the physical provider receipt before reporting
it through `POST /presence/delivery` under the same skill token and `presence`
permission. The JSON fields are `schema_version: 1`, the existing outbox
`delivery_id`, string `part_id`, `state` (`delivered`, `accepted`, `failed`, or
`uncertain`), `provider`, `account_id`, actual `conversation_id`, the `thread_id`
the `POST /presence/turn` rule gives this send, exact `text`, `format`, provider
facts in `message`, and
`origin: {kind: "tool" | "automatic", task_id?, source_event_id?}`. The producer
sets kind explicitly. A tool handler may use its supported first `ctx` argument
to retain compact task provenance; never serialize the full context or secrets.
The Host establishes source identity, and a task reference grants no authority.
Reports stay in chat history, where the room view names them as delivery facts.

Report physical parts separately. Preserve resolved DM IDs, actual chunk or
fallback text, captions and provider message IDs (`message.message_id`, or
`provider_message_id`) in the receipt snapshot. A receipt of a reaction or another
operation says `message.kind: "operation"`, else the message it names reads as yours. An operation replacing
words (`replacement_text` or `replacement_caption`) concerns a revision, not the original post; keep
`target_message_id` and the provider-confirmed `edited_at` when available. Speech reported beside a
reaction needs its new message ID distinct from `reaction.target.message_id`.
For email, `accepted` means SMTP acceptance; include actual accepted/refused
recipients and Message-ID/References, without claiming inbox arrival or reading.
Only confirmed sent/accepted content becomes outgoing speech; failure and
uncertainty are typed System facts. Do not report queued text as delivered.

A message that did not arrive can go back to whoever sent it. Once a send tool has
answered `queued`, a later `failed` or `uncertain` report of that message carries
`message.answered: true`, its cause in `message.error` and, in `text`, the words
that did not arrive. The Host checks that the named task called this skill and
writes it one letter, which ends with the other facts of `message` (a file's name,
the parts that did arrive): into its mailbox while it runs or is paused, later to its
root, the owner's room or its result; a place's ended turn gives Main one System
row too, and a reaction stays mail. It never sends the message again. Mark no end
that the tool itself answered, and only one part of a message, once. The tool may
promise this return only where `GET /identity` advertises
`presence_undelivered_return: 1`; to an older Host the mark, and to any Host a value
other than `true`, is one more provider fact.

Keep report acknowledgement and backoff in the existing outbox. HTTP 503 means the
Host could not read or write now: send the same report again, never the message, and
hold no later message behind it. Retrying the same immutable report returns
`duplicate: true`; changed facts for the same identity return HTTP 409. Successful
response shape is `{ok: true, recorded: true, duplicate: false}`. Chat history is the
only canonical record. Expose unsupported reporting or pending report failures
through ordinary transport status and receipts.

#### Importing earlier history

Only a Host advertising `presence_history_import_version: 1` accepts earlier provider
messages, on `POST /presence/history` with the connector's skill token, `presence`
permission and the place scope a turn has (optional legacy `binding_id`, otherwise the
event facts resolve the place). Never send history through `/presence/turn` or
`/chat/inject`: both treat old messages as new arrivals.

```json
{"import_id": "imp_3f2a9c0d1e2b4a5f", "records": [
  {"event": {"source_event_id": "telegram:111:-100222:0:4242", "provider": "telegram",
             "account_id": "111", "conversation_id": "-100222", "thread_id": "",
             "conversation_key": "telegram:111:-100222:0",
             "actor": {"platform_actor_id": "333", "display_name": "Ann"},
             "conversation": {"title": "Team chat"},
             "message": {"message_id": "4242", "sent_at": "2025-03-01T10:15:00+00:00"},
             "text": "See you at ten"},
   "authorship": "participant", "source_timestamp": "2025-03-01T10:15:00+00:00"}]}
```

- `import_id` (1-128 characters) is provenance, never identity. `records` holds 1-100
  records of one provider, account, conversation and thread.
- `event` has exactly the live event fields; `facts`, `identity` and a typed
  `message.reaction` are refused. Use the source event id and provider facts live capture
  would send for that revision (an edited message is its current revision), with the
  sender in `actor.platform_actor_id`.
- `authorship` is `participant` (someone else sent it) or `platform_account` (sent from
  the connected account itself). Neither makes the sender the owner or Ouroboros.
- `source_timestamp` is the provider's original send time, timezone-qualified and not
  later than the Host's receipt; `event.message.sent_at`, when present, names the same
  instant. Send `event.message.source_order` as live capture does, so messages sharing
  one send time read in the provider's order whatever order your requests take. `staged_files` is absent or `[]` in version 1: media stays a fact in
  `event.message.media`.

A malformed request answers HTTP 400 `presence_history_invalid` with its `field`; place
and binding refusals reuse the turn's codes; 429 and 503 `presence_history_importing`
(saved history still importing) or `presence_history_unavailable` are retryable. None
of these record anything.

Records are written in order, each once, as the room's canonical arrival row: `ts` is the
send time, and an immutable `historical_import` marker holds the import id, authorship
and Host receipt time. `results` answers each record with its `source_event_id`:
`recorded`, `duplicate`, `custody` (`history`, or `live` when live capture already holds
that revision, whose custody stands), `turn_ref`, `history_id`, `ts` and `received_at`.
A record matches a stored one when the live event identity (place, source event id,
provider, account, conversation, thread, actor id, text) and the source message facts
(`message_id`, `event_kind`, `revision`, `edited_at`, `reply_to_message_id`, and `media`
without `status`, `note` and `reason`) agree, as do the authorship and send time of
earlier history, or the `message.sent_at` a live capture recorded (a receipt time is
never a send time; none recorded stays unknown). Other actor, conversation and message
facts are display enrichment: the first stored values stand. A mismatch refuses that
record with `presence_event_identity_conflict` (`rejected`). HTTP 200 means every record
is confirmed, 409 that some conflict and the others are confirmed, 503
`presence_history_unwritable` that a write was not confirmed: that record and every later
one answer `retry`, and this status wins over 409. Resend unconfirmed records unchanged;
a write that did land answers `duplicate`.

Each new arrival, live or imported, keeps its send time (`source_timestamp`, or a live
event's readable `message.sent_at` no later than its receipt) and `message.source_order`
in an immutable `source_order` block, and a room holding imports reads by them, then by
stored position: a row without an order reads before ordered rows of its time. Like
other enrichment, the first stored values stand, so a later record carrying an order
never conflicts with a row stored without one.

History starts nothing, whatever the place state: no task, attention decision, wake,
unread mark, mailbox, outbox or reply. A later live delivery of an imported revision
answers `completed`/`silent` like a heard event; an edit with a new revision is a new
event. Skip provider messages your own journal sent and reported through
`/presence/delivery`, matched by the receipt's exact provider message id, never by text:
the Host does not match history to receipts.

## Notifying the owner when work completes

Long-running or user-visible skills should make completion and failure visible.
For `type: script` skills, `skill_exec` appends `skill_exec_finished` or
`skill_exec_failed` records to `logs/events.jsonl` and publishes them on the
`skill.lifecycle` event topic with `skill`, `script`, `exit_code`, and `error`
fields where relevant. Extension skills may declare:

```yaml
permissions: [subscribe_event]
subscribe_events: [skill.lifecycle]
```

`skill.lifecycle` is not a chat-content topic, so it does not require an owner
permission grant. Skills that perform multi-step external work should still
print a concise success/failure marker or write structured state under
`OUROBOROS_SKILL_STATE_DIR` so the agent can decide whether to fix or report.

## Returning a later answer (`POST /late_result`)

A connector with the existing `presence` grant may opt in on its reviewed message-tool row; an unmodified
built-in without a Place may too, without the grant: `late_result: true` means that tool sends a request expecting
an answer. Other tools get no reference. A supported
host advertises `late_result_version: 1` from `/identity`. After normal tool admission it can supply `ctx.call_ref`
for that call in a proven local Main or Project. Keep it private, never in the peer request, tool output, or UI.
A Place without a local-only route, unknown address, or older host supplies no usable reference: keep the answer
in the skill's letter history, readable by its letter id, without claiming a room woke.

On a later answer, use the current local skill token and `POST /late_result` with exactly `call_ref`, `report_id`
(the letter's message id, 1–256 characters from letters, digits, `_`, `.`, `:`, `@`, `+`, `-`), `label`, and
`text` (up to 8,000 characters). Send no room, authority or task fields. The opted-in tool result carries
`late_answer: null` when no answer arrived by its return, or `late_answer: {report_id,label,text}` for an answer
it already includes. A completed no-answer receipt remains valid under a preview; a present answer requires
the whole saved tool result. `200 {ok: true, report_ref, delivery}` means `tool_result` (matching letter id, label
and literal text in that saved result; no extra room row) or `handed_off` (queued to a live reader or admitted
as a local turn; not model inclusion). An exact repeat rejoins; a conflicting report or
permanent refusal leaves the local letter readable. On `429 retry_after_s`, a lost connection or an unavailable
host, retry only that same report, not the outgoing letter. The named inbound row carries the accepted text,
the non-owner author and letter id, not the call reference. It can reach the still-reading source root or a fresh
local consideration in that room after normal completion. A live reader's ordinary request may proceed without
the letter. Only one candidate on the bound route may carry it; no secret-derived identity is kept. The local turn
keeps the original wallet and deadline, shares finite execution time, and answers only in that local room while
leaving any connector binding there untouched. Unknown authority leaves the room copy, not a new send. An interrupted
consideration has no ordinary Continue; new owner input starts normally.

The old A2A-only `/chat/allocate-internal` plus `/chat/inject` with `wait_for_response` remains supported in 7.x.
Use a connector's `/presence/turn` and correlated `/presence/work` for new A2A receipt integrations. The old A2A
allocator/wait variant is scheduled for removal in 8.0; ordinary owner-bound chat injection is not part of that removal.

## Telling the owner something (`POST /notify`)

A skill that must reach the owner with a finished sentence (a calendar's
"meeting in 15 minutes", an external job that ended) declares `notify_owner`,
waits for the owner's grant and posts it:

```json
{"text": "⏰ 14:45 · Meeting with Ivan (in 15 min)"}
```

The host writes one System row (`system_type: "skill_notice"`) in the owner's
chat: the signature line `Notice · <your skill name>`, stamped by the host, then
your sentence verbatim. Like any System row it stays in history, the Telegram
skill mirrors it (in `telegram_only` mode too, to the pinned Chat ID), a running
client with notifications on rings it under "Messages Ouroboros sends you while it
works, its reminders, and skill notices" (titled `Notice from <skill>`, the
sentence only with message text on), and
Ouroboros reads it on its next turn as a host row of type `skill_notice`,
signature line included, so it knows what you told the owner. No model turn
starts.

`text` is required, plain, at most 400 characters. `200 {ok, ts, chat_id}`: the
row is written. `400`: not one plain sentence. `403`: no live grant (a disabled
skill, a stale review or a revoked grant included); nothing is written. `429`:
the 60-per-minute lane. `503 {status: "not_confirmed"}`: the row is not
confirmed, so check the chat before posting again (a notice is not
server-idempotent); a host without a configured model provider has no chat
writer yet and answers it too. `GET /identity` advertises `notify_version: 1`; on
an older host it is absent, so degrade to your own widget. Timing is yours: post
at the moment you chose (a calendar keeps its own clock).

Prefer `inject_chat` when the event needs Ouroboros to think or act (it starts a
turn); `notify_owner` is for facts the owner should simply see.

## Leaving a note in a Project (`POST /project-notice`)

A skill that files short facts into the owner's Projects (a mailbox's "Delivery
moved to Friday" in the Project it routes mail to) declares `project_notice`,
an ordinary grant like `notify_owner` (auto-grant or **Grant access**; Off and
Repair as any grant) covering every open Project, later ones too. The skill
names the destination, from its own settings:

```json
{"project_id":"mail","delivery_key":"mailbox:42","text":"A parcel is ready for pickup."}
```

These three fields form the request. `text` is one plain line up to 400
characters; `delivery_key` is your stable id of 1–128 ASCII letters, digits or
`_.:-`. An ID naming no open Project (unknown, closed, or Main) returns `403`
and writes nothing. Only `"project_id": null` names Main, under `notify_owner`:
this installation's Main, never `/notify`'s primary chat. `GET /identity`
advertises `project_notice_version: 2`.

A line owed to the room a work ran in may add `expected_incarnation`, that
Project room's identity when the line was decided (`incarnation` of
`extension_late_result.letter_room`). A Project closed and reopened since is
another room: `403`. While the host cannot prove the identity: `503`.

The host writes one System row (`system_type: "project_notice"`) signed
`Notice · <skill>` in that room alone. A Reply names the skill; memory reads
its words as program data. Older kernels see only the receipt line. No mirror,
task or model turn starts on delivery.

The token authenticates the skill on entry. After reading the body and waiting
for the writer, the host rechecks enablement, executable acceptance, content
hash and current grant (`403` on refusal). A started write settles even if
the client leaves. No grant lock: later Off or update does not retract admission.
A Project close before commit refuses the write; a later close leaves it intact.

Only `200 {ok, chat_id, ts, notice_ref}` confirms the row; then drop the queue
entry. After a timeout, disconnect, `429` or `503`, retry the same key and text.
An admitted retry returns the original `notice_ref` and `ts`, even after restart
or an update with its own grant. On `403` stop automatic retries: an earlier
attempt may already have committed. Changed text with the same key in that
Project returns `409`; invalid input returns `400`.

## Iterative skill development

Edit the installed payload (see [paths](#top-level-short-form-authoring-including-light-mode)),
or [stage a replacement](#review-a-local-replacement-before-switching) to keep the
installed version serving. For installed edits, run `skill_preflight(skill="<name>")` then
`skill_review(skill="<name>")`; read a running result by reference when it settles.
A new review after an edit or inconclusive wave may dispatch another paid panel.
Fix critical findings. Fix advisory findings or record why you accept them.
Review the resulting bytes, resolve setup and grants, then enable if needed.

Run the skill, inspect stdout/stderr and `skill_exec_finished` / `skill_exec_failed`,
and iterate. For widget or Settings changes, open a real browser flow after
enablement and inspect the rendered result yourself. Choose states, viewports
and engines by risk. Report degraded/best-effort if necessary evidence is missing.

## PluginAPI reference

The frozen ABI is documented in
[`ouroboros/contracts/plugin_api.py`](../ouroboros/contracts/plugin_api.py).
This section shows the practical shape.

Extensions declare the PluginAPI generation they bind against in the manifest
(PluginAPI 2.9; a payload declaring any 2.x minimum negotiates the host's 2.9, methods included; a tool row
with `touches` needs "2.5", a payload relying on `get_stop_state` "2.6", a connector that stops following work for
finals "2.7" and a model router, `ask_model` or `read_source` "2.8", which an older host refuses before import;
2.9 adds only the `web_search_provider` block, which a payload detects at run time instead of declaring it):

```yaml
plugin_api: "2.8"            # major strict; minor = required minimum
# or, with required capabilities (closed set, validated per execution mode):
# plugin_api:
#   version: "2.8"
#   capabilities: [register_tool, subscribe_event]
```

A payload without the field binds the legacy "1.3" generation by
construction (`get_settings_state`, `refresh_companion_process` and `get_stop_state` refuse it): an already-reviewed payload keeps loading on its existing
hash-bound review PASS, but a NEW review PASS (LLM review, owner attestation,
or an install-basis acceptance) is refused until the field is declared.

`register_realtime_provider(name, *, route, session, catalog)` publishes an in-process
provider as `<skill>:<name>`, with the `realtime_provider` permission. `RealtimeRoute`
names its accounting provider, socket endpoint and model prefix. `ProviderCatalog`
names models, default, voices, vision, honoured settings and credential setting names, plus
one `privacy` sentence naming where the call's audio, any frames and its context go — stated
as what the vendor receives, not as a closed list of the context's contents, since that varies
by call; it stands beside the engine choice, permanently, with no separate confirmation.
`RouteFacts` carries the conversation window, accepted-input evidence, working reserve,
units (`provider` or `estimator`), source and date. Acceptance never raises or invalidates the window.
An unknown window stays unknown. Credentials use ordinary `get_settings` grants.

`register_live_conversation(name, handler, *, configure, call_tools=(), initial_tools=())` registers the
in-process feature, requiring `live_conversation`. `configure()` returns `LiveConfig`;
an empty model selects the catalog default, an unknown model refuses admission.
The optional `initial_tools` names ordinary schemas needed by the feature's frame;
they join discovery and feature tools before the first fit, including Nano. The bundled
Live calls frame loads `send_user_message`, `schedule_subagent` and `get_task_result`
this way, so its first named action needs no schema-enablement reconnect.
`call_offer(config)` in `ouroboros.live_conversation` computes availability from enabled,
loaded provider and its credential grants. Beta defaults off. No connection duration
or per-call dollar limit exists; responses share the ordinary spending limit.

`handler(host)` takes `LiveHost` (`contracts/live_conversation.py`). `prepare_session(options)` returns a silent lease with async `run(consume)`/`close()` and `caught_up` (arrivals delivered on adoption); older hosts return None. Use a wrapper from `opening_attempt()`, when available, as `await attempt(method, *args)` for prepare, refit or resume of the same unsent replacement. Discard it on adoption or returning to service. `ContextUpdate.respond=False` catches up silently (default true). Ahead prep requires `LiveSession.silent_context_updates=True`; `context_updates_carry_model_role=False` earns one refit per renewal for an answer after its seal. `take_mail_answer()` claims durable unanswered mail after cancellation (old hosts: false; returned rows still ask an answer). `take_mail_rows()` takes that read's rows once (fresh fits hold them; resume writes before their pointer; old hosts: none). `tool_requested(call)` records the engine's call before its effect (old hosts: None); `record_fact(text)` saves a call observation, such as a hearing gap (else `observe_context`).
The host owns admission, context, history, tools, mailbox, accounting and Stop. The feature moves media,
captions and languages and asks for renewals. `session(consume, LiveOptions(...))` fits current rows, schemas
and feature then owner instructions at every open. An unserved lease yields to accepted End; bundled
`connect_provider` checks again after adapter settings. Overflow refuses typed. Provider windows use ordinary density
(cold 1.0); split text-input usage calibrates selected text only, never media. Estimator
windows use raw chars/4 (Grok usage omits instructions, teaches no density) and renew before their line, except under
the bundled call a `serves_past_window` session (Grok), whose reserve is live room, not a renewal point.
The sealed wire, including provider language additions, is budgeted before opening. Fresh candidates use the shared source-view remedies, memory floor, seed and exact oldest-whole-row physical cut; a provider must never independently shorten the selected input. Pricing is read-only, includes its passive room fact and publishes its exact reader only for the chosen candidate. Usable response exposure is hashed off the media loop from a snapshot of delivered rows, never queued data.
The final physical guard honours the route reserve. The first full candidate also tries
to leave one eighth for work through the ordinary ladder; missing room starts with a
notice if input plus reserve fits. Reconnects measure remaining room without
charging another start. Opened prefixes become ordinary observed views for
`compact_context`; the driver applies queued authored views through the shared text
application at its quiet boundary and reconnects with the measured result.

The session factory receives immutable `RealtimeInput`, options and a wire recorder.
It declares its native output bound or `None`; the host supplies fresh exact-route
output-limit evidence in `LiveOptions.model_output_bound_tokens`. A provider owns wire
layout and normalization, and must never cut selected input. It reports each response's
start, finish, status and usage axes, including interrupted/tool-only responses.
`connected_seconds` is a cumulative connection watermark, including idle and closing
time. For optional delivery evidence, shared `JsonSession.hold_context` and `hold_tool_call` record rows only after delivery, and `capture_response_context(response_id)` snapshots what that response held before queued updates are released. They also bound answers: an ordinary result or typed room request is answered only by a response begun after its rows are held (after a fresh switch, the pointer asking for its answer) that ends without `continues` and, where captured, held them at its end (without hooks, after the send returns). Older/external providers without these hooks keep exposure unknown; setup or queued results never prove exposure. The host may bind `before_answer_context` (awaited before an answer the adapter itself writes). An adapter that declares `LiveSession.checks_rows_at_write` (default `False`; inheriting `JsonSession` is no declaration) has the host read each marked held-note row again inside every write that carries it, as that write's last await: `JsonSession.write_rows(rows, build, still=..., sent=...)` for a queued update's or an answer's row, recorded only after that row's own last write, and `write_opening_rows(payload, positions)` for an opening write. Call both only where the session has them: an older host has neither and marks no row. Without the declaration the host hands over no held-note source row that states positions unless a provider of the call already holds it or an accepted request carried it; every other row travels.
The factory's `observe("usage", raw)` reports JSON
`{"usage": {...}, "raw_usage": {...}}` for that physical connection; `close()` emits
its final sample before returning. Samples and responses share one watermark. The call's
own thread writes connection samples to the ledger, so the call loop never waits on
them; a connection keeps one valid sample waiting, which takes in its next. A connection's close
waits for its own samples and fails if one could not be written; the money check reads what
is written. The host
settles growth after Stop/budget exhaustion without admitting work or inventing responses;
response IDs dedupe across the call and resumed connections. Reservations
survive reconnects; final call teardown abandons responses without a receipt.
`billable_audio_seconds` remains evidence.
The host uses the retained exact LiteLLM quote. Unpriced
usage remains unknown; settlement never silently fetches a newer tariff. Catalog warmup precedes the audio loop.

Call tools join ordinary schemas; collisions refuse admission. Their async
`handler(host, arguments)` runs on the serialized tool lane with pre/post-effect
checkpoints and ordinary history rows. Effects and call-tool handlers hold no history lock, so a
handler may await `record_fact`. A control ending the batch still leaves each call/result unit whole: finished
effects keep exact results, an interrupted call states an unknown outcome, the rest say they did not start, then
`tool_batch` raises that control. Each handler's start reads the call's own end, so Stop or End taken meanwhile starts
nothing more (End records the same rows, raising nothing). Native outputs answer only the issuing conversation; a fresh
fit holds the unit in setup; if refused, the serving one gets it as one host fact. `tool_batch` returns a list-compatible
`ToolBatch`; forward its `silent` ids in `ToolOutputs.silent`. `observe_context(row)`
records a labelled peer observation without private host access. Final captions are
durable immediately; whole-turn checkpoints are coalesced. The server's host-attributed
`call:<call_id>:open` fact answers the owner's admitted action; the feature sends
`Respond(host.opening)` once per call, across reconnections.

`renewal_due()` uses held input and observed growth against the route reserve/window.
Provider-specific audio-drop policy stays in the provider. `renewal_ready` carries
native input/transcription work and open calls; the feature also waits for playback,
never for a running tool. Optional `input_pending` reports words said or awaiting recognition, apart from open calls:
a forced switch waits for it, and a loss with it set gives a fresh session the hearing-gap fact (absent, VAD events decide).
`input_started` may name a `response_id` already begun for its words when no VAD start preceded them, so that response
answers them. History keeps speaking order: a spoken row follows the owner's words begun before its response and never
waits for words begun after it; owner rows are never held. Words are counted by `input_started`, which may name the
`item_id` their transcript will carry (transcripts of different utterances can land in any order). An optional `audio_ms`
on `input_started`, on `input_done`, or on a final owner caption that arrives before its `input_done` places that
boundary on the audio sent on this connection; without it a meeting caption is named only when every frame its words
could cover agrees. A final owner
caption closes the words of its item; one whose item was never named closes the oldest open words that no item names;
a converted batch that leaves nothing said or awaiting recognition closes them all. A provider that names an item owes
it one final owner caption: when recognition fails, an empty one, which closes the words and writes no row. A native resume needs a handle published after the open calls and last native result; one history outran
while opening continues fresh. OpenAI withholds `response.create` while its own call awaits output: speech on the issuing
connection, or after a further call behind a running effect, is answered once that output is written.
`final_captions()` returns received unfinished words at teardown without new wire work.
After a failed speculative fit, the additive `LiveHost.delivery_fits(rows, schemas)` checks pending delivery against serving room (older hosts default false, declining an unproven fallback). The feature retains its last successfully delivered catalog, initially `selected.tools_json`; a session need not expose a private `tools` member. `LiveHost.fitted_frame_rows()` defaults to an empty tuple and supplies only fitted pixel rows for duplicate suppression when implemented. The call applies the owner-mode image floor only at fresh projection, retaining canonical pixels. Authored receipts price the existing connection without a fresh room fact.
Automatic feature/provider reload refuses with `live_call_active` and retries later.
Owner disable cancels the call; host teardown joins its sockets and started tools. Page contributions use `provides: conversation`,
`runtime: client`, `render.kind: host` under the ordinary `page_module` grant.
Companion framing and call doors: `CLIENT_CONTRACT.md`, “Live Conversation”.

```python
def register(api):
    # Tools — agent-callable, namespaced as ext_<len>_<token>_<name>. Unpinned extension tools
    # appear in Block B `## Connections` with full descriptions (a small window that needs the room for memory
    # shows their names) and are callable from round one via
    # call_tool(name, arguments); enable_tools("<skill name>") returns their full schemas in text
    # without changing the request's tools array (owners may pin a skill via OUROBOROS_STANDING_TOOLS).
    api.register_tool(
        "search",
        handler=do_search,
        description="Web search",
        schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        timeout_sec=60,
    )

    # HTTP routes — mounted at /api/extensions/<skill>/<path>. GET/HEAD under
    # manifest, module/..., ui/<revision>/... and settings_section are
    # host-owned (see "Native modules and declared resources").
    api.register_route("search", handler=http_search, methods=("POST",))

    # WebSocket message handlers (inbound) and broadcasts (outbound).
    api.register_ws_handler("ping", handler=ws_ping)
    api.send_ws_message("event", {"hello": "world"})

    # Widget UI tab on the Widgets page.
    api.register_ui_tab(
        "live",
        title="Search",
        render={
            "kind": "declarative",
            "schema_version": 1,
            "components": [...],
        },
    )

    # A settings section: its own page, opened from the skill's card and listed
    # in Settings as "Skill settings".
    # Settings sections use a narrow declarative subset: form/action for
    # configuration writes and markdown/json for explanatory diagnostics.
    # Rich widget-only components (media, stream, map, kanban, module JS)
    # belong on the Widgets page.
    # Hydration: before rendering a form/action that has fields the host issues
    # GET on the component's own route. Answer 2xx with a JSON object
    # {field_name: current_value} (strings) to pre-fill those fields; omit a
    # field to show its declared default/first option, answer {} when nothing
    # is stored, and never return a secret. 404/405 means the stored values
    # are UNKNOWN: the form shows its defaults locked behind a warning until
    # the owner chooses Edit anyway, after which Save sends every field, so a
    # POST that replaces the whole document can erase what the owner never
    # saw. Implement GET for any form that edits stored settings. Any other
    # failed read locks fields and Save; reopen the form to retry. Password
    # fields are never pre-filled, so treat an empty password on save as
    # "unchanged". Reference: skills/telegram/plugin.py, GET+POST settings/save.
    # Submit always POSTs the field values as JSON to the component's route
    # (a fieldless action is never read first and POSTs {}); Settings ignores
    # `method` and `target`, so a GET-only route answers 405. Beside the button
    # displays `message` or a `{state}` summary as written. The host supplies
    # "Saved." or "Status checked." when neither is present; a status check can
    # echo its exact acknowledgement. Non-2xx, `error` or `ok: false` shows
    # failure. A `json` component shows only its own `value`/`data`.
    # A form with all fields disabled (e.g. Connection) checks again (busy_label),
    # refills values verbatim from POST and announces no save. Disabled textarea
    # values are shown in full and stay outside the translation dictionary.
    api.register_settings_section(
        "config",
        title="Search settings",
        schema={"components": [
            {"type": "form", "route": "config/save", "fields": [...]},
        ]},
    )

    # Cleanup callback when the extension is unloaded / disabled.
    api.on_unload(close_pool)

    # Read-only runtime info.
    info = api.get_runtime_info()
    # {runtime_mode, app_version, data_dir, server_port, skill_dir, state_dir,
    #  execution_mode, capabilities, plugin_api_version}  # execution_mode/capabilities: negotiate OOP availability

    # Read settings keys allow-listed in env_from_settings.
    keys = api.get_settings(["OPENROUTER_API_KEY"])
```

### Signing in to a service

On a core whose Host Service `GET /identity` answers `sign_in_version: 1`, the core holds a skill's sign-ins to the
services it declares: the owner signs in on the skill's card (choosing one of the issuer's clients first: personal and
IT-approved clients sit side by side), and the skill asks the Host Service for its own tokens. The same `/identity` response advertises
`sign_in_handover_version`: absent or `1` means the original handover contract; `2` adds unknown client returns,
per-grant verified identity, exact handover receipts and consent-bound token requests. Use those additions only when that response advertises `2` or later.
Declare each service in a top-level `sign_in` list of the manifest (never inside `contributes`; an older core keeps the key unused):

```yaml
sign_in:
  - id: google                      # [a-z0-9_]{1,40}, unique within the skill
    label: Google                    # shown as "Signed in to Google"
    issuer: https://accounts.google.com   # HTTPS; metadata by RFC 8414, then OpenID discovery
    # endpoints: {authorization: …, token: …, revocation: …, identity: …}   # only without published metadata
    # identity: {subject: sub, label: email}                                 # only these two keys: the identity endpoint's field names
    scopes: [openid, email, "https://www.googleapis.com/auth/calendar.events"]   # required, 1–64
    scope_labels: {"https://www.googleapis.com/auth/calendar.events": "events"}
    # Other spellings the provider may return for one declared scope (never requested, never a broader right):
    scope_spellings: {email: ["https://www.googleapis.com/auth/userinfo.email"]}
    optional_scopes: [{scope: "https://mail.google.com/", label: "Permanent deletion", default: false}]
    authorize_params: {access_type: offline, prompt: consent}   # never response_type, client_id, redirect_uri,
                                                                # state, code_challenge*, scope, login_hint, resource
    accounts: many                  # one | many
    optional: true                  # the skill works without it: no tray while nothing is signed in
    notes: {client: "…", refused: "…", refresh_rejected: "…"}    # your words, shown verbatim (≤ 600 chars each)
```

A declaration carries no credentials (`client_id`/`client_secret` are refused): clients belong to each installation.
`scope_spellings` lists alternate response words for one declared permission. The card shows each literal before
consent; only primary words are requested. This is not permission to widen an earlier grant. `skill_preflight`
reports invalid entries (`sign_in_schema`). Each skill and account has its own grant. A new sign-in and its return need the skill's current bytes admitted as the Host Service admits them (executable review in any mode, enabled); leaving one never does.
In a scheduled watch, return complete JSON. The host treats `complete: false`, true `partial`, `truncated` or `has_more`, or nonempty `omitted`, `next_cursor` or `nextCursor` at the top level as incomplete. Nest application fields with these meanings under a data key instead.

A tool that a watch reads in the mode `windows` says itself when work may start. It answers `{"state": "ready", "observed_at": "…", "valid_until": "…", "windows": [{"key": "…", "due_at": "…", "not_after": "…"}]}`, with ISO 8601 times that carry a time zone. `valid_until` lies at most ten minutes after `observed_at`. The answer must still be valid when it arrives, and it may not be older than the last one accepted. There are at most 128 windows. Each has a key of its own, 32 lowercase hexadecimal digits, which it keeps if its times move, and a `due_at` before its `not_after`. A window is due if `due_at <= observed_at < not_after`, and work starts only while the answer is valid and the window open. One run can cover several windows, and a key that a run has carried starts no work again. `"state": "ended"`, with the same two times, finishes the watch and withdraws a window that has not started; only a new request of the owner reopens it. `"state": "unavailable"` says that the source cannot answer now, and with `"access_lost": true` or `"rebind": true` that the owner must restore the access or set up the watch again.

The Host Service identifies the skill by `x-skill-token`. During a scheduled watch read, keep work in the handler's context (propagate it to any threads); its token works only for `/identity`, `/sign-in/accounts` and `/sign-in/token` and expires when the handler returns:

- `GET /sign-in/accounts` → `{ok, services: [{id, label, accounts: [{key, label, subject, verified, state, reason?,
  scope, client_label, via, consent, legacy_generation?, connection_id?}]}]}`. A store that cannot be read answers `SIGN_IN_UNAVAILABLE` (503), never an empty list; `legacy_generation` comes from the saved grant. A confirmed account's opaque `connection_id` stays through refreshes and its subject's later consent (any client); a sign-in after Disconnect gets another. A missing one proves nothing.
- `POST /sign-in/token` `{service, account?, rejected?, required_scope?, min_valid?, connection_id?, consent?}` (account may be omitted when one is
  signed in; `rejected`: the access token the provider just refused, refreshed once; `min_valid`: 0–300 seconds the
  token must stay valid; `required_scope`: what a call lacked, within your declaration; `connection_id`: the one a write
  expects, any other or none being `409 connection_changed`; `consent`: below) → `200 {ok, access_token,
  token_type, expires_at (epoch seconds), scope, account: {key, label}, connection_id?, consent?}`; `409 {ok: false, code: "SIGN_IN_REQUIRED",
  reason, service, account, note, hint}` (hand `hint` to the mind; `note` is your `refresh_rejected` text when that is
  the reason; reason `provider_refused`: the provider answered the renewal with its own refusal, such as
  `admin_policy_enforced`, named in `error` with your `refused` note; the grant is kept and repeating will not help);
  `503 SIGN_IN_UNAVAILABLE` (the provider did not answer, or answered 429/5xx; the grant is kept); `404 {ok: false, error, reason, hint}`
  with no account to use (`unknown_service`, `unknown_account`, `account_required`, `not_signed_in`, `no_usable_account`; hand `hint` to the mind); `403` the token floor. Cache the token until `expires_at`; never log it.
- `consent` is an opaque account-row reference: a refresh keeps it, a new sign-in or transfer replaces it, and it is never a pass. To bind a new write, take `key`, `connection_id` and `consent` from one current `GET /sign-in/accounts` row, send them as `account`, `connection_id` and `consent` to `/sign-in/token`, and accept the bearer only when the answer repeats that `consent`: a host without the v2 field ignores it and repeats nothing. A replaced consent returns `409 consent_changed` without a token or a provider request. A receipt records what happened to the transfer. It does not authorize an earlier write to continue under a new consent; do not replace that write's expected value.
- `POST /sign-in/handover` `{service, recover?, clients: [{client_id, client_secret?, label_hint, return_hint: "loopback" |
  "exact:<address>" | "unknown"}], grants: [{legacy_key, legacy_generation?, previous_legacy_generation?, label, subject?, client_id,
  connection_id?, require_verified?: boolean, tokens: {refresh_token, access_token?, expires_at?, scope?}}]}` moves saved grants. Use
  `unknown` when the registered return address was not kept: the client can maintain the moved grant, but a new sign-in chooses
  only among clients with a known return address. Omission still means `loopback`. `require_verified: true` files a grant only with a provider-confirmed
  subject and confirmed connection; send the same flag on recovery. A host with only the original handover contract
  rejects `unknown` and ignores `require_verified`. Supply the old token's exact known scope, not today's requested scope. The host cannot import an unknown scope.
  If the skill still holds a working grant that it has not offered, its ordinary renewal may supply the missing scope.

  For a later handover after local consent changes, send its non-secret generation, the last generation the host
  acknowledged (`null` for an untagged predecessor) and that transfer's `connection_id` if you have it. The host
  replaces only a verified handover for the same subject on the recorded, still-current connection. A different
  connection returns `connection_changed`; card consent and withdrawal take precedence.

  A successful grant answer names the legacy key and result; without an exact verified generation, a repeat says
  `already_present` only while the account holds that transfer's own grant under its handover consent, else `kept_newer`.
  For a tagged, confirmed transfer it echoes the generation and recorded `connection_id`. A confirmed account can also
  list its `legacy_generation`; `state` and `via`, if present, describe the account now. Never refresh a grant the host holds.

  A `refused` grant adds `exchange`, which reports what the host knows about the offered refresh token:

  - `none`: the request was refused before exchange, or its own refresh request never left. This includes a failed
    identity check on a fresh bearer. There must be no other attempt, prior transfer of that generation or token,
    or withdrawal of the service, recorded or still finishing; a subject the skill supplies cannot rule one out.
    Only on the skill's own first fresh submission, and after its own withdrawal check, may it keep serving its
    local copy. `none` alone proves neither that the copy works nor that it may be used.
  - `resubmit`: nothing was exchanged, as for `none`, but a withdrawal of the service rules `none` out: only an unreachable
    provider stopped a strict offer that carried no still-fresh bearer, its registration usable. Keep the local copy unused;
    after its own withdrawal check, send the same offer again as an ordinary submission. The host files it only for the
    account the provider names.
  - `saved`: the provider became unreachable, but the matching attempt retains a renewal answer or, for
    `require_verified`, the exact still-fresh bearer of an interrupted offer. That bearer is recorded as the attempt
    of a tagged first transfer cut off before one when a withdrawal rules out `none`, if its expiry is known and its
    registration usable: one sent in the same request is saved even while the provider cannot be reached, a changed
    secret answers `registration_changed`. Send the same body with `recover: true`; recovery only checks its identity.
  - `unknown`: do not repeat the exchange. Use the skill's sign-in card. An explicit rejection of a strict offer's
    refresh is final for that offer (`refresh_rejected`, `exchange: unknown`); the host never refreshes it again.

  `recover: true` imports no client and starts no transfer. The host returns a known outcome for the matching grant
  without contacting the provider for that grant. Other entries in the batch can need the provider. Matching a
  confirmed receipt for recovery or `require_verified` requires the same legacy key, generation and refresh token.
  A strict offer must also match the recorded `client_id` when present. Recovery can file a retained renewal answer
  or check the identity of the exact still-fresh bearer without refreshing it. With nothing to recover it returns
  `handover_not_started` and `unknown`. A different token cannot displace an exchange that left or received an
  answer (`handover_unconfirmed`).

  Only a rate-limit `429` returned before reading the body carries `handover_started: false`. That fact is about
  this request only. A submission whose answers need storage that cannot be read or written, or a lock it cannot
  obtain, returns `503 SIGN_IN_UNAVAILABLE` (`sign_in_storage_unavailable`, `sign_in_busy`) and no receipts.
- With v2, `POST /sign-in/handover {service, receipt: {legacy_key, legacy_generation}}` reads one strict offer's
  outcome without contacting the provider. Keep a nonempty, immutable generation for each local offer. Send no
  clients, grants or tokens. `200 {ok: true, receipt}` means the read succeeded. To confirm a transfer, match the
  key and generation and check `receipt.result`; `ok` or a listed account alone does not confirm it.

  `imported` identifies the grant that transfer installed and includes its original `consent` and `connection_id`,
  including on exact recovery. `kept_newer` identifies a retained connection and supplies no `consent`. Older
  confirmed records may say `already_present` without either classifying the original result or naming its consent.
  None of these answers grants a later command access.

  A saved pre-exchange refusal for this generation repeats its original `reason` with `result: refused` and
  `exchange: none` only while there is no newer attempt, transfer, withdrawn earlier target or potentially related
  withdrawal; a recorded `resubmit` repeats without that last condition. Otherwise infer neither. A missing or unconfirmed outcome returns `handover_unconfirmed` with
  `exchange: unknown`. A recorded strict refresh rejection returns `refresh_rejected` with `unknown`; an incompatible
  provider declaration returns `provider_approval_required` with `unknown`. `saved` occurs on submission or
  recovery, never on this receipt read. If storage cannot be read or its lock cannot be obtained (`sign_in_busy`),
  the read returns `503 SIGN_IN_UNAVAILABLE`, not a receipt. Retry the read, not the exchange.
- Disconnect ends access locally. Revoke ends local access only after the provider confirms revocation for every
  token. Once withdrawal proceeds, the host stops serving the old grant, records the withdrawal for the skill,
  then removes the account file. Interrupted cleanup cannot make the old consent usable. A later explicit
  sign-in finishes recording any outstanding withdrawal before it creates a new connection.

  Each withdrawal adds one non-secret row to `sign_in_withdrawn.json` in the skill's state folder:
  `{v: 1, accounts: [{service, account, subject?, legacy_key?, legacy_generation?, connection_id?, via, at}]}`.
  The host does not replace an unreadable withdrawal record. Before serving a local grant on any core, check
  this file; an unreadable file is unknown, never empty. A rolled-back skill that does not check withdrawals
  cannot rely on this protection.

### Provider sign-in return

Redirect to `<public base>/onboarding/static/provider-return.html`. This builtin page survives custom/disabled main UI
and retains network login. Check it exists before consent. Remote Web clients need their registered reachable base;
loopback requires a browser on that host.
An opaque widget's `location.origin` is `null`: use the host-bridged begin request's Origin or a configured public base
(prefix included), not the frame's URL. Telegram launches need the ordinary authorized web/desktop handoff.

Encode OAuth `state` as base64url UTF-8 JSON `{v:1,skill:<canonical name>,nonce:<random>}` and retain it with PKCE
in your state directory. Register POST `oauth/complete`; the page forwards `{state,code}` or
`{state,error,error_description}` to that same-origin skill route, retaining its deployment prefix, plus `iss` when the
provider sent one. The skill validates its issued state, compares a present `iss` with the issuer it asked (RFC 9207;
a provider that advertises `authorization_response_iss_parameter_supported` must send it), handles denial, exchanges
credentials and stores tokens. The page neither validates grants nor owns tokens. A state `{v:1,mcp:<server>,nonce}` is
the core's own remote MCP sign-in (`ouroboros/mcp_oauth.py`), posted to `/api/mcp/sign-in`; `{v:1,sign_in:<skill>,
svc:<service>,nonce}` is a declared service's sign-in, posted to `/api/sign-in`. A skill's own `oauth/complete` flow
remains the path on cores without `sign_in_version`.
Reply `{ok:true,email}` (or a human-readable `label`) only on confirmed connection; failures use `{ok:false,code,error}`.
The page shows unconfirmed outcomes without automatic replay and clears its query from history when supported; after a declared service's `answer_saved` (the provider's answer is kept, only the account read waits) or a remote MCP server's `not_sent` (stopped here before anything changed at the provider) it offers Finish sign-in, which sends the same return again from the page's memory on the owner's press.
Use separate local disconnect and provider-wide revoke semantics; shared client configuration does not imply independent grants.

### Reading memory

With `plugin_api: "2.1"`, `api.read_memory(operation, parameters)` is the supported memory read
(contract `ouroboros.memory/1`, shapes in `ouroboros/memory_reader.py`) in both execution modes, except inside a
model router's call (below).
It answers with the installation's whole memory under host authority, never the calling task's
view: a tool or route that passes answers on hands that memory to its caller. No memory source is
written or activated (the chronicle's derived index may catch up); a refusal raises
`MemoryReadError` with a `code`. It is synchronous I/O: call it from a sync handler or through
`asyncio.to_thread`, never inside an `async` route or WebSocket handler, which runs on the server loop. `catalog`
pages an `area` (pass `next` as `cursor` until `complete`; a filtered page may be short) and
`document` reads an address by code-point range; a `next` bound to a revision or fingerprint (a
note, file, the story, a note's links, nested changes) is refused once its source changed, never
mixed. `changes` advances only through returned chronicle records. Long strings, lists and
objects are `ref`s whose `address` and `field` read the stored value whole; a long composed string
(a title, a label) is a preview whose `derived_from` names its source. Search and inbound
links are the skill's work over these reads, stating the coverage read.

### Stop inside a multi-step tool call

A Stop reaches a running call only when the call asks. `api.get_stop_state()` answers for the tool call (with 2.8 also
the model router call) running in this context, in both execution modes, with no permission or grant; the host names the
call and its task. Ask it last before
each new independent action of the call, after that action's preparation, the first one included: the next request of
a message sent in parts, the next key chord. The answer is `{"status", "reason", "note"}`; only `continue` lets the
action start (`reason` `no_task`: a call made for no task, which no Stop governs). `stop` names why it must not
(`cancelled`, `task_cancelled`, `operation_already_returned`, `stop_unreadable`, each defined on the `PluginAPI`
protocol), and `unbound` (no call of this skill is bound where it asks) permits nothing either. In process a call is
bound to its context (its thread, its async task and contexts copied from them): a thread you start without that
context, a route, a WebSocket handler or a companion reads `unbound`. Out of process a tool call's child binds that
one call for all its threads until it returns.

If not `continue`, start nothing more; return receipts (`observed_effect` only for actions that ran).
Never retry or resume the rest. The first `stop` holds for the call. Host facts are `meta.control_reason` and
`meta.refused_step`: only a non-error completion becomes `blocked` / `OWNER_OPERATION_REFUSED`. Errors and timeouts
keep their status/code; `{"ok": false}` is an error even with `reason: stopped`. Result review
reads your report unchanged; the host attests only its refusal. Return rather than raise: exceptions return no report
of effects; only your state retains them. This reads immediate task Stop, not Wrap up, Pause, a deadline or the End of a live conversation.
Stop after the read cannot reach an action already starting. Never split one action (key press/release, drag).
The host checks between whole calls for extensions that never ask. Bundled `unix_computer_use` also checks before `key` can raise the target and before each chord.

### Model routers, `ask_model` and `read_source`

With `plugin_api: "2.8"` an extension can route new work and ask a configured model from its own code in either
execution mode. The host keeps the key and enforces budget, recipient, Stop and deadline. Routing and tool bindings
follow the confirmed publication's accepted bytes and installation. Replacement code needs fresh confirmation in
Settings › Models; a matching skill or router name does not carry the grant.

`api.register_model_router(name, handler, *, title, description="", timeout_sec=30)` (permission `model_router`)
publishes `<skill>:<name>` in Settings › Models. When the active rules name it, the synchronous `handler(request)`
runs at most once per work, before the lead is bound. Its `timeout_sec` (1–300 s) includes child startup and is
bounded by the time left for the work. See [`ouroboros.model_route/1`](../ouroboros/contracts/model_routing.py)
for request, answer and source fields. Return an available offered option with its reason or `None` to abstain;
the host tries the configured default on abstention and owns fallback after refusal.

Read only what bears on the choice. Conversation paging follows the source room; an addressed correction in the
current Project can link its Reply there without adding that room's history. Later verified files, including a
file-only correction, have their own refs; the opening attachment list stays intact. Use the contract's order and
slot facts for later acts, keeping unordered acts uncertain. For example, when “use the revised brief” follows an
accepted card answer, read the decision's terms and answer, then the file addressed with the correction. If the
relative order or the decisive source is unavailable and would change the choice, abstain.

Inside the router's call, and inside a tool call made for a task:

- `api.ask_model(messages, *, max_tokens=None, timeout_sec=None)` (permission `ask_model`) asks the model the owner
  bound: the routing rules' evaluator in a router, the skill's own tool model in a tool. `messages` are
  `{"role": "system" | "user" | "assistant", "content": str}`, without tools. It returns `{"text", "model",
  "truncated", "usage"}` (`usage`: `input_tokens`, `output_tokens`, `cost_usd`, each `None` when unknown), paid from
  the calling work's budget.
- `api.read_source(ref, *, start=0, limit=None)` (permission `read_sources`) reads `"work"` or a granted ref from
  this invocation. Join `text` slices via `next` before parsing JSON. Read a message's verified Reply ref separately;
  its kind distinguishes published terms from a recorded answer. MultiBrain letter parts give no ref (`reply` gap).
  Non-text files report `text_unavailable`. See the source contract above for page fields and links.

Both calls are synchronous; call them off the event loop in process. Bindings end when the handler returns, including
in a child before async cleanup, and expired calls cannot answer. Registration, routes, WebSocket handlers,
companions, unload callbacks and threads without the call's context have no binding. Child host calls use stdout;
the extension's prints go to stderr. Refusals are `HostCallError` (`HOST_CALL_CODES` in the linked contract).

The host rechecks the publication, Stop and the grant at the read/send boundaries, including after a model slot
wait. It withholds a page whose grant changed while it read, or a router answer after consent was withdrawn. Once
a tool receives a page, later sends in that invocation use the same route, recipient and read grant. A different
binding requires a fresh invocation and fresh reads under that binding. Without `read_sources`, routing gets no
related sources or refs; `read_memory` remains unavailable inside the router.

### Reporting a permission the skill lacks

A failing result (`{"ok": false, ...}`) may name why with a string `reason` (a snake_case code) and an optional
`refusal` object: `capability_unavailable` (bool), `permission` (an id such as `accessibility`), `repair` (`owner`,
`retry` or `self`) and `where` (a short hint). The host copies the valid fields into `meta.extension_reason`, ignores any
other type and keeps the code `TOOL_REPORTED_FAILURE`. With `capability_unavailable` true and a `permission`, the
skill's health record, once it exists, keeps that permission open and dated, and every work that reaches extensions
is told. Only a success that lists it in
`permissions_available` (`{"ok": true, "permissions_available": ["accessibility"], ...}`) closes it: a skill that
reports refusals but never what is available keeps the line open.

### Attaching an image to a result

A successful extension tool (`ext_…`) result whose JSON carries `"auto_attach_image": "<local path>"`, and that
does not report its own failure (`TOOL_REPORTED_FAILURE`), attaches that image in the same round, sparing a
`view_image` call (the bundled `unix_computer_use` screenshot uses it). MCP result text never attaches this way.
The file passes `view_image`'s own checks: a root `view_image` may read (relative means the task's workspace),
an image by its bytes, at most 20 MiB. Failure never fails the call; the path stays in the result. Routes that
cannot see images get a caption or placeholder. Optional `auto_attach_source` names the capture target, so a
newer image of it replaces older pixels in what is sent.

### Async tool handlers

Tool handlers may be plain functions or `async def`. A handler answers with text, or with data the host writes as
JSON: a returned `{"ok": False, …}` is the same failure as its JSON text. A coroutine runs on a helper thread's own loop or in the
per-call child's loop. Returning or raising closes the handler's Stop reader before loop cleanup. Its report is
distinct from runner shutdown. If a child exits or times out before handing over its result, neither its report nor its refusal is confirmed.
Do not rely on loop-local state captured at registration. Supervised tasks and async event subscribers share
the host extension loop; do not share its loop-local objects with routes or WebSocket handlers. Blocking I/O
on that loop delays other extensions.

```python
async def do_search(ctx, query: str = ""):
    async with httpx.AsyncClient() as client:
        resp = await client.get(...)
    return resp.text

api.register_tool("search", handler=do_search, description=..., schema=...)
```

### `kind: "module"` widgets

For surfaces the declarative components cannot express, ship a `widget.js`
mounted inside a sandboxed `<iframe srcdoc>`:

```yaml
ui_tab:
  tab_id: editor
  title: Editor
  render:
    kind: module
    entry: widget.js
    start: manual                   # auto | manual | retain — see "Launch policy" below
    appearance: host                # host | independent | fixed (author intent)
```

The manifest declaration is checked during preflight and review; it does not
create a live tab. With `permissions: [widget]` in your extension manifest,
register the same surface in `plugin.py`:

```python
def register(api):
    api.register_ui_tab("editor", "Editor", render={
        "kind": "module", "entry": "widget.js", "start": "manual",
        "appearance": "host",
    })
```

`register_ui_tab` creates the tab on the Widgets page after the extension loads.
Keep `widget.js` beside `plugin.py`; it renders into the provided `#root` element.

The host fetches a classic entry (the default) through
`GET /api/extensions/<skill>/module/<entry>` and inlines it; an
`entry_type: "module"` entry instead loads natively from this mount's file lease
("Native modules and declared resources" below). Either way it runs in an
opaque-origin iframe (`sandbox="allow-scripts allow-pointer-lock
allow-downloads"`, never `allow-same-origin`; see "What the frame may do"
below) with the host bridge (`window.OuroborosWidget`, below), which forwards
only `/api/extensions/<skill>/...` requests, GET/HEAD reads of an ESM mount's
own declared files and the skill's own WebSocket events. The
`widget_module_safety` review item still checks the
source; do not rely on the sandbox alone. A replacement interface keeps the
same promises through the host-side protocol in
[`WIDGET_HOST_PROTOCOL.md`](WIDGET_HOST_PROTOCOL.md).

Framed render declarations may add a bounded `height` (320–8,192 pixels).
When a module omits `height`, the host starts at 320px and, once your entry has
run (an `entry_type: "module"` entry's top-level `await` included) or its page
has loaded, measures `#root` through a resize message on the bridge's channel;
on the Widgets board the frame is then exactly as tall as the content, however
short, and measured again whenever anything in the document changes, and when the pointer or the focus moves
(a menu that `:hover` shows counts).
The host integer-deduplicates and clamps that value to 8,192px by default; an
optional module-only `max_height` lowers the ceiling. A fixed `height` disables
auto-growth. Legacy route iframes accept explicit `height` only because the
host cannot inspect their opaque document. The owner may give any card a
height of their own, taller or shorter than its content: the frame is then
exactly that tall and your document scrolls inside it when it needs to (the host
releases its vertical overflow there), so keep useful controls reachable in a
shorter or taller viewport. The parent owns iframe removal; on
disposal the bootstrap rejects pending fetch promises and errors open body
streams. Module code must not invent a second resize, vertical-scrolling, or
teardown protocol: `window.__ouroWidgetOnDispose(fn)` is the only hook into the
host's dispose handshake ("Launch policy" below).
These geometry keys are valid only for `iframe` and `module` renders; declarative
ones are content-driven and reject them.

Any render kind may add `span`: `1` (the default) or `2`, the card's default
column span on the Widgets masonry (`grid_span` is read as an alias; a larger
number counts as `2`, anything else as `1`). The board fits it to the columns
it has (a narrow list is one column), and the owner's width and height from
the card menu or the card's edges win for that card until the owner resets
them (the board: `docs/DESIGN.md` "Widgets board"). Design for a narrow card:
a one-column card can be 240–360px wide, a phone card about 360px, so let text
wrap and avoid fixed widths and side-by-side layouts that cannot fold. A body
may be 100vh or 100% tall: the frame counts what it holds, where drawn, and
keeps its loading height until something is drawn. A box taller than the
viewport (110vh), or one its size or at its bottom with margins or padding
outside it, asks for more than any height the frame can give: the frame stops
growing a step or two later and your document scrolls to that control there. A
box sized as a share of the viewport (60vh, `max-height: 70vh`) shrinks with the
frame until its content stops it. A layout that should fill an area, or a share
of one, can declare `height`.

In auto-height module CSS, give padding and box geometry one owner, `body` or
`#root`, and choose `border-box` deliberately. Nested percentage
`min-height`/padding owners, especially with `overflow-x: hidden`, can compute
`overflow-y: auto` and feed scrollbar width back into wrapping; such CSS stays
supported. The host bootstrap suppresses only document-viewport `overflow-y`,
until the ceiling; horizontal overflow stays the author's. It re-measures after
a `ResizeObserver` notice, never inside its delivery, where a layout write can
leave a change undelivered and the loop error would reach the fault channel as
a widget script error (WebKit: `Script error.`), as an author observer that
writes layout in its own callback can.

#### The in-frame bridge (`window.OuroborosWidget`)

The frame has no scriptable network of its own: `connect-src` stays closed, so
`XMLHttpRequest`, `WebSocket`, `EventSource` and beacons are refused by the
document policy, and every request goes through the parent over one message
grammar on a channel bound to your frame's own document (a classic widget's passive image, media and font loads through
its route lease, and an ESM widget's native imports, stylesheets and passive
loads of its own declared files, are the exceptions — "What the frame may do"
below). The bridge exposes:

- **`OuroborosWidget.fetch(url, init)`** (also installed as the frame's
  `fetch`). `url` must resolve under `/api/extensions/<skill>/...` or, in an ESM
  widget, name one of its declared files for GET/HEAD (a relative `url` resolves
  against the document base, the mount's file lease). Anything else — another
  skill's prefix, a host API, another mount's files, an off-origin URL — rejects
  with `module widget fetch outside extension route prefix`. A route request
  carries the owner's session, a declared-file read none (`credentials: "omit"`).
  A redirect is never followed, it rejects: the prefix is checked once, and the
  next hop could take your request and the session anywhere. The answer streams
  back as a real `Response`: `status`, `statusText`, **every** response header
  and a body that is binary by default, each chunk read only when your consumer
  asks for it, so `.text()`, `.json()`, `.arrayBuffer()`, `.blob()` and
  `body.getReader()` all work. Server-sent events are a streaming `GET` with
  `Accept: text/event-stream` read through `body.getReader()` (there is no
  `EventSource` polyfill); NDJSON works the same way. `HEAD` and 204/205/304
  answers carry a `null` body. `init.method`, `init.headers` and `init.body`
  (string, `ArrayBuffer`, typed array or `Blob`) pass through. There is **no
  default timeout**: a request or stream lives until it ends, the frame is
  disposed or you abort it (`init.signal`, or cancelling the body stream). The
  optional `init.timeoutMs` aborts it for you (the read fails with
  `widget request timed out`).
- **`OuroborosWidget.resourceUrl(url)`** (classic widgets) returns the URL your
  frame's own elements load a route through: this mount's route lease,
  `OuroborosWidget.resourceBase` (`<origin>/api/widget-resources/<lease>/`).
  A relative path (`'media/clip.webm'`) and a URL under your own
  `/api/extensions/<skill>/` prefix both map onto it; any other URL comes back
  unchanged, for the frame policy to refuse. `OuroborosWidget.fetch` and
  `download` accept these URLs too and send them as the matching own route.
- **`OuroborosWidget.onEvent(callback)`** returns an unsubscribe function. The
  callback receives `{type, data}` for every event this skill emits with
  `api.send_ws_message(type, data)` — `type` is the short name you passed; the
  host strips its own namespace prefix. The first listener subscribes the frame,
  the last unsubscribe stops delivery, and other skills' events never reach it.
- **`OuroborosWidget.input`** is the object a card in a message opens
  ("Your widget inside Ouroboros's messages" below).
- **`OuroborosWidget.onTheme(callback)`** gives the callback the host's resolved
  palette, `light` or `dark`, first and at every change, and returns an
  unsubscribe function. The first value is normally the one embedded in the
  frame's document, which the host then confirms; a listener added after the
  last one left waits for that confirmation. Apply it yourself, commonly with
  `document.documentElement.dataset.theme = theme`: the host never injects CSS,
  changes the child DOM or forces a remount. A module may declare
  `render.appearance: host | independent | fixed` to tell reviewers its intent:
  `host` follows this palette, `independent` leaves the palette to the author
  and `fixed` names an intentionally stable visual world. The declaration gates
  nothing and does not prove that the source repaints; outside a `kind: module`
  render it is a registration error.
  The frame inherits the page's colour scheme; a document whose own scheme
  differs gets the browser's opaque canvas of that scheme (white around narrow
  content on the dark theme, which keeps an unstyled page readable). A module that
  paints its own dark palette on a transparent page declares `color-scheme: dark`
  on its root while it is dark; the host changes neither.
- **`OuroborosWidget.download(name, source)`** saves an existing `Blob`, a
  `data:` URL, a URL under this skill's extension route prefix or an ESM
  widget's declared file, and resolves to the host's delivery result or rejects
  with a visible error. In a module widget an ordinary `<a download>` to one of
  these or to a Blob URL the frame made does the same. The desktop app saves with
  its native Downloads owner; in a browser success means the download was
  started, not that disk writing was confirmed. A declared file is saved as its
  captured bytes (the 32 MiB set bounds it); pass large backend files as route
  URLs so the host does not turn an HTTP stream into a Blob.

Out-of-process routes execute standard Starlette responses in the child and
stream their ordered headers and body to the host, including `FileResponse`
HEAD/Range behavior and background actions. There is no total or pre-header
request timer: finish, abort, disconnect or unloading that skill instance ends
its response. Slow consumption is backpressure, not a timeout. A body failure
breaks the stream; cleanup failure after the complete body is logged separately.
The incoming request body and one-shot tool/catalog/WS results each have a
512 KiB cap. A tool child's Stop record has a separate byte allowance. When
the result exceeds its cap, the host receives the size error and any recorded
refusal. One-shot timeouts still apply.

The out-of-process / companion WS push (`POST /ui/ws-message`) admits
a 60-message burst per skill and then one message per second (the excess gets a
429 with `retry_after_sec`, and the host logs each refused burst once with its
dropped count), so throttle sustained progress streams or fall back to
poll-based status.

#### What the frame may do

Both framed mounts — the module `srcdoc` frame and a `kind: iframe` route frame
— carry one capability set, decided for all installs: `sandbox="allow-scripts
allow-pointer-lock allow-downloads"`, `allow="autoplay; fullscreen;
clipboard-write"` and `allowfullscreen`. Never `allow-same-origin` (the frame
stays an opaque origin: no SPA cookies, storage or DOM), never top navigation,
popups, forms (`form-action` does not fall back to `default-src`, so a form
submit would be an exfiltration channel), modals or clipboard read.

The classic module frame's document policy, built by the host from the page origin
(an opaque frame's `'self'` matches nothing, so sources are absolute):

```
default-src 'none';
script-src 'unsafe-inline' 'wasm-unsafe-eval' blob: <origin>/api/extensions/<skill>/module/;
worker-src blob:;
style-src 'unsafe-inline';
img-src data: blob: <origin>/api/widget-resources/<lease>/;
media-src data: blob: <origin>/api/widget-resources/<lease>/;
font-src data: blob: <origin>/api/widget-resources/<lease>/
```

ESM opt-in replaces script/resource prefixes with the mount's finite asset URL,
also admits stylesheets there and sets that document base. `connect-src` stays
closed. The classic capabilities below are verified on Chromium and WebKit through
`tests/test_widgets_ui_browser_capabilities.py`:

- **Classic sibling scripts** use `module/<relative path>` under your own
  extension prefix, via `<script src>` or `import()`; network authentication
  still applies. For leased files, see "Native modules and declared resources".
- **WebAssembly**: `'wasm-unsafe-eval'` admits `WebAssembly.instantiate` and
  `instantiateStreaming` on bytes your own route serves — the recipe below.
- **Workers** from `blob:` URLs (`new Worker(URL.createObjectURL(new Blob([src])))`);
  `importScripts` inside one may load from your module prefix.
- **Images, audio, video and fonts** from your own routes through the mount's
  route lease (`OuroborosWidget.resourceUrl`), and from `data:` / `blob:` URLs —
  "Assets" below, including the CORS rule for fonts.
- **Clipboard write** (`navigator.clipboard.writeText`) from a user click; the
  clipboard is never readable from the frame.
- **Downloads**: `OuroborosWidget.download` and `<a download>` (above). A
  `kind: iframe` route page has the first once it loads the bridge; its own
  `<a download>` clicks are left to the embedding engine.
- **Links to other sites**: in a module widget an ordinary `<a href>` to an
  `http:`, `https:` or `mailto:` address and `window.open(url)` open it outside
  the app; `OuroborosWidget.openExternal(url)` does the same, also in a route
  page that has loaded the bridge. They work only during a person's click or key
  press, so call them before any `await`. If your own click handler on a link
  opens it, or uses the click for something else, let it call
  `event.preventDefault()`; otherwise the host opens the link as well.
- **Pointer lock** (`allow-pointer-lock`) and **fullscreen**
  (`allowfullscreen` + `allow="fullscreen"`) for games and emulators. Both need
  a user gesture and a focused window; feature-detect with
  `document.fullscreenEnabled`, which is `true` in Chromium-based engines
  (browsers; the Windows shell's WebView2) but `false` in WebKit (the macOS
  desktop shell): WebKit fails the Fullscreen permission-policy check for an
  opaque-origin frame.
- **Autoplay** is allowed by the frame's policy; the browser's own autoplay
  rules (a user gesture for audible playback) still apply.

A `kind: iframe` route frame is your own page under the same sandbox and
permissions set, with no host CSP and no bridge unless it loads one, loaded from the mount's route
lease (`/api/widget-resources/<lease>/<route>`): your page keeps its own HTTP
`Content-Security-Policy`, and its own URL is its base, so **relative** URLs
(images, styles, scripts, `<audio>`/`<video>`, fonts, a relative HLS playlist
and its segments, and GET reads) reach your routes through the lease without
the SPA's cookies or DOM. The core refuses the frame's requests to the raw
`/api/extensions/...` prefix (its origin is opaque, another site's page to the
core), and the lease reads only GET/HEAD. For everything else, load the host
bridge, admitted by your own policy (a nonce, or `'self'`):

```html
<script nonce="…" src="/api/widget-bridge.js"></script>
```

It gives the page `OuroborosWidget.fetch` (any method, headers and body, to
your own routes, with the owner's session, streamed back), `onEvent`, `onTheme`,
`download`, `openExternal`, `resourceUrl`, `input` and `ready` (resolves once
the host accepted the page). A relative `url` resolves against your page. It changes
nothing else: your page's own `fetch`, links, popups and error handling stay
yours, and media stay native under the lease. The host hears the page only on a
channel its own document opened, proven by the lease in its URL: a page your
frame navigates or redirects to, on another site, gets neither the channel nor
the lease. Your next own page (a link within your routes) joins again. Because
its origin is opaque, the page's own `fetch` calls are cross-origin: a route it
reads that way must answer with `Access-Control-Allow-Origin: *` (or be
requested with `mode: "no-cors"` for a fire-and-forget opaque response).

What the module frame does not give you, by design: a scriptable network (use
`OuroborosWidget.fetch`), `eval`/`new Function` (there is no
`'unsafe-eval'`; WebAssembly is the sanctioned compiled-code path), and any
load from another skill's prefix or a foreign origin (the document policy
refuses it and dispatches a `securitypolicyviolation` event you can observe).

#### Launch policy (`render.start`)

A widget card declares how it starts with `render.start`. `WIDGET_START_MODES` in
`ouroboros/extension_ui_validation.py` owns the allowed values, and the validator
there writes the default into the stored declaration (a tab without a render has
nothing to launch):

| `start` | Behaviour | Default for |
|---|---|---|
| `auto` | Starts when the Widgets page is shown; leaving the page stops it. For cheap instruments (a quota gauge, a status board). | `declarative` — the only value it accepts: the host draws it, there is nothing to start |
| `manual` | The card shows the title, icon, and a Start button; the program runs only after the owner presses Start. Leaving the page is an ordered Stop (the handshake below). | `module`, `iframe` |
| `retain` | "Keep running": starts on the first Widgets visit like `auto` and keeps running while the owner is on other pages; the card's status reads "Keeps running". It stops on the owner's Stop, on skill disable / unload / delete (also while Widgets is hidden), when the window reloads, and when Ouroboros closes. A server reconnect with the same served code keeps the frame when the skill is live again with the same revision; a changed revision stops it in order and starts it again. An `entry_type: "module"` widget also restarts on a new publication of the same bytes, because its file lease ends with the old one. | — |

Rules every module author follows:

- **`icon` is one glyph** — an emoji or a symbol character — shown beside the
  title on a stopped card's facade. An identifier-like name (`cloud`,
  `gamepad`, the `extension` default) is not a glyph: the host shows its own
  widgets glyph instead.
- **Declare `start` explicitly for a heavy program.** A game, emulator, or
  simulation that should not run all the time is `manual`; only a program that
  genuinely must keep running while the owner is elsewhere — and that stays
  cheap while hidden — is `retain`. Omitting the key gives a framed widget
  `manual`: a stopped facade with a Start button until you republish it with
  `start: "auto"` or the owner selects Auto in the card's menu.
- **The owner always wins, and Stop always wins.** The owner can change any
  card's mode from the card; that choice is stored in
  `ui_preferences.widget_start_mode` (`"<skill>:<tab_id>"` → mode) and
  overrides your declaration. Stop is always available and wins over every
  mode, on that device across reloads until Start or a change to Auto / Keep
  running; do not build your own keep-alive or restart logic against it.
- **A start the page did not outlive is not repeated by itself.** On WebKit
  (the macOS app, iPhone, Telegram on iOS), Android WebView and Firefox your
  frame shares the page's thread: a top-level loop or a synchronous blow-up
  freezes the whole page. The host records each frame's start before it runs
  and clears it a second after the frame loaded; a card whose last start with
  this revision the page did not outlive rests as its facade with Start and one
  line, and your next revision starts as usual. Keep heavy computation in a
  `blob:` Worker (the module CSP allows `worker-src blob:`), never in a long
  synchronous loop.
- **The view is disposable — durable state lives in the skill.** Treat the
  frame like an editor tab (VS Code's `getState`/`setState` model): autosave
  through your own `/api/extensions/<skill>/...` routes while running, and
  register `window.__ouroWidgetOnDispose(fn)` — the hook may be async — to
  flush what is left. Register with the function; never assign over it. On a
  stop your hooks may finish bridged requests within one second, and only then is
  the frame removed. `localStorage`
  and cookies throw in the opaque origin; never keep state only in the frame.
- **`retain` is not a daemon.** A frame cannot outlive the page that hosts it:
  a reload or closing Ouroboros ends every widget, and a second window or device
  runs a second instance. A program that must be a singleton, be supervised, or
  be independent of any window is a `companion_process`, not a widget.
- **Hidden pages are throttled by the browser, not by the host.** While the
  page or the widgets view is hidden, Chromium-based browsers and the Windows
  shell (WebView2) pause a kept frame's animation frames, and the macOS shell
  (WKWebView) may slow or stop them; timers, audio, and bridged requests
  continue at the rate the browser allows. No tick rate is promised. Keep work
  that must progress off `requestAnimationFrame`.
- **A visible placement starts the card.** Installation and enabling do not execute
  browser code themselves. Showing Widgets, showing Costs for a card placed there,
  or adding a card to either page while it is open can start it under its launch policy.

The handshake runs on Stop, on leaving the page and when your skill's revision
changes while the card runs (the old frame flushes first, then the new one
mounts). A route page gets it once it loads `/api/widget-bridge.js`; without the
bridge it is removed at once. When the owner disables your skill, the hook still runs, but the server
has already unregistered its routes, so a request to one of them may answer 409:
only what was saved while running is safe.

#### WebAssembly (`.wasm`) in the payload

A skill may ship WebAssembly modules as ordinary payload files. Review admits
them **descriptor-admitted, content-hash-bound**: the review pack carries a
`{path,size,mime_from_name,sha256}` descriptor for each `.wasm` file — the
review pack never inlines the WebAssembly bytes (an agentic reviewer may still
open a reachable binary by path) — and the payload content hash
covers every byte, so changing one byte of a module stales the stored review
exactly like editing `widget.js`. The admission exists because WebAssembly
executes only inside the browser's sandboxed widget frame, never natively in
the host process; outside Cyber Pro native loader magics (ELF, PE, Mach-O, `.pyc`)
remain hard review blockers. Reviewers judge the JavaScript that instantiates the module
and the module's provenance instead of its bytes.

Ship and load it through your own route: register a route that returns the
module bytes with a Starlette `Response` or `FileResponse`; an isolated child
streams it too. Then in the widget:

```js
const bytes = await (await OuroborosWidget.fetch('/api/extensions/<skill>/core.wasm')).arrayBuffer();
const { instance } = await WebAssembly.instantiate(bytes, imports);
```

`WebAssembly.instantiateStreaming(OuroborosWidget.fetch(url))` works too
(the bridge hands back a real `Response`; serve the module as
`application/wasm`). The module endpoint (`GET /api/extensions/<skill>/module/...`)
stays JavaScript-only; classic widgets serve binaries through their own routes; opted-in module widgets
may instead declare them in `assets` (below). The frame CSP admits this with `'wasm-unsafe-eval'` — there is no plain
`'unsafe-eval'`, so WebAssembly is the one compiled-code path.

#### Assets: fonts, audio, video, images

For classic widgets, assets travel the same way as WebAssembly: your own routes serve them, the
widget references them by `/api/extensions/<skill>/...` URL, and review
sees each non-text asset as a content-hash-bound descriptor. Installs from sources and ClawHub archives
admit inert assets such as `.png .jpg .jpeg .gif .webp .svg`, `.mp3 .ogg .wav`,
`.mp4 .webm`, `.woff .woff2 .ttf .otf` and `.wasm`, and refuse loadable binaries
outside Cyber Pro; a credential-like name such as `.env` refuses nothing. Both are capped at 8 MiB per
file, 50 MiB in total and 200 files (`ouroboros/marketplace/fetcher.py`). A large runtime image
— a v86 disk image of several megabytes and up — does not fit a package: have
the installer fetch it through an exact `download` spec and serve it from
`<skill_dir>/.ouroboros_env/resources/` (`skill_dir` comes from
`api.get_runtime_info()`). Dynamic data may be downloaded into the skill state
directory. Declared automatic dependencies select the process executor;
persistent subscriptions and long-lived work use the companion facilities.
Locally installed skills have no per-file cap; the review pack budget is the
only bound. A classic frame's elements load your routes natively through the
mount's **route lease**: `img.src = OuroborosWidget.resourceUrl('logo.png')`,
`<audio>` / `<video>` sources and `@font-face { src: url(...) }` built the same
way. The browser streams them as usual: playback starts before the body ends,
`Range` requests seek, and an endless live stream keeps playing; nothing is
buffered into a Blob. A raw `/api/extensions/<skill>/...` URL in a media
attribute, CSS or a playlist your script resolves must go through
`resourceUrl` (the frame policy refuses it otherwise); a playlist the browser
reads itself (HLS in a route page) should use relative entries.

The lease reads only your own skill's GET/HEAD routes, with no session cookie
or credential header reaching the handler, so it works the same on a network
install. A redirect to your own prefix stays under the lease; one to another
skill or the core is answered 403; one to another site is followed without the
lease or a referrer. Responses are `no-store` with `Referrer-Policy:
no-referrer`. The URL is a bearer capability like the file lease below: the
frame can see and share it, it is renewed with the mount, and stop, a module
frame that navigates to another document, unload, disable, logout and password
changes end it, ending its open responses too (a route page may navigate within
its own routes; leaving them does not hand the lease on). A failed or hanging
renewal and a core restart do not: the host retries and re-establishes the same
URL, so your running page keeps its state (requests made while the core is down
fail as usual; reconnect live streams yourself). Your GET routes must not be
effects you would not let the frame trigger. Two rules come with that:

- **Fonts need the CORS header.** The frame is an opaque origin, so
  `@font-face` (like `import()`) is a CORS-mode fetch: a font route must answer
  with `Access-Control-Allow-Origin: *` or Chromium-based browsers refuse the
  face (`FontFace.status === "error"`; WebKit is lenient, so test on Chromium).
  Images and media are plain no-cors loads and need no header; the module
  endpoint already sends it for scripts.
- **The lease, not the session, authorizes these loads.** They need no cookie
  on any browser or install. For bytes your script must read, use
  `OuroborosWidget.fetch` (it sends the owner's session) and, if an element
  needs them, a `blob:` URL, which `img-src`/`media-src`/`font-src` admit.

#### Native modules and declared resources

Opt in explicitly in `ui_tab.render` or `api.register_ui_tab(..., render=...)`:

```python
render={
    "kind": "module", "entry_type": "module", "entry": "app/main.js",
    "assets": ["app/helpers.js", "app/detail.mjs", "style.css", "images/logo.png", "data.bin"]
}
```

`entry_type` is `classic` by default, even for `.mjs`. `module` runs the entry
as a native browser module after the host bootstrap. `entry` is included
implicitly; `assets` lists every other browser file, relative to the skill
root. No globs, directory declarations, package resolution or automatic import
crawl exist. Omitted `assets` means an empty list. Classic entries remain bare
filenames; module entries may use subdirectories.

The combined set allows at most 256 distinct paths and 32 MiB of captured
bytes per widget. Each path is at most 240 characters; segments start with an
ASCII letter, digit, `_` or `-` and contain only those characters plus `.`.
Paths and suffixes are case-sensitive. Symlinks, dot-prefixed segments,
traversal, excluded dependency/cache files and missing files refuse loading.
Accepted suffixes are `.js .mjs .css .json .txt .wasm .bin`,
`.png .jpg .jpeg .gif .webp .avif .svg .ico`, `.woff .woff2 .ttf .otf`,
`.mp3 .wav .ogg .mp4 .webm`. Text formats must be UTF-8. HTML applications and
native worker graphs are outside this contract; larger runtime downloads use
the extension routes.

The host captures these exact reviewed bytes at publication, in both in-process
and isolated-dependency loading. Native static imports, re-exports, valid
cycles and computed or delayed `import()` resolve normally within that set.
For module-relative resources use `new URL('../images/logo.png', import.meta.url)`.
The document base is the captured skill root: `<link href="style.css">`, CSS
`@import`, CSS-relative `url()`, images and fonts work without bundling.
`fetch('./data.bin')` resolves from that document base through the parent
bridge; `fetch(new URL(..., import.meta.url))` is module-relative. Explicit
`/api/extensions/<skill>/...` requests use the same bridge.

Each open widget receives a temporary read URL for only its declared files.
The frame can see and share it; anyone holding it can read those bytes while
valid. It grants no session, settings, chats, other skill or control-API access.
HTTP exposes the URL in transit; HTTPS protects it. The parent renews
its 120-second lease every 40 seconds. Stop/disposal, unload/reload, disable,
authority withdrawal, logout and password changes end access. A lost cleanup
request or a crashed/disconnected tab leaves at most 120 seconds after the last
accepted renewal. Already delivered or authorized in-flight bytes cannot be
recalled. Renewal extends a copied link too. Files edited on disk never replace
bytes under an old URL; a new publication requires a new lease and mount.

The iframe remains opaque (`allow-same-origin` is absent). Responses are
`no-store`, `nosniff`, have explicit MIME types, suppress referrers and permit
credentialless CORS from the opaque origin. The host's access/fault logs redact
the lease URL; a reverse proxy must redact its own access logs. Host implementers:
[`WIDGET_HOST_PROTOCOL.md`](WIDGET_HOST_PROTOCOL.md).

Classic widgets keep the `/api/extensions/<skill>/module/...` endpoint and the
inline entry. It captures reviewed UTF-8 `.js`/`.mjs` files outside
dependency/cache and dot-prefixed paths. Direct sibling loads depend on network
authentication; the contract above loads modules and resources the same way on
local and network installs.
GET/HEAD for `manifest`, `module/...`, `ui/<revision>/...` and `settings_section`
under the extension prefix are host-owned and shadow skill routes there;
POST dispatch is unaffected.

For everything else, prefer declarative components (`form`, `action`, `poll`,
`subscription`, `stream`, `table`, `chart`, `markdown`, `json`, `kv`, `status`,
`tabs`, `progress`, media/file/gallery, map/calendar/kanban, `group`, `metric`,
and `callout`). They handle XSS, CSRF, and lifecycle automatically.

### Widget composition rules

The host validates the full component tree before load, to a maximum depth of 8
and 256 nodes; a failure reports the exact tree path. `group.components` and
`tabs[].components` may contain interactive components. Give a component an
explicit `id` when it needs a durable author-facing identity; otherwise the host
uses its stable tree path. Never rely on a top-level array index for lifecycle
identity.

`subscription.render` only displays: it cannot contain `form`, `action`, `poll`,
`stream`, another `subscription`, or mutating `kanban`, even through nested
groups or tabs. One widget-level disposer owns timers, streams, abort controllers,
charts, and snapshots, and inactive tabs do not restart lifecycle work (jobs:
"Async job error contract" below). Skill declarations cannot supply arbitrary
HTML/JavaScript/CSS, raw chart options, colors, selectors, or cross-widget
bindings.

The additive schema-v1 composition components are intentionally small:

| Type | Author contract |
|------|-----------------|
| `group` | `components`, optional `title` / `description` / `condition_key`, and `layout: stack|grid|cluster`; grid columns are bounded and density stays host-owned. |
| `metric` | `label`, either literal `value` or data `path`, optional `unit` / `precision`, and a closed semantic `tone`; missing, unknown, or non-finite data renders the standard empty value, never numeric zero. |
| `callout` | Literal `text` or data `path`, with closed tone `info|success|warning|danger`. |

Forms use the host field renderer for safe columns/spans, placeholder/help,
numeric min/max/step, disabled/busy labels, and duplicate-submit protection;
password values are not retained across renders. Table presentations are the
closed number/status/link set and an unsafe URL renders as text. Charts keep
unknown/non-finite values as `null`, use `spanGaps=false`, and expose an ARIA
label plus an expandable same-data semantic table (also the Chart.js fallback).
Kanban drag/drop (a column takes only its own board's card, never a file or
text) and the native `Move to` control call the same `on_move` route with
`{card_id, column_id}` and share busy/error state. A background poll refetch
over existing data keeps the content, and a `status` component shows it as
`refreshing`, a thin indicator with your `loading` label unless you declare a
`refreshing` one.

### Your widget inside Ouroboros's messages

Ouroboros can show an installed skill's widget in its own chat message with
`show_card(widget={skill, tab_id, input?})`. Only a live tab qualifies (the tool
refuses a disabled, unreviewed or unloaded skill and names the live tabs), and
the card refers to the tab instead of copying it, so a later disable or upgrade
applies there too. Keep the widget usable at a compact height. A module's
auto-height frame there counts `body`'s padding but not its margin, so set
`margin: 0`, or its last lines are cut.

`input` is an object saying what this card is about, such as
`{"exhibit": 7, "version": 3}`. Your SKILL.md names its fields, the kind of
value each takes and the tool whose answer gives it, because Ouroboros fills them
from that text. An id or version that can exceed 2^53-1 must be a string: a
browser may round such a number. Ask there too for a `title` and a
`fallback_text` that name the object in words: Telegram and a closed card show
nothing else.

In a declarative form, `input` prefills fields by name. Edits last until reload,
a different `input`, a change of widget, its removal from the card or a switch
to a frame. Changing the widget's `render` drops results and stops tracking jobs
without cancelling them on your server. Matching forms keep edits by field name
and type. Give each form an `id` so it can be matched.

A `module` widget, or a `kind: iframe` page with `/api/widget-bridge.js`, reads
`input` from a promise:

```js
// with entry_type: "module"
const input = (await window.OuroborosWidget?.input) ?? null;
// in a classic script
Promise.resolve(window.OuroborosWidget?.input).then((input) => render(input ?? null));
```

Both also run on a host without the field. `if (OuroborosWidget.input)` tells
nothing: a promise is always true. `docs/examples/card_object/` is a small skill
doing all of the following; `docs/examples/author_ui_kit/` builds with the host's
own controls.

**What arrives.** An object, or `null`: on the Widgets page and Costs, in a card
without `input` and on an older host. The model wrote it and may be wrong, so
have three answers ready:

- your field is absent: show the general view. Look for the field itself, since
  `{}` is an object too;
- its value is not of the declared kind: say that the card names nothing you can
  open;
- the server does not find the object, refuses it or holds another version of
  it: say which of the three.

In the last two cases offer the general list as a button and never open it
unasked, or a person takes it for the object. Show values as text
(`textContent`) and put them into a path or a query only through
`encodeURIComponent` or `URLSearchParams`. No secret belongs in `input`. Your
route checks rights and version at every request, and the name and version on the
screen come from its answer, never from `input`.

**What may happen before a person presses.** A card near the screen starts its
frame by itself, even when the tab's launch policy is `manual`. `input` chooses
what to show and stands for no press, so the route that reads the object marks
nothing as seen and creates nothing.

**What lives on in old messages.** Every start of a card's frame gives its
`input`, as it was sent, to whatever version of your skill is installed. So go on
reading fields you once declared and never rename a `tab_id`. Several frames of
one widget may run at once, each with its own object: never keep "the open object"
in one variable on the server, and name the object in your events, since each
reaches all the skill's frames. A frame in a message goes at once when it scrolls
far away or its card is replaced, so save what a person enters as they enter it
and leave nothing to a dispose hook.

**Your own page (`kind: iframe`).** Each document of yours that opens in the frame
gets the same `input`, so the page's own address must outrank it: `page` opens
the card's object, `page?exhibit=9` another one and `page?list=1` the list.

Ouroboros's own component cards (`show_card(components=...)`) reuse this
catalog without routes: their `action`/`form` controls bind
`submit: {id, once?}`, and a press returns to Ouroboros as owner input.
A card draws only inline `data:` media, so the tool copies an image named
by `file` (a PNG, JPEG, GIF or WebP; a card's images at most 2 MiB
together) into the card as its `src`, and refuses a card whose image,
audio or video has no such source instead of showing it without one
(media shown on a `condition_key` or aimed at a `target` is left to the
renderer).

### Your widget on Costs

A widget about spending or subscription quotas may add `page: costs` to its
`render` (any kind; the value is closed). Dashboard › Costs then runs the same
live tab in a card of its own; Widgets stays its home, where the owner arranges
it and sets its launch policy. Its frame runs only while Costs is shown, starts
by itself only on the policy Costs has just read and keeps the owner's Stop made
there; a new revision stops the old frame, then that policy decides. A core that
predates the field passes it through unused, so the widget stays on Widgets alone.

### Async job error contract

Long-running widget actions work as jobs: the start route returns `job_id`; the
status route normally returns `queued`, `running`, `done`, or `error`. The host
reads the status at once, then every `interval_ms` (default 2000), at most
`max_ticks` times per run (default 240, about 8 minutes; up to 1000). On remount
a pending job resumes by `job_id`. A final state ends the job.
Transport/408/429/5xx failures and the host's request timeout use up a read and
keep the job id while reads remain. If the last read finds the job pending, the
widget shows a timeout; if it fails, that error. Polling does not restart, though
another copy of the card may still bring the outcome. Your server's job is not
cancelled. A missing or malformed status envelope is an immediate protocol
error; any other non-empty status counts as pending. With
`asyncio.gather(..., return_exceptions=True)`, make exceptions an explicit job
failure, not just a log line:

```python
results = await asyncio.gather(*tasks, return_exceptions=True)
errors = [item for item in results if isinstance(item, Exception)]
if errors:
    job["status"] = "error"
    job["error"] = "; ".join(str(error) for error in errors[:3])
else:
    job["status"] = "done"
```

## Skill Review Checklist

Read the authoritative [Skill Review Checklist](CHECKLISTS.md#skill-review-checklist) when authoring or repairing:
its verdicts, gate and author-finish rules are not a separate policy here. `clean`, `warnings`,
`blockers` and `pending` remain independent from `review_gate.executable_review`. Calls: the lifecycle above; runtime gate: ARCHITECTURE §13. A running review is not unavailable.

## Reference skills

Bundled references live under `repo/skills/`: `ui_design` guides visual work and
putting a visual choice before a person in one self-contained page, whose clean view
hides the author's names and notes from a critic. It is `type: instruction`,
recommended and on by default on fresh and upgraded installs. Trusted installation
needs no review call; an owner's Off or removal stands. A built-in the app stops
bundling is uninstalled on update when its copy is unchanged (its grants survive)
and stays as the owner's copy when edited or when another folder uses its name;
`design_demo` was merged into `ui_design` this way. An owner's edited `ui_design`
keeps its own text, which may still name `design_demo`.
`consilium` is a bundled instruction too: one page on leading a council of independent
minds from first views to a checked result, with no references and no tools; recommended and
on by default like `ui_design`.
`unix_computer_use`, `windows_computer_use` and `ui_look` are bundled extensions; `ui_look` adds one
read-only tool that runs `ui_design`'s live stand, so `ui_design` stays an instruction that delegated
sessions keep in their index.
`desktop_agents` (on by default) sends signed letters to Claude Code, Codex, Cursor and Antigravity
without screen control. `now` targets ongoing work or starts an idle chat except in Codex,
where it needs a running turn registered by a user-approved receiver. Cursor interruption names
the turn as a write. Only explicit `next_turn` uses the Codex queue or Cursor hook. Late handoff
facts go to the sending room.
Never retry uncertainty or forward a shared answer. Tool or `/late_result` returns replies,
else a room pointer. First use can connect Antigravity or deferred Cursor without a socket
(backup and notice). Off leaves these entries inert; uninstall and Reset await disconnection.
See `SKILL_OUTSIDE_SETTINGS` in `contracts/skill_payload_policy.py`.

Non-declared delegated sessions receive an index of enabled, accepted or reviewed
instruction skills from every installed bucket: bounded descriptions, triggers and
absolute manifest paths. Workers may read these files and their references, never
modify host skills. The index lives in host instructions; retries reuse its stored
bytes. Bodies are read on demand. Declared-input sessions need explicit references
in their brief.

The OuroborosHub catalog (`razzant/OuroborosHub`) supplies other examples:

- `weather` — `type: extension`, declarative form/key-value widget,
  reads no env keys.
- `duckduckgo` — `type: extension`, declarative form widget, no
  env keys, declares the `ddgs` Python package as an isolated dependency.
- `perplexity` — `type: extension`, declarative form widget,
  `read_settings` for `OPENROUTER_API_KEY`.

You can read their full source under
`data/skills/ouroboroshub/<name>/` once installed from the hub, under
`data/skills/external/<name>/` for your own local skills, or by browsing
`razzant/OuroborosHub` on GitHub.

## Sources and publishing

### Where installed skills come from

An install reads skills from its **sources** (Extensions › Sources; the settings key
`OUROBOROS_SKILL_SOURCES`): the skills built into the app, the public hub
`razzant/OuroborosHub` as two rows (**Ouroboros**, the maintainer's Official
skills, installed without review by default; **Ouroboros Community**, every
other entry, reviewed before it runs), ClawHub, an optional local folder, and
any git repository the owner adds. Until the owner chooses, a source acts on
its suggested trust: Official installs without review; Community reviews each
skill. `confirmed: false` does not suspend that choice. Built-ins default to
trusted only while no list is saved; afterwards the Built in row decides.
Each source has a trust: `trusted` installs without review; `review` reviews each skill, and blocker findings keep it off
until the owner skips the review. The basis a skill was
installed under is recorded in `data/state/skills/<name>/install.json` and does
not change when the source's trust changes later.

For source `skill_install` and `skill_update`, `check: "review"` is the default
under review trust; blockers need owner Skip outside Cyber Pro. Cyber Pro may
choose `check: "self"` after reading the exact release, with `check_notes`
(1–2000 characters); `basis: "self_check"` admits only those bytes and only in
Cyber Pro. Trusted sources report this choice as ignored. All acceptance paths
keep preflight, auto-grant policy, dependencies and readiness. Panel composition
follows the [Skill Review Checklist](CHECKLISTS.md#skill-review-checklist): name
enabled `reviewers` with a reason when narrowing, and at least one counted row
outside Cyber Pro. Owner-started reviews use the whole pool; unticked advisers
do not count.

Add source takes any Git address (`https://`, `ssh://`, `git@host:path`,
`file://`) or a folder on the computer running Ouroboros. A repository is read at
an optional revision (a branch or tag it follows, or a full commit id it stays at;
empty follows the default branch) from an optional folder, and installs record that
view: another branch or folder of the same repository is another source. A folder
on this computer is read as it is, always as plain skills; a hub is read only from a
repository. The folder read from a repository is a source in one of two shapes:

- **Plain skills**: every folder (or the folder itself) holding a `SKILL.md` or
  `skill.json`, up to two levels down, and every skill in `.agents/skills/`. When a
  name appears twice, the first folder is offered and the other is listed among the
  source's problems with both paths; choose the other folder to read it instead.
- **A hub**: `hub.json` in that folder, one `entries/<name>.json` per skill
  (description, one or two categories, owner, version, `source` hosted at
  `skills/<name>` in the hub's folder or pointing at the author's repository at an
  exact commit, release `digest`, `withdrawn`), the maintainer's `official.json`
  (endorsements bound to digests) and `categories.json`. A hub in a repository's
  folder is read and installed from like any hub, but is not a publication
  destination.

A connected folder loads its skills in place, those in `.agents/skills/` too, and
inside it the first folder of a name wins in the same way. A name that another
location already uses (an installed skill, another connected folder) is a name
collision like any other: neither copy runs until one is renamed or removed.

A catalog in another format is converted outside the app into such a hub:
`devtools/skill_hubs/` converts the GitVerse marketplace into pointer entries at the
commits and digests it observes in the authors' repositories, never running the
catalog's install commands. Each run writes a new folder, so an earlier hub never
changes; the operator reviews the report, copies the accepted files into the Git
repository of the hub, commits them and adds that repository's address (`file://`
for one on this computer). Its README has the steps. A build (a fork or an
organization's edition) can offer repositories in Add source with
`OUROBOROS_SKILL_SOURCE_SUGGESTIONS` (`[{name, url, ref|commit, path, about}]`); a
suggestion connects nothing and sets no trust, and the open-source build offers none.
A build that wants a source connected from the start ships it in
`OUROBOROS_SKILL_SOURCES` instead, marked `managed: true`.

Private github.com HTTPS sources use the configured GitHub token after a read
without it (this computer's git credentials still apply) is refused for
authentication; other repositories use this computer's git credentials.

Every install verifies its copy against the release digest: the SHA-256 of
each payload file plus the manifest's raw dependency declaration
(`install_specs`, `install` or `dependencies`), per-install notes left out
(`ouroboros/skill_identity.py`). An update is a different digest, never a
different version string. A skill whose files changed here shows as Modified;
its update offers replace (the previous payload is kept as `.previous`), keep, or **Ask Ouroboros
to merge**, which merges three-way when the original release can still be
fetched. The kept payload stays in `skills/<bucket>/.rollback/<name>.previous` until the next update
replaces it. Until then it can come back as a [local replacement](#review-a-local-replacement-before-switching):
copy it out of the data folder without the host's files (`.clawhub.json`, `.ouroboroshub.json`,
`.self_authored.json`, `SKILL.openclaw.md`), caches and environments. That way is closed to built-ins, and
to a ClawHub skill that installs packages: their list is in `.clawhub.json`, not in the manifest.

A source replacement under review trust lands first and stays off pending its
review. Keep the old skill serving with [local replacement review](#review-a-local-replacement-before-switching)
instead. Source updates retain the previous files, lifecycle and install record.
Blockers (`review_blockers`), failed preflight (`preflight_failed`), interrupted
review (`review_unfinished`) or landing/dependency failure (`landing_failed`)
restore them and record `update_rejected`. Edits made since landing stay only
with their own exact-byte acceptance (for example, from Repair). Otherwise the
edited folder moves to `.rollback/<name>.changed-<id>` (reported as
`update_rejected.changed_files`) without setup or enablement, then the previous
copy returns. A digest match counts as unchanged only without omitted entries
such as editor, VCS or package folders or links; host caches and file modes are
not compared. Replace, a ClawHub overwrite, or another source's install over a
missing manifest ends a pending update by the same rule. Owner Skip accepts
the new bytes; after rejection **Update without review** (`skip_review: true`,
replace only) records exact-digest `owner_skip` after preflight. A later update
clears the rejection.

Builds set `OUROBOROS_STARTER_SKILLS` to catalog ids from any source. Only an
absent value or `""` selects the defaults; `[]` and `"[]"` select none.
`OUROBOROS_STARTER_SKILLS_TURN_ON` (default true) controls turning starters on
when ready. The starter offer includes every configured id in its category;
headless first start installs the selected built-ins before fetching git sources.

### Publishing

Finish the local payload and configure `GITHUB_TOKEN` in Settings → Accounts and keys;
publication uses HTTPS directly and needs no `gh` CLI. Choose **Publish** on
the skill or ask Ouroboros in chat
(`submit_skill_to_hub`). The destination is where the skill came from, else the
hub, unless the owner picks another:

- **Back to its origin**: the hub for a hosted hub entry, the author's
  repository for a hub entry that points there, or the exact folder of the
  plain repository it came from.
- **The hub**: one entry, `entries/<name>.json` plus the hosted files under
  `skills/<name>/`. The hub regenerates its v1 `catalog.json` for older apps
  itself; a pull request that only updates one existing entry, by the owner the
  hub recorded for it, merges automatically once checks pass, while new names,
  owner changes and Official skills wait for the maintainer. A new entry names
  one or two category ids from the hub's `categories.json`. A hub without
  `hub.json` (an older one) gets its `catalog.json` row instead.
- **A git source of the owner's**: the skill's folder in that repository (one
  pinned to a commit is not offered: it would never read the publication). When
  the GitHub account may push there, the pull request is merged at once and
  the skill is published; otherwise it waits for that repository's
  maintainers.

A source's branch may be named in full (`refs/heads/main`). A source that reads
a tag is refused by name (`destination_tag`), even for a skill that came from
it: a tag never moves, so it would never read the publication, and no other
branch is chosen instead. The hub chosen by default passes over hubs pinned to a
commit or a tag, or read from a folder.

**My skills** is optional: `<login>/ouroboros-skills` carries skills between
your Ouroboros installations. When you choose it, your configured GitHub token
creates a private repository or connects an existing repository, which may be
public. A newly connected source is trusted; reconnecting keeps your saved
name, trust and confirmation.

The result reports separately whether the files reached the repository
(`files_published`: `pull_request` or `merged`) and whether a catalog lists
them (`listed`: `when_merged`, `listed`, or `needs_entry_update` when the hub
lists the skill from its author's repository and that entry must move to the
new commit in its own hub change). It carries the published files'
`release_digest`, the value a hub entry states for them.

This is one agent-driven flow; a separate manual Preflight or Review action is
not required merely to start it. The browser first runs a read-only preflight
for the selected skill and destination and asks for explicit public-action
confirmation. Cancelling creates no task.

The preflight returns one of five states:

- `ready` — the current snapshot is locally publication-ready; the managed task
  repeats the authoritative checks before any public effect.
- `warnings` — redacted scanner warnings or qualified author acceptance
  remain disclosed; original critic findings retain their actual severity.
  Continuing requires explicit confirmation.
- `needs_attention` — the content, version, or full review still needs work, but
  the ordinary managed publication task may start so Ouroboros can repair and
  re-review it.
- `repairable` — Betterleaks is missing or unhealthy; the ordinary task may
  start with the exact repair hint.
- `hard_block` — authority, identity, source, destination, or managed-task
  admission prevents the task from starting.

If the selected `user_repo` leaf lost its manifest after the card was opened,
that exact `skill_publish` task may omit `bucket` while it lists/searches/reads
the leaf and while it creates only the root `SKILL.md` or `skill.json`. Once the
manifest exists, ordinary discovery, preflight, and fresh review resume.
Grouping directories, unknown or colliding identities, nested manifests, and
path escapes are still refused; no parallel `external` payload is created.

A payload file with a credential-like name (`.env`, `prod.env`,
`credentials.json`, `id_rsa`) is included like `.env.example` in the payload
hash, review, delegated copies, installs and updates and the publication
snapshot, including after ClawHub archive import. Its name does not exempt its
contents from the existing publication scan. Keep a real credential out of the payload: ask for it
with `secret_fields` and read it through `env_from_settings` ("Asking the owner
for a secret"); reviewers flag a working one there (`payload_credentials`).

Only literal Betterleaks `high` confidence blocks an outbound publication call.
`medium`, `low`, missing, and unknown confidence remain redacted warnings. For
an intentional provider-shaped fixture, Ouroboros may add Betterleaks's
exact-line `betterleaks:allow` annotation. That byte edit makes the hash-bound
critic review stale, so the current bytes need fresh critic authority or qualified
author finish before retrying; scanner approval alone supplies neither.
The audit pass records the suppressed exact line as an audited false positive.
Remove or rotate a real credential instead of allowing it.

New packaged builds include Betterleaks 1.10.1. An in-app Update does not
replace the scanner bundled with an older application. For a source checkout,
or when publish preflight asks for the new pinned scanner, install it with:

`python -m ouroboros.betterleaks_runtime install`

The upstream macOS scanner binaries target macOS 13.0 or later. Skill
publication with this scanner on macOS 12 has not been verified.

The scan keeps the path coverage it had under Betterleaks 1.8.1: Ouroboros
supplies that release's default path prefilter, so the Bun lockfile exemption
added in 1.10 does not apply. The rules and finding filters are the pinned
1.10.1 defaults.

Publish never downloads the scanner automatically. Typed failures return the
completed stage, external effects, and a repair hint; Ouroboros decides whether
to inspect, repair, re-review, retry, clean up, or stop.

Successful publication best-effort writes a durable `published` receipt in
`data/state/skills/<name>/ouroboroshub.json`: slug, submitted version, content
hash, repository, PR number/URL and timestamp. Write failure is disclosed as
`publication_recorded: false` without cancelling the real PR. Details show quiet
submission history: that version (not the local one), the PR link and whether
local files differ. It never claims merge or gates actions. Uninstall (including
startup cleanup) and reinstall keep it; republishing replaces it; explicit
**Delete** removes it with the skill's state.

Forget clears only the displayed receipt; refresh if another publication replaced
it. Installed files, review, grants and the GitHub PR stay unchanged; installs
and updates never wait for this history.

For an update of a catalog entry, the tool result and PR body name both the
current catalog version and the proposed version; versions are opaque strings,
so an older-looking or non-semantic one is allowed and only an identical one is
refused. Before anything is written, the skill's files and entry at the
destination are compared with the release its install record names for that
folder: what the destination changed since, or would lose without such a
release, is replaced only on Ouroboros's decision bound to that comparison,
which the PR records.

Publication succeeds only when the task records a validated pull-request
receipt in the destination repository for this exact skill. A branch,
commit, refusal report, or unfinished attempt is partial progress, not
successful publication. The pull request includes only a redacted scanner
attestation: engine and version, ruleset digest, `blockers=0`, and
warning/audited counts. It never includes candidate values, snippets, or raw
scanner output.

### ClawHub (third-party, registry-driven)

ClawHub is the broader OpenClaw registry. Publishing requires an
OpenClaw publisher account; once your skill is on the registry, a search in
Browse finds it and installs it via the `adapt_openclaw_skill`
translation pipeline. Several authors can publish one name there, so an
install keeps yours beside it (`<author>/<name>`), and updates follow only
that author. The folder is the name alone; where another skill holds it,
`<name>-<author>`. The adapter
preserves the original `SKILL.openclaw.md` next to the translated
`SKILL.md` so reviewers can cross-check both manifests.

## Migration patterns

When you bump the schema your `state_dir/` files use, run the
migration in your `register(api)` (idempotent, fast). Example:

```python
def register(api):
    state = pathlib.Path(api.get_state_dir())
    legacy = state / "legacy_db.json"
    modern = state / "db_v2.json"
    if legacy.exists() and not modern.exists():
        modern.write_text(_migrate(legacy.read_text(encoding="utf-8")), encoding="utf-8")
        legacy.unlink()
    # ... continue registration
```

An out-of-process extension's `register(api)` runs again on every load on the
server (start, reconcile, enable, reload); workers take that load's recorded
catalog. Anything `register` reads from `state_dir` reaches new workers after
the next load on the server, not when the file changes.

## Troubleshooting

| Symptom | Likely cause |
|---------|--------------|
| `SKILL_EXEC_BLOCKED: review status is 'pending'` | Run `skill_review` for this skill. |
| `SKILL_TOGGLE_ERROR` with `code: "dependencies_failed"` | The installer's words are in `detail` (network, platform); `toggle_skill enabled=true` again retries; packages never need a review. |
| `EXTENSION_NOT_LIVE` on tool dispatch | The skill is disabled or the loader had a load_error — check the Skills UI. |
| `SKILL_REPAIR_STALE: ...` | The selected payload or its admission revision changed; inspect the current state and the reported conflict before continuing. |
| `PluginAPI.register_*` raises `ExtensionRegistrationError` | Usually the skill is missing the matching permission in its manifest. For `register_companion_process` the name must also be alnum/underscore and declared under `companion_processes` — see "Declaring a companion process". |
| Reviewer marks `widget_module_safety: FAIL` | `widget.js` fetches outside `/api/extensions/<skill>/`, talks to the parent through its own `postMessage` protocol, declares a `start` mode heavier than the widget needs, or keeps state only inside the frame. Move data through your own routes and save it from `__ouroWidgetOnDispose` (autosave while running until the host's dispose acknowledgement ships). |
| A module widget's card says `Widget script error: …` or `Widget blocked by frame policy: …` | The frame threw, left a promise rejection unhandled, or its document policy refused a load; the widget keeps running. `GET /api/logs/events` keeps the same fault as a `widget_fault` row with the skill, tab and revision the page mounted (reported by the page, a few per minute per widget). WebKit shows only `Script error.`; the row still names the widget. |

For deeper integration questions read
[`docs/ARCHITECTURE.md`](ARCHITECTURE.md) §13 (external skills layer)
and [`docs/CHECKLISTS.md`](CHECKLISTS.md) §"Skill Review Checklist".
