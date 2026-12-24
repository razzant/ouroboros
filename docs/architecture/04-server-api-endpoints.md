# 4. Server API Endpoints

Here I look up the routes by which the interface, the CLI, my skills and another Ouroboros reach me. `GET /api/contract` gives the message shapes. What a lost connection missed is read again from history.

### Who is let in

Every request to my server passes one gate before a handler sees it, `NetworkAuthGate` in `ouroboros/server_auth.py`. The gate asks three questions, in this order.

**Does the request come from a page of another site?** Any page my human has open can make the browser send requests to this computer, even though it cannot read the answers. The browser says where a request comes from in `Origin` and `Sec-Fetch-Site`, so `ouroboros/browser_boundary.py` refuses a foreign one with 403, and a WebSocket with the close code 4403. This holds on this computer too. Files that only show something still pass: the interface and setup pages with their static files, the sign-in form, the script for widget frames and the captured files of skills. The CLI and other programs send neither header and pass. The check limits the danger and does not remove it: a server reached by plain HTTP under an ordinary host name gets no such headers for a GET, so a foreign GET then looks like one of a program.

**Does it carry the key of a linked Ouroboros?** The key in `X-Ouroboros-Link` opens the letter routes and nothing else, and an invitation opens only `POST /api/peer-links/introduce`. A linked installation on another computer comes in by a listener of its own, the letters door, which serves just these routes and `POST /api/letters/channel` (§12.1, `PEER_DOOR_ENDPOINTS`).

**Does it know the password?** This question is asked only if my human has set a network password and the request comes from another computer. `OUROBOROS_NETWORK_PASSWORD` in the environment wins over the saved setting; if neither is there, whoever reaches the port is let in. A browser signs in once and keeps a signed cookie. A program may send the password with each request instead. Without either a request gets 401 and a WebSocket the close code 4401. Health, the sign-in page with its files and the script for widget frames stay open (CLIENT_CONTRACT §3).

The frame of a widget has no session. It reads through a **lease**, an address with a token in it that opens only the files, or only the reading routes of the skill, for which it was made (CLIENT_CONTRACT §11). The gate answers these reads itself and before the three questions, because the lease is all the authority they have or need.

So the gate owns some addresses that are not in the tables below: `/auth/login`, `/auth/logout`, `/api/widget-assets/…` and `/api/widget-resources/…` (`AUTH_ENDPOINTS` in `ouroboros/gateway/endpoint_index.py`). The processes of skills use another listener, the Host Service, and no page ever receives its tokens or that of the engine.

### Which interface is served

At its start the server decides which interface it serves: the built-in one, one from a directory that `OUROBOROS_UI_DIR` names (§7), or none. It keeps that choice until the next start (`ServedUI` in `ouroboros/server_web.py`). The saved setting may already say something else, so `GET /api/state` tells what is really served, in `served_ui`: the source and, for the built-in interface, the commit its files come from. This is no checksum of the files.

The one choice covers `/`, `/static/*`, the setup page `onboarding.html` and the sign-in page `auth/index.html`, so they cannot disagree. My built-in page also gets a mark which says that I own it. The server adds the mark to the reply and never to the file, and a page without it looks after its own updates ("Reconnect and recovery").

An interface from a directory can be broken, and then my human still has to reach setup. So the built-in setup page keeps its own files under `/onboarding/static/`, whatever is served, and `?builtin=1` opens the built-in setup or sign-in page (CLIENT_CONTRACT §2–4). The kit that authors of widgets use is always the built-in one as well.

**What a browser may keep.** Each program file of the built-in interface carries its version in its address, `?v=` with 12 hex digits of its SHA-256 (`ProgramVersions`). The page lists the exact address of every `.js` file in an import map, because a module reached under two addresses would run twice. If the version in the address is that of the bytes being sent, the browser may keep the file for a year without asking again (`private, max-age=31536000, immutable`). The bytes are read once and checked, so a file that changes meanwhile is never kept under a version it does not have. Any other file is asked for again each time, and an unchanged one costs only a short 304.

A `.js` or `.mjs` file always goes out as `text/javascript`, whatever the computer thinks of that ending. Some Windows computers call it plain text; a browser then refuses the script and the page stays empty. The type is part of the version and of the ETag, so a copy that was kept with the wrong type is replaced. A matching date alone never earns a 304.

The Telegram Mini App reaches me through the bridge of the Telegram skill, and a phone keeps only what comes from `GET /static/*`. The bridge tells in `X-Ouroboros-Telegram-Static-Versions` that it passes on the permission to keep files. An older bridge does not, so the page it gets carries no versions. What a phone keeps after a session has ended is the built-in program and nothing else: the page itself and every call to the API still need the session.

**Compression.** `GzipText` compresses the text answers to a GET from 1 KiB up; if the length is not known, the first piece decides. The built-in page is the only HTML page it compresses (`gzip_page`). The sign-in page must stay out, because it repeats the `next` address it was given, and compressing foreign text beside my own can give my own away. Event streams, downloads and stored files that are not part of the interface are sent as they are.

### How to read the route tables

Each table row is one method and path and says what the call does. `tests/test_docs_sync.py` compares the rows with the routes that are really mounted, in both directions: a route without a row fails, and so does a row without a route. The test compares addresses only. A handler whose effect has changed still passes, so whoever changes one reads its row again.

`ouroboros/gateway/router.py` collects the routes of the interface and the CLI, `server.py` adds the page, the socket and the static files, and `ouroboros/gateway/host_service.py` builds the routes for skills. The request, the reply and the refusals of each route stand in `ouroboros/gateway/endpoint_index.py`, and the running server publishes them as `GET /api/contract`. What a client should make of an answer is told in [CLIENT_CONTRACT](../CLIENT_CONTRACT.md).

A **passive** call starts nothing, changes nothing and asks no outside service. An answer of 202 means that the work is recorded or started, not that it is done; a status route tells how it ended. `ANY` stands for every method, `WS` for a WebSocket and `STATIC` for a folder of files.

### Routes: the page, state and first setup

§2 tells how a first start goes. After an interrupted reset the setup routes refuse with 409 `reset_interrupted` until the reset is finished in Settings. The handlers are in `ouroboros/server_web.py` for the page and its files, in `ouroboros/gateway/state.py`, `onboarding.py`, `onboarding_host.py`, `ws.py` and `call_ws.py`, and in `ouroboros/onboarding_connections.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/` | The interface |
| STATIC | `/static/*` | Files of the interface that is being served |
| STATIC | `/onboarding/static/*` | Files of the built-in setup page, there whatever interface is served |
| STATIC | `/auth/*` | The few public files a sign-in page needs |
| WS | `/ws` | Live events and chat ("WebSocket protocol") |
| WS | `/ws/call/{call_id}` | Sound and pictures of a call that `POST /api/call/open` has admitted (`call_protocol.py`) |
| GET | `/api/health` | Answers 200 as soon as the server listens, also while I am still starting; `boot` tells how far the start has come (§2) |
| GET | `/api/contract` | Every route and socket message of the running server with its shapes |
| GET | `/api/state` | What the interface shows of rooms, works and questions ("What `GET /api/state` tells") |
| GET | `/api/consciousness` | Passive. Background thinking: its status, its spend by cause, places and recent wakes. `switch=on` or `off` previews what that switch would change, and `localized=1` words the preview in the language of the installation. |
| GET | `/onboarding` | The setup page of the served interface, or the built-in one, which `builtin=1` always gives |
| GET | `/api/onboarding` | The setup page for showing inside another page. 204 means that a model provider is ready and no setup is needed. |
| GET | `/api/onboarding/bootstrap` | Passive. What a setup page needs to begin |
| POST | `/api/onboarding/complete` | Saves the whole setup at once or nothing of it |
| GET | `/api/onboarding/complete` | What became of the attempt named by `attempt`, for a page that lost the reply |
| POST | `/api/onboarding/subagents/preview` | Shows the agents that the unsaved setup would switch on. Saves nothing. |
| POST | `/api/onboarding/model-catalog` | Lists the models that the access typed into the unsaved setup can reach. Saves nothing. |
| POST | `/api/onboarding/connection/identity` | Names the account behind a token on the card of a built-in skill. Saves nothing. |
| GET | `/api/onboarding/starter-skills` | Skills to offer during setup, from the local copy of the hub; it may start a fetch in the background |

### Routes: settings and my human's choices

One writer saves settings, whichever route asks (§7). A page can send with an edit the tokens of the values it showed. If one of them has changed since, the save is refused with 409 and nothing is saved. Each route under `/api/owner/` saves one choice of my human. Where it takes `project_id`, the choice holds for that Project, and without it for Main. The handlers are in `ouroboros/gateway/settings.py`, `owner_effort.py`, `safety_settings.py`, `settings_secrets.py`, `github_origin.py`, `models.py`, `model_routing.py` and `route_preferences_api.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/settings` | The current settings, what a change of each would take (`effects`), the tokens for a safe edit and the sources web search can use (`websearch_sources`). A secret reads back as a placeholder, and a placeholder sent back keeps the stored value. `websearch_preview=1` answers instead which route a search would take now and which skill, if any, would answer it (`extension_source`). |
| POST | `/api/settings` | Saves the keys it names. The reply is a receipt: what was saved, where the values come from, what waits for a restart, and the revision for the next edit (§7). To make a skill the search source, it must repeat the `websearch_confirmation_token` of the preview, which ties the choice to the exact address that was shown. |
| POST | `/api/settings/secret` | Shows one stored secret to my human. Writes nothing. |
| GET | `/api/settings/github-origin` | Passive. Where the local copy of my code points, and the saved choice; `HEAD` gives the status without a body |
| POST | `/api/settings/github-origin` | Connects or creates the GitHub copy of my code after a preview and a confirmation of that destination, or keeps my code local. It pushes nothing. After a timeout while it writes, the outcome is unknown (§7). |
| GET | `/api/review-pool` | The reviewers a review would use now |
| GET | `/api/model-catalog` | Models of the connected providers. A provider that failed is listed under `errors` and does not fail the read. How to ask for one provider, engine or account: CLIENT_CONTRACT §14. |
| POST | `/api/openai-compatible/models` | Asks one OpenAI-compatible server for its models. Saves nothing. |
| POST | `/api/providers/test` | Sends one small completion, which is paid like any other. A failed probe is still 200, with `ok: false`. `connection_edit` tests an edited connection with its saved key; `draft_only` refuses a name that is taken (CLIENT_CONTRACT §4). |
| POST | `/api/model-routing` | Saves the rules that choose a model for new work and the models that tools of skills use. It checks the revision and asks for a confirmation when words would go to a new recipient (CLIENT_CONTRACT §9). |
| POST | `/api/owner/runtime-mode` | Access, the limit of what I may change (§6.1); it takes effect at the next start |
| POST | `/api/owner/auto-grant` | Whether a reviewed skill gets what its manifest asks for without a question each time (§13) |
| POST | `/api/owner/context-mode` | How much context I work with, for Main or a Project |
| POST | `/api/owner/effort-range` | My reasoning effort and the lowest and highest effort of my helpers, for Main or a Project |
| POST | `/api/owner/subagents-mode` | How freely I use helpers: `off`, `auto` or `swarm`, for Main or a Project. The reply names the mode and the other live choices of that room (`cognition`) (§7). |
| POST | `/api/owner/chat-model` | The model for new work in Main's chat or a Project |
| POST | `/api/owner/chat-processing` | The processing tier, that is the speed class, for new work in Main's chat or a Project |
| POST | `/api/owner/safety-mode` | The level of the Safety check |
| POST | `/api/owner/safety-model` | The model that does the Safety check |
| POST | `/api/owner/safety-rules` | My human's own rules for the Safety check |
| POST | `/api/owner/capability-ack` | Records that my human accepts an unconfirmed limit, the length of a reply or of the context, for one exact route. It is evidence about the route, not a setting. |
| GET | `/api/route-observation` | What is known of one model route: its options in force, the claims of its provider, what calls cost, and the arithmetic with a cold and a warm cache. `inspect_route` reads the same. Only `refresh_catalog=true` asks OpenRouter. |
| DELETE | `/api/route-preferences` | Forgets the OpenRouter provider I saved as preferred for one route, or for all. Settings stay as they are. |

### Routes: interface memory, language and the desktop

These choices belong to the installation, so every page and device sees the same ones. The handlers are in `ouroboros/gateway/contributions.py`, `ui_preferences.py`, `ui_holds.py`, `ui_i18n.py` and `desktop_autostart.py`; `ouroboros/server_web.py` answers `/api/ui/config`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/ui/contributions` | What skills add to the interface now: controls, speech providers and offers, with my human's choices about them |
| GET | `/api/ui/config` | The `OUROBOROS_UI_PUBLIC_*` values that whoever runs the server publishes to its pages. They are read once at the start, whichever interface is served, and never cached (CLIENT_CONTRACT §2). |
| GET | `/api/ui/preferences` | Saved preferences of the interface. A page that names the version it holds gets 304 while nothing has changed (CLIENT_CONTRACT §9). If the file cannot be read, the page still gets an answer, and the log gets one warning until it can be read again. |
| POST | `/api/ui/preferences` | Saves the preferences it names and tells the other open pages |
| POST | `/api/ui/holds` | A page names the skill code or app card it did not start because the last page that started it never came through. The host writes that once, as a System row in the room that owns the item. |
| GET | `/api/ui/i18n` | The language of the interface and the saved translations. It never makes a translation. |
| POST | `/api/ui/i18n/language` | Sets the language of the installation (`OUROBOROS_UI_LANGUAGE`) and tells every open page (`ui_language_changed`). It takes a tag, a name or a description; a name the host does not know costs one call of the Light model. |
| POST | `/api/ui/i18n/missing` | A page reports phrases without a translation, and they are translated in the background |
| POST | `/api/ui/i18n/import` | Replaces the imported translations by a file |
| GET | `/api/ui/i18n/export` | The translations of one language as a file; English has none and answers 404 |
| POST | `/api/ui/i18n/regenerate` | Drops the translations a model made and has them made again in the background. My human's own words and imported ones stay. |
| GET | `/api/desktop/autostart` | Whether the app starts when my human signs in to the computer |
| POST | `/api/desktop/autostart` | Changes that in the operating system itself; no setting repeats it, and the owner audit log records it (`owner_audit`) |
| GET | `/api/desktop/background` | Whether I keep running when the window is closed |
| POST | `/api/desktop/background` | Saves that choice as `OUROBOROS_DESKTOP_KEEP_RUNNING` and in the owner audit log |

### Routes: skills, widgets and skill sources

§13 tells what each gate of a skill proves. Every action that changes an installed skill waits in one queue, so two of them never work on the same files at once; `GET /api/skills/lifecycle-queue` shows it. The handlers are in `ouroboros/gateway/extensions.py`, `widgets.py`, `widget_assets.py`, `contributions.py`, `marketplace.py`, `skill_sources.py`, `skill_my_skills.py`, `skill_publish.py` and `sign_in.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/extensions` | Every installed skill with its review, its grants and what of it is live. Fetches nothing. |
| GET | `/api/extensions/{skill}/manifest` | The manifest of one skill |
| GET | `/api/extensions/{skill}/module/{entry:path}` | One reviewed `.js` or `.mjs` file of a live widget, from the text captured when the widget was registered. Any origin may load it (`Access-Control-Allow-Origin: *`), because the frame of a widget has no origin of its own. |
| GET | `/api/extensions/{skill}/ui/{revision}/{path:path}` | One captured file of a skill's page module, for the live revision only |
| GET | `/api/extensions/{skill}/settings_section` | The fields a skill adds to Settings |
| ANY | `/api/extensions/{skill}/{rest:path}` | A route of the skill itself (§13). A page that names a replaced generation of the skill gets 409. |
| GET | `/api/widgets` | Passive. The live widgets and the cards pinned beside them; never cached (`Cache-Control: no-store`) |
| POST | `/api/widgets/fault` | A page reports that a widget failed. The size and the number of such rows are limited. |
| GET | `/api/widget-bridge.js` | The script through which a widget's own page talks to the page around it. It is public and gives no right. |
| POST | `/api/widgets/asset-leases` | The page around a widget opens a lease: an address under which the frame reads the widget's files, or the reading routes of its own skill, without my human's session. A lease for routes can be opened again under its old token, a lease for files cannot. |
| POST | `/api/widgets/asset-leases/{op}` | Renews or revokes a lease |
| GET | `/api/skills/daemons` | The companion processes of skills and their state |
| GET | `/api/skills/lifecycle-queue` | What the queue is doing and has done last |
| POST | `/api/skills/{skill}/toggle` | Switches a skill on, if its review, grants and packages allow it, or off |
| POST | `/api/skills/{skill}/delete` | Deletes the local files of one skill |
| POST | `/api/skills/{skill}/uninstall` | Removes a skill that was installed from a source |
| POST | `/api/skills/{skill}/update` | Updates it from its source by replacing its files, keeping them or merging. Replacing answers with the started job, the other two when they are done. |
| POST | `/api/skills/{skill}/review` | Starts a review of the skill's current files or joins the one that runs. Given a stopped review, it lets only the stopped reviewers go on, over the files recorded then. |
| GET | `/api/skills/{skill}/review-history/{job_id}` | One finished review, for its row in the chat. It comes from the review ledger, and for a review older than the ledger from the end of `review_history.jsonl`. |
| POST | `/api/owner/skills/{skill}/attest-review` | My human accepts the skill instead of a review by models. The checks that need no model still run and can refuse. |
| POST | `/api/skills/{skill}/grants` | Grants what the current manifest asks for and nothing else |
| GET | `/api/skills/{skill}/mcp-connect` | Passive. Shows what connecting the MCP server of a skill would change |
| POST | `/api/skills/{skill}/mcp-connect` | Connects it after one confirmation of that preview |
| POST | `/api/skills/{skill}/reconcile` | Checks again whether an installed skill may load |
| POST | `/api/skills/{skill}/publish-preflight` | Says whether the skill can be published and where it would go. Changes nothing. |
| POST | `/api/skills/{skill}/publication/clear` | Forgets the local note of a publication; the pull request and the files stay |
| GET | `/api/marketplace/clawhub/search` | Searches the ClawHub registry over the network |
| GET | `/api/marketplace/clawhub/info/{slug:path}` | One skill of that registry |
| GET | `/api/marketplace/clawhub/preview/{slug:path}` | Its files, before an install |
| GET | `/api/marketplace/clawhub/installed` | The skills installed from it |
| GET | `/api/marketplace/ouroboroshub/installed` | The skills installed from the hub, in a frozen form for older clients |
| POST | `/api/marketplace/clawhub/install` | Installs a skill of that registry |
| POST | `/api/marketplace/clawhub/update/{name}` | Updates it |
| POST | `/api/marketplace/clawhub/uninstall/{name}` | Removes it |
| GET | `/api/skill-sources` | The sources of skills and the trust each has |
| POST | `/api/skill-sources` | Adds a source. The address is read once before it is saved, and a repository is then fetched in the background. |
| POST | `/api/skill-sources/my-skills` | Makes a GitHub repository of my human's a source, creating it if needed |
| POST | `/api/skill-sources/probe` | Looks at an address and saves nothing |
| POST | `/api/skill-sources/{source_id}` | Changes a source or its trust; skills installed from it stay as they are |
| POST | `/api/skill-sources/{source_id}/remove` | Removes a source; its installed skills go on working |
| POST | `/api/skill-sources/{source_id}/refresh` | Starts a fetch in the background and answers at once |
| GET | `/api/skill-catalog` | What all sources offer, from the local copy. An old copy, or `refresh=1`, starts a fetch in the background. |
| GET | `/api/skill-catalog/search` | Searches it. ClawHub needs the network, and its failure is reported beside the other results. |
| GET | `/api/skill-catalog/item/{source_id}/{name}` | One offered skill in detail |
| POST | `/api/skill-catalog/install` | Installs one and answers with the started job |
| POST | `/api/sign-in` | One step of a skill's sign-in to a service (§13) |
| GET | `/api/sign-in/status` | Passive. The accounts that are signed in. If the saved record cannot be read, it answers 503 and never an empty list (§13). |
### Routes: the engine, its accounts and remote engines

The engine, Claudexor, carries delegated runs and owns the accounts they use. A page that only looks must not start it, so every GET here is passive. These routes pass on what the engine answers, its refusals included, and never show the token with which the server speaks to it. The handlers are in `ouroboros/gateway/claudexor_accounts.py`, `claudexor_quota.py`, `claudexor_credits.py`, `harness_maintenance.py` and `engine_connections.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/claudexor/status` | Whether the engine runs, why it last ended and how much memory it takes (`last_exit`, `memory`, §9), its accounts, and what is known of the models each can use (§3.2). It never wakes the engine. |
| POST | `/api/claudexor/wake` | Starts the engine if it does not run, then answers like the status |
| GET | `/api/claudexor/restart` | Shows which runs a restart would end (§3.2) |
| POST | `/api/claudexor/restart` | Stops the engine with every run on it, also runs of other programs, then starts it. It needs the `token` of that preview; if the runs have changed since, nothing is stopped and a fresh preview comes back. 200 with `restart.serving: false` means that the engine stopped and did not start. |
| POST | `/api/claudexor/quota/refresh` | Reads the quota of one account, or of all, afresh from the vendor. A request made while the same one is under way joins it (§3.2). |
| POST | `/api/claudexor/account-resets` | Spends one saved limit reset of exactly the account it names (§3.2). The same `Idempotency-Key` with the same body gets the same receipt, so a lost reply never costs a second reset. |
| GET | `/api/claudexor/account-resets/{operation_id}` | The receipt of that reset (§3.2) |
| GET | `/api/owner/claudexor/account-credits` | Whether an account may go on with paid credits after its subscription limit, read from a running engine only (CLIENT_CONTRACT §13) |
| PATCH | `/api/owner/claudexor/account-credits` | My human gives or withdraws that consent for the revision shown. After a lost reply the page reads it again instead of repeating the change. |
| GET | `/api/claudexor/maintenance/harnesses` | The agent programs the engine runs: the version in use, the newest one, what can be done and the last receipt. `checkLatest` is the one exception to passive here: it asks the vendors over HTTPS. |
| POST | `/api/claudexor/maintenance/operations` | Installs the latest or an exact version of one of them and answers 202 with a handle. The same `Idempotency-Key` with the same body joins the same operation, so both are kept until the outcome is known. A refusal speaks for its own attempt only (§6). |
| GET | `/api/claudexor/maintenance/operations/{operation_id}` | What the engine has recorded of that operation |
| POST | `/api/claudexor/maintenance/operations/{operation_id}/cancel` | Asks the engine to cancel it. The acknowledgement does not prove that it has ended. |
| POST | `/api/claudexor/login` | Begins to sign an account in. Every call may begin another sign-in, so it is not repeated blindly. |
| GET | `/api/claudexor/login/{job_id}` | How that sign-in stands, with the code to enter at the vendor if there is one |
| DELETE | `/api/claudexor/login/{job_id}` | Cancels it |
| POST | `/api/claudexor/login/{job_id}/input` | Passes on what my human typed for it |
| POST | `/api/claudexor/login/{job_id}/reconcile` | Settles whether a sign-in whose end is unclear has really ended |
| DELETE | `/api/claudexor/credential-profiles/{harness}/{profile_id}` | Removes one account from the engine |
| PATCH | `/api/claudexor/credential-profiles/{harness}/{profile_id}` | Switches one account on or off |
| GET | `/api/engine-connections` | The saved engines on other computers and how each was last seen. It contacts none of them. |
| GET | `/api/engine-connections/ssh-hosts` | The host names in the SSH configuration of this computer |
| POST | `/api/engine-connections/{name}/check` | Looks whether that engine runs, through the open tunnel or over SSH. It never starts one. |
| POST | `/api/engine-connections/{name}/disconnect` | Closes the tunnel at this end; the engine and its runs go on |
| GET | `/api/engine-connections/{name}/catalog` | What that engine offers, through a tunnel that is already open. Without one the answer is `offline`, not an empty list. |
| POST | `/api/engine-connections/{name}/test-session` | Runs one tiny read-only session there. It is a real run: it can use up subscription quota, and an engine that can refuse a second start of the same run guards it like any other (§6). |
| POST | `/api/engine-connections/{name}/preflight` | Reads what an install there would meet: the folder, the user and the exact build. It installs nothing there; a missing Claudexor command on this computer may be prepared first. |
| POST | `/api/engine-connections/{name}/install` | After my human's press for the build shown (its digest), Claudexor installs itself there without `sudo` and starts nothing |
| POST | `/api/engine-connections/{name}/silent-period` | How long a new session there goes on by itself when this computer falls silent, saved for the engine that was shown and is trusted (CLIENT_CONTRACT §13) |
| POST | `/api/remote-sessions/{invocation}/permission` | The same choice for one running session, set at once. It is refused while a Stop or Panic is still owed there. |
| POST | `/api/remote-sessions/{invocation}/release-copy` | Lets go of the files held for one remote session, so that its copy there can be removed |
| GET | `/api/update/remote-impact` | What an update, a Restore or a Replace would do to the connected computers, for the page that asks my human to confirm it |

### Routes: places, letters and linked installations

§12.1 explains places, circles and links. A linked Ouroboros reaches only the letter routes, with the key of its link, and `introduce`, with a one-time invitation. Every other route here is for my human, and a link's key does not open it. The handlers are in `ouroboros/gateway/places_api.py` and `peer_letters_api.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/places` | The connected places, the circles and the connectors that could add a place |
| POST | `/api/places` | Connects a place through an installed connector; a place that is connected already is refused by name |
| POST | `/api/places/{place_id}` | Changes my human's choices for one place, all or none |
| GET | `/api/places/{place_id}/rooms` | The rooms of a place from which something has arrived (§12.1) |
| DELETE | `/api/places/{place_id}` | Disconnects a place and keeps the history of its rooms |
| POST | `/api/circles` | Adds a circle |
| POST | `/api/circles/{circle_id}` | Renames or rewords it |
| DELETE | `/api/circles/{circle_id}` | Deletes it. Its places stay connected and leave the circle. |
| POST | `/api/letters` | Takes a letter from a linked Ouroboros: work to do, an answer to a letter of mine, or a message. One letter id has one outcome, so after a 503 the same letter is sent again (§12.1). |
| GET | `/api/letters/{letter_id}` | How that letter stands, with a question addressed to its sender |
| GET | `/api/letters/{letter_id}/state` | Its state alone, which a sender reads back after a Stop, also while the link is paused |
| GET | `/api/letters/{letter_id}/result` | Its result once it is done; until then 409 |
| POST | `/api/letters/{letter_id}/cancel` | The sender stops the work its letter began, with its helpers. It cannot stop work of my human. |
| POST | `/api/peer-links/invite` | Makes a one-time invitation for another Ouroboros (§12.1) |
| POST | `/api/peer-links/accept` | Shows or accepts an invitation that my human received |
| POST | `/api/peer-links/connect-ssh` | Does both ends of the introduction over SSH |
| POST | `/api/peer-links/introduce` | The other side's half of an introduction, admitted by the token of the invitation |
| GET | `/api/peer-links/door` | Where the encrypted door for letters listens, if one runs |
| GET | `/api/peer-links/{link_id}` | How the pairing of one link stands |
| POST | `/api/peer-links/{link_id}/remote-code` | Reads the code of the other side, for a link made over SSH |
| POST | `/api/peer-links/{link_id}/confirm` | My human confirms that both sides show the same code |
| POST | `/api/peer-links/{link_id}/revoke` | Ends the link on this side first, then tries to end it on the other |
| POST | `/api/peer-links/{link_id}/reconnect` | Wakes the connection of a link again |

### Routes: Windows hosting

These routes prepare a Windows computer to be reached from others (§12.1, CLIENT_CONTRACT §11). They exist on every platform, but elsewhere the status answers `supported: false` and every change is refused with 501. A change is made only after my human approved its **preview**: the server's own description of that one change. The approval is given in the desktop app on that computer and is used up by the change. For my human's own keys and passkeys it can also be given from another device with a passkey, but the first passkey needs the desktop app. The handlers are in `ouroboros/gateway/win_hosting.py` and `win_hosting_passkeys.py`; each change is written to the owner audit log (`owner_audit`).

| Method | Path | What it does |
|---|---|---|
| GET | `/api/windows-hosting/status` | Passive. What is ready, what is missing and what is under way |
| POST | `/api/windows-hosting/preview` | Describes one change and changes nothing. `remote` asks for a preview that a passkey can approve. |
| GET | `/api/windows-hosting/preview/{preview_id}` | Whether that preview has been approved |
| POST | `/api/windows-hosting/enable` | Switches hosting on or off |
| POST | `/api/windows-hosting/setup` | Sets the computer up. It answers 202, and Windows asks once for administrator rights. |
| POST | `/api/windows-hosting/undo` | Reverses the recorded setup; answers 202 |
| POST | `/api/windows-hosting/authorize-key` | Lets one public key in; 202 if the account is an administrator, because Windows must ask first |
| POST | `/api/windows-hosting/revoke-key` | Removes one key that I added |
| POST | `/api/windows-hosting/commands` | Gives the same setup as commands to copy. Changes nothing. |
| GET | `/api/windows-hosting/passkeys` | The passkeys that can approve changes of own keys and passkeys |
| POST | `/api/windows-hosting/passkeys/register/begin` | Begins to register a passkey for the `https` address of the page |
| POST | `/api/windows-hosting/passkeys/register/finish` | Ends the registration. The passkey approves nothing until it has been added. |
| POST | `/api/windows-hosting/passkeys/add` | Adds a registered passkey after its approved preview |
| POST | `/api/windows-hosting/passkeys/remove` | Removes one or all, and withdraws approvals they gave that are still unused |
| POST | `/api/windows-hosting/passkeys/approve/begin` | Begins to approve a `remote` preview with a passkey |
| POST | `/api/windows-hosting/passkeys/approve/finish` | Ends it. The device must have checked the person, and the counter of the passkey must not have gone back (python-fido2). |

### Routes: works, decisions, cards and schedules

§5 and §6 tell what happens to a work; here are the calls behind its buttons. A press is known by an id that the page keeps (`stop_action_id`, `action_nonce`, `request_id`), so sending it again joins the same press. Resume is the exception: a repeat is refused. The handlers are in `ouroboros/gateway/tasks.py` and beside it `task_events.py`, `task_reviews.py`, `task_archive.py`, `task_model.py`, `task_hurry.py`, `task_pause.py`, `task_continue.py`, `task_owner_keep.py`, `task_decision.py`, `card_decision.py`, `secret_decision.py`, `cards.py`, `schedules.py`, `call_ws.py` and `control.py`.

| Method | Path | What it does |
|---|---|---|
| POST | `/api/tasks` | Starts a task for a program that has no chat. Its `task_id` names the request: when the answer is 503 `unconfirmed`, ask for that id and never send the same work under a new one. |
| GET | `/api/tasks` | A page of tasks beside the queue. `queue_only=1` gives the queue alone, which is what a screen that polls needs. |
| GET | `/api/tasks/{task_id}` | One task in detail. `review_wait=<id>` asks only about that wait for reviewers and does not load the rest (CLIENT_CONTRACT §7). |
| GET | `/api/tasks/{task_id}/reviews` | The saved reviews of the task, page by page, with a mark where a record cannot be read |
| GET | `/api/tasks/{task_id}/reviews/skill/{job_id}` | One saved skill review of the task as text |
| GET | `/api/tasks/{task_id}/reviews/{record_id}/{seat_id}` | The saved words of one reviewer, chosen by their checksum and never by a path |
| GET | `/api/tasks/{task_id}/events` | The events of a task as a stream, continued from a number (`cursor`) |
| POST | `/api/tasks/{task_id}/events` | The same, continued from the full cursor of the last event handled. It changes nothing (§3.1). |
| GET | `/api/tasks/{task_id}/artifacts/{name}` | One file that belongs to the task, from its own store or from that of its helper. The path is opened without following links (relative handles on Windows), and the right to read is checked before the store of a helper is looked at. An SVG is shown in a sandbox and a web page or XML file is offered only as a download, so neither can act as a page of mine (`gateway/task_archive.py`). |
| POST | `/api/tasks/{task_id}/cancel` | Stop (§5). 202 means that the Stop is saved and the work has not ended yet. |
| POST | `/api/tasks/{task_id}/hurry` | Asks a running task to finish soon, without words in the chat (§5) |
| POST | `/api/tasks/{task_id}/model` | Changes the main model of one work: set it, follow the room again, return to the earlier one, wait for it or keep the present one. It can also change the processing tier alone (`ouroboros/gateway/task_model.py`). |
| POST | `/api/tasks/{task_id}/pause` | Pauses a work with its helpers (§6) |
| POST | `/api/tasks/{task_id}/continue` | Starts a successor to a work that ended unfinished (§6). A timeout is not a refusal: repeat it with the same `action_nonce`. |
| POST | `/api/tasks/{task_id}/resume` | Lets a paused work go on under the same id. If the answer is lost, read the task before anything else (CLIENT_CONTRACT §8). |
| POST | `/api/tasks/{task_id}/owner-keep` | Keeps or releases the files of exactly this task (`OwnerKeepRequest`) |
| POST | `/api/call/open` | Begins a live call as a turn of the room, or joins the one that runs, while Calls (beta) is on (§13.1) |
| POST | `/api/decisions` | My human's answer to a question or a press on a card. The answer is saved apart from what is done with it (§5), and a press keeps apart what was chosen, what a field held and what was typed anew ([CLIENT_CONTRACT](../CLIENT_CONTRACT.md) §7). |
| POST | `/api/decisions/secret` | The form in which my human gives a skill's secret. The value goes to Settings and nowhere else. |
| GET | `/api/cards/{card_id}` | The present body and presses of a living card |
| GET | `/api/cards/{card_id}/app` | The HTML of a card's app as plain text for a sandboxed frame. It is never served as a page (`text/plain`, `nosniff`, `no-store`). |
| POST | `/api/cards/{card_id}/pin` | Keeps a component card on Widgets |
| DELETE | `/api/cards/{card_id}/pin` | Takes it off |
| GET | `/api/schedules` | The scheduled tasks |
| POST | `/api/schedules` | Adds or changes one |
| POST | `/api/schedules/{schedule_id}/action` | Pauses, starts or restores one by a named action with a reason. Only here can a schedule of mine become my human's (`make_owner`, §5). |
| DELETE | `/api/schedules/{schedule_id}` | Deletes one |
| POST | `/api/command` | A command such as `/restart`, or a note that a program leaves for a room under its own name. All but Panic are queued, so 200 means accepted and not done. Panic is never queued: `persisted: true` says that it is saved for the next start as well. |
### Routes: Projects and conversations

A Project is a room with a folder and works of its own (§3.1), and every conversation is read by the number of its chat. The handlers are in `ouroboros/gateway/projects.py`, `history.py`, `chat_receipts.py`, `chat_archive.py`, `chat_search.py` and `recall.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/projects` | Lists Projects or finds one. A registry that cannot be read is an error and never an empty list (CLIENT_CONTRACT §6). |
| POST | `/api/projects` | Creates a Project: with a new folder, a folder on this computer or a cloned repository |
| POST | `/api/projects/from-task` | Turns a work into a Project, or finds the one it already has |
| POST | `/api/projects/{project_id}/update` | Changes the name, the pin or whether the room is closed |
| POST | `/api/projects/{project_id}/delete` | Begins to delete a Project: no new work is admitted, what runs is stopped, and the room is marked deleted. The conversation, the folder and my memory stay. |
| GET | `/api/projects/{project_id}/folder` | Inspects the folder of one Project now, with Git inside its execution environment when the folder is mapped there. It is too dear to repeat for display (DEPLOYMENT "Execution domain"). |
| POST | `/api/projects/{project_id}/folder` | Changes that folder |
| GET | `/api/fs/dirs` | Lists folders of the server and says which are Git repositories, so that a page can choose a folder for a Project also from another device (CLIENT_CONTRACT §6) |
| GET | `/api/chat/history` | The saved rows of one room, a page at a time |
| GET | `/api/chat/receipts` | Which rows shown before they were saved are saved now, and under which address (`gateway/chat_receipts.py`, `ChatReceiptsResponse`, CLIENT_CONTRACT §5) |
| GET | `/api/chat/archive` | The older rooms as saved evidence shows them, while Main's history cannot be read because the registry of Projects is unreadable |
| GET | `/api/chat/search` | Saved messages of one room in which the words may stand, newest first; the page decides which really match |
| GET | `/api/recall` | Lets a program on this computer find old conversations by words, in every room, without waking me. Only a direct connection from this computer is served, whatever the network password (CLIENT_CONTRACT §5). |

### Routes: files and uploads

The Files page and its routes work inside one chosen folder, its root. A path is resolved before it is used. A link that leads to another place inside the root works like the thing itself. A link that leads outside is listed (`is_symlink: true`), but it is never read, written, downloaded, deleted or followed further. If no usable root is set, a page on this computer gets the home folder, while a page from the network gets nothing, because nobody chose to show it that much.

A file that was sent into a chat is another matter. It lies in `data/uploads` and is opened by its number (`?upload=<id>`, `chat_uploads.open_upload`), so an old conversation keeps its files when the root changes or is gone.

The handlers are in `ouroboros/gateway/files.py`. §11 names the test that keeps these routes and their list equal (`file_browser_routes()`).

| Method | Path | What it does |
|---|---|---|
| GET | `/api/files/list` | One folder |
| GET | `/api/files/read` | A text file for the editor |
| GET | `/api/files/content` | A file for showing it, such as a picture |
| GET | `/api/files/download` | A file for saving it. With `upload` it opens a file sent into a chat instead, whatever the root. |
| POST | `/api/files/upload` | Puts a file into a folder; a name that is taken gives 409 |
| POST | `/api/files/mkdir` | Makes a folder |
| POST | `/api/files/write` | Saves a text file |
| POST | `/api/files/delete` | Deletes a file or folder |
| POST | `/api/files/transfer` | Copies or moves one |
| POST | `/api/chat/upload` | Takes a file that a message is about to carry |
| DELETE | `/api/chat/upload` | Takes back such a file before a message has claimed it. A file that a message has claimed gives 409, one that is not there 404. |

### Routes: updates, money, disk and logs

Looking never changes the installation: update status, storage and services are read as they were last recorded, and a separate call fetches or measures. The handlers are in `ouroboros/gateway/control.py`, `history.py`, `storage.py`, `kept_services.py` and `logs.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/update/status` | Passive. What is known of my version and of a newer one, with the letter about it if one has been written. When my checkout is not in a state to be updated, that refusal comes before anything about an update (§8). |
| POST | `/api/update/check` | Fetches and looks for a newer version. The check in the background every 6 hours is separate and goes on as before (§5). |
| POST | `/api/update/preflight` | Tries the merge in a separate copy and says which way it can go |
| POST | `/api/update/description` | Has me write what the update brings, as one ordinary task |
| POST | `/api/update/apply` | Applies exactly the plan that was shown |
| GET | `/api/git/log` | The commits and releases Recovery offers, read from the checkout that has been verified as mine (§8) |
| POST | `/api/git/rollback` | Restores a chosen version and restarts. It takes the Git lock and proves the checkout before it stops any work, so a refusal stops nothing (§8). |
| POST | `/api/git/promote` | Moves the stable branch to my present commit, under the same lock as an update (§8) |
| GET | `/api/reset` | How a reset of all data stands (CLIENT_CONTRACT §15) |
| POST | `/api/reset/v1` | Begins that reset after my human's confirmation (CLIENT_CONTRACT §15) |
| POST | `/api/reset` | The older form, always refused |
| GET | `/api/evolution-data` | The history of my versions, from the saved copy; new tags or `force` start one measurement in the background |
| GET | `/api/cost-breakdown` | What was spent, for a chosen period, with the provider preferences of routes (`route_preferences`), which come even when nothing was spent. If the ledger cannot be read, the answer is 503 and the spend is unknown, not zero (CLIENT_CONTRACT §15). |
| GET | `/api/storage` | Passive. The last count of what fills the disk and the free space now. `count` names the count a page already holds, which is then left out. |
| POST | `/api/storage/measure` | Starts a full count in a separate process or joins the running one |
| POST | `/api/storage/measure/cancel` | Ends the running count and keeps the last finished one |
| POST | `/api/storage/free/preview` | Lists what could be removed now, without sizes. Removes nothing. |
| POST | `/api/storage/free/measure` | Measures the sizes of that list and nothing else (`StorageFreeMeasureRequest`) |
| GET | `/api/storage/free/items` | One page of the list: what can go, what stays and why, what my human must decide by hand, and what became of each (`StorageFreeItemsResponse`) |
| POST | `/api/storage/free` | Removes exactly the items, groups or hand-picked files that were shown. Hand-picked ones need `accept_loss: true` and the `version` of the list. 202 can still carry a refusal: read `started` and `reason` (`StorageFreeRequest`). |
| POST | `/api/storage/free/cancel` | Asks the removal to stop. `free.stop` tells when it has; what is gone does not come back (`StorageFreeCancelRequest`). |
| GET | `/api/services/kept` | What tasks left running, read now (`KeptServicesResponse`, §9) |
| POST | `/api/services/kept/{launch_id}/stop` | Stops one of them, with a reason, and says what a fresh look found afterwards |
| GET | `/api/logs/{name}` | The last rows of one log |
| GET | `/api/logs/{name}/raw` | One saved row of it in full |

### Routes: the local model and MCP servers

An MCP server is a program that offers me tools. Looking at its state, listing its tools and signing in to it are separate calls, because a server can accept a sign-in and still fail to list its tools. The handlers are in `ouroboros/gateway/models.py` and `mcp.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/local-model/status` | How the local model stands |
| POST | `/api/local-model/start` | Starts it. The request stays open while a model is downloaded. |
| POST | `/api/local-model/stop` | Stops it, and an installation of its program as well |
| POST | `/api/local-model/test` | Asks it for two short answers |
| POST | `/api/local-model/install-runtime` | Installs the program it needs, `llama-cpp-python`. Where there is none, it installs the version my checks run against (`VERIFIED_RUNTIME_VERSION`, `local_model_launch`). Where there is one, it goes to the newest, which no check of mine has covered, so Settings asks my human first. |
| GET | `/api/mcp/status` | Passive. Each server and what is known of it |
| POST | `/api/mcp/refresh` | Asks one server or all for their tools and offers me the result |
| POST | `/api/mcp/sign-in` | One step of a sign-in: begin, complete or sign out. After a completed sign-in it also lists the tools; if that fails, the sign-in still holds and `listing` tells why. |
| POST | `/api/mcp/test` | Tries a saved server or an unsaved draft and offers me nothing. A saved server that asks for a sign-in is remembered as such. |
| POST | `/api/mcp/import/preview` | Turns the pasted configuration of another program into drafts. Saves nothing. |
| GET | `/auth/mcp-client.json` | The public document that tells an MCP server which client is signing in. It exists only while `OUROBOROS_MCP_PUBLIC_BASE` names my public address (§7); otherwise 404. |

### Routes for skills: the Host Service

A skill's own process speaks to me through a second listener on this computer, never through the routes above (§12). It signs every call with the token the host gave it, and the token names the skill, so a skill cannot speak for another. A disabled skill, a skill changed since its review and a missing grant are refused before anything is written. "Grant" in the table is the permission the skill's manifest must ask for and my human must have given. The handlers are in `ouroboros/gateway/host_service.py` and its neighbours `host_service_places.py`, `host_call.py`, `host_sign_in.py`, `host_late_result.py`, `host_notify.py`, `host_project_notice.py` and `host_telegram_feed.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/identity` | My name and description, and the versions of what this service can do |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/tools/schemas` | The descriptions of my tools |
| WS | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/events` | Host events of the topics the skill was granted |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/ui/ws-message` | Sends a message to the skill's own part of the interface. The manifest must name `ws_handler`; the host puts the skill's name on the message. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/ui/language` | Grant `inject_chat`. Sets the language of the interface, through the same writer as the page does (`ui_i18n.choose_language`). |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/allocate-internal` | Grant `inject_chat`. Gives the skill the number of a chat of its own that my human does not see. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/inject` | Grant `inject_chat`. Brings me a message as my human's. |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/operations/{operation_ref:path}` | Grant `inject_chat`. What became of one message the same skill brought, from waiting to its end. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/cancel` | Grant `inject_chat`. Asks to stop the work that such a message began, and says whether it was stopped, had already ended or could not be confirmed. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/decision` | Grant `inject_chat`. Passes on my human's answer to a question, through the same code as `POST /api/decisions` (`task_decision.answer_decision`). Only the bundled Telegram bridge can also attach a file from the reply, or ask what the earlier answer was (`rejoin_decision`). |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/call/open` | Grant `call_peer`. Joins a call that is under way. To begin a new call from a place it needs `presence` as well (§12.1). |
| WS | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/call/{call_id}/peer` | Grant `call_peer`. The sound and pictures of a meeting the skill has joined (§12.1). |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/place` | Grant `presence`. How a place of this connector stands. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/place` | Grant `presence`. Checks again whether a private chat may be reached. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/turn` | Grant `presence`. Brings me something that happened in a place. It is recorded before anything decides whether I wake for it. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/delivery` | Grant `presence`. Tells me whether my answer arrived in the place. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/history` | Grant `presence`. Brings in older messages of a place. None of them wakes me. |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/work/{work_ref}` | Grant `presence`. How the work that a message from the place began stands. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/work/{work_ref}` | The same, and the skill says what still waits in its own sending queue; I keep that with its time. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/late_result` | Brings the result of a call of mine that outlived the tool that made it. The call must be on record. It needs the grant `presence`, except for a built-in skill that is unmodified and has no place (§12). |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/sign-in/accounts` | The accounts signed in for the services this skill declares (§13) |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/sign-in/token` | A short-lived access token for one of its accounts (§13) |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/sign-in/handover` | Hands over sign-ins that the skill held before the host kept them, or reads the receipt of such a handover (§13) |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/notify` | Grant `notify_owner`. Leaves my human one signed line, a System row of the kind `skill_notice`. No turn of mine begins. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/project-notice` | Grant `project_notice`. Leaves one signed System row in the Project it names; with `null` it goes to Main and needs `notify_owner`. The skill's key keeps a repeat from writing a second row. |
| ANY | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/telegram/feed/{operation}` | Grant `presence`, and only for the Official `telegram-bot` connector. Lets it use my human's own bot, which the bundled bridge runs, without seeing the bot's token (`host_telegram_feed.py`, `telegram_owner_bot.py`). |

### What `GET /api/state` tells

The interface asks `GET /api/state` again and again to show what goes on. The answer holds the open questions (`current_questions`), what needs my human now (`main_attention`), the works and their rooms (`works`, `rooms`) and the works that are active in a chat (`active_chat_activities`). That last list counts roots, so a helper is not one more activity. When something could not be read, the answer names the gap and does not call its list complete, so a work that is missing from it may still be running (§3.1).

Reading the state searches no conversation and changes no work. An answer to a question goes to `POST /api/decisions`, and Stop, Pause and the rest go to the routes of the task.

Many pages can ask at once, so `ouroboros/gateway/state_publication.py` builds the answer once and gives it to all of them until one of its sources has a new revision. Some things change without any save, and it looks at them as well: a paused work whose deadline passes, a task that waits for a busy folder, and the models which the routers of skills offer. That is why a new router shows up in the interface although nobody saved Settings.

Reads that may wait for a disk, such as this one, the update status, the end of a log and the list of schedules, run in a thread of their own. A slow disk then holds up neither other pages nor a Panic.

### WebSocket protocol

`/ws` carries live events to a page and messages from it. It has no replay: a page that was away reads `GET /api/state`, the history of its rooms and the routes of its tasks (CLIENT_CONTRACT §5).

`ouroboros/gateway/ws.py` takes JSON objects of three kinds: `chat` with words or files, `command` with a command, and messages for skills under names of their own.

A page sets up everything that listens before it opens the socket for the first time, and it does not wait for a reading of the state. Until such a reading has told it which Projects exist, the stamp `project_thread` on a frame keeps the rows of Projects out of Main. Each frame the page accepts is announced inside it twice, first as `message` and then under its own type; frames for widgets are no exception.

### WebSocket chat

**From Send to safe.** My human presses Send. In one step the server saves the message as a row of the conversation and notes that it still has to be handed to me. Then it hands it over, and then it sends the message back to the pages as an echo. An echoed message is therefore saved. If the program ends between saving and handing over, nothing is lost, because the next start hands the message over once. If the handing over had already begun, nobody repeats it: I may have read it, and a second delivery would be a second request. A typed `/restart` is the one message whose echo is tried before it acts, since a restart can close the socket. `supervisor/message_ingress.py` owns all of this, and every way into the chat uses the same `LocalChatBridge.enqueue_local_message`.

The echo and the history say how far a message has come:
- `ingress_pending`: it is saved, and handing it over is still owed. The next start or a repeated send does it once.
- `ingress_dispatched`: it has been handed over in the program that runs now.
- Neither: another run of the program took it, and what became of it is not known.

**Order.** The messages of one socket are accepted one after another, as they came. This happens beside the loop that reads the socket, so Panic and the Restart button get through while a message waits for a slow disk (§5 "Bridge intake"). When a page disconnects, what it had sent is still saved and handed over.

**Sending again.** The page gives each message an id, `client_message_id`. The same id with the same words, the same files in the same order and the same quote joins the message that is already saved. With anything else it is refused, or one message would replace another under an old name. If the history cannot be read, nothing is claimed and nothing is written. A refusal comes back as a System frame `initialization_notice`, which names the message and tells whether its id, its quote or a file was the reason, or whether I am still starting.

**While the socket is down.** The page keeps up to 100 frames in its memory and sends them when the socket opens (`web/modules/ws.js`). If there are more, the oldest is dropped and its bubble says so; a reload drops them all. A message with files does not wait there (`queue: false`). If it cannot be sent, the page asks the server to delete the files it had just uploaded. Files that the server has already claimed for a message stay, even if saving that message then failed.

**When the outcome is unknown.** For each message that is not confirmed the tab keeps a copy with its id, its quote and the names of its files, not their bytes (`web/modules/chat_attachments.js`). Commands are not kept this way, since a late command could do harm. The copy goes when the message is known to be handed over. After a break the bubble offers **Send again**, which repeats the same id, and **Discard**, which forgets the copy. A message that an earlier run of the program took offers only **Send as new**. If the composer is empty, that puts the words back into it, and the quote as well if it was a selected passage or a part of a letter. My human reads them there and sends them or not.

**Files of a message.** The server accepts only plain names of files in `data/uploads`. It records the size and the SHA-256 of each when it accepts the message, and a worker compares both again before it uses the file, so bytes that were exchanged in between are refused. A model sees pictures only from the copies checked in this way.

**Who speaks, and where the answer goes.** A message from the page is always my human's. `chat_id` chooses a room and never makes another person. The server notes on which kind of screen it was written (`client_surface.normalize_client_surface`) and when it arrived (`received_at`), and both stay with the message when it starts a task or corrects a running one. Where the answer goes is decided by the `transport` of the chat and not by the screen.

**Commands.** A `command` goes the same way, but it is not echoed into the conversation, and what it may do and how it ends are not decided in `ws.py`. Restart is carried out by the starting code itself while I am not ready yet. Panic waits for nothing. In the desktop app it goes once through the launcher, and in a browser once over the open socket, past every queue. It is neither kept nor repeated, because a late Panic could stop work that was begun after it (§9). A message counts as a command only if the whole of it is one, such as `/restart` or `/bg stop`. `/panic` also acts when more follows it, unless it goes on as a name or a path (`ouroboros/owner_commands.py`). What the words mean never makes them a command (BIBLE P5).

### Frame addressing

A frame is one message from the server to a page. `WS_MESSAGE_TYPES` in `ouroboros/gateway/contracts.py` lists the types; all but `command` go out, and `GET /api/contract` gives their fields. Progress frames (`ChatOutbound`) may carry extra fields, and one that is missing means "not known" and not "no".

**Which room shows it.** A room shows a frame that has its number in `chat_id` or in `also_rooms`, so one row can stand in two rooms and is still one message. `projects_changed` tells a page the number of a new Project before the page has read the list of Projects. Whether a chat belongs to a Project is looked up in the registry and stamped on the frame as `project_thread`. It is never guessed from the size of the number, because an outside chat, for example in Telegram, can have any number; such a frame carries no stamp. What my human writes on the web in a room other than Main is stamped `room_echo`, which keeps the words from also appearing in Main. The stamp limits what is shown and decides nothing about where the message goes (`mainThreadAccepts` in `web/modules/chat_activity.js`).

The events of a task get their audience when they are made (`supervisor/log_addressing.py`), so it is still right if the task has ended before they are sent. Room `0` means hidden, which is not the same as a missing number.

**Frames that add to something already shown:**
- `chat_row_saved` (`ChatRowSavedOutbound`) gives a bubble that was shown before its row was saved the address of that row, so that it can be quoted. It is not a second message.
- `message_annotation` puts a receipt on a bubble, for example where a message was sent on to. It is saved in a journal of its own and joined to the row when history is read.
- `task_named` gives a card its name, even before the card is there, and creates no card (CLIENT_CONTRACT §5).
- `update_progress_changed` tells a page to read the state of an update again. It does not prove that a start has finished.

**Messages for skills.** Their types begin with a name made from the skill's (`extension_loader.extension_surface_name()`), so a skill can neither imitate a message of mine nor one of another skill. For every message the server finds the skill anew and checks that it is wanted, reviewed, granted, switched on and loaded, because each of these can change while a page stays open. A skill that runs in a process of its own handles the message there. Of those in my process a synchronous handler runs in a thread, and only the asynchronous handler of a trusted skill runs on the server's own loop. A failed handler answers with a `log` frame and never ends the socket. The socket does wait for the handler, though, so a slow one also delays what the same page sends next, Panic included.

**A slow page delays only itself.** Each socket has one queue and one writer for the frames that go to all pages (`ws._Connection`). If a send fails, that socket is given up and `broadcast_partial_failure` is written to the log beside the loop. No record is lost by it, since whoever made the event has saved what must last. Direct replies on a socket, such as a refusal, a skill's reply or the receipt of a Panic, do not go through this queue.

### Reconnect and recovery

When the connection drops, the page keeps what is on it, a draft included, and tries again after growing pauses. It also gives up a connection on which nothing has arrived for 45 seconds, because a dead one can look open; the server sends a sign of life every 15.

**Is this still the right page?** After a reconnect, and while the socket stays closed, the page reads the state and one rule decides (`decideServedPage` in `web/modules/ws.js`, CLIENT_CONTRACT §2, §5):
- My built-in page, while the built-in interface is served, compares the commit of its files (`served_ui.revision`, or `sha` if the server does not send it) with the one it knew. It reloads if the commit has changed or can no longer be told. If there is none and never was, as in an installation without Git, it stays, although its files may be old.
- My built-in page reloads once if a restart switched to a directory or to no interface.
- A page I do not own only connects again, because it looks after its own updates.
- Under an older server that sends no `served_ui`, every page compares `sha` like the first.

A read that fails proves nothing and never reloads the page. If the server answers four times in a row while the socket stays closed, a page that was connected before reloads once in that outage, because the browser's own connection may be stuck. A page that never connected does not, or it would reload forever.

**Is this still the same data?** After a reset, or with another installation behind the same address, the code can be the same and the data different. A page that knows its data profile therefore waits until the new connection has named the same one (`connection_profile`). Only then does it send the messages that waited. If the profile is another, it drops them, says so (`outbound_dropped`) and reloads, even if the code has not changed (`_adoptServingScope`).

**Catching up.** Once connected, a visible room reads its history again and joins it with the rows it already shows; a hidden or covered room does so when it is shown. The server reads in a thread aside, and a reconnect adds no row to the conversation. While the socket is closed, the page takes back what it said about being online and about current spend, because it can no longer know.

No frame is the only record of anything. Chat rows, results of tasks, the queue, Projects, reviews, costs and the state of skills are all saved, and each can be read again.
