# 4. Server API Endpoints

This chapter lists the routes by which the interface, the CLI, my skills and another Ouroboros reach me. `GET /api/contract` gives the message shapes. The socket does not repeat what a page missed; the page reads it again.

### Who is let in

Every request to my server passes one gate before a handler sees it, `NetworkAuthGate` in `ouroboros/server_auth.py`. The gate asks three questions, in this order. 

**Does the request come from a page of another site?** Any page my human has open can make the browser send requests to this computer, even though it cannot read the answers. The browser says where a request comes from in `Origin` and `Sec-Fetch-Site`, so `ouroboros/browser_boundary.py` refuses a foreign one with 403, and a WebSocket with the close code 4403. The check also applies to requests that come from this computer. Display-only files still pass: the interface and setup pages with their static files, the sign-in form, the script for widget frames and the copies of skills' files that the server took when it loaded them. The CLI and other programs send neither header and pass. The check reduces the danger but does not remove it: if the server is reached over plain HTTP and not as `localhost` or under a loopback address, browsers send no such headers with a GET, so a foreign GET looks like one from a program.

**Does it carry the key of a linked Ouroboros?** Another installation of Ouroboros can be linked to mine and send me letters. Its key in `X-Ouroboros-Link` opens the routes under `/api/letters` and nothing else, and a one-time invitation opens only `POST /api/peer-links/introduce`. On this server the key and the invitation count only in a direct connection from this computer; with any other address or a proxy's header the answer is 403. A linked installation on another computer connects to a separate listener, the letters door, which serves only these routes and `POST /api/letters/channel`, which exists only there and so has no row below (§12.1, `PEER_DOOR_ENDPOINTS`).

**Does it know the password?** This question is asked only if my human has set a network password and the request does not come from a loopback address (`127.0.0.1`, `::1`). So a browser on this same computer is asked if it uses the computer's network address. The other way round, a visitor who comes through a program on this computer is not asked: a proxy has to send `X-Forwarded-For`, and the Telegram bridge checks its own session. `OUROBOROS_NETWORK_PASSWORD` in the environment overrides the saved setting; if neither is set, or if the environment has none and the settings file cannot be read, anyone who reaches the port is let in. A browser signs in once and keeps a signed cookie. A program may send the password with each request instead. A request with neither gets 401, and a WebSocket is refused with the code 4401. A browser reports this code and 4403 only as 1006, so a page learns from a request, not from the socket, that it has to sign in. Health, the sign-in page with its files, `/auth/mcp-client.json`, which MCP servers fetch, and the script for widget frames stay open (CLIENT_CONTRACT §3).

A widget's frame has no session. It reads through a **lease**, an address containing a token that opens only the files, or only the skill's own routes, for which it was issued (CLIENT_CONTRACT §11). The gate answers these reads itself and asks none of the three questions, because the token in the address is all they need.

The gate itself answers some addresses that are therefore not in the tables below: `/auth/login`, `/auth/logout`, `/api/widget-assets/…` and `/api/widget-resources/…` (`AUTH_ENDPOINTS` in `ouroboros/gateway/endpoint_index.py`). Skills' processes use another listener, the Host Service, and no page ever receives its tokens or the token of the engine (Claudexor).

### Which interface is served

When the server starts, it decides which interface it serves: the built-in one, one from a directory that `OUROBOROS_UI_DIR` names (§7), or none. It keeps that choice until the next start (`ServedUI` in `ouroboros/server_web.py`). The saved setting may already say something else, so `GET /api/state` reports in `served_ui` what is really served: the source and, for the built-in interface, the commit its files come from. Edits that are not committed do not show in `served_ui`.

That one choice covers `/`, `/static/*`, the setup page `onboarding.html` and the sign-in page `auth/index.html`, so what is served, the mark in the page and `served_ui` cannot disagree. If a directory has no setup or sign-in page of its own, or one that cannot be read, the whole built-in page is served in its place. The server also puts a mark into my built-in page that says it is mine. The mark is added to the reply, never to the file, and a page without it handles its own updates ("Reconnect and recovery").

An interface from a directory can be broken, and my human must still be able to reach setup. So the built-in setup page keeps its own files under `/onboarding/static/`, whatever is served, and `?builtin=1` opens the built-in setup or sign-in page (CLIENT_CONTRACT §2–4). The shared controls that widget authors may use (the author kit, CLIENT_CONTRACT §11) also always come from the built-in interface.

**What a browser may keep.** The main page of the built-in interface names each of its program files by version, `?v=` with 12 hex digits of the file's SHA-256 (`ProgramVersions`); the setup page does not. The page lists the exact address of every `.js` file in an import map, because a module reached under two addresses would run twice. If the version in the address is that of the bytes being sent, the browser may keep the file for a year without asking again (`private, max-age=31536000, immutable`). The server reads the bytes once and checks the version against those same bytes, so a file that changes during the request is never cached under the wrong version. Any other built-in file goes out as `private, no-cache, must-revalidate`: it is requested again each time, and an unchanged one costs only a short 304.

A `.js` or `.mjs` file always goes out as `text/javascript`, whatever the computer's own list of file types says. Some Windows computers list it as plain text; a browser then refuses the script and the page stays empty. The type is part of the version and of the ETag, so a copy that was kept with the wrong type is replaced. For a script a matching date alone is never enough for a 304.

The Telegram Mini App reaches me through the bridge of the Telegram skill, and a phone keeps only what comes from `GET /static/*`. The bridge declares in `X-Ouroboros-Telegram-Static-Versions` that it forwards the caching headers. An older bridge does not, so the page it gets carries no versions; it is still compressed, because every bridge passes the bytes on unchanged. After a session has ended, a phone still has the program files of the built-in interface, but the page itself and every call to the API need the session. The page also keeps some text in the browser's own storage, the newest messages of each room and unsent drafts. It erases the copy of the messages when a read is refused while it is open; if the app was closed at that moment, the copy stays.

**Compression.** `GzipText` compresses the text of a successful GET (200) of 1 KiB or more, for a client that accepts gzip, and makes its ETag weak (`W/…`); if the length is unknown, the size of the first chunk decides. The built-in page is the only HTML page it compresses (`gzip_page`). The sign-in page is excluded, because it repeats the `next` address it was given, and if text from outside is compressed together with a secret, the size of the reply can give the secret away. Event streams, downloads and stored files that are not part of the interface are sent as they are.

### How to read the route tables

Each table row is one method and path and says what the call does. `tests/test_docs_sync.py` compares the rows with the declared list of routes (`HTTP_ENDPOINTS`), the static folders, the Files routes and the Host Service, in both directions: a route without a row fails, and so does a row without a route. `tests/test_gateway_parity.py` compares the declared list with what the router really mounts. Both compare addresses only. The test still passes when a handler's effect has changed, so whoever changes a handler must read its row again.

`ouroboros/gateway/router.py` collects the routes of the interface and the CLI, both WebSockets included, `server.py` adds the page and the static files, and `ouroboros/gateway/host_service.py` builds the routes for skills. For all of these except the routes for skills, the request, the reply and the refusals are declared in `ouroboros/gateway/endpoint_index.py`, and the running server publishes them as `GET /api/contract`. [CLIENT_CONTRACT](../CLIENT_CONTRACT.md) explains how a client should treat the answers.

A **passive** call starts nothing, changes nothing and asks no outside service. An answer of 202 means that the work is recorded or started, not that it is done; where it goes on, a status route says how it ended. The storage routes answer 202 even when they started nothing (`started: false`). `ANY` stands for every method, `WS` for a WebSocket and `STATIC` for a folder of files. Words such as room, work, helper, Main and Project are explained in §10.

### Routes: the page, state and first setup

§2 covers the first start. After an interrupted reset the setup page leads to the main page, and the routes that show, preview or save the setup refuse with 409 `reset_interrupted` until the reset is finished in Settings. The handlers are in `ouroboros/server_web.py` for the page and its files, in `ouroboros/gateway/state.py`, `onboarding.py`, `onboarding_host.py`, `settings.py` (`GET /api/onboarding`), `skill_sources.py` (starter skills), `ws.py` and `call_ws.py`, and in `ouroboros/onboarding_connections.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/` | The interface |
| STATIC | `/static/*` | Files of the interface that is being served |
| STATIC | `/onboarding/static/*` | Files of the built-in setup page, available whichever interface is served |
| STATIC | `/auth/*` | The few public files a sign-in page needs |
| WS | `/ws` | Live events and chat ("WebSocket protocol") |
| WS | `/ws/call/{call_id}` | Sound and pictures of a call that `POST /api/call/open` has admitted (`call_protocol.py`) |
| GET | `/api/health` | Answers 200 as soon as the server listens, even while I am still starting; `boot` says how far the start has come (§2) |
| GET | `/api/contract` | The routes and socket messages of the running server with their shapes, except the static files and the routes for skills |
| GET | `/api/state` | What the interface shows of rooms, works and questions ("What `GET /api/state` tells") |
| GET | `/api/consciousness` | Passive. Background thinking: its status, its spend by cause, the outside conversations it watches ("places") and its recent runs ("wakes"). `switch=on` or `off` previews what that switch would change, and `localized=1` writes the preview in the installation's language. |
| GET | `/onboarding` | The setup page of the served interface, or the built-in one, which `builtin=1` always gives |
| GET | `/api/onboarding` | The setup page, to be shown inside another page. 204 means that a model provider is ready and no setup is needed. |
| GET | `/api/onboarding/bootstrap` | Passive. What a setup page needs to begin |
| POST | `/api/onboarding/complete` | Saves the whole setup in one write or none of it, then starts what it chose, such as installing starter skills. An error can still come after the write, so the next route has to be read before it is repeated. |
| GET | `/api/onboarding/complete` | What became of the attempt named by `attempt`, for a page that lost the reply. `saved: null` means unknown, not that nothing was saved. |
| POST | `/api/onboarding/subagents/preview` | Shows the agents that the unsaved setup would switch on. Saves nothing. |
| POST | `/api/onboarding/model-catalog` | Lists the models that can be reached with the access details typed into the unsaved setup. Saves nothing. |
| POST | `/api/onboarding/connection/identity` | Asks the service which account a token belongs to, for a token typed into the setup card of a built-in skill. Saves nothing. |
| GET | `/api/onboarding/starter-skills` | Skills to offer during setup, from the local copy of the public skill hub; it may start a background fetch |

### Routes: settings and my human's choices

One writer saves settings, whichever route asks (§7). With `POST /api/settings`, `/api/owner/safety-model` and `/api/model-routing` a page can send the tokens of the values it showed. If one of those values has changed since, the save is refused with 409 and nothing is saved. The other routes here do not compare, so the last save wins. After an error, `saved` tells whether the change is on disk: `true` means that only a later step failed, and `null` that the save may still land, so the settings have to be read again before it is repeated. Each route under `/api/owner/` saves one choice of my human. Where a route takes `project_id`, the choice holds for that Project; without `project_id` it holds for Main. Only `chat-model` and `chat-processing` must be told that Main is meant, with `scope: "main_chat"`. The handlers are in `ouroboros/gateway/settings.py`, `owner_effort.py`, `safety_settings.py`, `settings_secrets.py`, `github_origin.py`, `models.py`, `model_routing.py` and `route_preferences_api.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/settings` | The current settings, when a change of each takes effect (`effects`), the tokens for a safe edit and the sources web search can use (`websearch_sources`). A secret reads back as a placeholder, and a placeholder sent back keeps the stored value. With `websearch_preview=1` the reply says instead which route a search would take now and which skill, if any, would answer it (`extension_source`). |
| POST | `/api/settings` | Saves the keys it names, except those that have a route of their own. These are skipped, and `ignored_keys` names the right route although the answer is 200. The reply is a receipt: old and new values, what waits for a restart, and the revision for the next edit (§7). A request that makes a skill the search source must repeat the `websearch_confirmation_token` of the preview, which ties the choice to the exact address that was shown. |
| POST | `/api/settings/secret` | Shows one stored secret to my human. Writes nothing. |
| GET | `/api/settings/github-origin` | Passive. Where the local copy of my code points, and the saved choice; `HEAD` gives the status without a body |
| POST | `/api/settings/github-origin` | Connects or creates the GitHub copy of my code after a preview and a confirmation of that destination, or keeps my code local. It pushes nothing. After a timeout while it writes, the outcome is unknown (§7). |
| GET | `/api/review-pool` | The agents marked as reviewers, with what a review costs on each. An empty list means that the main model reviews alone, or that the list could not be read (`config_error`). |
| GET | `/api/model-catalog` | Models of the connected providers. A provider that failed is listed under `errors` and does not fail the read. CLIENT_CONTRACT §14 says how to ask for one provider, engine or account. |
| POST | `/api/openai-compatible/models` | Asks one OpenAI-compatible server for its models. Saves nothing. |
| POST | `/api/providers/test` | Sends one small completion, which is paid like any other. A failed probe is still 200, with `ok: false`. It saves nothing. `connection_edit` is the revision the page was shown; if the connection has changed since, the test is refused with 409. `draft_only` refuses a name that is taken (CLIENT_CONTRACT §4). |
| POST | `/api/model-routing` | Saves the rules that choose a model for new work and the models that tools of skills use. It checks the revision and asks for a confirmation when words would go to a new recipient (CLIENT_CONTRACT §9). |
| POST | `/api/owner/runtime-mode` | Access, the limit of what I may change (§6.1); it takes effect at the next start |
| POST | `/api/owner/auto-grant` | Whether a reviewed skill gets what its manifest asks for without a question each time (§13) |
| POST | `/api/owner/context-mode` | How much context I work with, for Main or a Project |
| POST | `/api/owner/effort-range` | My reasoning effort and the lowest and highest effort of my helpers, for Main or a Project |
| POST | `/api/owner/subagents-mode` | How freely I use helpers: `off`, `auto` or `swarm`, for Main or a Project. The reply names the mode and the other live choices of that room (`cognition`) (§7). |
| POST | `/api/owner/chat-model` | The model for new work in Main's chat or a Project |
| POST | `/api/owner/chat-processing` | The processing tier, that is the speed class, for new work in Main's chat or a Project |
| POST | `/api/owner/safety-mode` | The level of the Safety check, one for my human's work and one for my own wakes. `kind` says which; without it the call changes the first. |
| POST | `/api/owner/safety-model` | The model that does the Safety check |
| POST | `/api/owner/safety-rules` | My human's own rules for the Safety check |
| POST | `/api/owner/capability-ack` | Records that my human accepts a limit that nobody has confirmed, either the longest reply or the size of the context, for one model at one provider. It is evidence about that route, not a setting. |
| GET | `/api/route-observation` | What is known of one model route: its effective options, its provider's claims, what calls cost, and the cost calculated with a cold and with a warm cache. My tool `inspect_route` reads the same. Only `refresh_catalog=true` asks OpenRouter. |
| DELETE | `/api/route-preferences` | Forgets the OpenRouter provider I saved as preferred for one route, or for all. Settings stay as they are. |

### Routes: interface memory, language and the desktop

These choices belong to the installation, so every page and device sees the same ones. The handlers are in `ouroboros/gateway/contributions.py`, `ui_preferences.py`, `ui_holds.py`, `ui_i18n.py` and `desktop_autostart.py`; `ouroboros/server_web.py` answers `/api/ui/config`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/ui/contributions` | What skills add to the interface now: controls, speech providers and offers, with my human's choices about them |
| GET | `/api/ui/config` | The `OUROBOROS_UI_PUBLIC_*` values that the server's operator publishes to its pages. The server reads them once at the start, whichever interface is served, and the reply is never cached (CLIENT_CONTRACT §2). |
| GET | `/api/ui/preferences` | Saved preferences of the interface. A page that names the version it holds gets 304 while nothing has changed (CLIENT_CONTRACT §9). If the file cannot be read, the page still gets an answer, and the log gets one warning until it can be read again. |
| POST | `/api/ui/preferences` | Saves the preferences it names and tells the other open pages |
| POST | `/api/ui/holds` | A page names the skill code or app card that it did not start, because the last page that started it froze or crashed. The host records that once, as a System row in the room that owns the item. |
| GET | `/api/ui/i18n` | The language of the interface and the saved translations. It never makes a translation. |
| POST | `/api/ui/i18n/language` | Sets the language of the installation (`OUROBOROS_UI_LANGUAGE`) and tells every open page (`ui_language_changed`). It takes a tag, a name or a description; a name the host does not know costs one paid request to the small Light model. |
| POST | `/api/ui/i18n/missing` | A page reports phrases without a translation, and they are translated in the background |
| POST | `/api/ui/i18n/import` | Replaces the imported translations with those in a file |
| GET | `/api/ui/i18n/export` | The translations of one language as a file; English has none and answers 404 |
| POST | `/api/ui/i18n/regenerate` | Drops the translations a model made and has them made again in the background. My human's own words and imported ones stay. |
| GET | `/api/desktop/autostart` | Whether the app starts when my human signs in to the computer |
| POST | `/api/desktop/autostart` | Changes in the operating system itself whether the app starts at sign-in. No setting holds a copy of this, and the owner audit log records the change (`owner_audit`) |
| GET | `/api/desktop/background` | Whether I keep running when the window is closed |
| POST | `/api/desktop/background` | Saves whether I keep running when the window is closed, as `OUROBOROS_DESKTOP_KEEP_RUNNING` and in the owner audit log |

### Routes: skills, widgets and skill sources

§13 covers what each gate of a skill proves. Every action that changes an installed skill waits in one queue, so two of them never work on the same files at once; `GET /api/skills/lifecycle-queue` shows it. The handlers are in `ouroboros/gateway/extensions.py`, `widgets.py`, `widget_assets.py`, `contributions.py`, `marketplace.py`, `skill_sources.py`, `skill_my_skills.py`, `skill_publish.py` and `sign_in.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/extensions` | Every installed skill with its review, its grants and what is live. Fetches nothing. |
| GET | `/api/extensions/{skill}/manifest` | The manifest of one skill |
| GET | `/api/extensions/{skill}/module/{entry:path}` | One reviewed `.js` or `.mjs` file of a live widget, from the text captured when the widget was registered. Any origin may load it (`Access-Control-Allow-Origin: *`), because the frame of a widget has no origin of its own. |
| GET | `/api/extensions/{skill}/ui/{revision}/{path:path}` | One captured file of a skill's page module, for the live revision only |
| GET | `/api/extensions/{skill}/settings_section` | The fields a skill adds to Settings |
| ANY | `/api/extensions/{skill}/{rest:path}` | A route of the skill itself (§13). A page that was made for an earlier load of the skill gets 409. |
| GET | `/api/widgets` | Passive. The live widgets and the cards pinned beside them; never cached (`Cache-Control: no-store`) |
| POST | `/api/widgets/fault` | A page reports that a widget failed. The size and the number of such rows are limited. |
| GET | `/api/widget-bridge.js` | The script through which a widget's own page talks to the page around it. It is public and grants nothing. |
| POST | `/api/widgets/asset-leases` | The page around a widget opens a lease: an address under which the frame reads the widget's files, or its own skill's routes, read only, without my human's session. A lease for routes can later be opened again with the same token; a lease for files always gets a new one. |
| POST | `/api/widgets/asset-leases/{op}` | Renews or revokes a lease, as `op` says |
| GET | `/api/skills/daemons` | The companion processes of skills and their state |
| GET | `/api/skills/lifecycle-queue` | What the queue is doing and what it did last |
| POST | `/api/skills/{skill}/toggle` | Switches a skill on, if its review, grants and packages allow it, or off |
| POST | `/api/skills/{skill}/delete` | Deletes a skill that was made or edited here, with its files and its state, for good (§13) |
| POST | `/api/skills/{skill}/uninstall` | Removes a skill that was installed from a source, with its files (§13) |
| POST | `/api/skills/{skill}/update` | Updates the skill from its source: it replaces the skill's files, skips this release or merges the release with local changes. Replacing answers at once with the started job; the other two answer when they are done. |
| POST | `/api/skills/{skill}/review` | Starts a review of the skill's current files or joins the one that runs. If the request names a review that has stopped, only its stopped reviewers continue, over the files that were recorded for that review. |
| GET | `/api/skills/{skill}/review-history/{job_id}` | One finished review, for its row in the chat. It comes from the review ledger, and for a review older than the ledger from the end of `review_history.jsonl`. |
| POST | `/api/owner/skills/{skill}/attest-review` | My human accepts the skill instead of a review by models. The checks that need no model still run and can refuse. |
| POST | `/api/skills/{skill}/grants` | Grants what the current manifest asks for and nothing else |
| GET | `/api/skills/{skill}/mcp-connect` | Passive. Shows what connecting the MCP server of a skill would change |
| POST | `/api/skills/{skill}/mcp-connect` | Connects the MCP server of a skill after one confirmation of the preview |
| POST | `/api/skills/{skill}/reconcile` | Checks again whether an installed skill may load |
| POST | `/api/skills/{skill}/publish-preflight` | Says whether the skill can be published and where it would go. Changes nothing. |
| POST | `/api/skills/{skill}/publication/clear` | Deletes the local record of a publication; the pull request and the files stay |
| GET | `/api/marketplace/clawhub/search` | Searches the ClawHub registry over the network |
| GET | `/api/marketplace/clawhub/info/{slug:path}` | One skill of ClawHub |
| GET | `/api/marketplace/clawhub/preview/{slug:path}` | The files of one ClawHub skill, before an install |
| GET | `/api/marketplace/clawhub/installed` | The skills installed from it |
| GET | `/api/marketplace/ouroboroshub/installed` | The skills installed from the hub, in an older format that no longer changes, for older clients |
| POST | `/api/marketplace/clawhub/install` | Installs a skill of that registry |
| POST | `/api/marketplace/clawhub/update/{name}` | Updates a skill installed from ClawHub |
| POST | `/api/marketplace/clawhub/uninstall/{name}` | Removes a skill installed from ClawHub |
| GET | `/api/skill-sources` | The sources of skills and the trust each has |
| POST | `/api/skill-sources` | Adds a source. The address is read once before it is saved, and a repository is then fetched in the background. |
| POST | `/api/skill-sources/my-skills` | Makes a GitHub repository of my human's a source, creating it if needed |
| POST | `/api/skill-sources/probe` | Inspects an address and saves nothing |
| POST | `/api/skill-sources/{source_id}` | Changes a source or its trust; skills installed from it stay as they are |
| POST | `/api/skill-sources/{source_id}/remove` | Removes a source; its installed skills keep working |
| POST | `/api/skill-sources/{source_id}/refresh` | Starts a fetch in the background and answers at once |
| GET | `/api/skill-catalog` | What all sources offer, from the local copy. An old copy, or `refresh=1`, starts a fetch in the background. |
| GET | `/api/skill-catalog/search` | Searches what all sources offer. ClawHub needs the network, and its failure is reported beside the other results. |
| GET | `/api/skill-catalog/item/{source_id}/{name}` | One offered skill in detail |
| POST | `/api/skill-catalog/install` | Installs one offered skill and answers with the started job |
| POST | `/api/sign-in` | One step of a skill's sign-in to a service: begin, complete or sign out (§13) |
| GET | `/api/sign-in/status` | Passive. The accounts that are signed in. If the saved record cannot be read, it answers 503 and never an empty list (§13). |
### Routes: the engine, its accounts and remote engines

The engine, Claudexor, carries delegated runs and owns the accounts they use. A page that only looks must not start the engine, so every GET here is passive, except where its row says otherwise. These routes pass on what the engine answers, its refusals included, and never show the token with which the server speaks to it. The handlers are in `ouroboros/gateway/claudexor_accounts.py`, `claudexor_quota.py`, `claudexor_credits.py`, `harness_maintenance.py` and `engine_connections.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/claudexor/status` | Whether the engine runs, why it last ended and how much memory it uses (`last_exit`, `memory`, §9), its accounts, and what is known of the models each can use (§3.2). It never starts the engine. |
| POST | `/api/claudexor/wake` | Starts the engine if it does not run, then answers like the status |
| GET | `/api/claudexor/restart` | Shows which runs a restart would end (§3.2) |
| POST | `/api/claudexor/restart` | Stops the engine and every run on it, including runs of other programs, then starts it again. It needs the `token` of that preview; if the runs have changed since, nothing is stopped and a fresh preview comes back. 200 with `restart.serving: false` means that the engine stopped and did not start. |
| POST | `/api/claudexor/quota/refresh` | Reads the quota of one account, or of all, afresh from the vendor. A request made while the same one is running joins it (§3.2). |
| POST | `/api/claudexor/account-resets` | Uses up one of the early quota resets that the account it names has left; this cannot be undone (§3.2). The same `Idempotency-Key` with the same body gets the same receipt, so a lost reply never costs a second reset. |
| GET | `/api/claudexor/account-resets/{operation_id}` | The receipt of that reset (§3.2) |
| GET | `/api/owner/claudexor/account-credits` | Whether an account may continue on paid credits after its subscription limit, read from a running engine only (CLIENT_CONTRACT §13) |
| PATCH | `/api/owner/claudexor/account-credits` | My human gives or withdraws that consent for the revision shown. After a lost reply the page reads the consent again instead of repeating the change. |
| GET | `/api/claudexor/maintenance/harnesses` | The agent programs the engine runs: the version in use, the newest one, what can be done and the last receipt. `checkLatest` is the one exception to passive here: it asks the vendors over HTTPS. |
| POST | `/api/claudexor/maintenance/operations` | Installs the latest or an exact version of one of them and answers 202 with a handle. The same `Idempotency-Key` with the same body joins the same operation, so the caller keeps both until the outcome is known. A refusal says nothing about an earlier attempt (§6). |
| GET | `/api/claudexor/maintenance/operations/{operation_id}` | What the engine has recorded of that operation |
| POST | `/api/claudexor/maintenance/operations/{operation_id}/cancel` | Asks the engine to cancel it. The acknowledgement does not prove that it has ended. |
| POST | `/api/claudexor/login` | Starts signing an account in. Every call may start another sign-in, so it must not be retried blindly. |
| GET | `/api/claudexor/login/{job_id}` | The state of that sign-in, with the code to enter at the vendor if there is one |
| DELETE | `/api/claudexor/login/{job_id}` | Cancels a sign-in that is under way |
| POST | `/api/claudexor/login/{job_id}/input` | Passes on what my human typed for it |
| POST | `/api/claudexor/login/{job_id}/reconcile` | Settles whether a sign-in whose end is unclear has really ended |
| DELETE | `/api/claudexor/credential-profiles/{harness}/{profile_id}` | Removes one account from the engine |
| PATCH | `/api/claudexor/credential-profiles/{harness}/{profile_id}` | Switches one account on or off |
| GET | `/api/engine-connections` | The saved engines on other computers and the last known state of each. It contacts none of them. |
| GET | `/api/engine-connections/ssh-hosts` | The host names in the SSH configuration of this computer |
| POST | `/api/engine-connections/{name}/check` | Checks whether that engine runs, through the open tunnel or over SSH. It never starts one. |
| POST | `/api/engine-connections/{name}/disconnect` | Closes the tunnel at this end; the engine and its runs continue |
| GET | `/api/engine-connections/{name}/catalog` | What one remote engine offers, through a tunnel that is already open. Without a tunnel the answer is `offline`, not an empty list. |
| POST | `/api/engine-connections/{name}/test-session` | Runs one tiny read-only session on a remote engine. It is a real run and can use up subscription quota. Repeating it is safe only if that engine recognises a second start of the same run (§6). |
| POST | `/api/engine-connections/{name}/preflight` | Reads what an install there would find: the folder, the user and the exact build. It installs nothing there, but if the Claudexor command is missing on this computer, it may first be installed here. |
| POST | `/api/engine-connections/{name}/install` | After my human's press confirms the build that was shown, named by its digest, Claudexor installs itself there without `sudo` and starts nothing |
| POST | `/api/engine-connections/{name}/silent-period` | Sets how long new sessions there go on after they have lost contact with this computer. It is saved only for an engine that my human trusts, and only for the one that was shown (CLIENT_CONTRACT §13). |
| POST | `/api/remote-sessions/{invocation}/permission` | Changes at once how long one running session goes on after it has lost contact with this computer. It is refused while a Stop or Panic has not reached that computer yet. |
| POST | `/api/remote-sessions/{invocation}/release-copy` | Gives up the files of one remote session that are still on the other computer, so that the copy there, and those files with it, may be deleted |
| GET | `/api/update/remote-impact` | What applying an update, restoring an older version or replacing my code would do to the connected computers, for the page that asks my human to confirm it |

### Routes: places, letters and linked installations

A **place** is an outside conversation, or all conversations of one account, that my human connected, a **circle** groups places, and a **connector** is the skill that brings them; §12.1 covers all three and links.  Every other route here is for my human, and a link's key does not open it. The handlers are in `ouroboros/gateway/places_api.py` and `peer_letters_api.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/places` | The connected places, the circles and the connectors that could add a place |
| POST | `/api/places` | Connects a place through an installed connector; a place that is already connected is refused by name |
| POST | `/api/places/{place_id}` | Changes my human's choices for one place; either all the changes are saved or none |
| GET | `/api/places/{place_id}/rooms` | The rooms of a place from which something has arrived (§12.1) |
| DELETE | `/api/places/{place_id}` | Disconnects a place and keeps the history of its rooms |
| POST | `/api/circles` | Adds a circle |
| POST | `/api/circles/{circle_id}` | Changes the name, the words or the model of a circle |
| DELETE | `/api/circles/{circle_id}` | Deletes a circle. Its places stay connected and leave the circle. |
| POST | `/api/letters` | Takes a letter from a linked Ouroboros: work to do, an answer to a letter of mine, or a message. One letter id has one outcome, so after a 503 the sender sends the same letter again (§12.1). |
| GET | `/api/letters/{letter_id}` | The state of that letter, with a question addressed to its sender |
| GET | `/api/letters/{letter_id}/state` | Only the state of a letter, which its sender reads back after a Stop, even while the link is paused |
| GET | `/api/letters/{letter_id}/result` | The result of the work that a letter started, once it is done; until then 409 |
| POST | `/api/letters/{letter_id}/cancel` | The sender stops the work its letter started, with its helpers. It cannot stop my human's work. |
| POST | `/api/peer-links/invite` | Makes a one-time invitation for another Ouroboros (§12.1) |
| POST | `/api/peer-links/accept` | Accepts an invitation that my human received; with `preview: true` it only shows it |
| POST | `/api/peer-links/connect-ssh` | Performs both sides of the introduction over SSH |
| POST | `/api/peer-links/introduce` | The other side's half of an introduction, admitted by the token of the invitation |
| GET | `/api/peer-links/door` | The address of the encrypted letters door, if one is running |
| GET | `/api/peer-links/{link_id}` | The state of one link's pairing |
| POST | `/api/peer-links/{link_id}/remote-code` | Reads the other side's code, for a link made over SSH |
| POST | `/api/peer-links/{link_id}/confirm` | My human confirms that both sides show the same code |
| POST | `/api/peer-links/{link_id}/revoke` | Ends the link on this side first, then tries to end it on the other |
| POST | `/api/peer-links/{link_id}/reconnect` | Wakes the connection of a link again |

### Routes: Windows hosting

These routes prepare a Windows computer to be reached from others (§12.1, CLIENT_CONTRACT §11). They exist on every platform, but elsewhere the status answers `supported: false` and every change is refused with 501. A change is made only after my human has approved its **preview**, which is the server's own description of that one change. The approval is given in the desktop app on that computer and is used up by the change. For my human's own keys and passkeys it can also be given from another device with a passkey, but the first passkey needs the desktop app. The handlers are in `ouroboros/gateway/win_hosting.py` and `win_hosting_passkeys.py`; each change is written to the owner audit log (`owner_audit`).

| Method | Path | What it does |
|---|---|---|
| GET | `/api/windows-hosting/status` | Passive. What is ready, what is missing and what is in progress |
| POST | `/api/windows-hosting/preview` | Describes one change and changes nothing. `remote` asks for a preview that a passkey can approve. |
| GET | `/api/windows-hosting/preview/{preview_id}` | Whether one preview has been approved |
| POST | `/api/windows-hosting/enable` | Switches hosting on or off |
| POST | `/api/windows-hosting/setup` | Sets the computer up. It answers 202, and Windows asks once for administrator rights. |
| POST | `/api/windows-hosting/undo` | Reverses the recorded setup. It answers 202, because Windows asks for administrator rights |
| POST | `/api/windows-hosting/authorize-key` | Authorizes one public key; 202 if the account is an administrator, because Windows must ask first |
| POST | `/api/windows-hosting/revoke-key` | Removes one key that was added through these routes |
| POST | `/api/windows-hosting/commands` | Gives the same setup as commands to copy. Changes nothing. |
| GET | `/api/windows-hosting/passkeys` | The passkeys that can approve changes to my human's own keys and passkeys |
| POST | `/api/windows-hosting/passkeys/register/begin` | Starts registering a passkey for the page's `https` address |
| POST | `/api/windows-hosting/passkeys/register/finish` | Completes the registration. The passkey approves nothing until it has been added. |
| POST | `/api/windows-hosting/passkeys/add` | Makes a registered passkey an approver, after its preview was approved |
| POST | `/api/windows-hosting/passkeys/remove` | Removes one passkey or all, and withdraws their approvals that are still unused |
| POST | `/api/windows-hosting/passkeys/approve/begin` | Starts approving a `remote` preview with a passkey |
| POST | `/api/windows-hosting/passkeys/approve/finish` | Completes the approval. The device must have verified the person, and the passkey's counter must not have gone back (python-fido2). |

### Routes: works, decisions, cards and schedules

§5 and §6 cover what happens to a work; these are the calls behind its buttons. A press is identified by an id that the page keeps (`stop_action_id`, `action_nonce`, `request_id`), so sending it again joins the same press. Resume is the exception: a repeat is refused. The handlers are in `ouroboros/gateway/tasks.py` and beside it `task_events.py`, `task_reviews.py`, `task_archive.py`, `task_model.py`, `task_hurry.py`, `task_pause.py`, `task_continue.py`, `task_owner_keep.py`, `task_decision.py`, `card_decision.py`, `secret_decision.py`, `cards.py`, `schedules.py`, `call_ws.py` and `control.py`.

| Method | Path | What it does |
|---|---|---|
| POST | `/api/tasks` | Starts a task for a program that has no chat. Its `task_id` names the request: when the answer is 503 `unconfirmed`, read the task by that id and never send the same work under a new id. |
| GET | `/api/tasks` | The queue and one page of the saved tasks. `queue_only=1` gives the queue alone, which is what a screen that polls needs. |
| GET | `/api/tasks/{task_id}` | One task in detail. `review_wait=<id>` asks only about that wait for reviewers and does not load the rest (CLIENT_CONTRACT §7). |
| GET | `/api/tasks/{task_id}/reviews` | The saved reviews of the task, page by page, with a mark where a record cannot be read |
| GET | `/api/tasks/{task_id}/reviews/skill/{job_id}` | One saved skill review of the task as text |
| GET | `/api/tasks/{task_id}/reviews/{record_id}/{seat_id}` | One reviewer's saved text, selected by its checksum and never by a path |
| GET | `/api/tasks/{task_id}/events` | The events of a task as a stream, continued from a number (`cursor`) |
| POST | `/api/tasks/{task_id}/events` | The events of a task as a stream, continued from the full cursor of the last event handled. It changes nothing (§3.1). |
| GET | `/api/tasks/{task_id}/artifacts/{name}` | One file that belongs to the task, from its own store or its helper's. The path is opened without following links, on Windows through relative handles, and the right to read is checked before a helper's store is searched. An SVG is shown in a sandbox, and a web page or XML file is offered only as a download, so neither can act as a page of mine (`gateway/task_archive.py`). |
| POST | `/api/tasks/{task_id}/cancel` | Stop (§5). 202 means that the Stop is saved and the work has not ended yet. |
| POST | `/api/tasks/{task_id}/hurry` | Asks a running task to finish soon, without words in the chat (§5) |
| POST | `/api/tasks/{task_id}/model` | Changes the main model of one work. It can set a model, follow the room again, return to the earlier model, wait until the chosen model is available or keep the current one. It can also change the processing tier alone (`ouroboros/gateway/task_model.py`). |
| POST | `/api/tasks/{task_id}/pause` | Pauses a work with its helpers (§6) |
| POST | `/api/tasks/{task_id}/continue` | Starts a successor to a work that ended unfinished (§6). A timeout is not a refusal: repeat it with the same `action_nonce`. |
| POST | `/api/tasks/{task_id}/resume` | Lets a paused work continue under the same id. If the answer is lost, read the task before anything else (CLIENT_CONTRACT §8). |
| POST | `/api/tasks/{task_id}/owner-keep` | Protects the files of exactly this task from cleanup, or ends that protection (`OwnerKeepRequest`). It deletes nothing itself. |
| POST | `/api/call/open` | Starts a live call as a turn of the room, or joins the running one, while Calls (beta) is on (§13.1) |
| POST | `/api/decisions` | My human's answer to a question or a press on a card. The answer is saved separately from what is done with it (§5), and a press keeps apart what was chosen, what a field already contained and what was newly typed ([CLIENT_CONTRACT](../CLIENT_CONTRACT.md) §7). |
| POST | `/api/decisions/secret` | Receives a skill's secret from the form that my human filled in. The value goes to Settings and nowhere else. |
| GET | `/api/cards/{card_id}` | What a **living card** shows now and which of its buttons were pressed. Its author can change such a card after it was shown (CLIENT_CONTRACT §5). |
| GET | `/api/cards/{card_id}/app` | The HTML of a card's app as plain text for a sandboxed frame. It is never served as a page (`text/plain`, `nosniff`, `no-store`). |
| POST | `/api/cards/{card_id}/pin` | Keeps a component card on Widgets |
| DELETE | `/api/cards/{card_id}/pin` | Takes a component card off Widgets |
| GET | `/api/schedules` | The scheduled tasks |
| POST | `/api/schedules` | Adds or changes one |
| POST | `/api/schedules/{schedule_id}/action` | Pauses, starts or restores a schedule by a named action with a reason. This route is the only way to hand a schedule that I created over to my human (`make_owner`, §5). |
| DELETE | `/api/schedules/{schedule_id}` | Deletes a schedule |
| POST | `/api/command` | Runs a command such as `/restart`, or puts a program's note into a room under the program's name. All but Panic are queued, so 200 means accepted and not done. Panic is never queued: `persisted: true` says that it is saved for the next start as well. |
### Routes: Projects and conversations

A Project is a room with its own folder and works (§3.1), and every conversation is read by its chat number. The handlers are in `ouroboros/gateway/projects.py`, `history.py`, `chat_receipts.py`, `chat_archive.py`, `chat_search.py` and `recall.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/projects` | Lists Projects or finds one. A registry that cannot be read is an error and never an empty list (CLIENT_CONTRACT §6). |
| POST | `/api/projects` | Creates a Project: with a new folder, a folder on this computer or a cloned repository |
| POST | `/api/projects/from-task` | Turns a work into a Project, or returns the one it already has |
| POST | `/api/projects/{project_id}/update` | Changes the name, the pin or whether the room is closed |
| POST | `/api/projects/{project_id}/delete` | Starts deleting a Project: no new work is admitted, running work is stopped, and the room is marked deleted. The conversation, the folder and my memory stay. |
| GET | `/api/projects/{project_id}/folder` | Inspects the folder of one Project now, with Git inside its execution environment when the folder is mapped there. It is too expensive to poll for display (DEPLOYMENT "Execution domain"). |
| POST | `/api/projects/{project_id}/folder` | Points the Project at another folder; no file is moved |
| GET | `/api/fs/dirs` | Lists the server's folders and says which are Git repositories, so that a page can choose a folder for a Project even from another device (CLIENT_CONTRACT §6) |
| GET | `/api/chat/history` | The saved rows of one room, a page at a time |
| GET | `/api/chat/receipts` | For messages that were shown before they were saved: which are saved now, and at which address (`gateway/chat_receipts.py`, `ChatReceiptsResponse`, CLIENT_CONTRACT §5) |
| GET | `/api/chat/archive` | Older rooms as they were saved, for the time in which Main's history cannot be read because the registry of Projects is unreadable |
| GET | `/api/chat/search` | Saved messages of one room that may contain the words, newest first; the page decides which really match |
| GET | `/api/recall` | Lets a program on this computer find old conversations by words, in every room, without waking me. Only a direct connection from this computer is served, whatever the network password (CLIENT_CONTRACT §5). |

### Routes: files and uploads

The Files page and its routes work inside one chosen folder, which is called the root. A path is resolved before it is used. A link to another place inside the root works like the target itself when it is listed, read, downloaded or saved. If it is deleted, copied or moved, only the link is, and the target stays. A link that leads outside is listed (`is_symlink: true`), but a request that names it, or a path through it, is refused; if the folder around it is deleted, copied or moved, the link goes with it as a link. If no usable root is set, requests from a loopback address get the home folder, which includes a phone behind the Telegram bridge. Any other request is refused with 400.

A file that was sent into a chat is different. It is stored in `data/uploads` and opened by the name under which it is stored, 32 hex digits, `_` and its own name (`?upload=<id>`, `chat_uploads.open_upload`), so an old conversation keeps its files when the root changes or no longer exists.

The handlers are in `ouroboros/gateway/files.py`. `tests/test_gateway_parity.py` keeps these routes (`file_browser_routes()`) equal to their entries in `endpoint_index.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/files/list` | One folder |
| GET | `/api/files/read` | A text file for the editor |
| GET | `/api/files/content` | A file to display, such as a picture |
| GET | `/api/files/download` | A file to save. With `upload` it returns a file sent into a chat instead, whatever the root is. |
| POST | `/api/files/upload` | Uploads a file into a folder; a name that is taken gives 409 |
| POST | `/api/files/mkdir` | Makes a folder |
| POST | `/api/files/write` | Saves a text file; a new one only with `create` |
| POST | `/api/files/delete` | Deletes a file, or a folder with everything in it, for good |
| POST | `/api/files/transfer` | Copies or moves a file or folder, as `mode` says; a name that is taken at the destination gives 409 |
| POST | `/api/chat/upload` | Takes a file that a message is about to carry |
| DELETE | `/api/chat/upload` | Deletes such a file before a message has claimed it. A file that a message has claimed gives 409, one that is not there 404. |

### Routes: updates, money, disk and logs

Reading never changes the installation. The update status and the count of storage are returned as last recorded, and a separate call fetches or measures. The handlers are in `ouroboros/gateway/control.py`, `history.py`, `storage.py`, `kept_services.py` and `logs.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/update/status` | Passive. What is known of my version and of a newer one, with the letter about it if one has been written. When my checkout is not in a state to be updated, that refusal comes before anything about an update (§8). |
| POST | `/api/update/check` | Fetches and looks for a newer version. The background check every 6 hours is separate and continues as before (§5). |
| POST | `/api/update/preflight` | Tries the merge in a separate copy and says which way it can go |
| POST | `/api/update/description` | Has me write what the update brings, as one ordinary task |
| POST | `/api/update/apply` | Applies exactly the plan that was shown and restarts, or starts a reviewed task if files conflict |
| GET | `/api/git/log` | The commits and releases Recovery offers, read from the checkout that has been verified as mine (§8) |
| POST | `/api/git/rollback` | Restores a chosen version and restarts. It takes the Git lock and verifies the checkout before it stops any work, so a refusal stops nothing (§8). |
| POST | `/api/git/promote` | Marks my current commit as the stable version to fall back on, under the same lock as an update (§8) |
| GET | `/api/reset` | The state of a reset of all data (CLIENT_CONTRACT §15) |
| POST | `/api/reset/v1` | Starts the reset of all data after my human's confirmation (CLIENT_CONTRACT §15) |
| POST | `/api/reset` | The older form of the reset, always refused |
| GET | `/api/evolution-data` | The history of my versions and how my code and memory grew, from the saved copy; new tags or `force` start one new measurement in the background |
| GET | `/api/cost-breakdown` | What was spent, for a chosen period, with the provider preferences of routes (`route_preferences`), which come even when nothing was spent. If the ledger cannot be read, the answer is 503 and the spend is unknown, not zero (CLIENT_CONTRACT §15). |
| GET | `/api/storage` | Passive. The last count of what fills the disk and the free space now. `count` names the count a page already holds, which is then left out. |
| POST | `/api/storage/measure` | Starts a full count in a separate process or joins the running one |
| POST | `/api/storage/measure/cancel` | Ends the running count and keeps the last finished one |
| POST | `/api/storage/free/preview` | Lists what could be removed now, without sizes. Removes nothing. |
| POST | `/api/storage/free/measure` | Measures the sizes of that list and nothing else (`StorageFreeMeasureRequest`) |
| GET | `/api/storage/free/items` | One page of the list: what can go, what stays and why, what my human must decide by hand, and the outcome of each (`StorageFreeItemsResponse`) |
| POST | `/api/storage/free` | Removes exactly the items, groups or hand-picked files that were shown. Hand-picked ones need `accept_loss: true` and the `version` of the list. 202 can still carry a refusal: read `started` and `reason` (`StorageFreeRequest`). |
| POST | `/api/storage/free/cancel` | Asks the removal to stop. `free.stop` says when it has; what was removed does not come back (`StorageFreeCancelRequest`). |
| GET | `/api/services/kept` | The services that tasks left running, read at the time of the request (`KeptServicesResponse`, §9) |
| POST | `/api/services/kept/{launch_id}/stop` | Stops one service that a task left running, with a reason, and says what a fresh check found afterwards |
| GET | `/api/logs/{name}` | The last rows of one log |
| GET | `/api/logs/{name}/raw` | One saved row of a log in full |

### Routes: the local model and MCP servers

An MCP server is a program that offers me tools. Reading its state, listing its tools and signing in to it are separate calls, because a server can accept a sign-in and still fail to list its tools. The handlers are in `ouroboros/gateway/models.py` and `mcp.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/local-model/status` | The state of the local model |
| POST | `/api/local-model/start` | Starts the local model. The request stays open while a model is downloaded. |
| POST | `/api/local-model/stop` | Stops the local model, and cancels an installation of its program that is still running |
| POST | `/api/local-model/test` | Asks the local model for two short answers |
| POST | `/api/local-model/install-runtime` | Installs the program it needs, `llama-cpp-python`. If none is installed, it installs the version my checks run against (`VERIFIED_RUNTIME_VERSION`, `local_model_launch`). If one is installed, it upgrades to the newest, which none of my checks has covered, so Settings asks my human first. |
| GET | `/api/mcp/status` | Passive. Each server and what is known about it |
| POST | `/api/mcp/refresh` | Asks one server or all for their tools and offers me the result |
| POST | `/api/mcp/sign-in` | One step of a sign-in: begin, complete or sign out. After a completed sign-in it also lists the tools; if that fails, the sign-in still holds and `listing` says why. |
| POST | `/api/mcp/test` | Tries a saved server or an unsaved draft and offers me nothing. A saved server that asks for a sign-in is remembered as such. |
| POST | `/api/mcp/import/preview` | Turns the pasted configuration of another program into drafts. Saves nothing. |
| GET | `/auth/mcp-client.json` | The public document that identifies my client to an MCP server during a sign-in. It exists only while `OUROBOROS_MCP_PUBLIC_BASE` names my public address (§7); otherwise 404. |

### Routes for skills: the Host Service

A skill's own process speaks to me through a second listener on this computer, never through the routes above (§12). It signs every call with the token the host gave it, and the token names the skill, so a skill cannot speak for another. A call from a disabled skill, from a skill changed since its review or without the needed grant is refused before anything is written. "Grant" in the table is the permission the skill's manifest must ask for and my human must have given. The handlers are in `ouroboros/gateway/host_service.py` and its neighbours `host_service_places.py`, `host_call.py`, `host_sign_in.py`, `host_late_result.py`, `host_notify.py`, `host_project_notice.py` and `host_telegram_feed.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/identity` | My name and description, and the versions of what this service can do. Needs no grant. |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/tools/schemas` | The descriptions of my tools. Needs no grant. |
| WS | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/events` | Host events of the topics the skill was granted |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/ui/ws-message` | Sends a message to the skill's own part of the interface. The manifest must name `ws_handler`; the host puts the skill's name on the message. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/ui/language` | Grant `inject_chat`. Sets the language of the interface, through the same writer as the page does (`ui_i18n.choose_language`). |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/allocate-internal` | Grant `inject_chat`. Gives the skill the number of a chat of its own that my human does not see. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/inject` | Grant `inject_chat`. Delivers a message that I take for my human's own. |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/operations/{operation_ref:path}` | Grant `inject_chat`. The state of one message the same skill delivered, from waiting to its end. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/cancel` | Grant `inject_chat`. Asks to stop the work that such a message started, and says whether it was stopped, had already ended or could not be confirmed. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/decision` | Grant `inject_chat`. Passes on my human's answer to a question, through the same code as `POST /api/decisions` (`task_decision.answer_decision`). Only the bundled Telegram bridge can also attach a file from the reply, or ask what the earlier answer was (`rejoin_decision`). |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/call/open` | Grant `call_peer`. Joins a running call. To start a new call from a place it needs `presence` as well (§12.1). |
| WS | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/call/{call_id}/peer` | Grant `call_peer`. The audio and pictures of a call the skill has joined (§12.1). |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/place` | Grant `presence`. The state of a place of this connector. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/place` | Grant `presence`. Checks again whether I may write into a private chat. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/turn` | Grant `presence`. Delivers an event from a place. It is recorded before anything decides whether I wake for it. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/delivery` | Grant `presence`. Reports whether my answer arrived in the place. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/history` | Grant `presence`. Imports older messages of a place. None of them wakes me. |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/work/{work_ref}` | Grant `presence`. The state of the work that a message from the place started. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/work/{work_ref}` | Does the same as the GET, and the skill also reports what still waits in its own sending queue; I keep that report with its time. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/late_result` | Delivers a result that arrives after my tool call has ended. The call must be on record. It needs the grant `presence`, except for an unmodified built-in skill that connects no places (§12). |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/sign-in/accounts` | The accounts signed in for the services this skill declares (§13) |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/sign-in/token` | A short-lived access token for one of its accounts (§13) |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/sign-in/handover` | Moves sign-ins that the skill has stored itself into the host's keeping, or reads the receipt of such a move (§13) |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/notify` | Grant `notify_owner`. Leaves my human one signed line, a System row of the kind `skill_notice`. It starts no turn of mine. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/project-notice` | Grant `project_notice`. Leaves one signed System row in the Project it names; with `null` it goes to Main and needs `notify_owner`. The skill's key prevents a repeat from writing a second row. |
| ANY | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/telegram/feed/{operation}` | Grant `presence`, and only for the Official `telegram-bot` connector. The connector can use my human's own bot, which the bundled bridge runs, without seeing the bot's token (`host_telegram_feed.py`, `telegram_owner_bot.py`). |

### What `GET /api/state` tells

The interface polls `GET /api/state` to show what is going on. The answer holds the open questions (`current_questions`), what needs my human now (`main_attention`), the works and their rooms (`works`, `rooms`) and the works that are active in a chat (`active_chat_activities`). That last list counts roots, so a helper is not a separate activity. If something could not be read, the answer names the gap and does not call the list concerned complete, so a work that is missing from it may still be running (§3.1).

Reading the state searches no conversation and changes no work. An answer to a question goes to `POST /api/decisions`, and Stop, Pause and the rest go to the routes of the task.

Many pages can ask at once, so `ouroboros/gateway/state_publication.py` builds the answer once and gives it to all of them until one of its sources has a new revision. It also watches things that change without a save: a paused work whose deadline passes, a task that waits for a busy folder, and the models that skills offer ("model routers", §13). That is why a new model from a skill appears in the interface although nobody saved Settings.

This read, the update status, the end of a log and the list of schedules may wait for a disk. They run in separate threads, so a slow disk delays neither other pages nor a Panic.

### WebSocket protocol

`/ws` carries live events to a page and messages from it. It has no replay: a page that was away reads `GET /api/state`, the history of its rooms and the routes of its tasks (CLIENT_CONTRACT §5).

`ouroboros/gateway/ws.py` takes JSON objects of three kinds: `chat` with words or files, `command` with a command, and messages for skills, under the skills' own names.

A page attaches all its listeners before it first opens the socket, and it does not wait for a read of the state. Until that read tells the page which Projects exist, the field `project_thread` keeps the rows of Projects out of Main. The server puts it on a **frame**, which is one message from the server to a page. The page passes every accepted frame to its own listeners twice, first as `message` and then under its own type; the same holds for a frame for a widget.

### WebSocket chat

**From Send to saved.** My human presses Send. In one step the server saves the message as a row of the conversation and notes that it still has to be handed to me. Then the server hands the message to me, and after that it sends the message back to the pages as an echo. So a message from the page that comes back as an echo is always saved; the field `ingress_accepted` says so. If the program ends between saving and handing over, nothing is lost, because the next start hands the message over once. If the hand-over had already begun, nobody repeats it, because I may have read the message, and a second delivery would be a second request. In two cases the echo comes before the hand-over: for a typed `/restart`, since a restart can close the socket, and for the opening of a voice call. `supervisor/message_ingress.py` owns all of this, and every entry into the chat uses the same `LocalChatBridge.enqueue_local_message`.

For a message marked `ingress_accepted` the echo and the history also say how far it has come:
- `ingress_pending`: it is saved, and handing it over is still owed. The next start or a repeated send does it once.
- `ingress_dispatched`: the currently running program has put it into its queue for me. This does not say that I have read it or begun work.
- Neither: an earlier run of the program took it, and its outcome is unknown.

**Order.** The messages of one socket are accepted one after another, as they came. This happens outside the loop that reads the socket, so Panic and the Restart button get through while a message waits for a slow disk (§5 "Bridge intake"). When a page disconnects, what has already arrived from it is still saved and handed over.

**Sending again.** The page gives each message an id, `client_message_id`. The same id with the same words, the same files in the same order and the same quote joins the message that is already saved. The same id with anything else in that room is refused, because otherwise the new words would pass for the message that is already saved and would be lost. If the history cannot be read, no file is attached and nothing is saved. A refusal comes back as a System frame `initialization_notice`. It names the message and the reason: its id, its quote, a busy store, a model or a room that has changed meanwhile, another data profile, or that I am still starting. Any other failure also says that I am still starting. The notice does not prove that nothing was saved, so the page repeats the message under the same id.

**While the socket is down.** The page keeps up to 100 frames in its memory and sends them when the socket opens (`web/modules/ws.js`). If there are more, the oldest is dropped and its bubble says so. A reload empties this queue, but the tab's own copies of the messages (next paragraph) stay and are offered again. A message with files is not queued there (`queue: false`). If it cannot be sent, the page asks the server to delete the files it had just uploaded. Files that the server has already claimed for a message stay, even if saving that message then failed.

**When the outcome is unknown.** For each message that is not confirmed the tab keeps a copy with its id, its quote and the names of its files, not their bytes (`web/modules/chat_attachments.js`). A command typed alone is not kept this way and is never offered again. It can still wait in the queue above and act when the socket opens; only Panic and the Restart button never wait there. The copy is deleted once the message is known to be handed over. After a broken connection, a refusal or a reload the bubble offers **Send again**, which repeats the same id, and **Discard**, which deletes the copy. A message that an earlier run of the program took offers only **Send as new**; a message that quotes a selected passage or part of a letter offers it as well. **Send as new** puts the words, but not the files, back into the composer, under anything already typed there. The quote comes back with them only into an empty composer, and a file or a reply that already waits in the composer stops both. My human can then review the words and decide whether to send them.

**Files of a message.** A message names its files by their stored names in `data/uploads`, never by a path. A file that is not there does not stop the message: it is saved and shows the file as unavailable. If none of its files can be used, no work starts. The server records each file's size and SHA-256 when it accepts the message, and a worker compares both again before it uses the file, so bytes that were swapped in between are refused. A model sees pictures only from copies checked this way.

**Who speaks, and where the answer goes.** A message from the page is always my human's. `chat_id` selects a room, never a different person. The server notes on which kind of screen it was written (`client_surface.normalize_client_surface`) and when it arrived (`received_at`), and both stay with the message when it starts a task or corrects a running one. Where the answer goes depends on the chat's `transport`, the return address that a messenger skill such as Telegram's leaves with the last message, and not on the screen.

**Commands.** A `command` is what a button sends, for example Restart or the switch of my own wakes. It goes straight to `enqueue_local_message`: it is not saved first, it is not echoed, and it does not wait for the messages before it. If the program ends before the command is handled, the command is lost. Its own handler, not `ws.py`, decides what it does and how it ends (§5). A command that my human types comes as `chat`, so it is saved and echoed like any message. While I am still starting, the startup code itself carries out the Restart button; a typed `/restart` works only once messages can be saved.

**Panic** waits for no confirmation, no upload and no message that is still being saved. Only a slow handler of a skill on the same socket can delay it ("Messages for skills"). The desktop app sends it once through its launcher, the program that holds the window, and a browser once over the open socket, past the queue of waiting messages. If the socket is closed or still has data to send, the page sends nothing and tells my human to check Ouroboros on the host computer. A Panic is neither kept nor repeated, because a late one could stop work that was started after it (§9).

**Which words are a command.** A message counts as a command only if the whole of it is one, such as `/restart` or `/bg stop`. `/evolve on` takes the words after it as its goal, and `/review` takes the id of a reviewer. `/panic` also acts when more text follows it, as in `/panic now`, but not as part of a name or a path, as in `/panic.md` (`ouroboros/owner_commands.py`). What the words mean never makes them a command (BIBLE P5).

### Frame addressing

`WS_MESSAGE_TYPES` in `ouroboros/gateway/contracts.py` lists the types of frames; the server sends all of them except `command`, and `GET /api/contract` gives their fields. Progress frames (`ChatOutbound`) may carry extra fields, and a missing one means "unknown", not "no".

**Which room shows it.** A room shows a frame that has its number in `chat_id` or in `also_rooms`, so one row can appear in two rooms and is still one message. `projects_changed` tells a page the number of a new Project before the page has read the list of Projects. Whether a chat belongs to a Project is looked up in the registry and stamped on the frame as `project_thread`. It is never guessed from the size of the number, because an outside chat, for example in Telegram, can have any number. A frame of an outside chat carries no stamp. What my human writes on the web in a room other than Main is stamped `room_echo`, which keeps the words from also appearing in Main. The stamp affects only what is shown, not where the message goes (`mainThreadAccepts` in `web/modules/chat_activity.js`).

A task's events get their audience when they are created (`supervisor/log_addressing.py`), so the audience is still right if the task has ended before they are sent. Room `0` means hidden. A missing number means that nobody said where the event belongs.

**Frames that add to something already shown:**
- `chat_row_saved` (`ChatRowSavedOutbound`) gives the row's address to a bubble that was shown before its row was saved, so that it can be quoted. It is not a second message.
- `message_annotation` puts a receipt on a bubble, for example where a message was routed. It is saved in a separate journal and joined to the row when history is read.
- `task_named` gives a card its name, even before the card is there, and creates no card (CLIENT_CONTRACT §5).
- `update_progress_changed` tells a page to read the state of an update again. It does not prove that the new version has finished starting.

**Messages for skills.** Their types begin with a prefix derived from the skill's name (`extension_loader.extension_surface_name()`), so a skill can imitate neither my messages nor another skill's. For every message the server looks the skill up again and checks that it may run (it is switched on, reviewed and granted) and that it is loaded, because each of these can change while a page stays open. A skill that runs in its own process handles the message there. Among handlers in my process a synchronous one runs in a thread, and only a trusted skill's asynchronous handler runs on the server's own loop. A failed handler answers with a `log` frame and never closes the socket. The socket does wait for the handler, though, so a slow one also delays what the same page sends next over this socket, a Panic included.

**A slow page delays only itself.** Each socket has one queue and one writer for the frames that go to all pages (`ws._Connection`). If a send fails, that socket is given up and `broadcast_partial_failure` is written to the log outside the loop. No record is lost, since whoever produced the event has saved what must last. Direct replies on a socket, such as a refusal, a skill's reply or the receipt of a Panic, do not go through this queue.

### Reconnect and recovery

When the connection drops, the page keeps what is on it, a draft included, and tries again at growing intervals. It also gives up a connection on which nothing has arrived for 45 seconds, because a dead one can look open; the server sends a heartbeat every 15 seconds.

**Is this still the right page?** After a reconnect, and while the socket stays closed, the page reads the state, and one rule decides whether it reloads (`decideServedPage` in `web/modules/ws.js`, CLIENT_CONTRACT §2, §5):
- My built-in page, while the built-in interface is served, compares the commit of its files (`served_ui.revision`, or `sha` if the server does not send it) with the one it knew. It reloads if the commit has changed or can no longer be determined. If there is none and never was, as in an installation without Git, it stays, although its files may be old.
- My built-in page reloads once if a restart switched to a directory or to no interface.
- A page I do not own only reconnects, because it handles its own updates.
- Under an older server that sends no `served_ui`, every page compares `sha` as the first rule describes.

A failed read proves nothing and never reloads the page. If the state can be read four times in a row while the socket stays closed, a page that was connected before reloads once in that outage, because the browser's own connection may be stuck. A page that never connected does not, or it would reload forever.

**Is this still the same data?** After a reset, or with another installation behind the same address, the code can be the same and the data different. The server therefore names the data it serves with an id, the data profile. A page that knows its profile waits until the new connection has named the same one (`connection_profile`). Only then does it send the messages that waited. If the profile is different, it drops them, says so (`outbound_dropped`) and reloads, even if the code has not changed (`_adoptServingScope`).

**Catching up.** Once connected, a visible room reads its history again and merges it with the rows it already shows; a room that is not visible at the moment does so when it is shown. The server reads in a separate thread, and a reconnect adds no row to the conversation. While the socket is closed, the page withdraws what it showed about being online and about current spend, because it can no longer know.

No frame is the only record of anything. Chat rows, results of tasks, the queue, Projects, reviews, costs and the state of skills are all saved, and each can be read again.
