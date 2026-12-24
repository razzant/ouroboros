# 4. Server API Endpoints

The page, CLI and skills reach me by these routes.

### Who is let in

Every request to my server passes one gate before a handler sees it, `NetworkAuthGate` in `ouroboros/server_auth.py`. The gate asks three questions, in this order. The first can only refuse. In the second, a key or an invitation is either accepted for its few routes or refused, and a request without one goes on to the third.

**Does the request come from a page of another site?** Any page my human has open can make the browser send requests to this computer, even though it cannot read the answers. The browser says where a request comes from in `Origin` and `Sec-Fetch-Site`, so `ouroboros/browser_boundary.py` refuses a foreign one with 403, and a WebSocket with the close code 4403. Foreign is every page whose address differs from the one to which the request was sent, so also a page on another port of this computer, a page opened from a file and a sandboxed frame such as a widget's. The check also applies to requests that come from this computer. Display-only files still pass: the interface and setup pages with their static files, the sign-in form, the script for widget frames and the copies of skills' files that the server took when it loaded them. The CLI and other programs send neither header and pass. The check reduces the danger but does not remove it. If my human reaches the server over plain HTTP under another address than `localhost` or a loopback address, browsers send no such headers with a GET, so a foreign GET looks like one from a program. And if somebody makes the host name of their own site point to this computer (DNS rebinding), their page counts as a page of this server (DEPLOYMENT "The Main Interface and a Separately Hosted One").

**Does it carry the key of a linked Ouroboros?** Another installation of Ouroboros can be linked to mine and send me messages, called letters (§12.1). Its key in `X-Ouroboros-Link` opens the routes under `/api/letters` and nothing else, and a one-time invitation opens only `POST /api/peer-links/introduce`. On this server the key and the invitation count only in a direct connection from this computer; with any other address or a proxy's header the answer is 403. A linked installation on another computer connects to a separate listener, the letters door, which serves only these routes and `POST /api/letters/channel`, which exists only there and so has no row below (§12.1, `PEER_DOOR_ENDPOINTS`).

**Does it know the password?** This question is asked only if my human has set a network password and the request does not come from a loopback address (`127.0.0.1`, `::1`). So a browser on this same computer is asked if it uses the computer's network address. The other way round, a visitor who comes through a program on this computer looks local and would not be asked. So a proxy on this computer has to send `X-Forwarded-For`, which makes the gate ask, and the Telegram bridge checks its visitors itself. `OUROBOROS_NETWORK_PASSWORD` in the environment overrides the saved setting; if neither is set, or if the environment has none and the settings file cannot be read, anyone who reaches the port is let in. A browser signs in once and keeps a signed cookie. A program may send the password with each request instead. A request with neither gets 401, and a WebSocket is refused with the code 4401. A browser reports this code and 4403 only as 1006, so a page learns from a request, not from the socket, that it has to sign in. Four things stay open without a password: `/api/health`, the sign-in page with its files, the script for widget frames, and `/auth/mcp-client.json`, by which the service that signs me in to an MCP server recognises my client (CLIENT_CONTRACT §3).

A widget's frame has no session. It reads through a **lease**, an address containing a token that opens only the files, or only the skill's own routes, for which it was issued (CLIENT_CONTRACT §11). The gate answers these reads itself and asks none of the three questions, not even the one about foreign pages, because the token in the address is all they need.

The gate itself answers some addresses that are therefore not in the tables below: `/auth/login`, `/auth/logout`, `/api/widget-assets/…` and `/api/widget-resources/…` (`AUTH_ENDPOINTS` in `ouroboros/gateway/endpoint_index.py`). The processes of skills use another listener, the Host Service (§12). No page ever receives its tokens or the token of the engine, Claudexor.

### Which interface is served

When the server starts, it decides which interface it serves: the built-in one, one from a directory that `OUROBOROS_UI_DIR` names (§7), or none. It keeps that choice until the next start (`ServedUI` in `ouroboros/server_web.py`). The saved setting may already say something else, so `GET /api/state` reports in `served_ui` what is really served: the source and, for the built-in interface, the commit its files come from. Edits that are not committed do not show in `served_ui`.

That one choice covers `/`, `/static/*`, the setup page `onboarding.html` and the sign-in page `auth/index.html`, so these pages and `served_ui` cannot disagree. If a directory has no setup or sign-in page of its own, or one that cannot be read, the built-in version of that page is served in its place. The server also puts a mark into my built-in page that says it is mine. The mark is added to the reply, never to the file. A page without it is not reloaded by me after an update; it handles its own updates (§4.1 "Reconnect and recovery").

An interface from a directory can be broken, and my human must still be able to reach setup. So the built-in setup page keeps its own files under `/onboarding/static/`, whatever is served, and `?builtin=1` opens the built-in setup or sign-in page (CLIENT_CONTRACT §2–4). The shared controls that widget authors may use (the author kit, CLIENT_CONTRACT §11) also always come from the built-in interface.

**What a browser may keep.** The main page of the built-in interface names each of its program files by version, `?v=` with 12 hex digits of the file's SHA-256 (`ProgramVersions`); the setup page does not. The page lists the exact address of every `.js` file in an import map, because a module reached under two addresses would run twice. If the version in the address is that of the bytes being sent, the browser may keep the file for a year without asking again (`private, max-age=31536000, immutable`). The server reads the bytes once and checks the version against those same bytes, so a file that changes during the request is never cached under the wrong version. Any other built-in file goes out as `private, no-cache, must-revalidate`: it is requested again each time, and an unchanged one costs only a short 304.

A `.js` or `.mjs` file always goes out as `text/javascript`, whatever the computer's own list of file types says. Some Windows computers list it as plain text; a browser then refuses the script and the page stays empty. The type is part of the version and of the ETag, so a copy that was kept with the wrong type is replaced. For a script a matching date alone is never enough for a 304.

The Telegram Mini App reaches me through the bridge of the Telegram skill, and a phone keeps only what comes from `GET /static/*`. The bridge declares in `X-Ouroboros-Telegram-Static-Versions` that it forwards the caching headers. An older bridge does not, so the page it gets carries no versions, and nothing is kept for long. Compression, described below, works through every bridge, because each passes the bytes on unchanged. After a session has ended, a phone still has the program files of the built-in interface, but the page itself and every call to the API need the session. The page also keeps some text in the browser's own storage, the newest messages of each room and unsent drafts. An open page erases this copy of the messages when the server refuses it a read. If the app was closed when the session ended, the copy stays.

**Compression.** `GzipText` compresses the text of a successful GET (200) of 1 KiB or more, for a client that accepts gzip, and makes its ETag weak (`W/…`); if the length is unknown, the size of the first chunk decides. The main page of the built-in interface is the only HTML page it compresses (`gzip_page`). The sign-in page is excluded, because it repeats the `next` address it was given, and if text from outside is compressed together with a secret, the size of the reply can give the secret away. Event streams, downloads and stored files that are not part of the interface are sent as they are.

### How to read the route tables

Each table row is one method and path and says what the call does. `tests/test_docs_sync.py` compares the rows with the declared list of routes (`HTTP_ENDPOINTS`), the static folders, the Files routes and the Host Service, in both directions: a route without a row fails, and so does a row without a route. `tests/test_gateway_parity.py` compares the declared list with what the router really mounts. Both compare addresses only. The test still passes when a handler's effect has changed, so whoever changes a handler must read its row again.

`ouroboros/gateway/router.py` collects the routes of the interface and the CLI, both WebSockets included, `server.py` adds the page and the static files, and `ouroboros/gateway/host_service.py` builds the routes for skills. For all of these except the routes for skills, the request, the reply and the refusals are declared in `ouroboros/gateway/endpoint_index.py`, and the running server publishes them as `GET /api/contract`. [CLIENT_CONTRACT](../CLIENT_CONTRACT.md) explains how a client should treat the answers.

A **passive** call starts nothing, changes nothing and asks no outside service. An answer of 202 means that the work is recorded or started, not that it is done; where it goes on, a status route says how it ended. The storage routes answer 202 even when they started nothing (`started: false`). `ANY` stands for GET, HEAD, POST, PUT, PATCH and DELETE, `WS` for a WebSocket and `STATIC` for a folder of files. Words such as room, work, helper, Main and Project are explained in §10.

### Routes: the page, state and first setup

§2 covers the first start. After an interrupted reset the setup page leads to the main page, and the routes that show, preview or save the setup refuse with 409 `reset_interrupted` until the reset is finished in Settings. The handlers are in `ouroboros/server_web.py` for the page and its files, in `ouroboros/gateway/state.py`, `onboarding.py`, `onboarding_host.py`, `settings.py` (`GET /api/onboarding`), `skill_sources.py` (starter skills), `ws.py` and `call_ws.py`, and in `ouroboros/onboarding_connections.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/` | The interface |
| STATIC | `/static/*` | Files of the interface that is being served |
| STATIC | `/onboarding/static/*` | Files of the built-in setup page, available whichever interface is served |
| STATIC | `/auth/*` | Files that the served interface brings for its own sign-in page, readable before signing in. The built-in interface has none (404). |
| WS | `/ws` | Live events and chat (§4.1) |
| WS | `/ws/call/{call_id}` | Sound and pictures of a call that `POST /api/call/open` has admitted (`call_protocol.py`) |
| GET | `/api/health` | Answers 200 as soon as the server listens, even while I am still starting; `boot` says how far the start has come (§2) |
| GET | `/api/contract` | The routes and socket messages of the running server with their shapes, except the static files and the routes for skills |
| GET | `/api/state` | What the interface shows of rooms, works and questions ("What `GET /api/state` tells") |
| GET | `/api/consciousness` | Passive. Background thinking: its status, its spend by cause, the outside conversations it watches ("places") and its recent runs ("wakes"). `switch=on` or `off` previews what that switch would change, and `localized=1` writes the preview in the installation's language. |
| GET | `/onboarding` | The setup page of the served interface, or the built-in one, which `builtin=1` always gives |
| GET | `/api/onboarding` | The built-in setup page, to be shown inside another page. 204 means that access to a model is configured and no setup is needed; it does not mean that the model answers. |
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
| GET | `/api/settings` | The current settings, when a change of each takes effect (`effects`), the tokens for a safe edit (CLIENT_CONTRACT §9) and the sources web search can use (`websearch_sources`). A secret reads back as a placeholder, and a placeholder sent back keeps the stored value. With `websearch_preview=1` the reply says instead which route a search would take now and which skill, if any, would answer it (`extension_source`). |
| POST | `/api/settings` | Saves the keys it names, except those that have a route of their own. These are skipped, and `ignored_keys` names the right route although the answer is 200. The reply is a receipt: old and new values, what waits for a restart, and the revision for the next edit (§7). A request that makes a skill the search source must repeat the `websearch_confirmation_token` of the preview, which ties the choice to the exact address that was shown. |
| POST | `/api/settings/secret` | Returns one stored secret in clear text to anyone who may use the app (§3.2). Writes nothing. |
| GET | `/api/settings/github-origin` | Passive. Where the local copy of my code points, and the saved choice; `HEAD` gives the status without a body |
| POST | `/api/settings/github-origin` | Connects or creates the GitHub copy of my code after a preview and a confirmation of that destination, or keeps my code local. It pushes nothing. After a timeout the outcome is unknown: GitHub and the local copy have to be looked at before trying again (CLIENT_CONTRACT §9). |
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

These choices belong to the installation, so every page and device sees the same ones. The Light model makes missing translations in the background with paid requests: choosing a language other than English starts this, and so do reported phrases, an import and a regeneration. The handlers are in `ouroboros/gateway/contributions.py`, `ui_preferences.py`, `ui_holds.py`, `ui_i18n.py` and `desktop_autostart.py`; `ouroboros/server_web.py` answers `/api/ui/config`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/ui/contributions` | What skills add to the interface now: controls, speech providers and offers, with my human's choices about them |
| GET | `/api/ui/config` | The `OUROBOROS_UI_PUBLIC_*` values that the server's operator publishes to its pages. The server reads them once at the start, whichever interface is served, and the reply is never cached (CLIENT_CONTRACT §2). |
| GET | `/api/ui/preferences` | Saved preferences of the interface. A page that names the version it holds gets 304 while nothing has changed (CLIENT_CONTRACT §9). If the file cannot be read, the answer holds defaults with `unreadable: true`, which nobody chose, and the log gets one warning until it can be read again. |
| POST | `/api/ui/preferences` | Saves the preferences it names. Other open pages are told only when the contributions or the pinned models change; the rest they see at their next read. |
| POST | `/api/ui/holds` | A page names the skill code or app card that it did not start, because the last page that started it froze or crashed. The host records that once, as a System row in the room that owns the item. |
| GET | `/api/ui/i18n` | The language of the interface and the saved translations. It never makes a translation. |
| POST | `/api/ui/i18n/language` | Sets the language of the installation (`OUROBOROS_UI_LANGUAGE`) and tells every open page (`ui_language_changed`). It takes a tag, a name or a description; a name the host does not know costs one paid request to the small Light model. |
| POST | `/api/ui/i18n/missing` | A page reports phrases without a translation, and they are translated in the background |
| POST | `/api/ui/i18n/import` | Replaces the imported translations with those in a file |
| GET | `/api/ui/i18n/export` | The translations of one language as a file; English has none and answers 404 |
| POST | `/api/ui/i18n/regenerate` | Drops the translations a model made and has them made again in the background. My human's own words and imported ones stay. |
| GET | `/api/desktop/autostart` | Whether the app starts when my human signs in to the computer; `unavailable` with the reason without the desktop app |
| POST | `/api/desktop/autostart` | Changes in the operating system itself whether the app starts at sign-in. No setting holds a copy of this, and the owner audit log records the change (`owner_audit`) |
| GET | `/api/desktop/background` | Whether I keep running when the window is closed; `unavailable` with the reason where the host has no such choice, as on Linux or without the desktop app |
| POST | `/api/desktop/background` | Saves whether I keep running when the window is closed, as `OUROBOROS_DESKTOP_KEEP_RUNNING` and in the owner audit log |

### Routes: skills, widgets and skill sources

§13 covers what each gate of a skill proves. Installing, updating, removing, reviewing, granting and switching a skill wait in one queue, so two of them never work on the same files at once; `GET /api/skills/lifecycle-queue` shows it. While the models of a review read, the next ones go ahead. The handlers are in `ouroboros/gateway/extensions.py`, `widgets.py`, `widget_assets.py`, `contributions.py`, `marketplace.py`, `skill_sources.py`, `skill_my_skills.py`, `skill_publish.py` and `sign_in.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/extensions` | Every installed skill with its review, its grants and what is live. Fetches nothing. |
| GET | `/api/extensions/{skill}/manifest` | The manifest of one skill |
| GET | `/api/extensions/{skill}/module/{entry:path}` | One reviewed `.js` or `.mjs` file of a live widget, from the text captured when the widget was registered. Any origin may load it (`Access-Control-Allow-Origin: *`), because the frame of a widget has no origin of its own. |
| GET | `/api/extensions/{skill}/ui/{revision}/{path:path}` | One captured file of a skill's page module, for the live revision only |
| GET | `/api/extensions/{skill}/settings_section` | The fields that a loaded skill adds to Settings. For a skill that is not loaded the list is empty. |
| ANY | `/api/extensions/{skill}/{rest:path}` | A route of the skill itself (§13). If the skill should run but is not loaded, the call loads it first. A page that was made for an earlier load of the skill gets 409. |
| GET | `/api/widgets` | Passive. The live widgets and the cards pinned beside them; never cached (`Cache-Control: no-store`) |
| POST | `/api/widgets/fault` | A page reports that a widget failed. The size and the number of such rows are limited. |
| GET | `/api/widget-bridge.js` | The script through which a widget's own page talks to the page around it. It is public and grants nothing. |
| POST | `/api/widgets/asset-leases` | The page around a widget opens a lease: an address under which the frame reads the widget's files, or its own skill's routes, read only, without my human's session. It ends after two minutes unless it is renewed. A lease for routes can be opened again under its old token until it is revoked or my human signs out; a lease for files always gets a new one. |
| POST | `/api/widgets/asset-leases/{op}` | Renews or revokes a lease, as `op` says |
| GET | `/api/skills/daemons` | The companion processes of skills and their state |
| GET | `/api/skills/lifecycle-queue` | What the queue is doing and what it did last since this server started. A job that is missing after a restart may have ended either way. |
| POST | `/api/skills/{skill}/toggle` | Switches a skill on or off. Switching on needs its review and its grants and installs its packages; if the skill then cannot start, a first switch-on is taken back. |
| POST | `/api/skills/{skill}/delete` | Deletes a skill that was made on this computer, with its files, its grants and its sign-ins, for good. A skill that came from a source is refused, also when it was edited here; the next route removes it (§13). |
| POST | `/api/skills/{skill}/uninstall` | Removes a skill that was installed from a source or came with me, with its files. Its grants and its sign-ins to services stay (§13). |
| POST | `/api/skills/{skill}/update` | Brings the release that the skill's source offers. `replace` starts a job that replaces the files, `merge` starts a work of mine that joins the release with the local changes, and `keep` only skips this release. The answer names what was started, not a finished update. |
| POST | `/api/skills/{skill}/review` | Has models review the skill's current files, which costs money, or joins the review of these files that already runs. 200 does not mean that it passed (`status`). A review that admits the files also installs the packages and switches on a skill that waited for it. If the request names a review that has stopped, only its stopped reviewers continue, over the files that were recorded for that review. |
| GET | `/api/skills/{skill}/review-history/{job_id}` | One finished review, for its row in the chat. It comes from the review ledger, and for a review older than the ledger from the end of `review_history.jsonl`. |
| POST | `/api/owner/skills/{skill}/attest-review` | My human accepts the skill instead of a review by models. The checks that need no model still run and can refuse. |
| POST | `/api/skills/{skill}/grants` | Grants the keys and permissions the request names; the current manifest must ask for each of them. A skill that was waiting for them can be switched on by this. |
| GET | `/api/skills/{skill}/mcp-connect` | Passive. Shows what connecting the MCP server of a skill would change |
| POST | `/api/skills/{skill}/mcp-connect` | Connects the MCP server of a skill after one confirmation of the preview and switches MCP on. If other servers would start with it, the request must confirm them too. |
| POST | `/api/skills/{skill}/reconcile` | Checks again whether an installed skill may load, also after an earlier failure, and loads or unloads it accordingly |
| POST | `/api/skills/{skill}/publish-preflight` | Says whether the skill can be published and where it would go. Changes nothing. |
| POST | `/api/skills/{skill}/publication/clear` | Deletes the local record of a publication; the pull request and the files stay |
| GET | `/api/marketplace/clawhub/search` | Searches the ClawHub registry over the network |
| GET | `/api/marketplace/clawhub/info/{slug:path}` | One skill of ClawHub |
| GET | `/api/marketplace/clawhub/preview/{slug:path}` | What the registry says about one ClawHub skill before an install. Its files are neither fetched nor checked. |
| GET | `/api/marketplace/clawhub/installed` | The skills installed from it |
| GET | `/api/marketplace/ouroboroshub/installed` | The skills installed from the hub, in an older format that no longer changes, for older clients |
| POST | `/api/marketplace/clawhub/install` | Installs a skill of ClawHub and has models review it, which costs money, unless `auto_review` is false. It answers when all this is done; whether the review passed stands in `review_status`. |
| POST | `/api/marketplace/clawhub/update/{name}` | Updates a skill installed from ClawHub and has models review it again, which costs money |
| POST | `/api/marketplace/clawhub/uninstall/{name}` | Removes a skill installed from ClawHub |
| GET | `/api/skill-sources` | The sources of skills, the trust each has and the state of its local copy. An old copy starts a fetch in the background. |
| POST | `/api/skill-sources` | Adds a source. The address is read once before it is saved, and a repository is then fetched in the background. |
| POST | `/api/skill-sources/my-skills` | Makes the repository `ouroboros-skills` of my human's GitHub account a trusted source, and creates it there, private, if it does not exist |
| POST | `/api/skill-sources/probe` | Reads an address or a folder once and saves nothing. If it cannot be read, the answer is still 200, with `error`. |
| POST | `/api/skill-sources/{source_id}` | Changes a source or its trust; skills installed from it stay as they are |
| POST | `/api/skill-sources/{source_id}/remove` | Removes a source; its installed skills keep working |
| POST | `/api/skill-sources/{source_id}/refresh` | Starts a fetch in the background and answers at once |
| GET | `/api/skill-catalog` | What all sources offer, from the local copy. An old copy, or `refresh=1`, starts a fetch in the background. |
| GET | `/api/skill-catalog/search` | Searches the local copy of what all sources offer and starts a fetch of the sources in the background. ClawHub is asked over the network, and its failure is reported beside the other results. |
| GET | `/api/skill-catalog/item/{source_id}/{name}` | One offered skill in detail. What the local copy does not hold is fetched first, from the author's repository or from ClawHub. |
| POST | `/api/skill-catalog/install` | Installs one offered skill and answers with the started job. The skill is switched on as soon as it may run, unless `turn_on_when_ready` is false. If its source is not trusted, models review it first, which costs money. |
| POST | `/api/sign-in` | One step of a skill's sign-in to a service: begin, complete, cancel, forget the account here or also revoke it at the service. It also saves and removes the clients my human registered at a service. A refused step is still 200, with `ok: false` (§13). |
| GET | `/api/sign-in/status` | Passive. The accounts that are signed in. If the saved record cannot be read, it answers 503 and never an empty list (§13). |
### Routes: the engine, its accounts and remote engines

The engine, Claudexor, carries delegated runs and owns the accounts they use. A page that only looks must not start the engine, so every GET here is passive, except where its row says otherwise. These routes pass on what the engine answers, its refusals included, and never show the token with which the server speaks to it. For an engine on another computer the answer is 200 even if the step failed; `ok`, `closed` or `outcome` in it says how it went. The handlers are in `ouroboros/gateway/claudexor_accounts.py`, `claudexor_quota.py`, `claudexor_credits.py`, `harness_maintenance.py` and `engine_connections.py`; the silent period is a setting and is saved in `owner_settings.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/claudexor/status` | Whether the engine runs, why it last ended and how much memory it uses (`last_exit`, `memory`, §9), its accounts, and what is known of the models each can use (§3.2). It never starts the engine. If the engine does not answer, the lists are old or empty, and `reads` says so; an empty list then does not mean that there are no accounts. |
| POST | `/api/claudexor/wake` | Starts the engine if it does not run, then answers like the status. If the engine has not been installed on this computer yet, it is installed first, which can take minutes. |
| GET | `/api/claudexor/restart` | Shows which runs a restart would end, those of other programs included. If the engine does not answer, their number is unknown (`runs.status`), which does not mean that there are none (CLIENT_CONTRACT §13). |
| POST | `/api/claudexor/restart` | Stops the engine with every run and model request on it, also those of other programs, then starts it again. It needs the `token` of that preview; if what it showed has changed, nothing is stopped and a fresh preview comes back. 200 proves neither step: `restart.stop` says whether the old engine ended, `restart.serving` whether one answers now. After a lost reply, read the status instead of sending it again. |
| POST | `/api/claudexor/quota/refresh` | Reads the quota of one account, or of all, afresh from the vendor. A request made while the same one is running joins it (§3.2). |
| POST | `/api/claudexor/account-resets` | Uses up one of the early quota resets that the account it names has left; this cannot be undone (§3.2). The same `Idempotency-Key` with the same body gets the same receipt, so a lost reply never costs a second reset. |
| GET | `/api/claudexor/account-resets/{operation_id}` | The receipt of that reset (§3.2). While its `state` is `running`, the outcome is still open. |
| GET | `/api/owner/claudexor/account-credits` | Whether an account may continue on paid credits after its subscription limit, read from a running engine only (CLIENT_CONTRACT §13) |
| PATCH | `/api/owner/claudexor/account-credits` | My human gives or withdraws that consent for the revision shown. After a lost reply the page reads the consent again instead of repeating the change. |
| GET | `/api/claudexor/maintenance/harnesses` | The agent programs the engine runs: the version in use, the newest one, what can be done and the last receipt. `checkLatest` is the one exception to passive here: it asks the vendors over HTTPS. |
| POST | `/api/claudexor/maintenance/operations` | Installs the latest or an exact version of one of them and answers 202 with a handle. The same `Idempotency-Key` with the same body joins the same operation, so the caller keeps both until the outcome is known. A refusal says nothing about an earlier attempt (§6). |
| GET | `/api/claudexor/maintenance/operations/{operation_id}` | What the engine has recorded of that operation |
| POST | `/api/claudexor/maintenance/operations/{operation_id}/cancel` | Asks the engine to cancel it. The acknowledgement does not prove that it has ended. |
| POST | `/api/claudexor/login` | Starts signing an account in. It starts the engine if needed, and if the vendor's program is missing, it installs it first, which can take minutes. Every call may start another sign-in, so it must not be retried blindly. |
| GET | `/api/claudexor/login/{job_id}` | The state of that sign-in, with the code to enter at the vendor if there is one |
| DELETE | `/api/claudexor/login/{job_id}` | Cancels a sign-in that is under way |
| POST | `/api/claudexor/login/{job_id}/input` | Passes on what my human typed for it |
| POST | `/api/claudexor/login/{job_id}/reconcile` | Settles whether a sign-in whose end is unclear has really ended |
| DELETE | `/api/claudexor/credential-profiles/{harness}/{profile_id}` | Removes one account from the engine. The vendor's own sign-in on this computer may remain; the receipt says so. |
| PATCH | `/api/claudexor/credential-profiles/{harness}/{profile_id}` | Switches one account on or off |
| GET | `/api/engine-connections` | The saved engines on other computers with the last known state of each, the sessions this installation has there, and the files that still wait there. It contacts none of these computers. |
| GET | `/api/engine-connections/ssh-hosts` | The host names in the SSH configuration of this computer |
| POST | `/api/engine-connections/{name}/check` | Checks whether that engine runs. If no tunnel to it is open, one is opened over SSH and stays open. It never starts an engine. |
| POST | `/api/engine-connections/{name}/disconnect` | Closes the tunnel at this end; the engine and its runs continue. It is opened again by the next use of that engine, and by the renewal every five minutes while a session of mine runs there. |
| GET | `/api/engine-connections/{name}/catalog` | What one remote engine offers, through a tunnel that is already open. Without a tunnel the answer is `offline`, not an empty list. |
| POST | `/api/engine-connections/{name}/test-session` | Runs one tiny read-only session on a remote engine. It is a real run and can use up subscription quota, and every call starts another one, so it must not be retried blindly (§6). |
| POST | `/api/engine-connections/{name}/preflight` | Reads what an install there would find: the folder, the user and the exact build. It installs nothing there, but if the Claudexor command is missing on this computer, it may first be installed here. |
| POST | `/api/engine-connections/{name}/install` | After my human's press confirms the build that was shown, named by its digest, Claudexor installs itself there without `sudo` and starts nothing |
| POST | `/api/engine-connections/{name}/silent-period` | Sets how long new sessions there go on after they have lost contact with this computer. It is saved only for an engine that my human trusts, and only for the one that was shown (CLIENT_CONTRACT §13). |
| POST | `/api/remote-sessions/{invocation}/permission` | Changes how long one running session goes on after it has lost contact with this computer. The change holds there only if `outcome` is `set`; if that computer could not be reached, it is sent again with the next renewal, and until then the old limit holds. After a Stop or Panic it is refused. |
| POST | `/api/remote-sessions/{invocation}/release-copy` | Gives up the files of one remote session that are still on the other computer, so that the copy there, and those files with it, may be deleted |
| GET | `/api/update/remote-impact` | What applying an update, restoring an older version or replacing my code would do to the connected computers, for the page that asks my human to confirm it. With `engine=1` it also says what would happen to the engine on this computer. |

### Routes: places, letters and linked installations

A **place** is an outside conversation, or all conversations of one account, that my human connected, a **circle** groups places, and a **connector** is the skill that brings them; §12.1 covers all three and links. The routes under `/api/letters` are for a linked Ouroboros, which shows the key of its link, and `POST /api/peer-links/introduce` is opened by the token of an invitation. Every other route here is for my human, and a link's key does not open it. The handlers are in `ouroboros/gateway/places_api.py` and `peer_letters_api.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/places` | The connected places, the circles and the connectors that could add a place |
| POST | `/api/places` | Connects a place through an installed connector. If that place is connected already, nothing changes: the answer shows it, with 409 if the request also brought a note, a description or a circle. |
| POST | `/api/places/{place_id}` | Changes my human's choices for one place; either all the changes are saved or none |
| GET | `/api/places/{place_id}/rooms` | The rooms of a place from which something has arrived (§12.1). If `coverage` names an import or gaps, rooms can still be missing. |
| DELETE | `/api/places/{place_id}` | Disconnects a place. The history of its rooms stays, but my human's choices for it do not: connected again, it starts anew (§12.1). |
| POST | `/api/circles` | Adds a circle |
| POST | `/api/circles/{circle_id}` | Changes the name, the words or the model of a circle |
| DELETE | `/api/circles/{circle_id}` | Deletes a circle. Its places stay connected and leave the circle. |
| POST | `/api/letters` | Takes a letter from a linked Ouroboros: work to do, an answer to a question that such work asked, or a message. One letter id has one outcome, so after a 503 the sender sends the same letter again (§12.1). |
| GET | `/api/letters/{letter_id}` | The state of that letter, with a question addressed to its sender |
| GET | `/api/letters/{letter_id}/state` | Only the state of a letter and none of its words; its sender reads it back after a Stop. Like the other reads of a letter it also answers while the link is paused. |
| GET | `/api/letters/{letter_id}/result` | The result of the work that a letter started, once it is done; until then 409 with its `state`, and for good if the work failed or was cancelled. `result_available: false` means that this link is given no answer now. |
| POST | `/api/letters/{letter_id}/cancel` | The sender stops the work its letter started, with its helpers. It cannot stop my human's work. |
| POST | `/api/peer-links/invite` | Makes a one-time invitation for another Ouroboros (§12.1) |
| POST | `/api/peer-links/accept` | Accepts an invitation that my human received; with `preview: true` it only shows it |
| POST | `/api/peer-links/connect-ssh` | Performs both sides of the introduction over SSH |
| POST | `/api/peer-links/introduce` | The other side's half of an introduction, admitted by the token of the invitation |
| GET | `/api/peer-links/door` | The address of the encrypted letters door, if one is running |
| GET | `/api/peer-links/{link_id}` | The state of one link's pairing |
| POST | `/api/peer-links/{link_id}/remote-code` | Reads the other side's code, for a link made over SSH |
| POST | `/api/peer-links/{link_id}/confirm` | My human confirms on this side that both show the same code; before that no letter passes here. The other side needs its own confirmation, which `confirm_remote: true` gives at once for a link made over SSH. |
| POST | `/api/peer-links/{link_id}/revoke` | Ends the link on this side. With `revoke_remote: true` it then also tries to end it on the other side, which works only for a link made over SSH from here; `remote_revoked` says whether it did. |
| POST | `/api/peer-links/{link_id}/reconnect` | Wakes the connection of a link again and waits a few seconds. 200 does not mean that it is connected; `link` in the answer says how it stands. |

### Routes: Windows hosting

These routes prepare a Windows computer to be reached from others (§12.1, CLIENT_CONTRACT §11). They exist on every platform, but elsewhere the status answers `supported: false` and every change is refused with 501. A change is made only after my human has approved its **preview**, which is the server's own description of that one change. The approval is given in the desktop app on that computer and is used up by the change. Changes to my human's passkeys can also be approved from another device with a passkey, and so can changes to their own keys if their Windows account is not an administrator. The first passkey needs the desktop app. The handlers are in `ouroboros/gateway/win_hosting.py` and `win_hosting_passkeys.py`; each change is written to the owner audit log (`owner_audit`).

| Method | Path | What it does |
|---|---|---|
| GET | `/api/windows-hosting/status` | Passive. What is ready, what is missing and what is in progress |
| POST | `/api/windows-hosting/preview` | Describes one change and changes nothing. `remote` in the answer says whether a passkey can approve it or only the desktop app on that computer. The preview is good for five minutes. |
| GET | `/api/windows-hosting/preview/{preview_id}` | Whether one preview has been approved |
| POST | `/api/windows-hosting/enable` | Switches hosting on or off. Switching on also installs the `ouroboros` command, makes the app start at sign-in and keep running, and opens the letters door; switching off ends only hosting and the door. 200 comes even if a step failed; `steps` says which. |
| POST | `/api/windows-hosting/setup` | Sets the computer up. It answers 202, and Windows asks once for administrator rights if a step needs them. |
| POST | `/api/windows-hosting/undo` | Reverses the recorded setup. It answers 202, and Windows asks for administrator rights unless only keys of this account were added. |
| POST | `/api/windows-hosting/authorize-key` | Authorizes one public key; 202 if the account is an administrator, because Windows must ask first |
| POST | `/api/windows-hosting/revoke-key` | Removes one key that was added through these routes to the account's own key file. For an administrator account it is refused, because its keys lie in a list that all administrators share; there only Undo or my human can remove one. |
| POST | `/api/windows-hosting/commands` | Gives the same setup as commands to copy. Changes nothing. |
| GET | `/api/windows-hosting/passkeys` | The passkeys that can approve changes to my human's own keys and passkeys |
| POST | `/api/windows-hosting/passkeys/register/begin` | Starts registering a passkey for the page's `https` address |
| POST | `/api/windows-hosting/passkeys/register/finish` | Completes the registration. The passkey approves nothing until it has been added. |
| POST | `/api/windows-hosting/passkeys/add` | Makes a registered passkey an approver, after its preview was approved |
| POST | `/api/windows-hosting/passkeys/remove` | Removes one passkey or all, and withdraws their approvals that are still unused |
| POST | `/api/windows-hosting/passkeys/approve/begin` | Starts approving a `remote` preview with a passkey |
| POST | `/api/windows-hosting/passkeys/approve/finish` | Completes the approval. The device must have verified the person (python-fido2), and a passkey that counts its uses must show a higher number than last time. |

### Routes: works, decisions, cards and schedules

§5 and §6 cover what happens to a work; these are the calls behind its buttons. A press on a work or a card carries an id that the page keeps (`stop_action_id`, `action_nonce`, `request_id`), so sending it again joins the same press. Resume, a new schedule and a command have no such id: after a lost answer the state has to be read first. The handlers are in `ouroboros/gateway/tasks.py` and beside it `task_events.py`, `task_reviews.py`, `task_archive.py`, `task_model.py`, `task_model_wait.py`, `task_hurry.py`, `task_pause.py`, `task_continue.py`, `task_close.py`, `task_owner_keep.py`, `task_decision.py`, `routing_decision.py`, `card_decision.py`, `secret_decision.py`, `cards.py`, `schedules.py`, `call_ws.py` and `control.py`.

| Method | Path | What it does |
|---|---|---|
| POST | `/api/tasks` | Starts a task for a program that has no chat; 200 means that it is queued. The caller should send a `task_id` of its own. After a lost reply or a 503 `unconfirmed` the task may run, even while asking for it gives 404, so the same work must never be sent under a new id. |
| GET | `/api/tasks` | The queue and the newest saved tasks: 50 unless `limit` says otherwise, all with `limit=0`. `queue_only=1` gives the queue alone, which is what a screen that polls needs. |
| GET | `/api/tasks/{task_id}` | One task in detail. `review_wait=<id>` asks only about that wait for reviewers and does not load the rest (CLIENT_CONTRACT §7). |
| GET | `/api/tasks/{task_id}/reviews` | The saved reviews of the task, page by page, with a mark where a record cannot be read |
| GET | `/api/tasks/{task_id}/reviews/skill/{job_id}` | One saved skill review of the task as text |
| GET | `/api/tasks/{task_id}/reviews/{record_id}/{seat_id}` | One reviewer's saved text, selected by its checksum and never by a path |
| GET | `/api/tasks/{task_id}/events` | The events of a task as a stream, continued from a number (`cursor`). It closes after `wait` seconds even while the task is at work, and a row saved late can be missed, so a new program takes the POST below. |
| POST | `/api/tasks/{task_id}/events` | The events of a task as a stream, continued from the full cursor of the last event handled, so that no late row is missed. It changes nothing (§3.1). A `task_result` can also describe a task that is still at work; its `status` tells. |
| GET | `/api/tasks/{task_id}/artifacts/{name}` | One file that belongs to the task, from its own store or from the private data folder in which it worked, if my record of the task names that folder. A helper's files are asked for under the helper's own id. The path is opened without following links, on Windows through relative handles. An SVG is shown in a sandbox, and a web page or XML file is offered only as a download, so neither can act as a page of mine (`gateway/task_archive.py`). |
| POST | `/api/tasks/{task_id}/cancel` | Stops one task at once. `cascade: true` stops its helpers too, and `stop_policy: finalize_then_cancel` lets it finish its answer first (§5). 202 means that the Stop is saved and the end is not confirmed yet; the detail of the task says how it ended. |
| POST | `/api/tasks/{task_id}/hurry` | Asks a running task to finish soon, without words in the chat (§5) |
| POST | `/api/tasks/{task_id}/model` | Changes the main model of one work: gives it a model of its own or lets it follow Main's again. While a fallback model answers, the work can also return to its own model, wait for that one or keep the fallback. `processing` changes the processing tier alone (`ouroboros/gateway/task_model.py`). |
| POST | `/api/tasks/{task_id}/pause` | Asks a work and its helpers to pause (§6). The answer proves only that the request is saved; `state` says `paused` once everything has settled. |
| POST | `/api/tasks/{task_id}/continue` | Starts a successor to a work that ended unfinished (§6). A timeout is not a refusal: repeat it with the same `action_nonce`. |
| POST | `/api/tasks/{task_id}/resume` | Lets a paused work continue under the same id. If the answer is lost, read the task before anything else (CLIENT_CONTRACT §8). |
| POST | `/api/tasks/{task_id}/owner-keep` | Protects the files of exactly this task from cleanup, or ends that protection (`OwnerKeepRequest`). It deletes nothing itself. |
| POST | `/api/call/open` | Starts a live call as a turn of the room, or joins the running one, while Calls (beta) is on (§13.1) |
| POST | `/api/decisions` | My human's answer to a question or a press on a card. The answer is saved separately from what is done with it (§5), and a press keeps apart what was chosen, what a field already contained and what was newly typed ([CLIENT_CONTRACT](../CLIENT_CONTRACT.md) §7). |
| POST | `/api/decisions/secret` | Receives a skill's secret from the form that my human filled in. The value goes to Settings and nowhere else; with `allow` the same press also grants the skill what it asked for. If the outcome is unknown, `status` has to be read before saving again. |
| GET | `/api/cards/{card_id}` | What a **living card** shows now and which of its buttons were pressed. Its author can change such a card after it was shown (CLIENT_CONTRACT §5). |
| GET | `/api/cards/{card_id}/app` | The HTML of a card's app as plain text for a sandboxed frame. It is never served as a page (`text/plain`, `nosniff`, `no-store`). |
| POST | `/api/cards/{card_id}/pin` | Keeps a component card on Widgets as it looks now; later changes of the card do not reach that copy |
| DELETE | `/api/cards/{card_id}/pin` | Takes a component card off Widgets |
| GET | `/api/schedules` | The scheduled tasks |
| POST | `/api/schedules` | Adds a schedule, or changes the one whose `id` it names. Without an `id` every call adds another, so after a lost answer the list has to be read first. |
| POST | `/api/schedules/{schedule_id}/action` | Pauses (`disable`), withdraws (`delete`) or restores a schedule, with a reason; none of these starts a run now. A refusal is also 200: `ok` and `status` tell. This route is the only way to hand a schedule that I created over to my human (`make_owner`, §5). |
| DELETE | `/api/schedules/{schedule_id}` | Withdraws a schedule: it starts no new run, a run that has already started goes on, and the schedule can be restored until it is removed for good. A refusal is also 200 (`ok`). |
| POST | `/api/command` | Runs a command such as `/restart`, or puts a program's note into a room under the program's own name (`author` with `text`). Any other words in `cmd` count as my human's own message in Main. All but Panic are queued, so 200 means accepted and not done. Panic is never queued: `persisted: true` says that it is saved for the next start as well, and after a 503 `panic_unconfirmed` I stop all the same, so it is never sent again. |
### Routes: Projects and conversations

A Project is a room with its own works and usually its own folder (§3.1), and every conversation is read by its chat number., and every conversation is read by its chat number. The handlers are in `ouroboros/gateway/projects.py`, `history.py`, `chat_receipts.py`, `chat_archive.py`, `chat_search.py` and `recall.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/projects` | Lists up to 200 Projects, or all of them with `all=1`, or finds one. A registry that cannot be read is an error and never an empty list, but a single unreadable row is only left out. So only `complete: true`, which `all=1` adds, proves that a Project does not exist (CLIENT_CONTRACT §6). |
| POST | `/api/projects` | Creates a Project with a new folder, an existing folder on this computer, a cloned repository or no folder; if nothing is chosen, its first work makes one. If an active Project already has the name, nothing is created: the answer is that Project, or 409 if a folder or repository was given. |
| POST | `/api/projects/from-task` | Turns a work into a Project, or returns the one it already has, which a `name` in the request then renames. Without a `name` a model may be asked once for a title; if none comes, the work stays in Main (409). |
| POST | `/api/projects/{project_id}/update` | Changes the name, the pin or whether the room is closed |
| POST | `/api/projects/{project_id}/delete` | Starts deleting a Project: no new work is admitted, running work is stopped, and the room is marked deleted. The conversation, the folder and my memory stay, but the Project cannot be brought back. |
| GET | `/api/projects/{project_id}/folder` | Inspects the folder of one Project now, with Git inside its execution environment when the folder is mapped there. It is too expensive to poll for display (DEPLOYMENT "Execution domain"). |
| POST | `/api/projects/{project_id}/folder` | Gives an existing folder to a Project that has none or whose folder is missing or unusable, or records that it keeps none. A folder that works cannot be changed here (409). No file is moved, and work already admitted keeps its folder. |
| GET | `/api/fs/dirs` | Lists the server's folders and says which are Git repositories, so that a page can choose a folder for a Project even from another device (CLIENT_CONTRACT §6) |
| GET | `/api/chat/history` | The saved rows of one room, a page at a time |
| GET | `/api/chat/receipts` | For messages that were shown before they were saved: which are saved now, and at which address (`gateway/chat_receipts.py`, `ChatReceiptsResponse`, CLIENT_CONTRACT §5). A message missing from the answer may still be waiting; it is not proved lost. |
| GET | `/api/chat/archive` | Saved messages of Main or of another room, only to read, for the time in which Main's history cannot be read because the registry of Projects is unreadable. It shows only what the records surely place in that room, so most of my replies are missing. At other times it answers `not_needed`. |
| GET | `/api/chat/search` | Saved messages of one room that may contain the words, newest first; the page decides which really match. One answer covers only a stretch of the room, so an empty one with `has_more` is not the end of the search. |
| GET | `/api/recall` | Lets a program on this computer find old conversations by words, in every room, without waking me. Only a direct connection from this computer is served, whatever the network password (CLIENT_CONTRACT §5). |

### Routes: files and uploads

The Files page and its routes work inside one chosen folder, which is called the root. A path is resolved before it is used. A link to another place inside the root works like the target itself when it is listed, read, downloaded or saved. If it is deleted, copied or moved, only the link is, and the target stays. A link that leads outside is listed (`is_symlink: true`), but a request that names it, or a path through it, is refused; if the folder around it is deleted, copied or moved, the link goes with it as a link. If no usable root is set, requests from a loopback address get the home folder, which includes a phone behind the Telegram bridge. Any other request is refused with 400.

A file that was sent into a chat is different. It is stored in `data/uploads` and opened by the name under which it is stored, 32 hex digits, `_` and its own name (`?upload=<id>`, `chat_uploads.open_upload`), so an old conversation keeps its files when the root changes or no longer exists.

The handlers are in `ouroboros/gateway/files.py`. `tests/test_gateway_parity.py` keeps these routes (`file_browser_routes()`) equal to their entries in `endpoint_index.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/files/list` | One folder, up to 500 entries. If `truncated` is true, there may be more; `filter` looks through all the names. |
| GET | `/api/files/read` | The text of a file, for the editor. If `truncated` is true, it is only the beginning, and what is not UTF-8 is replaced by signs; saving such a text back would damage the file. |
| GET | `/api/files/content` | A file to display, such as a picture |
| GET | `/api/files/download` | A file to save. With `upload` it returns a file sent into a chat instead, whatever the root is. |
| POST | `/api/files/upload` | Uploads a file into a folder; a name that is taken gives 409 |
| POST | `/api/files/mkdir` | Makes a folder |
| POST | `/api/files/write` | Saves a text file whole over what stands there now, even if that has changed since it was read. A file that does not exist is made only with `create`. |
| POST | `/api/files/delete` | Deletes a file, or a folder with everything in it, for good |
| POST | `/api/files/transfer` | Copies or moves a file or folder, as `mode` says; a name that is taken at the destination gives 409 |
| POST | `/api/chat/upload` | Takes a file that a message is about to carry |
| DELETE | `/api/chat/upload` | Deletes such a file while it still waits for its message. A file that no longer waits is kept and gives 409. After a restart that is every file stored before it, so 409 does not prove that a message was sent. A file that is not there gives 404. |

### Routes: updates, money, disk and logs

Reading never changes the installation. The update status and the count of storage are returned as last recorded, and a separate call fetches or measures. What tasks left running and the free space are read at that moment. The handlers are in `ouroboros/gateway/control.py`, `cost_breakdown.py`, `storage.py`, `kept_services.py` and `logs.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/update/status` | Passive. What is known of my version and of a newer one, with the letter about it if one has been written. If the folder I run from cannot be proved to be my own checkout, the answer says that (`git_checkout_unverified`) and nothing about an update (§8). |
| POST | `/api/update/check` | Fetches and looks for a newer version. A failed check is also 200: only with `check_ok: true` does `available: false` mean that nothing is newer. The background check every 6 hours is separate and continues as before (§5). |
| POST | `/api/update/preflight` | Tries the merge in a separate copy and says which way it can go |
| POST | `/api/update/description` | Has me write what the update brings, as one ordinary task |
| POST | `/api/update/apply` | Applies exactly the plan that was shown: it stops running work and restarts, or starts a reviewed task if files conflict. 200 does not prove the update; `status` says which of these happened, and `running_sha` after the restart shows the version. |
| GET | `/api/git/log` | The commits and releases Recovery offers, read from the checkout that has been verified as mine (§8) |
| POST | `/api/git/rollback` | Restores a chosen version: it interrupts running work and restarts me. It first checks that no other Git command is at work and that the checkout is mine, and a refusal there stops nothing; a later one says what became of the work (§8). It must not be sent twice. |
| POST | `/api/git/promote` | Marks my current commit as the stable version to fall back on, under the same lock as an update (§8) |
| GET | `/api/reset` | The state of a reset of all data (CLIENT_CONTRACT §15) |
| POST | `/api/reset/v1` | Starts the reset of all data after my human's confirmation, and restarts. 200 means requested: the outcome is in `GET /api/reset`, and the request must never be sent again (CLIENT_CONTRACT §15). |
| POST | `/api/reset` | The older form of the reset, always refused |
| GET | `/api/evolution-data` | The history of my versions and how my code and memory grew, from the saved copy; new tags or `force` start one new measurement in the background. Until the first one has ended the list is empty (`cached: false`). |
| GET | `/api/cost-breakdown` | What was spent in all. `period` adds a view of the last 24 hours, 7 days or 30 days beside these totals and does not narrow them. If the ledger cannot be read, the answer is 503 and the spend is unknown, not zero; a view that alone cannot be read comes with 200 and `available: false` (CLIENT_CONTRACT §15). `route_preferences` lists the provider preferences of routes, also when nothing was spent. |
| GET | `/api/storage` | Passive. The last count of what fills the disk and the free space now. `count` names the count a page already holds, which is then left out. |
| POST | `/api/storage/measure` | Starts a full count in a separate process or joins the running one |
| POST | `/api/storage/measure/cancel` | Ends the running count and keeps the last finished one |
| POST | `/api/storage/free/preview` | Starts a list of what could be removed now, without sizes; `GET /api/storage/free/items` reads it when it is ready. It removes nothing, and a new list replaces the old one. |
| POST | `/api/storage/free/measure` | Measures the sizes of that list and nothing else (`StorageFreeMeasureRequest`) |
| GET | `/api/storage/free/items` | One page of the list: what can go, what stays and why, what my human must decide by hand, and the outcome of each (`StorageFreeItemsResponse`) |
| POST | `/api/storage/free` | Removes exactly the items, groups or hand-picked files that were shown. Hand-picked ones need `accept_loss: true` and the `version` of the list. 202 can still carry a refusal: read `started` and `reason` (`StorageFreeRequest`). |
| POST | `/api/storage/free/cancel` | Asks the listing, the measuring or the removal that `operation` names to stop; without a name it stops whatever runs. `free.stop` says when it has ended, and what was removed does not come back (`StorageFreeCancelRequest`). |
| GET | `/api/services/kept` | The services that tasks left running, read at the time of the request, and the ended ones whose files are still to be saved. `complete: false` means that the list may miss one, never that there is none (`KeptServicesResponse`, §9). |
| POST | `/api/services/kept/{launch_id}/stop` | Stops one service that a task left running, with a reason. 200 does not prove it: `outcome` says what a fresh check found afterwards, and only `stopped` means that it has ended. |
| GET | `/api/logs/{name}` | The last rows of one log |
| GET | `/api/logs/{name}/raw` | One saved row of a log that is kept as a file (`events`, `tools` or `supervisor`), by the `ref` that `view=compact` of the call above gives. A long row comes in pages; `download=1` gives it whole. |

### Routes: the local model and MCP servers

An MCP server is a program that offers me tools. An MCP server is a program that offers me tools. Reading its state, listing its tools and signing in to it each have a result of their own, because a server can accept a sign-in and still fail to list its tools. A 200 says only that my server carried out the request; `ok` in the answer says whether the MCP server did its part. The handlers are in `ouroboros/gateway/models.py` and `mcp.py`. The handlers are in `ouroboros/gateway/models.py` and `mcp.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/local-model/status` | The state of the local model |
| POST | `/api/local-model/start` | Starts the local model. The request stays open while a model is downloaded, and its answer says only that the model is starting; the status then says `ready` or `error`. Dropping the request does not stop the start. |
| POST | `/api/local-model/stop` | Stops the local model, and cancels an installation of its program that is still running |
| POST | `/api/local-model/test` | Checks with two short requests whether the local model answers and whether it can call a tool. A failed check is also a 200, with `success: false`. |
| POST | `/api/local-model/install-runtime` | Starts to install the program it needs, `llama-cpp-python`, and answers at once; the status says how it ended. If none is installed, it takes the version my checks run against (`VERIFIED_RUNTIME_VERSION`, `local_model_launch`). If one is installed, it upgrades to the newest, which my checks may not know yet. Settings asks my human before that; the route itself does not ask. |
| GET | `/api/mcp/status` | Each server and what is known about it. The call contacts no server, but if the saved settings have changed, it takes them over first. |
| POST | `/api/mcp/refresh` | Asks one server or all for their tools and offers me the result. If a server does not answer, I keep the tools it listed last; only `ok`, `complete` and `published` together say that the list is fresh and whole. |
| POST | `/api/mcp/sign-in` | One step of a sign-in: begin, complete or sign out. After a completed sign-in it also lists the tools; if that fails, the sign-in still holds and `listing` says why. |
| POST | `/api/mcp/test` | Tries a saved server or an unsaved draft and offers me nothing. If the server is a program on this computer, the test starts it, so only a trusted draft may be tested. A saved server that asks for a sign-in is remembered as such. |
| POST | `/api/mcp/import/preview` | Turns the pasted configuration of another program into drafts. Saves nothing. |
| GET | `/auth/mcp-client.json` | The public document by which the service that signs me in to an MCP server recognises my client. It exists only while `OUROBOROS_MCP_PUBLIC_BASE` names my public address (§7); otherwise 404. |

### Routes for skills: the Host Service

A skill's own process speaks to me through a second listener on this computer (§12). The routes above are meant for clients, but nothing in them keeps out a program on this computer: the bundled Telegram bridge uses them to show the interface on the phone. With every call it sends the token the host gave it. The host reads from the token which skill is calling, and nothing in the request can name another one. A call from a disabled skill, from a skill changed since its review or without the needed grant is refused before anything is written. "Grant" in the table is a permission that the skill's manifest must ask for. My human gives it; while automatic grants are on, which is the default, the host gives it by itself once the skill's files are accepted (§13). The handlers are in `ouroboros/gateway/host_service.py` and its neighbours `host_service_places.py`, `host_call.py`, `host_sign_in.py`, `host_late_result.py`, `host_notify.py`, `host_project_notice.py` and `host_telegram_feed.py`.

| Method | Path | What it does |
|---|---|---|
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/identity` | My name and description, and the versions of what this service can do. Needs no grant. |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/tools/schemas` | The descriptions of my tools. Needs no grant. An empty or short list can also mean that a part could not be read; the answer does not say so. |
| WS | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/events` | Host events of the topics that the manifest names, from the moment the skill subscribes; what it missed is not sent later. Topics of the chat need a grant. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/ui/ws-message` | Sends a message to the skill's own part of the interface. The manifest must name `ws_handler`; the host puts the skill's name on the message. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/ui/language` | Grant `inject_chat`. Sets the language of the interface, through the same writer as the page does (`ui_i18n.choose_language`). Only a tag such as `ru` is free: any name or description costs one paid request to the small Light model. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/allocate-internal` | Grant `inject_chat`. Gives the skill the number of a chat between agents, which my human does not see. The numbers are counted for each skill apart, so another skill can get the same one. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/inject` | Grant `inject_chat`. Delivers a message; in a chat with people I take it for my human's own. A 202 says only that it waits. If the skill gives it an id (`client_message_id`), the same message sent again joins the first; without an id it is a second message (§12). |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/operations/{operation_ref:path}` | Grant `inject_chat`. The state of one message that the same skill delivered with an id, from waiting to its end. `lost` means that a restart cut it off; its work may already have acted, so it is no reason to send it again (§12). |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/cancel` | Grant `inject_chat`. Asks to stop the work that such a message started, and says whether it was stopped, had already ended or could not be confirmed. A message I have not begun yet cannot be taken back: the answer is `cancel_unsupported`, and I still handle it (§12). |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/decision` | Grant `inject_chat`. Passes on my human's answer to a question, through the same code as `POST /api/decisions` (`task_decision.answer_decision`). Only the bundled Telegram bridge can also attach a file from the reply, or ask what the earlier answer was (`rejoin_decision`). |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/call/open` | Grant `call_peer`. Admits the skill to a running call; it joins by opening the address in `peer_path`. To start a new call from a place it needs `presence` as well, and one event starts a call only once (§12.1). |
| WS | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/call/{call_id}/peer` | Grant `call_peer`. The audio and pictures of a call the skill has joined (§12.1). |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/place` | Grant `presence`. The state of a place of this connector. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/place` | Grant `presence`. Says right before sending whether a message of mine may still go to my human's own private chat. Changes nothing. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/turn` | Grant `presence`. Delivers an event from a place. The answer holds my words, says that I stay silent, names a work that goes on, refuses the event for good or asks for it again, which is safe (§12). |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/delivery` | Grant `presence`. Reports what became of the words I sent into the place: taken by the service, failed or uncertain. If the connector has said that it reports, my words enter the room's history only through this call. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/history` | Grant `presence`. Imports older messages of a place. None of them wakes me. |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/work/{work_ref}` | Grant `presence`. The state of the work that a message from the place started. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/work/{work_ref}` | Grant `presence`. Stores the connector's report of the messages that came in later and still wait to be given to me, with its time. The answer says only whether the report was kept; the state of the work is in the GET. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/late_result` | Delivers a result that arrives after my tool call has ended. The call must be on record. It needs the grant `presence`, except for an unmodified built-in skill that connects no places (§12). |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/sign-in/accounts` | The skill's accounts at the services it declares, each with its state: signed in, or a new sign-in is needed (§13) |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/sign-in/token` | A short-lived access token for one of its accounts (§13) |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/sign-in/handover` | Moves sign-ins that the skill has stored itself into the host's keeping, or reads the receipt of such a move. Not the 200 but the result of each sign-in says whether the host has it; from then on only the host renews it (§13). |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/notify` | Grant `notify_owner`. Leaves my human one signed line, a System row of the kind `skill_notice`, which the Telegram bridge shows as well. It starts no turn of mine. Every call writes a line of its own, and after a 503 the line may already be there. |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/project-notice` | Grant `project_notice`. Leaves one signed System row in the Project it names; with `null` it goes to Main and needs `notify_owner`. The skill's key prevents a repeat from writing a second row. |
| ANY | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/telegram/feed/{operation}` | Grant `presence`. Lets the Official `telegram-bot` connector read and write through my human's own bot, only in the groups my human connected and without seeing the bot's token. Every `telegram-bot` also asks here (`poller`) before it polls a bot of its own (`host_telegram_feed.py`, `telegram_owner_bot.py`). |

### What `GET /api/state` tells

The interface polls `GET /api/state` to show what is going on. The answer holds the open questions (`current_questions`), what needs my human now (`main_attention`), the works and their rooms (`works`, `rooms`) and the works that are now running in a room (`active_chat_activities`). That last list counts roots, so a helper is not listed on its own. If something could not be read, the answer names the gap and marks the affected list as incomplete, so a work that is missing from it may still be running (§3.1).

Reading the state searches no conversation and changes no work. An answer to a question goes to `POST /api/decisions`, and Stop, Pause and the rest go to the routes under `/api/tasks/{task_id}/`.

Many pages can ask at once, so `ouroboros/gateway/state_publication.py` builds the answer once and gives it to all of them until one of its sources has a new revision. It also watches things that change without a save: a paused work whose deadline passes, a task that waits for a busy folder, and the models that skills offer ("model routers", §13). That is why a new model from a skill appears in the interface although nobody saved Settings.

This read, the update status, the last lines of a log and the list of schedules may wait for a disk. They run in separate threads, so a slow disk delays neither other pages nor a Panic.
