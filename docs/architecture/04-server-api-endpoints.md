# 4. Server API Endpoints

The page and the command line reach me by these routes, collected in `gateway/router.py` (`/` and static files: `server.py`), skills by the Host Service (§12). `GET /api/contract` gives most shapes. Tests check that a route has its row, not what the row says: when I change a handler, I correct it myself.

### Who is let in

`NetworkAuthGate` checks every request to my server:

- **A page of another site** gets 403, except for display files, because any page my human has open can send requests to this computer. The check has gaps: a foreign page can get through with a GET over plain HTTP if my address is not `localhost` or `127.0.0.1`, or if somebody points their own host name here (DEPLOYMENT).
- **The key of a linked Ouroboros** opens only the letter routes, an invitation only `POST /api/peer-links/introduce`, and both count here only in a direct connection from this computer (§12.1).
- **The password** is asked of everybody who does not come in through `localhost`. If none is set, anyone who reaches the port is let in. `OUROBOROS_NETWORK_PASSWORD` in the environment overrides the setting. Visitors through a proxy on this computer look local unless the proxy names them in `X-Forwarded-For` and stands in `FORWARDED_ALLOW_IPS`.

`/api/health`, the sign-in page, sign-out, the script of widget frames and `/auth/mcp-client.json` need no password. A widget's frame reads through a **lease**, an address whose token alone opens certain files or routes. No page ever gets a token of the Host Service or of the engine.

Code: `server_auth.py`, `browser_boundary.py`, `gateway/endpoint_index.py` (`AUTH_ENDPOINTS` have no row here).

### The interface and its state

At its start the server chooses its interface until the next start: the built-in one, the one in `OUROBOROS_UI_DIR`, or none. A replaced one can be broken, so `?builtin=1` opens the built-in setup or sign-in page.

A page keeps each room's newest messages and drafts in the browser. If it was closed when my human's sign-in ended, the messages stay on that device.

Both views of `GET /api/state` share a Project feed and a census that can omit live work when `works_complete` is false (§3.1). Reuse checks source revisions, the dialogue file and both stream ends without starting import. The built-in page and `status --json` use the default view. Other CLI state reads, the tray, Android status and the built-in Telegram skill request compact state, which never waits for the separate export of bindings and reservations.

Building the feed still scans `state/projects.json` and checks bindings for activity in otherwise quiet rooms. A chat lookup can also check every registry identity (§6.15).

Task lookups read bindings and Continue records by id. The server checks the legacy import's `occupied` map once per batch, only if an otherwise verified chain needs a successor's absence to establish that a Continue is pending. Broken links and missing admitted successors already leave the latest episode unknown (CLIENT_CONTRACT §5).

Code: `server_web.py`, `gateway/state_publication.py`, `gateway/state_addresses.py`.

### How to read the route tables

The files under a table are in `gateway/` or beside it.

200 or 202 can mean acceptance alone. Check the answer or status, especially before retrying a lost reply: the request may have acted. "Paid" means model requests.

### Routes: the page, first setup and language

| Method | Path | What it does |
|---|---|---|
| GET | `/` | The interface |
| STATIC | `/static/*` | Its files |
| STATIC | `/onboarding/static/*` | Files of the built-in setup page |
| STATIC | `/auth/*` | Its public sign-in files |
| WS | `/ws` | Live events and chat (§4.1) |
| WS | `/ws/call/{call_id}` | Media of an admitted call |
| GET | `/api/health` | 200 even while I still start |
| GET | `/api/contract` | Shapes of routes and socket messages |
| GET | `/api/state` | Rooms, works and open questions, optionally `view=compact` |
| POST | `/api/state/resolve` | Look up task bindings, admitted episodes and chat reservations |
| GET | `/api/consciousness` | Background thinking |
| GET | `/onboarding` | The setup page |
| GET | `/api/onboarding` | The built-in one, to embed; 204: a model is set up |
| GET | `/api/onboarding/bootstrap` | What it starts from |
| POST | `/api/onboarding/complete` | Saves the setup whole or not at all |
| GET | `/api/onboarding/complete` | What became of it; `null` is unknown |
| POST | `/api/onboarding/restart` | The one restart a first setup offers, into the access level it chose |
| DELETE | `/api/onboarding/restart` | My human goes on without it, and it is offered no more |
| POST | `/api/onboarding/subagents/preview` | Agents it proposes |
| POST | `/api/onboarding/model-catalog` | Models it can offer |
| POST | `/api/onboarding/connection/identity` | Whose account a typed token is |
| GET | `/api/onboarding/starter-skills` | Skills to offer at setup |
| GET | `/api/ui/contributions` | What skills add to the interface |
| GET | `/api/ui/config` | Public `OUROBOROS_UI_PUBLIC_*` values |
| GET | `/api/ui/preferences` | Preferences |
| POST | `/api/ui/preferences` | Saves the named ones |
| POST | `/api/ui/holds` | Reports skill code held back |
| GET | `/api/ui/i18n` | Language and translations |
| POST | `/api/ui/i18n/language` | Sets it; can be paid |
| POST | `/api/ui/i18n/missing` | Reports missing translations; paid |
| POST | `/api/ui/i18n/import` | Replaces imported ones; can be paid |
| GET | `/api/ui/i18n/export` | One language as a file |
| POST | `/api/ui/i18n/regenerate` | Makes model ones anew; paid |
| GET | `/api/desktop/autostart` | Whether the app starts at sign-in |
| POST | `/api/desktop/autostart` | Changes that |
| GET | `/api/desktop/background` | Whether I run on without a window |
| POST | `/api/desktop/background` | Changes that |

Code: `server_web.py`, `state.py`, `onboarding.py`, `onboarding_host.py`, `onboarding_connections.py`, `call_ws.py`, `contributions.py`, `ui_preferences.py`, `ui_holds.py`, `ui_i18n.py`, `desktop_autostart.py`.

### Routes: settings and my human's choices

Settings share one writer (§7.1). Stale conditions usually get 409. Without conditions the last save wins. Room batches list conflicts at 200. `saved: null` may still land. Omit optional `project_id` for Main. Its chat needs `scope:"main_chat"`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/settings` | Settings, secrets masked |
| POST | `/api/settings` | Saves them; `ignored_keys` names some it skipped |
| POST | `/api/settings/secret` | One secret in clear text, for anyone in the app |
| GET | `/api/settings/github-origin` | Where my code's copy points |
| POST | `/api/settings/github-origin` | Sets that once confirmed, `local_only` ends automatic pushes at once; pushes nothing |
| GET | `/api/review-pool` | Reviewers and their cost |
| GET | `/api/model-catalog` | Models of connected providers |
| POST | `/api/openai-compatible/models` | Models of one server |
| POST | `/api/providers/test` | One small paid request |
| POST | `/api/model-routing` | Rules that choose models; confirms a new recipient |
| POST | `/api/owner/runtime-mode` | Access (§6.1), from the next start |
| POST | `/api/owner/auto-grant` | Whether accepted skills get grants unasked |
| POST | `/api/owner/context-mode` | How much context I work with |
| POST | `/api/owner/effort-range` | My effort and my helpers' |
| POST | `/api/owner/subagents-mode` | Helpers: `off`, `auto` or `swarm` |
| POST | `/api/owner/chat-model` | Model for new work in a room |
| POST | `/api/owner/chat-processing` | Its speed class |
| POST | `/api/owner/chat-processing/batch` | Read, set, bind or restore Project tiers (§7.1) |
| POST | `/api/owner/safety-mode` | Safety level, for my human's work or my own |
| POST | `/api/owner/safety-model` | Its model |
| POST | `/api/owner/safety-rules` | My human's rules for it |
| POST | `/api/owner/capability-ack` | Accepts an unconfirmed model limit |
| GET | `/api/route-observation` | What is known of a model route |
| DELETE | `/api/route-preferences` | Forgets the saved choices of OpenRouter providers, limits too |

Code: `settings.py`, `owner_effort.py`, `safety_settings.py`, `settings_secrets.py`, `github_origin.py`, `models.py`, `model_routing.py`, `route_preferences_api.py`.

### Routes: skills, widgets and skill sources

| Method | Path | What it does |
|---|---|---|
| GET | `/api/extensions` | Skills: review, grants, what is live |
| GET | `/api/extensions/{skill}/manifest` | Part of one manifest |
| GET | `/api/extensions/{skill}/module/{entry:path}` | A widget's script, for any site |
| GET | `/api/extensions/{skill}/ui/{revision}/{path:path}` | A file of a skill's page |
| GET | `/api/extensions/{skill}/settings_section` | Its fields in Settings |
| ANY | `/api/extensions/{skill}/{rest:path}` | The skill's own route |
| GET | `/api/widgets` | Live widgets and pinned cards |
| POST | `/api/widgets/fault` | Reports a failed widget |
| GET | `/api/widget-bridge.js` | Public script of widget frames |
| POST | `/api/widgets/asset-leases` | Opens a lease for two minutes |
| POST | `/api/widgets/asset-leases/{op}` | Renews or revokes it |
| GET | `/api/skills/daemons` | Companion processes (§12) |
| GET | `/api/skills/lifecycle-queue` | Recent jobs since the last start |
| POST | `/api/skills/{skill}/toggle` | On, once accepted and granted, or off |
| POST | `/api/skills/{skill}/delete` | Deletes a local one, its grants and sign-ins for good; revokes no token |
| POST | `/api/skills/{skill}/uninstall` | Removes one from a source; grants and sign-ins stay |
| POST | `/api/skills/{skill}/update` | Takes, merges or skips a release |
| POST | `/api/skills/{skill}/review` | Paid review; 200 is not a pass; can switch it on |
| GET | `/api/skills/{skill}/review-history/{job_id}` | One review |
| POST | `/api/owner/skills/{skill}/attest-review` | My human accepts it without models |
| POST | `/api/skills/{skill}/grants` | Gives named keys and permissions; can switch it on |
| GET | `/api/skills/{skill}/mcp-connect` | What its MCP server would change |
| POST | `/api/skills/{skill}/mcp-connect` | Connects it, switches MCP on; my human confirms all servers that start |
| POST | `/api/skills/{skill}/reconcile` | Loads or unloads it after a new check |
| POST | `/api/skills/{skill}/publish-preflight` | Whether it can be published |
| POST | `/api/skills/{skill}/publication/clear` | Forgets a publication; the pull request stays |
| GET | `/api/marketplace/clawhub/search` | Searches ClawHub |
| GET | `/api/marketplace/clawhub/info/{slug:path}` | One ClawHub skill |
| GET | `/api/marketplace/clawhub/preview/{slug:path}` | Registry data; files unchecked |
| GET | `/api/marketplace/clawhub/installed` | Installed from ClawHub |
| GET | `/api/marketplace/ouroboroshub/installed` | Installed from the hub |
| POST | `/api/marketplace/clawhub/install` | Installs; as a rule paid review |
| POST | `/api/marketplace/clawhub/update/{name}` | Updates; paid review can bring the old one back |
| POST | `/api/marketplace/clawhub/uninstall/{name}` | Removes it |
| GET | `/api/skill-sources` | Sources and the trust in each |
| POST | `/api/skill-sources` | Adds a source |
| POST | `/api/skill-sources/my-skills` | Connects or creates my human's own source, trusted if new |
| POST | `/api/skill-sources/probe` | Reads an address, saves nothing |
| POST | `/api/skill-sources/{source_id}` | Changes a source's name or trust; its skills stay |
| POST | `/api/skill-sources/{source_id}/remove` | Removes it; installed copies stay |
| POST | `/api/skill-sources/{source_id}/refresh` | Fetches it in the background |
| GET | `/api/skill-catalog` | What all sources but ClawHub offer |
| GET | `/api/skill-catalog/search` | Searches that and ClawHub |
| GET | `/api/skill-catalog/item/{source_id}/{name:path}` | One offered skill |
| POST | `/api/skill-catalog/install` | Starts to install and, by default, switch on; paid review if untrusted |
| POST | `/api/sign-in` | One step of a skill's sign-in |
| GET | `/api/sign-in/status` | Accounts and their state |

Code: `extensions.py`, `widgets.py`, `widget_assets.py`, `marketplace.py`, `skill_sources.py`, `skill_my_skills.py`, `skill_publish.py`, `sign_in.py`.

### Routes: the engine, its accounts and remote engines

No GET here starts the engine. The same `Idempotency-Key` and body let a repeated quota reset or program install join the first. A sign-in and a test session have none: each call may start another.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/claudexor/status` | Engine, accounts, models; may be old or empty |
| POST | `/api/claudexor/wake` | Starts it |
| GET | `/api/claudexor/restart` | Runs a restart would end; unknown is not none |
| POST | `/api/claudexor/restart` | Ends all runs, other programs' too; needs that list's `token`; see `restart.stop` |
| POST | `/api/claudexor/quota/refresh` | Reads quota anew |
| POST | `/api/claudexor/account-resets` | Uses up an early quota reset |
| GET | `/api/claudexor/account-resets/{operation_id}` | Its receipt |
| GET | `/api/owner/claudexor/account-credits` | Consent to paid credits after the limit |
| PATCH | `/api/owner/claudexor/account-credits` | My human gives or withdraws it |
| GET | `/api/claudexor/maintenance/harnesses` | Agent programs |
| POST | `/api/claudexor/maintenance/operations` | Installs or updates one |
| GET | `/api/claudexor/maintenance/operations/{operation_id}` | What became of it |
| POST | `/api/claudexor/maintenance/operations/{operation_id}/cancel` | Asks to cancel it |
| POST | `/api/claudexor/login` | Starts a sign-in |
| GET | `/api/claudexor/login/{job_id}` | Its state and code |
| DELETE | `/api/claudexor/login/{job_id}` | Asks to cancel it |
| POST | `/api/claudexor/login/{job_id}/input` | What my human typed for it |
| POST | `/api/claudexor/login/{job_id}/reconcile` | Whether it has really ended |
| DELETE | `/api/claudexor/credential-profiles/{harness}/{profile_id}` | Removes an account here; the vendor's own sign-in may stay |
| PATCH | `/api/claudexor/credential-profiles/{harness}/{profile_id}` | Switches it on or off |
| GET | `/api/engine-connections` | Engines on other computers (§6.9) |
| GET | `/api/engine-connections/ssh-hosts` | Hosts in my SSH configuration |
| POST | `/api/engine-connections/{name}/check` | Whether it runs; opens a tunnel |
| POST | `/api/engine-connections/{name}/disconnect` | Closes the tunnel; its runs go on |
| GET | `/api/engine-connections/{name}/catalog` | What it offers |
| POST | `/api/engine-connections/{name}/test-session` | One tiny real run; can use quota |
| POST | `/api/engine-connections/{name}/preflight` | What an install would find |
| POST | `/api/engine-connections/{name}/install` | Installs the confirmed build |
| POST | `/api/engine-connections/{name}/silent-period` | How long new sessions go on without contact |
| POST | `/api/remote-sessions/{invocation}/permission` | For a running one: its own silent period or a fixed end; see `outcome` |
| POST | `/api/remote-sessions/{invocation}/release-copy` | Lets files there be deleted |
| GET | `/api/update/remote-impact` | What an update does to those computers |

Code: `claudexor_accounts.py`, `claudexor_quota.py`, `claudexor_credits.py`, `harness_maintenance.py`, `engine_connections.py`, `owner_settings.py`.

### Routes: places, letters and Windows hosting

`/api/letters` is for a linked Ouroboros, `introduce` for the holder of an invitation, the rest for my human (§12.1). `POST /api/letters/channel` exists only at the letters door. A change of Windows hosting needs my human's approval of its **preview** and uses it up (§3.2 "Host computer").

| Method | Path | What it does |
|---|---|---|
| GET | `/api/places` | Places, circles, connectors |
| POST | `/api/places` | Connects a place |
| POST | `/api/places/{place_id}` | Changes my human's choices for it |
| GET | `/api/places/{place_id}/rooms` | Its rooms heard from; `coverage` flags gaps in the history |
| DELETE | `/api/places/{place_id}` | Disconnects it; history stays, choices go |
| POST | `/api/circles` | Adds a circle |
| POST | `/api/circles/{circle_id}` | Changes it |
| DELETE | `/api/circles/{circle_id}` | Deletes it; its places stay |
| POST | `/api/letters` | Takes a letter; repeat it after a 503 |
| GET | `/api/letters/{letter_id}` | Its state and question |
| GET | `/api/letters/{letter_id}/state` | Its state without words |
| GET | `/api/letters/{letter_id}/result` | The result of its work; see `result_held` |
| POST | `/api/letters/{letter_id}/cancel` | The sender asks to stop that work |
| POST | `/api/peer-links/invite` | Makes a one-time invitation |
| POST | `/api/peer-links/accept` | Accepts or only shows one |
| POST | `/api/peer-links/connect-ssh` | Links both sides over SSH |
| POST | `/api/peer-links/introduce` | The other side's half |
| GET | `/api/peer-links/door` | Address of the letters door |
| GET | `/api/peer-links/{link_id}` | State of a pairing |
| POST | `/api/peer-links/{link_id}/remote-code` | Reads the other side's code |
| POST | `/api/peer-links/{link_id}/confirm` | My human confirms it; no letter passes before |
| POST | `/api/peer-links/{link_id}/revoke` | Ends the link here, one made over SSH also there if asked; see `remote_revoked` |
| POST | `/api/peer-links/{link_id}/reconnect` | Wakes the connection |
| GET | `/api/windows-hosting/status` | What is ready or missing |
| POST | `/api/windows-hosting/preview` | Describes one change |
| GET | `/api/windows-hosting/preview/{preview_id}` | Whether it was approved |
| POST | `/api/windows-hosting/enable` | Switches hosting on or off; off keeps links and the start at sign-in |
| POST | `/api/windows-hosting/setup` | Sets the computer up |
| POST | `/api/windows-hosting/undo` | Reverses most of that |
| POST | `/api/windows-hosting/authorize-key` | Admits a public key |
| POST | `/api/windows-hosting/revoke-key` | Removes one; see `elsewhere`; refused for an administrator |
| POST | `/api/windows-hosting/commands` | The setup as commands |
| GET | `/api/windows-hosting/passkeys` | Passkeys that can approve |
| POST | `/api/windows-hosting/passkeys/register/begin` | Starts registering one |
| POST | `/api/windows-hosting/passkeys/register/finish` | Finishes that |
| POST | `/api/windows-hosting/passkeys/add` | Makes it an approver |
| POST | `/api/windows-hosting/passkeys/remove` | Removes one or all |
| POST | `/api/windows-hosting/passkeys/approve/begin` | Starts an approval by passkey |
| POST | `/api/windows-hosting/passkeys/approve/finish` | Finishes it |

Code: `places_api.py`, `peer_letters_api.py`, `win_hosting.py`, `win_hosting_passkeys.py`.

### Routes: works, decisions, cards and schedules

Most presses have a retry id. Resume, file retention, new schedules and commands have none.

| Method | Path | What it does |
|---|---|---|
| POST | `/api/tasks` | Starts a task; never resend under a new `task_id` |
| GET | `/api/tasks` | The queue and the newest tasks |
| GET | `/api/tasks/{task_id}` | One task |
| GET | `/api/tasks/{task_id}/window-preview` | Picture of its window, only for my human on this computer |
| POST | `/api/tasks/{task_id}/window-preview` | My human points there or takes control |
| GET | `/api/tasks/{task_id}/reviews` | Its saved reviews |
| GET | `/api/tasks/{task_id}/reviews/skill/{job_id}` | One skill review |
| GET | `/api/tasks/{task_id}/reviews/{record_id}/{seat_id}` | One reviewer's text |
| GET | `/api/tasks/{task_id}/events` | Its events; can miss a late row |
| POST | `/api/tasks/{task_id}/events` | The same; with the full cursor names its gaps |
| GET | `/api/tasks/{task_id}/artifacts/{name}` | One of its files |
| POST | `/api/tasks/{task_id}/cancel` | Stops it, on 202 not yet; `cascade: true`: helpers too |
| POST | `/api/tasks/{task_id}/hurry` | Asks it to finish soon |
| POST | `/api/tasks/{task_id}/model` | Change model or tier. Fallback exits, binds and restores: CLIENT_CONTRACT §5 |
| POST | `/api/tasks/{task_id}/pause` | Asks it and its helpers to pause |
| POST | `/api/tasks/{task_id}/continue` | A successor to unfinished work |
| POST | `/api/tasks/{task_id}/resume` | Lets a paused work go on |
| POST | `/api/tasks/{task_id}/owner-keep` | Keeps its remaining files, not its helpers', from cleanup, or ends that |
| POST | `/api/call/open` | Starts or joins a live call |
| POST | `/api/decisions` | My human's answer or press |
| POST | `/api/decisions/secret` | A skill's secret; `allow` also grants |
| GET | `/api/cards/{card_id}` | What a card shows now |
| GET | `/api/cards/{card_id}/app` | Its app's HTML, as plain text |
| POST | `/api/cards/{card_id}/pin` | Keeps a copy of it on Widgets |
| DELETE | `/api/cards/{card_id}/pin` | Takes that off |
| GET | `/api/schedules` | Scheduled tasks |
| POST | `/api/schedules` | Adds or changes one |
| POST | `/api/schedules/{schedule_id}/action` | Pauses, withdraws, restores, hands it to my human |
| DELETE | `/api/schedules/{schedule_id}` | Withdraws it; a started run goes on |
| POST | `/api/command` | A command such as `/restart` or a program's note; other words count as my human's. Never resend Panic |

Code: `tasks.py`, `task_events.py`, `task_reviews.py`, `task_archive.py`, `task_model.py`, `task_model_wait.py`, `task_hurry.py`, `task_pause.py`, `task_continue.py`, `task_close.py`, `task_owner_keep.py`, `task_decision.py`, `routing_decision.py`, `card_decision.py`, `secret_decision.py`, `cards.py`, `schedules.py`.

### Routes: Projects and conversations

| Method | Path | What it does |
|---|---|---|
| GET | `/api/projects` | Only `complete: true` proves absence |
| POST | `/api/projects/page` | Browse or search rooms by page (§6.15, CLIENT_CONTRACT §6) |
| POST | `/api/projects` | Creates or finds one by name |
| POST | `/api/projects/resolve-folder` | Local room lookup by folder (§6.15) |
| POST | `/api/projects/from-task` | Converts a work, possibly paid |
| POST | `/api/projects/{project_id}/update` | Name, pin, close or reopen |
| POST | `/api/projects/{project_id}/delete` | Stops work and deletes permanently, keeping chat, folder and memory |
| GET | `/api/projects/{project_id}/folder` | Inspects its folder |
| POST | `/api/projects/{project_id}/folder` | Gives it one if none is usable |
| GET | `/api/fs/dirs` | The server's folders |
| GET | `/api/chat/history` | Rows of a room |
| GET | `/api/chat/receipts` | Which sent messages are saved; a missing one may still wait |
| GET | `/api/chat/archive` | Part of a room while the registry is broken |
| GET | `/api/chat/search` | Rows that may match |
| GET | `/api/recall` | Every room, only for programs on this computer |

Code: `projects.py`, `history.py`, `chat_receipts.py`, `chat_archive.py`, `chat_search.py`, `recall.py`.

### Routes: files and uploads

The Files page works inside one folder, the root. Deleting, copying or moving a link touches only the link, and requests through one that leads outside are refused. If the root is set but missing, everybody is refused. If none is set, all who look local, also through the Telegram bridge, get the home folder; others get 400. Chat uploads are in `data/uploads`, whatever the root.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/files/list` | One folder, up to 500 entries |
| GET | `/api/files/read` | A file's text; never save a `truncated` one |
| GET | `/api/files/content` | A file to show |
| GET | `/api/files/download` | A file to save |
| POST | `/api/files/upload` | Adds a file, never over another |
| POST | `/api/files/mkdir` | Makes a folder |
| POST | `/api/files/write` | Overwrites; with `expected` only if unchanged |
| POST | `/api/files/delete` | Deletes for good, folders whole |
| POST | `/api/files/transfer` | Copies or moves |
| POST | `/api/chat/upload` | A file for a message |
| DELETE | `/api/chat/upload` | Deletes it before it is sent |

Code: `files.py`.

### Routes: updates, money, disk, logs and models

| Method | Path | What it does |
|---|---|---|
| GET | `/api/update/status` | What is known of a newer version |
| POST | `/api/update/check` | Looks for one; see `check_ok` |
| POST | `/api/update/preflight` | Checks whether it would merge |
| POST | `/api/update/description` | I write what it brings, as a task |
| POST | `/api/update/apply` | Stops work, then applies it and restarts, or starts a task; can be paid |
| GET | `/api/git/log` | Versions that Recovery offers |
| POST | `/api/git/rollback` | Restores one, stops work; never send twice |
| POST | `/api/git/promote` | Marks my newest commit as the stable one |
| GET | `/api/reset` | State of a reset |
| POST | `/api/reset/v1` | Erases most data once confirmed; never send twice |
| POST | `/api/reset` | Old form, always refused |
| GET | `/api/evolution-data` | How my code and memory grew |
| GET | `/api/cost-breakdown` | What was spent; 503 is unknown, not zero |
| GET | `/api/storage` | The last count of my files |
| POST | `/api/storage/measure` | Counts anew |
| POST | `/api/storage/measure/cancel` | Ends the count |
| POST | `/api/storage/free/preview` | Lists what could go; removes nothing |
| POST | `/api/storage/free/measure` | Sizes of that list |
| GET | `/api/storage/free/items` | One page of it |
| POST | `/api/storage/free` | Removes listed items or whole groups; hand-picked ones need `accept_loss: true` |
| POST | `/api/storage/free/cancel` | Asks it to stop; what is gone stays gone |
| GET | `/api/services/kept` | Services left running; see `complete` |
| POST | `/api/services/kept/{launch_id}/stop` | Stops one; see `outcome` |
| GET | `/api/logs/{name}` | Last rows of a log |
| GET | `/api/logs/{name}/raw` | One row, a long one in pages |
| GET | `/api/local-model/status` | State of the local model |
| POST | `/api/local-model/start` | Starts it |
| POST | `/api/local-model/stop` | Stops it |
| POST | `/api/local-model/test` | Two short requests to it |
| POST | `/api/local-model/install-runtime` | Installs or upgrades `llama-cpp-python` without asking |
| GET | `/api/mcp/status` | Servers; contacts none |
| POST | `/api/mcp/refresh` | Asks for their tools |
| POST | `/api/mcp/sign-in` | One step of a sign-in |
| POST | `/api/mcp/test` | Tries one; starts a local one, so trust it first |
| POST | `/api/mcp/import/preview` | Pasted configuration into drafts |
| GET | `/auth/mcp-client.json` | My public client document, if set up (§7) |

Code: `control.py`, `cost_breakdown.py`, `cost_month.py`, `storage.py`, `kept_services.py`, `logs.py`, `models.py`, `mcp.py`.

### Routes for skills: the Host Service

A skill's own process calls a second listener on this computer with its token (§12). A skill that is switched off, may not run or lacks the grant is refused before anything is written. `/chat/…` and `/ui/language` need the grant `inject_chat`; `/call/…` needs `call_peer`; `/presence/…`, `/telegram/…` and as a rule `/late_result` need `presence`; `/notify` needs `notify_owner`; `/project-notice` needs `project_notice`, or `notify_owner` for Main. As a rule the routes in the earlier tables keep out no local program.

| Method | Path | What it does |
|---|---|---|
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/identity` | Who I am |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/tools/schemas` | My tools |
| WS | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/events` | Host events from now on; no replay; chat needs a grant |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/ui/ws-message` | A message to its own page |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/ui/language` | Sets the language; can be paid |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/allocate-internal` | Number of a chat between agents |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/inject` | A message; in a chat with people taken as my human's |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/operations/{operation_ref:path}` | Its state; never resend a `lost` one |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/cancel` | Stops the work it started, not a message still waiting |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/decision` | My human's answer to a question |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/call/open` | Lets it join a call, with `presence` start one |
| WS | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/call/{call_id}/peer` | Its sound and pictures |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/place` | State of a place |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/place` | Whether my message may still go to my human's private chat |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/turn` | An event from a place |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/delivery` | What became of my words |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/history` | Imports old messages |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/work/{work_ref}` | State of a work |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/work/{work_ref}` | Reports messages waiting for me |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/late_result` | An answer after its tool call ended |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/sign-in/accounts` | Its accounts at services |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/sign-in/token` | An access token for one |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/sign-in/handover` | Moves its sign-ins to the host; see each result |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/notify` | One line to my human |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/project-notice` | One line in a Project |
| ANY | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/telegram/feed/{operation}` | My human's bot in connected groups, for the Official connector |

Code: `host_service.py`, `host_service_places.py`, `host_call.py`, `host_sign_in.py`, `host_late_result.py`, `host_notify.py`, `host_project_notice.py`, `host_telegram_feed.py`.
