# 4. Server API Endpoints

I collect browser/CLI routes in `gateway/router.py`; `server.py` adds `/` and static mounts. Host Service: §12. Update this two-way tested table with routes; review unchanged paths too. Shapes: `GET /api/contract`.

`NetworkAuthGate` applies `browser_boundary.py` first (foreign/opaque: 403, WS 4403; passive files pass). `OUROBOROS_NETWORK_PASSWORD` gates non-loopback by HMAC cookie (WS 4401); unset is open. Settings that cannot be read are no answer: the last one, kept in `state/network_password.digest`, stays in force. `X-Ouroboros-Link` reaches only letters. Peer-only door: `/api/letters*`, `POST /api/peer-links/introduce` (§12). Widget leases cover their reads (CLIENT_CONTRACT §3).

`server_web.ServedUI` (`server_web.py`) applies `OUROBOROS_UI_DIR` (§7) per generation to `/`, `/static/*`, `onboarding.html` and `auth/index.html`; one record feeds the auth gate, builtin index's response-only owner marker and `StateResponse.served_ui` (source and builtin commit, not digest). Builtin `/onboarding/static/*` and the author kit stay independent; builtin files revalidate `private` (ETag); Telegram phones keep only `GET /static/*`. Each mount serves a requested `.js`/`.mjs` as `text/javascript` whatever the host maps; its version and ETag fold that type in, so only the current tag earns a 304, never a date. The builtin index names each program file by content version (`ProgramVersions`: 12 hex of SHA-256; an import map with the exact address of every `.js`, `?v=` on its own tags), so a `/static` GET whose `v` names the bytes it carries (read once and checked: a write mid-request is never kept) may be kept without asking again (`private, max-age=31536000, immutable`), any other revalidated; the Telegram bridge says it keeps that value (`X-Ouroboros-Telegram-Static-Versions`), and without it a Mini App index carries no versions (still compressed: every bridge relays bodies raw). Bytes kept past a session are the builtin program only: the index and every API call still need the session. `GzipText` gzips GET 200 text from 1 KiB (by declared length, else the first chunk; weak ETag) and the builtin index, the one HTML page that opts in (`gzip_page`; the sign-in page reflects `next`), excluding event streams, downloads and outside stored files (selection, `?builtin=1`, `/auth/*`, fallback: CLIENT_CONTRACT §2–4).

Files routes (`/api/files/*`, `gateway/files.py::file_browser_routes()`; parity: §11) resolve inside the configured root: in-root symlinks work, while outside links may list (`is_symlink: true`) but are never read, written, downloaded, deleted or traversed. A path names the entry `list` showed, letter for letter, and a configured root that is missing is an error for every client: a neighbour or the home folder would otherwise answer to the same path. Chat downloads (`?upload=<id>`) use `chat_uploads.open_upload` in `data/uploads`, independent of the Files root.

| Method | Path | Note |
|---|---|---|
| GET | `/` | |
| GET | `/api/health` | 200 during boot; `boot` doc: §2 |
| GET | `/api/contract` | |
| GET | `/api/state` | |
| GET | `/api/consciousness` | read-only: status, spend by cause, places, recent wakes; `switch` previews a turn (`localized=1`: install language) |
| GET | `/api/extensions` | installed-skill projection; no fetch |
| POST | `/api/skills/{skill}/publish-preflight` | |
| GET | `/api/extensions/{skill}/manifest` | |
| GET | `/api/extensions/{skill}/module/{entry:path}` | reviewed `.js`/`.mjs` from captured texts; `Access-Control-Allow-Origin: *` |
| GET | `/api/extensions/{skill}/ui/{revision}/{path:path}` | captured page-module files (live revision) |
| GET | `/api/widgets` | live tabs/pinned cards, passive; `Cache-Control: no-store` |
| POST | `/api/widgets/fault` | bounded fault |
| GET | `/api/widget-bridge.js` | route-page frame bridge, public |
| POST | `/api/widgets/asset-leases` | parent opens a file or route lease; re-establishes route leases only |
| POST | `/api/widgets/asset-leases/{op}` | renew/revoke lease |
| GET | `/api/extensions/{skill}/settings_section` | |
| ANY | `/api/extensions/{skill}/{rest:path}` | extension dispatch (§13) |
| GET | `/api/skills/daemons` | |
| POST | `/api/skills/{skill}/toggle` | |
| POST | `/api/skills/{skill}/delete` | |
| GET | `/api/skills/lifecycle-queue` | |
| POST | `/api/skills/{skill}/review` | |
| GET | `/api/skills/{skill}/review-history/{job_id}` | ledger record, else legacy `review_history.jsonl` tail |
| POST | `/api/owner/skills/{skill}/attest-review` | owner-only LLM-review skip; deterministic preflight still runs |
| POST | `/api/skills/{skill}/grants` | |
| GET | `/api/skills/{skill}/mcp-connect` | |
| POST | `/api/skills/{skill}/mcp-connect` | |
| POST | `/api/skills/{skill}/reconcile` | |
| GET | `/api/marketplace/clawhub/search` | |
| GET | `/api/marketplace/clawhub/installed` | |
| GET | `/api/marketplace/ouroboroshub/installed` | frozen hub listing |
| GET | `/api/marketplace/clawhub/info/{slug:path}` | |
| GET | `/api/marketplace/clawhub/preview/{slug:path}` | |
| POST | `/api/marketplace/clawhub/install` | |
| POST | `/api/marketplace/clawhub/update/{name}` | |
| POST | `/api/marketplace/clawhub/uninstall/{name}` | |
| POST | `/api/skills/{skill}/publication/clear` | |
| GET | `/api/skill-sources` | |
| POST | `/api/skill-sources` | |
| POST | `/api/skill-sources/my-skills` | |
| POST | `/api/skill-sources/probe` | |
| POST | `/api/skill-sources/{source_id}` | |
| POST | `/api/skill-sources/{source_id}/remove` | |
| POST | `/api/skill-sources/{source_id}/refresh` | |
| GET | `/api/skill-catalog` | |
| GET | `/api/skill-catalog/search` | |
| GET | `/api/skill-catalog/item/{source_id}/{name:path}` | |
| POST | `/api/skill-catalog/install` | |
| POST | `/api/skills/{skill}/update` | |
| POST | `/api/skills/{skill}/uninstall` | |
| GET | `/api/onboarding/starter-skills` | |
| GET | `/api/files/list` | |
| GET | `/api/files/read` | |
| GET | `/api/files/content` | |
| GET | `/api/files/download` | `upload`: chat attachment, separate authority |
| POST | `/api/files/upload` | |
| POST | `/api/files/mkdir` | |
| POST | `/api/files/write` | |
| POST | `/api/files/delete` | |
| POST | `/api/files/transfer` | |
| GET | `/onboarding` | |
| GET | `/api/onboarding` | |
| GET | `/api/onboarding/bootstrap` | |
| POST | `/api/onboarding/complete` | |
| GET | `/api/onboarding/complete` | |
| POST | `/api/onboarding/subagents/preview` | |
| POST | `/api/onboarding/model-catalog` | draft access, unsaved |
| POST | `/api/onboarding/connection/identity` | |
| GET | `/api/settings` | effects, tokens and `websearch_sources`; `websearch_preview=1` returns the route and any `extension_source`. Reads and previews run off-loop; key editors follow accepted reads (CLIENT_CONTRACT §9). |
| POST | `/api/settings` | origin, conditions and receipt, including the revision for conditional key edits (§7); `websearch_confirmation_token` binds the presented skill Source to its exact address. |
| POST | `/api/settings/secret` | |
| GET | `/api/settings/github-origin` | Local code copy and saved choice; HEAD: same status, no body. No GitHub call. |
| POST | `/api/settings/github-origin` | Preview, confirm destination or keep local. Write timeout: outcome unknown (§7). |
| GET | `/api/review-pool` | |
| GET | `/api/claudexor/status` | `last_exit`/`memory` (§9), catalog evidence (§3); never wakes |
| POST | `/api/claudexor/quota/refresh` | full/exact; joins an identical attempt in flight (§3) |
| POST | `/api/claudexor/account-resets` | exact request (§3) |
| GET | `/api/owner/claudexor/account-credits` | attach-only consent (CLIENT_CONTRACT §13) |
| PATCH | `/api/owner/claudexor/account-credits` | owner, revision-bound; read back on loss |
| GET | `/api/claudexor/account-resets/{operation_id}` | receipt read (§3) |
| POST | `/api/claudexor/wake` | |
| GET | `/api/claudexor/restart` | passive preview of what ends (§3) |
| POST | `/api/claudexor/restart` | preview `{token}`: stop, then start |
| GET | `/api/claudexor/maintenance/harnesses` | selection/newest/actions/receipt; `checkLatest` hits vendor HTTPS |
| POST | `/api/claudexor/maintenance/operations` | 202 latest/exact handle; same-key rejoin; per-attempt refusal (§6) |
| GET | `/api/claudexor/maintenance/operations/{operation_id}` | retained engine facts |
| POST | `/api/claudexor/maintenance/operations/{operation_id}/cancel` | ack does not prove termination |
| POST | `/api/claudexor/login` | |
| GET | `/api/claudexor/login/{job_id}` | |
| DELETE | `/api/claudexor/login/{job_id}` | |
| POST | `/api/claudexor/login/{job_id}/input` | |
| POST | `/api/claudexor/login/{job_id}/reconcile` | |
| DELETE | `/api/claudexor/credential-profiles/{harness}/{profile_id}` | |
| PATCH | `/api/claudexor/credential-profiles/{harness}/{profile_id}` | |
| GET | `/api/engine-connections` | |
| GET | `/api/engine-connections/ssh-hosts` | |
| POST | `/api/engine-connections/{name}/check` | |
| POST | `/api/engine-connections/{name}/disconnect` | |
| GET | `/api/engine-connections/{name}/catalog` | |
| POST | `/api/engine-connections/{name}/test-session` | One explicit subscription probe with the ordinary start-claim guard on compatible engines (§6.3) |
| POST | `/api/engine-connections/{name}/preflight` | Reads destination, user, signed build; no install |
| POST | `/api/engine-connections/{name}/install` | Owner presses for shown digest; Claudexor installs without sudo or start |
| POST | `/api/engine-connections/{name}/silent-period` | Save a new-session period for the shown trusted engine (CLIENT_CONTRACT §13) |
| POST | `/api/remote-sessions/{invocation}/permission` | |
| POST | `/api/remote-sessions/{invocation}/release-copy` | |
| GET | `/api/update/remote-impact` | |
| POST | `/api/owner/runtime-mode` | |
| POST | `/api/owner/auto-grant` | |
| POST | `/api/owner/context-mode` | |
| POST | `/api/owner/effort-range` | |
| POST | `/api/owner/subagents-mode` | `{mode, project_id?}` → `{ok, project_id, subagents_mode, cognition}` (§7) |
| POST | `/api/owner/chat-model` | |
| POST | `/api/model-routing` | Owner routing profile and plugin model bindings, revision and recipient confirmation (CLIENT_CONTRACT §9). |
| POST | `/api/owner/chat-processing` | |
| POST | `/api/owner/safety-mode` | |
| POST | `/api/owner/safety-model` | |
| POST | `/api/owner/safety-rules` | |
| GET | `/api/places` | places, circles, connectors (`ouroboros/gateway/places_api.py`) |
| POST | `/api/places` | connect place |
| POST | `/api/places/{place_id}` | atomic owner choices |
| GET | `/api/places/{place_id}/rooms` | captured canonical rooms (§12) |
| DELETE | `/api/places/{place_id}` | disconnect, keeping room history |
| POST | `/api/letters` | linked work, answer or message (§12) |
| GET | `/api/letters/{letter_id}` | |
| GET | `/api/letters/{letter_id}/state` | |
| GET | `/api/letters/{letter_id}/result` | |
| POST | `/api/letters/{letter_id}/cancel` | |
| POST | `/api/peer-links/invite` | owner (§12) |
| POST | `/api/peer-links/accept` | |
| POST | `/api/peer-links/connect-ssh` | |
| POST | `/api/peer-links/introduce` | invite token |
| GET | `/api/peer-links/door` | owner |
| GET | `/api/peer-links/{link_id}` | pairing read |
| POST | `/api/peer-links/{link_id}/remote-code` | owner |
| POST | `/api/peer-links/{link_id}/confirm` | |
| POST | `/api/peer-links/{link_id}/revoke` | local first |
| POST | `/api/peer-links/{link_id}/reconnect` | |
| POST | `/api/circles` | |
| POST | `/api/circles/{circle_id}` | |
| DELETE | `/api/circles/{circle_id}` | |
| POST | `/api/owner/capability-ack` | |
| GET | `/api/ui/contributions` | live controls, speech providers, offers |
| GET | `/api/ui/config` | operator-published `OUROBOROS_UI_PUBLIC_*` strings: start-time snapshot, `no-store`, every `OUROBOROS_UI_DIR` mode (CLIENT_CONTRACT §2) |
| GET | `/api/ui/preferences` | conditional 304; matching saved bytes skip parsing (CLIENT_CONTRACT §9); one warning traceback per unreadable episode, every GET still reads |
| POST | `/api/ui/preferences` | |
| POST | `/api/ui/holds` | |
| GET | `/api/ui/i18n` | language, translation memory; never generates |
| POST | `/api/ui/i18n/language` | writes `OUROBOROS_UI_LANGUAGE`; broadcasts `ui_language_changed` |
| POST | `/api/ui/i18n/missing` | |
| POST | `/api/ui/i18n/import` | |
| GET | `/api/ui/i18n/export` | |
| POST | `/api/ui/i18n/regenerate` | drops generated entries; owner/imported stay |
| GET | `/api/desktop/autostart` | |
| POST | `/api/desktop/autostart` | host-OS state, `owner_audit`, no settings mirror |
| GET | `/api/desktop/background` | |
| POST | `/api/desktop/background` | persists `OUROBOROS_DESKTOP_KEEP_RUNNING`; `owner_audit` |
| GET | `/api/windows-hosting/status` | Windows hosting (§12; CLIENT_CONTRACT §11) |
| POST | `/api/windows-hosting/enable` | `owner_audit`; approved preview |
| POST | `/api/windows-hosting/setup` | 202; approved preview |
| POST | `/api/windows-hosting/undo` | 202; approved preview |
| POST | `/api/windows-hosting/authorize-key` | 200/202; approved preview |
| POST | `/api/windows-hosting/commands` | |
| POST | `/api/windows-hosting/revoke-key` | one managed key; approved preview |
| POST | `/api/windows-hosting/preview` | passive; approved by the desktop app's private channel or, when `remote`, a passkey |
| GET | `/api/windows-hosting/preview/{preview_id}` | |
| GET | `/api/windows-hosting/passkeys` | passkeys that approve own-key and passkey changes (python-fido2) |
| POST | `/api/windows-hosting/passkeys/register/begin` | https origin |
| POST | `/api/windows-hosting/passkeys/register/finish` | pending until added |
| POST | `/api/windows-hosting/passkeys/add` | approved preview (desktop app first) |
| POST | `/api/windows-hosting/passkeys/remove` | approved preview; withdraws unused approvals |
| POST | `/api/windows-hosting/passkeys/approve/begin` | `remote` preview only |
| POST | `/api/windows-hosting/passkeys/approve/finish` | user verification, counter |
| GET | `/api/model-catalog` | scopes/batch: CLIENT_CONTRACT §14 |
| POST | `/api/openai-compatible/models` | |
| POST | `/api/providers/test` | `connection_edit` binds one key, setup's `connections_if_unchanged` the list; `draft_only` refuses an occupied name (CLIENT_CONTRACT §4). |
| POST | `/api/tasks` | |
| GET | `/api/tasks` | |
| GET | `/api/tasks/{task_id}` | `review_wait=<id>`: addressed live review wait without loading ordinary detail (CLIENT_CONTRACT §7) |
| GET | `/api/tasks/{task_id}/reviews` | paged; gaps |
| GET | `/api/tasks/{task_id}/reviews/skill/{job_id}` | saved detail |
| GET | `/api/tasks/{task_id}/reviews/{record_id}/{seat_id}` | saved source; no paths |
| GET | `/api/tasks/{task_id}/events` | integer rank |
| POST | `/api/tasks/{task_id}/events` | read-only v2 cursor (§3) |
| GET | `/api/tasks/{task_id}/artifacts/{name}` | own stores: POSIX no-follow/Windows NT relative handles; admission before child-store metadata; SVG `sandbox` CSP + `nosniff`, an HTML/XML page also a download (`gateway/task_archive.py`) |
| POST | `/api/tasks/{task_id}/cancel` | (§5) |
| POST | `/api/tasks/{task_id}/hurry` | (§5) |
| POST | `/api/tasks/{task_id}/model` | `ouroboros/gateway/task_model.py`: durable root primary; set/follow/return/wait/keep |
| POST | `/api/tasks/{task_id}/pause` | (§6) |
| POST | `/api/tasks/{task_id}/owner-keep` | `OwnerKeepRequest`; keep/release materials |
| POST | `/api/tasks/{task_id}/continue` | (§6) |
| POST | `/api/tasks/{task_id}/resume` | (CLIENT_CONTRACT §8) |
| POST | `/api/call/open` | live call as room turn when Calls (beta) is on (§13) |
| POST | `/api/decisions` | Decisions retain their input separately from execution (§5); card presses distinguish choices, values and newly entered text ([CLIENT_CONTRACT](../CLIENT_CONTRACT.md), §7). |
| POST | `/api/decisions/secret` | |
| GET | `/api/cards/{card_id}` | living card body/presses |
| GET | `/api/cards/{card_id}/app` | app HTML as `text/plain`, `nosniff`, `no-store` |
| POST | `/api/cards/{card_id}/pin` | pin component card on Widgets |
| DELETE | `/api/cards/{card_id}/pin` | |
| GET | `/api/schedules` | |
| POST | `/api/schedules` | |
| POST | `/api/schedules/{schedule_id}/action` | explicit action/reason; `make_owner` only at this owner door (§5) |
| DELETE | `/api/schedules/{schedule_id}` | |
| POST | `/api/command` | |
| GET | `/api/reset` | status (CLIENT_CONTRACT §15) |
| POST | `/api/reset` | legacy; refuses |
| POST | `/api/reset/v1` | confirmed intent (CLIENT_CONTRACT §15) |
| GET | `/api/git/log` | off-loop Recovery history of the verified checkout (§8) |
| POST | `/api/git/rollback` | local Restore; index lock then checkout proof before stopping work (§8) |
| POST | `/api/git/promote` | off-loop promotion of the verified checkout under the update lock (§8) |
| GET | `/api/update/status` | passive, no network/prose; checkout refusal does not read a feed (§8) |
| POST | `/api/update/check` | fetching check, unchanged by the 6 h background probe (`03`, `05`) |
| POST | `/api/update/preflight` | |
| POST | `/api/update/description` | |
| POST | `/api/update/apply` | |
| GET | `/api/cost-breakdown` | spend, `route_preferences` (also zero-spend/503), period (CLIENT_CONTRACT §15) |
| GET | `/api/route-observation` | bounded cross-lane route awareness snapshot (same backend as `inspect_route`) |
| DELETE | `/api/route-preferences` | clears saved standing OpenRouter route preference(s) without altering Settings |
| GET | `/api/storage` | passive; `?count=` omits held count |
| POST | `/api/storage/measure` | start/join child |
| POST | `/api/storage/measure/cancel` | stop; keep saved count |
| POST | `/api/storage/free/preview` | 202 start/join; list only |
| POST | `/api/storage/free/measure` | `StorageFreeMeasureRequest`: size this plan |
| POST | `/api/storage/free` | `StorageFreeRequest`: pool `items`, `groups` or `manual` ids (`accept_loss: true`, `version`); 202 `started`/`reason` |
| GET | `/api/storage/free/items` | `StorageFreeItemsResponse`: pool/excluded/manual/outcomes page |
| GET | `/api/services/kept` | `KeptServicesResponse` (§9) |
| POST | `/api/services/kept/{launch_id}/stop` | `reason`; one launch, fresh outcome |
| POST | `/api/storage/free/cancel` | `StorageFreeCancelRequest` `{operation}` or `{}`: request Stop; `free.stop` follows its outcome; no undo |
| GET | `/api/evolution-data` | |
| GET | `/api/projects` | list/lookup; unavailable ≠ empty (CLIENT_CONTRACT §6) |
| POST | `/api/projects` | |
| POST | `/api/projects/from-task` | |
| POST | `/api/projects/{project_id}/update` | |
| POST | `/api/projects/{project_id}/delete` | |
| GET | `/api/projects/{project_id}/folder` | Explicit inspection of one folder, including Git under executor custody if mapped. Never poll for display (DEPLOYMENT “Execution domain”). |
| POST | `/api/projects/{project_id}/folder` | |
| GET | `/api/fs/dirs` | Server directories and Git markers for Projects clients, including over the network (CLIENT_CONTRACT §6). |
| GET | `/api/chat/history` | |
| GET | `/api/chat/receipts` | `gateway/chat_receipts.py`, `ChatReceiptsResponse`: visible saved addresses for explicit pending keys (CLIENT_CONTRACT §5) |
| GET | `/api/chat/archive` | |
| GET | `/api/chat/search` | |
| GET | `/api/recall` | neighbour door (CLIENT_CONTRACT §5) |
| GET | `/api/logs/{name}` | |
| GET | `/api/logs/{name}/raw` | |
| POST | `/api/chat/upload` | |
| DELETE | `/api/chat/upload` | pending uploads only, else 409 |
| POST | `/api/local-model/start` | |
| POST | `/api/local-model/stop` | |
| GET | `/api/local-model/status` | |
| POST | `/api/local-model/test` | |
| POST | `/api/local-model/install-runtime` | installs llama-cpp-python `VERIFIED_RUNTIME_VERSION` (`local_model_launch`, the release Ouroboros's checks run against) where none is installed; where one is, upgrades to the newest, which Settings confirms first |
| GET | `/api/mcp/status` | passive facts |
| POST | `/api/mcp/refresh` | list and publish |
| POST | `/api/mcp/sign-in` | sign-in + listing |
| GET | `/auth/mcp-client.json` | public MCP client document at `OUROBOROS_MCP_PUBLIC_BASE` (§7), else 404 |
| POST | `/api/sign-in` | skill sign-in steps (§13) |
| GET | `/api/sign-in/status` | read-only status (§13) |
| POST | `/api/mcp/test` | draft probe, unpublished |
| POST | `/api/mcp/import/preview` | |
| WS | `/ws` | |
| WS | `/ws/call/{call_id}` | admitted call audio/frames (`call_protocol.py`) |
| STATIC | `/static/*` | |
| STATIC | `/onboarding/static/*` | |
| STATIC | `/auth/*` | selected public login assets |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/identity` | |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/call/open` | Presence call admission (§12) |
| WS | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/call/{call_id}/peer` | granted meeting peer (§12) |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/tools/schemas` | |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/allocate-internal` | |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/inject` | |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/operations/{operation_ref:path}` | caller's accepted message, pending→terminal |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/cancel` | cancel owner; typed |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/chat/decision` | `task_decision.answer_decision` (transport skill); same `/api/decisions` answer, winner's Reply file kept; read via `rejoin_decision` |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/ui/language` | shares `ui_i18n.choose_language` |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/place` | connector place state |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/place` | DM recheck |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/turn` | capture before attention |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/delivery` | |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/history` | |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/work/{work_ref}` | |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/presence/work/{work_ref}` | retains transport queue observations |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/late_result` | `presence` grant, or an unmodified Place-less built-in: return through an admitted call reference (§12) |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/ui/ws-message` | |
| GET | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/sign-in/accounts` | caller's declared-service accounts (§13) |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/sign-in/token` | caller's own access token (§13) |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/sign-in/handover` | take over caller's earlier sign-ins (§13) |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/notify` | `notify_owner` grant: one signed `skill_notice` System row, no model turn |
| POST | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/project-notice` | `project_notice` grant: one signed System row in the Project named (`null`: Main, `notify_owner`), key replays |
| ANY | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/telegram/feed/{operation}` | `host_telegram_feed.py`, `telegram_owner_bot.py` |
| WS | `127.0.0.1:${OUROBOROS_HOST_SERVICE_PORT:-8767}/events` | |

Update-status, log-tail and schedule-list run off-loop. `/api/state` reports `current_questions`, `main_attention`, `works`, `rooms`, completeness and typed gaps (§3); `active_chat_activities` lists roots. GET neither scans chat nor mutates work. `state_publication` shares folder waits and the live model capability catalog across probe and body, so a changed catalog refreshes the display without a Settings write. Reuse follows revision and park clock. Actions: `/api/decisions` and task endpoints.

### WebSocket protocol

`/ws` streams live events; REST/history recover durable facts (CLIENT_CONTRACT §5). `gateway/ws.py` admits JSON objects: owned extension namespaces, `command` text and `chat` text/files. Chat acceptance (row → queue → echo) is chained per socket in receive order via off-loop `run_sync_to_completion`. The receive loop does not await that chain so Panic/Restart stay responsive (§5 Bridge intake); disconnect awaits `settle_to_completion`. Public sockets carry no Host Service/daemon tokens. Feature subscriptions precede first open, which waits for no state read: until a body names the Projects, the bus's `project_thread` stamp keeps their rows out of Main. Decoded frames emit `message` before their type, including reviewed Widget events.

#### WebSocket chat

`chat`: owner text/uploads; optional `sender_session_id`, `client_message_id`, `chat_id`, `project_id`, `reply_to` (row, work or letter part), `reply_excerpt`, `client_surface`. Gateway normalizes send surface (`client_surface.normalize_client_surface`), stamps `received_at`, shares `LocalChatBridge.enqueue_local_message`; promotion/steering keep origin surface, chat `transport` routes answers.

`client_message_id` rejoins only identical text, ordered attachments and Reply. Echo (`ingress_accepted`) and history: retry/bus init dispatches `ingress_pending` once; `ingress_dispatched` already entered. Unreadable history claims/writes nothing (`supervisor/message_ingress.py`); `initialization_notice` correlates source and ID refusals separately from boot failure.

Offline: `ws.js` queues in memory (overflow drops oldest, reload clears); uploads use `queue:false`. Failed writes release new uploads. `chat_attachments.js` holds unconfirmed non-commands by ID with quote and upload refs (no bytes). Echo/history settles, Send again reuses and Discard drops the ID. Send as new restores excerpt or letter-part Replies to an empty composer. Off-loop acceptance confines attachments to `data/uploads` basenames bound to measured `size`/`sha256` (swapped bytes rejected; model pixels come only from staged files). Web owner identity is fixed (`chat_id` selects a thread, never minting an external owner).

`command` routes through the bridge without rebroadcast (authority/outcomes stay outside `ws.py`). Panic bypasses the queue on the existing socket (§9); header controls keep ordinary routing, and prose never implies a command (BIBLE P5).

#### Frame addressing

Outbound types follow `gateway.contracts.WS_MESSAGE_TYPES` minus `command`. Progress carries additive `ChatOutbound` (`/api/contract`); missing fields prove no absence. `chat_row_saved` (`ChatRowSavedOutbound`) binds a delayed row to its saved address without replaying it. `update_progress_changed` invalidates update observations without proving boot completion.

Panels route by `chat_id` or `also_rooms` (`projects_changed` extends known ids pre-fetch; Main: §3). The bus stamps `project_thread` by registry membership, not ID range (Telegram unstamped); web `room_echo` is display-only (`chat_activity.mainThreadAccepts`). `log_addressing.address_task_event` stamps audiences at ingress (`0` is hidden, not absent); queued turn events carry addresses by value. `message_annotation` updates the canonical owner row; `task_named` names a card without mounting it (CLIENT_CONTRACT §5).

Extension WS traffic namespaces via `extension_loader.extension_surface_name()` so extensions cannot shadow built-ins. Each inbound frame resolves its skill and rechecks desired/reviewed/granted/enabled/live state; out-of-process handlers run in their extension child off the event loop, in-process synchronous ones off the ASGI loop, trusted in-process async ones on it; handler failure never ends the socket loop.

Each socket owns one writer and outbox (`ws._Connection`), so slow/half-open browsers delay only themselves; send failures retire the socket and log `broadcast_partial_failure` off-loop while durable producers keep their events.

#### Reconnect and recovery

Reconnect uses bounded exponential backoff and a silence watchdog. One `ws.js decideServedPage` policy (CLIENT_CONTRACT §2, §5) governs post-open reads and socket-down probes so transient drops keep in-page state. Without `served_ui` (an older core) any page, marked or not, and the core's marked page while it serves builtin (by `served_ui.revision`, its pinned files' commit; absent: `sha`) reload on a changed or unprovable SHA and keep the page and its queued frames on an unchanged SHA (or an unversioned `/api/state` with no remembered SHA, possibly stale assets). That SHA rule stands as-is for an unscoped page without profile comparison; on a scoped page, a confirmed data-profile change drops the previous profile's queued frames (`outbound_dropped`) and reloads even at the same SHA (`ws.js::_adoptServingScope`). The marked page reloads once after a restart applied a directory or `none`; an unmarked page of a current core owns its refresh and only reconnects; failed/non-OK reads never reload, and four healthy probes reload a once-connected page once per disconnect episode (`serverAnswersWhileDown` is an observation, not a cause).

On `open`, each Chat resyncs durable history off-loop (deduped against live frames; reconnect adds no row); on `close`, it withdraws online/accounting presentation. Transient frames are not durable authority: chat rows, task results, queue snapshots, Project revisions, review/cost ledgers and lifecycle state recover.
