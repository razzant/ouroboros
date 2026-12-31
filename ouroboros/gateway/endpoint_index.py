"""Gateway ABI index, re-exported by contracts.py and checked against the router.

HTTP_SHAPES and WS_SHAPES bind route and message names to TypedDicts for
GET /api/contract (schema.contract_document). Missing shapes publish as untyped.
"""

from __future__ import annotations

from typing import NamedTuple

HTTP_ENDPOINTS: tuple[str, ...] = (
    "POST /api/call/open",
    "WS /ws/call/{call_id}",
    "GET /api/health",
    "GET /api/contract",
    "GET /api/state",
    "POST /api/state/resolve",
    "GET /api/consciousness",
    "GET /api/settings",
    "POST /api/settings",
    "POST /api/settings/secret",
    "GET /api/settings/github-origin",
    "POST /api/settings/github-origin",
    "GET /api/ui/config",
    "GET /api/ui/preferences",
    "POST /api/ui/preferences",
    "POST /api/ui/holds",
    "GET /api/ui/i18n",
    "POST /api/ui/i18n/language",
    "POST /api/ui/i18n/missing",
    "POST /api/ui/i18n/import",
    "GET /api/ui/i18n/export",
    "POST /api/ui/i18n/regenerate",
    "GET /api/desktop/autostart",
    "POST /api/desktop/autostart",
    "GET /api/desktop/background",
    "POST /api/desktop/background",
    "GET /api/windows-hosting/status",
    "POST /api/windows-hosting/enable",
    "POST /api/windows-hosting/setup",
    "POST /api/windows-hosting/undo",
    "POST /api/windows-hosting/authorize-key",
    "POST /api/windows-hosting/commands",
    "POST /api/windows-hosting/preview",
    "GET /api/windows-hosting/preview/{preview_id}",
    "POST /api/windows-hosting/revoke-key",
    "GET /api/windows-hosting/passkeys",
    "POST /api/windows-hosting/passkeys/register/begin",
    "POST /api/windows-hosting/passkeys/register/finish",
    "POST /api/windows-hosting/passkeys/add",
    "POST /api/windows-hosting/passkeys/remove",
    "POST /api/windows-hosting/passkeys/approve/begin",
    "POST /api/windows-hosting/passkeys/approve/finish",
    "POST /api/owner/runtime-mode",
    "POST /api/owner/auto-grant",
    "POST /api/owner/context-mode",
    "POST /api/owner/effort-range",
    "POST /api/owner/subagents-mode",
    "POST /api/owner/chat-model",
    "POST /api/model-routing",
    "POST /api/owner/chat-processing",
    "POST /api/owner/chat-processing/batch",
    "POST /api/owner/safety-mode",
    "POST /api/owner/safety-rules",
    "POST /api/owner/safety-model",
    "POST /api/owner/capability-ack",
    "POST /api/owner/skills/{skill}/attest-review",
    "GET /api/places",
    "GET /api/places/{place_id}/rooms",
    "POST /api/places",
    "POST /api/places/{place_id}",
    "DELETE /api/places/{place_id}",
    "POST /api/circles",
    "POST /api/circles/{circle_id}",
    "DELETE /api/circles/{circle_id}",
    "POST /api/letters",
    "GET /api/letters/{letter_id}",
    "GET /api/letters/{letter_id}/state",
    "GET /api/letters/{letter_id}/result",
    "POST /api/letters/{letter_id}/cancel",
    "POST /api/peer-links/invite",
    "POST /api/peer-links/accept",
    "POST /api/peer-links/connect-ssh",
    "POST /api/peer-links/introduce",
    "GET /api/peer-links/door",
    "GET /api/peer-links/{link_id}",
    "POST /api/peer-links/{link_id}/remote-code",
    "POST /api/peer-links/{link_id}/confirm",
    "POST /api/peer-links/{link_id}/revoke",
    "POST /api/peer-links/{link_id}/reconnect",
    "POST /api/skills/{skill}/publish-preflight",
    "GET /api/model-catalog",
    "POST /api/tasks",
    "GET /api/tasks",
    "GET /api/tasks/{task_id}",
    "GET /api/tasks/{task_id}/artifacts/{name}",
    "GET /api/tasks/{task_id}/window-preview",
    "POST /api/tasks/{task_id}/window-preview",
    "GET /api/tasks/{task_id}/reviews",
    "GET /api/tasks/{task_id}/reviews/skill/{job_id}",
    "GET /api/tasks/{task_id}/reviews/{record_id}/{seat_id}",
    "GET /api/tasks/{task_id}/events",
    "POST /api/tasks/{task_id}/events",
    "POST /api/tasks/{task_id}/cancel",
    "POST /api/tasks/{task_id}/hurry",
    "POST /api/tasks/{task_id}/model",
    "POST /api/tasks/{task_id}/owner-keep",
    "POST /api/tasks/{task_id}/pause",
    "POST /api/tasks/{task_id}/continue",
    "POST /api/tasks/{task_id}/resume",
    "POST /api/decisions",
    "POST /api/decisions/secret",
    "GET /api/cards/{card_id}",
    "GET /api/cards/{card_id}/app",
    "POST /api/cards/{card_id}/pin",
    "DELETE /api/cards/{card_id}/pin",
    "GET /api/schedules",
    "POST /api/schedules",
    "POST /api/schedules/{schedule_id}/action",
    "DELETE /api/schedules/{schedule_id}",
    "POST /api/command",
    "GET /api/reset",
    "POST /api/reset",
    "POST /api/reset/v1",
    "GET /api/git/log",
    "POST /api/git/rollback",
    "POST /api/git/promote",
    "GET /api/update/status",
    "POST /api/update/check",
    "POST /api/update/preflight",
    "POST /api/update/description",
    "POST /api/update/apply",
    "GET /api/cost-breakdown",
    "GET /api/route-observation",
    "DELETE /api/route-preferences",
    "GET /api/storage",
    "POST /api/storage/measure",
    "POST /api/storage/measure/cancel",
    "POST /api/storage/free/preview",
    "POST /api/storage/free/measure",
    "POST /api/storage/free",
    "POST /api/storage/free/cancel",
    "GET /api/storage/free/items",
    "GET /api/services/kept",
    "POST /api/services/kept/{launch_id}/stop",
    "GET /api/evolution-data",
    "GET /api/projects",
    "POST /api/projects",
    "POST /api/projects/page",
    "POST /api/projects/resolve-folder",
    "POST /api/projects/from-task",
    "POST /api/projects/{project_id}/update",
    "POST /api/projects/{project_id}/delete",
    "GET /api/projects/{project_id}/folder",
    "POST /api/projects/{project_id}/folder",
    "GET /api/fs/dirs",
    "GET /api/chat/history",
    "GET /api/chat/search",
    "GET /api/chat/receipts",
    "GET /api/recall",
    "GET /api/chat/archive",
    "GET /api/logs/{name}",
    "GET /api/logs/{name}/raw",
    "POST /api/chat/upload",
    "DELETE /api/chat/upload",
    "POST /api/openai-compatible/models",
    "POST /api/providers/test",
    "GET /api/local-model/status",
    "POST /api/local-model/start",
    "POST /api/local-model/stop",
    "POST /api/local-model/test",
    "POST /api/local-model/install-runtime",
    "GET /api/mcp/status",
    "POST /api/mcp/refresh",
    "POST /api/mcp/sign-in",
    "GET /auth/mcp-client.json",
    "POST /api/sign-in",
    "GET /api/sign-in/status",
    "POST /api/mcp/test",
    "POST /api/mcp/import/preview",
    "GET /api/review-pool",
    "GET /api/claudexor/status",
    "GET /api/claudexor/maintenance/harnesses",
    "GET /api/engine-connections",
    "GET /api/engine-connections/ssh-hosts",
    "POST /api/engine-connections/{name}/check",
    "POST /api/engine-connections/{name}/disconnect",
    "GET /api/engine-connections/{name}/catalog",
    "POST /api/engine-connections/{name}/test-session",
    "POST /api/engine-connections/{name}/preflight",
    "POST /api/engine-connections/{name}/install",
    "POST /api/engine-connections/{name}/silent-period",
    "POST /api/remote-sessions/{invocation}/permission",
    "POST /api/remote-sessions/{invocation}/release-copy",
    "GET /api/update/remote-impact",
    "POST /api/claudexor/maintenance/operations",
    "GET /api/claudexor/maintenance/operations/{operation_id}",
    "POST /api/claudexor/maintenance/operations/{operation_id}/cancel",
    "POST /api/claudexor/quota/refresh",
    "GET /api/owner/claudexor/account-credits",
    "PATCH /api/owner/claudexor/account-credits",
    "POST /api/claudexor/account-resets",
    "GET /api/claudexor/account-resets/{operation_id}",
    "POST /api/claudexor/wake",
    "GET /api/claudexor/restart",
    "POST /api/claudexor/restart",
    "POST /api/claudexor/login",
    "GET /api/claudexor/login/{job_id}",
    "DELETE /api/claudexor/login/{job_id}",
    "POST /api/claudexor/login/{job_id}/input",
    "POST /api/claudexor/login/{job_id}/reconcile",
    "DELETE /api/claudexor/credential-profiles/{harness}/{profile_id}",
    "PATCH /api/claudexor/credential-profiles/{harness}/{profile_id}",
    "GET /api/widgets",
    "POST /api/widgets/fault",
    "GET /api/widget-bridge.js",
    "POST /api/widgets/asset-leases",
    "POST /api/widgets/asset-leases/{op}",
    "GET /api/extensions",
    "GET /api/extensions/{skill}/manifest",
    "GET /api/extensions/{skill}/module/{entry:path}",
    "GET /api/extensions/{skill}/ui/{revision}/{path:path}",
    "GET /api/ui/contributions",
    "GET /api/extensions/{skill}/settings_section",
    "ANY /api/extensions/{skill}/{rest:path}",
    "GET /api/skills/daemons",
    "POST /api/skills/{skill}/toggle",
    "POST /api/skills/{skill}/delete",
    "GET /api/skills/lifecycle-queue",
    "POST /api/skills/{skill}/review",
    "GET /api/skills/{skill}/review-history/{job_id}",
    "POST /api/skills/{skill}/grants",
    "GET /api/skills/{skill}/mcp-connect",
    "POST /api/skills/{skill}/mcp-connect",
    "POST /api/skills/{skill}/reconcile",
    "GET /api/marketplace/clawhub/search",
    "GET /api/marketplace/clawhub/installed",
    "GET /api/marketplace/ouroboroshub/installed",
    "GET /api/marketplace/clawhub/info/{slug:path}",
    "GET /api/marketplace/clawhub/preview/{slug:path}",
    "POST /api/marketplace/clawhub/install",
    "POST /api/marketplace/clawhub/update/{name}",
    "POST /api/marketplace/clawhub/uninstall/{name}",
    "POST /api/skills/{skill}/publication/clear",
    "GET /api/skill-sources",
    "POST /api/skill-sources",
    "POST /api/skill-sources/probe",
    "POST /api/skill-sources/my-skills",
    "POST /api/skill-sources/{source_id}",
    "POST /api/skill-sources/{source_id}/remove",
    "POST /api/skill-sources/{source_id}/refresh",
    "GET /api/skill-catalog",
    "GET /api/skill-catalog/search",
    "GET /api/skill-catalog/item/{source_id}/{name:path}",
    "POST /api/skill-catalog/install",
    "POST /api/skills/{skill}/update",
    "POST /api/skills/{skill}/uninstall",
    "GET /api/onboarding/starter-skills",
    # The wizard PAGE (one onboarding host: blocking overlay frame, a page of
    # its own). /api/onboarding stays the readiness probe.
    "GET /onboarding",
    "GET /api/onboarding",
    "GET /api/onboarding/bootstrap",
    "POST /api/onboarding/subagents/preview",
    "POST /api/onboarding/model-catalog",
    "POST /api/onboarding/connection/identity",
    "POST /api/onboarding/complete",
    "GET /api/onboarding/complete",
    "POST /api/onboarding/restart",
    "DELETE /api/onboarding/restart",
    "GET /api/files/list",
    "GET /api/files/read",
    "GET /api/files/content",
    "GET /api/files/download",
    "POST /api/files/upload",
    "POST /api/files/mkdir",
    "POST /api/files/write",
    "POST /api/files/delete",
    "POST /api/files/transfer",
    "WS /ws",
)


class Shape(NamedTuple):
    """Published shapes of one ``HTTP_ENDPOINTS`` token.

    ``responses`` reads ``"200:TaskCreateResponse 400,409,503:ErrorResponse"``: statuses, then
    a body; ``4xx``/``5xx`` cover otherwise unlisted error statuses. The body is
    a contract TypedDict name (JSON), a media kind (``json`` = JSON whose shape is
    not published, ``html``, ``text``, ``sse``, ``file``, ``zip``, ``js``, ``empty``, ``any``), a kind with
    the TypedDict its items follow (``sse/TaskEvent``), or alternatives joined by ``|``.
    ``request`` uses the same body words (plus ``multipart``); ``query`` names the parameters
    the handler reads and ``headers`` the request headers it reads (a ``!`` suffix: required).
    Gateway-wide rules cover what a row does not list: 403 ``cross_origin_request`` from the browser
    boundary, 401 from the network auth gate, and 500 as ``ErrorResponse`` or plain text for an
    unexpected failure.
    """

    responses: str
    request: str = ""
    query: str = ""
    note: str = ""
    headers: str = ""


_TASK_ERRORS = "400,404,409,503:ErrorResponse"
_FILE_ERRORS = "400,403,404,409,500:ErrorResponse"
_FILE_TARGET_ERRORS = "400,403,404,500:ErrorResponse 409:FilePathExistsResponse|ErrorResponse"
_SETTINGS_REFUSAL = "400,409,503:SettingsWriteRefusal"
_SKILL_REFUSAL = "400,404,409:SkillActionRefusal"
_LOGIN_JOB = "200:ClaudexorLoginJobResponse 400:ErrorResponse 404,410:ClaudexorLoginJobProblem 503:ErrorResponse"
_MAINTENANCE = "400,409,503:ClaudexorMaintenanceProblem"
_CLAWHUB_ERRORS = "400,404,409,429,502:ErrorResponse"
_INSTALL = "200:MarketplaceInstallResponse 400:MarketplaceInstallResponse|ErrorResponse 404,409,429:MarketplaceInstallResponse"
_IN_LANE = "runs in the one skill lifecycle lane until it settles (watch GET /api/skills/lifecycle-queue)"
_SOURCES_WRITE = "409,503:SettingsWriteRefusal"
_INSTALL_REFUSAL = "404,409,429,502:SkillCatalogInstallResponse"
_ENGINE = "relays the bundled Claudexor engine"

HTTP_SHAPES: dict[str, Shape] = {
    "POST /api/call/open": Shape("200:CallOpenResponse 409:CallRefusal", "CallOpenRequest"),
    "GET /api/health": Shape("200:HealthResponse"),
    "GET /api/contract": Shape("200:GatewayContractResponse"),
    "GET /api/state": Shape("200:StateResponse|CompactStateResponse 500:ErrorResponse", query="bindings_since view",
                            note="view=compact replaces the full placement maps with placement_revision and ignores bindings_since"),
    "POST /api/state/resolve": Shape("200:StateResolveResponse 400,503:ErrorResponse", "StateResolveRequest",
                                     note="Read only. At most 200 task and chat ids combined, counting duplicates."),
    "GET /api/consciousness": Shape("200:json 503:json", query="switch localized", note="?switch=on|off: SwitchPreview {to, lines, places[{place_id, label, state, people, people_capped?}] | places null when unread} read at the press; localized=1 translates ordinary preview lines; else status/detail, position/gloss, appointment_at, live_wake_held, live_wake_hold, allowance_status/open_rows/room_after, model_route, spend by cause, places_brief; RecentWakesView: recent_wakes: RecentWake[] | null, recent_wakes_coverage names the shared 50-wake/48 h cap or read failure; full Places use /api/places"),
    "GET /onboarding": Shape("200:html 303:empty", query="builtin",
                             note="selected setup or builtin wizard; builtin=1 forces builtin; interrupted Reset redirects to the selected main interface"),
    "GET /api/onboarding": Shape("200:html 204:empty 409:ErrorResponse",
                                note="204: a ready provider exists, with X-Ouroboros-First-Access while a first setup's restart is offered; 409 reset_interrupted: finish Reset in Settings"),
    "GET /api/onboarding/bootstrap": Shape("200:OnboardingBootstrapResponse 409:ErrorResponse",
                                           note="read-only; writes nothing; 409 reset_interrupted: finish Reset in Settings"),
    "POST /api/onboarding/subagents/preview": Shape(
        "200:OnboardingSubagentsPreviewResponse 400,409:SettingsWriteRefusal 503:SettingsWriteRefusal|OnboardingPresetFailureResponse",
        "OnboardingCompleteRequest",
        note="read-only draft. On can_exclude, retry or explicitly add the reported programs to skipSubscriptionPresetsFor. Send the nonblank Main, all shown models and roster to Start"),
    "POST /api/onboarding/model-catalog": Shape(
        "200:ModelCatalogResponse 400,409:SettingsWriteRefusal", "OnboardingCompleteRequest", query="provider_id",
        note="read-only; the model catalog of the access an unsaved setup draft names (its access fields alone)"),
    "POST /api/onboarding/connection/identity": Shape(
        "200:ConnectionIdentityResponse 400,404,500,503:ConnectionIdentityResponse", "ConnectionIdentityRequest",
        note="writes nothing; the declared function of a built-in skill's connection card names the token's account"),
    "POST /api/onboarding/complete": Shape(
        "200:OnboardingCompleteResponse 400,403,409,500,503:SettingsWriteRefusal|OnboardingPresetFailureResponse",
        "OnboardingCompleteRequest", note="atomic setup writer. For an untouched posted proposal set generatedSubagents to recheck session models. On 503 retry Preview or offer skipSubscriptionPresets (can_skip) or skipSubscriptionPresetsFor (can_exclude). Finish Reset first on 409 reset_interrupted. 409 processing_recovery_confirmation_required: ask its message, then repeat the same body with its token"),
    "GET /api/onboarding/complete": Shape(
        "200:OnboardingAttemptResponse 400:ErrorResponse", query="attempt",
        note="read-only; what became of the completion attempt whose attempt_id is given"),
    "POST /api/onboarding/restart": Shape(
        "204:empty 409:ErrorResponse",
        note="only while X-Ouroboros-First-Access is offered; asked for, not finished: read boot.since"),
    "DELETE /api/onboarding/restart": Shape("204:empty", note="the person goes on without it; the offer is gone"),
    "GET /api/settings": Shape(
        "200:SettingsReadResponse|MainMemoryBudgetResponse|ResponseLimitPreview|WebSearchRoute 400:ErrorResponse",
        query="websearch_preview response_limit_preview main_memory_budget model account local backend role window window_from window_account",
        note="masked secrets read back as placeholders; sending a placeholder keeps the stored value; main_memory_budget=1 answers the read-only Models meter; websearch_preview=1 sends nothing and carries a skill Source's confirmation_token"),
    "POST /api/settings": Shape(
        "200:SettingsSaveResponse 400,403,409,502,503:SettingsWriteRefusal 500:SettingsPostCommitFailureResponse", "SettingsSaveRequest",
        note="partial setting keys; if_unchanged checks per-key tokens; unset restores omission; restart_state includes running values; 409 reset_interrupted: finish Reset first; 409 websearch_confirmation_required: preview the skill Source and repeat its token; 409 processing_recovery_confirmation_required: ask its message, then repeat the same body with its token"),
    "POST /api/settings/secret": Shape("200:SettingsSecretResponse 400,404,409:ErrorResponse", "SettingsSecretRequest",
                                       note="reveals one stored secret, no-store; writes nothing"),
    "GET /api/settings/github-origin": Shape("200:GitHubOriginStatus 409,503:SettingsWriteRefusal",
                                             note="local Git and settings only; HEAD has the same status without a body; no provider request"),
    "POST /api/settings/github-origin": Shape(
        "200:GitHubOriginPreview|GitHubOriginSaved|GitHubOriginLocalOnly 400,403,409,502,503:SettingsWriteRefusal 500:SettingsPostCommitFailureResponse", "GitHubOriginRequest",
        note="POST alone interprets actions; omitting confirmation on a recognized connect/create previews; confirmation binds account, repository, visibility, current origin and local-only state; local_only stops further automatic pushes; does not push"),
    "GET /api/ui/config": Shape(
        "200:UiPublicConfigResponse",
        note="no-store; read once per server generation; the query selects nothing; writes nothing"),
    "GET /api/ui/preferences": Shape("200:UiPreferencesResponse 304:empty", headers="If-None-Match",
                                     note="private, no-store; readable saved data has a weak ETag; naming its tag (weak or strong, also in a list) gets an empty 304; * alone does not"),
    "GET /api/ui/contributions": Shape("200:UiContributionsResponse", note="live contributions, offers and owner preferences; no-store"),
    "POST /api/ui/preferences": Shape("200:UiPreferencesResponse 400,503:ErrorResponse", "json"),
    "POST /api/ui/holds": Shape("200:UiHoldsResponse 400,503:ErrorResponse", "UiHoldsRequest",
                                note="names new holds in one System row per owning chat; a repeat names nothing"),
    "GET /api/ui/i18n": Shape("200:UiI18nResponse"),
    "POST /api/ui/i18n/language": Shape(
        "200:UiI18nResponse 400:ErrorResponse|SettingsWriteRefusal 409,502,503:SettingsWriteRefusal",
        "UiI18nLanguageRequest", note="also broadcasts ui_language_changed"),
    "POST /api/ui/i18n/missing": Shape("200:UiI18nMissingResponse 400,409:ErrorResponse", "UiI18nMissingRequest"),
    "POST /api/ui/i18n/import": Shape("200:UiI18nImportResponse 400,503:ErrorResponse", "UiI18nMemoryDocument",
                                      note="replaces the imported layer; broadcasts ui_i18n_updated for the current language"),
    "GET /api/ui/i18n/export": Shape("200:UiI18nMemoryDocument 404,409,503:ErrorResponse", query="language",
                                     note="the memory file as an attachment; English has none (404)"),
    "POST /api/ui/i18n/regenerate": Shape(
        "200:UiI18nRegenerateResponse 400,409,503:ErrorResponse", "UiI18nRegenerateRequest",
        note="broadcasts ui_i18n_updated; generation continues in the background (GET /api/ui/i18n)"),
    "GET /api/desktop/autostart": Shape("200:DesktopAutostartResponse 500:ErrorResponse"),
    "POST /api/desktop/autostart": Shape("200:DesktopAutostartResponse 400,409,500:ErrorResponse", "OwnerEnabledRequest",
                                         note="the OS sign-in entry; 409 when unavailable on this host"),
    "GET /api/desktop/background": Shape("200:DesktopAutostartResponse"),
    "POST /api/desktop/background": Shape(f"200:DesktopAutostartResponse {_SETTINGS_REFUSAL}", "OwnerEnabledRequest"),
    "GET /api/windows-hosting/status": Shape("200:json", note="no-store; {supported: false} off Windows; readiness items, account, first_connect, server, door, operation, managed_keys"),
    "POST /api/windows-hosting/enable": Shape("200:json 400,403,409,501:ErrorResponse", "WindowsHostingEnableRequest",
                                              note="{enabled, force?, approval}; each step reports its own result; 409 cli_foreign; 403/409 approval"),
    "POST /api/windows-hosting/setup": Shape("202:json 400,403,409,501,503:ErrorResponse", "WindowsHostingSetupPressRequest",
                                             note="{key?, interfaces?, approval}; {operation_id, comment_dropped}; one UAC prompt in a worker; poll the status operation"),
    "POST /api/windows-hosting/undo": Shape("202:json 400,403,409,501,503:ErrorResponse", "WindowsHostingUndoRequest",
                                            note="{approval}; reverses the recorded setup; 409 receipt_missing or receipt_invalid"),
    "POST /api/windows-hosting/authorize-key": Shape("200,202:json 400,403,409,501,503:ErrorResponse", "WindowsHostingKeyRequest",
                                                     note="{key, approval}; 202 with operation_id for an administrator account"),
    "POST /api/windows-hosting/commands": Shape("200:json 400,501,503:ErrorResponse", "WindowsHostingSetupRequest",
                                                note="{key?, interfaces?}; the Copy commands text; changes nothing"),
    "POST /api/windows-hosting/preview": Shape("200:WindowsHostingPreviewResponse 400,409,501,503:ErrorResponse", "WindowsHostingPreviewRequest",
                                               note="no-store; the server's words for one change; changes nothing; approved in the desktop app on this PC or, when remote, with a passkey"),
    "GET /api/windows-hosting/preview/{preview_id}": Shape("200:json 404:ErrorResponse",
                                                           note="no-store; WindowsHostingPreviewResponse, {supported: false} off Windows; passive"),
    "POST /api/windows-hosting/revoke-key": Shape("200:json 400,403,409,501,503:ErrorResponse", "WindowsHostingRevokeKeyRequest",
                                                  note="{sha, approval}; removes one key Ouroboros added to this account's own key file; 409 key_not_managed or elevation_not_delegated"),
    "GET /api/windows-hosting/passkeys": Shape("200:json 503:ErrorResponse",
                                               note="no-store; {available, unavailable_reason, max, passkeys, pending}; never a public key"),
    "POST /api/windows-hosting/passkeys/register/begin": Shape("200:json 400,409,501,503:ErrorResponse", "WindowsHostingPasskeyNameRequest",
                                                               note="{token, options}: WebAuthn creation options for the request's https Origin; user verification required"),
    "POST /api/windows-hosting/passkeys/register/finish": Shape("200:json 400,409,501,503:ErrorResponse", "WindowsHostingPasskeyCeremonyRequest",
                                                                note="{pending_id, code, fingerprint}; pending until an approved add_passkey change adds it"),
    "POST /api/windows-hosting/passkeys/add": Shape("200:json 400,403,409,501,503:ErrorResponse", "WindowsHostingPasskeyAddRequest",
                                                    note="{pending, approval}; the passkeys view"),
    "POST /api/windows-hosting/passkeys/remove": Shape("200:json 400,403,404,409,501,503:ErrorResponse", "WindowsHostingPasskeyRemoveRequest",
                                                       note="{id?, approval}; without id removes every passkey; withdraws their unused approvals"),
    "POST /api/windows-hosting/passkeys/approve/begin": Shape("200:json 400,404,409,501,503:ErrorResponse", "WindowsHostingPasskeyApproveRequest",
                                                              note="{token, options}; 409 elevation_not_delegated, approval_local_only, approval_stale, passkey_none or passkey_site_unusable"),
    "POST /api/windows-hosting/passkeys/approve/finish": Shape("200:json 400,409,501,503:ErrorResponse", "WindowsHostingPasskeyCeremonyRequest",
                                                               note="{approved, preview_id}; the press then uses the approval once"),
    "POST /api/owner/runtime-mode": Shape(f"200:OwnerRuntimeModeResponse {_SETTINGS_REFUSAL}", "OwnerRuntimeModeRequest"),
    "POST /api/owner/auto-grant": Shape(f"200:OwnerAutoGrantResponse {_SETTINGS_REFUSAL}", "OwnerEnabledRequest"),
    "POST /api/owner/context-mode": Shape(f"200:OwnerContextModeResponse {_SETTINGS_REFUSAL} 404:SettingsWriteRefusal", "OwnerContextModeRequest"),
    "POST /api/owner/subagents-mode": Shape(f"200:OwnerSubagentsModeResponse {_SETTINGS_REFUSAL} 404:SettingsWriteRefusal", "OwnerSubagentsModeRequest",
                                            note="live room choice; optional project_id, otherwise Main"),
    "POST /api/owner/effort-range": Shape(f"200:OwnerEffortRangeResponse {_SETTINGS_REFUSAL} 404:SettingsWriteRefusal", "OwnerEffortRangeRequest",
                                          note="helper min <= max; primary independent; optional project_id, otherwise Main"),
    "POST /api/owner/chat-model": Shape(f"200:OwnerChatModelResponse {_SETTINGS_REFUSAL} 404:SettingsWriteRefusal", "OwnerChatModelRequest",
                                        note="model for new work; project_id or scope: main_chat. Rules accept routing_revision; legacy if_unchanged is refused."),
    "POST /api/model-routing": Shape("200:ModelRoutingSettingsResponse 400,403,409,503:ModelRoutingSettingsRefusal",
                                     "ModelRoutingSettingsRequest"),
    "POST /api/owner/chat-processing": Shape(f"200:OwnerChatProcessingResponse {_SETTINGS_REFUSAL} 404:SettingsWriteRefusal",
                                             "OwnerChatProcessingRequest",
                                             note="Default is the empty tier; project_id or scope: main_chat. Main chat Ultrafast uses confirmed with the destination and any API connection revision; if_unchanged is refused."),
    "POST /api/owner/chat-processing/batch": Shape(
        "200:OwnerChatProcessingBatchResponse 400,409,503:SettingsWriteRefusal", "OwnerChatProcessingBatchRequest",
        note="Carry each group's profile_scope and expected unchanged. Set open rooms atomically, restore matching rooms even if closed."),
    "POST /api/owner/safety-rules": Shape(f"200:OwnerSafetyRulesResponse {_SETTINGS_REFUSAL} 500:SettingsPostCommitFailureResponse", "OwnerSafetyRulesRequest"),
    "POST /api/owner/safety-model": Shape(f"200:OwnerSafetyModelResponse {_SETTINGS_REFUSAL} 500:SettingsPostCommitFailureResponse", "OwnerSafetyModelRequest"),
    "POST /api/owner/safety-mode": Shape(f"200:OwnerSafetyModeResponse {_SETTINGS_REFUSAL} 500:SettingsPostCommitFailureResponse", "OwnerSafetyModeRequest"),
    "POST /api/owner/capability-ack": Shape(
        "200:ResponseLimitAckResponse|ContextWindowAckResponse 400:ErrorResponse", "CapabilityAckRequest",
        note="writes acknowledgement evidence for one exact route, never settings; a repeat overwrites it"),
    "POST /api/owner/skills/{skill}/attest-review": Shape(
        "200,409:SkillReviewResponse 400:ErrorResponse", "SkillRevisionRequest",
        note=f"the owner's review verdict; 409 when refused (ok false); {_IN_LANE}"),
    "GET /api/places": Shape("200:json", note="Places (each with its quiet cause when one holds), CircleSummary circles once, installed connector declarations and connect_note; §12 Places"),
    "GET /api/places/{place_id}/rooms": Shape("200:PlaceRoomsResponse 404,503:ErrorResponse", note="lazy indexed captured-room discovery; history uses /api/chat/history"),
    "POST /api/places": Shape("200:json 400,409:json", "PlaceConnectRequest", note="connect from a declared connector; an Add's words land with a new place, 409 place_exists names a connected one"),
    "POST /api/places/{place_id}": Shape("200:json 400,409:json", "PlaceUpdateRequest", note="atomic owner-authored place choices, its circle and description included"),
    "DELETE /api/places/{place_id}": Shape("200:json 400,409:json", "PlaceDisconnectRequest", note="disconnect with optional revision; room history stays"),
    "POST /api/circles": Shape("200:json 400:json", "CircleCreateRequest", note="a new circle last in the order; owner-authored words"),
    "POST /api/circles/{circle_id}": Shape("200:json 400,409:json", "CircleUpdateRequest", note="rename or reword with optional revision"),
    "POST /api/letters": Shape(
        "200:json 400,401,403,404,409,429,503:json",
        headers="X-Ouroboros-Link! X-Ouroboros-Install! X-Ouroboros-Protocol!",
        note="gateway/peer_contracts.py LetterCreateRequest -> LetterStatus (a work letter) | LetterAnswerReceipt "
             "(in_reply_to, once its mailbox row is proven) | PeerMessageReceipt (kind='message') | LetterRefusal: a "
             "linked Ouroboros's work letter starts ordinary work, an answer wakes the asking letter, and kind='message' "
             "captures a standalone note in the link's Presence room (no task, no may_start required; received != read; "
             "429 asks for the same letter later); "
             "one letter id is one outcome on its link, and 503 is not known now: retry"),
    "GET /api/letters/{letter_id}": Shape("200:json 400,401,403,404,503:json",
                                          headers="X-Ouroboros-Link! X-Ouroboros-Install! X-Ouroboros-Protocol!",
                                          note="LetterStatus, also while the link is paused: state, an addressed "
                                               "question (or its held code without its words), a short failure; a "
                                               "delivered answer's id reads its letter"),
    "GET /api/letters/{letter_id}/state": Shape("200:json 400,401,403,404,503:json",
                                                headers="X-Ouroboros-Link! X-Ouroboros-Install! X-Ouroboros-Protocol!",
                                                note="LetterStateView {letter_id, state, view: 'state', phase?}: "
                                                     "what a sender's Stop reads back, also across a Pause; never a "
                                                     "question, failure text or result"),
    "GET /api/letters/{letter_id}/result": Shape("200:json 400,401,403,404,409,503:json",
                                                 headers="X-Ouroboros-Link! X-Ouroboros-Install! X-Ouroboros-Protocol!",
                                                 note="LetterResult only when done (result_available says whether an "
                                                      "addressed answer was kept, result_held names a hold of one "
                                                      "that was); otherwise 409 not_done with the state"),
    "POST /api/letters/{letter_id}/cancel": Shape("200:json 400,401,403,404,503:json",
                                                  headers="X-Ouroboros-Link! X-Ouroboros-Install! X-Ouroboros-Protocol!",
                                                  note="the link's own Stop of the letter's root and its helpers (never "
                                                       "my human's); the Stop's owner decides what of a settled root runs"),
    "POST /api/peer-links/invite": Shape("200:json 400,403,501,503:PeerLinkRefusal",
                                         note="owner door {own_url?, label?, own_label?, note?, may_start, remote?}: "
                                              "one-time v1 (same computer) or v2 (remote channel door_dir) invitation "
                                              "(15 minutes); its key leaves with it unless a link takes it"),
    "POST /api/peer-links/accept": Shape("200:json 400,401,403,409,410,501,502,503,504:PeerLinkRefusal",
                                         note="owner door {invite, preview?, own_url?, session?, ssh_alias?, label?, "
                                              "own_label?, note?, may_start}: preview or accept (v2 uses 12-hex session "
                                              "or starts an SSH channel holder via ssh_alias); one acceptance per link"),
    "POST /api/peer-links/connect-ssh": Shape(
        "200:PeerConnectSshResponse 400,401,403,409,410,501,502,503,504:PeerLinkRefusal", "PeerConnectSshRequest",
        note="owner door: SSH introduction and remote code check; 409 link_already_pending names the existing link_id"),
    "POST /api/peer-links/introduce": Shape("200:json 400,401,403,503:json", headers="X-Ouroboros-Invite!",
                                            note="the accepting side's call {link_id, install_id, url | session, "
                                                 "key_sha256, label?, may_start?, protocol?} under the one-time "
                                                 "invitation token (main port for v1, letters door for v2)"),
    "GET /api/peer-links/door": Shape(
        "200:json 400,403,501,503:PeerLinkRefusal",
        note="owner door, read only: the running TLS letters door {transport, door_port, socket_path, "
             "door_cert_sha256}; peer_door_not_running when none runs"),
    "GET /api/peer-links/{link_id}": Shape(
        "200:PeerLinkIntroResponse 403,503:PeerLinkRefusal",
        note="owner-only local pairing read with ssh_auto, ssh_alias and transport; no place/channel materialization"),
    "POST /api/peer-links/{link_id}/remote-code": Shape(
        "200:PeerRemoteCodeResponse 400,401,403,409,501,502,503,504:PeerLinkRefusal", "PeerRemoteCodeRequest",
        note="owner door only; takes {}; reads remote code and code_check for this locally pending automatic SSH link"),
    "POST /api/peer-links/{link_id}/confirm": Shape(
        "200:PeerLinkView 400,401,403,409,501,502,503,504:PeerLinkRefusal", "PeerLinkConfirmRequest",
        note="owner door: local confirmation; confirm_remote compares codes and confirms remote first if still needed"),
    "POST /api/peer-links/{link_id}/revoke": Shape(
        "200:PeerLinkRevokeResponse 400,401,403,409,503:PeerLinkRefusal", "PeerLinkRevokeRequest",
        note="owner door: retires the local link first; revoke_remote reports best-effort cleanup of an automatic SSH link"),
    "POST /api/peer-links/{link_id}/reconnect": Shape("200:PeerReconnectResponse 400,401,403,409,501,503:PeerLinkRefusal",
                                                      note="owner door: wakes or restarts an opener SSH channel holder "
                                                           "and returns check completion separately from the link observation"),
    "DELETE /api/circles/{circle_id}": Shape("200:json 400,409:json", "CircleDeleteRequest", note="its places stay connected and leave it atomically; returns its words and the detached places"),
    "POST /api/skills/{skill}/publish-preflight": Shape(
        "200,400,404,409,503:SkillPublishPreflightResponse", "SkillPublishPreflightRequest",
        note="read-only; every status carries the same shape; state hard_block is a refusal; destination "
             "{source_id, mode} picks where it would go (default: the skill's origin, else the hub)"),
    "GET /api/model-catalog": Shape("200:ModelCatalogResponse|ModelProcessingResponse 400:ErrorResponse",
                                    query="view provider_id source_id harness_id credential_profile_id processing_model contexts",
                                    note="read-only; a provider that failed is an errors row, not a failed read; "
                                         "processing_model answers ModelProcessingResponse for that one route; "
                                         "contexts=1 rides harness_id=cursor only, else 400"),
    "POST /api/providers/test": Shape("200:ProviderTestResponse 400,409:ErrorResponse", "ProviderTestRequest",
                                      note="an outdated edit refuses before discovery; a failed probe is 200 with ok false; nothing is saved"),
    "POST /api/tasks": Shape(
        f"200:TaskCreateResponse {_TASK_ERRORS} 422:TaskCreateResponse", "TaskCreateRequest",
        note="task_id is the operation identity; 503 status unconfirmed is an unknown outcome: never resend under a new id"),
    "GET /api/tasks": Shape("200:TaskListResponse 503:ErrorResponse", query="status limit queue_only"),
    "GET /api/tasks/{task_id}": Shape("200:TaskDetailResponse 400,404,503:ErrorResponse", query="review_wait quiz_id"),
    "GET /api/tasks/{task_id}/window-preview": Shape(
        "200:file 204,403,409,503:empty", query="attempt room session after",
        headers="X-Window-Preview! X-Profile-Scope!",
        note="local desktop owner only; live image/png with X-Window-Frame ASCII JSON on 200; "
             "204 with the same header when the current sequence equals after; "
             "204 with X-Window-Preview-State: blank and X-Window-Preview-Hold ASCII JSON, no X-Window-Frame, "
             "when there is no picture to show; either header may include hold_scope "
             "(64 lowercase hex digits, one PID in this tool loop) for reminders; "
             "503 with X-Window-Preview-State: withheld hides both pictures; all no-store"),
    "POST /api/tasks/{task_id}/window-preview": Shape(
        "200:file|json 400,403,409,503:empty",
        "WindowPreviewGuideRequest|WindowPreviewLocateRequest|"
        "WindowPreviewTakeOrClearRequest|WindowPreviewVerifyOrGiveRequest",
        query="attempt room session after",
        headers="X-Window-Preview! X-Profile-Scope! Content-Type!",
        note="local desktop owner only. Send at most 1024 bytes of UTF-8 JSON with exactly the keys for one op, "
             "each once. Integer ranges are seq [1, 2**63), x and y [0, 2**31) and hold_generation [0, 2**53). "
             "A successful guide returns the exact dated PNG with X-Window-Frame. Other commands return JSON. "
             "Verify checks an existing hold; "
             "a typed command refusal returns JSON with ok:false; a Guide 503 may also withhold both pictures as above; "
             "a 403, 409 or 503 with X-Window-Preview-State: unconfirmed means that the command left and got no whole "
             "answer, so it may still take effect; all no-store"),
    "GET /api/tasks/{task_id}/artifacts/{name}": Shape(
        "200,206:file 400,404,409,410,500,503:ErrorResponse", query="relpath archive source letter", headers="Range",
        note="Range supported; x-ouroboros-artifact-sha256 when the bytes are verified; ?letter=<letter id> with "
             "{letter_id}.letter.txt or .answer.txt: the whole words of that letter of this task as text, read on "
             "demand from this side's records (409 reply_not_given: never a reply not given to this sender)"),
    "GET /api/tasks/{task_id}/events": Shape(
        "200:sse/TaskEvent 400,404:sse", query="cursor wait",
        note="resume with ?cursor=<last event id>; a 400/404 stream carries one error event"),
    "GET /api/tasks/{task_id}/reviews": Shape(
        "200:TaskReviewHistoryResponse 400,503:ErrorResponse", query="offset limit",
        note="passive paged ledger history for this exact task, with per-record gaps; no-store"),
    # Both text exports carry X-Review-Export-SHA256 (delivered redacted bytes).
    # The exact ledger/plan source export also carries X-Review-Source-SHA256 (saved original bytes).
    "GET /api/tasks/{task_id}/reviews/skill/{job_id}": Shape(
        "200:text 400,404,503:ErrorResponse", query="skill format",
        note="task-bound saved skill detail export; complete safe normalized text, no-store; existing desktop bridge prefix"),
    "GET /api/tasks/{task_id}/reviews/{record_id}/{seat_id}": Shape(
        "200:text 400,404,409:ErrorResponse", query="role part sha256 domain",
        note="exact task/record/seat source selected by SHA, not a path; redacted complete text, no-store; original and export SHA differ when redacted"),
    "POST /api/tasks/{task_id}/events": Shape(
        "200:sse/TaskEvent 400,404:ErrorResponse", "TaskEventsRequest",
                                             note="v2 cursor: send back the cursor of the last event processed"),
    "POST /api/tasks/{task_id}/cancel": Shape(
        f"200,202:TaskCancelResponse {_TASK_ERRORS}", "TaskCancelRequest",
        note="stop_action_id identifies one Stop; an exact retry joins a pending Stop; after teardown it may return 404; 202 = the Stop is recorded and still pending (graceful, or an immediate teardown not yet confirmed)"),
    "POST /api/tasks/{task_id}/hurry": Shape(f"200:TaskHurryResponse {_TASK_ERRORS}", "TaskHurryRequest"),
    "POST /api/tasks/{task_id}/model": Shape(
        "200:TaskModelResponse 400,404,503:ErrorResponse 409:TaskModelRecipientRefusal|TaskModelSuccessor|ErrorResponse",
        "TaskModelRequest", note="if_current selects active work only. With restore_source, restore a tier without waking "
                                 "the work. on_continue changes only future inheritance. Follow only an already_continued receipt."),
    "POST /api/tasks/{task_id}/owner-keep": Shape(f"200:OwnerKeepResponse {_TASK_ERRORS}", "OwnerKeepRequest",
                                                  note="keeps exactly this task's materials; status says what the answer could truthfully promise"),
    "POST /api/tasks/{task_id}/pause": Shape(f"200,202:TaskPauseResponse {_TASK_ERRORS}", "TaskPauseRequest"),
    "POST /api/tasks/{task_id}/continue": Shape(
        "200:TaskContinueResponse 400,404,409,503:TaskContinueResponse|ErrorResponse", "TaskContinueRequest",
        headers="X-Ouroboros-Surface X-Ouroboros-Actor X-Ouroboros-Task-Id",
        note="Retry a timeout or 503 with the same action_nonce. A 409 with state=bound names the nonce to retry. "
             "On success, absent held means the current hold is unknown."),
    "POST /api/tasks/{task_id}/resume": Shape("200:TaskResumeResponse 400,404,409,503:ErrorResponse", "TaskResumeRequest",
                                              note="a budget-paused task; not idempotent: a repeat is refused; "
                                                   "a 409 may list acceptable_unknown ids to name in the body; "
                                                   "a malformed body answers 400 naming the field; supervisor "
                                                   "store/authority refusals, including root_accounting_unavailable, "
                                                   "answer 503 with resume_refused:true and their own message (a record may "
                                                   "already be written); proven exhaustion is 409; an unmarked 503 is unknown; "
                                                   "an owner Resume at an own wake's allowance may include consciousness_resume"),
    "POST /api/decisions": Shape(
        "200,202:DecisionResponse 400,404,501:ErrorResponse 409,503:DecisionResponse|ErrorResponse",
        "DecisionRequest", note="request_id is the idempotency key; the first answer wins (a card press: unless once)"),
    "POST /api/decisions/secret": Shape(
        "200:SecretDecisionResponse 400,404,409,500,503:SecretDecisionResponse", "SecretDecisionRequest",
        note="saveSecretToken, cancel, status: values reach Settings only; saved is on both sides of the commit; no-store"),
    "GET /api/cards/{card_id}": Shape("200:CardResponse 404:ErrorResponse", note="read-only; the current body and presses"),
    "GET /api/cards/{card_id}/app": Shape(
        "200:text 404:ErrorResponse", note="the app's HTML as text/plain for a sandboxed srcdoc; never served as a page"),
    "POST /api/cards/{card_id}/pin": Shape(
        "200:CardPinResponse 404,409,503:ErrorResponse", note="component cards only; broadcasts extension_lifecycle"),
    "DELETE /api/cards/{card_id}/pin": Shape("200:CardPinResponse 503:ErrorResponse", note="a repeat answers pinned false"),
    "GET /api/chat/history": Shape(
        "200,400,409,503:ChatHistoryResponse", query="chat_id cursor around n_human n_progress limit reason mode decision detail repair",
        note="an error page echoes the cursor sent, so the same request can be repeated; "
             "reason, mode, decision and detail only say why the read was made (counted, never a selector); "
             "repair=settled: after reads answer a shown task that settled with `repairs`"),
    "GET /api/chat/search": Shape(
        "200,400,409,503:ChatSearchResponse", query="chat_id q cursor",
        note="read-only; one bounded read of the room's saved messages as candidates, newest first; the cursor continues older"),
    "GET /api/chat/receipts": Shape(
        "200:ChatReceiptsResponse 400,503:ErrorResponse", query="chat_id pending",
        note="read-only, no read credit; pending (repeatable, 1..32) names rows live frames showed before their write "
             "(dialogue_retry.pending_key); answers those saved and shown in chat_id, as WS chat_row_saved does"),
    "GET /api/recall": Shape(
        "200:RecallSearchResponse|RecallRowResponse 400,403,404,409,503:ErrorResponse",
        query="words room_id voice order date_from date_to count offset snapshot row",
        note="read-only neighbour door: a raw loopback peer without forwarding headers only (403 recall_peer_closed "
             "before any read, whatever the password); words (repeatable) or one row; no model turn"),
    "GET /api/chat/archive": Shape(
        "200:ChatArchiveResponse 400,404,409,503:ErrorResponse", query="room before",
        note="read-only, no read credit; while Main's history refuses for the Project registry: rows evidence places, oldest first"),
    "POST /api/chat/upload": Shape("200:UploadResponse 400:ErrorResponse", "multipart", note="form field file"),
    "DELETE /api/chat/upload": Shape("200:ChatUploadDeleteResponse 400,404,409:ErrorResponse", "ChatUploadDeleteRequest",
                                     note="pending uploads only; a repeat answers 404"),
    "GET /api/projects": Shape("200:ProjectListResponse 500:ErrorResponse", query="all chat_id id"),
    "POST /api/projects/page": Shape(
        "200:ProjectPageResponse 400,409,503:ErrorResponse", "ProjectPageRequest",
        note="read-only. Restart without after on 409 error_code project_catalog_changed"),
    "POST /api/projects": Shape("200:ProjectCreateResponse 400,401,409,500,503:ErrorResponse", "ProjectCreateRequest",
                                note="401 error_code auth_required: the git clone needs credentials (not the network gate); "
                                     "503 error_code project_folder_unsettled: no project registered; "
                                     "with init_git inspect the folder before retrying"),
    "POST /api/projects/resolve-folder": Shape(
        "200:ProjectFolderResolveResponse 400,403,503:ErrorResponse", "ProjectFolderResolveRequest",
        headers="Content-Type!", note="Read-only, direct loopback only. Managed execution requires a permitted mapped path. "
                                     "Send application/json. A miss is 200. An incomplete lookup is 503."),
    "POST /api/projects/from-task": Shape("200:ProjectFromTaskResponse 400,409,500:ErrorResponse", "ProjectFromTaskRequest",
                                          note="409 reason_code: a naming refusal that leaves the work in Main (error is its one "
                                               "sentence), stale routing, or the task belongs to another project"),
    "POST /api/projects/{project_id}/update": Shape("200:ProjectUpdateResponse 400,404,409,500:ErrorResponse",
                                                    "ProjectUpdateRequest"),
    "POST /api/projects/{project_id}/delete": Shape("200:ProjectDeleteResponse 404,500:ErrorResponse"),
    "GET /api/projects/{project_id}/folder": Shape("200:ProjectFolderResponse 404,500,503:ErrorResponse",
                                                   note="inspects one room's folder; 503 error_code project_folder_unsettled if unfinished"),
    "POST /api/projects/{project_id}/folder": Shape(
        "200:ProjectFolderResponse 400,404,409,500,503:ErrorResponse", "ProjectFolderRequest",
        note="409 reason_code stale, changed or not_offered: read the folder again; 400 invalid_folder; "
             "503 error_code project_folder_unsettled before writing; 200 folder_error after saving: read again"),
    "GET /api/fs/dirs": Shape("200:FsDirsResponse 400,403,404,500:ErrorResponse", query="path"),
    "GET /api/files/list": Shape(f"200:FileBrowserListResponse {_FILE_ERRORS}", query="path filter"),
    "GET /api/files/read": Shape(f"200:FileBrowserReadResponse {_FILE_ERRORS}", query="path"),
    "GET /api/files/content": Shape(f"200:file {_FILE_ERRORS}", query="path"),
    "GET /api/files/download": Shape(f"200,206:file {_FILE_ERRORS} 503:ErrorResponse", query="path upload",
                                     headers="Range", note="?upload=<stored id> reads a chat attachment, never a path"),
    "POST /api/files/upload": Shape(f"200:FileChangeResponse {_FILE_TARGET_ERRORS} 413:ErrorResponse", "multipart",
                                    note="form fields file, path (target directory) and optionally name, the name to give it: a browser "
                                         "writes a quote in the file part's own as %22; an existing name answers 409"),
    "POST /api/files/mkdir": Shape(f"200:FileChangeResponse {_FILE_TARGET_ERRORS}", "FileMkdirRequest"),
    "POST /api/files/write": Shape(f"200:FileChangeResponse {_FILE_TARGET_ERRORS}", "FileWriteRequest"),
    "POST /api/files/delete": Shape(f"200:FileChangeResponse {_FILE_ERRORS}", "FilePathRequest"),
    "POST /api/files/transfer": Shape(f"200:FileChangeResponse {_FILE_TARGET_ERRORS}", "FileTransferRequest"),
    "GET /api/logs/{name}": Shape("200:LogTailResponse|CompactLogTailResponse 400,404,503:ErrorResponse", query="limit task_id view",
                                  note="default/full preserves complete public rows; compact file rows carry _raw: LogRawReference"),
    "GET /api/logs/{name}/raw": Shape("200:LogRawResponse|file 400,404,409,416,503:ErrorResponse",
                                      query="ref offset limit download",
                                      note="verified stored row (a context view: plus its declared receipt fields), "
                                           "public projection reapplied; bounded UTF-8 page or download=1"),
    "GET /api/extensions": Shape("200:ExtensionsIndexResponse 500:ErrorResponse"),
    "GET /api/widgets": Shape("200:WidgetsResponse"),
    "GET /api/widget-bridge.js": Shape("200:js", note="public static frame bridge for route pages; no authority of its own"),
    "POST /api/widgets/asset-leases": Shape("200:WidgetAssetLeaseResponse 400,403,409,410,413:ErrorResponse", "WidgetAssetLeaseRequest",
                                          note="parent origin only; exact live publication; finite browser files, or scope=routes for own-skill GET/HEAD; scope=routes with token re-establishes that lease (410 once ended)"),
    "POST /api/widgets/asset-leases/{op}": Shape("200:WidgetAssetLeaseResponse|WidgetAssetRevokeResponse 400,403,404,409,413:ErrorResponse", "WidgetAssetTokenRequest",
                                               note="op=renew or revoke; parent session only; token confers no control authority"),
    "POST /api/widgets/fault": Shape("200:WidgetFaultResponse 400,413,503:ErrorResponse", "WidgetFaultRequest",
                                     note="one task-less widget_fault row in logs/events.jsonl, bounded per widget per minute"),
    "GET /api/extensions/{skill}/manifest": Shape("200:ExtensionManifestResponse 400,404:ErrorResponse"),
    "GET /api/extensions/{skill}/module/{entry:path}": Shape("200:js 400,404,409:ErrorResponse",
                                                            note="reviewed module text; host protocol: docs/WIDGET_HOST_PROTOCOL.md"),
    "GET /api/extensions/{skill}/settings_section": Shape("200:ExtensionSettingsSectionResponse 400:ErrorResponse"),
    "GET /api/extensions/{skill}/ui/{revision}/{path:path}": Shape("200:any 404:empty", note="captured live ui assets; stale revisions are unavailable"),
    "ANY /api/extensions/{skill}/{rest:path}": Shape(
        "200:any 404,405,409,413,502:ErrorResponse", "any", headers="X-Ouroboros-Extension-Generation",
        note="the skill's own route, inside its own prefix; a named publication generation that is not the route's is 409"),
    "POST /api/skills/{skill}/toggle": Shape(f"200:SkillToggleResponse {_SKILL_REFUSAL}", "SkillToggleRequest",
                                             note=f"broadcasts extension_lifecycle when an extension changed; {_IN_LANE}"),
    "POST /api/skills/{skill}/delete": Shape("200:SkillDeleteResponse 400,403,404,409,500:SkillActionRefusal",
                                             "SkillDeleteRequest", note=_IN_LANE),
    "GET /api/skills/daemons": Shape("200:SkillDaemonsResponse 500:ErrorResponse"),
    "GET /api/skills/lifecycle-queue": Shape("200:SkillLifecycleQueueResponse"),
    "POST /api/skills/{skill}/review": Shape(
        "200,409:SkillReviewResponse 400:ErrorResponse", "SkillReviewRequest",
        note=f"a duplicate joins the running review; another revision returns 409; {_IN_LANE}"),
    "GET /api/skills/{skill}/review-history/{job_id}": Shape("200:SkillReviewHistoryDetailResponse 400,404,503:ErrorResponse"),
    "POST /api/skills/{skill}/grants": Shape(f"200:SkillGrantResponse {_SKILL_REFUSAL}", "SkillGrantRequest", note=_IN_LANE),
    "GET /api/skills/{skill}/mcp-connect": Shape("200,400,403,404,409:SkillMcpConnectPreviewResponse",
                                                 note="passive: writes nothing"),
    "POST /api/skills/{skill}/mcp-connect": Shape(
        "200:SkillMcpConnectResponse|SkillMcpConnectPending 400,403,404,409,503:SkillMcpConnectResponse",
        "SkillMcpConnectRequest", headers="Prefer", note=_IN_LANE),
    "POST /api/skills/{skill}/reconcile": Shape("200:SkillReconcileResponse 400:ErrorResponse"),
    "GET /api/marketplace/clawhub/search": Shape(
        f"200:MarketplaceSearchResponse {_CLAWHUB_ERRORS}",
        query="q query sort limit include_plugins official only_official cursor"),
    "GET /api/marketplace/clawhub/installed": Shape("200:MarketplaceInstalledResponse"),
    "GET /api/marketplace/ouroboroshub/installed": Shape("200:MarketplaceInstalledResponse"),
    "GET /api/marketplace/clawhub/info/{slug:path}": Shape(f"200:MarketplaceSkillSummary {_CLAWHUB_ERRORS}"),
    "GET /api/marketplace/clawhub/preview/{slug:path}": Shape(f"200:ClawHubPreviewResponse {_CLAWHUB_ERRORS}",
                                                             query="version"),
    "POST /api/marketplace/clawhub/install": Shape(_INSTALL, "MarketplaceInstallRequest", note=_IN_LANE),
    "POST /api/marketplace/clawhub/update/{name}": Shape(_INSTALL, "MarketplaceUpdateRequest", note=_IN_LANE),
    "POST /api/marketplace/clawhub/uninstall/{name}": Shape("200,400:MarketplaceUninstallResponse", note=_IN_LANE),
    "POST /api/skills/{skill}/publication/clear": Shape(
        "200:HubPublicationClearResponse 400,409:ErrorResponse", "HubPublicationClearRequest",
        note="forgets the local receipt only; the pull request and the payload stay"),
    "GET /api/skill-sources": Shape("200:SkillSourcesResponse 500:ErrorResponse"),
    "POST /api/skill-sources": Shape(
        f"200:SkillSourceChangeResponse 400:ErrorResponse|SkillSourceChangeResponse {_SOURCES_WRITE}",
        "SkillSourceAddRequest", note="reads the address once before saving; a saved repository starts a background fetch"),
    "POST /api/skill-sources/probe": Shape("200:SkillSourceProbeResponse 400:ErrorResponse", "SkillSourceProbeRequest",
                                           note="read-only; the address is fetched into a scratch folder that is removed"),
    "POST /api/skill-sources/my-skills": Shape("200,400,403,502:MySkillsResponse", "MySkillsRequest"),
    "POST /api/skill-sources/{source_id}": Shape(
        f"200:SkillSourceChangeResponse 400:ErrorResponse|SkillSourceChangeResponse {_SOURCES_WRITE}",
        "SkillSourceChangeRequest", note="a trust change never rewrites an existing install"),
    "POST /api/skill-sources/{source_id}/remove": Shape(
        f"200,400:SkillSourceChangeResponse {_SOURCES_WRITE}", note="installed skills keep working"),
    "POST /api/skill-sources/{source_id}/refresh": Shape("200:SkillSourceChangeResponse 404:ErrorResponse",
                                                         note="starts a background fetch and answers at once"),
    "GET /api/skill-catalog": Shape("200:SkillCatalogResponse 500:ErrorResponse", query="refresh",
                                    note="local cache only; a stale cache or refresh=1 starts a background fetch"),
    "GET /api/skill-catalog/search": Shape("200:SkillCatalogSearchResponse 500:ErrorResponse", query="q source sort cursor",
                                           note="registry (ClawHub) answers need the network; a failure is registry_error"),
    "GET /api/skill-catalog/item/{source_id}/{name:path}": Shape(
        "200:SkillCatalogItemDetailResponse 404,409,500:ErrorResponse",
        note="a pointer entry's files are fetched at its exact commit"),
    "POST /api/skill-catalog/install": Shape(
        f"200:SkillCatalogInstallResponse 400:ErrorResponse|SkillCatalogInstallResponse {_INSTALL_REFUSAL}",
        "SkillCatalogInstallRequest", note=f"answers the started job at once; {_IN_LANE}"),
    "POST /api/skills/{skill}/update": Shape(
        "200:SkillUpdateResponse 400:ErrorResponse|SkillUpdateResponse 404,409,429,502:SkillUpdateResponse",
        "SkillUpdateRequest",
        note=f"replace answers the started job; keep and merge answer when done; {_IN_LANE}"),
    "POST /api/skills/{skill}/uninstall": Shape("200:SkillUninstallResponse 404,409:SkillUninstallResponse",
                                                "SkillRevisionRequest", note=_IN_LANE),
    "GET /api/onboarding/starter-skills": Shape("200:StarterSkillsResponse 500:ErrorResponse",
                                                note="local data; may start a background fetch of the hub"),
    "GET /api/schedules": Shape("200:ScheduledTasksResponse 503:ErrorResponse"),
    "POST /api/schedules": Shape("200:ScheduleUpsertResponse 400:ErrorResponse 409:ScheduleUpsertConflict", "ScheduleUpsertRequest"),
    "POST /api/schedules/{schedule_id}/action": Shape("200:ScheduleActionResponse 400:ErrorResponse",
                                                      "ScheduleActionRequest"),
    "DELETE /api/schedules/{schedule_id}": Shape("200:ScheduleActionResponse 400:ErrorResponse"),
    "POST /api/command": Shape(
        "200:CommandResponse|AgentNoteResponse 400,404,409:CommandRefusal 503:ErrorResponse|CommandRefusal",
        "CommandRequest|AgentNoteRequest",
        note="queued, not done, except /panic: never queued, 200 persisted: true once latched and saved for the next start (a bare 200 from an older core confirms no save), 503 panic_unconfirmed while it stops with its save unconfirmed: durability unknown, it may still be saved (never resend); /panic and /restart may end the connection before or after the answer; an agent note is saved, then queued, and never a command"),
    "GET /api/reset": Shape("200:ResetResponse"),
    "POST /api/reset": Shape("400,409:ErrorResponse", "ResetRequest",
                             note="legacy path: refused; the versioned request is POST /api/reset/v1"),
    "POST /api/reset/v1": Shape("200:ResetResponse 400,409:ErrorResponse", "ResetRequest",
                                note="confirm reset_all_data:v1 through the live restart coordinator; read GET /api/reset for the outcome; never resend"),
    "GET /api/git/log": Shape("200:GitLogResponse 500:ErrorResponse"),
    "POST /api/git/rollback": Shape("200:GitRollbackResponse 400,403:ErrorResponse 409,500:UpdateApplyErrorResponse",
                                    "GitRollbackRequest", note="interrupts running work and restarts the core; no check, not safe to repeat"),
    "POST /api/git/promote": Shape("200:GitPromoteResponse 400,403,409:ErrorResponse"),
    "GET /api/update/status": Shape("200:UpdateStatusResponse 500:ErrorResponse",
                                    note="no network; running_sha is the executing core"),
    "POST /api/update/check": Shape("200:UpdateStatusResponse 500:ErrorResponse",
                                    note="reads no body; fetches and records range facts, never prose; broadcasts update_progress_changed"),
    "POST /api/update/preflight": Shape("200:UpdatePreflightResponse 500:ErrorResponse", "UpdatePreflightRequest"),
    "POST /api/update/description": Shape(
        "200:UpdateDescriptionResponse|UpdateDescriptionLatestResponse 400,409,503:UpdateDescriptionErrorResponse "
        "500:ErrorResponse", "UpdateDescriptionRequest",
        note="admits at most one ordinary Main task that writes the description; write/rewrite answer 409 while a "
             "requested one runs, latest checks first and answers for the range found, offer answers for the update "
             "shown without a fetch (409 offer_changed, 503 offer_unavailable); never repeats on its own"),
    "POST /api/update/apply": Shape(
        "200:UpdateApplySuccessResponse 400,403:ErrorResponse 409,500:UpdateApplyErrorResponse", "UpdateApplyRequest",
        note="200: inspect status (manual, assisted_started, restart_required, or ok with restarting); adoption requires the landed transaction/merge identity and running_sha after startup"),
    "GET /api/cost-breakdown": Shape("200:CostBreakdownResponse|CostProjectDaysResponse|CostMonthResponse|CostDayResponse 503:CostBreakdownUnavailableResponse",
                                     query="period project_days days view month day",
                                     note="503: the ledger is unavailable (accounting.available false); spend is unknown, not zero; "
                                          "?period=24h|7d|30d adds a rolling view; project_days=main|unassigned|project:<id> "
                                          "adds a calendar view (days=7|30, default 7), or a selector-bound refusal even on 503; "
                                          "view=project_days answers CostProjectDaysResponse, that view alone, its refusal too; "
                                          "view=month (month=YYYY-MM, default this one) and view=day (day=YYYY-MM-DD) answer "
                                          "CostMonthResponse and CostDayResponse the same way, days cut in the monthly limit's zone; "
                                          "route_preferences lists Ouroboros's saved per-route provider preferences even when spend is zero"),
    "GET /api/route-observation": Shape("200:RouteObservationResponse 400,500:ErrorResponse",
                                        query="route subagent_id role period refresh_catalog",
                                        note="bounded read-only observation of active serving controls, OpenRouter endpoint claims, "
                                             "usage ledger facts and conditional cold/warm arithmetic; refresh_catalog=true refreshes "
                                             "OpenRouter endpoints only on OpenRouter routes"),
    "DELETE /api/route-preferences": Shape("200:RoutePreferencesClearResponse 400,409,500:ErrorResponse",
                                           query="route",
                                           note="clears Ouroboros's saved standing provider preference for one route (?route=) or all routes "
                                                "without changing owner Settings; 409 when OUROBOROS_SETTINGS_SHA256 pins the run"),
    "GET /api/storage": Shape("200:StorageResponse", query="count",
                              note="passive; ?count=<finished_at> omits a count the client already holds"),
    "POST /api/storage/measure": Shape("202:StorageResponse", note="starts one count in a child, or joins the running one"),
    "POST /api/storage/measure/cancel": Shape("202:StorageResponse", note="kills the running count; the saved count stays"),
    "POST /api/storage/free/preview": Shape("202:StorageResponse",
                                            note="a pure preview of what the retirers would remove now, ready without sizes; a second preview joins"),
    "POST /api/storage/free/measure": Shape("202:StorageResponse", "StorageFreeMeasureRequest",
                                            note="counts the ready plan's sizes, nothing else; a complete count is its next revision"),
    "POST /api/storage/free": Shape("202:StorageResponse", "StorageFreeRequest",
                                    note="frees exactly the previewed items, the named groups, or the manual discards with accept_loss at free.version; started/reason say whether it ran"),
    "POST /api/storage/free/cancel": Shape("202:StorageResponse", "StorageFreeCancelRequest", note="requests Stop of free.operation; free.stop reports intent and outcome; what was freed stays freed"),
    "GET /api/storage/free/items": Shape("200:StorageFreeItemsResponse 400,409:ErrorResponse", query="plan view cursor limit version",
                                         note="one page of the held plan; version moved: 409 view_changed, restart from cursor 0"),
    "GET /api/services/kept": Shape("200:KeptServicesResponse",
                                    note="what tasks left running, read now from process custody; complete false: the list may miss one"),
    "POST /api/services/kept/{launch_id}/stop": Shape(
        "200:KeptServiceStopResponse 400:KeptServiceStopResponse|ErrorResponse", "KeptServiceStopRequest",
        note="stops that one launch; outcome is a fresh read after the stop (stopped, not_confirmed, unknown, not_found); 400 refused: no reason or not a launch id"),
    "GET /api/evolution-data": Shape("200:EvolutionDataResponse", query="force",
                                     note="answers from the saved copy at once; new tags or force start one background re-measurement"),
    "POST /api/openai-compatible/models": Shape("200:OpenAICompatibleModelsResponse 400,502:ErrorResponse",
                                                "OpenAICompatibleModelsRequest", note="reads the connection's model catalog once; saves nothing"),
    "GET /api/local-model/status": Shape("200:LocalModelStatusResponse"),
    "POST /api/local-model/start": Shape(
        "200:LocalModelStartResponse 400,403,409:ErrorResponse 412:LocalModelRuntimeMissingResponse", "LocalModelStartRequest",
        note="not idempotent; the request stays open while the model downloads; then poll status; "
             "403 managed_by_deployment: the server a deployment checker answers from"),
    "POST /api/local-model/stop": Shape("200:StatusResponse 500:ErrorResponse",
                                        note="status stopped; also aborts a runtime install; 500: the server or its "
                                             "installer outlived its kill or its end is unconfirmed, Stop again"),
    "POST /api/local-model/test": Shape("200:LocalModelTestResponse 400:ErrorResponse",
                                        note="two real completions; a failed probe is 200"),
    "POST /api/local-model/install-runtime": Shape(
        "200:StatusResponse 400,403,409:ErrorResponse", "LocalModelInstallRequest|empty",
        note="installing or already_installing; optional start_after_install starts once after verified success"),
    "GET /api/mcp/status": Shape("200:McpStatusResponse 503:ErrorResponse"),
    "POST /api/mcp/refresh": Shape("200,409:McpRefreshResponse 400,503:ErrorResponse", "McpRefreshRequest", note="safe to repeat"),
    "POST /api/mcp/sign-in": Shape("200,409:McpSignInResponse 400,404,503:ErrorResponse", "McpSignInRequest",
                                   note="begin returns the provider page; a refusal is 200 with ok false (not_sent: retry once fixed); "
                                        "409: stale settings or sign-in; 503: saved settings unreadable"),
    "GET /auth/mcp-client.json": Shape("200:json 404:text",
                                       note="public OAuth client ID metadata document {client_id (this address), client_name, "
                                            "redirect_uris, grant_types, response_types, token_endpoint_auth_method none, "
                                            "token_endpoint_auth_methods_supported [none], application_type web}; 404 while "
                                            "OUROBOROS_MCP_PUBLIC_BASE names no usable origin"),
    "POST /api/sign-in": Shape("200:SignInResponse 400,404:ErrorResponse", "SignInRequest",
                               note="a skill's service sign-in; begin answers the provider page; a refused step "
                                    "is 200 with ok false"),
    "GET /api/sign-in/status": Shape("200:SignInStatusResponse 503:SignInStatusProblem",
                                     note="503: a saved sign-in, client or account list cannot be read (reason "
                                          "sign_in_storage_unavailable); the answer is never an empty list"),
    "POST /api/mcp/test": Shape("200,409:McpTestResponse 400,404,503:ErrorResponse", "McpTestRequest",
                                note="probes once without saving settings or publishing tools; a saved server can "
                                     "record a sign-in challenge. A failed test is 200 with ok false"),
    "POST /api/mcp/import/preview": Shape("200,400:MCPImportPreviewResponse", "MCPImportPreviewRequest",
                                         note="translates pasted client JSON into draft rows; saves nothing"),
    "GET /api/review-pool": Shape("200:ReviewPoolResponse"),
    "GET /api/claudexor/status": Shape(
        "200:ClaudexorStatusResponse|ClaudexorQuotaResponse", query="view include",
        note=f"passive read, never starts the engine; view=quota answers ClaudexorQuotaResponse; {_ENGINE}"),
    "GET /api/engine-connections": Shape(
        "200:EngineConnectionsResponse", query="runs", note="saved remote engines, this installation's last observation "
        "of each and the stops Emergency Stop still owes there, plus a removed connection still owed one (removed); "
        "runs (comma-separated run ids, at most 64) adds each one's recorded place and its own session, read by id; "
        "no host is contacted and no token is returned"),
    "POST /api/engine-connections/{name}/check": Shape(
        "200:EngineConnectionCheckResponse 404:ErrorResponse", note="attach-only: reuses the live tunnel, else reads "
        "the running engine's descriptor over SSH; never starts an engine; a refusal is 200 with ok false and its "
        "typed code; it reads the SAVED row"),
    "POST /api/engine-connections/{name}/disconnect": Shape(
        "200:EngineConnectionDisconnectResponse 404:ErrorResponse", note="requests closure of the local tunnel only; "
        "no stop request is sent to the engine or its runs; a removed row's name works too, one outside the connection-name grammar is 404"),
    "GET /api/engine-connections/{name}/catalog": Shape(
        "200:EngineConnectionCatalogResponse", note="sources, models, harnesses and that engine's own accounts through "
        "an already open tunnel; offline is a state, not empty"),
    "POST /api/engine-connections/{name}/test-session": Shape(
        "200:EngineTestSessionResponse 400,404:ErrorResponse", "EngineTestSessionRequest", note="Add engine's test: one tiny read-only session "
        "there through the ordinary remote start, with the owner's trust bound to the checked store; its answer or why not"),
    "POST /api/engine-connections/{name}/preflight": Shape(
        "200:EnginePreflightResponse", note="Claudexor's own read of an install there (claudexor remote preflight): "
        "empty, installed or blocked; nothing is installed"),
    "POST /api/engine-connections/{name}/install": Shape(
        "200:EngineInstallResponse 400:ErrorResponse", "EngineInstallRequest",
        note="Install Claudexor on an empty server after the owner's "
        "explicit press for the preflight shown (claudexor remote install --digest), then the engine checked again "
        "attach-only; installed is not running, signed in or trusted"),
    "POST /api/engine-connections/{name}/silent-period": Shape(
        "200:EngineSilentPeriodResponse 400,403,404,409,503:SettingsWriteRefusal", "EngineSilentPeriodRequest",
        headers="X-Ouroboros-Surface X-Ouroboros-Actor X-Ouroboros-Task-Id",
        note="save the new-session silence period for the currently trusted engine subject with shown Settings tokens"),
    "GET /api/engine-connections/ssh-hosts": Shape(
        "200:SshHostsResponse", note="concrete Host aliases of ~/.ssh/config for Add computer; nothing is contacted"),
    "POST /api/remote-sessions/{invocation}/permission": Shape(
        "200:RemotePermissionResponse 400,409:ErrorResponse", "RemotePermissionRequest",
        note="the owner's If MacBook Pro goes silent for one "
        "running remote session, set at once on its engine; an owed stop or Panic refuses (409)"),
    "POST /api/remote-sessions/{invocation}/release-copy": Shape(
        "200:RemoteCopyReleaseResponse 409:ErrorResponse", note="lets go the files its record names now, so its host "
        "copy may be removed once nothing else holds it; a record it cannot read or change is refused, nothing let go"),
    "GET /api/update/remote-impact": Shape(
        "200:RemoteImpactResponse", query="target engine", note="what a code change to target does to connected "
        "computers (the same report the door says in Main), read before Restore, Replace or Update Apply is confirmed; "
        "records: the saved calls that version cannot read; engine=1 (Restore) adds this computer's own engine (engine): "
        "passive, one attach-only handshake, never a start"),
    "GET /api/claudexor/maintenance/harnesses": Shape(
        "200:ClaudexorMaintenanceInventory 400,503:ClaudexorMaintenanceProblem", query="harness fresh checkLatest",
        note=f"passive; an engine refusal keeps the engine's status; {_ENGINE}"),
    "POST /api/claudexor/maintenance/operations": Shape(
        f"202:ClaudexorMaintenanceOperation {_MAINTENANCE}", "ClaudexorMaintenanceRequest", headers="Idempotency-Key!",
        note="vendor latest/exact-version operation; can start the engine; the same key and body join one "
             "operation; retain both after acceptance unknown; a pre-submit refusal covers this attempt only"),
    "GET /api/claudexor/maintenance/operations/{operation_id}": Shape(
        f"200:ClaudexorMaintenanceOperation {_MAINTENANCE}", note="passive; poll while queued or running"),
    "POST /api/claudexor/maintenance/operations/{operation_id}/cancel": Shape(
        f"200:ClaudexorMaintenanceOperation {_MAINTENANCE}",
        note="passive; an acknowledgement is not termination: poll until termination is confirmed"),
    "POST /api/claudexor/quota/refresh": Shape(
        "200:ClaudexorAccountResources 400:ErrorResponse 503:ClaudexorProblem|ErrorResponse", "ClaudexorQuotaRefreshRequest",
        note=f"passive; an engine refusal keeps its status with code; Retry-After passes through; {_ENGINE}"),
    "POST /api/claudexor/account-resets": Shape(
        "200:ClaudexorAccountResetReceipt 400:ErrorResponse 409:ClaudexorProblem 503:ClaudexorProblem|ErrorResponse",
        "ClaudexorAccountResetRequest", headers="Idempotency-Key!",
        note="the same key and body replay one receipt; after a lost answer resend both or read the receipt"),
    "GET /api/owner/claudexor/account-credits": Shape(
        "200:ClaudexorAccountCredits 400,401,403,404,409,501,503:ClaudexorProblem|ErrorResponse", query="model",
        note="passive and not cached; 501 means unsupported; eligibility does not grant a send"),
    "PATCH /api/owner/claudexor/account-credits": Shape(
        "200:ClaudexorAccountCredits 400,401,403,404,409,501,503:ClaudexorProblem|ErrorResponse",
        "ClaudexorAccountCreditsPatchRequest",
        note="owner write; reread GET after 409 or an unconfirmed result; never retry blindly"),
    "GET /api/claudexor/account-resets/{operation_id}": Shape(
        "200:ClaudexorAccountResetReceipt 404:ClaudexorProblem 503:ClaudexorProblem|ErrorResponse",
        note="poll while state is running"),
    "POST /api/claudexor/wake": Shape("200:ClaudexorStatusResponse 503:ErrorResponse",
                                      note="starts the engine when needed, then reads status"),
    "GET /api/claudexor/restart": Shape(
        "200:ClaudexorRestartPreview",
        note="passive, starts nothing: the live runs a restart ends, attributed by this installation's own "
             "run records; runs.status unknown or unattributed is a gap, never zero"),
    "POST /api/claudexor/restart": Shape(
        "200:ClaudexorRestartResponse 400:ErrorResponse 409,503:ClaudexorRestartProblem", "ClaudexorRestartRequest",
        note="not idempotent: stops the engine and every run on it, other programs' included, then starts it; "
             "409 restart_preview_stale carries the fresh preview and stopped nothing; 200 restart.serving false "
             "is a stopped engine that did not start"),
    "POST /api/claudexor/login": Shape(
        "200:ClaudexorLoginJobResponse 400,409:ErrorResponse|ClaudexorLoginJobProblem "
        "503:ClaudexorLoginJobProblem|ErrorResponse 4xx,5xx:ClaudexorLoginJobProblem|ErrorResponse",
        "ClaudexorLoginRequest", note="not idempotent: every call may start a job; can start the engine; "
             "Connect maintenance refusals preserve engine status, code, context, retryability and required_actions"),
    "GET /api/claudexor/login/{job_id}": Shape(_LOGIN_JOB, note="a snapshot {job, cursor, sequence, deviceCode?}; poll it"),
    "DELETE /api/claudexor/login/{job_id}": Shape(_LOGIN_JOB, note="cancel; a repeat is harmless"),
    "POST /api/claudexor/login/{job_id}/input": Shape(
        "200:ClaudexorLoginJobResponse 400:ErrorResponse 404,409:ClaudexorLoginJobProblem 503:ErrorResponse",
        "ClaudexorLoginInputRequest"),
    "POST /api/claudexor/login/{job_id}/reconcile": Shape(
        "200:ClaudexorLoginJobResponse 404,409,410:ClaudexorLoginJobProblem 503:ErrorResponse"),
    "DELETE /api/claudexor/credential-profiles/{harness}/{profile_id}": Shape(
        "200:ClaudexorCredentialProfileDeleteResponse 400,503:ErrorResponse", note="every engine refusal answers 503"),
    "PATCH /api/claudexor/credential-profiles/{harness}/{profile_id}": Shape(
        "200:ClaudexorProfileEnabledResponse 400,503:ErrorResponse", "OwnerEnabledRequest",
        note="safe to repeat; every engine refusal answers 503"),
}

# NetworkAuthGate owns these routes. Login/logout exist only for password-gated
# non-loopback peers; scoped widget reads exist under every access mode.
AUTH_ENDPOINTS: dict[str, Shape] = {
    "GET /api/widget-assets/{token}/{path:path}": Shape("200:any 400,404,405:ErrorResponse",
        note="GET/HEAD only; declared captured bytes; opaque-origin CORS; scoped bearer read, never API authentication"),
    "GET /api/widget-resources/{token}/{path:path}": Shape("200:any 400,403,404,405:ErrorResponse",
        note="GET/HEAD only; the leased mount's own skill route without the owner's cookies; own-prefix redirects stay under the lease, others 403"),
    "GET /auth/login": Shape("200:html", query="next builtin", note="selected login or builtin form; builtin=1 forces builtin; next is a same-origin path"),
    "POST /auth/login": Shape(
        "200:AuthLoginResponse 303:empty 401:ErrorResponse|html", "AuthLoginRequest|form",
        note="JSON answers 200 with the session cookie; a form answers 303 to next"),
    "GET /auth/logout": Shape("303:empty", query="next"),
    "POST /auth/logout": Shape("303:empty", "json|form"),
}

# What a same-origin proxy routes to the core (segment prefixes), and the replaceable main
# interface the core serves only for a builtin or directory OUROBOROS_UI_DIR selection.
CORE_PATHS: tuple[str, ...] = ("/api", "/auth", "/onboarding", "/ws")
INTERFACE_PATHS: tuple[str, ...] = ("/", "/static")

# (inbound, outbound) contract TypedDict per ``contracts.WS_MESSAGE_TYPES`` member; "" = that direction
# does not exist. Extension types are namespaced per skill instead (``EXTENSION_WS_NAMESPACE``).
WS_SHAPES: dict[str, tuple[str, str]] = {
    "chat": ("ChatInbound", "ChatOutbound"),
    "command": ("CommandInbound", ""),
    "conversation_finished": ("", "ConversationFinishedOutbound"),
    "connection_profile": ("", "ConnectionProfileOutbound"),
    "panic_accepted": ("", "PanicAcceptedOutbound"),  # always persisted: true; a bare frame (older core) confirms no save
    "photo": ("", "PhotoOutbound"),
    "video": ("", "VideoOutbound"),
    "document": ("", "DocumentOutbound"),
    "links": ("", "LinksOutbound"),
    "quiz": ("", "QuizOutbound"),
    "quiz_state": ("", "QuizStateOutbound"),
    "card": ("", "CardOutbound"),
    "card_state": ("", "CardStateOutbound"),
    "typing": ("", "TypingOutbound"),
    "log": ("", "LogOutbound"),
    "heartbeat": ("", "HeartbeatOutbound"),
    "extension_lifecycle": ("", "ExtensionLifecycleOutbound"),
    "extension_health_changed": ("", "ExtensionHealthChangedOutbound"),
    "message_annotation": ("", "MessageAnnotationOutbound"),
    "chat_row_saved": ("", "ChatRowSavedOutbound"),  # a held row's saved address; never a second message frame
    "projects_changed": ("", "ProjectsChangedOutbound"),
    "ui_preferences_changed": ("", "UiPreferencesChangedOutbound"),
    "task_named": ("", "TaskNamedOutbound"),
    "update_status_ready": ("", "UpdateStatusReadyOutbound"),
    "update_progress_changed": ("", "UpdateProgressChangedOutbound"),
    "ui_language_changed": ("", "UiLanguageChangedOutbound"),
    "ui_i18n_updated": ("", "UiI18nUpdatedOutbound"),
}
EXTENSION_WS_NAMESPACE = (
    "ext_<n>_<token>_<message>: one prefix per skill (WidgetTab.ws_prefix); an inbound frame's handler "
    "result returns as <type>.reply {data}, a refused or failed one as a log frame; skills broadcast "
    "only inside their own prefix")

# Routes served by the dedicated POSIX letters door (``ouroboros/peer_door.py``, ``door.sock``),
# apart from the main-port ``HTTP_ENDPOINTS`` table.
PEER_DOOR_ENDPOINTS: tuple[str, ...] = (
    "POST /api/peer-links/introduce",
    "POST /api/letters",
    "POST /api/letters/channel",
    "GET /api/letters/{letter_id}",
    "GET /api/letters/{letter_id}/state",
    "GET /api/letters/{letter_id}/result",
    "POST /api/letters/{letter_id}/cancel",
)
PEER_DOOR_SHAPES: dict[str, Shape] = {
    "POST /api/letters/channel": Shape(
        "200:PeerChannelAnnouncement|PeerChannelCheckResponse 400,401,403,409,503:json",
        "PeerChannelAnnounceRequest|PeerChannelCheckRequest",
        headers="X-Ouroboros-Link! X-Ouroboros-Install! X-Ouroboros-Protocol! X-Ouroboros-Channel-Return",
        note="letters door only: {session} resumes delivery; {check} observes the session, optionally checking the return leg"),
}
