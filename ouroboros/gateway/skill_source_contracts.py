"""Gateway envelopes of the skill sources, catalog and install lifecycle (``gateway/skill_sources.py``)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

try:  # Python 3.11+
    from typing import NotRequired, Required, TypedDict  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - CI supports Python 3.10.
    from typing_extensions import NotRequired, Required, TypedDict  # type: ignore[assignment]


class SkillSourceRow(TypedDict, total=False):
    """One source with its read state. ``kind``: builtin | hub | git | local | registry; ``trust``:
    trusted (installs without review) | review (reviews each skill); ``part`` names the half of a hub
    one row shows (official | community). A repository row reads ``ref`` (a branch or tag) or a pinned
    ``commit`` (neither: the default branch) from its folder ``path``; a local row's ``path`` is the folder.
    ``state``: ready | reading | error | search; ``problems`` names what its last read could not offer
    and why. ``managed``: a build's settings supplied the row (shown as set by the organization; it
    stays editable)."""

    id: Required[str]
    name: Required[str]
    kind: Required[str]
    trust: Required[str]
    confirmed: Required[bool]  # false: the first-start confirmation of a preselected trust is pending
    url: str
    ref: str
    commit: str
    path: str
    part: str
    state: str
    last_read_at: str
    error: str
    problems: List[str]
    refreshing: bool
    managed: bool


class SkillSourceUnusable(TypedDict):
    """A saved source this version cannot use, and why. It is used for nothing and can be removed by its ``id``, which
    names exactly what is saved: once that changed, the removal answers 400. ``saved_id`` is the id it states, ``""`` for
    none. A saved value that is no list is one such row; removing it clears whatever such value is saved then and brings
    the default sources back."""

    id: str
    saved_id: str
    name: str
    kind: str
    error: str


class SkillSourceSuggestion(TypedDict, total=False):
    """A repository the build suggests (``OUROBOROS_SKILL_SOURCE_SUGGESTIONS``): Add source can check it;
    nothing is connected and no trust is chosen until the owner adds it. ``connected``: a row reads it."""

    name: Required[str]
    url: Required[str]
    ref: str
    commit: str
    path: str
    about: str
    connected: Required[bool]


class SkillSourcesResponse(TypedDict):
    """``GET /api/skill-sources``. ``materialized`` is false while the list is derived from the older
    settings; ``problem`` is a sentence when part of a saved list is not in use, and ``unusable`` that part (nothing
    stands in for it);
    ``suggestions`` is empty unless the build offers some."""

    sources: List[SkillSourceRow]
    materialized: bool
    problem: str
    unusable: NotRequired[List[SkillSourceUnusable]]
    suggestions: List[SkillSourceSuggestion]


class SkillSourceProbeRequest(TypedDict, total=False):
    """``POST /api/skill-sources/probe``: a repository address, with an optional ``revision`` (branch,
    tag or full commit id; absent: the default branch) and ``subfolder``, or a folder on this computer."""

    url: str
    revision: str
    subfolder: str
    path: str


class SkillSourceProbeResponse(TypedDict, total=False):
    """What the address holds: ``kind`` hub (a ``hub.json`` folder), git (plain skill folders) or local (a
    folder); ``found`` names its skills, ``problems`` what it could not offer; ``commit`` is the exact
    commit a repository was read at; ``owner`` is the hub's maintainer, else the account the address
    names (absent for a folder). ``error`` explains an unreadable address; ``warning: not_encrypted``
    discloses an accepted plain-HTTP address."""

    kind: str
    suggested_name: str
    owner: str
    found: List[str]
    problems: List[str]
    commit: str
    warning: str  # not_encrypted
    error: str


class SkillSourceAddRequest(TypedDict, total=False):
    """``POST /api/skill-sources``: an address (``url``, optional ``revision`` and ``subfolder``) or a
    folder (``path``), a name and a trust."""

    url: str
    revision: str
    subfolder: str
    path: str
    name: Required[str]
    trust: Required[str]


class SkillSourceChangeRequest(TypedDict, total=False):
    """``POST /api/skill-sources/{source_id}``: rename, change trust (existing installs keep their
    basis) or confirm a preselected trust."""

    name: str
    trust: str
    confirmed: bool


class SkillSourceChangeResponse(TypedDict, total=False):
    """A saved source change: the whole list as it is now, plus the touched row."""

    ok: Required[bool]
    sources: List[SkillSourceRow]
    source: SkillSourceRow
    error: str
    code: str


class MySkillsRequest(TypedDict):
    """``POST /api/skill-sources/my-skills``: an empty object, an explicit owner action."""


class MySkillsResponse(TypedDict, total=False):
    """Created or connected the owner's repository. Failures use code no_token, cannot_create or failed."""

    ok: Required[bool]
    created: bool
    repository: str
    private: bool
    source: SkillSourceRow
    code: str
    error: str


class SkillCatalogItem(TypedDict, total=False):
    """One skill a source offers. ``id`` is ``<source_id>/<name>`` (a registry's, whose names several authors share:
    ``<source_id>/<author>/<name>``); ``digest`` names the exact release;
    ``signals`` null means no data (never zero); ``installed`` null means not installed, else
    ``{state: installed, version, digest, modified, update_available}`` or ``{state: name_taken,
    source_id, source_name}``; ``author_unknown`` marks a registry copy installed before authors were recorded, which
    may be any author's skill of that name. ``updated_at`` is when the release last changed in its source (a git
    source's newest commit touching it, a registry's update time); absent when unknown. ``type``,
    ``needs_keys`` and ``permissions`` are the release manifest's: absent for a pointer entry, whose manifest
    lies in its author's repository and is read only by the detail or the install.
    Official/recommended require exact endorsement through an Official hub row or the bundled source.
    ``source_key`` (null when the origin cannot be named exactly) is the opaque equality key of the source
    view producing this item: stable across a refresh, shared by the two hub parts of one repository,
    never carrying the URL, path or slug; the host and UI match an installed copy by it without pretending a
    catalog entry exists, and a mismatched or absent key authorizes no action."""

    id: Required[str]
    source_id: Required[str]
    source_name: Required[str]
    trust: str
    name: Required[str]
    title: str  # the catalog's human name, a registry hit's display name ("" or absent when none: show ``name``)
    widget_title: str  # the title its manifest's widget declares (ui_tab.title), a search name only; "" none or unread
    # Search names only, absent for none: the other full names its manifest gives it (its own title or a place label
    # where the catalog's title replaced it, further place labels); a pointer's from an installed unmodified copy of
    # exactly this release; the headers its installed copy's widgets are published under while this process holds
    # that copy's own folder's publication of exactly this release.
    search_names: List[str]
    description: str
    when_to_use: str  # task-intent guidance from SKILL.md / hub entry ("" or absent when none)
    pitch: str  # the catalog's one line for people ("" when it has none)
    needs: Optional[str]  # the prerequisite in words ("Needs a Telegram bot token"); "" none, null the catalog says nothing
    mark: str  # ``needs`` in a few words ("bot token"); "" when the catalog gives none
    category: List[str]
    version: str
    digest: str
    official: bool
    recommended: bool
    owner: str
    updated_at: str
    repo_url: str
    author_repo: str
    signals: Optional[Dict[str, Any]]  # {votes, comments, discussion_url, author_repo_stars}
    withdrawn: Optional[Dict[str, Any]]  # {reason, at}
    type: str
    needs_keys: List[str]
    permissions: List[str]
    install_specs: Any
    installed: Optional[Dict[str, Any]]
    source_key: Optional[str]  # opaque equality key of this item's source view (see SkillCatalogItem); present, null when unknown
    connects: List[str]  # the services a connector connects ("Slack"), [] for none
    icon: Dict[str, str]  # icon_spec: {kind: host, name} or {kind: svg, svg}; {} for the fallback
    registry_slug: str  # registry hits only: ``<author>/<name>``
    registry_stats: Dict[str, Any]  # registry hits only


class SkillCatalogResponse(TypedDict, total=False):
    """``GET /api/skill-catalog``: every connected source's skills from the local cache (a stale or
    ``refresh=1`` read starts a background refresh), the category list and each source's read state.
    ``starter`` is the first-start installer's marker (``state`` upgrade: show the recommended shelf)."""

    items: Required[List[SkillCatalogItem]]
    categories: Required[List[Dict[str, str]]]  # [{id, label}]
    sources: Required[List[SkillSourceRow]]
    starter: Dict[str, Any]


class SkillCatalogSearchResponse(TypedDict, total=False):
    """``GET /api/skill-catalog/search``: items whose id is ``q`` or with every word of it in their names,
    services (``connects``/``needs_keys``), ``when_to_use``, ``pitch``, category, owner or description (space,
    ``_`` and ``-`` alike; compound identity spellings both ways), merged with registry (ClawHub) hits by match
    tier; a registry that could not answer sets ``registry_error`` and keeps the local matches. A registry named
    by ``source`` with no ``q`` answers one page of its own order, ``next_cursor`` naming the next page while there
    is one."""

    items: Required[List[SkillCatalogItem]]
    registry_error: str
    next_cursor: str


class SkillCatalogItemDetailResponse(TypedDict, total=False):
    """``GET /api/skill-catalog/item/{source_id}/{name:path}``: the detail sheet. ``uses`` lists what the skill
    can use ({kind: permission|key, id, label}); ``about`` is its SKILL.md text (``about_error`` when the
    files could not be read; ``about_truncated`` when clipped at the preview limit)."""

    item: Required[SkillCatalogItem]
    about: str
    about_error: str
    about_truncated: bool
    secret_fields: List[str]
    sign_ins: List[str]
    uses: List[Dict[str, str]]
    versions: List[Dict[str, Any]]
    links: Dict[str, str]


class SkillCatalogInstallRequest(TypedDict):
    """``POST /api/skill-catalog/install``. ``replace`` confirms replacing another skill of the same
    name; ``turn_on_when_ready`` (default true) turns the skill on once it is ready."""

    id: str
    turn_on_when_ready: NotRequired[bool]
    replace: NotRequired[bool]
    expected_source_key: NotRequired[str]  # the shown card's source view selector; mismatch -> 409 candidate_changed
    expected_digest: NotRequired[str]  # the shown card's release digest selector; mismatch -> 409 candidate_changed
    version: NotRequired[str]  # registry rows only: pin the disclosed release at the marketplace's version selector


class SkillCatalogInstallResponse(TypedDict, total=False):
    """An accepted install job (the lifecycle lane runs it; watch ``GET /api/skills/lifecycle-queue``),
    or a typed refusal (``code``: name_taken, withdrawn, update_instead, not_found, ...)."""

    ok: Required[bool]
    job_id: str
    name: str
    basis: str  # trusted | review
    review_job_id: str
    already_installed: bool
    code: str
    error: str
    occupant: Dict[str, Any]  # name_taken: {name, source, locations}
    candidate: Dict[str, str]  # 409 candidate_changed: the current {version, digest, source_key}


class SkillPublishDestinationChoice(TypedDict):
    """Where the owner publishes a skill: a source id (``hub`` = the hub) and ``mode`` origin (where it
    came from), entry (that source; the hub lists it as an entry) or new_entry (a new name in the hub)."""

    source_id: str
    mode: str


class SkillPublishPreflightRequest(TypedDict, total=False):
    """``POST /api/skills/{skill}/publish-preflight``: an optional destination; without one the skill's
    origin, else the hub. The answer's ``repository`` is the destination the publish task binds."""

    destination: SkillPublishDestinationChoice


class SkillUpdateRequest(TypedDict, total=False):
    """``POST /api/skills/{skill}/update``: ``mode`` replace | keep | merge, ``digest`` the candidate
    the dialog showed, ``local_digest`` the local revision it showed (a change refuses).
    ``skip_review`` is the owner's Update without review, only for replace. ``author`` is whose ClawHub skill
    the copy follows from now on, when its record names none (``author_needed`` lists them); ``version`` is the
    release a registry's card showed, which names no digest (absent: the newest), and ``expected_source_key`` its
    ``source_key``: a copy that updates from another registry refuses (``another_registry``)."""

    mode: Required[str]
    digest: str
    local_digest: str
    skip_review: bool
    author: str
    version: str
    expected_source_key: str


class SkillUpdateResponse(TypedDict, total=False):
    """``replace`` answers an accepted job (``job_id``); ``keep`` the skipped release; ``merge`` the queued
    task (``base_available`` false: two-way only). A refusal carries ``code``."""

    ok: Required[bool]
    name: str
    mode: str
    job_id: str
    skipped: Dict[str, str]
    base_available: bool
    task: str
    candidate: Dict[str, str]
    local_digest: str
    code: str
    error: str


class SkillUninstallResponse(TypedDict, total=False):
    """``POST /api/skills/{skill}/uninstall``: one uninstall for every source; grants and the publication
    receipt survive."""

    ok: Required[bool]
    name: str
    source: str
    code: str
    error: str


class StarterConnection(TypedDict, total=False):
    """A built-in skill's declared connection card, carried on its starter item (the skill manifest's
    ``connection_card``; DESIGN §7). ``token`` names the skill's secret field for its token; ``pairing.link`` holds
    ``{username}`` and ``{code}``. ``title``, ``pitch``, ``steps`` ([{text, link, action}]), ``pairing.hint``,
    ``pairing.note`` and ``options`` ([{key, label, on, off, new_connection}]) are the skill's own words. The card
    checks a token with ``POST /api/onboarding/connection/identity`` and its values ride the completion as
    ``connections``. ``needs_allow``: this install grants reviewed skills nothing on its own, so the skill starts
    only once the owner allows it in Extensions."""

    skill: Required[str]
    token: Required[str]
    pairing: Required[Dict[str, str]]
    title: str
    pitch: str
    steps: List[Dict[str, str]]
    options: List[Dict[str, Any]]
    needs_allow: bool


class ConnectionIdentityRequest(TypedDict):
    """``POST /api/onboarding/connection/identity``: the built-in skill whose card is open and the token typed there."""

    skill: str
    token: str


class ConnectionIdentityResponse(TypedDict, total=False):
    """Which account the token names (``ok`` with ``username``), or why not: ``cause`` ``refused`` (the service
    rejected it) or ``unreachable``; ``error`` when the check itself did not run (400, 404, 500, 503). Never the token."""

    ok: Required[bool]
    username: str
    cause: str
    error: str


class CompletionConnection(TypedDict, total=False):
    """One skill's entry in the completion's ``connections`` ({skill: CompletionConnection}): its card's token by the
    token field's declared name (saved to Settings), the one-time pairing code the page minted and its options by key
    (the declared on or off value), those two only once the page drew the QR that holds the code; the code and the
    options go to the skill's own settings, never the core's."""

    fields: Required[Dict[str, str]]
    code: str
    options: Dict[str, str]


# The Accounts draft can update key presence, never the owner's ticks.
class StarterSkillItem(TypedDict, total=False):
    """One skill the setup's Skills step offers. ``title`` and ``pitch`` are the catalog's optional words for people
    ("" when it has none: show ``name`` and ``description``); ``needs`` is its prerequisite in words ("" none, null
    when the catalog says nothing) and ``mark`` the same in a few words for its row. ``recommended`` is the tick
    from the saved settings. ``default_with_keys`` gives supported voice key names and booleans the Accounts draft
    can update; an empty map leaves the default off (a voice declaration no bundled one matches, or a manifest not
    read). ``needs_keys`` names settings the skill reads. ``source_view`` is the opaque view of the source this item is
    offered from (its ``source_key`` and part, never an address; "" when no source has its id): Finish sends it back
    for every ticked item (``starter_sources``)."""

    id: Required[str]
    name: Required[str]
    source_view: str
    title: str
    pitch: str
    needs: Optional[str]
    mark: str
    description: str
    icon: Dict[str, Any]  # the catalog's icon spec, {} for none
    official: bool
    builtin: bool
    recommended: bool
    needs_keys: List[str]
    default_with_keys: Dict[str, bool]
    connection: StarterConnection


class StarterSkillsResponse(TypedDict):
    """``GET /api/onboarding/starter-skills``: built-in and Official skills grouped by category (the ticked
    ones are the starter list), the two hub rows whose trust the owner confirms, source states, and how many skills
    of the read catalog the step does not offer (``None`` while no source is read)."""

    groups: List[Dict[str, Any]]  # [{category, label, items: [StarterSkillItem]}]
    hub_rows: List[Dict[str, str]]  # [{id, name, trust, part}]
    sources: List[SkillSourceRow]
    catalog_more: Optional[int]  # absent from older cores


__all__ = [
    "MySkillsRequest", "MySkillsResponse",
    "SkillCatalogInstallRequest", "SkillCatalogInstallResponse", "SkillCatalogItem", "SkillCatalogItemDetailResponse",
    "SkillCatalogResponse", "SkillCatalogSearchResponse", "SkillPublishDestinationChoice",
    "SkillPublishPreflightRequest", "SkillSourceAddRequest", "SkillSourceChangeRequest",
    "SkillSourceChangeResponse", "SkillSourceProbeRequest", "SkillSourceProbeResponse", "SkillSourceRow",
    "SkillSourceSuggestion", "SkillSourcesResponse", "SkillUninstallResponse", "SkillUpdateRequest",
    "SkillUpdateResponse",
    "CompletionConnection", "ConnectionIdentityRequest", "ConnectionIdentityResponse",
    "StarterConnection", "StarterSkillItem", "StarterSkillsResponse",
]
