"""Owner's routing policy and independent model bindings for extension tools.

The settings writer stores the selected policy and the recipient approval together.
A scope grant is specific to a model call's purpose; selecting a router never
assigns it a tool model, and approving a step's source reads never approves the
ordinary full context or an attachment original. A lead the rules chose runs on
the approval it was chosen under (``lead_approval``: its route to that confirmed
recipient), so an edit of the rules leaves it, while another recipient for the
same model, confirmed again or not, is another approval.
"""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any, Mapping


SETTINGS_KEY = "OUROBOROS_MODEL_ROUTING"
READS = ("conversation", "decisions", "attachments", "memory")
_LIVE_PUBLICATION = object()


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def _object(value: Any, fields: set[str], where: str) -> Mapping:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValueError(f"{where} must contain exactly {', '.join(sorted(fields))}.")
    return value


def _name(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or not value.strip().isprintable():
        raise ValueError(f"{field} must be non-empty printable text.")
    return value.strip()


def normalize_route(raw: Any) -> dict:
    from ouroboros.composer_cognition import normalize_model_choice

    route = _object(raw, {"model", "use_local"}, "A model route")
    choice = normalize_model_choice({"kind": "model", **route})
    return {key: choice[key] for key in ("model", "use_local")}


def _read_kinds(raw: Any) -> list[str]:
    if not isinstance(raw, list) or any(kind not in READS for kind in raw):
        raise ValueError("reads must list conversation, decisions, attachments or memory.")
    return [kind for kind in READS if kind in raw]


def normalize_policy(raw: Any) -> dict | None:
    if raw is None:
        return None
    obj = _object(raw, {"router", "rules", "evaluator", "options", "default", "reads"}, "policy")
    router = _name(obj["router"], "router")
    if router.count(":") != 1 or not all(router.split(":")) or any(c.isspace() for c in router):
        raise ValueError("router must name a skill and its registered router (skill:name).")
    if not isinstance(obj["rules"], str):
        raise ValueError("rules must be text.")
    if not isinstance(obj["options"], list) or not obj["options"]:
        raise ValueError("options must name at least one lead model.")
    options, ids = [], set()
    for raw_option in obj["options"]:
        row = _object(raw_option, {"id", "name", "model", "use_local"}, "An option")
        option_id = _name(row["id"], "option id")
        if option_id in ids:
            raise ValueError("Each option id must be unique.")
        ids.add(option_id)
        options.append({"id": option_id, "name": _name(row["name"], "option name"),
                        **normalize_route({key: row[key] for key in ("model", "use_local")})})
    default = _name(obj["default"], "default")
    if default not in ids:
        raise ValueError("default must name an option id.")
    return {"router": router, "rules": obj["rules"], "evaluator": normalize_route(obj["evaluator"]),
            "options": options, "default": default, "reads": _read_kinds(obj["reads"])}


def normalize_tool_models(raw: Any) -> dict:
    if not isinstance(raw, Mapping):
        raise ValueError("tool_models must be an object keyed by installed skill.")
    models = {}
    for skill, row in raw.items():
        if _name(skill, "skill") != skill or any(c.isspace() for c in skill) or ":" in skill:
            raise ValueError("tool_models must name exact installed skills.")
        binding = _object(row, {"model", "use_local", "reads"}, "A tool model")
        models[skill] = {**normalize_route({key: binding[key] for key in ("model", "use_local")}),
                         "reads": _read_kinds(binding["reads"])}
    return models


def _settings(settings: Mapping | None) -> Mapping:
    if settings is not None:
        return settings
    from ouroboros.route_choice import route_settings_view

    view = route_settings_view()
    return (view[0] or {}) if view else {}


def saved_profile(settings: Mapping | None = None) -> dict:
    """The saved intent, including unconfirmed choices the owner might repair or remove."""
    value = _settings(settings).get(SETTINGS_KEY)
    if not isinstance(value, Mapping):
        value = {}
    return {"policy": value.get("policy"), "tool_models": value.get("tool_models", {}),
            "revision": value.get("revision", ""), "policy_version": value.get("policy_version", ""),
            "approvals": value.get("approvals", {})}


def settings_revision(settings: Mapping | None = None) -> str:
    return str(saved_profile(settings)["revision"] or "0")


def _route_fields(route: Mapping) -> dict:
    return {key: route[key] for key in ("model", "use_local")}


def _routing_roles(policy: dict | None, tool_models: dict) -> list[tuple[str, str, dict]]:
    roles = []
    if policy is not None:
        roles.append(("router", policy["router"], {**policy["evaluator"], "reads": policy["reads"]}))
        roles.extend(("lead", row["id"], _route_fields(row)) for row in policy["options"])
    roles.extend(("plugin_tool", skill, route) for skill, route in tool_models.items())
    return roles


def _grant_id(scope: str, name: str) -> str:
    return f"{scope}:{name}"


def _live_plugin(name: str) -> dict | None:
    from ouroboros.extension_registry_state import live_publication

    return live_publication(name.split(":", 1)[0])


def _plugin_identity(publication: Mapping | None) -> dict | None:
    """The grant names accepted bytes and their installation, not a process's disposable generation."""
    from ouroboros.skill_identity import is_release_digest

    if not isinstance(publication, Mapping) or not is_release_digest(publication.get("content_hash")):
        return None
    for key in ("installation", "runtime_identity"):
        if isinstance(value := publication.get(key), str) and value:
            return {"content_hash": publication["content_hash"], key: value}
    return None


class RoutingRecipientChanged(RuntimeError):
    code = "recipient_unconfirmed"


def subscription_observations(routes) -> dict:
    """Read only the exact raw-model sources involved in an explicit configuration edit.

    Called outside the settings lock. The approval compares the engine identity
    again inside the lock and at send, so a stale catalog read cannot grant its
    store or its sources to another engine. Agent-session catalogs do not count.
    """
    from contextlib import ExitStack

    from ouroboros import remote_engines
    from ouroboros.claudexor_daemon import read_owned_gateway
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.provider_models import parse_model_route

    engines = {parsed.connection for route in routes
               if (parsed := parse_model_route(route["model"], use_local=route["use_local"])).kind == "claudexor"}
    result = {}
    for engine in engines:
        try:
            with ExitStack() as stack:
                gateway = stack.enter_context(remote_engines.gateway(engine, attach=False, timeout_sec=2)
                                              if engine else read_owned_gateway(timeout_sec=2))
                sources = gateway.list_model_sources(timeout_sec=2).get("sources", [])
                if isinstance(gateway.store_identity, str) and gateway.store_identity:
                    result[engine] = {"store": gateway.store_identity, "sources": [row["id"] for row in sources
                                      if isinstance(row, dict) and isinstance(row.get("id"), str)],
                                      "tunnel": dict(getattr(gateway, "tunnel", {}) or {})}
        except (ClaudexorUnavailable, OSError, ValueError):
            continue  # Missing evidence is shown as unavailable; no other engine is queried.
    return result


def _api_identity(model: str, settings: Mapping, planned: dict | None) -> tuple[dict, dict]:
    from urllib.parse import urlsplit

    from ouroboros.llm_routing import resolve_target
    from ouroboros.net_transport import sdk_environment_identity
    from ouroboros.provider_connections import api_connection_for_model, live_connection_account

    target = resolve_target(model, dict(settings), require_configured=True)
    if sdk_environment_identity(target):
        raise RoutingRecipientChanged("The SDK would add an unconfirmed account to the selected connection.")
    connection = api_connection_for_model(model, False)
    if planned is None:
        account = live_connection_account(model)
    else:
        from ouroboros.provider_connections import CONNECTIONS_KEY
        from ouroboros.provider_models import PROVIDER_CREDENTIAL_GROUPS, parse_model_route
        from ouroboros.settings_integrity import skill_environ

        parsed = parse_model_route(model, use_local=False)
        launch = skill_environ()
        keys = (CONNECTIONS_KEY, *(() if parsed.connection else PROVIDER_CREDENTIAL_GROUPS.get(parsed.kind, ())))
        revision = planned.get(connection) if not any(str(launch.get(key) or "").strip() for key in keys) else None
        account = f"api:{connection}#{revision}" if revision else ""
    if not account:
        raise RoutingRecipientChanged("The selected model needs a saved API connection with a verified recipient.")
    endpoint = urlsplit(target.get("base_url") or "")
    host = endpoint.hostname or ""
    address = f"{endpoint.scheme}://{endpoint.netloc.rsplit('@', 1)[-1]}" if host else ""
    if not address:
        raise RoutingRecipientChanged("The selected API connection could not name a recipient.")
    sdk = target.get("sdk_account") or {}
    actual = {"provider": target["provider"], "connection": target["connection"], "endpoint": target["base_url"],
              "account": account, "sdk_account": dict(sdk)}
    address += "".join(f" · {key}: {sdk[key]}" for key in ("organization", "project") if sdk.get(key))
    return actual, {"label": connection, "source": address}


def _engine_identity(route: Mapping, settings: Mapping, store: str) -> tuple[dict, dict]:
    from ouroboros.provider_models import claudexor_engine, parse_claudexor_model
    from ouroboros.remote_recipients import route_recipient

    model = route["model"]
    source, _ = parse_claudexor_model(model)
    engine = claudexor_engine(model, use_local=False)
    if not engine:
        if not store:
            raise RoutingRecipientChanged("The owned engine could not identify its raw model store.")
        return {"engine": "", "store": store, "source": source}, {
            "label": "This computer's Claudexor", "source": f"{source} · automatic account"}
    recipient, label = route_recipient(model, settings)
    if not recipient or store != recipient["store"]:
        raise RoutingRecipientChanged("The server engine or its trusted recipient has changed.")
    # The standard server-recipient row (``remote_recipients.IDENTITY``): two stores on one host stay two rows.
    return recipient, {**recipient, "label": label}


def _recipient(route: Mapping, settings: Mapping, *, held: Mapping | None = None,
               planned: dict | None = None, observed: dict | None = None) -> tuple[dict, dict]:
    from ouroboros.provider_models import parse_model_route

    model, use_local = route["model"], route["use_local"]
    parsed = parse_model_route(model, use_local=use_local)
    if parsed.local:
        from ouroboros.local_model import configured_local_model

        configured = configured_local_model(dict(settings))
        if not configured or configured[0] != parsed.model:
            raise RoutingRecipientChanged("The chosen built-in local model is not the configured local model.")
        return {"local": _sha(configured)}, {"label": "This computer", "source": "Built-in local runtime"}
    if parsed.kind != "claudexor":
        return _api_identity(model, settings, planned)
    if observed is None:
        store = str((held or {}).get("store") or "")
    else:
        fact = observed.get(parsed.connection) or {}
        from ouroboros.provider_models import parse_claudexor_model

        if parse_claudexor_model(model)[0] not in fact.get("sources", ()):
            raise RoutingRecipientChanged("The selected engine does not offer that raw model source.")
        store = str(fact.get("store") or "")
    actual, public = _engine_identity(route, settings, store)
    if observed is not None and parsed.connection:
        tunnel = fact.get("tunnel") or {}
        if any(tunnel.get(key) != actual[key] for key in ("ssh_host", "engine_home", "principal")):
            raise RoutingRecipientChanged("The catalog did not come from the selected server recipient.")
    return actual, public


def _grant(saved: dict, scope: str, name: str, route: dict, settings: Mapping, *,
           publication: Any = _LIVE_PUBLICATION, permit_unpublished: bool = False) -> dict | None:
    approvals = saved["approvals"]
    if not isinstance(approvals, dict):
        return None
    approval = approvals.get(_grant_id(scope, name))
    if not isinstance(approval, dict) or approval.get("binding") != route or not isinstance(approval.get("recipient"), dict):
        return None
    if scope != "lead":
        held = approval.get("publication")
        if not isinstance(held, dict) or not _plugin_identity(held):
            return None  # an older name-only choice remains editable but proves no particular publication
        if publication is _LIVE_PUBLICATION:
            publication = _live_plugin(name)
        # An absent router can still surface as unavailable on its own dispatch path. A replacement is a different grant.
        if (not permit_unpublished or publication is not None) and _plugin_identity(publication) != held:
            return None
    try:
        actual, _ = _recipient(route, settings, held=approval["recipient"])
    except (OSError, ValueError, RuntimeError):
        return None
    return actual if actual == approval["recipient"] else None


def policy_revision(settings: Mapping | None = None) -> str:
    """Policy nonce (pure when the caller supplies its settings snapshot)."""
    stored = saved_profile(settings)
    return str(stored["policy_version"] or "") if isinstance(stored["policy"], Mapping) else ""


def get_policy(settings: Mapping | None = None) -> dict | None:
    """The routing rules only while their recipient agreement stands (see active_profile for a reason)."""
    return active_profile(settings)[1]


def active_profile(settings: Mapping | None = None, *, publication: Any = _LIVE_PUBLICATION) -> tuple[str, dict | None]:
    """A dispatch check, never under Q: active, off, unreadable or recipient_unconfirmed."""
    if settings is None:
        from ouroboros.route_choice import route_settings_view

        view = route_settings_view()
        if view is None:
            return "unreadable", None
        settings = view[0]
    saved = saved_profile(settings)
    try:
        policy = normalize_policy(saved["policy"])
    except ValueError:
        return "unreadable", None
    if policy is None:
        return "off", None
    if not saved["policy_version"] or not all(
        _grant(saved, scope, name, route, settings, publication=publication, permit_unpublished=True)
        for scope, name, route in _routing_roles(policy, {})
    ):
        return "recipient_unconfirmed", None
    return "active", policy


def _lead_grant(route: dict, settings: Mapping) -> dict | None:
    saved = saved_profile(settings)
    try:
        policy = normalize_policy(saved["policy"])
    except ValueError:
        return None
    for option in policy["options"] if policy and saved["policy_version"] else ():
        if _route_fields(option) == route and (grant := _grant(saved, "lead", option["id"], route, settings)):
            return grant
    return None


def permitted_route(route: Mapping, *, settings: Mapping | None = None) -> bool:
    """Whether an approved full-context lead option matches this exact live route (``lead_approval`` stands)."""
    return bool(lead_approval(route, settings=settings))


def _approval(route: Mapping, recipient: Mapping) -> str:
    return _sha({"binding": dict(route), "recipient": dict(recipient)})[:32]


def lead_approval(route: Mapping, *, settings: Mapping | None = None) -> str:
    """The approval a lead on this exact route stands on now, by content: its route and the recipient it reaches,
    which the owner confirmed ("" when none stands). The same recipient keeps it over an edit of the rules; a
    recipient replaced for the same model, confirmed again or not, gives another."""
    try:
        route = normalize_route(_route_fields(route))
        recipient = _lead_grant(route, _settings(settings))
    except (KeyError, TypeError, ValueError):
        return ""
    return _approval(route, recipient) if recipient is not None else ""


def option_availability(revision: str, *, settings: Mapping | None = None) -> dict[str, bool]:
    """One read of the exact current policy's options and their recipient availability."""
    settings = _settings(settings)
    saved = saved_profile(settings)
    if not revision or revision != saved["policy_version"]:
        return {}
    try:
        policy = normalize_policy(saved["policy"])
    except ValueError:
        return {}
    return {option["id"]: _grant(saved, "lead", option["id"], _route_fields(option), settings) is not None
            for option in policy["options"]} if policy else {}


def _asked(skill: str, router: bool, settings: Mapping, *, generation: str | None = None,
           require_live: bool = True) -> tuple[dict | None, dict | None]:
    saved = saved_profile(settings)
    publication = _live_plugin(skill)
    if (require_live and not publication) or (generation is not None and (
            not generation or not publication or publication.get("generation") != generation)):
        return None, None
    try:
        if router:
            _, policy = active_profile(settings, publication=publication)
            if not policy or skill not in (policy["router"], policy["router"].split(":", 1)[0]):
                return None, None
            route = {**policy["evaluator"], "reads": policy["reads"]}
            recipient = _grant(saved, "router", policy["router"], route, settings,
                               publication=publication, permit_unpublished=not require_live)
        else:
            route = normalize_tool_models(saved["tool_models"]).get(skill)
            recipient = _grant(saved, "plugin_tool", skill, route, settings, publication=publication) if route else None
    except ValueError:
        return None, None
    return (route, recipient) if recipient is not None else (None, None)


def ask_binding(skill: str, *, router: bool = False, settings: Mapping | None = None) -> dict | None:
    """Configured binding for routing admission, which may still encounter an unavailable router at dispatch."""
    return _asked(skill, router, _settings(settings), require_live=not router)[0]


def ask_grant(skill: str, *, router: bool = False, settings: Mapping | None = None,
              generation: str | None = None) -> tuple[dict | None, dict | None]:
    """Read the confirmed route (including reads) and private model recipient for this live publication together."""
    return _asked(skill, router, _settings(settings), generation=generation)


def save_request(body: Any) -> dict:
    allowed = {"if_unchanged", "policy", "tool_models"}
    if not isinstance(body, dict) or set(body) - allowed or not set(body) & {"policy", "tool_models"}:
        raise ValueError("Provide if_unchanged and at least one of policy or tool_models.")
    if not isinstance(body.get("if_unchanged"), str) or not body["if_unchanged"]:
        raise ValueError("if_unchanged must be the revision shown in model_routing.")
    return {"if_unchanged": body["if_unchanged"],
            **({"policy": normalize_policy(body["policy"])} if "policy" in body else {}),
            **({"tool_models": normalize_tool_models(body["tool_models"])} if "tool_models" in body else {})}


def request_routes(body: dict) -> list[dict]:
    return [route for _, _, route in _routing_roles(body.get("policy"), body.get("tool_models", {}))]


def _description(scope: str, route: Mapping) -> str:
    """What this recipient is sent, as the owner reads it before confirming (``carries``): words only."""
    if scope == "lead":
        return ("The work's ordinary context, including memory it can read from other rooms. For new work these "
                "rules route, video, audio and PDF originals go only after this model is chosen in the chat, with "
                "its own recipient confirmation.")
    kinds = {"conversation": "the source conversation and exact Reply", "decisions": "linked owner decisions",
             "attachments": "text of permitted attachments", "memory": "relevant project notes"}
    reads = ", ".join(kinds[kind] for kind in route["reads"])
    if scope == "router":  # ``work_sources``: the room's name, the work's words and an agent's assignment for it
        base = ("The routing rules, the chat's name, the new request and any agent assignment for it, attached "
                "files' names, types and sizes, and the model options" + (f"; allowed source reads: {reads}"
                                                                          if reads else ""))
    else:  # a tool reads its sources only under granted reads, the work's request among them
        base = "Messages this extension's code prepares" + (
            f", which can include the work's request and its allowed source reads: {reads}" if reads else "")
    return base + ". Original media is not sent by this capability."


def _new_grant(scope: str, name: str, route: dict, settings: Mapping,
               planned: dict, observed: dict) -> tuple[dict, dict]:
    plugin = {}
    if scope != "lead":
        identity = _plugin_identity(_live_plugin(name))
        if identity is None:
            raise RoutingRecipientChanged("Turn on the reviewed extension before confirming its model binding.")
        plugin = {"publication": identity}
    recipient, shown = _recipient(route, settings, planned=planned, observed=observed)
    entry = {**shown, "sends": [{"scope": scope, "role": {"router": "Routing evaluator", "lead": "Lead model",
                                                            "plugin_tool": "Plugin tool"}[scope],
                                 "model": route["model"], "carries": _description(scope, route),
                                 "option" if scope == "lead" else "skill": name}]}
    return {"binding": route, "recipient": recipient, **plugin}, entry


def complete_save(before: Mapping, prepared: dict, plan: dict, request: dict, observed: dict) -> None:
    """Finalize the owner settings writer's in-lock edit, using its planned connection revisions.

    The preview binds the exact requested composition and pre-save API connection
    revision. A first save may mint a random connection revision, so that future
    revision is stored only after approval, never made part of the preview token.
    """
    from uuid import uuid4

    from ouroboros.gateway.owner_settings import connection_revision, settings_in_place_of
    from ouroboros.remote_recipients import confirm_routing_recipients

    settings = settings_in_place_of(prepared)
    saved = saved_profile(before)
    policy = request.get("policy", saved["policy"])
    tools = request.get("tool_models", saved["tool_models"])
    grants = dict(saved["approvals"]) if isinstance(saved["approvals"], dict) else {}
    next_grants = dict(grants)
    if "policy" in request:
        next_grants = {key: value for key, value in next_grants.items() if not key.startswith(("router:", "lead:"))}
    if "tool_models" in request:
        next_grants = {key: value for key, value in next_grants.items() if not key.startswith("plugin_tool:")}
    preview, witness = [], []
    for scope, name, route in _routing_roles(request.get("policy"), request.get("tool_models", {})):
        key = _grant_id(scope, name)
        old = grants.get(key)
        try:
            new, row = _new_grant(scope, name, route, settings, plan["after"], observed)
        except (OSError, ValueError, RuntimeError) as exc:
            if isinstance(old, dict) and old.get("binding") == route and isinstance(old.get("recipient"), dict):
                # Carry only the old approval, identically in preview and save; the send still checks its recipient.
                next_grants[key] = old
                continue
            raise ValueError(f"{scope} {name}: the model recipient is unavailable or unverified.") from exc
        next_grants[key] = new
        if old != new:
            preview.append(row)
            recipient = new["recipient"]
            if account := recipient.get("account"):
                connection_name = account.split(":", 1)[1].split("#", 1)[0]
                proof = [plan["before"].get(connection_name),
                         connection_revision(prepared, connection_name, effective=dict(settings)),
                         recipient.get("sdk_account")]
            else:
                proof = recipient
            witness.append((key, route, proof, new.get("publication")))
    confirm_routing_recipients(preview, _sha([request, witness])[:32] if preview else "")
    if policy == saved["policy"] and tools == saved["tool_models"] and next_grants == grants:
        return
    policy_changed = policy != saved["policy"] or any(
        grants.get(key) != next_grants.get(key) for key in grants.keys() | next_grants.keys()
        if key.startswith(("router:", "lead:")))
    prepared[SETTINGS_KEY] = {"policy": policy, "tool_models": tools, "approvals": next_grants,
                             "revision": uuid4().hex, "policy_version": (uuid4().hex if policy_changed
                                                                         else saved["policy_version"])}


def public_settings(settings: Mapping | None = None, *,
                    catalog: tuple[list[dict], list[dict]] | None = None) -> dict:
    """Owner-only projection; the API and passive state read the same current settings. ``catalog``: the routers and
    tools of one registry read (``extension_routing.model_routing_catalog``) a publication also keys on."""
    settings = _settings(settings)
    saved = saved_profile(settings)
    if catalog is None:
        from ouroboros.extension_routing import model_routing_catalog

        catalog = model_routing_catalog()
    routers, model_tools = catalog
    publications = {row["id"]: row.get("_publication") for row in routers}
    tool_publications = {row["skill"]: row.get("_publication") for row in model_tools}
    try:
        policy = normalize_policy(saved["policy"])
        pending_policy = (policy is not None and (not policy_revision(settings) or any(
            _grant(saved, scope, name, route, settings, publication=publications.get(name), permit_unpublished=True)
            is None for scope, name, route in _routing_roles(policy, {}))))
    except ValueError:
        policy, pending_policy = None, True
    try:
        tools = normalize_tool_models(saved["tool_models"])
        pending_tools = [skill for skill, route in tools.items() if
                         _grant(saved, "plugin_tool", skill, route, settings, publication=tool_publications.get(skill),
                                permit_unpublished=True) is None]
    except ValueError:
        tools, pending_tools = {}, list(saved["tool_models"]) if isinstance(saved["tool_models"], dict) else []
    def choices(rows):
        return [{key: value for key, value in row.items() if key != "_publication"} for row in rows]

    return {"routers": choices(routers), "tools": choices(model_tools), "policy": policy, "tool_models": tools,
            "revision": settings_revision(settings), "policy_needs_confirmation": pending_policy,
            "tool_needs_confirmation": pending_tools, "needs_confirmation": bool(pending_policy or pending_tools)}


def require_room_rules(settings: Mapping, revision: str | None = None) -> None:
    from ouroboros.gateway.owner_settings import SettingsChangedElsewhere

    if (revision is not None and settings_revision(settings) != revision) or not get_policy(settings):
        raise SettingsChangedElsewhere("Confirm the routing profile in Settings before choosing Rules here.")


_SEND: ContextVar[dict | None] = ContextVar("model_routing_send_binding", default=None)


@contextmanager
def _dispatch(route: dict, recipient: dict, *, role: str):
    from ouroboros.llm_routing import expect_connection

    token = _SEND.set({"route": route, "recipient": recipient, "role": role})
    try:
        if "account" in recipient:
            identity = tuple(recipient[key] for key in ("provider", "connection", "endpoint", "account"))
            with expect_connection(route["model"], identity):
                yield
        else:
            yield
    finally:
        _SEND.reset(token)


@contextmanager
def plugin_dispatch(skill: str, *, router: bool = False, revision: str | None = None, binding: dict | None = None,
                    generation: str | None = None, expected_grant: tuple | None = None):
    """Wrap the physical model invocation in the approved plugin recipient, without choosing another route. It yields
    ``check()``: the same confirmed route and recipient, read again from the current settings, else
    ``RoutingRecipientChanged`` (the same model on a replaced recipient is not the one admitted). A router's policy
    revision is checked here once; its later checks are its caller's (``extension_routing``)."""
    settings = _settings(None)
    route, recipient = ask_grant(skill, router=router, settings=settings, generation=generation)
    if (not route or (binding is not None and route != binding) or
            (expected_grant is not None and (route, recipient) != expected_grant) or
            (router and revision != policy_revision(settings))):
        raise RoutingRecipientChanged("This extension's model recipient no longer matches its confirmed assignment.")

    def check() -> None:
        if ask_grant(skill, router=router, generation=generation) != (route, recipient):
            raise RoutingRecipientChanged("This extension's model recipient changed or is no longer confirmed.")

    with _dispatch(route, recipient, role="model_router" if router else "plugin_tool"):
        yield check


@contextmanager
def lead_dispatch(model: str, use_local: bool, approval: str):
    """Wrap a routed lead call on the approval it was chosen under (``lead_approval``), pinned to that recipient: an
    edit of the rules leaves it; a recipient replaced since, confirmed again or not, sends nothing."""
    route = {"model": model, "use_local": use_local}
    recipient = _lead_grant(route, _settings(None)) if approval else None
    if recipient is None or _approval(route, recipient) != approval:
        raise RoutingRecipientChanged("The chosen lead's recipient is no longer the one it was chosen with.")
    with _dispatch(route, recipient, role="lead"):
        yield


@contextmanager
def unpinned():
    """A call inside a pinned send that is not that send (a helper's, or one prepared anew on another route) keeps its
    own authorization: neither the pinned recipient nor the connection that pin expects reaches it."""
    held = _SEND.get()
    if held is None:
        yield
        return
    from ouroboros.llm_routing import expect_connection

    token = _SEND.set(None)
    try:
        with expect_connection("", ("", "", "", "")) if "account" in held["recipient"] else nullcontext():
            yield
    finally:
        _SEND.reset(token)


def guard_local_target(base_url: str | None, *, recheck_lead: bool = False) -> None:
    """Keep a scoped local request on its approved launch. A batched count also rechecks the lead grant at each send."""
    from ouroboros.llm_attempt import ROUTING_REFUSED, RoutingRefusal, require_physical_dispatch_window

    held = _SEND.get()
    if held is None:
        return
    if held["route"]["use_local"]:
        from ouroboros.local_model import get_manager

        launch = get_manager().serving_artifact(for_routing=True)
        if (launch and str(base_url or "").rstrip("/") == f"http://127.0.0.1:{launch['port']}/v1"
                and _sha(launch.get("selection")) == held["recipient"].get("local")):
            if (recheck_lead and held["role"] == "lead"
                    and _lead_grant(held["route"], _settings(None)) != held["recipient"]):
                raise RoutingRecipientChanged("The chosen lead's recipient is no longer the one it was chosen with.")
            return
    require_physical_dispatch_window()
    raise RoutingRefusal(ROUTING_REFUSED, "The built-in runtime is not serving the confirmed model. "
                         "Stop and start the chosen model in Settings → Models, then try again.")


def guard_network_target(model: str, target: dict) -> None:
    """Enforce the approved route at the client boundary; the API account check also uses expect_connection."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import target_connection_identity
    from ouroboros.net_transport import sdk_environment_identity

    held = _SEND.get()
    if held is None:
        return
    route, recipient = held["route"], held["recipient"]
    if route["use_local"] or route["model"] != model or ("account" in recipient and sdk_environment_identity(target)):
        raise ConnectionUnavailable(str(target.get("connection") or target.get("provider") or "routing"), "changed")
    if "account" in recipient:
        if (target_connection_identity(target) != tuple(recipient[key] for key in ("provider", "connection", "endpoint", "account"))
                or (target.get("sdk_account") or {}) != recipient.get("sdk_account")):
            raise ConnectionUnavailable(recipient["connection"] or recipient["provider"], "changed")
        target["follow_redirects"] = False


def admit_subscription_gateway(gateway: Any, model: str, role: str) -> bool:
    """Check the real store, SSH principal and model source before a model operation uploads anything.

    Return whether a private pin matched the actual gateway. For a remote lead,
    ``remote_recipients.admit_send`` also checks the current work's consent.
    A scoped role alone confers nothing, and a scope never inherits the ambient Main account pin.
    """
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.provider_models import claudexor_engine, parse_claudexor_model

    held = _SEND.get()
    if held is None and role not in ("model_router", "plugin_tool"):
        return False
    engine = claudexor_engine(model, use_local=False)
    source, _ = parse_claudexor_model(model)
    actual = {"engine": engine, "source": source, "store": gateway.store_identity}
    if engine:
        tunnel = gateway.tunnel or {}
        actual.update({key: tunnel.get(key) for key in ("ssh_host", "engine_home", "principal")})
        if tunnel.get("connection") != engine:
            actual["engine"] = ""
    if not (held and held["role"] == role and held["route"]["model"] == model and not held["route"]["use_local"]
            and actual == held["recipient"]):
        raise ClaudexorUnavailable("remote_scope_unconfirmed", "The configured model recipient changed; nothing was sent.")
    return True
