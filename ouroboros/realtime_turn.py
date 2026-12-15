"""Process-local authority and route facts of an admitted call.

Durable intent can identify a call but cannot recreate its live host port.
"""
from __future__ import annotations

from dataclasses import asdict, replace

from ouroboros.contracts.realtime import RealtimeSetupError


def prepare_led_turn(agent, task, prepare, refusal):
    """Auto judges the lead (``auto_route.choose_lead``) before the RUNNING record, the effort and the context read it;
    a refused authority is judged by nobody. Then ``prepare(task, refusal)`` runs as a turn step."""
    if not refusal:
        from ouroboros.auto_route import choose_lead

        choose_lead(agent, task)
    return prepare_turn_step(agent, task, prepare, task, refusal)


def prepare_turn_step(agent, task, step, *args):
    """Attribute connector call preparation failures here, not after voice dispatch."""
    try:
        return step(*args)
    except Exception as exc:
        turn = getattr(agent, "_realtime_turn", None)
        if task.get("_presence_turn"):
            from ouroboros.presence_call import raise_call_preparation_failure

            raise_call_preparation_failure(turn, task, exc)
        raise


def refuse_call_authority(agent, task, refusal):
    """A connector call refused for an unavailable authority source fails its start; other turns answer it."""
    code = refusal.get("reason_code")
    if task.get("_presence_turn") and code == "authority_source_unavailable":
        from ouroboros.presence_call import raise_call_preparation_failure

        raise_call_preparation_failure(getattr(agent, "_realtime_turn", None), task, None, refused=code)


def recovery_refusal(task, turn):
    """A persisted transport intent cannot recreate its process-local authority."""
    request = (task.get("metadata") or {}).get("execution_transport")
    if request is None:
        return ""
    if isinstance(turn, RealtimeTurn) and turn.matches_live_request(request):
        return ""
    task["_skip_post_task_synthesis"] = True
    return "realtime_restart_required"


class RealtimeTurn:
    """An admitted actor, never reconstructed from serializable metadata."""

    def matches_live_request(self, request):
        with self._lock:
            return not self._closed and request == self.request

    def observation_fingerprint(self):
        """Route/account evidence from the provider's granted settings, retaining only a hash."""
        from ouroboros.realtime_credentials import capture_session_credentials

        return capture_session_credentials(self).scope

    def resolve_route(self, task, *, allow_fetch):
        """Ordinary fitting against this transport's exact cached route evidence.

        Neither a Main-role window nor a chat-completions endpoint describes a
        realtime socket. Unknown evidence stays unknown; no model/window table.
        """
        from ouroboros.config import DATA_DIR
        from ouroboros.response_limits import resolve_response_limit

        route = dict(provider=self.route.accounting_provider, model=self.model,
                     base_url=self.route.endpoint, use_local=False,
                     model_role="main", options={})
        args = {key: route[key] for key in ("provider", "model", "base_url")}
        from ouroboros.capability_evidence import record_route_facts
        evidence = record_route_facts(DATA_DIR, **args, facts=self.catalog_model.facts)
        limit = resolve_response_limit(DATA_DIR, **args, allow_fetch=False)
        try:
            scope = self.observation_fingerprint()
        except RealtimeSetupError as exc:
            if exc.code != "credential_source":
                raise
            # The key moved after admission: the route stays this call's, its evidence unknown, so the connection's
            # own credential read gives the owner that refusal rather than a fit on another route.
            scope = ""
        route["window_observation_fp"] = scope
        return route, replace(evidence, route_fp=scope, response_limit=asdict(limit))
