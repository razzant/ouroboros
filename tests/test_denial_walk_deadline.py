"""A walk that reaches the task deadline ends there, as on the release before the denial fallback: the next route is
not resolved again for its words, so a Settings edit landing meanwhile is neither sent nor refused out of the walk.
Over the scripted engine of ``test_denial_route_edits``; this round meets no typed denial: the primary answers an
ordinary invalid-request 400."""
import json
import sys

from ouroboros import lead_fact, primary_route_observation
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from tests._native_model_testing import A, B, _BAD, _says, _scripted_round  # noqa: F401 -- the shared scripted engine
from tests._native_model_testing import SIBLING, THIRD, live_wait as live_wait, main_call as main_call, setup as setup  # noqa: F401 -- fixtures

OTHER_ENGINE = "claudexor@build::codex=other"
WALK = "_run_cross_model_fallback_chain"


def test_the_walk_ends_at_a_passed_deadline_without_reading_the_edited_route(main_call, monkeypatch):
    """The primary answers an ordinary invalid-request 400 and the walk binds its first spare. Right after that binding
    the task's deadline has passed and Settings replaced the spare by another engine's model on another account. The walk
    ends on the deadline, as before the denial fallback: the spare is not named for a send, so the replaced route's
    account pin raises no refusal out of the walk, nothing is sent to the replacement and the spare never answers."""
    tools, bound, named = [], [], []
    real_binding, real_words = lead_fact.named_route_binding, primary_route_observation.fallback_route_words

    def binding(model, *args, **kwargs):
        value = real_binding(model, *args, **kwargs)
        walk_own = sys._getframe(1).f_code.co_name == WALK  # the walk binds a route once per row, before its deadline check
        if walk_own and not bound and model == SIBLING and "fallback:" in str(args[1:2]):
            bound.append(str(args[1]))
            tools[0]._ctx.task_metadata["deadline_at"] = "2026-12-16T10:00:00+00:00"  # already past
            monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{OTHER_ENGINE},{THIRD}")
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-e", "account-c"]}))
        return value

    def words(tool_ctx, model, *args, **kwargs):  # a route named for its send after the walk bound it
        if model == SIBLING:
            named.append(model)
        return real_words(tool_ctx, model, *args, **kwargs)

    monkeypatch.setattr(lead_fact, "named_route_binding", binding)
    monkeypatch.setattr(primary_route_observation, "fallback_route_words", words)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                         lambda registry: tools.append(registry) or {A: [_BAD, _says("never")], B: [_says("spare")],
                                                                     "third-model": [_says("third")]},
                         accounts=("account-b", "account-c"))
    assert bound == ["fallback:0"], (bound, run.sent, run.notes)  # the walk reached and bound the spare
    assert named == [] and [model for model, _account in run.sent] == [A], (named, run.sent, run.notes)  # and ended on the deadline
    assert run.text != "spare" and (B, "account-e") not in run.sent and run.cards == 0, (run.sent, run.notes)
