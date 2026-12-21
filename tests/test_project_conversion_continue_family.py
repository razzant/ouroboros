"""Turning a Continue family's work into a project: lineage, destination ids, room joins and refusals.

Synthetic fixtures only. The naming model is a stub; nothing leaves the process.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from ouroboros import dialogue_store
from tests._project_conversion_shared import (
    _LIGHT_PAIRS, _RefusingClient, _TitleClient, _convert, _light_client, _light_settings, _origin,
)


def _no_model_call(monkeypatch, why="no naming call is needed"):
    from ouroboros import project_naming

    async def forbidden(*_args, **_kwargs):
        pytest.fail(why)

    monkeypatch.setattr(project_naming, "llm_project_name_async", forbidden)


def _model(monkeypatch, name="Harbor map"):
    from ouroboros import project_naming

    calls = []

    async def coin(text, **_kwargs):
        calls.append(text)
        return name

    monkeypatch.setattr(project_naming, "llm_project_name_async", coin)
    return calls


def _family(tmp_path, monkeypatch, first="first", **fields):
    """An unnamed interrupted first root and its admitted Continue; returns (successor id, workers)."""
    from supervisor.continuation_admission import admit_continuation
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE, _interrupted

    _q, _state, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, first, **{"title": None, **fields})
    ack = admit_continuation(first, action_nonce=NONCE)
    assert ack["ok"], ack
    return ack["successor_task_id"], workers


def _patch(tmp_path, task_id, *, drop=(), **changes):
    from ouroboros.task_results import stamp_task_result_schema
    from ouroboros.task_store import patch_document

    patch_document(tmp_path, task_id, lambda current: stamp_task_result_schema(
        {**{k: v for k, v in current.items() if k not in drop}, **changes}))


def _sentence_as_written(payload):
    """A refusal's 409 ``error`` is the one authoritative sentence the card shows: plain text, no markup."""
    from ouroboros.project_placement import NAMING_REFUSALS

    sentence = NAMING_REFUSALS[payload["reason_code"]]
    assert payload["error"] == sentence and "<" not in sentence and sentence.endswith(".")


def test_a_stale_claim_mark_does_not_hide_a_durably_admitted_family(tmp_path, monkeypatch):
    from ouroboros.projects_registry import project_binding_for_task
    from supervisor.continuation_admission import verified_work_episodes

    text = "Draw the coastline near the old harbor."
    successor, _workers = _family(tmp_path, monkeypatch, origin_message_ref=_origin(text), origin_message_text=text)
    claim = json.loads(json.dumps(__import__("ouroboros.task_results", fromlist=["x"]).load_task_result(
        tmp_path, "first")["continued_by"]))
    assert claim["state"] == "admitted"
    _patch(tmp_path, "first", continued_by={**claim, "state": "bound"})  # the best-effort mark never landed
    assert verified_work_episodes(tmp_path, successor) == ("first", successor)
    assert verified_work_episodes(tmp_path, "first") == ("first", successor)
    calls = _model(monkeypatch, "Old harbor map")
    status, payload = _convert(tmp_path, task_id="first")
    assert status == 200 and calls == [text], payload
    status, joined = _convert(tmp_path, task_id=successor)
    assert status == 200 and joined["adopted"] is True and calls == [text], joined
    assert project_binding_for_task(tmp_path, successor)["project_id"] == payload["project"]["id"]


def test_a_recorded_admission_with_an_unconfirmed_final_publication_is_pending_until_the_same_nonce_replays(
        tmp_path, monkeypatch):
    from supervisor.continuation_admission import admit_continuation, verified_work_episodes
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE, _interrupted

    text = "Draw the coastline near the old harbor."
    queue, _state, _workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, "first", title=None, origin_message_ref=_origin(text), origin_message_text=text)
    real = queue.persist_queue_snapshot
    monkeypatch.setattr(queue, "persist_queue_snapshot",
                        lambda reason="": False if reason == "owner_continue_committed" else real(reason=reason))
    failed = admit_continuation("first", action_nonce=NONCE)  # the result row is written, the final publication is not
    assert failed["ok"] is False and failed["error"] == "queue_snapshot_persist_failed"
    successor = failed["successor_task_id"]
    _no_model_call(monkeypatch, "an unconfirmed Continue is neither standalone nor named from its wrapper")
    for clicked in (successor, "first"):
        with pytest.raises(ValueError) as pending:
            verified_work_episodes(tmp_path, clicked)
        assert getattr(pending.value, "reason", "") == "continuation_pending"
    status, payload = _convert(tmp_path, task_id=successor)
    assert status == 409 and payload["reason_code"] == "continuation_pending", payload
    monkeypatch.setattr(queue, "persist_queue_snapshot", real)
    replay = admit_continuation("first", action_nonce=NONCE)  # the same press confirms the one admission
    assert replay["ok"] is True and replay["successor_task_id"] == successor
    assert verified_work_episodes(tmp_path, successor) == ("first", successor)
    assert verified_work_episodes(tmp_path, "first") == ("first", successor)


def _pending_during(queue, monkeypatch, when, clicks, seen):
    """Wrap the publication barrier of ``when``: once the live row's marker has left memory, before the document
    confirms it, each clicked episode is read and what it answers is appended to ``seen``."""
    from supervisor.continuation_admission import verified_work_episodes

    real = queue.publish_queue_snapshot

    def publish(reason=""):
        if reason == when:
            assert queue.PENDING and not any(row.get("_continuation_prepared") for row in queue.PENDING)
            for clicked in clicks(queue):
                try:
                    seen.append((clicked, verified_work_episodes(queue.DRIVE_ROOT, clicked)))
                except ValueError as exc:
                    seen.append((clicked, getattr(exc, "reason", "")))
        return real(reason=reason)

    monkeypatch.setattr(queue, "publish_queue_snapshot", publish)


def test_a_family_is_admitted_only_when_the_published_queue_confirms_it(tmp_path, monkeypatch):
    """First admission: the marker leaves the live row before the last publication confirms, so memory is ahead."""
    from supervisor.continuation_admission import admit_continuation, verified_work_episodes
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE, _interrupted

    text = "Draw the coastline near the old harbor."
    queue, _state, _workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, "first", title=None, origin_message_ref=_origin(text), origin_message_text=text)
    window = []
    _pending_during(queue, monkeypatch, "owner_continue_committed",
                    lambda q: ["first", *(str(row["id"]) for row in q.PENDING)], window)
    ack = admit_continuation("first", action_nonce=NONCE)
    assert ack["ok"], ack
    successor = ack["successor_task_id"]
    assert window == [("first", "continuation_pending"), (successor, "continuation_pending")]
    for clicked in ("first", successor):
        assert verified_work_episodes(tmp_path, clicked) == ("first", successor)


def test_a_same_nonce_replay_is_pending_until_its_own_publication_confirms(tmp_path, monkeypatch):
    from supervisor.continuation_admission import admit_continuation, verified_work_episodes
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE, _interrupted

    text = "Draw the coastline near the old harbor."
    queue, _state, _workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, "first", title=None, origin_message_ref=_origin(text), origin_message_text=text)
    persist = queue.persist_queue_snapshot
    monkeypatch.setattr(queue, "persist_queue_snapshot",
                        lambda reason="": False if reason == "owner_continue_committed" else persist(reason=reason))
    failed = admit_continuation("first", action_nonce=NONCE)  # the result row is written, the last publication is not
    assert failed["ok"] is False and failed["error"] == "queue_snapshot_persist_failed"
    successor = failed["successor_task_id"]
    monkeypatch.setattr(queue, "persist_queue_snapshot", persist)
    window = []
    _pending_during(queue, monkeypatch, "owner_continue_binding_recovered", lambda q: ["first", successor], window)
    replay = admit_continuation("first", action_nonce=NONCE)
    assert replay["ok"] is True and replay["replay"] is True and replay["successor_task_id"] == successor
    assert window == [("first", "continuation_pending"), (successor, "continuation_pending")]
    for clicked in ("first", successor):
        assert verified_work_episodes(tmp_path, clicked) == ("first", successor)


def test_a_confirmed_admission_stands_beside_a_predecessor_mark_that_never_landed(tmp_path, monkeypatch):
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import verified_work_episodes

    text = "Draw the coastline near the old harbor."
    successor, _workers = _family(tmp_path, monkeypatch, origin_message_ref=_origin(text), origin_message_text=text)
    _patch(tmp_path, "first", continued_by={**load_task_result(tmp_path, "first")["continued_by"], "state": "bound"})
    for clicked in ("first", successor):
        assert verified_work_episodes(tmp_path, clicked) == ("first", successor)
    _no_model_call(monkeypatch, "a confirmed family's first episode is named from its own opening")
    calls = _model(monkeypatch, "Old harbor map")
    status, payload = _convert(tmp_path, task_id=successor)
    assert status == 200 and calls == [text], payload


def test_a_trusted_claim_names_an_api_continue_whose_receipt_is_missing_but_caller_metadata_names_nothing(
        tmp_path, monkeypatch):
    from ouroboros.task_results import write_task_result

    text = "Draw the coastline near the old harbor."
    successor, _workers = _family(tmp_path, monkeypatch, origin_message_ref=_origin(text), origin_message_text=text)
    receipt = {"status": "accepted", "token": "admission"}
    _patch(tmp_path, successor, drop=("continuation_admission",), api_admission=receipt)  # the host receipt is missing
    _no_model_call(monkeypatch, "a Continue its predecessor's own claim names is no origin")
    status, payload = _convert(tmp_path, task_id=successor)
    assert status == 409 and payload["reason_code"] == "continuation_pending", payload
    # A root whose caller wrote Continue metadata naming a predecessor that claimed another successor stays an origin.
    write_task_result(tmp_path, "api-root", "completed", description="Count the street trees.", api_admission=receipt,
                      metadata={"client_surface": {"channel": "api_task"}, "continuation": {"predecessor_task_id": "first"}})
    calls = _model(monkeypatch, "Street tree count")
    status, root = _convert(tmp_path, task_id="api-root")
    assert status == 200 and root["project"]["name"] == "Street tree count", root
    assert calls == [json.dumps({"description": "Count the street trees."})]


def test_a_continue_whose_admission_is_not_recorded_is_pending_not_standalone(tmp_path, monkeypatch):
    from ouroboros.projects_registry import get_project, project_binding_for_task

    text = "Draw the coastline near the old harbor."
    successor, _workers = _family(tmp_path, monkeypatch, origin_message_ref=_origin(text), origin_message_text=text)
    _patch(tmp_path, successor, drop=("continuation_admission",))  # the result row exists, its admission record does not
    _no_model_call(monkeypatch, "a pending Continue's wrapper label is not a subject")
    status, payload = _convert(tmp_path, task_id=successor)
    assert status == 409 and payload["reason_code"] == "continuation_pending", payload
    _sentence_as_written(payload)
    assert "stayed in Main" in payload["error"] and "again in a moment" in payload["error"]
    assert project_binding_for_task(tmp_path, successor) is None and get_project(tmp_path, f"task-{successor}"[:64]) is None
    # An explicit name is the owner's own choice: it never waits for lineage.
    status, named = _convert(tmp_path, task_id=successor, name="Harbor coast")
    assert status == 200 and named["project"]["name"] == "Harbor coast"


def test_an_authored_title_that_begins_with_continue_is_the_name_and_a_wrapper_never_is(tmp_path, monkeypatch):
    from ouroboros.task_results import write_task_result

    # An ordinary root whose owner-authored title happens to start with the word: it is that title, no model call.
    write_task_result(tmp_path, "authored", "completed", title="Continue the breakwater survey")
    _no_model_call(monkeypatch)
    status, payload = _convert(tmp_path, task_id="authored")
    assert status == 200 and payload["project"]["name"] == "Continue the breakwater survey", payload
    write_task_result(tmp_path, "colon", "completed", title="Continue: the harbor survey")  # a human's own title
    status, payload = _convert(tmp_path, task_id="colon")
    assert status == 200 and payload["project"]["name"] == "Continue: the harbor survey", payload
    # A real Continue's wrapper ("Continue: ...") is not read: the family is named from its first episode's opening.
    text = "Survey the northern breakwater."
    successor, _workers = _family(tmp_path, monkeypatch, "root-a", origin_message_ref=_origin(text), origin_message_text=text)
    calls = _model(monkeypatch, "Breakwater survey")
    status, payload = _convert(tmp_path, task_id=successor)
    assert status == 200 and calls == [text] and payload["project"]["name"] == "Breakwater survey", payload


def test_a_family_past_the_verification_bound_is_refused_with_its_own_reason(tmp_path, monkeypatch):
    import supervisor.continuation_admission as admission

    text = "Draw the coastline near the old harbor."
    successor, _workers = _family(tmp_path, monkeypatch, origin_message_ref=_origin(text), origin_message_text=text)
    monkeypatch.setattr(admission, "_WORK_CHAIN_MAX_HOPS", 1)
    _no_model_call(monkeypatch)
    status, payload = _convert(tmp_path, task_id=successor)
    assert status == 409 and payload["reason_code"] == "continuation_family_too_long", payload
    _sentence_as_written(payload)
    status, named = _convert(tmp_path, task_id=successor, name="Harbor coast")
    assert status == 200, named


def test_a_family_of_exactly_the_bound_is_not_too_long(tmp_path, monkeypatch):
    import supervisor.continuation_admission as admission

    text = "Draw the coastline near the old harbor."
    successor, _workers = _family(tmp_path, monkeypatch, origin_message_ref=_origin(text), origin_message_text=text)
    monkeypatch.setattr(admission, "_WORK_CHAIN_MAX_HOPS", 2)
    assert admission.verified_work_episodes(tmp_path, "first") == ("first", successor)
    assert admission.verified_work_episodes(tmp_path, successor) == ("first", successor)
    monkeypatch.setattr(admission, "_WORK_CHAIN_MAX_HOPS", 1)
    with pytest.raises(admission.ContinueRefusal):
        admission.verified_work_episodes(tmp_path, "first")


def test_long_episode_ids_share_one_default_room_and_explicit_ids_are_kept(tmp_path, monkeypatch):
    from ouroboros.project_facts import explicit_project_id_ok
    from ouroboros.project_placement import conversion_destination
    from ouroboros.projects_registry import list_sidebar_projects

    long_id = "long-" + "a" * 43  # 48 characters: its successor id is 66, and ``task-`` + that exceeds a project id
    text = "Draw the coastline near the old harbor."
    successor, _workers = _family(tmp_path, monkeypatch, first=long_id,
                                  origin_message_ref=_origin(text), origin_message_text=text)
    assert len(successor) == 66
    short, short_default = conversion_destination("first", "")
    assert (short, short_default) == ("task-first", True), "the established short default is unchanged"
    derived, derived_default = conversion_destination(successor, "")
    assert derived_default and derived != f"task-{successor}"[:64] and explicit_project_id_ok(derived)
    assert conversion_destination(successor, "")[0] == derived, "the derived id is stable"
    assert conversion_destination("first", "my-room") == ("my-room", False)
    older = f"task-{successor}"[:64]  # what an older browser sent, with no name, for a long task id
    assert conversion_destination(successor, older) == (derived, True), "the truncated id gives way to the whole-id default"
    assert conversion_destination(successor, older, named=True) == (older, False), "beside a name it is the caller's own id"
    calls = _model(monkeypatch, "Old harbor map")
    status, first = _convert(tmp_path, task_id=long_id)  # nothing on the wire but the task
    assert status == 200 and first["project"]["name"] == "Old harbor map", first
    status, joined = _convert(tmp_path, task_id=successor)
    assert status == 200 and joined["adopted"] is True and joined["project"]["id"] == first["project"]["id"], joined
    status, again = _convert(tmp_path, task_id=successor, id=older)
    assert status == 200 and again["project"]["id"] == first["project"]["id"] and calls == [text], again
    assert len(list_sidebar_projects(tmp_path)) == 1


def _two_long_works(tmp_path, text="Sketch the lighthouse."):
    """Two independent works whose long ids agree up to the 64 characters an older browser's id was cut to."""
    from ouroboros.task_results import write_task_result

    north, south = f"{'n' * 60}-north", f"{'n' * 60}-south"
    older = f"task-{north}"[:64]
    assert older == f"task-{south}"[:64]
    for tid in (north, south):
        write_task_result(tmp_path, tid, "completed", origin_message_ref=_origin(text, tid), origin_message_text=text)
    return north, south, older


def test_the_server_default_serves_the_canonical_and_the_deprecated_unnamed_request(tmp_path, monkeypatch):
    from ouroboros.project_placement import conversion_destination
    from ouroboros.projects_registry import list_sidebar_projects, project_binding_for_task
    from ouroboros.task_results import write_task_result

    north, south, older = _two_long_works(tmp_path)
    for tid in ("short-a", "short-b"):
        write_task_result(tmp_path, tid, "completed", origin_message_ref=_origin("Sketch the pier.", tid),
                          origin_message_text="Sketch the pier.")
    _model(monkeypatch, "Lighthouse sketch")
    status, modern = _convert(tmp_path, task_id=north)  # the canonical request: the task and nothing else
    assert status == 200 and modern["project"]["id"] == conversion_destination(north)[0] != older, modern
    status, legacy = _convert(tmp_path, task_id=south, id=older, name="")  # the older unnamed shape
    assert status == 200 and legacy["project"]["id"] == conversion_destination(south)[0], legacy
    assert legacy["project"]["id"] not in {modern["project"]["id"], older}
    assert project_binding_for_task(tmp_path, south)["project_id"] == legacy["project"]["id"]
    status, short_modern = _convert(tmp_path, task_id="short-a")  # short ids keep the established default
    assert status == 200 and short_modern["project"]["id"] == "task-short-a", short_modern
    status, short_legacy = _convert(tmp_path, task_id="short-b", id="task-short-b")
    assert status == 200 and short_legacy["project"]["id"] == "task-short-b", short_legacy
    assert len(list_sidebar_projects(tmp_path)) == 4


def test_an_unrelated_work_never_joins_a_room_on_the_strength_of_the_older_truncated_id(tmp_path, monkeypatch):
    from ouroboros.projects_registry import get_project, list_sidebar_projects, project_binding_for_task

    north, south, older = _two_long_works(tmp_path)
    _model(monkeypatch, "Lighthouse sketch")
    status, own = _convert(tmp_path, task_id=north, id=older, name="Northern room")  # beside a name: the caller's id
    assert status == 200 and own["project"]["id"] == older, own
    status, other = _convert(tmp_path, task_id=south, id=older)  # an unbound, unrelated work, the older unnamed shape
    assert status == 200 and other["adopted"] is False and other["project"]["id"] != older, other
    assert other["project"]["name"] == "Lighthouse sketch" and get_project(tmp_path, older)["name"] == "Northern room"
    assert project_binding_for_task(tmp_path, south)["project_id"] == other["project"]["id"]
    for body in ({}, {"id": older}):  # a bound work keeps its exact binding whichever shape repeats the call
        status, again = _convert(tmp_path, task_id=north, **body)
        assert status == 200 and again["adopted"] is True and again["project"]["id"] == older, again
    assert len(list_sidebar_projects(tmp_path)) == 2


def test_an_explicit_destination_and_its_registered_name_are_not_rewritten(tmp_path, monkeypatch):
    from ouroboros.task_results import write_task_result

    text = "Sketch the lighthouse."
    for tid in ("keep-a", "keep-b"):
        write_task_result(tmp_path, tid, "completed", origin_message_ref=_origin(text, tid), origin_message_text=text)
    _model(monkeypatch, "Lighthouse sketch")
    status, auto = _convert(tmp_path, task_id="keep-a", id="lighthouse")
    assert status == 200 and auto["project"]["id"] == "lighthouse" and auto["project"]["name"] == "Lighthouse sketch"
    status, named = _convert(tmp_path, task_id="keep-a", id="lighthouse", name="Beacon")  # the bound work's own room
    assert status == 200 and named["project"]["id"] == "lighthouse" and named["project"]["name"] == "Beacon", named
    status, other = _convert(tmp_path, task_id="keep-b", id="lighthouse", name="Ignored")  # another work joins, never renames
    assert status == 200 and other["project"]["id"] == "lighthouse" and other["project"]["name"] == "Beacon", other
    status, bad = _convert(tmp_path, task_id="keep-b", id="Not Valid")
    assert status == 400, bad


def test_an_ordinary_legacy_opening_is_restored_by_its_exact_hash_verified_ref(tmp_path, monkeypatch):
    from ouroboros.task_results import write_task_result

    text = "Map the two tributaries and label their source."
    row = {"chat_id": 1, "client_message_id": "legacy-1", "ts": "2026-06-18T00:00:00Z", "text": text}
    dialogue_store.append(tmp_path, "chat", {**row, "direction": "in"})
    write_task_result(tmp_path, "legacy", "completed", origin_message_ref=_origin(text, "legacy-1"))  # no text copy
    calls = _model(monkeypatch, "Tributary map")
    status, payload = _convert(tmp_path, task_id="legacy")
    assert status == 200 and calls == [text], payload
    assert payload["binding"]["source_text"] == text
    # A ref whose row is gone (or whose words changed) is a genuinely missing source: the narrower refusal.
    write_task_result(tmp_path, "gone", "completed", origin_message_ref=_origin("Words that were never stored", "gone"))
    _no_model_call(monkeypatch, "nothing recoverable may be sent")
    status, refused = _convert(tmp_path, task_id="gone")
    assert status == 409 and refused["reason_code"] == "project_name_source_unavailable", refused
    _sentence_as_written(refused)
    assert refused["error"] == "This work couldn't be named automatically, so it stayed in Main."


def _chat_title_message(content, **extra):
    return {"role": "assistant", "content": content, **extra}


@pytest.mark.parametrize("message, usage, expected", [
    (_chat_title_message("Harbor map"), {}, "Harbor map"),
    (_chat_title_message([{"type": "text", "text": "Harbor "}, {"type": "text", "text": "map"}]), {}, "Harbor map"),
    (_chat_title_message([{"type": "thinking", "text": "Let me think"}, {"type": "text", "text": "Harbor map"}]), {}, "Harbor map"),
    (_chat_title_message([{"type": "reasoning", "text": "Only thoughts"}]), {}, ""),
    # Gemini parts carry no type: a truthy ``thought`` is the whole marker, whatever its spelling.
    (_chat_title_message([{"text": "I should pick a short name.", "thought": True}, {"text": "Harbor map"}]), {}, "Harbor map"),
    (_chat_title_message([{"text": "Weighing two names.", "thought": "true"}, {"text": "Harbor map"}]), {}, "Harbor map"),
    (_chat_title_message([{"text": "Only a thought.", "thought": True}]), {}, ""),
    (_chat_title_message([{"text": "Harbor map", "thought": False}]), {}, "Harbor map"),
    (_chat_title_message("", refusal="I can't help with that."), {}, ""),
    (_chat_title_message("I can't help with that.", refusal="I can't help with that."), {}, ""),
    (_chat_title_message("I can't help with that.", finish_reason="content_filter"), {}, ""),
    (_chat_title_message("I can't help with that."), {"response_finish_reason": "refusal"}, ""),
    (_chat_title_message("I can't help with that.", stop_reason="refusal"), {}, ""),
    (_chat_title_message("Half a tit"), {"response_finish_reason": "length"}, ""),
    (_chat_title_message("Harbor map"), {"response_status": "incomplete", "response_finish_reason": "max_output_tokens"}, ""),
    (_chat_title_message("   \n"), {}, ""),
    (None, {}, ""),
])
def test_only_visible_model_text_becomes_a_title(message, usage, expected):
    from ouroboros.project_naming import visible_model_title

    assert visible_model_title(message, usage) == expected


@pytest.mark.parametrize("reply, usage", [
    ({"role": "assistant", "content": "", "refusal": "No."}, {"response_finish_reason": "stop"}),
    ({"role": "assistant", "content": "No.", "finish_reason": "content_filter"}, {}),
    ({"role": "assistant", "content": [{"type": "reasoning", "text": "hidden"}]}, {}),
])
def test_the_shared_light_call_returns_no_title_for_a_refusal(tmp_path, reply, usage):
    from ouroboros import project_naming

    class Client:
        def chat(self, **_kwargs):
            return dict(reply), dict(usage)

    assert project_naming.llm_project_name("Name the harbor map", llm_client=Client(), single_attempt=True) == ""
    assert project_naming.llm_project_name("Name the harbor map", llm_client=Client()) == ""


def test_a_refusing_provider_leaves_the_work_in_main_through_the_gateway(tmp_path, monkeypatch):
    from ouroboros import project_naming
    from ouroboros.projects_registry import project_binding_for_task
    from ouroboros.task_results import write_task_result

    text = "Sketch the lighthouse."
    write_task_result(tmp_path, "refused", "completed", origin_message_ref=_origin(text, "refused"), origin_message_text=text)

    class Client:
        def chat(self, **_kwargs):
            return {"role": "assistant", "content": "I cannot title this.", "refusal": "I cannot title this."}, {}

    real = project_naming.llm_project_name
    monkeypatch.setattr(project_naming, "llm_project_name",
                        lambda *args, **kwargs: real(*args, **{**kwargs, "llm_client": Client()}))
    status, payload = _convert(tmp_path, task_id="refused")
    assert status == 409 and payload["reason_code"] == "project_name_unavailable", payload
    _sentence_as_written(payload)
    assert "Turn into project" in payload["error"], "a retry of the existing button, never a new chat"
    assert project_binding_for_task(tmp_path, "refused") is None


@pytest.mark.parametrize("scenario", list(_LIGHT_PAIRS))
def test_the_gateway_names_with_the_one_pair_the_light_slot_routes_and_the_whole_request(tmp_path, monkeypatch, scenario):
    from ouroboros.projects_registry import project_binding_for_task
    from ouroboros.task_results import write_task_result

    settings, (model, local) = _LIGHT_PAIRS[scenario]
    _light_settings(monkeypatch, settings)
    text = "Sketch the lighthouse.\n" + "A long brief about the north pier.\n" * 200
    assert len(text) > 4000, "a conversion sends the whole input, never the card namer's head view"
    write_task_result(tmp_path, "named", "completed", origin_message_ref=_origin(text, "named"), origin_message_text=text)
    client = _TitleClient()
    _light_client(monkeypatch, client)
    status, payload = _convert(tmp_path, task_id="named")
    assert status == 200 and payload["project"]["name"] == "Harbor map", payload
    [call] = client.calls
    assert (call["model"], call["use_local"], call["model_role"]) == (model, local, "light")
    assert call["messages"][0]["content"].endswith(text), "the full request, not a head"
    assert call["wait_for_resources"] is False, "one send, no owner wait"
    assert project_binding_for_task(tmp_path, "named")["project_id"] == payload["project"]["id"]


def _typed_refusals():
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched, ClaudexorModelError
    from ouroboros.llm_ollama import OllamaUpgradeRequired
    from ouroboros.llm_ollama_guard import UnidentifiedRouteWithheld
    from ouroboros.llm_ollama_wire import OllamaRouteUnsettledError
    from ouroboros.transport_custody import ProviderNotDispatched

    return {
        "a named connection that is off": (ConnectionUnavailable("openai@work", "disabled"), 0.0,
                                           "project_naming_route_unavailable"),
        "a private server awaiting the owner's confirmation": (
            UnidentifiedRouteWithheld("ollama_guard_consent", "The server does not show which program it runs; nothing was sent."),
            0.0, "project_naming_route_confirmation"),
        # An address hold and an old server need different guidance; neither is resolved by confirming.
        "an address held where Ollama was seen before": (
            UnidentifiedRouteWithheld("ollama_guard_held", "Ollama was seen at this address before; nothing was sent."),
            0.0, "project_naming_route_unavailable"),
        "a server too old to prove it keeps the history": (
            OllamaUpgradeRequired("This Ollama is older than 0.12.6; nothing was sent."),
            0.0, "project_naming_route_upgrade"),
        # A discovery that did not finish may settle by itself: no Settings change is the way out.
        "an Ollama discovery that did not finish": (
            OllamaRouteUnsettledError("Discovery did not finish; nothing was sent."), 0.0, "project_name_unavailable"),
        # Refused before upload by this Mac's consent check: only the engine's confirmation changes it.
        "a server engine not confirmed for Light's jobs": (
            ClaudexorModelNotDispatched({"code": "remote_scope_unconfirmed", "message": "Light's job is not confirmed there."},
                                        model_role="light"),
            0.0, "project_naming_route_engine_scope"),
        # The engine proved dispatch.state=not_started, so the account refusal is the route's own and nothing
        # was sent; the same code with an unknown delivery keeps the generic answer.
        "an engine account refusal proven not started": (
            ClaudexorModelNotDispatched({"code": "model_account_unavailable", "message": "No account can serve it."},
                                        model_role="light"),
            0.0, "project_naming_route_unavailable"),
        "an engine request refusal proven not started": (
            ClaudexorModelNotDispatched({"code": "model_request_invalid", "message": "The request was not accepted."},
                                        model_role="light"),
            0.0, "project_name_unavailable"),
        "an engine account refusal of unknown delivery": (
            ClaudexorModelError({"code": "model_account_unavailable", "message": "Delivery is unknown."},
                                model_role="light", unknown=True),
            0.0, "project_name_unavailable"),
        "a route nothing was dispatched on for another reason": (ProviderNotDispatched("the slot is full"), 0.0,
                                                                 "project_name_unavailable"),
        "a provider error": (RuntimeError("503 from the provider"), 0.0, "project_name_unavailable"),
        "an empty answer": (None, 0.0, "project_name_unavailable"),
        "no answer in time": (None, 0.6, "project_name_unavailable"),
    }


@pytest.mark.parametrize("case", list(_typed_refusals()))
def test_only_the_typed_refusal_of_the_route_has_its_own_409_and_every_other_no_title_keeps_the_old_one(
        tmp_path, monkeypatch, case):
    from ouroboros import project_naming
    from ouroboros.project_placement import NAMING_REFUSALS
    from ouroboros.projects_registry import project_binding_for_task
    from ouroboros.task_results import write_task_result

    error, delay, reason = _typed_refusals()[case]
    _light_settings(monkeypatch, _LIGHT_PAIRS["a named Light"][0])
    # An immediate refusal still pays worker startup and request preparation: give it the normal deadline so the
    # typed 409 is what lands, not a timeout. Only the deliberately late answer races a short, synchronized bound.
    monkeypatch.setattr(project_naming, "_naming_async_timeout_sec", lambda: 0.2 if delay else 5.0)
    text = "Sketch the lighthouse."
    write_task_result(tmp_path, "refused", "completed", origin_message_ref=_origin(text, "refused"), origin_message_text=text)
    client = _RefusingClient(error=error, delay=delay)
    _light_client(monkeypatch, client)
    status, payload = _convert(tmp_path, task_id="refused")
    assert status == 409 and payload["reason_code"] == reason and payload["error"] == NAMING_REFUSALS[reason], payload
    assert len(client.calls) == 1, "one request, never a retry on another route"
    assert project_binding_for_task(tmp_path, "refused") is None


def _name_async(monkeypatch, client, *, timeout_sec):
    """One inline naming request over ``client``; returns ``(title, outcome, outcome as the worker left it after it ended)``.

    ``asyncio.run`` waits for the worker thread when it closes the loop, so the last value is read after the thread
    that outlived a timed-out wait has finished."""
    from ouroboros import project_naming

    _light_settings(monkeypatch, _LIGHT_PAIRS["a named Light"][0])
    outcome: dict = {}

    async def run():
        title = await project_naming.llm_project_name_async(
            "Name the harbor map", llm_client=client, timeout_sec=timeout_sec, outcome=outcome)
        return title, dict(outcome)

    title, at_return = asyncio.run(run())
    return title, at_return, dict(outcome)


def test_a_typed_refusal_that_arrives_before_the_wait_ends_is_reported_and_one_after_it_is_not(monkeypatch):
    """``wait_for`` stops waiting, not the worker thread: a refusal the thread raises after the wait gave up must not
    reach the dict the gateway reads (the 409 for that press is the timeout's, ``project_name_unavailable``)."""
    from ouroboros.llm_attempt import ConnectionUnavailable

    refusal = ConnectionUnavailable("openai@work", "disabled")
    assert _name_async(monkeypatch, _RefusingClient(error=refusal), timeout_sec=5) == (
        "", {"route_unavailable": True}, {"route_unavailable": True})
    late = _RefusingClient(error=refusal, delay=0.6)
    assert _name_async(monkeypatch, late, timeout_sec=0.2) == ("", {}, {}), "no terminal before the timeout: nothing is published"
    assert len(late.calls) == 1, "the worker did run on to its refusal after the wait ended"
    answered = _name_async(monkeypatch, _RefusingClient(content="Harbor map"), timeout_sec=5)
    assert answered == ("Harbor map", {}, {}), "a title carries no route fact"


def test_naming_stops_when_the_selected_route_cannot_be_read(monkeypatch):
    from ouroboros import llm_routing, project_naming

    _light_settings(monkeypatch, _LIGHT_PAIRS["a named Light"][0])
    client = _RefusingClient(content="Harbor map")

    def broken(model, *args, **kwargs):
        raise RuntimeError("the route view could not be read")

    monkeypatch.setattr(llm_routing, "resolve_target", broken)
    outcome: dict = {}
    assert project_naming.llm_project_name("Name the harbor map", llm_client=client, outcome=outcome) == ""
    assert client.calls == [] and outcome == {}


def test_a_connection_moved_since_selection_refuses_the_naming_call_before_any_send(monkeypatch):
    """The route selects a model and its connection together; a Settings save that moves the connection's endpoint
    between selection and dispatch must refuse before anything is sent, never pair the captured model with a new host."""
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import expect_connection, target_connection_identity

    _light_settings(monkeypatch, _LIGHT_PAIRS["a named Light"][0])
    model = _LIGHT_PAIRS["a named Light"][1][0]
    client = LLMClient()
    selected = client._resolve_remote_target(model)
    identity = target_connection_identity(selected)
    sent = []

    def capture(target, *_args, **_kwargs):
        sent.append(target)
        return {"role": "assistant", "content": "Harbor map"}, {"response_finish_reason": "stop"}

    monkeypatch.setattr(client, "_chat_remote", capture)
    with expect_connection(model, identity):
        client.chat(messages=[{"role": "user", "content": "Name the harbor map"}], model=model, use_local=False)
    assert sent and target_connection_identity(sent[0]) == identity, "the target sent is the one checked"

    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://after.invalid/v1")
    with expect_connection(model, identity):
        with pytest.raises(ConnectionUnavailable):
            client._resolve_remote_target(model)
    assert len(sent) == 1, "nothing sent on a connection that moved since selection"


def test_naming_binds_the_connection_it_selected_to_the_target_the_dispatch_seam_returns(monkeypatch):
    """The naming call captures one connection identity beside its route and hands it to the normal dispatch seam;
    the target that seam resolves and sends is the one checked against that identity, never a later third reading."""
    import contextlib

    from ouroboros import llm_routing, project_naming
    from ouroboros.llm import LLMClient
    from ouroboros.llm_routing import target_connection_identity

    _light_settings(monkeypatch, _LIGHT_PAIRS["a named Light"][0])
    model = _LIGHT_PAIRS["a named Light"][1][0]
    client = LLMClient()
    sent = []

    def capture(target, *_args, **_kwargs):
        sent.append(target)
        return {"role": "assistant", "content": "Harbor map"}, {"response_finish_reason": "stop"}

    monkeypatch.setattr(client, "_chat_remote", capture)
    seen = []
    real_expect = llm_routing.expect_connection

    @contextlib.contextmanager
    def spy(bound_model, identity):
        seen.append((bound_model, identity))
        with real_expect(bound_model, identity):
            yield

    monkeypatch.setattr(llm_routing, "expect_connection", spy)
    assert project_naming.llm_project_name("Name the harbor map", llm_client=client) == "Harbor map"
    assert seen and seen[0][0] == model, "the naming call bound the model it selected"
    assert sent and target_connection_identity(sent[0]) == seen[0][1], "the target sent is the one bound"


@pytest.mark.parametrize(("settings", "explicit", "pair"), [
    ("a named Light", True, ("openai-compatible::fictional-light", True)),
    ("an empty Light under a local Main", False, ("fictional-local-main", False)),
])
def test_an_explicit_lane_replaces_the_lane_of_the_pair_and_never_its_model(monkeypatch, settings, explicit, pair):
    from ouroboros import project_naming

    _light_settings(monkeypatch, _LIGHT_PAIRS[settings][0])
    client = _TitleClient()
    assert project_naming.llm_project_name("Name the harbor map", llm_client=client, use_local=explicit) == "Harbor map"
    [call] = client.calls
    assert (call["model"], call["use_local"], call["model_role"]) == (*pair, "light")


def test_the_pair_comes_from_one_reading_of_the_live_route_view_even_if_a_save_lands_between_its_fields(monkeypatch):
    """Light's model and its box are two settings. A Settings save between two reads of them named a model of one
    configuration for the lane of the other (a local model sent remote). Both fields come from one reading of the
    live route view; the view a save replaces afterwards is never asked."""
    from ouroboros import project_naming, route_choice

    before = ({}, {"OUROBOROS_MODEL": "openai::fictional-main", "OUROBOROS_MODEL_LIGHT": "fictional-local-light",
                   "USE_LOCAL_LIGHT": "true"})
    after = ({}, {"OUROBOROS_MODEL": "openai::fictional-main", "OUROBOROS_MODEL_LIGHT": "openai::fictional-saved-light"})
    readings = []

    def view():  # the view as it stands at each reading: the first is the document before the save
        readings.append(1)
        return before if len(readings) == 1 else after

    monkeypatch.setattr(route_choice, "route_settings_view", view)
    assert project_naming._light_naming_route(None) == ("fictional-local-light", True)
    assert readings == [1], "one reading of the view, never one per field"
    monkeypatch.setattr(route_choice, "route_settings_view", lambda: before)  # the same pair travels on the call
    client = _TitleClient()
    assert project_naming.llm_project_name("Name the harbor map", llm_client=client) == "Harbor map"
    [call] = client.calls
    assert (call["model"], call["use_local"], call["model_role"]) == ("fictional-local-light", True, "light")


@pytest.mark.parametrize("first", ["no saved document", "an unreadable document"])
def test_the_pair_of_a_reading_that_serves_no_key_comes_from_the_entry_view_even_if_a_document_appears_after_it(
        monkeypatch, first):
    """The same rule where the live view answers nothing: both fields come from the entry view of the moment of the
    reading, never one from it and one from the document that is saved or repaired between the two reads."""
    from ouroboros import project_naming, route_choice

    _light_settings(monkeypatch, {"OUROBOROS_MODEL": "openai::fictional-main", "OUROBOROS_MODEL_LIGHT": "fictional-local-light",
                                  "USE_LOCAL_LIGHT": "true"})
    saved = ({}, {"OUROBOROS_MODEL": "openai::fictional-main", "OUROBOROS_MODEL_LIGHT": "openai::fictional-saved-light"})
    readings = []

    def view():
        readings.append(1)
        return (route_choice._ABSENT if first == "no saved document" else None) if len(readings) == 1 else saved

    monkeypatch.setattr(route_choice, "route_settings_view", view)
    assert project_naming._light_naming_route(None) == ("fictional-local-light", True)
    assert readings == [1], "one reading of the view, never one per field"


def test_an_inherited_model_keeps_the_light_roles_account_pin_on_the_call(monkeypatch):
    """Synthetic metadata only: no credential is read and no model is asked. The pin belongs to the role the call is
    labelled with (``model_slots.route_binding``), so Light's own pin travels with the model Light inherits."""
    from ouroboros import project_naming
    from ouroboros.model_slots import route_binding

    main = "claudexor::codex=fictional-main-model"
    _light_settings(monkeypatch, {"OUROBOROS_MODEL": main, "OUROBOROS_MODEL_ACCOUNTS": '{"light": "fictional-profile"}'})
    client = _TitleClient()
    assert project_naming.llm_project_name("Name the harbor map", llm_client=client) == "Harbor map"
    [call] = client.calls
    assert (call["model"], call["use_local"], call["model_role"]) == (main, False, "light")
    assert route_binding(call["model"], call["use_local"], call["model_role"]) == (main, False, "fictional-profile")


def test_a_pre_bound_sibling_is_joined_with_its_fresh_folder_and_without_a_name_call(tmp_path, monkeypatch):
    from ouroboros.projects_registry import project_binding_for_task, update_project

    text = "Draw the coastline near the old harbor."
    successor, _workers = _family(tmp_path, monkeypatch, origin_message_ref=_origin(text), origin_message_text=text)
    status, room = _convert(tmp_path, task_id="first", name="Harbor coast")
    assert status == 200
    new_folder = tmp_path / "moved-folder"
    new_folder.mkdir()
    update_project(tmp_path, room["project"]["id"], working_dir=str(new_folder))  # before the click
    _no_model_call(monkeypatch, "a bound sibling's room needs no name")
    status, joined = _convert(tmp_path, task_id=successor)
    assert status == 200 and joined["adopted"] is True, joined
    assert joined["project"]["id"] == room["project"]["id"] and joined["project"]["name"] == "Harbor coast"
    assert project_binding_for_task(tmp_path, successor)["placement_admission"]["project"]["working_dir"] == str(new_folder)


def test_a_sibling_bound_after_preparation_is_joined_under_a_fresh_fence_not_its_old_one(tmp_path, monkeypatch):
    from ouroboros.gateway.projects import _prepare_conversion
    from ouroboros.project_placement import move_task_to_project
    from ouroboros.projects_registry import project_binding_for_task, update_project

    text = "Draw the coastline near the old harbor."
    successor, workers = _family(tmp_path, monkeypatch, origin_message_ref=_origin(text), origin_message_text=text)
    default = f"task-{successor}"
    origin, basis, _name, _reason, _text = _prepare_conversion(tmp_path, successor, default, "", True)
    assert basis["project"] is None  # prepared before any sibling was bound
    status, room = _convert(tmp_path, task_id="first", name="Harbor coast")
    assert status == 200
    old_fence = project_binding_for_task(tmp_path, "first")["placement_admission"]["project"]["working_dir"]
    new_folder = tmp_path / "folder-after-the-sibling-bound"
    new_folder.mkdir()
    update_project(tmp_path, room["project"]["id"], working_dir=str(new_folder))
    outcome = move_task_to_project(tmp_path, successor, default, origin=origin, basis=basis, running=workers.RUNNING,
                                   pending=workers.PENDING, initiated_by="owner", automatic_name=True,
                                   adopt_work_room=True)
    assert outcome["adopted"] is True and outcome["project_id"] == room["project"]["id"]
    admitted = project_binding_for_task(tmp_path, successor)["placement_admission"]["project"]["working_dir"]
    assert admitted == str(new_folder) != old_fence


def test_a_clicked_episode_keeps_its_own_binding_over_a_sibling(tmp_path, monkeypatch):
    text = "Draw the coastline near the old harbor."
    successor, _workers = _family(tmp_path, monkeypatch, origin_message_ref=_origin(text), origin_message_text=text)
    assert _convert(tmp_path, task_id="first", name="Harbor coast")[0] == 200
    status, own = _convert(tmp_path, task_id=successor, id="own-room", name="Own room")
    assert status == 200 and own["project"]["id"] == "own-room"
    _no_model_call(monkeypatch)
    status, again = _convert(tmp_path, task_id=successor)
    assert status == 200 and again["project"]["id"] == "own-room" and again["adopted"] is True, again


@pytest.mark.parametrize("stage", ["deleting", "tombstoned"])
def test_a_deleted_sibling_is_neither_adopted_nor_resurrected(tmp_path, monkeypatch, stage):
    from ouroboros.projects_registry import begin_project_deletion, get_reserved_project, project_binding_for_task

    text = "Draw the coastline near the old harbor."
    successor, _workers = _family(tmp_path, monkeypatch, origin_message_ref=_origin(text), origin_message_text=text)
    status, room = _convert(tmp_path, task_id="first", name="Harbor coast")
    assert status == 200
    room_id = room["project"]["id"]
    begin_project_deletion(tmp_path, room_id)
    if stage == "tombstoned":
        from ouroboros.projects_registry import complete_project_deletion

        complete_project_deletion(tmp_path, room_id)
    before = get_reserved_project(tmp_path, room_id)
    _no_model_call(monkeypatch, "a deleted room is no destination to name")
    status, payload = _convert(tmp_path, task_id=successor)
    assert status == 409 and payload["reason_code"] == "project_routing_fence", payload
    assert project_binding_for_task(tmp_path, successor) is None
    assert get_reserved_project(tmp_path, room_id) == before, "the fence or tombstone is untouched"


def test_ancestry_walks_back_over_proved_hops_only_and_reads_no_other_root(tmp_path, monkeypatch):
    """An account that follows a Continue chain (the paid code-review pool) gets the episode and the roots it
    continues: a proved hop joins them, an unproved one ends the walk, and no unrelated root is ever read. A hop
    that cannot be read ends it the same way; a caller that passes ``gaps`` learns where (RQ2 A7), and a disproved
    hop leaves that list empty."""
    import ouroboros.task_results as task_results
    from supervisor.continuation_admission import continuation_ancestry
    from tests._owner_continue_helpers import _interrupted

    successor, _workers = _family(tmp_path, monkeypatch)
    for index in range(20):
        _interrupted(tmp_path, f"unrelated-{index}", title=None)
    reads, real = [], task_results.load_task_result
    monkeypatch.setattr(task_results, "load_task_result",
                        lambda root, task_id, **kw: reads.append(task_id) or real(root, task_id, **kw))
    assert continuation_ancestry(tmp_path, successor) == (successor, "first")
    assert reads == [successor, "first"], "one stored result an episode, whatever else the store holds"
    assert continuation_ancestry(tmp_path, "first") == ("first",)  # an origin continues nothing
    assert continuation_ancestry(tmp_path, "unrelated-3") == ("unrelated-3",)  # an independent task is fresh
    # The admission the successor recorded must match its predecessor's claim: another nonce proves nothing.
    admission = real(tmp_path, successor)["continuation_admission"]
    _patch(tmp_path, successor, continuation_admission={
        **admission, "binding": {**admission["binding"], "action_nonce": "another-press"}})
    assert continuation_ancestry(tmp_path, successor) == (successor,)
    # An older successor that recorded no admission is joined by its predecessor's hash-bound claim alone,
    # and only while that claim names it.
    _patch(tmp_path, successor, drop=("continuation_admission",),
           metadata={"continuation": {"predecessor_task_id": "first"}})
    assert continuation_ancestry(tmp_path, successor) == (successor, "first")
    claim = real(tmp_path, "first")["continued_by"]
    # The placement bound on a family is not this walk's: it follows every proved hop and ends on a cycle.
    monkeypatch.setattr("supervisor.continuation_admission._WORK_CHAIN_MAX_HOPS", 1)
    _patch(tmp_path, "first", metadata={"continuation": {"predecessor_task_id": successor}})
    assert continuation_ancestry(tmp_path, successor) == (successor, "first")
    # A claim that was only prepared (its admission never recorded anywhere) is no link.
    _patch(tmp_path, "first", continued_by={**claim, "state": "bound"})
    assert continuation_ancestry(tmp_path, successor) == (successor,)
    # A receipt kept under the episode's metadata takes part in the proof: matching joins, another nonce does not.
    _patch(tmp_path, successor, metadata={"continuation": {"predecessor_task_id": "first", "admission": admission}})
    assert continuation_ancestry(tmp_path, successor) == (successor, "first")
    _patch(tmp_path, successor, metadata={"continuation": {"predecessor_task_id": "first", "admission": {
        **admission, "binding": {**admission["binding"], "action_nonce": "another-press"}}}})
    _patch(tmp_path, "first", continued_by=claim)
    assert continuation_ancestry(tmp_path, successor) == (successor,)
    _patch(tmp_path, successor, metadata={"continuation": {"predecessor_task_id": "first"}})
    _patch(tmp_path, "first", continued_by={**claim, "binding_sha256": "tampered"})
    assert continuation_ancestry(tmp_path, successor) == (successor,)
    gaps: list = []
    assert continuation_ancestry(tmp_path, successor, gaps) == (successor,) and gaps == [], "a disproved hop is no gap"
    _patch(tmp_path, "first", continued_by=claim)
    assert continuation_ancestry(tmp_path, successor, gaps) == (successor, "first") and gaps == []
    monkeypatch.setattr(task_results, "load_task_result", lambda root, task_id, **kw: (
        (_ for _ in ()).throw(OSError("result unreadable")) if task_id == "first" else real(root, task_id, **kw)))
    assert continuation_ancestry(tmp_path, successor) == (successor,)  # the answer is the same either way
    assert continuation_ancestry(tmp_path, successor, gaps) == (successor,) and gaps == [successor]


def test_a_delegated_child_continues_nothing_and_is_no_lineage_gap(tmp_path):
    """A child's own row answers its account with itself alone; a child row that names a continuation and an
    unreadable row still leave the gap a reader must see."""
    import ouroboros.task_results as task_results
    from ouroboros.task_results import write_task_result
    from supervisor.continuation_admission import continuation_ancestry

    write_task_result(tmp_path, "child-1", "running", chat_id=7)
    _patch(tmp_path, "child-1", parent_task_id="root-1")
    gaps: list = []
    assert continuation_ancestry(tmp_path, "child-1", gaps) == ("child-1",) and gaps == []
    _patch(tmp_path, "child-1", metadata={"continuation": {"predecessor_task_id": "root-0"}})
    assert continuation_ancestry(tmp_path, "child-1", gaps) == ("child-1",) and gaps == ["child-1"]
    gaps.clear()
    real = task_results.load_task_result
    try:
        task_results.load_task_result = lambda *a, **kw: (_ for _ in ()).throw(OSError("unreadable"))
        assert continuation_ancestry(tmp_path, "child-1", gaps) == ("child-1",) and gaps == ["child-1"]
    finally:
        task_results.load_task_result = real


def test_a_typed_refusal_at_capture_sends_nothing_even_to_a_handed_stub(monkeypatch):
    """A selected Light whose connection cannot serve refuses at capture (``resolve_target``), before any send: the
    handed stub is never asked and the conversion's outcome records the route as unavailable."""
    from ouroboros import project_naming
    from tests._project_conversion_shared import _TitleClient, _light_settings

    _light_settings(monkeypatch, {"OUROBOROS_MODEL": "openai::fictional-main", "OPENAI_API_KEY": "fixture",
                                  "OUROBOROS_MODEL_LIGHT": "openai@ghost::fictional-light"})
    client = _TitleClient()
    outcome: dict = {}
    assert project_naming.llm_project_name("Name the harbor map", llm_client=client, outcome=outcome) == ""
    assert client.calls == [] and outcome == {"route_unavailable": True}