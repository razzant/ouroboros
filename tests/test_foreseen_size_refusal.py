"""A size Claude Code has just refused is not sent again. Its refusal names no number, but its largest input is known.
Before a refusal the provider is asked: an estimate never cuts a read I chose (owner 2A). After one, nothing goes out for
the rest of the round, in any view of the work, that is more than an ordinary round's room above that input; what lies
closer still does, because some of those were answered."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import capability_evidence as ce, loop_model_call as lmc
from ouroboros.context_anchor import REFUSED_MODELS_KEY
from ouroboros.context_measurement import estimate_context_prompt_tokens
from tests import test_max_return as loop_world, test_nano_overflow_recovery as nano
from tests.test_context_refusal_passes import _fit as _measured
from tests.test_loop_compaction import _candidate_request, _ctx, _fit

work, long_work = loop_world.work, nano.long_work  # the whole loop on a task whose own start is real
CLAUDE = "claudexor::claude=opus"
LIMIT, ROOM = 1_000_000, 32_768


def _told(*models, this="exec:1"):
    """The round's shared list of the models that refused it, as an earlier entry into it left it."""
    return {"execution_id": this.partition(":")[0], REFUSED_MODELS_KEY: {"round": this, "models": list(models)}}


def test_a_refused_model_gets_nothing_a_round_above_its_limit_in_that_round_on_any_of_its_routes(tmp_path):
    """Before a refusal the limit refuses nothing. After one it holds without a stated window, past the leave to outgrow the
    estimate, and on the route a retry was bound anew to; a login that stated a smaller window is held to that one. Another
    entry into the same round reads the same refusal. The next round and another model are asked again."""
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.loop_model_call import _presend_context_fit
    from ouroboros.server_window import SOURCE_PROVIDER_METADATA

    ctx = _ctx(tmp_path)
    plan = ctx.context_fit_plan
    plan.model, plan.provider = CLAUDE, "claudexor"

    def admits(tokens, route="route-a", capacity=None, **facts):
        plan.route_fp = route
        request = _candidate_request(_fit(), size=tokens * 4)
        with _presend_context_fit(ctx) as admit:
            return admit(replace(request, prompt_tokens_bounded_estimate=tokens, physical_context=replace(
                request.physical_context, route_fp=route, capacity_total_tokens=capacity,
                **{"measurement_basis": "fresh_model_usage", **facts})))

    assert admits(1_200_000)
    ctx.accumulated_usage.update(_told(CLAUDE))
    ctx.past_estimate = "route-a"
    assert not admits(1_200_000) and not admits(LIMIT + ROOM + 1) and admits(LIMIT + ROOM)
    assert admits(1_200_000, measurement_basis="cold_estimate")  # no count supports that number: the provider is asked
    assert not admits(1_200_000, capacity=1_057_344) and admits(LIMIT + ROOM, capacity=1_057_344)  # beside a stated window
    assert not admits(1_200_000, route="another-login")
    small = WindowRecord("route-a", declared=(WindowLimit(200_000, "input_output", SOURCE_PROVIDER_METADATA),))
    assert not admits(200_001 + ROOM, window_record=small) and admits(200_000 + ROOM, window_record=small)
    ctx = replace(ctx, past_estimate=None)  # the round entered once more
    assert not admits(1_200_000)
    ctx.round_idx = 2
    assert admits(1_200_000)
    ctx.round_idx, plan.model = 1, "another-model"
    assert admits(1_200_000)


def test_a_smaller_window_my_human_set_is_the_limit_where_the_provider_stated_none():
    from ouroboros.context_anchor import unsaid_limit
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.server_window import SOURCE_PROVIDER_METADATA

    def limit(provider="claudexor", model=CLAUDE, **windows):
        rows = {"set": ce.SOURCE_USER_SETTING, "confirmed": ce.SOURCE_OWNER_ACK, "stated": SOURCE_PROVIDER_METADATA}
        return unsaid_limit(SimpleNamespace(provider=provider, model=model), WindowRecord("route-a", declared=tuple(
            WindowLimit(tokens, "input_output", rows[name]) for name, tokens in windows.items())))

    assert limit() == limit(set=2_000_000) == limit(confirmed=2_000_000) == LIMIT  # never a larger one
    assert limit(set=200_000) == limit(confirmed=200_000) == limit(set=300_000, confirmed=200_000) == 200_000
    assert limit(set=200_000, stated=500_000) == 500_000  # its own word
    assert limit("openai", "gpt", set=200_000) == 0


@pytest.mark.parametrize("counted, window, sized", [
    (190_000, None, False), (LIMIT - ROOM - 1, None, False), (LIMIT - ROOM, None, True), (190_000, 200_000, True)])
def test_a_count_far_below_the_assumed_limit_measures_nothing_unless_its_login_stated_the_window(counted, window, sized):
    """A reply had begun and nobody stated the window: 190,000 beside an assumed million means a window nobody here knows. The
    refusal stays of unknown size, as one without counts."""
    fit = _measured(counted, accepted=None)
    vars(fit.measurement).update(window_record=None, measurement_basis="anchored", measurement_density=1.0)
    ctx = SimpleNamespace(active_context_mode="max", round_idx=1, context_fit_plan=SimpleNamespace(provider="claudexor", model=CLAUDE),
                          accumulated_usage={**_told(), "_last_llm_provider_answer": {"size": {
                              "source": "typed", "requested": counted, "reply": 3_000, "launch_window": window or 0}}})
    failed = SimpleNamespace(prompt_tokens_bounded_estimate=counted, estimated_input_tokens=counted, predicted_free_tokens=None)
    assert (lmc._refusal_target(ctx, fit, failed)[0] is not None) is sized


@pytest.mark.parametrize("size", [296_000, 335_000, 420_000])
def test_a_retry_sized_by_a_forecast_is_no_smaller_than_one_sized_by_a_refusal_of_that_request(size):
    """A stated 300,000: the admission frame already leaves 65,536 for the reply. The retry is counted from the limit, so that
    frame is not taken off a second time beside the room an estimate needs. A limit of 200,000 leaves the smaller frame."""
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.server_window import SOURCE_PROVIDER_METADATA

    def retry(size, window, *, forecast, frame=0, basis="anchored"):
        fit = _measured(size, accepted=None)
        fit.measurement.window_record = WindowRecord("route-a", declared=(WindowLimit(window, "input_output", SOURCE_PROVIDER_METADATA),))
        fit.measurement.measurement_basis, fit.measurement.measurement_density = basis, 1.0
        ctx = SimpleNamespace(accumulated_usage=_told(*[CLAUDE] * forecast), active_context_mode="max", round_idx=1,
                              context_fit_plan=SimpleNamespace(provider="claudexor", model=CLAUDE))
        failed = SimpleNamespace(prompt_tokens_bounded_estimate=size, estimated_input_tokens=size, predicted_slack_tokens=0,
                                 predicted_free_tokens=(frame or window - 65_536) - size if forecast else None)
        target, _slack = lmc._refusal_target(ctx, fit, failed)
        assert ctx.accumulated_usage[REFUSED_MODELS_KEY] == {"round": "exec:1", "models": [CLAUDE]}
        return None if target is None else size - target

    refused = retry(size, 300_000, forecast=False)  # an estimate just below the limit was refused at the limit
    assert refused == min(size, 300_000) - ROOM - 37_500 <= retry(size, 300_000, forecast=True)
    assert retry(300_000 - ROOM, 300_000, forecast=False) == 300_000 - 2 * ROOM - 37_500
    assert retry(299_999 - ROOM, 300_000, forecast=False) is None  # the window may be a smaller one nobody stated
    assert retry(size, 300_000, forecast=False, basis="cold_estimate") is None
    assert retry(size, 300_000, forecast=True) == 300_000 - ROOM - 37_500
    assert retry(size, 300_000, forecast=True, frame=300_000) == 300_000 - ROOM - 37_500  # ``over_refused_limit``'s own
    assert retry(size, 200_000, forecast=True) == 200_000 - 65_536


def test_a_chosen_read_yields_to_a_forecast_only_where_this_rounds_refusal_leaves_no_doubt(monkeypatch):
    """The passes are spent and a read I chose still stands. A forecast is asked, once. After a refusal of this model in this
    round, one more than an ordinary round above its limit is that refusal over again: the read's own steps open."""
    from ouroboros import context_source_view, window_learning

    monkeypatch.setattr(context_source_view, "chosen_read_units", lambda *_a, **_k: {"a-chosen-read"})
    monkeypatch.setattr(window_learning, "read_room", lambda *_a: 0)

    def next_step(size, *refused):
        fit = _measured(size, accepted=None)
        vars(fit.measurement).update(window_record=None, route_fp="route-a", required_book_tokens=0, measurement_density=1.0, round_id="r")
        ctx = SimpleNamespace(messages=[], past_estimate=None, round_idx=1, accumulated_usage=_told(*refused),
                              context_fit_plan=SimpleNamespace(provider="claudexor", model=CLAUDE))
        failed = SimpleNamespace(predicted_free_tokens=-1, estimated_input_tokens=size)
        return window_learning.past_estimate(ctx, failed, fit, None)

    assert next_step(LIMIT + ROOM + 1) == next_step(LIMIT + ROOM, CLAUDE) == window_learning.ASKED
    assert next_step(LIMIT + ROOM + 1, CLAUDE) == window_learning.HEARD


@pytest.fixture
def limited(long_work, tmp_path, monkeypatch):
    """``limited(limit, window)``: the work's model refuses without a number what is over ``limit``, which this host knows of it
    where ``known``; ``window`` 0 states none. Every request it answers is counted as this host estimates it. The evidence
    is this work's own: a refusal tells a later start what its model holds."""
    from ouroboros import response_limits

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path / "evidence")
    sizes = []

    def begin(limit, *, known, window, words=0):
        monkeypatch.setattr(response_limits, "preparation_limit", lambda model, _local: limit if known and model == "primary" else 0)
        work = long_work.begin(window, words=words)
        work.tokens = lambda kwargs: estimate_context_prompt_tokens(
            kwargs["messages"], kwargs["tools"], provider="openrouter", reasoning_effort="medium")
        return work

    def turn(size, _kwargs):
        sizes.append(size)
        if size > 300_000:
            nano._too_long()

    return SimpleNamespace(begin=begin, turn=turn, sizes=sizes)


KNOWN = pytest.mark.parametrize("known", [True, False], ids=["its-limit-is-known", "any-other-model"])


@KNOWN
def test_reads_i_chose_yield_to_a_refusal_and_to_no_estimate(limited, known):
    """A stated 300,000 that hold the reply too: this host stops at 234,464. The requests at 295,000 and 360,000 are asked whole,
    once each, whatever is known of the model's limit. The second is refused: the reads it carried go to their addresses and
    the round goes on without another refusal."""
    work = limited.begin(300_000, known=known, window=300_000)
    sent = work.live(limited.turn, *work.readings(5), loop_world.DONE)
    over = [size for size in limited.sizes if size > 300_000]
    assert any(234_464 < size <= 300_000 for size in limited.sizes) and len(over) == 1, limited.sizes
    assert {row.mode for row in sent} <= {"max", "low"} and work.lines == []
    assert any(nano._whole(row, 4) == [0, 1, 2, 3] for row in sent)  # none had gone before a refusal
    assert nano._whole(sent[-1], 5)[-1:] == [4]


@KNOWN
def test_after_one_refusal_without_a_number_nothing_far_above_the_known_limit_goes_out_in_that_round(limited, known):
    """Nothing states a window, so a request over 300,000 goes out and is refused. My human's words fill most of it and
    stay, so the first step leaves it too long. That is not asked: the retry is the one inside the limit. Of any other model
    it is asked, and refused again."""
    work = limited.begin(300_000, known=known, window=0, words=200_000)
    sent = work.live(limited.turn, *work.readings(1), loop_world.DONE)
    over = [size > 300_000 for size in limited.sizes]
    assert any(over) and not over[-1] and any(map(all, zip(over, over[1:]))) is not known, limited.sizes
    assert all("word " * 200_000 in row.text for row in sent)


@pytest.mark.parametrize("counted", [True, False], ids=["counted-before", "never-counted"])
def test_a_later_entry_into_the_round_still_knows_what_was_refused_in_it(limited, monkeypatch, counted):
    """My human's words alone stand far above the limit. The provider refuses them once. The round's last step
    then enters it again in Nano, and that request is held back before its bytes: the refusal lies with the round, in
    whatever view it was met. Of a model no answer has counted yet the estimate measures nothing: it is asked again."""
    if counted:
        held = lmc.uncounted_after_refusal
        monkeypatch.setattr(lmc, "uncounted_after_refusal", lambda ctx, request: held(ctx, replace(request, physical_context=replace(
            request.physical_context, measurement_basis="fresh_model_usage"))))
    work = limited.begin(300_000, known=True, window=0, words=280_000)
    work.live(limited.turn)
    assert limited.sizes[0] > 300_000 + ROOM and (len(limited.sizes) == 1) is counted, limited.sizes
    assert work.sent[0].mode != "nano" and (not counted or {held.rendered_mode for held in work.refused} == {"nano"})
