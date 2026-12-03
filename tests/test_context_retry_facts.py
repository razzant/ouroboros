"""The retry after a size refusal that stated no number, at the real loop's own HTTP sends: its facts row (#4207) and a
request nothing can shorten. That first retry's tellings and whole Map (#4321) are the stand's own
(``test_context_refusal_passes.test_first_contact_preference_reaches_the_next_real_chat_request``)."""
import json

import pytest

from ouroboros import context_fit, loop_model_call, loop_round_limits
from tests._first_contact import ANSWER, _episode, _run
from tests.system_e2e.harness import ScriptedStubModel, StubHttpError

ROOMS, PAGES = 4, 30


class Numberless(ScriptedStubModel):
    """Accepts the first Main request, refuses the next without a number, then refuses what ``holds`` does not hold."""

    def __init__(self, proof, accepted, holds):
        super().__init__([{"tool": "read_file", "arguments": {"path": proof}}], final_answer=ANSWER)
        self.window_tokens, self.accepted, self.holds, self.main = 0, accepted, holds, []
        original = self._server.RequestHandlerClass

        class Handler(original):
            def _send(self, payload, *, stream=False, status=200):
                if status == 400:
                    payload = {"error": {"code": "context_length_exceeded", "type": "invalid_request_error",
                                         "message": "Your input exceeds the context window of this model."}}
                super()._send(payload, stream=stream, status=status)

        self._server.RequestHandlerClass = Handler

    def _completion(self, body):
        raw = context_fit.bounded_prompt_tokens_for_payload(body, 0)
        if body.get("tools"):
            text = json.dumps(body["messages"], ensure_ascii=False)
            turn = len(self.main) - self.accepted
            refused = turn == 0 or turn > 0 and not self.holds(self.main, raw)
            self.main.append({"raw": raw, "status": 400 if refused else 200, "map": "## Body map\\n" in text, "parts": "## Body map (parts and addresses)" in text,
                              "tellings": text.count("settled mock topic"), "pages": text.count("The whole page of topic"),
                              "owner": text.count("OWNER-WORDS"), "facts": text.count("[CONTEXT_FACTS]")})
            if refused:
                raise StubHttpError(400, "refused")
        result = super()._completion(body)
        result["usage"].update(prompt_tokens=raw, total_tokens=raw + 5)
        return result


def _lay_pages(drive, pages):
    """``pages`` short authored pages, each with its own telling, in a few other rooms."""
    from ouroboros.chronicle_lead import LEAD_RULE_VERSION
    from ouroboros.chronicle_store import ChronicleStore
    from tests import _turn_shapes as shapes

    records = []
    for room in range(8101, 8101 + ROOMS):
        ids = shapes.append_rows(drive, shapes._rows(room, pages, "paged"))
        for index, row in enumerate(ids):
            name = f"{room}-{index}"
            records.append({**shapes._page(room, [row], f"Room {room} settled mock topic {name}.\n\n"
                f"The whole page of topic {name}: " + "what was settled and why it matters. " * 50),
                "metadata": {"lead_rule": LEAD_RULE_VERSION}})
            records[-1]["covers"]["stream_span"] = [index, index]
    published = ChronicleStore(drive).publish(records)
    assert published.ok, published


def _live(tmp_path, monkeypatch, *, pages, accepted, holds):
    from types import SimpleNamespace
    from ouroboros import context
    from ouroboros.memory import Memory
    from ouroboros.tool_policy import initial_tool_schemas

    proof = tmp_path / "repo" / "proof.txt"
    with Numberless(str(proof), accepted, holds) as server:
        seed = _episode(tmp_path, monkeypatch, server)
        proof.write_text("PROOF " * 400, encoding="utf-8")
        if pages:
            _lay_pages(seed.drive, pages)
        seed.task["text"] = "OWNER-WORDS: read the proof file."
        repo = seed.tools._ctx.repo_dir
        env = SimpleNamespace(repo_dir=repo, drive_root=seed.drive, repo_path=lambda p: repo / p,
                              drive_path=lambda p: seed.drive / p)
        seed.plan = seed.tools._ctx.context_fit_plan = context.build_context_fit_plan(
            env, Memory(drive_root=seed.drive, repo_dir=repo), seed.task, lambda: "", ctx=seed.tools._ctx,
            preferred_mode="max", tool_schemas=initial_tool_schemas(seed.tools, context_mode="max"), tool_registry=seed.tools)
        text, _usage, _trace = _run(seed)
    print(json.dumps(server.main))
    return server.main, str(text)


@pytest.mark.parametrize("priced", [True, False], ids=["priced", "facts-unpriced-control"])
def test_the_retry_pays_its_own_facts_row_out_of_memory(tmp_path, monkeypatch, priced):
    """#4207: the accepted size sizes the refusal's goal. The facts row the retry appends is inside it, so the first
    retry fits a provider that holds exactly that goal; the control without its price sends one request more."""
    if not priced:
        measure = loop_round_limits._measure_trial_candidate
        monkeypatch.setattr(loop_round_limits, "_measure_trial_candidate", lambda *a, facts_cost=False, **kw: (
            (measure(*a, **kw), 0) if facts_cost else measure(*a, **kw)))

    def holds(main, raw):  # the accepted size less its return-after-fold eighth, and the estimators' own rounding
        return raw <= main[0]["raw"] - main[0]["raw"] // 8 + 64

    main, _text = _live(tmp_path, monkeypatch, pages=PAGES, accepted=1, holds=holds)
    assert [row["status"] for row in main[:3]] == [200, 400, 200 if priced else 400], main
    assert (len(main) == 3) is priced
    assert main[2]["tellings"] == ROOMS * PAGES and main[2]["map"] and 0 < main[2]["pages"] < ROOMS * PAGES
    assert main[2]["facts"] > main[1]["facts"] and all(row["owner"] for row in main)


def test_a_request_nothing_can_shorten_enough_is_never_sent_twice_unchanged(tmp_path, monkeypatch):
    """The neighbour: no memory to fold and a provider that holds nothing. Each send is smaller than the one it follows,
    the passes earn at most one each (no directly required handbook here, so no book yield), and the work ends by itself."""
    main, _text = _live(tmp_path, monkeypatch, pages=0, accepted=1, holds=lambda main, raw: False)
    refused = [row["raw"] for row in main[1:]]
    assert main[0]["status"] == 200 and all(row["status"] == 400 for row in main[1:])
    # The refused request, then one smaller retry for each pass that changed it.
    assert refused == sorted(set(refused), reverse=True) and len(refused) == 1 + len(loop_model_call.REFUSAL_PASSES), refused
    assert all(row["owner"] for row in main)


@pytest.mark.parametrize("fresh_chars,walks", [(2_000, 1), (6_000, 2)], ids=["already-paid", "larger-refresh"])
def test_address_steps_and_memory_share_the_refused_input_bound(tmp_path, monkeypatch, fresh_chars, walks):
    """Both address receipts price a 4,000-character facts row. Memory pays only what the final refresh still costs."""
    from types import SimpleNamespace
    from ouroboros import context_source_view, loop, loop_model_call
    from tests.test_context_economy_window import _facts_priced_floor

    # The same directly required book is present throughout. Memory receives its allowance once.
    book = 600
    monkeypatch.setattr("ouroboros.context_measurement.required_book_addition", lambda plan, mode: book)
    floor = _facts_priced_floor(tmp_path, monkeypatch, None)
    ctx, slack = floor.ctx, 1_000
    ctx.drive_root = tmp_path
    initial = ctx.context_fit_plan
    ctx.messages.extend({"role": "user", "content": name * 8_000} for name in ("A", "B"))
    fit = loop._measure_round_main_fit(ctx, automatic_pass_used=False)
    bound = floor.current - slack - 1_200
    # Both memory walks start from the live rows sealed by the address passes.
    price = context_fit.estimate_context_prompt_tokens
    floor.walk(lambda saving, room: price(ctx.messages, ctx.tool_schemas) - saving - room)
    receipts = []
    address_costs, memory_costs = [], []

    def refresh(trial):
        chars, costs = (4_000, address_costs) if trial.context_fit_plan is initial else (fresh_chars, memory_costs)
        before = price(trial.messages, trial.tool_schemas)
        trial.messages.append({"role": "user", "content": "F" * chars})
        costs.append(price(trial.messages, trial.tool_schemas) - before)

    def address(messages, request, *, rung, measure_candidate, **kwargs):
        # Stand in only for choosing the rows. Price and publish both changes through the real pass.
        smaller = messages[:-1]
        before, after = measure_candidate(messages), measure_candidate(smaller)
        receipts.append((rung, before, after))
        return smaller, SimpleNamespace(status="applied", reclaimed_tokens=before - after,
                                        selected_unit_ids=(), checkpoint_ref=None)

    monkeypatch.setattr("ouroboros.loop_messages.append_context_facts", refresh)
    monkeypatch.setattr(context_source_view, "emergency_address_view", address)
    target = fit.measurement.estimated_input_tokens - bound + book
    assert loop_model_call._apply_refusal_pass(ctx, loop_model_call.REFUSAL_PASSES[0], fit, target, slack)
    host, body = receipts
    assert (host[0], body[0]) == ("host_copies", "bodies") and host[2] == body[1]
    assert len(floor.seen) == walks
    growth = memory_costs[0] - address_costs[-1]
    assert floor.seen == ([slack, slack + growth] if growth > 0 else [slack])
    sent = loop_round_limits._measure_trial_candidate(ctx, list(ctx.messages))
    assert sent.measurement.estimated_input_tokens == bound + min(0, growth)
