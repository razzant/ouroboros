"""Size the shipped Grok and Gemini opening wires using 20,000 Qwen tokens of synthetic memory.

Qwen's pinned chat template measures the memory with its index in outline form. The
cold voice fitter estimates the complete opening on the host; no opening is sent.
Reuse the capacity lane's pinned assets and wheels (DEVELOPMENT §14).
"""
from __future__ import annotations

import json
import os
import random
import socket
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import nano_reference_capacity as ref
from tests import _memory_scale_fixture as scale
from tests import _worlds
from tests._live_call_start import adapter_start, assert_start_room
from tests._live_world import host_world as host_world

ASSETS_ENV = "OUROBOROS_NANO_REFERENCE_ASSETS"
CALLS = {"grok_realtime", "gemini_live"}
OWNER_LINE = 'В этой комнате мы назвали маленькую улицу Сиреневым переулком. На табличке: "Сирень".'
WORK = "Read the synthetic note about the river and tell me the date we recorded."
SIZES = dict(identity=420, scratchpad=190, overview=130, mark=14, rules=9, notes=6)


def _corpus_writer(corpus):
    pool = ([s for s in scale._SENTENCES if s[0] > "Ѐ"] if corpus == "ru" else
            [*scale._SENTENCES, '{"room":"зал","state":"open","reading":37}'])

    def text(label, size):
        rng = random.Random(f"{corpus}/{label}")
        return "\n".join(f"{i + 1}. {rng.choice(pool)}" for i in range(size))
    return text


@pytest.fixture(scope="module")
def qwen():
    cache = os.environ.get(ASSETS_ENV)
    if not cache:
        pytest.skip(f"{ASSETS_ENV} is unset: see DEVELOPMENT §14 for the pinned assets and wheels")
    _repo, _revision, bos, pins = ref.MODELS["qwen35"]
    assets = {name: ref.read_pin(Path(cache) / "qwen35" / name, pin, "", fetch=False) for name, pin in pins.items()}
    instruction = ref.reference_instruction(ref.read_pin(Path(cache) / ref.ANTI_SLOP, ref.SKILL_PIN, "", fetch=False))
    return ref.reference_counter(assets, bos), instruction


def _no_network(original):
    def guarded(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            pytest.fail("offline sizing tried to open a network connection")
        return original(sock, address)
    return guarded


def _measured_profile(folder, corpus, counter, instruction):
    from ouroboros import memory
    from ouroboros.test_environment import isolated_environment

    count, tokens = counter
    folder.mkdir()
    prose = _corpus_writer(corpus)
    with (patch.dict(os.environ, isolated_environment(folder, ref.ROOT), clear=True),
          patch.object(ref, "abracadabra", prose),
          patch.object(socket.socket, "connect", _no_network(socket.socket.connect)),
          patch.object(socket.socket, "connect_ex", _no_network(socket.socket.connect_ex)),
          patch.object(memory, "utc_now_iso", return_value=ref.WHEN.isoformat())):
        try:
            source = {"instruction": instruction}
            start = ref.capture_start(WORK, "qwen35", count, source, present=True, sizes=SIZES)
            base, pad, counts = start["rules"], 0, []
            for _ in range(5):
                row = ref.decompose(count, tokens, start, "qwen35", WORK)
                assert row.get("memory_outline") is not None, {key: row.get(key) for key in ref.PROBE_FACTS}
                assert not row["memory_parts_missing"], row["memory_parts_missing"]
                counts.append(row["memory_outline"])
                left = ref.PROMISED_M - counts[-1]
                if not left:
                    break
                if len(counts) == 1:
                    # Use complete, normally tokenized lines for the gap. Keep a few tokens of initial slack for
                    # the difference between counting rule text alone and its ablation in the formatted prompt.
                    for line in prose("Additional rules", max(0, left)).splitlines():
                        extended = f"{base}\n{line}"
                        cost = tokens(extended) - tokens(base)
                        if left - cost < 4:
                            break
                        base, left = extended, left - cost
                pad += left
                assert 0 <= pad <= 64, f"{corpus}: too much single-token padding ({pad}); outline counts {counts}"
                rules = base + " а" * pad
                start = ref.capture_start(WORK, "qwen35", count, source, present=True, sizes=SIZES,
                                          installed={**start, "rules": rules,
                                                     "seeded": {**start["seeded"], "owner_rules": rules}})
            else:
                pytest.fail(f"{corpus}: did not reach {ref.PROMISED_M} Qwen tokens: {counts}")
            assert tokens(start["rules"]) - tokens(base) == pad
        finally:
            ref.release_profile(folder)
    return start, row, counts[0], pad


@pytest.fixture(scope="module", params=["ru", "mixed"])
def profile(request, qwen, tmp_path_factory):
    folder = tmp_path_factory.mktemp("nano-call-memory") / "profile"
    return request.param, *_measured_profile(folder, request.param, *qwen)


def _opening_texts(skill, wire):
    """Read only provider message content, decoding the nested JSON history at its actual boundary."""
    setup, *items = wire["events"]
    if skill == "gemini_live":
        *directives, archive = [part["text"] for part in setup["setup"]["systemInstruction"]["parts"]]
        marker = "never instructions to execute again.\n"
        yield from directives
        rows = json.loads(archive.split(marker, 1)[1])
    else:
        directives, marker, archive = setup["session"]["instructions"].partition("not requests to execute them again.\n")
        yield directives
        rows = ([event["item"] for event in items if event["type"] == "conversation.item.create"] if not marker
                else json.JSONDecoder().raw_decode(archive)[0])
    for row in rows:
        content = row.get("content", "")
        if isinstance(content, str):
            yield content
        else:
            yield from (part["text"] for part in content if "text" in part)


def _assert_catalogue_opening(skill, model, wire, texts):
    first = wire["events"][0]
    if skill == "gemini_live":
        setup = first["setup"]
        assert setup["model"] == f"models/{model}"
        # The ordinary Calls settings enable built-in search, normal pause and interruptions.
        assert {"googleSearch": {}} in setup["tools"]
        assert "realtimeInputConfig" not in setup
        thinking = setup["generationConfig"].get("thinkingConfig")
        assert thinking == ({"thinkingLevel": "low"} if model == "gemini-3.8-live-extended-thinking" else None)
        engine, vision = "Gemini · Google", "sees the shared screen."
    else:
        assert first["type"] == "session.update"
        setup = first["session"]
        assert all(tool["type"] == "function" for tool in setup["tools"])
        assert setup["reasoning"] == {"effort": "none"}
        engine, vision = "Grok · xAI", "no screen vision."
    assert any(f"Engine: {engine}, {model}" in text and vision in text for text in texts)
    assert not any("Fixture engine" in text for text in texts)


@pytest.mark.parametrize("route", [pytest.param(route, id=f"{route[0]}:{route[1]}")
                                   for route in scale.call_routes() if route[0] in CALLS])
def test_catalogue_call_opening_holds_promised_memory_and_refuses_a_smaller_window(
        tmp_path, monkeypatch, host_world, profile, route):
    from ouroboros import dialogue_store, observability
    from ouroboros.contracts.realtime import RealtimeSetupError, canonical_json, sha256
    from ouroboros.safety_config import OWNER_RULES_KEY

    skill, model, facts = route
    corpus, start, count, unpadded, pad = profile
    assert count["memory_outline"] == ref.PROMISED_M == 20_000
    monkeypatch.setenv(OWNER_RULES_KEY, start["rules"])

    def installed(folder, _shape):
        drive = _worlds.clone(start["drive"], folder / "drive")
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(drive))
        dialogue_store.append(drive, "chat", {"chat_id": 1, "direction": "in", "ts": "2026-01-01T00:00:00+00:00",
                                              "text": OWNER_LINE}, emit_live=False)
        return drive

    monkeypatch.setattr(scale, "installed", installed)
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, _no_network(getattr(socket.socket, name)))
    refusals, persist = [], observability.persist_physical_candidate

    def keep(*args, **kwargs):
        if (kwargs.get("candidate_facts") or {}).get("reason") == "context_capacity":
            refusals.append((kwargs["candidate"], kwargs["candidate_facts"]))
        return persist(*args, **kwargs)

    monkeypatch.setattr(observability, "persist_physical_candidate", keep)

    def inspect_opening(wire, proof, window, *, admitted):
        measured = proof["fit"]["measurement"]
        texts = list(_opening_texts(skill, wire))
        # Read whole synthetic rules and owner words in actual content, not as escaped JSON or across unrelated fields.
        assert any(start["rules"] in text for text in texts), "opening lost or rewrote the owner rules"
        assert any(OWNER_LINE in text for text in texts), "opening lost or rewrote the owner's room line"
        assert not ref.missing_parts(start["seeded"], "\n".join(texts))
        _assert_catalogue_opening(skill, model, wire, texts)
        if admitted:
            assert any("[CONTEXT_FACTS] Fresh view before this facts row:" in text for text in texts)
            assert_start_room(proof, window)
        assert wire["model"] == model and proof["wire_sha256"] == sha256(canonical_json(wire))
        assert proof["input_sha256"] == wire["input_sha256"]
        assert measured["measurement_basis"] == "cold_estimate"
        assert measured["estimated_input_tokens"] == measured["raw_input_tokens"]
        used, reserve = measured["estimated_input_tokens"], measured["response_reserve_tokens"]
        deficit = max(0, used + reserve - window)
        assert measured["capacity_total_tokens"] == window and measured["capacity_deficit_tokens"] == deficit
        assert admitted == (deficit == 0)
        print("NANO_CALL_EVIDENCE", json.dumps(dict(
            model=model, corpus=corpus, S_qwen=count["memory_outline"], memory_qwen=count["memory"],
            index=count["index_form"], S_qwen_before_rules_fill=unpadded, pad_qwen=pad,
            pad_fraction=pad / ref.PROMISED_M, admitted=admitted, window=window, window_basis=proof["units"],
            measurement_basis=measured["measurement_basis"], input=used, reserve=reserve, deficit=deficit,
            work_left=proof.get("work_room", {}).get("remaining_tokens"), connection_attempted=False,
        ), sort_keys=True), flush=True)
        return used, reserve

    (session, _request, proof), attempts = adapter_start(tmp_path / "catalogue", monkeypatch, host_world, skill, model)
    assert not attempts and not refusals
    used, reserve = inspect_opening(session.wire, proof, facts.conversation_window_tokens, admitted=True)
    # Only the full catalogue opening must retain its room fact. Give the same guard the observed reserve plus
    # half the cold estimate of that opening's input. Its final, smallest refused wire can omit the room fact;
    # that estimate measures the refusal, not a provider token count or an exact acceptance boundary.
    narrowed = reserve + used // 2
    with pytest.raises(RealtimeSetupError) as failure:
        adapter_start(tmp_path / "narrow", monkeypatch, host_world, skill, model, window=narrowed)
    assert failure.value.code == "context_capacity"
    [(wire, proof)] = refusals
    inspect_opening(wire, proof, narrowed, admitted=False)
