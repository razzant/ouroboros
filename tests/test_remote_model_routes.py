"""Main on another computer has one home, its route ``claudexor@<name>::<source>=<model>``, and one resolver
(``provider_models.parse_model_route`` → ``llm_routing.resolve_target`` → the Claudexor gateway of that engine).
Every reader of Main's route (directly, as Light "as Main", or through a role's account) gets the remote route and
either reaches that computer or refuses typed; nothing runs it with this Mac's own accounts instead."""

from __future__ import annotations

import pathlib
import re

import pytest

REMOTE = "claudexor@build-box::codex=gpt-6"
ROW = {"name": "build-box", "ssh_host": "build.invalid", "trusted": True}
REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture
def document(monkeypatch):
    doc = {"OUROBOROS_MODEL": REMOTE, "OUROBOROS_MODEL_LIGHT": "", "USE_LOCAL_MAIN": "",
           "OUROBOROS_ENGINE_CONNECTIONS": [dict(ROW)]}
    from ouroboros import model_slots, route_choice

    reader = lambda key, default=None: doc.get(key, default)  # noqa: E731
    monkeypatch.setattr(model_slots, "runtime_setting", reader)
    monkeypatch.setattr(route_choice, "runtime_setting", reader, raising=False)
    return doc


def test_the_route_is_valid_and_names_its_engine():
    from ouroboros.provider_models import claudexor_engine, parse_claudexor_model, parse_model_route

    route = parse_model_route(REMOTE)
    assert route.valid and route.kind == "claudexor" and route.connection == "build-box"
    assert claudexor_engine(REMOTE) == "build-box" and parse_claudexor_model(REMOTE) == ("codex", "gpt-6")


def test_every_main_reader_gets_the_remote_route(document):
    from ouroboros.model_slots import _main_model, get_light_model
    from ouroboros.route_choice import following_route

    assert _main_model() == REMOTE
    assert get_light_model() == REMOTE  # an empty Light is Main (ui_translation, project_naming, presence_runner)
    for role in ("main", "light", "consciousness"):
        assert following_route(role, read=document.get) == (REMOTE, False)


def test_one_resolver_sends_to_that_engine_or_refuses_typed():
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target

    target = resolve_target(REMOTE, {"OUROBOROS_ENGINE_CONNECTIONS": [dict(ROW)]})
    assert (target["provider"], target["connection"], target["source"]) == ("claudexor", "build-box", "codex")
    for rows in ([], [{**ROW, "name": "other"}]):  # an unknown computer: typed, never this Mac's engine
        with pytest.raises(ConnectionUnavailable):
            resolve_target(REMOTE, {"OUROBOROS_ENGINE_CONNECTIONS": rows})


def test_the_account_readers_take_the_remote_route_and_refuse_an_unreadable_one_typed(document):
    from ouroboros.capability_evidence import model_account_options
    from ouroboros.llm_attempt import ConnectionUnavailable

    options = model_account_options(REMOTE, role="main", settings=document)
    assert options["source_id"] == "codex"
    with pytest.raises(ConnectionUnavailable):
        model_account_options("claudexor@::codex=", role="main", settings=document)


_RAW = re.compile(r"""(startswith|removeprefix)\(\s*["']claudexor(::|@)|\[len\(\s*["']claudexor|["']claudexor::["']\s*\)\s*\]""")


def test_no_module_parses_a_claudexor_route_beside_provider_models():
    """The grammar lives in ``provider_models``; any other module asks it (a raw prefix test or slice would read
    ``claudexor@build-box::`` as no subscription at all, or as one of this Mac's)."""
    offenders = []
    for path in sorted((REPO / "ouroboros").rglob("*.py")):
        if path.name == "provider_models.py":
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if _RAW.search(line):
                offenders.append(f"{path.relative_to(REPO)}:{number}: {line.strip()}")
    assert offenders == []


def test_a_pin_of_another_computers_account_is_refused_typed_never_turned_into_auto():
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, model_role_option

    doc = {"OUROBOROS_MODEL": "claudexor::codex=gpt-6", MODEL_ACCOUNTS_KEY: '{"main": "mac-pro"}',
           MODEL_CONTEXT_WINDOWS_KEY: '{"main": 200000}'}
    assert model_role_option(MODEL_ACCOUNTS_KEY, "main", settings=doc, model="claudexor::codex=gpt-6") == "mac-pro"
    with pytest.raises(ConnectionUnavailable) as refused:
        model_role_option(MODEL_ACCOUNTS_KEY, "main", settings=doc, model=REMOTE)
    assert refused.value.reason == "account_pinned_on_another_engine"
    assert model_role_option(MODEL_CONTEXT_WINDOWS_KEY, "main", settings=doc, model=REMOTE) == 0  # unknown there


def test_a_missing_or_blank_light_or_supervisor_keeps_its_pin_on_the_engine_it_follows():
    """An empty Light or Supervisor slot, missing or blank, is Main's route (``route_choice.following_route``), so its
    authored account binds on Main's engine instead of reading the shipped Light; another engine's pin still refuses."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option

    for light in ({}, {"OUROBOROS_MODEL_LIGHT": ""}):
        doc = {"OUROBOROS_MODEL": REMOTE, MODEL_ACCOUNTS_KEY: '{"light": "box-light"}', **light}
        for role in ("light", "safety"):
            assert model_role_option(MODEL_ACCOUNTS_KEY, role, settings=doc, model=REMOTE) == "box-light", (light, role)
        main_only = {**doc, MODEL_ACCOUNTS_KEY: '{"main": "box-main"}'}
        assert model_role_option(MODEL_ACCOUNTS_KEY, "safety", settings=main_only, model=REMOTE) == "box-main"
        with pytest.raises(ConnectionUnavailable) as refused:
            model_role_option(MODEL_ACCOUNTS_KEY, "light", settings=doc, model="claudexor::codex=gpt-6")
        assert refused.value.reason == "account_pinned_on_another_engine"
