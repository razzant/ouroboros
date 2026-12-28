"""The ``/late_result`` return of a skill that provides no Place: only the app's own unmodified built-in release,
only on the reviewed ``message`` row it declares ``late_result: true``, proved for the payload this host loaded and
for the content hash the returning token was issued for. Core names no skill, and a connector keeps its rule (a
Place's message tool and the ``presence`` grant). The bundled ``desktop_agents`` skill is the one such release."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import importlib
import json
import shutil
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import extension_late_result as late
from ouroboros import extension_registry_state as registry
from ouroboros import place_guard, skill_builtin, tool_effects
from ouroboros.contracts.skill_manifest import parse_skill_manifest_text
from ouroboros.extension_registry_state import REVIEWED_DECLARATION
from ouroboros.extension_surface_names import extension_surface_name
from ouroboros.gateway import host_late_result
from ouroboros.gateway.host_service import HostServiceAuthError
from ouroboros.skill_builtin import SHIPPED_IGNORE
from ouroboros.skill_loader import find_skill
from ouroboros.task_results import write_task_result
from ouroboros.tools.tool_context import ToolContext
from tests._safety_fixtures import supervisor as supervisor_fixture

supervisor = supervisor_fixture
REAL_EFFECT_OF = tool_effects.effect_of  # both bound before the Safety fixture stubs them
REAL_CALL_PLACE_FACTS = place_guard.call_place_facts
SKILL = "desktop_agents"
SEND = extension_surface_name(SKILL, "desktop_agent_send")
REPO = Path(__file__).resolve().parents[1]
APP_SKILLS = REPO / "skills"
SID = "0a1b2c3d-0000-4000-8000-000000000000"
LETTER = {"program": "codex", "session_id": SID, "message": "Please check the example build."}


@pytest.fixture(autouse=True)
def _app_skills(monkeypatch):
    """The test session points the app's repo elsewhere; the bundled release is this checkout's own."""
    monkeypatch.setattr(skill_builtin, "bundled_skills_dir", lambda: APP_SKILLS)


def _install(root: Path, bucket: str = "native") -> Path:
    landed = root / "skills" / bucket / SKILL
    shutil.copytree(APP_SKILLS / SKILL, landed, ignore=SHIPPED_IGNORE)
    (landed / ".seed-origin").write_text("source=builtin\n", encoding="utf-8")
    return landed


def _published(monkeypatch, root: Path, short: str = "desktop_agent_send", *, handler=None,
               out_of_process: bool = False, generation: str = "g1") -> dict:
    """One tool of the copy installed under ``root`` as this host publishes it: its registry row and the publication
    it belongs to, read back by the loader's own bound read (``get_tool_with_generation``), which is where a
    dispatched call's descriptor comes from."""
    loaded = find_skill(root, SKILL)
    assert loaded is not None and loaded.manifest is not None
    name = extension_surface_name(SKILL, short)
    raw = {"name": name, "skill": SKILL, "extension_generation": generation, "wants_ctx": True,
           **({"handler": handler} if handler else {}), **({"out_of_process": True} if out_of_process else {})}
    monkeypatch.setitem(registry._tools, name, raw)
    monkeypatch.setitem(registry._extensions, SKILL, registry._ExtensionRegistrations(
        generation_digest=generation, loaded_skill=loaded, content_hash=loaded.content_hash,
        skill_dir=str(Path(loaded.skill_dir).resolve())))
    tool, digest = registry.get_tool_with_generation(name)
    assert digest == generation and tool[REVIEWED_DECLARATION]["extension_generation"] == generation
    return tool


def _row(tool: dict, **changes) -> dict:
    """``tool`` as another manifest row would publish it (a key given as ``None`` is absent)."""
    changed = copy.deepcopy(tool)
    declared = changed[REVIEWED_DECLARATION]["tool"]
    for key, value in changes.items():
        declared.pop(key, None)
        if value is not None:
            declared[key] = value
    return changed


def _payload(tool: dict, **facts) -> dict:
    """``tool`` whose publication names other facts about what was loaded."""
    changed = copy.deepcopy(tool)
    changed[REVIEWED_DECLARATION]["payload"] = {**changed[REVIEWED_DECLARATION]["payload"], **facts}
    return changed


def _plugin(monkeypatch):
    """The bundled skill's own plugin module, under the package name its folder gives it."""
    monkeypatch.syspath_prepend(str(APP_SKILLS))
    sys.modules.pop("desktop_agents.plugin", None)
    return importlib.import_module("desktop_agents.plugin")


def _serving(ctx):
    """The fictional local route whose answered call ran the sending tool (``mint`` records it)."""
    ctx._current_llm_call_meta = {"model": "local-example", "physical_model": "local-example (local)",
                                  "physical_provider": "local", "dispatch_account": "example-local-binding",
                                  "use_local": True, "processing_preference": ""}
    return ctx


def _work(root: Path, task_id: str, status: str = "running", **fields) -> None:
    (root / "state").mkdir(exist_ok=True)
    if not (root / "state" / "state.json").exists():
        (root / "state" / "state.json").write_text("{}", encoding="utf-8")
    write_task_result(root, task_id, status, **{"chat_id": 1, "root_task_id": task_id, **fields})


class _Host:
    """A Host Service whose grant check refuses: the skill holds no ``presence`` grant."""

    def __init__(self, root: Path):
        self.data_dir, self.asked = root, []

    def require_permission(self, skill, token, permission, loaded=None):
        self.asked.append((skill, permission, getattr(loaded, "content_hash", None)))
        raise HostServiceAuthError(f"skill {skill!r} lacks grant {permission!r}")


# -- the reviewed row and the release proof ------------------------------------------------------------------


def test_the_shipped_send_row_is_reviewed_speech_with_its_words_and_address_and_alone_asks_for_answers():
    manifest = parse_skill_manifest_text((APP_SKILLS / SKILL / "SKILL.md").read_text(encoding="utf-8"))
    rows = {row["name"]: row for row in manifest.raw_extra["tools"]}
    # Its facts, exactly; what the row says of the tool in prose is pinned in tests/test_desktop_agents_skill.py.
    assert {key: value for key, value in rows["desktop_agent_send"].items() if key != "description"} == {
        "name": "desktop_agent_send", "effect": "message", "target": ["program", "session_id"], "text": "message",
        "late_result": True, "touches": [{"conversation": "cursor_send_now_for", "effect": "write",
                                          "match": "exact"}]}  # the running turn a letter sent now interrupts
    assert {name: row["effect"] for name, row in rows.items()} == {
        "desktop_agents_list": "read", "desktop_agent_read": "read", "desktop_agent_send": "message",
        "desktop_agent_connect": "write"}
    assert [name for name, row in rows.items() if "late_result" in row] == ["desktop_agent_send"]
    assert not any(isinstance(entry, dict) and entry.get("provides") == "place"
                   for entry in manifest.contributes or ())
    assert "presence" not in manifest.permissions


def test_only_the_exact_bundled_release_in_the_built_in_bucket_is_the_apps_own(tmp_path):
    landed = _install(tmp_path)
    loaded = find_skill(tmp_path, SKILL)
    digest = loaded.content_hash
    assert digest == skill_builtin.bundled_release_digest(APP_SKILLS / SKILL)  # the loader's hash is that release's
    payload = {"location": loaded.location, "content_hash": digest, "skill_dir": str(landed)}
    assert payload["location"] == "native" and skill_builtin.app_release(SKILL, payload)
    refused = {
        "another bucket": {**payload, "location": "external"},
        "a hash of other bytes": {**payload, "content_hash": "0" * 64},
        "no hash": {**payload, "content_hash": ""},
        "no folder": {**payload, "skill_dir": ""},
        "a folder that is not there": {**payload, "skill_dir": str(tmp_path / "missing")},
        "values that are not text": {**payload, "content_hash": None, "skill_dir": landed},
        "no payload": None,
        "a payload that is no mapping": [payload],
    }
    for why, other in refused.items():
        assert not skill_builtin.app_release(SKILL, other), why
    for name in ("telegram", "", None, ".", "..", f"../{SKILL}", f"{SKILL}/lib", str(APP_SKILLS / SKILL)):
        assert not skill_builtin.app_release(name, payload), repr(name)  # a bundled name, never a path or another


def test_an_edited_copy_and_a_folder_with_other_entries_are_not_the_release(tmp_path):
    landed = _install(tmp_path)
    before = find_skill(tmp_path, SKILL).content_hash
    payload = {"location": "native", "content_hash": before, "skill_dir": str(landed)}
    assert skill_builtin.app_release(SKILL, payload)
    cache = landed / "lib" / "__pycache__"
    cache.mkdir()
    (cache / "service.cpython-312.pyc").write_bytes(b"not the app's bytes")
    assert find_skill(tmp_path, SKILL).content_hash == before  # the content identity leaves bytecode out by design
    assert not skill_builtin.app_release(SKILL, payload), "the release proof compares the whole folder"
    shutil.rmtree(cache)
    assert skill_builtin.app_release(SKILL, payload)
    manifest = landed / "SKILL.md"
    manifest.write_text(manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    after = find_skill(tmp_path, SKILL).content_hash
    assert after != before
    assert not skill_builtin.app_release(SKILL, payload), "the hash it was loaded under no longer describes it"
    assert not skill_builtin.app_release(SKILL, {**payload, "content_hash": after}), "an edited copy's own hash"


def test_the_send_is_eligible_only_on_its_reviewed_message_row_of_the_release_this_host_loaded(tmp_path, monkeypatch):
    landed = _install(tmp_path)
    tool = _published(monkeypatch, tmp_path)
    assert tool[REVIEWED_DECLARATION]["payload"] == {
        "location": "native", "content_hash": find_skill(tmp_path, SKILL).content_hash,
        "skill_dir": str(landed.resolve())}
    assert not tool[REVIEWED_DECLARATION]["provides_place"]
    assert late.eligible(SEND, tool, LETTER) and late.eligible(SEND, tool, {})
    declaration = tool[REVIEWED_DECLARATION]
    refused = {
        "a write row": _row(tool, effect="write"),
        "a read row": _row(tool, effect="read"),
        "a row that does not ask": _row(tool, late_result=None),
        "a row that asks in other words": _row(tool, late_result="true"),
        "a publication without what this host loaded": {**tool, REVIEWED_DECLARATION: {
            key: value for key, value in declaration.items() if key != "payload"}},
        "empty payload facts": _payload(tool, location="", content_hash="", skill_dir=""),
        "another bucket": _payload(tool, location="external"),
        "another content hash": _payload(tool, content_hash="0" * 64),
        "another folder": _payload(tool, skill_dir=str(tmp_path)),
        "another generation's declaration": {**tool, "extension_generation": "g2"},
        "another skill's name": {**tool, "skill": "telegram"},
        "no skill name": {**tool, "skill": ""},
        "a descriptor without a bound declaration": {
            key: value for key, value in tool.items() if key != REVIEWED_DECLARATION},
    }
    for why, descriptor in refused.items():
        assert not late.eligible(SEND, descriptor, LETTER), why
    # What a finished call keeps of its declaration still says it was speech, and never earns a return.
    retained = {tool_effects.RETAINED_DECLARATION: tool_effects.retained_declaration(tool)}
    kept = tool_effects.retained_descriptor(retained)
    assert kept is not None and tool_effects.effect_of(SEND, ext_tool=kept, args=LETTER).effect == "message"
    assert not late.eligible(SEND, kept, LETTER)


def test_the_same_bytes_outside_the_built_in_bucket_are_not_the_release_whatever_a_catalog_claims(tmp_path,
                                                                                                  monkeypatch):
    _install(tmp_path, bucket="external")
    tool = _published(monkeypatch, tmp_path)
    assert tool[REVIEWED_DECLARATION]["payload"]["location"] == "external"
    assert not late.eligible(SEND, tool, LETTER)
    claim = _payload(tool, location="native")[REVIEWED_DECLARATION]  # what another process's catalog could carry
    monkeypatch.setitem(registry._tools, SEND, {**registry._tools[SEND], REVIEWED_DECLARATION: claim})
    read, _ = registry.get_tool_with_generation(SEND)
    assert read[REVIEWED_DECLARATION]["payload"]["location"] == "external"  # this host's own capture replaced it
    assert not late.eligible(SEND, read, LETTER)


def test_a_connector_keeps_the_place_message_rule_and_needs_no_release_proof(monkeypatch):
    name = extension_surface_name("example-letters", "send")

    def connector(effect: str = "message", place: bool = True, **row) -> dict:
        return {"name": name, "skill": "example-letters", "extension_generation": "g1", REVIEWED_DECLARATION: {
            "extension_generation": "g1", "provides_place": place,
            "tool": {"name": "send", "effect": effect, "late_result": True, **row}}}

    with monkeypatch.context() as patch:
        patch.setattr(skill_builtin, "app_release", lambda *_: pytest.fail("a Place's row asks for no release proof"))
        assert late.eligible(name, connector(), {})
        assert not late.eligible(name, connector(effect="write"), {}), "a connector's write row never does"
        assert not late.eligible(name, connector(late_result=None), {}), "a row that does not ask"
    assert not late.eligible(name, connector(place=False), {}), "no Place and no app release: nothing"


# -- the return door -----------------------------------------------------------------------------------------


def test_the_return_door_admits_the_loaded_release_for_its_own_hash_and_nothing_else(tmp_path):
    host = _Host(tmp_path)
    with pytest.raises(HostServiceAuthError):
        host_late_result._admit(host, SKILL, {"content_hash": "0" * 64})  # not installed: no exception to the grant
    landed = _install(tmp_path)
    digest = find_skill(tmp_path, SKILL).content_hash
    host_late_result._admit(host, SKILL, {"content_hash": digest})
    assert host.asked[-1] == (SKILL, "presence", digest)  # the grant is asked first, of the skill just read
    for token in ({"content_hash": "0" * 64}, {"content_hash": ""}, {}):
        with pytest.raises(HostServiceAuthError):
            host_late_result._admit(host, SKILL, token)  # a token issued for other bytes, or for none
    with pytest.raises(HostServiceAuthError):
        host_late_result._admit(host, "example-letters", {"content_hash": digest})  # another skill
    manifest = landed / "SKILL.md"
    manifest.write_text(manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    edited = find_skill(tmp_path, SKILL).content_hash
    for token in ({"content_hash": digest}, {"content_hash": edited}):
        with pytest.raises(HostServiceAuthError):
            host_late_result._admit(host, SKILL, token)  # an edited copy, under its old hash and under its own


def test_a_copy_outside_the_built_in_bucket_and_a_built_in_with_a_place_keep_the_grant_rule(tmp_path, monkeypatch):
    from ouroboros import skill_loader

    _install(tmp_path, bucket="external")
    digest = find_skill(tmp_path, SKILL).content_hash
    with pytest.raises(HostServiceAuthError):
        host_late_result._admit(_Host(tmp_path), SKILL, {"content_hash": digest})
    # A built-in that provides a Place is a connector: even its exact release needs the grant.
    place = SimpleNamespace(location="native", content_hash=digest, skill_dir=tmp_path,
                            manifest=SimpleNamespace(contributes=[{"id": "room", "provides": "place"}]))
    monkeypatch.setattr(skill_loader, "find_skill", lambda root, name: place)
    monkeypatch.setattr(skill_builtin, "app_release", lambda *_: True)
    with pytest.raises(HostServiceAuthError):
        host_late_result._admit(_Host(tmp_path), SKILL, {"content_hash": digest})
    place.manifest.contributes = []
    host_late_result._admit(_Host(tmp_path), SKILL, {"content_hash": digest})  # the same double without a Place


def test_a_granted_connector_is_admitted_by_its_grant_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(skill_builtin, "app_release", lambda *_: pytest.fail("a grant needs no release proof"))
    host = SimpleNamespace(data_dir=tmp_path, require_permission=lambda *_args: None)
    host_late_result._admit(host, "example-letters", {"content_hash": "example-build"})


# -- through the dispatcher ----------------------------------------------------------------------------------


def _dispatcher(monkeypatch, minted=None):
    """The real extension dispatcher with only its outside gates answered: liveness, Safety, cost disclosure, pause
    admission. With ``minted`` the reference is recorded, not minted (minting needs a running host task)."""
    from ouroboros import extension_loader, extension_process_runner, owner_pause, safety
    from ouroboros.tools import extension_dispatch

    monkeypatch.setattr(extension_loader, "is_extension_live", lambda *a, **k: True)
    monkeypatch.setattr(extension_dispatch, "_replaced_since_bound", lambda *a: False)
    monkeypatch.setattr(place_guard, "bind_owner_dm_call", lambda *a, **k: None)
    monkeypatch.setattr(safety, "check_safety", lambda *a, **k: (True, ""))
    monkeypatch.setattr(extension_process_runner, "disclose_inprocess_extension_dispatch", lambda *a, **k: None)
    monkeypatch.setattr(owner_pause, "admit_tool_dispatch", lambda *a, **k: None)
    if minted is not None:
        monkeypatch.setattr(late, "mint", lambda ctx, descriptor, **k: minted.append(descriptor["skill"]) or "f" * 32)
    return extension_dispatch


@pytest.mark.parametrize("out_of_process", [False, True])
def test_the_dispatcher_binds_a_reference_only_for_the_loaded_release_on_its_asking_row(tmp_path, monkeypatch,
                                                                                         out_of_process):
    minted, seen, proofs = [], [], []
    dispatch = _dispatcher(monkeypatch, minted)
    proof = skill_builtin.app_release
    monkeypatch.setattr(skill_builtin, "app_release", lambda *args: proofs.append(args[0]) or proof(*args))
    if out_of_process:
        from ouroboros import extension_process_runner

        monkeypatch.setattr(extension_process_runner, "dispatch_extension_tool_subprocess",
                            lambda tool, ctx, args: seen.append(ctx.call_ref) or json.dumps({"late_answer": None}))

    def handler(ctx, **_):
        seen.append(ctx.call_ref)
        return json.dumps({"late_answer": None})

    def call(tool):
        ctx = ToolContext(repo_dir=REPO, drive_root=tmp_path, task_id="t1")
        dispatch._dispatch_extension_tool_result(ctx, SEND, tool, dict(LETTER))

    landed = _install(tmp_path)
    tool = _published(monkeypatch, tmp_path, handler=handler, out_of_process=out_of_process)
    call(tool)
    assert seen == ["f" * 32] and minted == [SKILL]
    assert proofs == [SKILL], "the release is proved once for a dispatch"
    call(_row(tool, late_result=None))  # the row does not ask
    call(_row(tool, effect="write"))  # a row that is not speech
    call(_payload(tool, location="external"))  # loaded from outside the built-in bucket
    (landed / "SKILL.md").write_text((landed / "SKILL.md").read_text(encoding="utf-8") + "\n", encoding="utf-8")
    call(tool)  # the copy was edited after it was loaded
    assert seen == ["f" * 32, "", "", "", ""] and minted == [SKILL]


def test_a_running_works_send_gets_a_reference_bound_to_that_work_its_room_and_this_release(tmp_path, monkeypatch):
    """The whole positive path with only the outside gates answered: the installed release's reviewed ``message`` row
    passes the real eligibility check, the real ``mint`` records the calling work, its root and room with this skill
    and content hash, the handler sees that reference, and the host's readers and return door agree on it. What the
    door does after admission (the room's delivery) is the connectors' unchanged path, tests/test_agent_notes.py."""
    origin, seen = "aabb1234", []
    _work(tmp_path, origin)
    _install(tmp_path)

    def handler(ctx, **_):
        seen.append(ctx.call_ref)
        return json.dumps({"status": "delivered_waiting", "correlation_id": "dag-0123456789ab", "late_answer": None})

    tool = _published(monkeypatch, tmp_path, handler=handler)
    dispatch = _dispatcher(monkeypatch)
    ctx = _serving(ToolContext(repo_dir=REPO, drive_root=tmp_path, task_id=origin, task_lifecycle_bound=True))
    result = dispatch._dispatch_extension_tool_result(ctx, SEND, tool, dict(LETTER))
    ref, = seen
    assert late._REF.fullmatch(ref), "the handler saw the host's reference for this exact send"
    report_id = late._report_id(ref)
    binding = late.binding_for_report(tmp_path, report_id)
    digest = find_skill(tmp_path, SKILL).content_hash
    assert {key: binding[key] for key in ("task_id", "root_task_id", "chat_id", "project_id", "skill",
                                          "content_hash")} == {
        "task_id": origin, "root_task_id": origin, "chat_id": 1, "project_id": "", "skill": SKILL,
        "content_hash": digest}
    receipt = result.meta["inline_late_result"]
    assert (receipt["ref"], receipt["state"]) == (report_id, "none")  # this result held no answer
    assert late.letter_source_state(tmp_path, ref) == ""  # the host would still take a later one
    host_late_result._admit(_Host(tmp_path), SKILL, {"content_hash": digest})  # no ``presence`` grant: the release
    report = late.report_input({"call_ref": ref, "report_id": "dag-0123456789ab", "text": "Green.",
                                "label": "Codex chat 0a1b2c3d, answering Ouroboros letter dag-0123456789ab"})
    door = SimpleNamespace(data_dir=tmp_path, bridge_getter=lambda: None)
    with pytest.raises(late.LateResultWaiting):  # recorded for this skill and hash; its own tool result comes first
        host_late_result._accept(door, SKILL, digest, *report)
    for skill, token_hash in ((SKILL, "0" * 64), ("example-letters", digest)):
        with pytest.raises(late.LateResultUnavailable):
            host_late_result._accept(door, skill, token_hash, *report)
    write_task_result(tmp_path, origin, "cancelled")
    assert late.letter_source_state(tmp_path, ref) == "gone"  # after Stop the same reference returns nothing


@pytest.mark.parametrize("out_of_process", [False, True])
def test_the_send_tools_json_answer_reaches_the_hosts_inline_receipt_on_both_paths(tmp_path, monkeypatch,
                                                                                    out_of_process):
    """Dispatcher → acknowledgement: the skill's own ``_answer`` text is the JSON object the host parses; a bare
    dict (which both paths turn into its ``str``) would leave the receipt unstamped."""
    answer = _plugin(monkeypatch)._answer
    ref = "a" * 32  # the call reference ``mint`` returns (``uuid4().hex``); the receipt names its report id
    report_id = "late-result-" + hashlib.sha256(ref.encode("ascii")).hexdigest()
    dispatch = _dispatcher(monkeypatch, [])
    monkeypatch.setattr(late, "mint", lambda *a, **k: ref)
    body = {"status": "delivered_replied", "correlation_id": "dag-0123456789ab",
            "late_answer": {"report_id": "dag-0123456789ab", "label": "Codex chat 01234567, answering Ouroboros "
                            "letter dag-0123456789ab", "text": "Green."}}
    if out_of_process:
        from ouroboros import extension_process_runner

        monkeypatch.setattr(extension_process_runner, "dispatch_extension_tool_subprocess",
                            lambda tool, ctx, args: answer(body))
    _install(tmp_path)
    tool = _published(monkeypatch, tmp_path, out_of_process=out_of_process)
    facts = {}
    for name, produced in (("json", answer(body)), ("dict", str(body))):
        if out_of_process and name == "dict":
            continue  # the subprocess double above always answers through the skill's own JSON
        ctx = ToolContext(repo_dir=REPO, drive_root=tmp_path, task_id="t1")
        result = dispatch._dispatch_extension_tool_result(
            ctx, SEND, {**tool, "handler": lambda ctx, _p=produced, **_: _p}, dict(LETTER))
        facts[name] = result.meta.get("inline_late_result")
    _, digest, _, _, _ = late.report_input({**body["late_answer"], "call_ref": ref})
    assert facts["json"] == {"ref": report_id, "state": "tool_result", "digest": digest,
                             "producer_sha256": hashlib.sha256(answer(body).encode("utf-8")).hexdigest()}
    if not out_of_process:
        assert not facts["dict"]


@pytest.mark.parametrize("out_of_process", [False, True])
def test_a_refusal_reads_as_a_failed_call_and_a_queued_send_as_a_completed_one(tmp_path, monkeypatch,
                                                                               out_of_process):
    """The host reads a failure only by ``ok: false``: the skill's adapter marks every result that says nothing was
    delivered or changed as asked, and leaves a delivered or queued one as it is."""
    answer = _plugin(monkeypatch)._answer
    dispatch = _dispatcher(monkeypatch, [])
    refused = answer({"status": "session_not_found", "detail": "no open chat with this exact id"})
    queued = answer({"status": "queued_next_turn", "detail": "queued for the chat's next turn",
                     "correlation_id": "dag-0123456789ab", "late_answer": None})
    assert json.loads(refused) == {"ok": False, "status": "session_not_found",
                                   "detail": "no open chat with this exact id"}
    assert "ok" not in json.loads(queued)
    _install(tmp_path)
    tool = _published(monkeypatch, tmp_path, out_of_process=out_of_process)
    seen = {}
    for label, produced in (("refused", refused), ("queued", queued)):
        if out_of_process:
            from ouroboros import extension_process_runner

            monkeypatch.setattr(extension_process_runner, "dispatch_extension_tool_subprocess",
                                lambda tool, ctx, args, _p=produced: _p)
        ctx = ToolContext(repo_dir=REPO, drive_root=tmp_path, task_id="t1")
        result = dispatch._dispatch_extension_tool_result(
            ctx, SEND, {**tool, "handler": lambda ctx, _p=produced, **_: _p}, dict(LETTER))
        seen[label] = (result.status, result.code, (result.meta.get("inline_late_result") or {}).get("state"))
    assert seen == {"refused": ("error", "TOOL_REPORTED_FAILURE", None), "queued": ("ok", "OK", "none")}


# -- the same release installed again --------------------------------------------------------------------------


def test_the_same_release_installed_again_is_another_installation_to_liveness_and_to_adoption(tmp_path, monkeypatch):
    """Uninstalled and installed again, the release is the same bytes in the same folder with the same grants; only
    the installation its publication was loaded from tells the two apart. A warm worker that kept the earlier
    registration would have every fresh call refused by the skill's own admission until it restarted."""
    from ouroboros import extension_liveness as liveness

    _install(tmp_path)
    _published(monkeypatch, tmp_path)
    loaded, bundle = find_skill(tmp_path, SKILL), registry._extensions[SKILL]
    here = {"now": "installation-b"}

    def token(drive_root, name, skill_dir):
        assert (Path(drive_root), name, Path(skill_dir)) == (tmp_path, SKILL, Path(loaded.skill_dir).resolve())
        if isinstance(here["now"], Exception):
            raise here["now"]
        return here["now"]

    monkeypatch.setattr(liveness, "installation_token", token)

    def live() -> bool:
        return liveness._extension_runtime_state(loaded, drive_root=tmp_path, skills=[loaded])["live_loaded"]

    assert live() is True  # a publication whose installation was not proven at load stays what it is
    bundle.installation = "installation-a"
    before = registry.live_extension_fingerprint()
    assert live() is False  # the folder holds another installation now: reconcile and adoption load it again
    for unproven in ("installation-a", "", OSError("the install record cannot be read")):
        here["now"] = unproven  # the same one, or nothing that proves a replacement
        assert live() is True
    bundle.installation = "installation-b"  # as the load from the new installation records it
    assert registry.live_extension_fingerprint() != before  # a worker's adoption sees another generation


# -- the host's readers a letter is held or withdrawn by -------------------------------------------------------


def test_a_letter_without_a_reference_is_read_by_its_works_own_state(tmp_path):
    """A send the host gave no reference (a hidden room, an API or scheduled run) is still tied to its work: Stop,
    failure, interruption and a passed deadline end it, an unreadable work holds it, an ordinary end does not."""
    assert late.letter_source_state(tmp_path) == ""  # no work to ask about
    _work(tmp_path, "aaaa0001")
    assert late.letter_source_state(tmp_path, task_id="aaaa0001") == ""
    assert late.letter_source_state(tmp_path, task_id="aaaa0009") == "held"  # no row: kept, never handed over
    _work(tmp_path, "aaaa0002", chat_id=0)  # a hidden room has no return address and still its own state
    assert late.letter_source_state(tmp_path, task_id="aaaa0002") == ""
    _work(tmp_path, "aaaa0003", task_contract={"deadline_at": "2000-01-01T00:00:00+00:00"})
    assert late.letter_source_state(tmp_path, task_id="aaaa0003") == "gone"
    for number, status in enumerate(("cancelled", "failed", "interrupted"), start=4):
        task_id = f"aaaa000{number}"
        _work(tmp_path, task_id)
        write_task_result(tmp_path, task_id, status)
        assert late.letter_source_state(tmp_path, task_id=task_id) == "gone", status
    _work(tmp_path, "aaaa0007")
    write_task_result(tmp_path, "aaaa0007", "completed", result="Example work finished.",
                      terminal_origin="model_final", outcome_axes={"execution": {"status": "ok"}})
    assert late.letter_source_state(tmp_path, task_id="aaaa0007") == ""  # an ordinary end still takes its answer
    assert late.letter_source_state(tmp_path, ref="not-a-reference") == "gone"
    assert late.letter_source_state(tmp_path, ref="e" * 32) == "gone"  # a reference this host never recorded


def test_letter_checks_read_each_body_once_without_replaying_its_history(tmp_path, monkeypatch):
    from ouroboros import store, task_store

    task = "abcd1122"
    _work(tmp_path, task)
    ref = _reference(tmp_path, task)
    for history in (0, 250):
        if history:
            task_store.put_handoffs(tmp_path, task, "model_waits",
                                    {str(i): {"state": "done", "detail": "a" * 2048} for i in range(history)})
        for reference in ("", ref):
            bodies, ops = [], []
            read, handoffs = store.Txn.body_text, store.Txn.handoff_records
            with monkeypatch.context() as patch:
                patch.setattr(store.Txn, "body_text", lambda txn, tid: bodies.append(tid) or read(txn, tid))
                patch.setattr(store.Txn, "handoff_records", lambda txn, ids: ops.extend(ids) or handoffs(txn, ids))
                assert late.letter_source_state(tmp_path, reference, task) == ""
            assert bodies == [task] and ops == []


@pytest.mark.parametrize("change", ["stop", "transfer", "parent_deadline", "child_deadline", "binding_deadline", "closed"])
def test_grant_rechecks_controls_after_wait_for_unchanged_revisions(tmp_path, monkeypatch, change):
    from ouroboros import cancel_intents, deadline_utils, projects_registry, task_store

    parent, task = "abcd1122", "abcd3344"
    _project_work(tmp_path, parent)
    ref = _reference(tmp_path, parent)
    path = late._binding_path(tmp_path, late._report_id(ref))
    binding = {**json.loads(path.read_text()), "task_id": task}
    now = datetime.now(timezone.utc)
    deadline = {"deadline_at": (now + timedelta(minutes=1)).isoformat()}
    if change == "binding_deadline":
        binding.update(deadline)
    path.write_text(json.dumps(binding))
    if change == "parent_deadline":
        write_task_result(tmp_path, parent, "running", task_contract=deadline)
    _work(tmp_path, task, parent_task_id=parent, root_task_id=parent,
          task_contract=deadline if change == "child_deadline" else {})
    revisions = task_store._control_revisions
    assert late.letter_source_state(tmp_path, ref) == ""

    def waited(root, stamps):
        if not stamps:
            return revisions(root, stamps)
        if change == "transfer":
            # A whole Stop can land after SQLite took its snapshot but before the reader returns.
            prior = revisions(root, stamps)
            monkeypatch.setattr(task_store, "_control_revisions", revisions)
            cancel_intents.request_cancel(root, parent, source="owner")
            cancel_intents.settle_intent(root, parent, outcome=cancel_intents.SETTLED_ALREADY_SETTLED)
            return prior
        if change == "stop":
            cancel_intents.request_cancel(root, parent, source="owner", scope=cancel_intents.SCOPE_CASCADE)
        elif change == "closed":
            projects_registry.update_project(root, "alpha", closed=CLOSED)
        else:
            monkeypatch.setattr(deadline_utils, "utc_now", lambda: now + timedelta(minutes=1))
        bindings, current = revisions(root, stamps)
        assert current == stamps and set(stamps) == {parent, task}
        return bindings, current

    monkeypatch.setattr(task_store, "_control_revisions", waited)
    assert late.letter_source_state(tmp_path, ref) == "gone"


@pytest.mark.parametrize(("carrier", "delayed"), [
    *((name, late) for name in ("binding", "parent", "task", "") for late in (False, True)),
    ("tightened", True), ("extended", True),
])
def test_a_source_deadline_passed_since_its_check_stops_the_watchers_yes(tmp_path, monkeypatch, carrier, delayed):
    """From the plugin's own ``origin`` to the socket: the earliest hard deadline (the call's, an ancestor's
    or the work's own) can pass after the final source read, even when the watcher checked twice."""
    from ouroboros import deadline_utils, store_access

    parent, task = "abcd1122", "abcd3344"
    now = datetime.now(timezone.utc)
    clock = [now]
    first = "parent" if carrier == "extended" else carrier
    due = {name: {"deadline_at": (now + timedelta(minutes=1 if name == first else 60)).isoformat()}
           for name in ("binding", "parent", "task")}
    _project_work(tmp_path, parent)
    ref = _reference(tmp_path, parent)
    path = late._binding_path(tmp_path, late._report_id(ref))
    path.write_text(json.dumps({**json.loads(path.read_text()), "task_id": task, **due["binding"]}))
    write_task_result(tmp_path, parent, "running", task_contract=due["parent"])
    _work(tmp_path, task, parent_task_id=parent, root_task_id=parent, task_contract=due["task"])

    lines, logged, tasks = [], threading.Event(), {}
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OUROBOROS_EXTENSION_PROCESS_CHILD", raising=False)
    _plugin(monkeypatch).register(SimpleNamespace(
        get_runtime_info=lambda: {"data_dir": str(tmp_path)}, get_state_dir=lambda: tmp_path / "skill-state",
        log=lambda level, message, **_: (lines.append(message), logged.set()), register_tool=lambda *_, **__: None,
        register_supervised_task=lambda name, run, **_: tasks.update({name: run})))
    service = tasks["reply_watcher"].__self__  # its listener alone: a whole run would tend other programs' settings
    authority = importlib.import_module("desktop_agents.lib.authority")
    elapsed = [0.0]
    moved = SimpleNamespace(monotonic=lambda: 100.0 + elapsed[0])
    monkeypatch.setattr(authority, "time", moved)
    monkeypatch.setattr(store_access, "time", moved)
    monkeypatch.setattr(service, "admitted", lambda: True)  # no copy is installed here
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: clock[0])
    service._live.set()
    service._open_epoch(service._live)
    letter = service.outbox.begin(program="antigravity", session_id=SID, authority_epoch=service.epoch,
                                  expires_at="2999-01-01T00:00:00+00:00", call_ref=ref)
    request = {"op": "grant", "kind": "sidecar", "protocol": authority.antigravity.SIDECAR_PROTOCOL,
               "epoch": service.epoch, "session_id": SID, "corr_id": letter["corr_id"]}
    reads, committed = [], []
    read, commit = late.current_source, service.outbox.transition

    def counted(root, binding, **kwargs):
        reads.append(binding["task_id"])
        return read(root, binding, **kwargs)

    def after_commit(*args, **kwargs):
        committed.append(commit(*args, **kwargs))
        if carrier in ("extended", "tightened"):
            minutes = 60 if carrier == "extended" else 1
            write_task_result(tmp_path, parent, "running", task_contract={
                "deadline_at": (now + timedelta(minutes=minutes)).isoformat()})
        if delayed:
            elapsed[0] = 2.6
        else:
            clock[0] = now + timedelta(minutes=1)
        return committed[-1]

    def registered(_):
        if delayed and committed:  # the second check has read the work but has not yet returned to the listener
            clock[0] = now + timedelta(minutes=1)
        return True

    monkeypatch.setattr(late, "current_source", counted)
    monkeypatch.setattr(service.outbox, "transition", after_commit)
    monkeypatch.setattr(authority.connect, "sidecar_registered", registered)

    async def ask():
        server = await service._serve_authority()
        service._publish()
        try:
            answer = await asyncio.to_thread(authority.fence.ask, service.state_dir, request)
            assert await asyncio.to_thread(logged.wait, 10)
            return answer
        finally:
            server.close()
            await server.wait_closed()

    answer = asyncio.run(ask())
    assert answer["ok"] is (carrier == "")
    assert reads == [task] * (2 if delayed else 1) and len(committed) == 1 and committed[0]["granted_at"]
    assert service.outbox.get(letter["corr_id"]) == committed[0]  # nothing was written after the grant
    line, = (text for text in lines if text.startswith("desktop grant"))
    assert f"outcome={'gone' if carrier else 'granted'} " in line and ("recheck" in line) is delayed


@pytest.mark.parametrize("during", ["address", "fence", "no_ref_room"])
def test_letter_sees_a_stop_transferred_while_reading_its_controls(tmp_path, monkeypatch, during):
    """The original completion survives Stop. Only followup_stop now proves what happened."""
    from ouroboros import cancel_intents, owner_pause, projects_registry

    task = "abcd1122"
    _project_work(tmp_path, task)
    ref = _reference(tmp_path, task)
    write_task_result(tmp_path, task, "completed", terminal_origin="model_final",
                      outcome_axes={"execution": {"status": "ok"}})
    service = _letters(monkeypatch, tmp_path)
    record = {"origin_task_id": task, "call_ref": "" if during == "no_ref_room" else ref,
              "return_to": service._origin(SimpleNamespace(task_id=task))["return_to"]}
    assert service._source_state(record) == ""
    module, name = {"address": (late, "check_address"), "fence": (owner_pause, "read_fence"),
                    "no_ref_room": (projects_registry, "project_binding_for_task")}[during]
    original = getattr(module, name)
    transferred = []

    def waited(*args, **kwargs):
        answer = original(*args, **kwargs)
        if not transferred:
            transferred.append(True)
            cancel_intents.request_cancel(tmp_path, task, source="owner", allow_settled_target=True)
            cancel_intents.settle_intent(tmp_path, task, outcome=cancel_intents.SETTLED_ALREADY_SETTLED)
        return answer

    monkeypatch.setattr(module, name, waited)
    state = service._source_state(record)
    row = late._read_work(tmp_path, task)
    assert transferred and row["status"] == "completed" and row["followup_stop"]
    assert not cancel_intents.active_intents(tmp_path, strict=True)
    assert state == "gone"


@pytest.mark.parametrize("change", ["close", "stop", "pause", "root", "parent", "task"])
def test_unreferenced_grant_includes_room_wait_in_its_source_check(tmp_path, monkeypatch, change):
    from ouroboros import cancel_intents, deadline_utils, owner_pause, project_admission, projects_registry

    root, parent, task = "abcd1122", "abcd3344", "abcd5566"
    _project_work(tmp_path, root)
    _work(tmp_path, parent, parent_task_id=root, root_task_id=root)
    _work(tmp_path, task, parent_task_id=parent, root_task_id=root)
    now = datetime.now(timezone.utc)
    for name, tid in (("task", task), ("parent", parent), ("root", root)):
        if change == name:
            deadline = (now + timedelta(minutes=1)).isoformat()
            write_task_result(tmp_path, tid, "running", task_contract={"deadline_at": deadline})
    service = _letters(monkeypatch, tmp_path)
    record = {"origin_task_id": task, "return_to": service._origin(SimpleNamespace(task_id=task))["return_to"]}
    assert service._source_state(record) == ""
    read = project_admission.reserved_project_for_chat

    def waited(*args, **kwargs):
        answer = read(*args, **kwargs)
        monkeypatch.setattr(project_admission, "reserved_project_for_chat", read)
        if change == "stop":
            cancel_intents.request_cancel(tmp_path, parent, source="owner")
        elif change == "close":
            projects_registry.update_project(tmp_path, "alpha", closed=CLOSED)
            projects_registry.update_project(tmp_path, "alpha", closed=None)
        elif change == "pause":
            owner_pause.install_fence(tmp_path, root, request_id="pause")
        else:
            monkeypatch.setattr(deadline_utils, "utc_now", lambda: now + timedelta(minutes=1))
        return answer

    monkeypatch.setattr(project_admission, "reserved_project_for_chat", waited)
    assert service._source_state(record) == ("held" if change == "pause" else "gone")


@pytest.mark.parametrize("field", ["owner_pause", "budget_pause"])
def test_interrupted_letter_waits_for_its_live_pause(tmp_path, field):
    from ouroboros.task_store import patch_document

    task = "abcd1122"
    _work(tmp_path, task)
    ref = _reference(tmp_path, task)
    patch_document(tmp_path, task, lambda row: {**row, "status": "interrupted", field: {"state": "paused"}})
    assert late.letter_source_state(tmp_path, ref) == "held"
    assert late.letter_source_state(tmp_path, task_id=task) == "held"
    patch_document(tmp_path, task, lambda row: {**row, field: {}})
    assert late.letter_source_state(tmp_path, ref) == "gone"


def test_main_letter_loses_its_address_on_binding_alone(tmp_path, monkeypatch):
    from ouroboros import store_bindings, task_store

    task = "abcd1122"
    _work(tmp_path, task)
    chat = _project_work(tmp_path, "abcd3344")
    service = _letters(monkeypatch, tmp_path)
    record = {"origin_task_id": task, "return_to": {"chat_id": 1}}
    assert service._source_state(record) == ""
    revisions = task_store._control_revisions

    def move(root, ids):
        if ids:
            monkeypatch.setattr(task_store, "_control_revisions", revisions)
            store_bindings.bind(root, {"task_id": task, "project_id": "alpha", "project_chat_id": chat}, {})
            assert task_store.signatures(root, ids) == ids
        return revisions(root, ids)

    monkeypatch.setattr(task_store, "_control_revisions", move)
    assert service._source_state(record) == "gone"


def test_unreferenced_letter_placement_skips_operation_history(tmp_path, monkeypatch):
    from ouroboros import store, task_store

    parent, task = "abcd1122", "abcd3344"
    _work(tmp_path, parent)
    _work(tmp_path, task, parent_task_id=parent, root_task_id=parent)
    for tid in (parent, task):
        task_store.put_handoffs(tmp_path, tid, "model_waits", {"old": {"state": "done"}})
    service = _letters(monkeypatch, tmp_path)
    record = {"origin_task_id": task, "return_to": {"chat_id": 1}}
    reads, read = [], store.Txn.body_text
    monkeypatch.setattr(store.Txn, "body_text", lambda txn, tid: reads.append(tid) or read(txn, tid))
    monkeypatch.setattr(store.Txn, "handoff_records", lambda *_: pytest.fail("opened operation history"))
    assert service._source_state(record) == ""
    assert reads == [task, parent]
    assert service._source_state({**record, "return_to": {"local": 7}}) == "gone"


def test_letter_checks_do_not_reuse_a_changed_or_unreadable_origin(tmp_path, monkeypatch):
    from ouroboros import cancel_intents, store, task_store

    task = "abcd1122"
    _work(tmp_path, task)
    ref = _reference(tmp_path, task)
    with monkeypatch.context() as patch:
        def busy(*args, **kwargs):
            raise store.StoreBusy("busy")
        patch.setattr(task_store, "_control_revisions", busy)
        assert late.letter_source_state(tmp_path, ref) == "held"
        assert late.letter_source_state(tmp_path, ref, distinguish_busy=True) == "busy"
    path = tmp_path / "state" / "cancel_intents.json"
    path.write_text("{", encoding="utf8")
    assert late.letter_source_state(tmp_path, ref) == "held"
    path.unlink()
    revisions, reads = task_store._control_revisions, []

    def intervening_write(root, ids):
        if ids:
            reads.append(tuple(ids))
            if len(reads) == 1:
                task_store.put_handoffs(root, task, "model_waits", {"new": {"state": "done"}})
        return revisions(root, ids)

    with monkeypatch.context() as patch:
        patch.setattr(task_store, "_control_revisions", intervening_write)
        binding = late.binding_for_report(tmp_path, late._report_id(ref))
        assert late.current_source(tmp_path, binding)[0] == task and reads == []
        service = _letters(monkeypatch, tmp_path)
        service.epoch, service.secret = "test-epoch", "test-secret"
        record = service.outbox.begin(program="antigravity", session_id=SID, authority_epoch=service.epoch,
                                      expires_at="2999-01-01T00:00:00+00:00", call_ref=ref)
        request = {"op": "grant", "kind": "sidecar", "protocol": 2, "epoch": service.epoch,
                   "session_id": SID, "corr_id": record["corr_id"]}
        patch.setattr(importlib.import_module("desktop_agents.lib.connect"), "sidecar_registered", lambda _: True)
        assert service._grant(request, service.secret)["ok"] and reads == [(task,), (task,)]
        assert not service._grant(request, service.secret)["ok"] and len(reads) == 2
        reads.clear()
        with store.acquisition_budget(0):
            assert late.letter_source_state(tmp_path, ref) == "held" and len(reads) == 1

    def stop(*args, **kwargs):
        write_task_result(tmp_path, task, "cancel_requested")
        return {}
    with monkeypatch.context() as patch:
        patch.setattr(cancel_intents, "active_intents", stop)
        assert late.letter_source_state(tmp_path, ref) == "gone"
    assert late.letter_source_state(tmp_path, ref) == "gone"


def test_a_works_room_is_the_hosts_placement_and_a_hidden_or_unreadable_one_is_never_main(tmp_path):
    _work(tmp_path, "bbbb0001")
    assert late.letter_room(tmp_path, "bbbb0001") == {"chat_id": 1, "project_id": "", "incarnation": ""}
    _work(tmp_path, "bbbb0002", chat_id=0)
    _work(tmp_path, "bbbb0003", chat_id=5550001)  # another conversation without a Project
    _work(tmp_path, "bbbb0004", chat_id=0, project_id="unregistered-workspace")  # an API run's scope, not a room
    for hidden in ("bbbb0002", "bbbb0003", "bbbb0004"):
        assert late.letter_room(tmp_path, hidden) == {}
    with pytest.raises(Exception):  # noqa: B017, PT011 - whatever the store says, the caller gets no room from it
        late.letter_room(tmp_path, "bbbb0009")


CLOSED = {"at": "2026-10-01T10:00:00Z", "by": "owner", "note": "Example closure."}


def _project_work(root: Path, task_id: str) -> int:
    """A running work bound to the real Project ``alpha`` (created on first use); its room's chat id."""
    from ouroboros import projects_registry

    if projects_registry.get_project(root, "alpha") is None:
        projects_registry.create_project(root, "alpha", name="Alpha", working_dir="/example", origin="owner_ui")
    chat = projects_registry.get_project(root, "alpha")["chat_id"]
    _work(root, task_id, chat_id=chat, project_id="alpha")
    projects_registry.bind_task_to_project(root, task_id, "alpha", origin={"absent": "system"})
    return chat


def _reference(root: Path, task_id: str) -> str:
    """A call reference recorded at the work's current address, as ``mint`` records one (route and clocks aside)."""
    from ouroboros.utils import atomic_write_json

    chat, project_id, incarnation = late._address(root, task_id, late._read_work(root, task_id))
    ref = uuid.uuid4().hex
    path = late._binding_path(root, late._report_id(ref))
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, {
        "version": late.VERSION, "task_id": task_id, "root_task_id": task_id, "chat_id": chat,
        "project_id": project_id, "incarnation": incarnation, "panic": {}})
    return ref


def _letters(monkeypatch, root: Path):
    """The bundled skill's service over this host's two readers, as its plugin wires them."""
    monkeypatch.setenv("HOME", str(root / "home"))
    monkeypatch.syspath_prepend(str(APP_SKILLS))
    service = importlib.import_module("desktop_agents.lib.service")
    return service.Service(root / "skill-state", room=lambda task_id: late.letter_room(root, task_id),
                           origin=lambda record, **kwargs: late.letter_source_state(
                               root, str(record.get("call_ref") or ""), str(record.get("origin_task_id") or ""), **kwargs))


def test_a_close_and_reopen_between_looks_ends_every_earlier_address_of_its_project(tmp_path):
    """Real registry transitions, the owner's and new work's automatic reopen: a reference recorded before a Close is
    never taken after the Reopen, though the room's routing identity is unchanged; one recorded after it is."""
    from ouroboros import projects_registry

    chat = _project_work(tmp_path, "cccc0001")
    base = projects_registry.get_project(tmp_path, "alpha")["routing_incarnation"]
    assert late.letter_room(tmp_path, "cccc0001") == {"chat_id": chat, "project_id": "alpha", "incarnation": base}
    before = _reference(tmp_path, "cccc0001")
    assert late.letter_source_state(tmp_path, before) == ""
    projects_registry.update_project(tmp_path, "alpha", closed=CLOSED)
    assert late.letter_room(tmp_path, "cccc0001") == {"unavailable": "source room is not open"}
    assert late.letter_source_state(tmp_path, before) == "gone"
    projects_registry.update_project(tmp_path, "alpha", closed=None)  # reopened before the next look
    reopened = projects_registry.get_project(tmp_path, "alpha")
    assert reopened["routing_incarnation"] == base and "closed" not in reopened
    assert late.letter_room(tmp_path, "cccc0001")["incarnation"] == base + "#1"
    assert late.letter_source_state(tmp_path, before) == "gone"
    after = _reference(tmp_path, "cccc0001")
    assert late.letter_source_state(tmp_path, after) == ""
    projects_registry.update_project(tmp_path, "alpha", closed=CLOSED)
    _project_work(tmp_path, "cccc0002")  # accepted new work reopens the room
    assert "closed" not in projects_registry.get_project(tmp_path, "alpha")
    assert late.letter_room(tmp_path, "cccc0001")["incarnation"] == base + "#2"
    assert late.letter_source_state(tmp_path, after) == "gone" and late.letter_source_state(tmp_path, before) == "gone"
    assert late.letter_source_state(tmp_path, _reference(tmp_path, "cccc0002")) == ""


def test_a_project_room_that_cannot_be_proved_holds_and_is_never_no_room(tmp_path, monkeypatch):
    from ouroboros import project_admission, projects_registry

    _project_work(tmp_path, "dddd0001")
    ref = _reference(tmp_path, "dddd0001")
    room = project_admission.reserved_project_for_chat
    monkeypatch.setattr(project_admission, "reserved_project_for_chat",
                        lambda *a, **k: {**room(*a, **k), "closures": "unknown"})  # a malformed count
    with pytest.raises(late.LateResultWaiting):
        late.letter_room(tmp_path, "dddd0001")
    assert late.letter_source_state(tmp_path, ref) == "held"
    monkeypatch.setattr(project_admission, "reserved_project_for_chat", room)
    monkeypatch.setattr(projects_registry, "project_binding_for_task",
                        lambda *a, **k: {"project_id": "alpha", "project_chat_id": 0})  # bound, but no room named
    with pytest.raises(late.LateResultWaiting):
        late.letter_room(tmp_path, "dddd0001")


def test_a_closed_or_unreadable_room_sends_nothing_and_keeps_no_letter_for_a_later_grant(tmp_path, monkeypatch):
    """A letter without a reference is tied to its room by the service alone. A work whose Project closed, or whose
    room cannot be read, is not work without a room: it sends nothing. A letter an earlier version kept in the work's
    own bucket is that work's only while it still has no local room; a reopened Project's earlier letters end."""
    from ouroboros import projects_registry

    service = _letters(monkeypatch, tmp_path)
    monkeypatch.setattr(service, "_target", lambda *a: pytest.fail("no target, setting or queue slot is reached"))
    chat = _project_work(tmp_path, "eeee0001")
    ctx = SimpleNamespace(task_id="eeee0001", current_chat_id=chat, project_id="alpha", call_ref="",
                          task_metadata={"project_name": "Alpha"})
    base = projects_registry.get_project(tmp_path, "alpha")["routing_incarnation"]
    origin = service._origin(ctx)
    assert origin["return_to"] == {"project_id": "alpha", "incarnation": base} and "unavailable" not in origin
    project = {"origin_task_id": "eeee0001", "return_to": origin["return_to"], "call_ref": ""}
    legacy = {**project, "return_to": {"local": "task:eeee0001"}}  # where the earlier version kept such a letter
    assert service._source_state(project) == "" and service._source_state(legacy) == "gone"

    service.epoch, service.secret = "a" * 32, "b" * 64  # no listener or hook process
    expires = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()

    def queue_letter(record):
        letter = service.outbox.begin(program="cursor", session_id=SID, via_hook=True,
                                      authority_epoch=service.epoch, expires_at=expires, **record)
        corr_id = letter["corr_id"]
        assert service.outbox.enqueue_cursor(SID, {"corr_id": corr_id, "epoch": service.epoch,
                                                   "expires_at": time.time() + 3600, "text": "Example letter."})
        return letter, {"op": "grant", "kind": "cursor", "session_id": SID, "epoch": service.epoch,
                        "corr_id": corr_id}

    held, held_request = queue_letter(legacy)

    def unreadable(*args, **kwargs):
        raise OSError("the placement cannot be read")

    with monkeypatch.context() as patch:
        patch.setattr(projects_registry, "project_binding_for_task", unreadable)
        assert service._origin(ctx)["unavailable"] and service._source_state(legacy) == "held"
        assert service._source_state(project) == "held"
        refused = service.send(ctx, **LETTER, wait_sec=0, delivery="next_turn")
        assert refused["status"] == "failed" and "nothing was sent" in refused["detail"]
        assert service._grant(held_request, service.secret)["ok"] is False
        assert service.outbox.get(held["corr_id"]) == held  # unreadability neither grants nor drops it
        assert service.outbox.cursor_slot(SID)["corr_id"] == held["corr_id"]

    assert service._grant(held_request, service.secret)["ok"] is False  # a known Project, never a roomless task
    assert service.outbox.cursor_slot(SID) is None
    old, old_request = queue_letter(project)

    projects_registry.update_project(tmp_path, "alpha", closed=CLOSED)
    closed = service._origin(ctx)
    assert closed["return_to"] == {} and closed["unavailable"] == "source room is not open"
    sent = service.send(ctx, **LETTER, wait_sec=0, delivery="next_turn")
    assert sent["status"] == "failed" and "nothing was sent" in sent["detail"] and "correlation_id" not in sent
    assert service._source_state(project) == "gone" and service._source_state(legacy) == "gone"
    assert service._same_room(ctx, project) is False and service._same_room(ctx, legacy) is False

    projects_registry.update_project(tmp_path, "alpha", closed=None)
    assert service._grant(old_request, service.secret)["ok"] is False  # first grant attempt after both transitions
    assert service.outbox.get(old["corr_id"])["state"] == "expired" and service.outbox.cursor_slot(SID) is None
    assert service._source_state(project) == "gone" and service._source_state(legacy) == "gone"
    current = {**project, "return_to": service._origin(ctx)["return_to"]}
    assert current["return_to"] == {"project_id": "alpha", "incarnation": base + "#1"}
    assert service._source_state(current) == "" and service._same_room(ctx, current) is True
    _, current_request = queue_letter(current)
    assert service._grant(current_request, service.secret)["ok"] is True

    for task_id, fields in (("eeee0002", {"chat_id": 0}), ("eeee0003", {"chat_id": 5550001}),
                            ("eeee0004", {"chat_id": 0, "project_id": "unregistered-workspace"})):
        _work(tmp_path, task_id, **fields)  # genuinely without a local room: its own bucket keeps its letters
        hidden = SimpleNamespace(task_id=task_id, current_chat_id=fields["chat_id"],
                                 project_id=fields.get("project_id", ""), call_ref="", task_metadata={})
        bucket = service._origin(hidden)["return_to"]
        assert "local" in bucket and "unavailable" not in service._origin(hidden)
        assert service._source_state({"origin_task_id": task_id, "return_to": bucket, "call_ref": ""}) == ""


# -- the ordinary Safety gate --------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["advanced", "cyber_pro"])
def test_the_send_is_declared_speech_so_an_unread_verdict_holds_it_in_every_mode(supervisor, monkeypatch, tmp_path,
                                                                                mode):
    """The signed letter passes the same Safety reading as any words Ouroboros sends: read and let through when the
    Supervisor answers, held when it cannot answer, Cyber Pro included, where the same outage on this skill's
    ``write`` row is only advice."""
    h = supervisor
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: mode)
    monkeypatch.setattr(tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(place_guard, "call_place_facts", REAL_CALL_PLACE_FACTS)
    _install(tmp_path)
    tool = _published(monkeypatch, tmp_path)
    effect = tool_effects.effect_of(SEND, ext_tool=tool, args=LETTER)
    assert (effect.effect, effect.declared, effect.targets, effect.text) == (
        "message", True, ("program", "session_id"), "message")
    assert h.module.check_safety(SEND, dict(LETTER), ctx=h.ctx, ext_tool=tool) == (True, "")
    assert LETTER["message"] in h.calls[-1]["user_prompt"]  # the Supervisor read these words
    h.later()
    h.replies.extend([RuntimeError("provider_failed: the example checker is down")] * 8)
    allowed, note = h.module.check_safety(SEND, {**LETTER, "message": "Another example question."}, ctx=h.ctx,
                                          ext_tool=tool)
    assert not allowed and note.startswith("⚠️ SAFETY_UNAVAILABLE: not run. The Safety Supervisor could not read "
                                           "this call (its check failed: RuntimeError")
    if mode == "cyber_pro":
        connect = extension_surface_name(SKILL, "desktop_agent_connect")
        change = _published(monkeypatch, tmp_path, "desktop_agent_connect")
        assert tool_effects.effect_of(connect, ext_tool=change, args={}).effect == "write"
        allowed, note = h.module.check_safety(connect, {"program": "cursor_hooks", "action": "enable"}, ctx=h.ctx,
                                              ext_tool=change)
        assert allowed and note.startswith("⚠️ SAFETY_NOTE: let through without a Safety reading (its check failed: "
                                           "RuntimeError")


def test_a_letter_that_interrupts_a_cursor_turn_is_another_decision_than_the_same_letter_sent_plainly(
        supervisor, monkeypatch, tmp_path):
    """The same words to the same chat may go as an ordinary letter and still not interrupt it. The shipped row's
    group names the turn a letter sent now interrupts (``cursor_send_now_for``) as an exact ``write`` address, so my
    human's card for such a send holds that line beside the words' recipients and a card for the ordinary letter does
    not answer for it; the words are spoken to the same recipients either way. Omitted, it reaches nothing."""
    from ouroboros.safety_records import card_group

    h = supervisor
    monkeypatch.setattr(tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(place_guard, "call_place_facts", REAL_CALL_PLACE_FACTS)
    _install(tmp_path)
    tool = _published(monkeypatch, tmp_path)
    plain = {**LETTER, "program": "cursor"}
    now = {**plain, "cursor_send_now_for": "t-run"}
    effect = tool_effects.effect_of(SEND, ext_tool=tool, args=now)
    assert (effect.effect, effect.problem) == ("message", "")
    assert effect.touches == (tool_effects.TouchGroup("cursor_send_now_for", "write", match="exact"),)
    for unset in (plain, {**plain, "cursor_send_now_for": None}, {**plain, "cursor_send_now_for": ""}):
        assert tool_effects.touched_addresses(effect, unset) == ((), "")
    assert tool_effects.touched_addresses(effect, now) == ((tool_effects.TouchAddress(
        "write", "t-run", argument="cursor_send_now_for", match="exact"),), "")
    words, ordinary, exact, speech = h.module._exit_subject(h.ctx, SEND, plain, effect, ext_tool=tool)
    interrupting = h.module._exit_subject(h.ctx, SEND, now, effect, ext_tool=tool)
    line = card_group("write", "t-run", "", "", SKILL)
    assert (words, exact) == (plain["message"], False) and speech and line not in ordinary
    assert interrupting == (words, [*ordinary, line], False, speech)
