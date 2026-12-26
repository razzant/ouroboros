"""A source checkout and an installed package may serve one data root by turns (#6067).

A checkout leaves its unfinished change of itself in that data: the record of the candidate its task made, and the
handoff of an adoption whose pin and pointer lie in its own Git. None of it is a package's. The package works on
without it and names the checkout to continue in, and the checkout finds all of it as it was.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ouroboros import body_adoption, body_candidate
from tests._body_adoption_fixtures import EXITED, STOPPED, Scene
from tests.body_candidate_support import bind_boot_checkout, git, make_ctx
from tests.test_packaged_installation import package, runs_from  # noqa: F401 -- fixture

TASK = "root-adopt"


@pytest.fixture
def shared(package, tmp_path, monkeypatch):  # noqa: F811
    """``SimpleNamespace(scene, serve, kept, body, data)``: a checkout served first, whose task has a reviewed
    candidate. ``serve(folder)`` is a server's start from there; ``kept()`` is all the checkout goes on from."""

    def serve(folder):
        runs_from(monkeypatch, folder)
        monkeypatch.setattr("ouroboros.config.REPO_DIR", folder)
        bind_boot_checkout(monkeypatch, folder, package.data)

    serve(tmp_path / "repo")  # where ``Scene`` makes it
    scene = Scene(tmp_path, monkeypatch, TASK)
    scene.commit()

    def kept():
        state = package.data / "state"
        files = [*state.glob("private_copies/*.json"), *state.glob("body_adoption/*"), scene.pointer()]
        return ({path: path.read_bytes() for path in files if path.is_file()},
                [git(folder, *ask) for folder in (scene.serving, scene.candidate)
                 for ask in (("for-each-ref",), ("rev-parse", "HEAD"), ("status", "--porcelain"))])

    return SimpleNamespace(scene=scene, serve=serve, kept=kept, body=package.body, data=package.data)


@pytest.mark.parametrize("phase", ["authorized", "armed", "switched"])
def test_a_checkouts_adoption_waits_for_that_checkout(shared, phase):
    """A start settles the handoff it finds, a refused Restart gives it up and the end of an evolution task closes it.
    Each is the checkout's own step: taken by a package, it deletes that adoption's record and its pin in their Git."""
    from supervisor import update_merge

    scene, data, body = shared.scene, shared.data, shared.body
    scene.authorize()
    if phase != "authorized":
        assert scene.arm() == "armed"
    if phase == "switched":
        assert scene.boot().returncode == 0
    assert scene.phase() == phase and git(scene.serving, "for-each-ref", body_adoption.PIN_PREFIX)
    before = shared.kept()

    shared.serve(body)
    assert not body_adoption.transition_pending(data) and not body_adoption.holds_checkout(data, scene.serving)
    assert body_adoption.settle_on_boot(data, body, supervisor_ready=True) == {}
    for answer in ((True, "restarted"), (False, "busy")):
        assert body_adoption.bind_restart(lambda **_kw: answer, data, "adopt it")() == answer, "its own Restart's answer"
    assert body_adoption.arm(data, worker_exits=EXITED, live_children=[], owned_stop=STOPPED, owner_restart=False) == ""
    body_adoption.abandon(data, "evolution_cycle_ended", task_id=TASK)
    assert body_adoption.candidate_file_state(data, "ouroboros/mod_a.py") == ("none", None)
    update_merge.release_update_lock(update_merge.acquire_update_lock(restart=True))
    assert shared.kept() == before

    shared.serve(scene.serving)
    if phase == "authorized":  # no Restart of its own armed it: its next start says so, as ever
        assert body_adoption.settle_on_boot(data, scene.serving, supervisor_ready=True)["outcome"] == "not_applied"
        return
    if phase == "armed":
        assert scene.boot().returncode == 0 and scene.phase() == "switched"
    scene.attest()
    assert body_adoption.finalize_on_boot(data, scene.serving, supervisor_ready=True)["outcome"] == "adopted"


@pytest.mark.parametrize("carried,ready", [("nothing", False), ("the checkout's candidate", True), ("work in place", True)])
def test_a_resumed_task_works_in_the_package_and_hears_where_its_candidate_waits(shared, carried, ready):
    """Bound here, the candidate would make the checkout stand for the running body, past every refusal of a package,
    and one whose files were never written out would be filled. Nor does a binding the task's own metadata carries
    count. Ordinary work goes on."""
    from ouroboros.context import build_runtime_section
    from ouroboros.tools.registry import ToolRegistry

    scene, data, body = shared.scene, shared.data, shared.body
    bound = body_candidate.descriptor(scene.ctx)
    body_candidate._update_row(body_candidate.find(TASK), lambda row: row.__setitem__("ready", ready))
    before, shipped = shared.kept(), {path: path.read_bytes() for path in body.rglob("*") if path.is_file()}
    metadata = {"root_task_id": TASK, "work_kind": "owner"}
    if carried != "nothing":
        metadata["body_candidate"] = {"in_place": True} if carried == "work in place" else dict(bound)

    shared.serve(body)
    ctx = make_ctx(body, data, TASK, task_metadata=metadata)
    assert body_candidate.restore(ctx) == {} and not body_candidate.is_bound(ctx)
    assert "body_candidate" not in ctx.task_metadata
    assert {ctx.repo_dir, ctx.system_repo_dir, body_candidate.serving_repo_dir_for(ctx)} == {body}

    env = SimpleNamespace(repo_dir=body, drive_root=data, budget_drive_root=None, drive_path=lambda name: data / name)
    runtime, _ = json.JSONDecoder().raw_decode(build_runtime_section(env, {"id": TASK, "type": "task"}).split("\n\n", 1)[1])
    (fact,) = runtime["body_candidates"]
    assert fact["yours"] and (fact["id"], fact["continue_in_source_checkout"]) == (bound["candidate_id"], bound["repo_dir"])

    registry = ToolRegistry(repo_dir=body, drive_root=data)
    registry.set_context(ctx)
    for name, args in (("write_file", {"root": "system_repo", "path": "ouroboros/cli.py", "content": "x"}),
                       ("prepare_self_change", {}), ("prepare_self_change", {"resume": bound["candidate_id"]}),
                       ("request_restart", {"reason": "adopt it", "adopt_commit": scene.cand})):
        said = registry.execute(name, args)
        assert "PACKAGED_INSTALLATION" in said and f"Candidate {bound['candidate_id']} " in said, (name, args, said)
        assert f"from its source checkout {bound['repo_dir']}." in said, (name, args, said)
    written = registry.execute("write_file", {"path": "note.txt", "content": "made here"})
    assert (data / "task_drives" / TASK / "note.txt").read_text(encoding="utf-8") == "made here", written

    successor = make_ctx(body, data, "root-next", task_contract={"predecessor_authority": {"source": {"task_id": TASK}}})
    with pytest.raises(body_candidate.CandidateRefused, match=f"Candidate {bound['candidate_id']} "):
        body_candidate.prepare(successor)
    assert shared.kept() == before
    assert {path: path.read_bytes() for path in body.rglob("*") if path.is_file()} == shipped

    shared.serve(scene.serving)
    again = make_ctx(scene.serving, data, TASK)
    assert body_candidate.restore(again)["candidate_id"] == bound["candidate_id"] and body_candidate.is_bound(again)
    assert "continue_in_source_checkout" not in body_candidate.context_fact(TASK)[0]
