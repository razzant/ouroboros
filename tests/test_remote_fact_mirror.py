"""Remote fact collection with a synthetic gateway. No engine, SSH process or account is used."""

import hashlib
from types import SimpleNamespace

import pytest

from ouroboros import remote_engines, remote_returns
from ouroboros import remote_fact_mirror as mirror
from ouroboros.gateways.claudexor import ClaudexorUnavailable

TELEMETRY, ATTEMPT, EVENTS = "final/telemetry.yaml", "attempts/a01/attempt.yaml", "attempts/a01/events.jsonl"
FACTS = {"connection": "vps", "ssh_host": "worker@example", "engine_home": "/e", "principal": "uid-1", "store": "s1"}
OVER = "remote_result_over_budget"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class _Gateway(mirror.FactMirror):
    def __init__(self, files, tunnel=FACTS, listed="run-1"):
        self.files, self.tunnel, self.listed, self.requests, self.streamed = files, dict(tunnel), listed, [], []

    def _request(self, method, path, *, timeout_sec=None):
        self.requests.append(path)
        return {**({"runId": self.listed} if self.listed else {}), "artifacts": [{"path": name} for name in self.files]}

    def stream_run_artifact(self, run_id, path, sink, *, timeout_sec=None):
        self.streamed.append(path)
        data = self.files[path]
        if isinstance(data, ClaudexorUnavailable):
            raise data
        for start in range(0, len(data), 4):
            sink.write(data[start:start + 4])
        return {"sha256": _sha(data)}


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(remote_returns, "MAC_FREE_FLOOR", 0)
    monkeypatch.setattr(mirror, "fact_mirror_root", lambda facts, run_id: tmp_path / "mirror")
    return tmp_path / "mirror"


def test_files_stream_whole_into_one_published_snapshot(root):
    files = {TELEMETRY: b"model: m\n", ATTEMPT: b"attempt_id: a01\n" * 8, "final/other.txt": b"x"}
    folder, facts = _Gateway(files).mirror_run_facts("run-1", "running")
    assert facts["state"] == "mirrored" and facts["files"] == {name: _sha(files[name]) for name in (ATTEMPT, TELEMETRY)}
    assert folder.parent == root / "live" and (folder / ATTEMPT).read_bytes() == files[ATTEMPT]
    assert not (folder / "final" / "other.txt").exists()
    assert [path.name for path in root.iterdir()] == ["live"]


def test_a_file_that_fails_midway_stays_charged_and_leaves_no_partial(root, monkeypatch):
    monkeypatch.setattr(remote_returns, "TOTAL_MAX", 8)
    folder, facts = _Gateway({TELEMETRY: b"ok\n", ATTEMPT: b"x" * 64}).mirror_run_facts("run-1", "running")
    assert folder is None and facts == {"state": "partial", "unread": {ATTEMPT: OVER, TELEMETRY: OVER}, "read": []}
    assert list(root.iterdir()) == []


def test_a_size_refusal_reads_the_runs_own_bound_folder_within_the_allowance(root, monkeypatch):
    big, sent = b"{}\n" * 1000, []

    def run_ssh(host, script, *, sink, **_kwargs):
        sent.append(script)
        sink.write(big)
        return SimpleNamespace(code=0, stderr=b"")

    monkeypatch.setattr(remote_engines, "run_ssh", run_ssh)
    refused = ClaudexorUnavailable("artifact_too_large", "size", status_code=413)
    folder, facts = _Gateway({EVENTS: refused}).mirror_run_facts("run-1", "succeeded", "/srv/run-1")
    assert facts["files"] == {EVENTS: _sha(big)} and (folder / EVENTS).stat().st_size == len(big)
    assert "head -c" in sent[0] and f"/srv/run-1/{EVENTS}" in sent[0]
    elsewhere = _Gateway({EVENTS: refused}).mirror_run_facts("run-1", "succeeded", "/srv/another-run")
    assert elsewhere == (None, {"state": "partial", "unread": {EVENTS: "artifact_too_large"}, "read": []})
    assert len(sent) == 1
    monkeypatch.setattr(remote_returns, "TOTAL_MAX", 10)
    folder, facts = _Gateway({EVENTS: refused}).mirror_run_facts("run-1", "succeeded", "/srv/run-1")
    assert folder is None and facts["unread"] == {EVENTS: OVER}
    # More room when the stream arrives cannot undo the original server-side cut.
    monkeypatch.setattr(remote_returns, "TOTAL_MAX", 1024 * 1024 * 1024)
    monkeypatch.setattr(remote_returns.ReturnBudget, "room", lambda self, copies=2: 10)
    folder, facts = _Gateway({EVENTS: refused}).mirror_run_facts("run-1", "succeeded", "/srv/run-1")
    assert folder is None and EVENTS in facts["unread"]


def test_a_listing_of_another_run_is_unread_and_a_job_handle_is_its_canonical_run(root):
    files = {TELEMETRY: b"model: m\n"}
    other = _Gateway(files, listed="run-2")
    assert other.mirror_run_facts("run-1", "running") == (None, {"state": "unread", "code": "remote_run_mismatch"})
    assert other.streamed == []
    folder, facts = _Gateway(files, listed="run-2").mirror_run_facts("job-1", "running", names=["run-2", "job-1"])
    assert facts["state"] == "mirrored" and (folder / TELEMETRY).read_bytes() == files[TELEMETRY]


@pytest.mark.parametrize("listed", ["", 7])
def test_a_listing_that_names_no_run_is_unread(root, listed):
    gateway = _Gateway({TELEMETRY: b"model: m\n"}, listed=listed)
    assert gateway.mirror_run_facts("run-1", "running") == (None, {"state": "unread", "code": "remote_listing_malformed"})
    assert gateway.streamed == []


def test_equivalent_local_spellings_of_one_fact_are_never_one_file(root, monkeypatch):
    monkeypatch.setattr(remote_returns, "_name_here", str.casefold)
    twin = ATTEMPT.replace("a01", "A01")
    folder, facts = _Gateway({TELEMETRY: b"m\n", ATTEMPT: b"a\n", twin: b"b\n"}).mirror_run_facts("run-1", "running")
    assert folder is None and facts["read"] == [TELEMETRY]
    assert facts["unread"] == {ATTEMPT: "remote_name_ambiguous", twin: "remote_name_ambiguous"}


def test_a_read_without_a_proven_recipient_asks_nothing(root):
    gateway = _Gateway({TELEMETRY: b"m\n"}, {**FACTS, "principal": ""})
    assert gateway.mirror_run_facts("run-1", "running") == (None, {"state": "unread", "code": "remote_engine_unproven"})
    assert gateway.requests == [] and not root.exists()


def test_a_folder_that_cannot_be_made_is_an_unread_fact_not_a_failed_read(tmp_path, monkeypatch):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where a folder must go")
    monkeypatch.setattr(mirror, "fact_mirror_root", lambda *_: blocker / "runs")
    folder, facts = _Gateway({TELEMETRY: b"m\n"}).mirror_run_facts("run-1", "succeeded")
    assert folder is None and facts["state"] == "unread" and facts["code"].endswith("Error")


def test_a_run_folder_belongs_to_one_recipient_and_one_run():
    assert mirror.fact_mirror_root(FACTS, "run-1") == mirror.fact_mirror_root(dict(FACTS), "run-1")
    for other, run in (({**FACTS, "principal": "uid-2"}, "run-1"), ({**FACTS, "ssh_host": "x@y"}, "run-1"),
                       (FACTS, "run-2")):
        assert mirror.fact_mirror_root(other, run) != mirror.fact_mirror_root(FACTS, "run-1")


def test_another_runs_detail_is_no_answer_for_the_run_asked_for(monkeypatch):
    from ouroboros import remote_deadline
    from ouroboros.gateways.claudexor import ClaudexorGateway

    monkeypatch.setattr(ClaudexorGateway, "get_run",
                        lambda self, run_id, **_kw: {"summary": {"runId": "run-2", "state": "succeeded"}})
    monkeypatch.setattr(remote_deadline, "note_run_end", lambda *_a, **_kw: pytest.fail("another run's end was noted"))
    gateway = object.__new__(remote_engines.RemoteEngineGateway)
    gateway.engine_ref, gateway.tunnel = {}, dict(FACTS)
    with pytest.raises(ClaudexorUnavailable) as caught:
        gateway.get_run("run-1")
    assert caught.value.code == "remote_run_mismatch"
