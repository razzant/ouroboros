"""EditBench reports what the task says, without changing the file-edit grade."""

from types import SimpleNamespace

from devtools.benchmarks.editbench import run_editbench as bench


def test_a_closed_edit_uses_the_product_task_resource_policy(tmp_path, monkeypatch):
    submitted = []

    def api(url, method, path, body, timeout):
        submitted.append(body)
        return {"task_id": "a123456789abcdef"}

    monkeypatch.setattr(bench, "_api", api)
    assert bench._submit(SimpleNamespace(base_url="stub"), "Rename a function", tmp_path, ["web_search"], 10)
    [body] = submitted
    assert body["allowed_resources"] == {"web": False, "network": False}
    assert body["disabled_tools"] == ["web_search"]


def test_provider_failure_counts_come_from_task_receipts():
    base = {"config": "full", "files_matched": 1, "wall_sec": 3, "edit_tool_calls": {}, "edit_tool_errors": {},
            "usage": {"cost_usd": 0.0, "llm_calls": 1}}
    summary = bench._summarize([
        {**base, "pass": True, "receipt": {"provider_failure": ""}},
        {**base, "pass": False, "receipt": {"provider_failure": "provider_unavailable"}},
        {**base, "pass": False},
    ])["t1_rename/full"]
    assert (summary["runs"], summary["pass_rate"]) == (3, 0.33)
    assert summary["provider_failures"] == {"provider_unavailable": 1}
    assert summary["provider_outcome_unknown"] == 1
