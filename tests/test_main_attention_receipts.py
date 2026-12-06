import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from devtools.main_attention import _failure, compare, snapshot


@pytest.mark.parametrize("refs", [
    ["shared", None],
    ["shared", "shared"],
    [f"ref-{i}" for i in range(32)] + ["shared"],
])
def test_ineligible_receipt_exposes_later_reuse(tmp_path, capsys, refs):
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(snapshot()), encoding="utf-8")
    client = Mock()
    client.chat.side_effect = [
        ({"content": "ok", "finish_reason": "stop"}, {
            "ledger_attempt_ids": ids, "provider": "claudexor",
            "claudexor": {"operation_id": f"op-{i}", "outcome": "completed",
                          "route": {"source": "codex", "model": "probe"}},
        })
        for i, ids in enumerate([refs, ["second"], ["shared"], ["fourth"]])
    ]
    compare([policy, policy], "claudexor::codex=probe", {1, 2}, client=client)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["case"] for row in rows if "shared" in row["ledger_attempt_ids"]] == [1, 2]
    assert [row["route_matched"] for row in rows] == [False, True, False, True]
    assert all(row["served_model"] is None for row in rows)


def test_failed_call_keeps_attempt_ids_from_each_source():
    error = RuntimeError("private detail")
    error.usage = {"ledger_attempt_ids": ["shared", None]}
    error.ledger_attempt_ids = ["shared", "earlier", "free text"]
    error.attempt_id = "last"
    error.physical_attempt_capture = SimpleNamespace(attempt_id="captured")
    row = _failure(error)
    assert row["ledger_attempt_ids"] == ["shared", "earlier", "last", "captured"]
    assert row["route_matched"] is False
