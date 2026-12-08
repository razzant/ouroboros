"""Regression tests for update_focus projection on conversation-lane and inline direct turns."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from ouroboros.gateway.state import _chat_activities_snapshot
from ouroboros.gateway.work_projection import _Observations, _project

SYNTHETIC_CHAT_ID = 42001


class DirectTurnFocusProjectionTests(unittest.TestCase):
    def test_conversation_lane_running_row_preserves_focus_in_work_facts(self) -> None:
        task_id = "turn-lane-1"
        focus = {
            "text": "Auditing tray · updated tokens · running checks",
            "authored_at": "2026-12-06T07:47:00+00:00",
            "author_task_id": task_id,
            "source_ref": {"reader": "workpad_read", "project_id": "proj-syn"},
            "source_handle": {"sha256": "a" * 64, "bytes": 12},
        }
        direct_rows = [{
            "activity_id": task_id,
            "chat_id": SYNTHETIC_CHAT_ID,
            "project_id": "proj-syn",
            "kind": "direct_chat",
            "phase": "working",
            "started_at": 1796543000.0,
            "task_attempt": 1,
        }]
        running_rows = [(task_id, {
            "id": task_id,
            "chat_id": SYNTHETIC_CHAT_ID,
            "project_id": "proj-syn",
            "focus": focus,
            "silence_attention": {"silent": False},
        }, 1796543000.0)]
        work_facts = {}
        with tempfile.TemporaryDirectory() as tmp:
            _chat_activities_snapshot(
                pathlib.Path(tmp),
                task_bindings={},
                direct_rows=direct_rows,
                pending_rows=[],
                fence_rows={},
                running_rows=running_rows,
                late_owners=[],
                availability={"complete": True},
                decision_owners=[],
                owners_only=False,
                question_details=False,
                work_facts=work_facts,
            )
        self.assertEqual(work_facts[task_id].get("focus"), focus)

    def test_project_projects_only_text_and_at_and_rejects_foreign_author_on_raw_and_durable_paths(self) -> None:
        task_id = "turn-direct-1"
        focus = {
            "text": "Investigating scroll-step · checked state · fixing UI",
            "authored_at": "2026-12-06T07:47:10+00:00",
            "author_task_id": task_id,
            "source_ref": {"reader": "workpad_read", "project_id": "proj-syn"},
            "source_handle": {"sha256": "b" * 64, "bytes": 32},
        }
        owner = {
            "activity_id": task_id,
            "chat_id": SYNTHETIC_CHAT_ID,
            "project_id": "proj-syn",
            "kind": "direct_chat",
            "phase": "working",
            "started_at": 1796543000.0,
            "task_attempt": 1,
            "cancelable": True,
        }
        expected = {"text": focus["text"], "at": focus["authored_at"]}
        with tempfile.TemporaryDirectory() as tmp:
            drive = pathlib.Path(tmp)
            # Case 1: conversation-lane turn carries focus via work_facts (raw); private fields stripped.
            obs1 = _Observations(drive)
            obs1.result = lambda _tid: {"task_id": task_id, "status": "running"}
            proj1 = _project(drive, [owner], {task_id: {"focus": focus}}, True, obs1, {}, custody=({}, {}, False))
            self.assertEqual(len(proj1["works"]), 1)
            self.assertEqual(proj1["works"][0].get("focus"), expected)
            self.assertEqual(set(proj1["works"][0]["focus"].keys()), {"text", "at"})

            # Publishing the first queue note must not change a stored work's name or continuation lineage.
            obs_name = _Observations(drive)
            obs_name.result = lambda tid: ({"status": "running", "original_task_id": "previous-turn"} if tid == task_id else {"status": "completed", "title": "Original title"})
            identified = _project(drive, [owner], {task_id: {"focus": focus}}, True, obs_name, {}, custody=({}, {}, False))["works"][0]
            self.assertEqual((identified["work_id"], identified["name"]), ("previous-turn", "Original title"))

            # Case 2: foreign author_task_id on raw/census path is rejected.
            obs1b = _Observations(drive)
            obs1b.result = lambda _tid: {"task_id": task_id, "status": "running"}
            proj1b = _project(
                drive, [owner], {task_id: {"focus": {**focus, "author_task_id": "other-task"}}},
                True, obs1b, {}, custody=({}, {}, False),
            )
            self.assertNotIn("focus", proj1b["works"][0])

            # Case 3: inline direct turn falls back to running durable task result matching author_task_id.
            obs2 = _Observations(drive)
            obs2.result = lambda _tid: {"task_id": task_id, "status": "running", "focus": focus}
            proj2 = _project(drive, [owner], {}, True, obs2, {}, custody=({}, {}, False))
            self.assertEqual(proj2["works"][0].get("focus"), expected)
            self.assertEqual(set(proj2["works"][0]["focus"].keys()), {"text", "at"})
            stale = {task_id: {"focus": {**focus, "text": "older queued note"}}}
            latest = _project(drive, [owner], stale, True, obs2, {}, custody=({}, {}, False))["works"][0]
            self.assertEqual(latest["focus"], expected)

            # Case 4: foreign author_task_id or non-running durable result is rejected.
            obs3 = _Observations(drive)
            obs3.result = lambda _tid: {
                "task_id": task_id,
                "status": "running",
                "focus": {**focus, "author_task_id": "other-task"},
            }
            proj3 = _project(drive, [owner], {}, True, obs3, {}, custody=({}, {}, False))
            self.assertNotIn("focus", proj3["works"][0])

            obs4 = _Observations(drive)
            obs4.result = lambda _tid: {"task_id": task_id, "status": "completed", "focus": focus}
            proj4 = _project(drive, [owner], stale, True, obs4, {}, custody=({}, {}, False))
            self.assertNotIn("focus", proj4["works"][0])


if __name__ == "__main__":
    unittest.main()
