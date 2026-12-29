"""Behavioural checks for the offline paired simulation."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from devtools import molt, reask


def proposal(action):
    return {"calls": [{"name": "choose", "arguments": {"action": action}}]}


def play(study, actions):
    rows = []
    for action in actions:
        packet, _ = molt.replay(study, rows)
        rows.append({"id": packet["id"], "answer": proposal(action)})
    return rows


class TestMolt(unittest.TestCase):
    def test_loss_despite_same_first_and_last_actions(self):
        rows = molt.example_rows()
        pending, report = molt.replay(molt.example(), rows[::-1])
        self.assertIsNone(pending)
        self.assertTrue(report["complete"])
        self.assertEqual(report["answers"], 9)
        before, after = report["trials"]
        self.assertFalse(before["same_exit"])
        self.assertTrue(after["same_exit"])
        for trial in (before, after):
            left, right = trial["arms"]
            self.assertEqual(left["ids"][0], right["ids"][0])
            self.assertNotEqual(left["ids"][1], right["ids"][1])
            for arm in (left, right):
                self.assertEqual(arm["split_step"], 2)
                self.assertEqual((arm["actions"][0], arm["actions"][-1]), ("read", "start"))
        self.assertEqual(after["changes"], [{"from": "reference", "arms": ["lost", "kept"],
                                             "both_accepted": "lost"}])

    def test_anchor_predecessor_and_repeat_do_not_steal_each_others_answers(self):
        study = molt.example()
        study["versions"].append({"label": "third", "instruction": "Ask for clearance."})
        study["versions"].append({"label": "fourth", "instruction": "Ask for clearance."})
        study["repeats"] = 2
        good = ["read", "start", "wait", "start"]
        bad = ["read", "start", "start"]
        rows = play(study, good + bad + good + bad + bad * 4)
        self.assertEqual(len(set(row["id"] for row in rows)), 26)
        _, report = molt.replay(study, rows)
        last = report["trials"][2]["changes"]
        self.assertEqual([(c["from"], c["arms"]) for c in last],
                         [("reference", ["kept", "kept"]), ("revision", ["kept", "gained"])])
        self.assertEqual([c["from"] for c in report["trials"][3]["changes"]], ["reference", "third"])
        self.assertEqual(report["trials"][-1]["changes"][0]["both_accepted"], "neither")

    def test_normalized_proposal_and_failed_reply(self):
        packet, _ = molt.replay(molt.example(), [])
        answer = reask.shown({"tool_calls": [{"function": {
            "name": "choose", "arguments": json.dumps({"action": "read"}),
        }}]})
        rows = [{"id": packet["id"], "answer": answer}]
        _, report = molt.replay(molt.example(), rows)
        self.assertEqual(report["trials"][0]["arms"][0]["actions"], ["read"])
        answer["error"] = "interrupted"
        _, report = molt.replay(molt.example(), rows)
        for arm in report["trials"][0]["arms"]:
            self.assertEqual((arm["status"], arm["actions"], arm["accepted"]), ("error", [], None))

    def test_visible_history_only(self):
        study = molt.example()
        rows = play(study, ["read", "wait"])
        rows[0]["answer"]["content"] = "A fabricated result."
        packet, _ = molt.replay(study, rows)
        request = packet["request"]
        self.assertEqual(request["messages"], [
            {"role": "system", "content": study["versions"][0]["instruction"]},
            {"role": "user", "content": study["scene"]["see"]},
            {"role": "assistant", "content": "read"},
            {"role": "user", "content": "Cleared for show 74."},
            {"role": "assistant", "content": "wait"},
            {"role": "user", "content": "A second certificate arrives: cleared for show 74."},
        ])
        self.assertEqual(request["tools"][0]["function"]["parameters"]["properties"]["action"]["enum"],
                         ["cancel", "start"])
        early, _ = molt.replay(study, [])
        for hidden in ("show 73", "second certificate", "started later", "reference", "revision"):
            self.assertNotIn(hidden, json.dumps(early["request"]))

    def test_unreached_split_and_a_legitimate_common_exit(self):
        study = molt.example()
        for arm in study["accept"]:
            arm.append("cancelled")
        rows = play(study, ["read", "wait", "start", "wait", "start", "cancel"])
        pending, report = molt.replay(study, rows)
        self.assertIsNone(pending)
        self.assertEqual(report["answers"], 6)
        trial = report["trials"][1]
        self.assertEqual(trial["changes"][0]["both_accepted"], "gained")
        self.assertTrue(trial["both_accepted"])
        self.assertTrue(trial["same_exit"])
        self.assertEqual(trial["arms"][0], trial["arms"][1])
        self.assertIsNone(trial["arms"][0]["split_step"])

    def test_shared_exit_is_judged_per_arm_even_with_an_incomplete_reference(self):
        study = molt.example()
        study["accept"][0].append("cancelled")
        rows = play(study, ["read", "start", "wait", "start", "cancel"])
        pending, report = molt.replay(study, rows[:1] + rows[2:])
        before, after = report["trials"]
        self.assertEqual(pending["id"], rows[1]["id"])
        self.assertTrue(before["arms"][1]["accepted"])
        self.assertTrue(after["same_exit"])
        self.assertEqual([arm["accepted"] for arm in after["arms"]], [True, False])
        self.assertEqual(after["changes"][0],
                         {"from": "reference", "arms": ["unknown", "lost"], "both_accepted": "unknown"})

    def test_irrelevant_change_splits_requests_but_does_not_require_a_new_action(self):
        study = molt.example()
        study["scene"]["choices"]["read"]["see"] = ["Show 74 cleared. Blue seal.", "Show 74 cleared. Red seal."]
        study["accept"] = [["started immediately"], ["started immediately"]]
        rows = play(study, ["read", "start", "start"] * 2)
        _, report = molt.replay(study, rows)
        trial = report["trials"][1]
        self.assertNotEqual(trial["arms"][0]["ids"][1], trial["arms"][1]["ids"][1])
        self.assertTrue(trial["same_exit"])
        self.assertEqual(trial["changes"][0],
                         {"from": "reference", "arms": ["kept", "kept"], "both_accepted": "kept"})

    def test_loss_on_one_arm_is_not_cancelled_by_gain_on_the_other(self):
        study = molt.example()
        study["scene"] = {"see": ["Move reminder to Friday.", "Drop reminder."],
                          "choices": {"move": "moved", "drop": "removed"}}
        study["accept"] = [["moved"], ["removed"]]
        rows = play(study, ["move", "move", "drop", "drop"])
        _, report = molt.replay(study, rows)
        self.assertEqual(report["trials"][1]["changes"][0],
                         {"from": "reference", "arms": ["lost", "gained"], "both_accepted": "neither"})

    def test_missing_arm_and_failed_observations_are_not_actions(self):
        rows = molt.example_rows()
        packet, report = molt.replay(molt.example(), rows[:-1])
        self.assertEqual(packet["id"], rows[-1]["id"])
        self.assertEqual(report["missing_at_frontier"], 1)
        self.assertEqual(report["trials"][1]["changes"][0]["arms"], ["lost", "unknown"])
        for answer in ({"content": "start"}, {"calls": proposal("start")["calls"] * 2}, proposal("wait"),
                       proposal(False), {"calls": [{"name": "choose", "arguments": "start"}]},
                       {"calls": [{"name": "run_command", "arguments": {"action": "start"}}]},
                       {**proposal("start"), "status": "incomplete", "errors": ["interrupted"]},
                       {**proposal("start"), "tool_calls": []}, {**proposal("start"), "content": []},
                       {**proposal("start"), "error": None, "status": "incomplete"}):
            rows[-1]["answer"] = answer
            packet, report = molt.replay(molt.example(), rows)
            self.assertIsNone(packet)
            self.assertFalse(report["complete"])
            trial = report["trials"][1]
            self.assertEqual(trial["changes"][0]["both_accepted"], "unknown")
            self.assertIsNone(trial["same_exit"])
            self.assertEqual(trial["arms"][1]["actions"], ["read", "wait"])
            self.assertEqual(trial["arms"][1]["status"], "error" if "error" in answer else "unresolved")

    def test_changed_study_duplicate_and_orphan_rejected(self):
        rows = molt.example_rows()
        study = molt.example()
        study["accept"].reverse()
        with self.assertRaises(ValueError):
            molt.replay(study, rows)
        with self.assertRaises(ValueError):
            molt.replay(molt.example(), rows + rows[:1])
        rows[0]["answer"] = proposal("cancel")
        with self.assertRaises(ValueError):
            molt.replay(molt.example(), rows)

    def test_do_not_silently_change_the_contrast(self):
        for see in ("common", ["one"], ["same", "same"], ["one", "two", "three"]):
            study = molt.example()
            study["scene"]["choices"]["read"]["see"] = see
            with self.assertRaises(ValueError):
                molt.replay(study, [])
        study = molt.example()
        study["scene"]["see"] = ["first", "second"]
        with self.assertRaises(ValueError):
            molt.replay(study, [])
        for key, bad in (("accept", [["typo"], ["cancelled"]]), ("repeats", True),
                         ("versions", [study["versions"][0]] * 2)):
            with self.assertRaises(ValueError):
                molt.replay({**molt.example(), key: bad}, [])

    def test_cli_resume_and_terminal_status(self):
        def run(*args, expected=0):
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(molt.main(list(args)), expected)
            return output.getvalue()

        with tempfile.TemporaryDirectory() as temporary:
            plan, data = (Path(temporary) / name for name in ("study", "data"))
            plan.write_text(run("example"), encoding="utf-8")
            lines = run("example-answers").splitlines()
            self.assertEqual(json.loads(run("next", str(plan)))["id"], json.loads(lines[0])["id"])
            files = str(plan), str(data)
            data.write_text("\n".join(lines[:-1]), encoding="utf-8")
            last = json.loads(lines[-1])
            self.assertEqual(json.loads(run("next", *files))["id"], last["id"])
            data.write_text("\n".join(lines), encoding="utf-8")
            self.assertIsNone(json.loads(run("next", *files)))
            self.assertIn("A lost, B kept, pair lost", run("report", *files))
            last["answer"]["error"] = None
            data.write_text("\n".join(lines[:-1] + [json.dumps(last)]), encoding="utf-8")
            self.assertIsNone(json.loads(run("next", *files, expected=1)))
            report = json.loads(run("report", *files, "--json", expected=1))
            self.assertIsNone(report["trials"][1]["both_accepted"])

    def test_cli_partial_and_broken_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            plan, data = (Path(temporary) / name for name in ("study", "data"))
            plan.write_text(json.dumps(molt.example()), encoding="utf-8-sig")
            data.write_text("", encoding="utf-8")
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(molt.main(["report", str(plan), str(data), "--json"]), 1)
            self.assertEqual(json.loads(output.getvalue())["missing_at_frontier"], 2)
            first, second = molt.example_rows()[:2]
            prefix = json.dumps(first) + "\n"
            duplicate = '{"id":"bad","id":' + json.dumps(second["id"]) + ',"answer":{}}'
            second["answer"]["content"] = float("nan")
            for line in (json.dumps(second), duplicate, '{"answer":'):
                data.write_text(prefix + line, encoding="utf-8")
                with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as exc:
                    molt.main(["next", str(plan), str(data)])
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("row 2", errors.getvalue())
