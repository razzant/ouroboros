"""Pure callback fixtures shaped like macos_native.op_tree and a session act receipt."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest import TestCase, mock

from skills.unix_computer_use import window_program as program

ROOT = {"id": 1, "depth": 0, "role": "Window", "subrole": "AXStandardWindow", "title": "Mail"}
BUTTON = {"id": 2, "parent_id": 1, "depth": 1, "role": "Button", "identifier": "show-details", "title": "Details"}
PANEL = {"id": 3, "parent_id": 1, "depth": 1, "role": "Group", "title": "Message Details"}
CHILD = {"id": 4, "parent_id": 3, "depth": 2, "role": "Group", "title": "Sender"}
GRANDCHILD = {"id": 5, "parent_id": 4, "depth": 3, "role": "StaticText", "value": "Taylor"}
SHEET = {**PANEL, "role": "Window", "subrole": "AXDialog"}
FIELD = {"id": 6, "parent_id": 1, "depth": 1, "role": "TextField", "identifier": "query", "value": "old query"}
OPEN = {"identifier": "show-details"}
DETAILS = {"role": "AXGroup", "label": "Message Details"}
QUERY = {"role": "TextField", "identifier": "query"}


def tree(*nodes, **overrides):
    return {"ok": True, "pid": 123, "window_id": 45, "root": "AXWindows", "nodes": [ROOT, *nodes],
            "visited": len(nodes) + 1, "truncated": False, "truncated_by": [], "errors": {}, **overrides}


def press(select=OPEN, expect=None, **options):
    return {"op": "press", "select": select, "expect": expect or {"select": DETAILS, "state": "present"}, **options}


def read(select=DETAILS):
    return {"op": "read", "select": select}


def completed(**overrides):
    return {"ok": True, "dispatched": True, "action_outcome": "completed", "searched_whole_window": True,
            "matched": 1, "element": {"role": "Button", "identifier": "show-details"}, **overrides}


class Harness:
    def __init__(self, *trees, actions=()):
        self.trees = iter(trees)
        self.actions = iter(actions)
        self.read = mock.Mock(side_effect=lambda: self.answer(self.trees))
        self.act = mock.Mock(side_effect=lambda *_: self.answer(self.actions))
        self.pump = mock.Mock(side_effect=self.advance)
        self.now = 0.0
        self.stopped = False

    @staticmethod
    def answer(responses):
        reply = next(responses)
        return reply() if callable(reply) else reply

    def advance(self, seconds):
        self.now += seconds

    def run(self, steps, *, deadline=20.0):
        with mock.patch.object(program, "time", SimpleNamespace(monotonic=lambda: self.now)):
            return program.run(steps, read=self.read, act=self.act, cancelled=lambda: self.stopped,
                               deadline=deadline, pump=self.pump)


class WindowProgramTests(TestCase):
    def test_match_branches_forward_and_reads_only_the_panel_descendants(self):
        final = tree(BUTTON, PANEL, {**CHILD, "id": 8, "parent_id": 2}, CHILD, GRANDCHILD)
        engine = Harness(tree(BUTTON, PANEL), final)
        steps = [{"op": "match", "select": DETAILS, "if_found": 2}, press(), read()]
        facts, raw = engine.run(steps)
        self.assertTrue(facts["ok"], facts)
        self.assertIs(raw, final)
        self.assertEqual([receipt["step"] for receipt in facts["receipts"]], [0, 2])
        self.assertEqual(facts["receipts"][0]["next_step"], 2)
        rows = facts["receipts"][1]["panel"]
        self.assertEqual([row["id"] for row in rows], [3, 4, 5])
        self.assertNotIn("parent_id", rows[0])
        self.assertEqual(rows[2]["parent_id"], 4)
        self.assertEqual(rows[2]["value"], "Taylor")
        self.assertEqual(PANEL["parent_id"], 1)
        engine.act.assert_not_called()
        json.dumps(facts, allow_nan=False)

    def test_missing_branch_and_absence_without_a_branch(self):
        steps = [{"op": "match", "select": DETAILS, "if_missing": 2}, press(), read(OPEN)]
        view = tree(BUTTON)
        engine = Harness(view, view)
        facts, _ = engine.run(steps)
        self.assertTrue(facts["ok"], facts)
        self.assertFalse(facts["receipts"][0]["matched"])
        self.assertEqual([receipt["step"] for receipt in facts["receipts"]], [0, 2])
        engine.act.assert_not_called()
        facts, _ = Harness(view).run([{"op": "match", "select": DETAILS}])
        self.assertEqual(facts["reason"], "no_match")

    def test_full_validation_precedes_any_native_callback(self):
        bad_steps = [
            {"op": "match", "select": DETAILS, "if_found": 1},
            {"op": "match", "select": DETAILS, "if_missing": 2},
            {"op": "match", "select": DETAILS, "if_missing": True},
            {"op": "press", "select": OPEN},
            press({"role": "Button"}),
            press({**OPEN, "nth": 1}),
            press({**OPEN, "include_web": False}),
            press({**OPEN, "window": 45}),
            press({**OPEN, "id": 2}),
            press({**OPEN, "label": "  "}),
            press({**OPEN, "label": "bad\x00"}),
            press(text="extra"),
            press(timeout_ms=0),
            press(timeout_ms=5001),
            press(timeout_ms=1.0),
            press(expect={"state": "value", "select": QUERY, "value": None}),
            press(expect={"state": "present", "select": DETAILS, "value": "extra"}),
            {"op": "set_value", "select": QUERY, "text": "\x00", "expect": {"state": "absent", "select": DETAILS}},
            {"op": "wait", "select": DETAILS, "timeout_ms": False},
            {"op": "read", "select": DETAILS, "script": "print(1)"},
            {"op": ["press"], "select": OPEN},
        ]
        for invalid in bad_steps:
            with self.subTest(step=invalid):
                engine = Harness()
                facts, raw = engine.run([press(), invalid])
                self.assertEqual(facts["reason"], "invalid_program", facts)
                self.assertEqual(facts["step"], 1)
                self.assertEqual(facts["receipts"], [])
                self.assertIsNone(raw)
                engine.read.assert_not_called()
                engine.act.assert_not_called()
        for steps in ([], [read()] * (program.STEPS_SCHEMA["maxItems"] + 1), {"steps": [read()]}):
            self.assertEqual(Harness().run(steps)[0]["reason"], "invalid_program")
        self.assertEqual(Harness().run([read()], deadline=float("nan"))[0]["reason"], "invalid_deadline")
        json.dumps(program.STEPS_SCHEMA, allow_nan=False)

    def test_wait_polls_for_unique_native_match(self):
        final = tree(PANEL)
        engine = Harness(tree(), tree(), final)
        facts, raw = engine.run([{"op": "wait", "select": DETAILS, "timeout_ms": 350}])
        self.assertTrue(facts["ok"], facts)
        self.assertIs(raw, final)
        self.assertEqual(facts["reads"], 3)
        self.assertEqual(engine.pump.call_args_list, [mock.call(0.1), mock.call(0.1)])

    def test_wait_timeout_and_ambiguous_match_stop_the_program(self):
        engine = Harness(tree(), tree())
        steps = [{"op": "wait", "select": DETAILS, "timeout_ms": 150}, press()]
        facts, _ = engine.run(steps)
        self.assertEqual(facts["reason"], "wait_timeout", facts)
        self.assertEqual(facts["reads"], 2)
        engine.act.assert_not_called()
        engine = Harness(tree(PANEL, {**PANEL, "id": 8}))
        facts, _ = engine.run(steps)
        self.assertEqual(facts["reason"], "ambiguous", facts)
        self.assertEqual(facts["receipts"][0]["detail"]["matches"], 2)
        engine.pump.assert_not_called()

    def test_native_exact_label_uses_title_or_description_and_combines_identity(self):
        button = {**BUTTON, "title": "More", "description": "Details", "label": "More"}
        legacy_only = {**BUTTON, "id": 7, "title": "Details with suffix", "label": "Details"}
        different_identifier = {**BUTTON, "id": 8, "identifier": "another", "title": "Details"}
        view = tree(button, legacy_only, different_identifier)
        select = {**OPEN, "label": "Details", "role": "AXbutton"}
        native = completed()
        engine = Harness(view, tree(button, PANEL), actions=[native])
        facts, _ = engine.run([press(select)])
        self.assertTrue(facts["ok"], facts)
        engine.act.assert_called_once_with(0, {"do": "press", "select": {**select, "include_web": True}})
        self.assertIs(facts["receipts"][0]["native"], native)

    def test_relevant_truncation_blocks_uniqueness_but_impossible_prefix_does_not(self):
        clipped = {**BUTTON, "id": 9, "title": "Det", "title_len": 7}
        engine = Harness(tree(BUTTON, clipped))
        facts, _ = engine.run([press({"label": "Details"})])
        self.assertEqual(facts["reason"], "incomplete_match")
        engine.act.assert_not_called()
        engine = Harness(tree(BUTTON, {**clipped, "title_len": 12}), tree(BUTTON, PANEL), actions=[completed()])
        facts, _ = engine.run([press({"label": "Details"})])
        self.assertTrue(facts["ok"], facts)
        facts, _ = Harness(tree({**PANEL, "value": "Tex", "value_len": 8})).run([read()])
        self.assertEqual(facts["reason"], "incomplete_panel")

    def test_postcondition_waits_for_new_evidence_before_next_action(self):
        before = tree(FIELD, BUTTON)
        after_set = tree({**FIELD, "value": "Taylor"}, BUTTON)
        final = tree(BUTTON, PANEL)
        steps = [
            {"op": "set_value", "select": QUERY, "text": "Taylor",
             "expect": {"select": QUERY, "state": "value", "value": "Taylor"}},
            press(), read(),
        ]
        engine = Harness(before, before, after_set, after_set, final, final, actions=[completed(), completed()])
        facts, raw = engine.run(steps)
        self.assertTrue(facts["ok"], facts)
        self.assertIs(raw, final)
        self.assertEqual(facts["reads"], 6)
        self.assertEqual(engine.act.call_args_list, [mock.call(0, {"do": "set_value", "text": "Taylor",
                                                                  "select": {**QUERY, "include_web": True}}),
                                                    mock.call(1, {"do": "press", "select": {**OPEN, "include_web": True}})])
        self.assertEqual([(r["postcondition"]["before"], r["postcondition"]["after"]) for r in facts["receipts"][:2]],
                         [(False, True), (False, True)])

    def test_postcondition_must_start_false_and_must_be_observable(self):
        engine = Harness(tree(BUTTON, PANEL))
        facts, _ = engine.run([press()])
        self.assertEqual(facts["reason"], "postcondition_already_true")
        self.assertTrue(facts["receipts"][0]["postcondition"]["before"])
        engine.act.assert_not_called()
        for field in ({"value": "Ta", "value_len": 6}, {}):
            node = {key: val for key, val in FIELD.items() if key != "value"}
            engine = Harness(tree(BUTTON, {**node, **field}))
            facts, _ = engine.run([press(expect={"select": QUERY, "state": "value", "value": "Taylor"})])
            self.assertEqual(facts["reason"], "unread_postcondition", facts)
            engine.act.assert_not_called()

    def test_stale_postcondition_times_out_without_replay_or_following_input(self):
        before = tree(BUTTON)
        native = completed(element_after={"title": "Message Details"})
        engine = Harness(before, before, before, actions=[native])
        facts, raw = engine.run([press(timeout_ms=150), press()])
        self.assertEqual(facts["reason"], "postcondition_timeout", facts)
        self.assertIs(raw, before)
        self.assertEqual(facts["receipts"][0]["native"]["action_outcome"], "completed")
        self.assertIs(facts["receipts"][0]["postcondition"]["after"], False)
        self.assertEqual(engine.act.call_count, 1)

    def test_unexpected_modal_stops_before_or_after_dispatch(self):
        before = tree(BUTTON)
        dialog = tree(BUTTON, SHEET)
        engine = Harness(dialog)
        facts, _ = engine.run([press()])
        self.assertEqual(facts["reason"], "unexpected_modal")
        engine.act.assert_not_called()
        engine = Harness(before, dialog, actions=[completed()])
        facts, raw = engine.run([press(), read()])
        self.assertEqual(facts["reason"], "unexpected_modal")
        self.assertTrue(facts["receipts"][0]["native"]["dispatched"])
        self.assertIs(raw, dialog)
        self.assertEqual(engine.act.call_count, 1)

    def test_named_modal_may_appear_be_read_and_then_dismissed(self):
        modal = {"label": "Message Details", "role": "Window"}
        close = {"role": "Button", "label": "Close"}
        inside = {**BUTTON, "id": 8, "parent_id": 3, "depth": 2, "title": "Close"}
        dialog = tree(BUTTON, SHEET, inside)
        before = tree(BUTTON)
        steps = [press(expect={"state": "present", "select": modal}), read(modal),
                 press(close, expect={"state": "absent", "select": modal}, modal=modal)]
        engine = Harness(before, dialog, dialog, dialog, before, actions=[completed(), completed()])
        facts, raw = engine.run(steps)
        self.assertTrue(facts["ok"], facts)
        self.assertIs(raw, before)
        self.assertEqual([row["id"] for row in facts["receipts"][1]["panel"]], [3, 8])
        self.assertEqual(engine.act.call_args_list[-1], mock.call(2, {"do": "press",
                                                                     "select": {**close, "include_web": True}}))
        outside = {**inside, "parent_id": 1, "depth": 1}
        ambiguous = tree(BUTTON, SHEET, inside, {**outside, "id": 9})
        for view, reason in ((ambiguous, "ambiguous"), (tree(SHEET, outside), "modal_context_changed")):
            engine = Harness(view)
            facts, _ = engine.run([steps[-1]])
            self.assertEqual(facts["reason"], reason, facts)
            engine.act.assert_not_called()

    def test_unknown_failed_or_refused_action_never_polls_or_replays(self):
        for native, reason in (
            (completed(ok=False, action_outcome="unknown"), "action_unknown"),
            (completed(ok=False, action_outcome="failed"), "action_failed"),
            ({"ok": False, "dispatched": False, "reason": "element_ambiguous"}, "action_refused"),
            ({"ok": False, "dispatched": False, "reason": "cancelled"}, "cancelled"),
            (completed(errors={"AXTitle:CannotComplete": 1}), "incomplete_action_search"),
            ({"ok": True, "dispatched": True}, "invalid_action_receipt"),
        ):
            with self.subTest(reason=reason):
                engine = Harness(tree(BUTTON), actions=[native])
                facts, raw = engine.run([press(), press()])
                self.assertEqual(facts["reason"], reason, facts)
                self.assertIs(facts["receipts"][0]["native"], native)
                self.assertIsNone(raw)
                self.assertEqual(engine.act.call_count, 1)
                self.assertEqual(engine.read.call_count, 1)

    def test_post_read_failure_keeps_completed_native_receipt(self):
        native = completed()
        engine = Harness(tree(BUTTON), {"ok": False, "reason": "window_not_found"}, actions=[native])
        facts, raw = engine.run([press(), press()])
        self.assertEqual(facts["reason"], "read_failed", facts)
        receipt = facts["receipts"][0]
        self.assertIs(receipt["native"], native)
        self.assertEqual(receipt["detail"]["native"]["reason"], "window_not_found")
        self.assertIsNone(raw)
        self.assertEqual(engine.act.call_count, 1)

    def test_callback_exception_records_unknown_dispatch(self):
        def broken():
            raise RuntimeError("transport closed")

        engine = Harness(tree(BUTTON), actions=[broken])
        facts, raw = engine.run([press(), press()])
        self.assertEqual(facts["reason"], "callback_error", facts)
        receipt = facts["receipts"][0]
        self.assertEqual(receipt["detail"]["callback"], "act")
        self.assertIsNone(receipt["native"]["dispatched"])
        self.assertEqual(receipt["native"]["action_outcome"], "unknown")
        self.assertIsNone(raw)
        self.assertEqual(engine.act.call_count, 1)

    def test_stop_before_input_while_waiting_and_after_completed_dispatch(self):
        engine = Harness()
        engine.stopped = True
        self.assertEqual(engine.run([press()])[0]["reason"], "cancelled")
        engine.read.assert_not_called()
        engine.act.assert_not_called()
        engine = Harness(tree())
        engine.pump.side_effect = lambda _: setattr(engine, "stopped", True)
        facts, _ = engine.run([{"op": "wait", "select": DETAILS}, press()])
        self.assertEqual(facts["reason"], "cancelled")
        self.assertEqual(facts["reads"], 1)
        engine.act.assert_not_called()

        native = completed()
        engine = Harness(tree(BUTTON))

        def stopped_act(*_):
            engine.stopped = True
            return native

        engine.act.side_effect = stopped_act
        facts, raw = engine.run([press(), press()])
        self.assertEqual(facts["reason"], "cancelled")
        self.assertIs(facts["receipts"][0]["native"], native)
        self.assertIsNone(raw)
        self.assertEqual(facts["reads"], 1)

    def test_global_deadline_blocks_dispatch_and_bounds_pump(self):
        engine = Harness(tree())
        facts, _ = engine.run([{"op": "wait", "select": DETAILS}], deadline=0.025)
        self.assertEqual(facts["reason"], "deadline", facts)
        engine.pump.assert_called_once_with(0.025)
        self.assertEqual(facts["reads"], 1)

        def slow_read():
            engine.advance(0.03)
            return tree(BUTTON)

        engine = Harness(slow_read)
        facts, _ = engine.run([press()], deadline=0.025)
        self.assertEqual(facts["reason"], "deadline", facts)
        engine.act.assert_not_called()

    def test_thousands_of_virtualized_nodes_and_partial_projection(self):
        table = {"id": 10, "parent_id": 1, "depth": 1, "role": "Table", "identifier": "virtual-rows"}
        # The complete synthetic walk exposes the mounted page only. It does not infer offscreen records.
        mounted = [{"id": i, "parent_id": 10, "depth": 2, "role": "Row", "title": f"Row {i}"}
                   for i in range(20, 5020)]
        large = tree(BUTTON, PANEL, table, *mounted, CHILD, GRANDCHILD)
        facts, raw = Harness(large).run([read()])
        self.assertTrue(facts["ok"], facts)
        self.assertIs(raw, large)
        self.assertEqual([row["id"] for row in facts["receipts"][0]["panel"]], [3, 4, 5])

        cut = tree(BUTTON, PANEL, {**table, "children_unread": 2000}, *mounted[:3000],
                   truncated=True, truncated_by=["max_nodes"])
        for step in (read(), press(), {"op": "match", "select": DETAILS, "if_missing": 1}):
            engine = Harness(cut)
            facts, raw = engine.run([step, read()])
            self.assertEqual(facts["reason"], "incomplete_tree", facts)
            self.assertIs(raw, cut)
            self.assertEqual(facts["receipts"][0]["detail"]["truncated_by"], ["max_nodes"])
            engine.act.assert_not_called()
        facts, _ = Harness(large).run([read({"identifier": "virtual-rows"})])
        self.assertEqual(facts["reason"], "panel_limit", facts)
        self.assertEqual(facts["receipts"][0]["detail"]["unit"], "nodes")

    def test_native_read_cuts_attribute_errors_and_inconsistent_tree_halt(self):
        for view, reason in (
            (tree(BUTTON, truncated=True, truncated_by=["web_content_skipped"]), "incomplete_tree"),
            (tree(BUTTON, errors={"AXIdentifier:CannotComplete": 1}), "incomplete_tree"),
            (tree({**BUTTON, "children_unread": 2}), "incomplete_tree"),
            (tree({**BUTTON, "parent_id": 999}), "invalid_tree"),
            (tree(BUTTON, BUTTON), "invalid_tree"),
            (tree(BUTTON, visited=999), "invalid_tree"),
            (tree({**BUTTON, "title_len": 0}), "invalid_tree"),
        ):
            with self.subTest(view=view):
                engine = Harness(view)
                facts, _ = engine.run([press()])
                self.assertEqual(facts["reason"], reason, facts)
                engine.act.assert_not_called()
        facts, _ = Harness(tree({**PANEL, "value": "あ" * 3000})).run([read()])
        self.assertEqual(facts["reason"], "panel_limit", facts)
        self.assertEqual(facts["receipts"][0]["detail"]["unit"], "bytes")

    def test_description_gap_does_not_prove_a_label_or_an_absence(self):
        gap = {"AXDescription:Failure": 1}
        view = tree(FIELD, errors=gap)
        label = {**QUERY, "label": "Unread description"}
        expect = {"select": QUERY, "state": "value", "value": "new"}
        write = {"op": "set_value", "select": QUERY, "text": "new", "expect": expect}
        for step in (read(label), {**write, "select": label}, {**write, "modal": label},
                     {**write, "expect": {**expect, "select": label}},
                     {**write, "expect": {"select": QUERY, "state": "absent"}},
                     {"op": "match", "select": QUERY, "if_missing": 1}, press()):
            with self.subTest(step=step):
                engine = Harness(view)
                facts, raw = engine.run([step, read(QUERY)])
                self.assertEqual(facts["reason"], "incomplete_tree", facts)
                self.assertEqual(facts["receipts"][0]["detail"]["errors"], gap)
                self.assertIs(raw, view)
                engine.act.assert_not_called()

        for raw, reason in (
            (tree(FIELD, errors={"AXDescription:CannotComplete": 1}), "incomplete_tree"),
            (tree(FIELD, errors={**gap, "AXSubrole:Failure": 1}), "incomplete_tree"),
            (tree(FIELD, errors=gap, truncated=True, truncated_by=["max_nodes"]), "incomplete_tree"),
            (tree(FIELD, {**FIELD, "id": 7}, errors=gap), "ambiguous"),
            (tree(FIELD, SHEET, errors=gap), "unexpected_modal"),
            (tree({**FIELD, "value_len": 20}, errors=gap), "unread_target_value"),
        ):
            with self.subTest(reason=reason):
                engine = Harness(raw)
                self.assertEqual(engine.run([write])[0]["reason"], reason)
                engine.act.assert_not_called()

        for raw in (tree(errors=gap), tree({**FIELD, "value_len": 20}, errors=gap)):
            engine = Harness(view, raw, actions=[completed(errors=gap)])
            facts, _ = engine.run([write, write])
            self.assertEqual(facts["reason"], "unread_postcondition", facts)
            self.assertIsNone(facts["receipts"][0]["postcondition"]["after"])
            self.assertEqual(engine.act.call_count, 1)
