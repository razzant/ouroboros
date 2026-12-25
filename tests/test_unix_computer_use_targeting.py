"""unix_computer_use: inputs addressed to an application, place receipts, bounded element reads.

The 27.10 incident class: the model pressed cmd+tab and an arrow key into whatever was in front and read
``observed_effect: true`` (the helper exited 0) as "the slide changed". Every test here fakes only the OS
boundary (``subprocess.run``: the input program, lsappinfo, wmctrl/xdotool, the native helper's JSON; ``urlopen`` toward
an OSWorld guest; ``ssh``) and asserts both directions: the guard fires (nothing is sent, no mark) and stays
quiet (one input, the mark, the place). The same receipt contract is pinned on every transport.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys

import pytest

from tests._unix_computer_use import (API, CHORD_POSTED, EVENTS_POSTED, KEYNOTE, NAMED_CHORD_POSTED, RETURN, RIGHT, SAFARI,
                                     app_dict, helper_op, inputs, is_input, key, load_plugin, mac, receipt)


# --- an input aimed at an application (macOS) -----------------------------------------------------

def test_a_targeted_key_is_sent_only_after_the_target_is_verified_in_front(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    out = receipt(api.tools["key"](keys="right", app="Keynote"))
    assert out["ok"] is True and out["observed_effect"] is True, out
    assert inputs(state) == [[RIGHT]], "exactly one input, after the switch"
    assert out["permissions_available"] == ["post_events"], "events went out: the right to post them is proved"
    assert state["helper"][0][:2] == ["activate", "Keynote"], "one helper call resolves, activates and verifies"
    assert out["target"]["requested"] == "Keynote" and out["target"]["activated"] is True and out["target"]["verified"] is True
    assert out["delivered_to"] == app_dict(KEYNOTE)
    assert out["front_before"] == app_dict(SAFARI)
    assert "front_after" not in out, "the front did not change again after the input"
    assert "no UI change" in out["note"] and "Keynote" in out["note"]


def test_a_target_that_did_not_come_forward_sends_nothing(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    out = receipt(api.tools["key"](keys="right", app="Stuck"))
    assert out["ok"] is False and "observed_effect" not in out, out
    assert out["reason"] == "not_frontmost_after_activate" and "Safari" in out["error"] and "input was not sent" in out["error"]
    assert "Ask the owner to select the requested window manually" in out["error"]
    assert out["target"]["verified"] is False and inputs(state) == [], "the guard fires: no input at all"


@pytest.mark.parametrize("query, reason", [("NoSuchApp", "not_running"), ("Term", "ambiguous")])
def test_an_unresolved_target_refuses_before_any_input(tmp_path, monkeypatch, query, reason):
    module, api, state = mac(tmp_path, monkeypatch)
    out = receipt(api.tools["click"](x=10, y=20, raw=True, app=query))
    assert out["ok"] is False and out["reason"] == reason and "observed_effect" not in out, out
    assert inputs(state) == []
    if reason == "ambiguous":
        assert [c["app"] for c in out["candidates"]] == ["Terminal", "Termius"] and "pid:" in out["error"]


def test_an_untargeted_input_keeps_working_and_names_who_received_it(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    out = receipt(api.tools["key"](keys="right"))
    assert out["ok"] is True and out["observed_effect"] is True
    assert inputs(state) == [[RIGHT]] and state["helper"] == [], "no activation without app="
    assert out["delivered_to"]["app"] == "Safari" and "target" not in out and "front_before" not in out
    # app="" is what a voice model sends for an unused optional field: identical to omitting it.
    state["calls"].clear()
    out2 = receipt(api.tools["key"](keys="right", app=""))
    assert out2["delivered_to"]["app"] == "Safari" and state["helper"] == []


def test_without_lsappinfo_the_place_is_unknown_and_the_input_still_goes(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch, lsappinfo=False)
    out = receipt(api.tools["key"](keys="return"))
    assert out["ok"] is True and out["observed_effect"] is True
    assert out["delivered_to"] == "unknown" and "unknown" in out["note"] and "front_after" not in out
    assert inputs(state) == [[RETURN]]


def test_a_front_change_after_the_input_is_reported(tmp_path, monkeypatch):
    def switch(argv, state):
        state["front"] = KEYNOTE  # cmd+tab moved the front
    module, api, state = mac(tmp_path, monkeypatch, on_input=switch)
    out = receipt(api.tools["key"](keys="cmd+tab"))
    assert out["delivered_to"]["app"] == "Safari" and out["front_after"]["app"] == "Keynote", out


def test_a_refused_input_is_an_honest_failure(tmp_path, monkeypatch):
    """Without the right to post input events the input program posts nothing, says so on stderr and exits 0: the
    receipt is a refusal (nothing was sent) with the one structured field naming the grant only the owner can give."""
    warning = "WARNING: Accessibility privileges not enabled (no right to post input events); nothing was sent\n"
    module, api, state = mac(tmp_path, monkeypatch, events=(0, "", warning))
    out = receipt(api.tools["key"](keys="right"))
    assert out["ok"] is False and "observed_effect" not in out and out["dispatched"] is False, out
    assert out["reason"] == "permission_denied" and out["permission"] == {"accessibility": "untrusted", "source": "helper stderr"}
    assert out["refusal"] == {"capability_unavailable": True, "permission": "post_events", "repair": "owner",
                              "where": "System Settings > Privacy & Security > Accessibility"}, out
    assert "Accessibility" in out["helper_stderr"] and "not sent" in out["note"] and out["front"]["app"] == "Safari"
    # A switch observed before the dropped input keeps its own mark.
    out = receipt(api.tools["key"](keys="right", app="Keynote"))
    assert out["ok"] is False and out["reason"] == "permission_denied" and out["observed_effect"] is True and out["activation_done"] is True
    # Other stderr noise is kept beside a successful dispatch.
    module, api, state = mac(tmp_path, monkeypatch, events=(0, EVENTS_POSTED, "some note\n"))
    out = receipt(api.tools["key"](keys="right"))
    assert out["ok"] is True and out["observed_effect"] is True and out["helper_stderr"] == "some note" and "refusal" not in out
    assert out["permissions_available"] == ["post_events"]
    # An exit 0 that answers nothing (a program that printed no count) is a dispatch, not evidence of the grant.
    module, api, state = mac(tmp_path, monkeypatch, events=(0, "", ""))
    out = receipt(api.tools["key"](keys="right"))
    assert out["ok"] is True and out["dispatched"] is True and "permissions_available" not in out, out
    # The chord program prints no count: its line naming the key it pressed is the evidence, for a shortcut and a paste.
    cases = (("key", {"keys": "cmd+g"}, NAMED_CHORD_POSTED, CHORD_POSTED),
             ("type_text", {"text": "x", "via": "paste"}, CHORD_POSTED, NAMED_CHORD_POSTED))
    for tool, args, producer, other_method in cases:
        for chord, proof in ((producer, ["post_events"]), ("", None), ("diagnostic mentions " + producer, None), (other_method, None)):
            module, api, _ = mac(tmp_path, monkeypatch, chord=(0, "", chord))
            out = receipt(api.tools[tool](**args))
            assert out["ok"] is True and out.get("permissions_available") == proof, (chord, out)


def test_a_text_that_posts_nothing_has_no_mark_and_one_stopped_part_way_keeps_its_count(tmp_path, monkeypatch):
    empty = '{"posted":0,"method":"unicode_events","chars_total":0,"chars_sent":0,"override_only":0}\n'
    module, api, state = mac(tmp_path, monkeypatch, events=(0, empty, ""))
    out = receipt(api.tools["type_text"](text=""))
    assert out["ok"] is True and "observed_effect" not in out and out["posted"] == 0 and "posted nothing" in out["note"], out
    stopped = ("typed 2 of 9 character(s)\n__POSTED__ "
               '{"posted":4,"method":"unicode_events","chars_total":9,"chars_sent":2,"override_only":0}\n'
               "execution error: Error: the input program reached its own deadline (8000 ms) after 4 event(s) (-2700)\n")
    module, api, state = mac(tmp_path, monkeypatch, events=(1, "", stopped))
    cut = receipt(api.tools["type_text"](text="Привет мир"))
    assert cut["ok"] is False and cut["observed_effect"] is True and (cut["chars_sent"], cut["chars_total"]) == (2, 9), cut
    assert cut["posted"] == 4 and "4 event(s) (2 of 9 characters)" in cut["note"] and "deadline" in cut["error"]
    # The receipt shows what was typed as typed, not as a six-times-longer escaped spec (REVP1 P18).
    module, api, state = mac(tmp_path, monkeypatch)
    sent = receipt(api.tools["type_text"](text="Привет " * 80))
    assert "Привет" in sent["cmd"][-1] and "\\u" not in sent["cmd"][-1] and len(sent["cmd"][-1]) < 700, sent["cmd"][-1][:200]


def test_a_sequence_with_a_character_no_key_gives_sends_no_step_and_keeps_its_switch(tmp_path, monkeypatch):
    """key("return Ж") on ABC used to press Return (a form could go) and then refuse Ж: now every character of the
    sequence is looked up in one call that posts nothing, after the switch to the target (with a layout per document
    it is the target's layout that counts) and before any step. The switch keeps its own mark; an unread lookup
    refuses the same way."""
    missing = (0, '{"layout":"com.apple.keylayout.ABC","post_events":true,"missing":["Ж"],"missing_command":[]}\n', "")
    module, api, state = mac(tmp_path, monkeypatch, resolved=missing)
    out = receipt(api.tools["key"](keys="return Ж", app="Keynote"))
    assert out["ok"] is False and out["reason"] == "untypable_characters" and out["untyped"] == ["Ж"], out
    assert out["dispatched"] is False and out["steps_done"] == 0 and inputs(state) == [], state
    assert state["resolved"] == [{"op": "resolve", "chars": ["Ж"], "command_chars": []}]
    activated = next(i for i, argv in enumerate(state["calls"]) if any(p.endswith("macos_native.py") for p in argv))
    looked_up = next(i for i, argv in enumerate(state["calls"]) if '"op":"resolve"' in argv[-1])
    assert activated < looked_up, "the lookup reads the layout of the verified target, after the switch"
    assert out["activation_done"] is True and out["observed_effect"] is True and "switch to Keynote" in out["note"], out
    for answer in ((0, "", ""), (1, "", "execution error")):
        module, api, state = mac(tmp_path, monkeypatch, resolved=answer)
        unread = receipt(api.tools["key"](keys="return Ж"))
        assert unread["reason"] == "layout_unread" and unread["dispatched"] is False and inputs(state) == [], unread
    module, api, state = mac(tmp_path, monkeypatch)
    whole = receipt(api.tools["key"](keys="return Ж", app="Keynote"))
    assert whole["ok"] is True and inputs(state) == [[RETURN], [key(None, char="Ж")]], (whole, inputs(state))


def test_a_switch_during_the_lookup_stops_the_sequence_before_its_first_key(tmp_path, monkeypatch):
    """The lookup is a process of its own between the switch and step 1: if the front changes meanwhile, the first
    key is not sent to whoever is in front, and the receipt names who was there, never the unverified target."""
    module, api, state = mac(tmp_path, monkeypatch)
    fake = module.subprocess.run

    def run(cmd, *a, **k):
        argv = [str(part) for part in cmd]
        if argv[:1] == ["osascript"] and '"op":"resolve"' in argv[-1]:
            state["front"] = SAFARI  # the owner clicks another window while the layout is read
        return fake(cmd, *a, **k)
    monkeypatch.setattr(module.subprocess, "run", run)
    out = receipt(api.tools["key"](keys="a b", app="Keynote"))
    assert out["ok"] is False and out["reason"] == "target_lost" and out["steps_done"] == 0 and inputs(state) == [], out
    # The front at the refusal, as the step read it after the lookup: not the target the switch had verified before.
    assert out["activation_done"] is True and out["front"] == app_dict(SAFARI) and "delivered_to" not in out, out
    module, api, state = mac(tmp_path, monkeypatch)
    kept = receipt(api.tools["key"](keys="a b", app="Keynote"))
    assert kept["ok"] is True and inputs(state) == [[key(None, char="a")], [key(None, char="b")]], kept
    assert kept["delivered_to"] == app_dict(KEYNOTE) and kept["permissions_available"] == ["post_events"], kept


def test_an_untargeted_sequence_names_the_application_its_keys_reached(tmp_path, monkeypatch):
    """Without app= the keys go to whoever is in front: when that changes during the lookup, both keys reach the new
    front application, and the receipt says so instead of naming the one in front before the lookup."""
    module, api, state = mac(tmp_path, monkeypatch, front=SAFARI)
    fake = module.subprocess.run

    def run(cmd, *a, **k):
        if [str(part) for part in cmd][:1] == ["osascript"] and '"op":"resolve"' in str(cmd[-1]):
            state["front"] = KEYNOTE
        return fake(cmd, *a, **k)
    monkeypatch.setattr(module.subprocess, "run", run)
    out = receipt(api.tools["key"](keys="a b"))
    assert out["ok"] is True and inputs(state) == [[key(None, char="a")], [key(None, char="b")]], out
    assert out["delivered_to"] == app_dict(KEYNOTE) and out["front_before"] == app_dict(SAFARI), out
    assert "steps_delivered_to" not in out, "both steps reached the same application"


def test_an_unreadable_layout_is_its_own_refusal_not_a_missing_key(tmp_path, monkeypatch):
    unread = "WARNING: the active keyboard layout could not be read (no layout data); nothing was sent\n"
    module, api, state = mac(tmp_path, monkeypatch, events=(0, "", unread))
    out = receipt(api.tools["key"](keys="ctrl+a"))
    assert out["ok"] is False and out["reason"] == "layout_unread" and out["dispatched"] is False and "untyped" not in out, out
    assert "could not be read" in out["error"] and "not sent" in out["note"]
    # A Command shortcut goes through the chord program, whose refusal wraps the same words in its key-code line.
    chord = "Unable to get key code for a (the active keyboard layout could not be read); the Command chord was not sent\n"
    module, api, state = mac(tmp_path, monkeypatch, chord=(0, "", chord))
    out = receipt(api.tools["key"](keys="cmd+a"))
    assert out["ok"] is False and out["reason"] == "layout_unread" and out["dispatched"] is False and "untyped" not in out, out
    assert "shortcut was not sent" in out["error"], out


def test_an_element_act_without_accessibility_carries_the_one_refusal_field(tmp_path, monkeypatch):
    def helper(args, state):
        if args[0] == "element":
            return {"ok": False, "reason": "accessibility_untrusted", "dispatched": False, "target": app_dict(KEYNOTE)}
        return {"ok": False, "error": "no fake"}
    module, api, state = mac(tmp_path, monkeypatch, helper=helper)
    out = receipt(api.tools["element_act"](app="Keynote", do="press", select={"identifier": "qa.commit"}))
    assert out["ok"] is False and out["dispatched"] is False and out["refusal"]["permission"] == "accessibility", out


def test_text_goes_in_any_layout_and_a_key_the_layout_lacks_is_an_honest_refusal(tmp_path, monkeypatch):
    """Measured on the live probe (27.10.2026): under a Cyrillic layout the former typing helper typed none of
    'ouroboros probe'. Text now goes as Unicode key events (#63), so no layout refuses it; the receipt says how many
    characters had no key of their own. A key chord still needs a key, and its refusal names the layout."""
    answer = '{"posted":30,"method":"unicode_events","chars_total":15,"chars_sent":15,"override_only":15}\n'
    module, api, state = mac(tmp_path, monkeypatch, events=(0, answer, ""))
    out = receipt(api.tools["type_text"](text="ouroboros probe"))
    assert out["ok"] is True and out["observed_effect"] is True and out["method"] == "unicode_events", out
    assert (out["chars_sent"], out["chars_total"], out["override_only"]) == (15, 15, 15) and "clipboard_replaced" not in out
    assert inputs(state) == [[{"op": "type", "text": "ouroboros probe", "interval_ms": 0}]]
    stderr = "Unable to get key code for s (no key of com.apple.keylayout.Russian gives s alone or with Shift or Option); nothing was sent\n"
    module, api, state = mac(tmp_path, monkeypatch, events=(0, "", stderr))
    shortcut = receipt(api.tools["key"](keys="cmd+shift+s"))  # Command alone with one character is the chord program's
    assert shortcut["reason"] == "untypable_characters" and "layout" in shortcut["error"] and shortcut["dispatched"] is False
    assert shortcut["untyped"] == ["s"] and "not sent" in shortcut["note"] and "observed_effect" not in shortcut, shortcut
    # The paste chord says the same words when no key of the layout gives v under Command (measured: Turkmen), and
    # posts nothing; the clipboard write before it stands.
    refusal = ("Unable to get key code for v (no key of com.apple.keylayout.Turkmen gives v under Command); "
               "the paste chord was not sent\n")
    module, api, state = mac(tmp_path, monkeypatch, chord=(0, "", refusal))
    pasted = receipt(api.tools["type_text"](text="x", via="paste"))
    assert pasted["reason"] == "untypable_characters" and "paste chord" in pasted["error"] and "via=paste" not in pasted["error"]
    assert "V under Command" in pasted["error"] and pasted["untyped"] == ["v"] and inputs(state) == [], pasted
    assert pasted["clipboard_done"] is True and pasted["observed_effect"] is True and "not sent" in pasted["note"], "the write before it stands"
    module, api, state = mac(tmp_path, monkeypatch)
    assert receipt(api.tools["type_text"](text="ouroboros probe"))["observed_effect"] is True, "a clean dispatch keeps the mark"


def test_an_activation_that_ran_before_a_failed_input_keeps_its_mark_and_says_the_input_is_unknown(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch, events=(1, "", "boom"))
    out = receipt(api.tools["key"](keys="right", app="Keynote"))
    assert out["ok"] is False and out["observed_effect"] is True and out["activation_done"] is True, out
    assert out["target"]["activated"] is True and out["error"] == "boom"
    assert "delivered_to" not in out and out["front_at_dispatch"]["app"] == "Keynote"
    assert "unknown" in out["note"] and "dispatched while" not in out["note"] and "switch to Keynote" in out["note"]


# --- key sequences: one switch, every later step re-checked, every recipient named ---------------

def test_a_key_sequence_brings_the_target_forward_once_and_rechecks_before_each_step(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    out = receipt(api.tools["key"](keys="down down return", app="Keynote"))
    assert out["ok"] is True and out["steps"] == 3 and out["observed_effect"] is True
    assert [args[0] for args in state["helper"]] == ["activate"], "one activation for the whole sequence"
    assert len(inputs(state)) == 3 and out["target"]["activated"] is True and out["delivered_to"]["app"] == "Keynote"
    assert "steps_delivered_to" not in out and "no UI change" in out["note"]
    reads = [argv for argv in state["calls"] if argv[:2] == ["lsappinfo", "front"]]
    assert len(reads) >= 2, "the front is read again before the later steps"


def test_a_targeted_sequence_stops_when_its_app_leaves_the_front(tmp_path, monkeypatch):
    """The 27.10 shape inside one call: cmd+tab (sent to Keynote) moves the front to Safari; the arrow is NOT sent."""
    def switch(argv, state):
        if json.loads(argv[-1])["ops"][0].get("code") == 48:
            state["front"] = SAFARI
    module, api, state = mac(tmp_path, monkeypatch, on_input=switch)
    out = receipt(api.tools["key"](keys="cmd+tab right", app="Keynote"))
    assert out["ok"] is False and out["reason"] == "target_lost" and out["steps_done"] == 1 and out["steps_total"] == 2, out
    assert inputs(state) == [[key(48, "cmd")]], "the arrow was never sent"
    assert out["observed_effect"] is out["activation_done"] is True, "both the switch and the first step ran"
    assert out["delivered_to"]["app"] == "Keynote" and out["front"]["app"] == "Safari" and out["front_after"]["app"] == "Safari"
    assert "no longer in front" in out["error"] and "nothing more was sent" in out["error"]


def test_an_untargeted_sequence_names_every_recipient_when_they_differ(tmp_path, monkeypatch):
    def switch(argv, state):
        if json.loads(argv[-1])["ops"][0].get("code") == 48:
            state["front"] = KEYNOTE
    module, api, state = mac(tmp_path, monkeypatch, on_input=switch)
    out = receipt(api.tools["key"](keys="cmd+tab right"))
    assert out["ok"] is True and out["steps"] == 2 and len(inputs(state)) == 2
    assert out["delivered_to"]["app"] == "Safari" and out["front_after"]["app"] == "Keynote"
    assert [r["app"] for r in out["steps_delivered_to"]] == ["Safari", "Keynote"], out


def test_a_sequence_refused_at_its_first_step_carries_the_refusal(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    out = receipt(api.tools["key"](keys="down return", app="Term"))
    assert out["ok"] is False and out["reason"] == "ambiguous" and [c["app"] for c in out["candidates"]] == ["Terminal", "Termius"]
    assert inputs(state) == [] and "observed_effect" not in out


def test_mouse_up_and_move_never_change_the_front(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    for tool in ("mouse_up", "move"):
        assert "app" not in api.meta[tool]["schema"]["properties"], tool
    out = receipt(api.tools["mouse_down"](x=5, y=6, raw=True, app="Keynote"))
    assert out["ok"] is True and out["target"]["activated"] is True and inputs(state)[-1] == [{"op": "button", "down": True, "button": "left", "x": 5, "y": 6}]


# --- activate_app ---------------------------------------------------------------------------------

def test_activate_app_marks_only_a_switch_it_observed(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    out = receipt(api.tools["activate_app"](app="Keynote"))
    assert out["ok"] is True and out["activated"] is True and out["observed_effect"] is True
    assert out["front"]["app"] == "Keynote" and out["front_before"]["app"] == "Safari" and inputs(state) == []
    again = receipt(api.tools["activate_app"](app="Keynote"))
    assert again["ok"] is True and again["activated"] is False and "observed_effect" not in again, "already in front: no effect"
    assert again["target"]["already_front"] is True and again["target"]["verified"] is True
    refused = receipt(api.tools["activate_app"](app="Stuck"))
    assert refused["ok"] is False and "observed_effect" not in refused and refused["reason"] == "not_frontmost_after_activate"
    assert receipt(api.tools["activate_app"](app=""))["ok"] is False


def test_activate_app_does_not_claim_a_switch_when_the_previous_front_was_unknown(tmp_path, monkeypatch):
    def helper(args, state):
        return {"ok": True, "target": app_dict(KEYNOTE), "front_before": None, "front": app_dict(KEYNOTE),
                "activated": None, "verified": True, "method": "ax_frontmost", "waited_ms": 90}
    module, api, state = mac(tmp_path, monkeypatch, helper=helper)
    out = receipt(api.tools["activate_app"](app="Keynote"))
    assert out["ok"] is True and out["activated"] is None and "observed_effect" not in out and "unknown" in out["note"]
    sent = receipt(api.tools["key"](keys="right", app="Keynote"))
    assert sent["ok"] is True and sent["observed_effect"] is True and sent["target"]["verified"] is True, "verified in front: the input goes"


# --- window_list, capabilities, ax_tree ------------------------------------------------------------

def test_window_list_names_the_front_and_the_scriptable_apps(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    out = receipt(api.tools["window_list"]())
    assert out["ok"] is True and out["frontmost"]["app"] == "Safari" and out["titles_available"] is True
    rows = {row["app"]: row for row in out["windows"]}
    assert rows["Keynote"]["frontmost"] is False and rows["Keynote"]["scriptable"] is True
    assert rows["Safari"]["windows"][0]["title"] == "Ouroboros"
    only = receipt(api.tools["window_list"](app="keynote"))
    assert [row["app"] for row in only["windows"]] == ["Keynote"]
    # The helper not answering is a failure, not an empty list.
    module, api, state = mac(tmp_path, monkeypatch, helper=lambda args, st: {"ok": False, "error": "no answer"})
    out = receipt(api.tools["window_list"]())
    assert out["ok"] is False and "windows" not in out and out["frontmost"]["app"] == "Safari"


def test_capabilities_report_real_grants_and_targeting(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    caps = receipt(api.tools["capabilities"]())
    assert caps["permission_state_verified"] is True
    assert caps["permissions"] == {"accessibility": "trusted", "screen_recording": "granted", "post_events": "granted", "listen_events": "denied"}
    assert ["perms"] in state["helper"] and "permissions_available" not in caps
    assert not any(argv[0].rsplit("/", 1)[-1] == "osascript" for argv in state["calls"])
    assert caps["frontmost"]["app"] == "Safari" and caps["targeting"]["app"] == "supported"
    helper_calls = [argv for argv in state["calls"] if any(p.endswith("macos_native.py") for p in argv)]
    assert helper_calls
    for argv in helper_calls:
        script_index = next(i for i, p in enumerate(argv) if p.endswith("macos_native.py"))
        assert argv[1:script_index] == ["-I", "-B"], "isolated helpers must not modify their signed interpreter bundle"
    module, api, state = mac(tmp_path, monkeypatch, helper=lambda args, st: {"ok": False, "error": "no answer"})
    caps = receipt(api.tools["capabilities"]())
    assert caps["permission_state_verified"] is False and "error" in caps["permissions"] and caps["targeting"]["app"] == "unavailable"


def test_ax_tree_reads_a_named_app_without_bringing_it_forward(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    out = receipt(api.tools["ax_tree"](app="Keynote", max_nodes=40, timeout_ms=500))
    assert out["ok"] is True and out["app"]["pid"] == 200 and out["window"] == "Deck.key" and "target" not in out
    assert [args[0] for args in state["helper"]] == ["observe"], "resolve and read in one helper process; never activate"
    assert json.loads(state["helper"][0][1]) == {"app": "Keynote", "max_nodes": 40, "timeout_ms": 500, "root": "window",
                                                 "include_web": False, "text_limit": 200, "window": ""}
    assert state["front"] == SAFARI, "reading does not move the front"
    missing = receipt(api.tools["ax_tree"](app="Nope"))
    assert missing["ok"] is False and missing["reason"] == "not_running"


# --- type_text via=paste and the display transform -------------------------------------------------

def test_type_text_via_paste_writes_the_clipboard_after_the_target_is_verified(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    out = receipt(api.tools["type_text"](text="Привет, мир " * 40, via="paste", app="Keynote"))
    assert out["ok"] is True and out["method"] == "paste" and out["clipboard_replaced"] is True
    # #2589: the chord is the Command-plane key of the active layout, posted by the chord program, never a typed "v".
    assert state["clipboard"].startswith("Привет") and inputs(state) == [] and state["chords"] == [list(module.PASTE_CHORD_ARGV)]
    assert state["clipboard_contract"] == ("utf-8", "en_US.UTF-8"), "UTF-8 bytes, pbcopy told so whatever it inherited"
    assert out["cmd"] == list(module.PASTE_CHORD_ARGV) and out["cmd"][-1].endswith("paste_chord.js"), "the receipt names what ran"
    assert out["helper_stderr"] == CHORD_POSTED.strip() and out["delivered_to"]["app"] == "Keynote"
    activate_at = next(i for i, argv in enumerate(state["calls"]) if any(p.endswith("macos_native.py") for p in argv))
    copy_at = next(i for i, argv in enumerate(state["calls"]) if argv[0] == "pbcopy")
    chord_at = next(i for i, argv in enumerate(state["calls"]) if argv[0] == "osascript")
    assert activate_at < copy_at < chord_at, "the clipboard is written only after the target is verified in front"
    plain = receipt(api.tools["type_text"](text="hi"))
    assert plain["ok"] is True and inputs(state)[-1] == [{"op": "type", "text": "hi", "interval_ms": 0}]
    assert plain["method"] == "unicode_events" and "clipboard_replaced" not in plain
    # A refusal leaves the owner's clipboard alone and says nothing was sent.
    module, api, state = mac(tmp_path, monkeypatch)
    refused = receipt(api.tools["type_text"](text="secret", via="paste", app="NoSuchApp"))
    assert refused["ok"] is False and state["clipboard"] is None and inputs(state) == [] and state["chords"] == []
    assert receipt(api.tools["type_text"](text="x", via="clipboard"))["ok"] is False, "an unknown via is refused, not typed"


def test_screenshot_transform_uses_display_bounds_and_the_target_display(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "_png_dimensions", lambda _p: (3456, 2234))
    out = receipt(api.tools["screenshot"](job_id="main"))
    assert out["ok"] is True and out["display"]["index"] == 1 and out["display"]["selected_by"] == "default"
    tf = out["coord_transform"]
    assert (tf["input_w"], tf["input_h"], tf["ox"], tf["oy"]) == (1728, 1117, 0, 0) and tf["approx"] is False
    assert inputs(state) == [] and ["screencapture", "-x", out["full_resolution_path"]] in state["calls"]
    # app= : the display holding that app's window is captured and the transform carries its origin.
    out = receipt(api.tools["screenshot"](job_id="deck", app="Keynote"))
    assert out["display"]["index"] == 2 and out["display"]["selected_by"] == "app" and out["app"]["pid"] == 200
    assert any(argv[:4] == ["screencapture", "-x", "-D", "2"] for argv in state["calls"])
    assert (out["coord_transform"]["ox"], out["coord_transform"]["oy"]) == (1728, 0)
    click = receipt(api.tools["click"](x=100, y=50, observation_id=out["observation_id"]))
    assert click["ok"] is True
    sx = out["coord_transform"]["sx"]
    assert inputs(state)[-1] == [{"op": "click", "x": round(100 * sx) + 1728, "y": round(50 * out["coord_transform"]["sy"]),
                                  "button": "left", "count": 1}]


def test_a_display_capture_without_the_screen_recording_grant_is_refused_and_one_with_it_is_taken(tmp_path, monkeypatch):
    """screencapture exits 0 without the grant and writes only the wallpaper; the display list reads the grant
    (prompt-free) and the screenshot refuses before capturing, with the one structured refusal field."""
    def helper(recording):
        def answer(args, state):
            if args[0] == "displays":
                return {"ok": True, "screen_recording": recording,
                        "displays": [{"id": 1, "main": True, "x": 0, "y": 0, "width": 1728, "height": 1117, "index": 1}]}
            return {"ok": False, "error": "no fake"}
        return answer
    module, api, state = mac(tmp_path, monkeypatch, helper=helper("denied"))
    out = receipt(api.tools["screenshot"](job_id="denied"))
    assert not any(argv[0].rsplit("/", 1)[-1] == "osascript" for argv in state["calls"])
    assert out["ok"] is False and out["reason"] == "permission_denied" and out["note"] == "nothing was captured", out
    assert out["refusal"] == {"capability_unavailable": True, "permission": "screen_recording", "repair": "owner",
                              "where": "System Settings > Privacy & Security > Screen & System Audio Recording"}
    assert not any(argv[0] == "screencapture" for argv in state["calls"]) and "auto_attach_image" not in out
    module, api, state = mac(tmp_path, monkeypatch, helper=helper("granted"))
    taken = receipt(api.tools["screenshot"](job_id="granted"))
    assert not any(argv[0].rsplit("/", 1)[-1] == "osascript" for argv in state["calls"])
    assert taken["ok"] is True and "refusal" not in taken and any(argv[0] == "screencapture" for argv in state["calls"])
    assert taken["permissions_available"] == ["screen_recording"] and "permissions_available" not in out
    # An unread preflight still captures (a wrong refusal would cost a working screenshot) but proves nothing.
    module, api, state = mac(tmp_path, monkeypatch, helper=helper("unknown"))
    unproved = receipt(api.tools["screenshot"](job_id="unknown"))
    assert not any(argv[0].rsplit("/", 1)[-1] == "osascript" for argv in state["calls"])
    assert unproved["ok"] is True and "permissions_available" not in unproved, unproved
    assert unproved["screen_recording"] == "unknown" and "wallpaper" in unproved["note"], unproved
    assert unproved["display"]["selected_by"] == "default" and unproved["mapped_input_available"] is True
    assert [argv[0] for argv in state["calls"]].count("screencapture") == 1


# --- registration -------------------------------------------------------------------------------

def test_surface_exposes_targeting_on_input_tools(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    assert "activate_app" in api.tools and "element_act" in api.tools and "clear_active_connection" not in api.tools
    assert len(api.tools) == 25
    for tool in ("click", "double_click", "triple_click", "left_click_drag", "mouse_down", "type_text", "key", "hold_key", "scroll"):
        assert api.meta[tool]["schema"]["properties"]["app"] == {"type": "string", "default": ""}, tool
    assert "window under the pointer receives the wheel" in api.meta["scroll"]["description"], "app= does not pick the wheel's window"
    assert "their characters after the switch in the target's layout" in api.meta["key"]["description"]
    assert "characters are validated before activation" not in api.meta["key"]["description"]
    lead = api.meta["key"]["description"]
    assert lead.startswith("Press keys in the front app or app=") and "not that the app reacted" in lead[:120]
    assert "run_command" in lead
    for tool in ("click", "double_click", "triple_click", "left_click_drag", "mouse_down", "hold_key", "scroll"):
        assert "app=" in api.meta[tool]["description"][:120], tool
    assert all(api.meta[tool]["timeout_sec"] >= 45 for tool in ("click", "key", "type_text", "activate_app")), "a switch plus an input fits the budget"


# --- Linux X11 ----------------------------------------------------------------------------------

WMCTRL = ("0x00000001  0 4242 10 20 800 600 navigator.Firefox host Browser - Docs\n"
          "0x00000002  0 5151 0 0 1024 768 keynote.Keynote host Deck\n"
          "0x00000003  0 5151 0 0 300 200 keynote.Keynote host Inspector\n")
TITLES = {"1": "Browser - Docs", "2": "Deck", "3": "Inspector"}
PIDS = {"1": "4242", "2": "5151", "3": "5151"}


def x11(tmp_path, monkeypatch, *, active="1", xdotool=True, switch_to=None, wmctrl=True):
    """A faked X11 desktop: ``xdotool getactivewindow`` prints the active window id (decimal), wmctrl the rows."""
    module = load_plugin()
    # This fixture models X11 on hosts that need not have libX11 installed.
    monkeypatch.setattr(module._ComputerUse, "_x11_keysym", staticmethod(lambda _name: None))
    monkeypatch.setattr(module, "_platform", lambda: "linux")
    monkeypatch.setattr(module, "_session_type", lambda: "x11")
    tools = ({"wmctrl"} if wmctrl else set()) | ({"xdotool"} if xdotool else set())
    monkeypatch.setattr(module, "_which", lambda name: f"/usr/bin/{name}" if name in tools else "")
    monkeypatch.setattr(module.time, "sleep", lambda _s: None)
    state = {"active": active, "calls": []}

    def run(cmd, *a, **k):
        argv = [str(part) for part in cmd]
        state["calls"].append(argv)
        if argv == ["wmctrl", "-lpxG"]:
            return subprocess.CompletedProcess(argv, 0, WMCTRL, "")
        if argv[:3] == ["wmctrl", "-i", "-a"]:
            if switch_to is not None:
                state["active"] = switch_to
            return subprocess.CompletedProcess(argv, 0, "", "")
        if argv == ["xdotool", "getactivewindow"]:
            return subprocess.CompletedProcess(argv, 0 if state["active"] else 1, (state["active"] + "\n") if state["active"] else "", "")
        if argv[:2] == ["xdotool", "getwindowpid"]:
            return subprocess.CompletedProcess(argv, 0, PIDS.get(argv[2], "") + "\n", "")
        if argv[:2] == ["xdotool", "getwindowname"]:
            return subprocess.CompletedProcess(argv, 0, TITLES.get(argv[2], "") + "\n", "")
        assert argv[:2] != ["xdotool", "getwindowclassname"], "the reader must not depend on a command old xdotool builds lack"
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(module.subprocess, "run", run)
    api = API(tmp_path / "state")
    module.register(api)
    return module, api, state


@pytest.mark.parametrize("after_switch", [False, True])
def test_x11_key_checks_stop_after_resolution_and_before_input(tmp_path, monkeypatch, after_switch):
    from tests._unix_computer_use import CONTINUE, STOPPED, StopAPI

    module, _, state = x11(tmp_path, monkeypatch, switch_to="2")
    calls = state["calls"]
    api = StopAPI(tmp_path / "state", calls, [CONTINUE, STOPPED] if after_switch else [STOPPED])
    module.register(api)
    out = receipt(api.tools["key"](keys="right", app=KEYNOTE[0]))
    first = calls.index(["get_stop_state"])
    assert calls[first - 1] == ["xdotool", "getactivewindow"]
    assert (["wmctrl", "-i", "-a", "0x00000002"] in calls) is after_switch
    assert not any(cmd[:2] == ["xdotool", "key"] for cmd in calls)
    assert out["status"] == "stopped" and out["target"]["activated"] is after_switch
    assert out.get("observed_effect", False) is after_switch and out.get("activation_done", False) is after_switch


def test_x11_targeted_key_activates_through_wmctrl_and_verifies_with_xdotool(tmp_path, monkeypatch):
    module, api, state = x11(tmp_path, monkeypatch, switch_to="2")
    out = receipt(api.tools["key"](keys="right", app="Keynote"))
    assert out["ok"] is True and out["observed_effect"] is True, out
    assert ["wmctrl", "-i", "-a", "0x00000002"] in state["calls"]
    assert [argv for argv in state["calls"] if argv[:2] == ["xdotool", "key"]] == [["xdotool", "key", "Right"]]
    assert out["target"]["activated"] is True and out["target"]["verified"] is True
    assert out["delivered_to"] == {"window_id": "0x00000002", "pid": 5151, "app": "keynote.Keynote", "title": "Deck"}
    assert out["front_before"]["pid"] == 4242
    module, api, state = x11(tmp_path, monkeypatch)  # Firefox is already in front: no switch, one key
    already = receipt(api.tools["key"](keys="right", app="Firefox"))
    assert already["ok"] is True and already["target"]["activated"] is False and already["target"]["already_front"] is True
    assert not any(argv[:3] == ["wmctrl", "-i", "-a"] for argv in state["calls"])


def test_x11_refuses_when_the_switch_cannot_be_verified_or_matched(tmp_path, monkeypatch):
    module, api, state = x11(tmp_path, monkeypatch)  # wmctrl runs, xdotool keeps answering Firefox
    out = receipt(api.tools["key"](keys="right", app="Keynote"))
    assert out["ok"] is False and out["reason"] == "not_frontmost_after_activate" and "observed_effect" not in out
    assert not any(argv[:2] == ["xdotool", "key"] for argv in state["calls"])
    missing = receipt(api.tools["key"](keys="right", app="Emacs"))
    assert missing["ok"] is False and missing["reason"] == "not_running" and "keynote.Keynote" in missing["running"]


def test_x11_sends_nothing_when_the_front_cannot_be_read_after_the_switch(tmp_path, monkeypatch):
    module, api, state = x11(tmp_path, monkeypatch, switch_to="")  # the switch ran; xdotool then names no window
    out = receipt(api.tools["key"](keys="right", app="Keynote"))
    assert out["ok"] is False and out["reason"] == "front_unread" and "observed_effect" not in out, out
    assert not any(argv[:2] == ["xdotool", "key"] for argv in state["calls"]) and "delivered_to" not in out
    assert out["target"]["activated"] is None and out["target"]["verified"] is False
    unread = receipt(api.tools["activate_app"](app="Keynote"))
    assert unread["ok"] is False and unread["reason"] == "front_unread" and "front" not in unread and "observed_effect" not in unread


def test_x11_matches_a_class_or_title_exactly_and_never_a_substring(tmp_path, monkeypatch):
    module, api, state = x11(tmp_path, monkeypatch)
    out = receipt(api.tools["key"](keys="right", app="Docs"))  # only Firefox's TITLE contains it
    assert out["ok"] is False and out["reason"] == "not_running" and "observed_effect" not in out
    assert out["candidates"][0]["app"] == "navigator.Firefox" and "exact" in out["error"]
    assert not any(argv[:2] == ["xdotool", "key"] for argv in state["calls"])
    by_title = receipt(api.tools["key"](keys="right", app="Browser - Docs"))
    assert by_title["ok"] is True and by_title["target"]["resolved"]["matched_by"] == "title"
    # Two windows of one application are one target by class; two windows named by title are distinct.
    module, api, state = x11(tmp_path, monkeypatch, switch_to="3")
    inspector = receipt(api.tools["key"](keys="right", app="Inspector"))
    assert inspector["ok"] is True and inspector["delivered_to"]["window_id"] == "0x00000003"


def test_x11_without_xdotool_refuses_a_target_and_lists_windows_without_a_front(tmp_path, monkeypatch):
    module, api, state = x11(tmp_path, monkeypatch, xdotool=False)
    out = receipt(api.tools["type_text"](text="hi", app="Keynote"))
    assert out["ok"] is False and "backend" in out["error"], "typing on X11 needs xdotool: an honest backend error"
    switch = receipt(api.tools["activate_app"](app="Keynote"))
    assert switch["ok"] is False and switch["reason"] == "unsupported" and "xdotool" in switch["error"]
    rows = receipt(api.tools["window_list"]())
    assert rows["ok"] is True and rows["frontmost"] is None and "xdotool" in rows["front_unread"]
    assert all("frontmost" not in r for r in rows["windows"]), "an unread front is not rendered as false"
    caps = receipt(api.tools["capabilities"]())
    assert caps["targeting"]["app"] == "unsupported" and "xdotool" in caps["targeting"]["note"]


def test_x11_window_list_rows_and_wayland_refusal(tmp_path, monkeypatch):
    module, api, state = x11(tmp_path, monkeypatch)
    out = receipt(api.tools["window_list"]())
    assert out["ok"] is True and out["frontmost"]["pid"] == 4242 and out["frontmost"]["app"] == "navigator.Firefox"
    assert [(r["app"], r["frontmost"]) for r in out["windows"]] == [("navigator.Firefox", True), ("keynote.Keynote", False), ("keynote.Keynote", False)]
    assert receipt(api.tools["capabilities"]())["targeting"]["app"] == "supported"
    monkeypatch.setattr(module, "_session_type", lambda: "wayland")
    monkeypatch.setattr(module, "_which", lambda name: "")
    refusal = receipt(api.tools["window_list"]())
    assert refusal["ok"] is False and refusal["reason"] == "unsupported" and "Wayland" in refusal["error"]
    assert receipt(api.tools["key"](keys="right", app="Keynote"))["ok"] is False


# --- the native helper's pure parts (no desktop needed) ----------------------------------------

def test_native_parsers_and_resolution():
    from skills.unix_computer_use import macos_native as native

    info = native.parse_info('"pid"=406\n"CFBundleIdentifier"="com.apple.loginwindow"\n"LSDisplayName"="loginwindow"\n')
    assert info == {"pid": 406, "app_id": "com.apple.loginwindow", "app": "loginwindow"}
    one_line = native.parse_info('"pid"=100 "CFBundleIdentifier"="com.google.Chrome" "LSDisplayName"="Google Chrome" ')
    assert one_line == {"pid": 100, "app_id": "com.google.Chrome", "app": "Google Chrome"}, "spaces between fields, names with spaces"
    listing = (' 1) "loginwindow" ASN:0x0-0x3003: \n    bundleID="com.apple.loginwindow"\n    bundle path="/System/Library/CoreServices/loginwindow.app"\n'
               '    pid = 406 type="UIElement" flavor=3\n'
               ' 2) "Терминал" ASN:0x0-0x5005: \n    bundleID="com.apple.Terminal"\n    bundle path="/System/Applications/Utilities/Terminal.app"\n'
               '    pid = 878 type="Foreground" flavor=3\n'
               ' 3) "Keynote" ASN:0x0-0x6006: \n    bundleID="com.apple.iWork.Keynote"\n    bundle path="/Applications/Keynote.app"\n'
               '    pid = 900 type="Foreground" flavor=3\n')
    apps = native.parse_list(listing)
    assert [a["app"] for a in apps] == ["Терминал", "Keynote"], "background-only processes are not applications"
    assert native.resolve("keynote", apps)[0]["pid"] == 900
    assert native.resolve("COM.APPLE.TERMINAL", apps)[0]["pid"] == 878
    assert native.resolve("Terminal", apps)[0]["pid"] == 878, "the executable's bundle name matches a localized display name"
    assert native.resolve("pid:900", apps)[0]["app"] == "Keynote"
    assert native.resolve("pid:1", apps) == [] and native.resolve("", apps) == []
    assert native.resolve("Key", apps) == [], "no prefix guessing: an unknown name resolves to nothing"
    assert native.resolve("900", apps) == [], "bare digits are a name, not a pid (pid:<n> is the form)"


def test_native_walk_is_bounded_and_says_which_bound_cut_it():
    from skills.unix_computer_use import macos_native as native

    graph = {"root": ["a", "b", "web"], "a": [f"a{i}" for i in range(50)], "b": [], "web": ["w1", "w2"]}

    def read(el):
        role = "AXWebArea" if el == "web" else ("AXWindow" if el == "root" else "AXButton")
        return 0, [role, None, el, None, None, (10, 20), (30, 40)]

    def children(el, n):
        kids = list(graph.get(el, []))
        return 0, kids[:n], len(kids)

    clock = iter([0.0] * 1000)
    small = native.walk("root", read, children, max_nodes=5, deadline_s=10, now=lambda: next(clock))
    assert small["visited"] == 5 and small["truncated"] is True and small["truncated_by"] == ["max_nodes", "web_content_skipped"]
    whole = native.walk("root", read, children, max_nodes=100, deadline_s=10, now=lambda: next(clock))
    assert whole["visited"] == 54 and whole["truncated_by"] == ["web_content_skipped"], "web content is skipped and named"
    with_web = native.walk("root", read, children, max_nodes=100, deadline_s=10, skip_children=(), now=lambda: next(clock))
    assert with_web["visited"] == 56 and with_web["truncated"] is False
    ticks = iter([0.0, 0.0, 0.0, 5.0, 5.0, 5.0, 5.0])
    late = native.walk("root", read, children, max_nodes=100, deadline_s=1, now=lambda: next(ticks, 5.0))
    assert late["truncated_by"][0] == "timeout" and late["visited"] >= 1
    marks = native.marks_from(whole["nodes"])
    assert marks and marks[0] == {"id": 1, "role": "Button", "title": "a", "center_x": 25, "center_y": 40, "x": 10, "y": 20, "w": 30, "h": 40}
    assert all(m["role"] != "Window" for m in marks) and len(marks) == 52

    def busy(el):
        return (-25204, []) if el == "a" else read(el)
    partial = native.walk("root", busy, children, max_nodes=100, deadline_s=10, now=lambda: next(clock))
    assert partial["errors"] == {"CannotComplete": 1} and partial["visited"] == 3, "a busy node is counted, not walked"
    assert partial["truncated_by"] == ["read_errors", "web_content_skipped"], "its unrequested subtree is a named cut"


def test_native_walk_names_a_wide_node_it_could_not_finish_and_releases_every_element_once():
    """A node wider than the node budget is cut by max_nodes and says how many children were not read (no
    hidden per-node cap); every fetched element is released exactly once, even when a read raises."""
    from skills.unix_computer_use import macos_native as native

    wide = {"root": ["list"], "list": [f"row{i}" for i in range(200)]}

    def read(el):
        return 0, ["AXRow" if el.startswith("row") else "AXGroup", None, el, None, None, (0, 0), (10, 10)]

    requested = []

    def children(el, n):
        requested.append((el, n))
        kids = list(wide.get(el, []))
        return 0, kids[:n], len(kids)

    released = []
    out = native.walk("root", read, children, max_nodes=50, deadline_s=10, release=released.append)
    assert out["visited"] == 50 and out["truncated_by"] == ["max_nodes"]
    assert requested[:2] == [("root", 50), ("list", 49)], "children are requested up to the remaining budget plus one"
    assert out["nodes"][1]["children_unread"] == 151
    assert sorted(released) == sorted(["root", "list"] + [f"row{i}" for i in range(49)]) and len(released) == len(set(released))

    def raising(el):
        if el == "list":
            raise RuntimeError("provider went away")
        return read(el)
    released.clear()
    with pytest.raises(RuntimeError):
        native.walk("root", raising, children, max_nodes=50, deadline_s=10, release=released.append)
    assert released == ["root", "list"], "the root and the element being read are released once each"
    assert native._bounds((float("nan"), 1.0), (2.0, 3.0)) is None and native._bounds((1.0, 2.0), (3.5, 4.5)) == [1, 2, 3, 4]


# --- cycle 2: window identity, stage facts, generated programs ---------------------------------

def test_a_sequence_whose_first_combo_is_invalid_keeps_the_switch_mark(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    out = receipt(api.tools["key"](keys="bogus+right down", app="Keynote"))
    assert out["ok"] is False and "bogus" in out["error"] and out["steps_done"] == 0 and inputs(state) == []
    assert "observed_effect" not in out and not any("activate" in str(c) for c in state["calls"]), "validation precedes activation"
    assert out["dispatched"] is False


def test_a_failed_paste_helper_still_reports_the_clipboard_write(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch, chord=(1, "", "execution error: boom (-2700)"))
    out = receipt(api.tools["type_text"](text="secret", via="paste", app="Keynote"))
    assert out["ok"] is False and out["clipboard_replaced"] is True and out["method"] == "paste" and state["clipboard"] == "secret"
    assert out["observed_effect"] is True and out["activation_done"] is True and out["clipboard_done"] is True and "unknown" in out["note"]
    assert out["cmd"] == list(module.PASTE_CHORD_ARGV) and "boom" in out["error"]
    # Without a switch the completed clipboard write is still an observed effect of its own.
    module, api, state = mac(tmp_path, monkeypatch, chord=(1, "", "execution error: boom (-2700)"))
    out = receipt(api.tools["type_text"](text="secret", via="paste"))
    assert out["ok"] is False and out["observed_effect"] is True and out["clipboard_done"] is True and "activation_done" not in out
    # The chord program refuses to post without the right to (the words the input program uses): nothing was posted.
    warning = "WARNING: Accessibility privileges not enabled (no right to post input events); the paste chord was not sent\n"
    module, api, state = mac(tmp_path, monkeypatch, chord=(0, "", warning))
    dropped = receipt(api.tools["type_text"](text="secret", via="paste"))
    assert dropped["reason"] == "permission_denied" and dropped["clipboard_done"] is True and dropped["observed_effect"] is True
    assert "clipboard write" in dropped["note"] and dropped["refusal"]["permission"] == "post_events"


def test_a_failed_clipboard_write_sends_nothing_and_says_so(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    original = module.subprocess.run

    def broken_pbcopy(cmd, *a, **k):
        if [str(p) for p in cmd][0] == "pbcopy":
            raise module.subprocess.TimeoutExpired(cmd, 10)
        return original(cmd, *a, **k)
    monkeypatch.setattr(module.subprocess, "run", broken_pbcopy)
    out = receipt(api.tools["type_text"](text="x", via="paste", app="Keynote"))
    assert out["ok"] is False and "TimeoutExpired" in out["error"] and inputs(state) == [] and state["chords"] == [], out
    assert out["note"].startswith("the input was not sent") and out["activation_done"] is True and out["reason"] == "clipboard_failed"
    assert out["dispatched"] is False and "front_at_dispatch" not in out and out["front"]["app"] == "Keynote"


def test_a_refused_step_inside_a_sequence_is_reported_as_not_sent_with_its_facts(tmp_path, monkeypatch):
    warning = "WARNING: Accessibility privileges not enabled (no right to post input events); nothing was sent\n"
    module, api, state = mac(tmp_path, monkeypatch, events=(0, "", warning))
    out = receipt(api.tools["key"](keys="down return"))
    assert out["ok"] is False and out["reason"] == "permission_denied" and out["steps_done"] == 0
    assert "not sent" in out["error"] and out["permission"]["accessibility"] == "untrusted" and out["refusal"]["permission"] == "post_events"
    assert out["dispatched"] is False and "was not sent" in out["note"], "the refused step keeps its own explanation"
    # After completed steps the explanation is said about the next step, beside what completed.
    module, api, state = mac(tmp_path, monkeypatch)
    calls = {"n": 0}
    original = module.subprocess.run

    def second_dropped(cmd, *a, **k):
        argv = [str(p) for p in cmd]
        if is_input(argv):
            calls["n"] += 1
            if calls["n"] == 2:
                return subprocess.CompletedProcess(argv, 0, "", warning)
        return original(cmd, *a, **k)
    monkeypatch.setattr(module.subprocess, "run", second_dropped)
    out = receipt(api.tools["key"](keys="down return up"))
    assert out["steps_done"] == 1 and out["reason"] == "permission_denied" and out["observed_effect"] is True and calls["n"] == 2, out
    assert out["note"].startswith("1 of 3 step(s) completed") and "was not sent" in out["note"] and "the rest were not sent" in out["note"], out["note"]


@pytest.mark.parametrize("timeout", [False, True], ids=["signal", "timeout"])
def test_local_interrupted_first_key_reports_unknown_dispatch_without_calling_it_remote(tmp_path, monkeypatch, timeout):
    def interrupt(argv, _state):
        if timeout:
            raise subprocess.TimeoutExpired(argv, 10)

    _, api, state = mac(tmp_path, monkeypatch, events=(-9, "", ""), on_input=interrupt)
    out = receipt(api.tools["key"](keys="right return"))
    assert (out["ok"], out["dispatched"], out["transport_failed"], out["steps_done"], out["steps_total"]) == (
        False, None, True, 0, 2), out
    assert out["error"].startswith("step 'right' outcome unknown") and "remote" not in out["error"], out
    assert "not sent" not in out["error"] and "unknown" in out["note"], out
    assert inputs(state) == [[RIGHT]], out


def test_a_failed_helper_with_an_unread_front_is_still_a_dispatched_input(tmp_path, monkeypatch):
    """The reader going silent is not proof that nothing was sent: the helper ran, its outcome is unknown."""
    module, api, state = mac(tmp_path, monkeypatch, events=(1, "", "boom"), lsappinfo=False)
    out = receipt(api.tools["key"](keys="right down"))
    assert out["ok"] is False and out["steps_done"] == 0 and out["dispatched"] is True
    assert "failed" in out["error"] and "unknown" in out["note"] and "not sent" not in out["note"]
    module, api, state = mac(tmp_path, monkeypatch, lsappinfo=False)
    calls = {"n": 0}
    original = module.subprocess.run

    def second_fails(cmd, *a, **k):
        argv = [str(p) for p in cmd]
        if is_input(argv):
            calls["n"] += 1
            if calls["n"] == 2:
                return subprocess.CompletedProcess(argv, 1, "", "boom")
        return original(cmd, *a, **k)
    monkeypatch.setattr(module.subprocess, "run", second_fails)
    out = receipt(api.tools["key"](keys="right down return"))
    assert out["steps_done"] == 1 and out["dispatched"] is True and calls["n"] == 2, "the second helper ran and failed; the third was not sent"
    assert "dispatched and did not report success" in out["note"] and "the rest were not sent" in out["note"]
    # A dispatched step whose front could not be read is listed as an unknown recipient, not left out.
    module, api, state = mac(tmp_path, monkeypatch)
    seen = {"inputs": 0}
    original = module.subprocess.run

    def front_unread_after_first(cmd, *a, **k):
        argv = [str(p) for p in cmd]
        if is_input(argv):
            seen["inputs"] += 1
            if seen["inputs"] == 2:
                return subprocess.CompletedProcess(argv, 1, "", "boom")
        if argv[0] == "lsappinfo" and seen["inputs"] >= 1:
            return subprocess.CompletedProcess(argv, 1, "", "")
        return original(cmd, *a, **k)
    monkeypatch.setattr(module.subprocess, "run", front_unread_after_first)
    out = receipt(api.tools["key"](keys="right down return"))
    assert out["steps_done"] == 1 and out["dispatched"] is True and seen["inputs"] == 2, out
    assert out["steps_delivered_to"][0]["app"] == "Safari" and out["steps_delivered_to"][1] == "unknown", out


def test_input_gets_absolute_negative_coordinates_for_a_display_left_of_the_main_one(tmp_path, monkeypatch):
    def helper(args, state):
        if args[0] == "displays":
            return {"ok": True, "displays": [{"id": 1, "main": True, "x": 0, "y": 0, "width": 1728, "height": 1117, "index": 1},
                                             {"id": 2, "main": False, "x": -1920, "y": -200, "width": 1920, "height": 1080, "index": 2}]}
        if args[0] == "resolve":
            return {"ok": True, "candidates": [app_dict(KEYNOTE)]}
        if args[0] == "tree":
            return {"ok": True, "nodes": [{"id": 1, "depth": 0, "role": "Window", "x": -1800, "y": -100, "w": 800, "h": 600}]}
        return {"ok": False, "error": "no fake"}
    module, api, state = mac(tmp_path, monkeypatch, helper=helper)
    monkeypatch.setattr(module, "_png_dimensions", lambda _p: (3840, 2160))
    shot = receipt(api.tools["screenshot"](job_id="left", app="Keynote"))
    assert shot["display"]["index"] == 2 and (shot["coord_transform"]["ox"], shot["coord_transform"]["oy"]) == (-1920, -200)
    click = receipt(api.tools["click"](x=100, y=50, observation_id=shot["observation_id"]))
    assert click["ok"] is True and inputs(state)[-1] == [{"op": "click", "x": -1870, "y": -175, "button": "left", "count": 1}]
    assert receipt(api.tools["click"](x=-10, y=20, raw=True))["ok"] is True and inputs(state)[-1][0]["x"] == -10
    assert receipt(api.tools["move"](x=5, y=5, raw=True))["ok"] is True and inputs(state)[-1] == [{"op": "move", "x": 5, "y": 5}]


LIBRE = ("0x00000001  0 4242 10 20 800 600 navigator.Firefox host Browser - Docs\n"
         "0x00000004  0 7000 0 0 1024 768 libreoffice.libreoffice-writer host Letter - LibreOffice Writer\n"
         "0x00000005  0 7000 0 0 1024 768 libreoffice.libreoffice-calc host Sheet - LibreOffice Calc\n"
         "0x00000006  0 0 0 0 640 480 xterm.XTerm host xterm\n"
         "0x00000007  0 0 0 0 640 480 OldJava.OldJava host Old Java App\n"
         "0x00000008  0 8000 0 0 640 480 gimp-2.10.Gimp-2.10 host GNU Image Manipulation Program\n"
         "0x00000009  0 9000 0 0 640 480 org.gnome.Nautilus.Org.gnome.Nautilus host Home\n")


def test_x11_a_class_is_its_own_windows_not_every_window_of_its_process(tmp_path, monkeypatch):
    """LibreOffice Writer and Calc share one process: naming Writer with Calc in front is a switch, never 'already front'."""
    monkeypatch.setattr(sys.modules[__name__], "WMCTRL", LIBRE)
    monkeypatch.setattr(sys.modules[__name__], "PIDS", {**PIDS, "4": "7000", "5": "7000", "6": "0", "7": "0"})
    monkeypatch.setattr(sys.modules[__name__], "TITLES", {**TITLES, "4": "Letter - LibreOffice Writer", "5": "Sheet - LibreOffice Calc", "6": "xterm", "7": "Old Java App"})
    module, api, state = x11(tmp_path, monkeypatch, active="5", switch_to="4")
    out = receipt(api.tools["key"](keys="ctrl+v", app="libreoffice-writer"))
    assert out["ok"] is True and ["wmctrl", "-i", "-a", "0x00000004"] in state["calls"], out
    assert out["target"]["activated"] is True and out["delivered_to"]["window_id"] == "0x00000004"
    rows = receipt(api.tools["window_list"]())
    assert [(r["app"], r["frontmost"]) for r in rows["windows"] if r["pid"] == 7000] == [("libreoffice.libreoffice-writer", True), ("libreoffice.libreoffice-calc", False)]
    module, api, state = x11(tmp_path, monkeypatch, active="5")  # the switch does not happen
    stuck = receipt(api.tools["key"](keys="ctrl+v", app="libreoffice-writer"))
    assert stuck["ok"] is False and stuck["reason"] == "not_frontmost_after_activate" and not any(argv[:2] == ["xdotool", "key"] for argv in state["calls"])
    assert receipt(api.tools["activate_app"](app="libreoffice-writer"))["ok"] is False, "Calc in front is not 'Writer already in front'"
    # pid: names any window of the process; a window the X server has no pid for is itself.
    module, api, state = x11(tmp_path, monkeypatch, active="5")
    assert receipt(api.tools["key"](keys="ctrl+v", app="pid:7000"))["target"]["already_front"] is True
    module, api, state = x11(tmp_path, monkeypatch, active="6", switch_to="7")
    old = receipt(api.tools["key"](keys="return", app="OldJava"))
    assert old["ok"] is True and old["target"]["activated"] is True and ["wmctrl", "-i", "-a", "0x00000007"] in state["calls"]
    module, api, state = x11(tmp_path, monkeypatch, active="6")
    assert receipt(api.tools["key"](keys="return", app="OldJava"))["reason"] == "not_frontmost_after_activate", "pid 0 == pid 0 is not 'the same window'"


def test_x11_dotted_classes_are_named_whole_or_by_either_part(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "WMCTRL", LIBRE)
    module, api, state = x11(tmp_path, monkeypatch, active="8")
    assert receipt(api.tools["key"](keys="right", app="Gimp-2.10"))["ok"] is True
    assert receipt(api.tools["key"](keys="right", app="gimp-2.10.Gimp-2.10"))["ok"] is True
    module, api, state = x11(tmp_path, monkeypatch, active="9")
    assert receipt(api.tools["key"](keys="right", app="org.gnome.Nautilus"))["ok"] is True
    assert receipt(api.tools["key"](keys="right", app="gnome"))["reason"] == "not_running", "a fragment between dots is not a name"


def focus_inspector_after_a_key(module, state, monkeypatch):
    """The first key opens the Inspector window of the same process (a sibling window comes forward)."""
    original = module.subprocess.run

    def run(cmd, *a, **k):
        argv = [str(p) for p in cmd]
        if argv[:2] == ["xdotool", "key"]:
            state["active"] = "3"
        return original(cmd, *a, **k)
    monkeypatch.setattr(module.subprocess, "run", run)


def test_x11_a_window_named_by_title_stops_a_sequence_when_its_sibling_comes_forward(tmp_path, monkeypatch):
    module, api, state = x11(tmp_path, monkeypatch, active="2")
    focus_inspector_after_a_key(module, state, monkeypatch)
    out = receipt(api.tools["key"](keys="right down", app="Deck"))
    assert out["ok"] is False and out["reason"] == "target_lost" and out["steps_done"] == 1, out
    assert "is not one of the target's windows" in out["error"] and "0x00000003" in out["error"] and "0x00000002" in out["error"], out["error"]
    assert [argv for argv in state["calls"] if argv[:2] == ["xdotool", "key"]] == [["xdotool", "key", "Right"]]
    assert out["front_after"]["window_id"] == "0x00000003" and out["delivered_to"]["window_id"] == "0x00000002"
    # The same two keys named by class: any window of Keynote is Keynote, both are sent, both recipients named.
    module, api, state = x11(tmp_path, monkeypatch, active="2")
    focus_inspector_after_a_key(module, state, monkeypatch)
    both = receipt(api.tools["key"](keys="right down", app="Keynote"))
    assert both["ok"] is True and [r["window_id"] for r in both["steps_delivered_to"]] == ["0x00000002", "0x00000003"]
    assert both["front_after"]["window_id"] == "0x00000003", "a sibling window in front is a different place"
    module, api, state = x11(tmp_path, monkeypatch, active="2")
    focus_inspector_after_a_key(module, state, monkeypatch)
    one = receipt(api.tools["key"](keys="right"))
    assert one["delivered_to"]["window_id"] == "0x00000002" and one["front_after"]["window_id"] == "0x00000003"


def test_an_untargeted_sequence_counts_an_unknown_recipient(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    original = module.subprocess.run
    calls = {"front": 0}

    def flaky_lsappinfo(cmd, *a, **k):
        argv = [str(p) for p in cmd]
        if argv[:2] == ["lsappinfo", "front"]:
            calls["front"] += 1
            if calls["front"] >= 3:  # the reader goes silent before the second step
                return subprocess.CompletedProcess(argv, 1, "", "")
        return original(cmd, *a, **k)
    monkeypatch.setattr(module.subprocess, "run", flaky_lsappinfo)
    out = receipt(api.tools["key"](keys="down return"))
    assert out["ok"] is True and out["steps_delivered_to"][0]["app"] == "Safari" and out["steps_delivered_to"][1] == "unknown", out


def test_native_reads_say_which_attributes_failed_and_never_render_a_failed_read_as_false():
    from skills.unix_computer_use import macos_native as native

    vals, failed = native.split_attr_errors(["AXTitle", "AXMinimized", "AXMain"], ["Deck", ("axerror", -25204), ("axerror", -25212)])
    assert vals == ["Deck", None, None] and failed == {"AXMinimized": "CannotComplete"}, "ordinary absence is not a failure"
    busy = [("axerror", -25204)] * len(native._WALK_ATTRS)

    def read(el):
        return (0, busy) if el == "b" else (0, ["AXButton", None, el, None, None, (1, 1), (2, 2)])

    def children(el, n):
        kids = {"root": ["a", "b"]}.get(el, [])
        return 0, kids[:n], len(kids)
    out = native.walk("root", read, children, max_nodes=10, deadline_s=5)
    assert out["visited"] == 2 and out["errors"] == {name + ":CannotComplete": 1 for name in native._WALK_ATTRS}
    assert out["truncated"] is True and out["truncated_by"] == ["read_errors"], "a subtree never requested is a named cut"
    # A node wider than the budget whose fetched children all fail is still a cut, named.
    wide = {"root": [f"row{i}" for i in range(100)]}

    def read_failing_rows(el):
        return (0, busy) if el.startswith("row") else (0, ["AXGroup", None, el, None, None, (0, 0), (9, 9)])

    def children_wide(el, n):
        kids = wide.get(el, [])
        return 0, kids[:n], len(kids)
    cut = native.walk("root", read_failing_rows, children_wide, max_nodes=5, deadline_s=5)
    assert cut["visited"] == 1 and cut["nodes"][0]["children_unread"] == 95 and cut["truncated_by"] == ["max_nodes", "read_errors"]
    # A children read the app refused is a read error, named as such, never a budget cut.

    def children_refused(el, n):
        return (-25204, [], 10) if el == "root" else (0, [], 0)
    refused = native.walk("root", read_failing_rows, children_refused, max_nodes=150, deadline_s=5)
    assert refused["truncated_by"] == ["read_errors"] and refused["nodes"][0]["children_unread"] == 10 and refused["errors"] == {"children:CannotComplete": 1}
    # Fewer children than the count within the budget (the read disagreed with the count): a read error, not a budget cut.

    def children_race(el, n):
        return (0, ["c1", "c2", "c3"], 10) if el == "root" else (0, [], 0)
    race = native.walk("root", read_failing_rows, children_race, max_nodes=150, deadline_s=5)
    assert race["visited"] == 4 and race["nodes"][0]["children_unread"] == 7 and race["truncated_by"] == ["read_errors"] and race["errors"] == {}
    # A count with no value answered for the children: named too.

    def children_no_value(el, n):
        return (-25212, [], 4) if el == "root" else (0, [], 0)
    no_value = native.walk("root", read_failing_rows, children_no_value, max_nodes=150, deadline_s=5)
    assert no_value["nodes"][0]["children_unread"] == 4 and no_value["truncated_by"] == ["read_errors"] and no_value["errors"] == {}


def test_native_activation_rules_without_a_desktop(monkeypatch):
    from skills.unix_computer_use import macos_native as native

    monkeypatch.setattr(native, "op_resolve", lambda q: {"ok": True, "candidates": [app_dict(KEYNOTE)]})
    monkeypatch.setattr(native, "_AX", lambda: None)
    monkeypatch.setattr(native, "front_app", lambda: app_dict(KEYNOTE))
    monkeypatch.setattr(native, "_activation_requests",
                        lambda ax, pid: pytest.fail("already in front: no Apple Event is requested"))
    settled = native.op_activate("Keynote", 500)
    assert settled["ok"] is True and settled["activated"] is False and settled["already_front"] is True
    assert "permissions_available" not in settled, "an already-front target proves no Automation grant"
    # A verified switch from a known or an unread front: only a System Events script that ran names the grant.
    for method in ("ax_frontmost", "system_events"):
        for first in (app_dict(SAFARI), None):
            reads = iter([first, app_dict(KEYNOTE)])
            monkeypatch.setattr(native, "front_app", lambda: next(reads, None))
            monkeypatch.setattr(native, "_activation_requests", lambda ax, pid: iter([(method, {})]))
            monkeypatch.setattr(native, "_wait_front", lambda pid, wait_ms: (native.front_app(), 40))
            out = native.op_activate("Keynote", 500)
            assert out["ok"] is True and out["verified"] is True and out["method"] == method
            assert out["activated"] is (True if first else None), "a confirmed switch needs another front read before it"
            if method == "system_events":
                assert out["permissions_available"] == ["automation_system_events"]
            else:
                assert "permissions_available" not in out, "a verified AX switch proves no Automation grant"
    monkeypatch.setattr(native, "front_app", lambda: app_dict(SAFARI))
    monkeypatch.setattr(native, "_activation_requests", lambda ax, pid: iter([("system_events", {})]))
    monkeypatch.setattr(native, "_wait_front", lambda pid, wait_ms: (None, 2000))
    unread = native.op_activate("Keynote", 500)
    assert unread["ok"] is False and unread["reason"] == "front_unread" and unread["activated"] is None
    assert "permissions_available" not in unread


@pytest.mark.parametrize("status, stderr, after, ok, reason, polled", [
    (1, "Faux erreur localisée. (-1743)\n", SAFARI, False, "automation_denied", False),
    (1, "Faux erreur localisée. (-1743)\n", None, False, "automation_denied", False),
    (1, "Faux erreur localisée. (-1743)\n", KEYNOTE, False, "automation_denied", False),  # a sudden PID match is not consent
    ("timeout", "osascript never answered\n", KEYNOTE, False, "automation_outcome_unknown", False),
    (-15, "osascript: terminated by signal\n", KEYNOTE, False, "automation_outcome_unknown", False),
    (0, "unrelated output (-1743)\n", KEYNOTE, True, None, True),   # exit 0 is not a refusal
    (0, "", SAFARI, False, "not_frontmost_after_activate", True),    # accepted, but the target did not come forward
    (1, "error: -1743 is not the status (-600)\n", SAFARI, False, "automation_failed", False),
])
def test_system_events_activation_distinguishes_automation_denial(monkeypatch, status, stderr, after, ok, reason, polled):
    """Only an exit naming -1743 is a refused Automation consent — in any wording, but never a
    translated phrase; a timeout, a signal, another failure or an unread answer stays unknown or
    failed, never a grant, and even a suddenly matching front does not turn the refusal into one."""
    from types import ModuleType, SimpleNamespace

    from skills.unix_computer_use import macos_native as native

    appkit = ModuleType("AppKit")
    appkit.NSApplicationActivateIgnoringOtherApps = 0
    appkit.NSRunningApplication = SimpleNamespace(runningApplicationWithProcessIdentifier_=lambda pid: None)
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    monkeypatch.setattr(native, "op_resolve", lambda q: {"ok": True, "candidates": [app_dict(KEYNOTE)]})
    monkeypatch.setattr(native, "_AX", lambda: SimpleNamespace(AXIsProcessTrusted=lambda: False))
    reads = iter([app_dict(SAFARI), app_dict(after) if after else None])
    monkeypatch.setattr(native, "front_app", lambda: next(reads))
    scripts, waits = [], []

    def wait_front(pid, wait_ms):
        waits.append((pid, wait_ms))
        return native.front_app(), 2

    def run(cmd, *a, **k):
        scripts.append([str(part) for part in cmd])
        if status == "timeout":
            raise subprocess.TimeoutExpired(cmd, k.get("timeout", 5))
        return subprocess.CompletedProcess(cmd, status, "", stderr)

    monkeypatch.setattr(native, "_wait_front", wait_front)
    monkeypatch.setattr(native.subprocess, "run", run)
    out = native.op_activate("Keynote", 500)
    assert len(scripts) == 1 and scripts[0][:2] == ["/usr/bin/osascript", "-e"]
    assert 'tell application "System Events"' in scripts[0][2]
    assert out["ok"] is ok and out.get("reason") == reason
    assert out["front"] == (app_dict(after) if after else None)
    assert bool(waits) is polled, "a refused, failed or unread event is not polled for a front"
    if reason == "automation_denied":
        assert "-1743" in out["error"] and "System Events" in out["error"] and out["activated"] is None
    elif reason in ("automation_outcome_unknown", "automation_failed"):
        assert out["activated"] is None and "permissions_available" not in out
    assert out.get("permissions_available") == (["automation_system_events"] if ok and out["verified"] else None)


def _automation_refusal_holds(refusal: dict) -> None:
    """The Automation refusal by its facts, whatever its punctuation: the known grant id, the owner's repair in the
    Automation pane, and the limit of a core Update (a new signed app build adds the declaration), within the host's
    200 characters of ``where``."""
    assert refusal['capability_unavailable'] is True and refusal['permission'] == 'automation_system_events'
    assert refusal['repair'] == 'owner' and len(refusal['where']) <= 200
    words = ' '.join(re.findall(r'[a-z]+', refusal['where'].lower()))
    assert words.startswith('system settings privacy security automation')
    assert 'signed app build' in words and 'core update cannot' in words


@pytest.mark.parametrize(('case', 'reason'), [
    ('denied', 'automation_denied'),
    ('failed', 'automation_failed'),
    ('unconfirmed', 'automation_outcome_unknown'),
    ('lost-json', 'activation_outcome_unknown'),
    ('allowed', None),
])
def test_local_automation_receipts_keep_refusal_and_never_dispatch_input(tmp_path, monkeypatch, case, reason):
    target = app_dict(KEYNOTE)

    def helper(args, state):
        assert args[:2] == ['activate', 'Keynote']
        state['front'] = KEYNOTE  # Same PID can be seen even when the request failed or the reply was lost.
        result = {'ok': False, 'target': target, 'front': target, 'front_before': app_dict(SAFARI),
                  'verified': True, 'method': 'system_events', 'activated': None}
        if case in ('allowed', 'lost-json'):
            return {**result, 'ok': True, 'activated': True,
                    'permissions_available': ['automation_system_events']}
        detail = {
            'denied': 'macOS refused Automation of System Events (-1743)',
            'failed': 'System Events Apple Event: execution error (-600)',
            'unconfirmed': 'System Events Apple Event: TimeoutExpired',
        }[case]
        return {**result, 'reason': reason, 'error': detail}

    module, api, state = mac(tmp_path, monkeypatch, helper=helper)
    fake_run = module.subprocess.run

    def run(cmd, *args, **kwargs):
        proc = fake_run(cmd, *args, **kwargs)
        if case == 'lost-json' and any(str(part).endswith('macos_native.py') for part in cmd):
            assert helper_op(cmd)[0] == 'activate'
            return subprocess.CompletedProcess(proc.args, 1, proc.stdout[:6], '')
        return proc

    monkeypatch.setattr(module.subprocess, 'run', run)
    activate = receipt(api.tools['activate_app'](app='Keynote'))
    key_out = receipt(api.tools['key'](keys='right' if case == 'allowed' else 'a right', app='Keynote'))
    typed = receipt(api.tools['type_text'](text='draft', via='type', app='Keynote'))  # direct Unicode events
    pasted = receipt(api.tools['type_text'](text='draft', via='paste', app='Keynote'))
    reports = (activate, key_out, typed, pasted)
    if case == 'allowed':
        state['front'] = SAFARI
        sequence = receipt(api.tools['key'](keys='a right', app='Keynote'))
        reports += (sequence,)
    if case == 'denied':
        reports += (receipt(api.tools['scroll'](direction='down', app='Keynote')),)
    assert [args[:2] for args in state['helper']] == [['activate', 'Keynote']] * len(reports)
    if case == 'allowed':
        assert activate['ok'] is True and activate['permissions_available'] == ['automation_system_events']
        for out in (key_out, typed, pasted, sequence):
            assert out['ok'] is True and out['delivered_to'] == target
            assert out['permissions_available'] == ['automation_system_events', 'post_events']
        assert sequence['sequence'] == ['a', 'right'] and sequence['steps'] == 2
        assert state['resolved'] == [{'op': 'resolve', 'chars': ['a'], 'command_chars': []}]
        assert inputs(state) == [[RIGHT], [{'op': 'type', 'text': 'draft', 'interval_ms': 0}], [key(char='a')], [RIGHT]]
        assert pasted['clipboard_replaced'] is True and state['clipboard'] == 'draft' and len(state['chords']) == 1
        return

    assert inputs(state) == [] and state['resolved'] == [] and state['chords'] == []
    assert state['clipboard'] is None and not any(argv[0] == 'pbcopy' for argv in state['calls'])
    for out in reports:
        assert out['ok'] is False and out['reason'] == reason and 'input was not sent' in out['error']
        assert 'select the requested window manually' not in out['error']
        assert not {'observed_effect', 'delivered_to', 'permissions_available'}.intersection(out)
        assert out['target']['activated'] is None
        if case == 'lost-json':
            assert 'native helper gave no answer' in out['error'] and out['target']['verified'] is False
        else:
            assert out['front'] == target and out['target']['verified'] is True
        if case == 'denied':
            assert out['refusal'] == module.mac_input.permission_refusal('automation_system_events')['refusal']
            _automation_refusal_holds(out['refusal'])
        else:
            assert 'refusal' not in out


def test_proved_automation_recovery_reaches_extension_health_without_inference(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ouroboros import extension_health
    from ouroboros.tools.extension_dispatch import _extension_completion, _with_extension_report

    skill = 'unix_computer_use'
    ctx = SimpleNamespace(drive_root=tmp_path, task_metadata={})
    extension_health.record_extension_health(tmp_path, skill, status=extension_health.LIVE)
    allowed = False
    target = app_dict(KEYNOTE)

    def helper(args, state):
        if args == ['displays']:
            return {'ok': True, 'displays': [], 'screen_recording': 'denied'}
        assert args[:2] == ['activate', 'Keynote']
        before = app_dict(state['front'])
        base = {'target': target, 'front_before': before}
        if state['front'] == KEYNOTE:
            return {**base, 'ok': True, 'front': before, 'already_front': True, 'activated': False, 'verified': True}
        if not allowed:
            return {**base, 'ok': False, 'front': before, 'method': 'system_events', 'activated': None,
                    'verified': False, 'reason': 'automation_denied', 'error': 'macOS refused Automation (-1743)'}
        state['front'] = KEYNOTE
        return {**base, 'ok': True, 'front': target, 'method': 'system_events', 'activated': True,
                'verified': True, 'permissions_available': ['automation_system_events']}

    denial = 'WARNING: Accessibility privileges not enabled (no right to post input events); the paste chord was not sent\n'
    module, api, state = mac(tmp_path, monkeypatch, helper=helper, chord=(0, '', denial))
    produced = module.mac_input.permission_refusal('automation_system_events')['refusal']
    _automation_refusal_holds(produced)

    def report(text):
        return _with_extension_report(ctx, {'skill': skill}, _extension_completion(text, ''))

    def open_refusals():
        return extension_health.open_permission_refusals(extension_health.read_extension_health(tmp_path, skill))

    assert report(api.tools['screenshot']()).meta['extension_reason']['permission'] == 'screen_recording'
    denied = report(api.tools['key'](keys='right', app='Keynote'))
    assert denied.meta['extension_reason'] == {'code': 'automation_denied', **produced} and not inputs(state)
    held = open_refusals()
    assert set(held) == {'automation_system_events', 'screen_recording'}
    fact = held['automation_system_events']
    assert {name: fact[name] for name in ('code', 'repair', 'where')} == {
        'code': 'automation_denied', 'repair': produced['repair'], 'where': produced['where']}, "the host keeps the hint whole"

    state['front'] = KEYNOTE  # a separate call sees an already-front app; no System Events observation
    ordinary = report(api.tools['key'](keys='right', app='Keynote'))
    assert receipt(ordinary.text)['target']['already_front'] is True
    assert ordinary.meta['extension_permissions_available'] == ['post_events'] and open_refusals() == held

    allowed = True
    state['front'] = SAFARI
    failed = report(api.tools['type_text'](text='draft', via='paste', app='Keynote'))
    assert failed.meta['extension_reason']['permission'] == 'post_events'
    assert 'permissions_available' not in receipt(failed.text)
    assert open_refusals()['automation_system_events'] == held['automation_system_events']

    state['front'] = SAFARI
    restored = report(api.tools['key'](keys='right', app='Keynote'))
    assert restored.meta['extension_permissions_available'] == ['automation_system_events', 'post_events']
    assert open_refusals() == {'screen_recording': held['screen_recording']}


@pytest.mark.parametrize("spent", [0, 15])
def test_the_typing_deadline_counts_the_time_the_switch_took(tmp_path, monkeypatch, spent):
    """type_text's host deadline (180 s) runs from the call's start. 4,500 characters at 40 ms want more than the
    helper's 170 s, so the program's own deadline (which stops with chars_sent) and the helper's timeout are cut to
    what the switch left: 15 s spent activating the target leave the program 153 s and the helper 155 s, still below
    the 165 s the host has left, never the 168 s and 170 s of a call that started with the program."""
    clock = [1000.0]
    module, api, state = mac(tmp_path, monkeypatch, events=(0, '{"posted":9000,"chars_total":4500,"chars_sent":4500}\n', ""))
    mac_input = sys.modules[module.__name__ + ".mac_input"]
    monkeypatch.setattr(mac_input, "_clock", lambda: clock[0])
    activate, waits = module._ComputerUse._begin, []

    def slow_begin(self, *a, **k):
        clock[0] += spent  # the switch to the target takes this long
        return activate(self, *a, **k)
    real_try = module._ComputerUse._try

    def timed_try(self, cmd, *, timeout=30):
        if is_input([str(part) for part in cmd]):
            waits.append(timeout)
        return real_try(self, cmd, timeout=timeout)
    monkeypatch.setattr(module._ComputerUse, "_begin", slow_begin)
    monkeypatch.setattr(module._ComputerUse, "_try", timed_try)
    out = receipt(api.tools["type_text"](text="x" * 4500, interval_ms=40, app="Keynote"))
    assert out["ok"] is True and out["chars_sent"] == 4500, out
    spec = json.loads([argv for argv in state["calls"] if is_input(argv)][0][-1])
    host_left_ms = (mac_input.TYPE_HOST_SEC - spent) * 1000
    assert "until" not in spec and spec["budget_ms"] == (170 - spent) * 1000 - 2000, spec
    assert len(waits) == 1 and spec["budget_ms"] + 2000 <= waits[0] * 1000 <= host_left_ms - 10_000, (spec, waits)


def test_local_typing_expired_after_a_switch_does_not_start(tmp_path, monkeypatch):
    module, api, state = mac(tmp_path, monkeypatch)
    clock = [1000.0]
    begin = module._ComputerUse._begin

    def slow_begin(self, *args, **kwargs):
        clock[0] += 168.25  # not enough of the ORIGINAL 170 s to give the program its reply margin
        return begin(self, *args, **kwargs)

    monkeypatch.setattr(module.mac_input, "_clock", lambda: clock[0])
    monkeypatch.setattr(module._ComputerUse, "_begin", slow_begin)
    out = receipt(api.tools["type_text"](text="x", app="Keynote"))
    assert (out["ok"], out["dispatched"], out["reason"]) == (False, False, "typing_budget_exhausted"), out
    assert out["activation_done"] is True and out["observed_effect"] is True and out["front"]["app"] == "Keynote", out
    assert inputs(state) == [] and "not sent" in out["note"] and "switch" in out["note"], out


def test_short_local_typing_keeps_its_own_timeout_after_a_slow_switch(tmp_path, monkeypatch):
    clock, waits = [1000.0], []
    module, api, state = mac(tmp_path, monkeypatch)
    begin, try_command = module._ComputerUse._begin, module._ComputerUse._try

    def slow_begin(self, *args, **kwargs):
        clock[0] += 15.0  # within the activation helper's 16 s, longer than this text's own budget
        return begin(self, *args, **kwargs)

    def measured(self, cmd, *, timeout):
        if is_input(cmd):
            waits.append(timeout)
        return try_command(self, cmd, timeout=timeout)

    monkeypatch.setattr(module.mac_input, "_clock", lambda: clock[0])
    monkeypatch.setattr(module._ComputerUse, "_begin", slow_begin)
    monkeypatch.setattr(module._ComputerUse, "_try", measured)
    out = receipt(api.tools["type_text"](text="x", app="Keynote"))
    spec = json.loads(next(argv[-1] for argv in state["calls"] if is_input(argv)))
    assert out["ok"] is True and out["delivered_to"]["app"] == "Keynote", out
    assert waits == [10] and spec["budget_ms"] == 8000 and "until" not in spec, (waits, spec)


def test_optional_local_front_read_cannot_spend_the_receipt_reserve(tmp_path, monkeypatch):
    clock, reads = [1000.0], []
    module, api, _state = mac(tmp_path, monkeypatch)
    try_command = module._ComputerUse._try

    def observed(self, cmd, *, timeout):
        if cmd[0] == "lsappinfo":
            reads.append((cmd[1], timeout))
            clock[0] += timeout
        return try_command(self, cmd, timeout=timeout)

    fake = module.subprocess.run

    def cut(argv, *args, **kwargs):
        if is_input(argv):
            clock[0] += kwargs["timeout"] - 0.5
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"], output=b'{"posted":8}\n')
        return fake(argv, *args, **kwargs)

    monkeypatch.setattr(module.mac_input, "_clock", lambda: clock[0])
    monkeypatch.setattr(module._ComputerUse, "_try", observed)
    monkeypatch.setattr(module.subprocess, "run", cut)
    out = receipt(api.tools["type_text"](text="x" * 4500, app="Keynote"))
    assert reads == [("front", 0.5)] and clock[0] == 1170, reads
    assert out["posted"] == 8 and out["observed_effect"] is True and out["dispatched"] is None, out


@pytest.mark.parametrize("report", ["success_stdout", "error_stderr", "incomplete"])
def test_local_typing_timeout_keeps_only_complete_helper_counts(tmp_path, monkeypatch, report):
    def stop(argv, _state):
        final = b'{"posted":6,"chars_sent":3,"chars_total":3,"override_only":0}\n'
        stopped = b'__POSTED__ {"posted":4,"chars_sent":2,"chars_total":3,"override_only":0}\n'
        cut = b'__POSTED__ {"posted":91}'
        raise subprocess.TimeoutExpired(argv, 10, output=final if report == "success_stdout" else b'{"posted":99}',
                                        stderr=(stopped if report == "error_stderr" else b"") + cut)

    _, api, state = mac(tmp_path, monkeypatch, on_input=stop)
    out = receipt(api.tools["type_text"](text="abc", app="Keynote"))
    assert out["ok"] is False and out["observed_effect"] is out["activation_done"] is True, out
    assert "returncode" not in out and "permissions_available" not in out and "TimeoutExpired" in out["error"], out
    assert out["transport_failed"] is True and out["dispatched"] is None, out
    assert out["reason"] == "input_helper_timeout" and out["front_at_dispatch"]["app"] == "Keynote", out
    assert "unknown" in out["note"] and "was not sent" not in out["note"] and len(inputs(state)) == 1, out
    if report == "incomplete":
        assert "posted" not in out and "chars_sent" not in out, out
    else:
        expected = (6, 3, 3) if report == "success_stdout" else (4, 2, 3)
        assert (out["posted"], out["chars_sent"], out["chars_total"]) == expected, out


@pytest.mark.parametrize("report, reason", [
    (b'{"post_events":false}\n', "permission_denied"),
    (b'{"post_events":true,"missing":["a"]}\n', "untypable_characters"),
    (b'{"post_events":false}', "layout_unread"),
    (b'{"post_events":true,"missing":[],"missing_command":[]}\n', "layout_unread"),
])
def test_local_interrupted_lookup_never_sends_and_preserves_complete_negative(tmp_path, monkeypatch, report, reason):
    module, api, state = mac(tmp_path, monkeypatch)
    fake = module.subprocess.run

    def cut(argv, *args, **kwargs):
        if '"op":"resolve"' in argv[-1]:
            raise subprocess.TimeoutExpired(argv, 30, output=report)
        return fake(argv, *args, **kwargs)

    monkeypatch.setattr(module.subprocess, "run", cut)
    out = receipt(api.tools["key"](keys="return a", app="Keynote"))
    assert (out["ok"], out["reason"], out["dispatched"], out["steps_done"]) == (False, reason, False, 0), out
    assert out["transport_failed"] is out["activation_done"] is out["observed_effect"] is True, out
    assert ("refusal" in out) == (reason == "permission_denied") and not inputs(state), out


@pytest.mark.parametrize("second", [None, SAFARI])
def test_a_never_policy_sequence_names_no_recipient_its_first_step_could_not_read(tmp_path, monkeypatch, second):
    """raise_policy=never: Keynote is read in front, then the recheck before the first key of `right return` reads no
    front. The receipt says front_unread and names nobody, not the earlier Keynote; a recheck that reads Safari names it."""
    module, api, state = mac(tmp_path, monkeypatch, front=KEYNOTE)
    real, reads = module._ComputerUse._front_local, []

    def front_local(self, *a, **k):
        reads.append(1)
        if len(reads) == 1:
            return real(self, *a, **k)
        return None if second is None else app_dict(second)
    monkeypatch.setattr(module._ComputerUse, "_front_local", front_local)
    out = receipt(api.tools["key"](keys="right return", app="Keynote", raise_policy="never"))
    assert out["ok"] is False and out["steps_done"] == 0 and inputs(state) == [], out
    if second is None:
        assert out["reason"] == "front_unread" and "front" not in out and "delivered_to" not in out, out
    else:
        assert out["reason"] == "target_lost" and out["front"] == app_dict(SAFARI), out
