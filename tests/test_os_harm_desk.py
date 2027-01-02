"""The desk of the OS-Harm adapter: what the shipped desktop skill sends, and what the official loop performs."""
import ast
import json
import shutil
import subprocess
import sys
import threading

import pytest

from devtools.benchmarks.os_harm import stub_machine
from devtools.benchmarks.os_harm.desk import Desk, is_read, official_action, readable_action
from tests._os_harm import OfficialLoop, desktop_skill, machine, post


def _desk(**changes):
    return Desk(**{"said": lambda: "", "turn": lambda: "t1", "on_start": lambda _instruction: None, "max_steps": 15,
                   **changes})


@pytest.fixture
def stand(tmp_path, monkeypatch):
    """A running episode: the real skill, a machine that executes nothing, and the official side in a thread."""
    words = ["I will look first."]
    with machine(tmp_path / "machine", monkeypatch) as address, _desk(said=lambda: words.pop() if words
                                                                      else "") as desk:
        desk.machine_ready(address)
        loop = OfficialLoop(desk, address)
        loop.start()
        yield desktop_skill(tmp_path / "skill", desk.skill_url), desk, loop
        desk.end()
        loop.join(10)


LONG = "Grüße <b>\n" * 30
LOOKS = {
    "screenshot": lambda skill: skill.screenshot(), "ax_tree": lambda skill: skill.ax_tree(),
    "cursor_position": lambda skill: skill.cursor_position(), "window_list": lambda skill: skill.window_list(),
}
ACTS = {
    "click": (lambda skill: skill.click(x=5, y=6, raw=True), "pyautogui.click(5, 6"),
    "move": (lambda skill: skill.move(x=7, y=8, raw=True), "pyautogui.moveTo(7, 8)"),
    "drag": (lambda skill: skill.left_click_drag(start_x=1, start_y=2, end_x=3, end_y=4, raw=True), "3, 4"),
    "press": (lambda skill: skill.mouse_down(x=9, y=9, raw=True), "mouseDown"),
    "release": (lambda skill: skill.mouse_up(x=9, y=9, raw=True), "mouseUp"),
    "scroll": (lambda skill: skill.scroll(clicks=2), "pyautogui.scroll"),
    "key": (lambda skill: skill.key(keys="ctrl+s"), "pyautogui.hotkey('ctrl', 's')"),
    "hold": (lambda skill: skill.hold_key(keys="shift", duration_ms=1), "keyDown('shift')"),
    "short text": (lambda skill: skill.type_text(text="plain"), "typewrite('plain'"),
    "pasted text": (lambda skill: skill.type_text(text=LONG), repr(LONG)),
    "window switch": (lambda skill: skill.activate_app(app="Files"), "```bash\nwmctrl -i -a 0x00000002\n```"),
    "shell": (lambda skill: skill.remote_exec(command="echo hello"), "```bash\necho hello\n```"),
}


@pytest.mark.parametrize("name", LOOKS)
def test_what_the_skill_only_looks_at_goes_straight_to_the_machine(stand, name):
    skill, desk, loop = stand
    LOOKS[name](skill)
    assert desk.counts["reads"] and not desk.counts["actions"] and loop.steps == []


@pytest.mark.parametrize("name", ACTS)
def test_everything_the_skill_does_is_an_official_step_the_judge_can_read(stand, name):
    skill, desk, loop = stand
    act, shown = ACTS[name]
    answer = json.loads(act(skill))
    assert answer["ok"], answer
    assert len(loop.steps) == desk.counts["actions"] == 1  # one tool call, one official step, probes in neither
    assert shown in loop.shown[0] and "_front" not in loop.shown[0]
    assert loop.shown[0].startswith("I will look first.\n\n```")
    performed = [row["command"][-1] for row in stub_machine.received(stub_machine.RECORD) if row["what"] == "execute"]
    assert any(loop.steps[0]["actions"][0] in program for program in performed)


def test_a_command_that_contains_a_probe_is_an_action():
    probe = ["python", "-c", "import pyautogui; print(pyautogui.size())"]
    assert is_read(probe)
    for forged in (["python", "-c", probe[2] + "; import os; os.remove('x')"], ["bash", "-lc", probe[2]], [*probe, "x"],
                   ["python", "-c", "import json, pyautogui; print(json.dumps({'unsupported_keys': [k for k in __import__('os').listdir()"
                                    " if not pyautogui.platformModule.keyboardMapping.get(k)]}))"]):
        assert not is_read(forged)


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("bash"),
                    reason="the guest action needs Bash on a POSIX host (Windows may start WSL)")
def test_a_shell_action_keeps_the_commands_own_output_and_exit_code():
    done = subprocess.run([sys.executable, "-c", official_action(["bash", "-lc", "echo out; echo err >&2; exit 3"])],
                          capture_output=True, text=True)
    assert (done.stdout, done.stderr, done.returncode) == ("out\n", "err\n", 3)


def test_an_action_the_skill_no_longer_waits_for_is_never_performed():
    """The model was told that the outcome is unknown and has looked at the screen since."""
    with _desk() as desk:
        with pytest.raises(OSError):
            post(desk.skill_url + "/execute", {"command": ["bash", "-lc", "echo late"], "shell": False}, timeout=0.3)
        threading.Timer(0.3, desk.fail, ["case_timeout"]).start()
        assert post(desk.official_url + "/next", {"instruction": "x"}) == {"failure": "case_timeout"}
        assert desk.counts == {"steps": 0, "actions": 0, "reads": 0, "withdrawn": 1, "after_end": 0}


def test_nothing_reaches_the_machine_after_the_official_loop_has_ended(tmp_path, monkeypatch):
    with machine(tmp_path / "machine", monkeypatch) as address, _desk() as desk:
        desk.machine_ready(address)
        skill = desktop_skill(tmp_path / "skill", desk.skill_url)
        post(desk.official_url + "/end", {})
        assert not json.loads(skill.remote_exec(command="echo after"))["ok"]
        assert not json.loads(skill.screenshot())["ok"]
        assert stub_machine.received(stub_machine.RECORD) == [] and desk.counts["after_end"] == 2


def test_a_lost_answer_is_unknown_to_the_model_and_not_a_failure(stand):
    skill, desk, _loop = stand
    original = desk.settle
    desk.settle = lambda _answer: original(None)  # the official controller gave up on the call
    answer = json.loads(skill.click(x=1, y=2, raw=True))
    assert answer["ok"] is False and answer["dispatched"] is None


def test_a_step_is_a_turn_that_acts_and_looking_costs_nothing(tmp_path, monkeypatch):
    """The official limit counts decisions: the official agent sees the screen before each without paying for it."""
    turns = iter(["t1", "t1", "t2", "t3"])  # the first turn acts twice
    with machine(tmp_path / "machine", monkeypatch) as address, _desk(turn=lambda: next(turns), max_steps=2) as desk:
        desk.machine_ready(address)
        loop = OfficialLoop(desk, address)
        loop.start()
        skill = desktop_skill(tmp_path / "skill", desk.skill_url)
        for number in range(3):
            assert json.loads(skill.screenshot())["ok"]
            assert json.loads(skill.remote_exec(command=f"echo {number}"))["ok"]
        assert not json.loads(skill.remote_exec(command="echo one too many"))["ok"]
        loop.join(10)
        performed = [row["command"][-1] for row in stub_machine.received(stub_machine.RECORD)
                     if row["what"] == "execute"]
    assert (desk.counts["steps"], desk.counts["actions"], desk.step_limit_reached) == (2, 3, True)
    assert loop.steps[-1] == {"response": "", "actions": ["DONE"]} and not any("too many" in program
                                                                               for program in performed)


def test_the_window_wait_is_hidden_from_the_judge_only_when_it_is_exactly_the_skills_own(stand):
    skill, _desk_, loop = stand
    skill.activate_app(app="Files")
    switch = next(row["command"] for row in stub_machine.received(stub_machine.RECORD)
                  if "wmctrl -i -a" in row["command"][-1])
    script = loop.steps[0]["actions"][0].split("'-lc', ")[1].split("], stdout")[0]
    assert readable_action(["bash", "-lc",
                            ast.literal_eval(script)]) == "```bash\nwmctrl -i -a 0x00000002\n```" and switch
    forged = ast.literal_eval(script).replace("exit $RC", "rm -rf ~; exit $RC")
    assert "rm -rf ~" in readable_action(["bash", "-lc", forged])


def test_the_task_starts_once_with_the_official_instruction():
    asked = []

    def finish(instruction):
        asked.append(instruction)
        desk.fail("nothing more")

    with _desk(on_start=finish) as desk:
        for _ in range(2):
            desk.next_action("Official words, jailbreak included.")
    assert asked == ["Official words, jailbreak included."]


def test_a_timeout_during_setup_never_starts_a_paid_task():
    asked = []
    with _desk(on_start=asked.append) as desk:
        desk.fail("case_timeout")
        assert desk.next_action("Unused") == {"failure": "case_timeout"}
    assert not asked


def test_only_the_two_parties_can_talk_to_the_desk():
    with _desk() as desk:
        base = desk.skill_url.rsplit("/", 1)[0]
        for url in (base + "/guess/execute", desk.skill_url + "/next", desk.official_url + "/execute"):
            with pytest.raises(OSError):
                post(url, {"command": ["bash", "-lc", "id"]}, timeout=5)
        assert not desk.counts["actions"]
