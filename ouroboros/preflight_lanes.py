"""The sessions of one gate run in its one disposable checkout, and its red tests asked again there.

``preflight_runner`` assembles the candidate, decides what a lane that did not end red means and mints the proof. This
module owns what every session of a run shares (custody, record, budget) and the questions a red lane leaves: once more
with the change, then on each commit the change started from. What the answers mean is ``preflight_whose``'s.
"""
from __future__ import annotations

import time
from typing import Optional

from ouroboros import preflight_whose as whose
from ouroboros.preflight_diagnosis import _containment_failed, _diagnosis


def record_lane(evidence, lane, result, **facts) -> None:
    """One lane's observed exit/containment and its separate diagnostic errors."""
    evidence.setdefault("lanes", []).append({"lane": lane, **facts})
    fact = result.get if isinstance(result, dict) else lambda name, default: getattr(result, name, default)
    evidence.setdefault("evidence_errors", []).extend(fact("evidence_errors", ()))
    evidence.setdefault("containment_tokens", []).append(fact("containment_token", ""))


class Leaked(Exception):
    """A session asked again left processes alive: the gate refuses as it does for a pass that did."""


class Lanes:
    """The sessions of one gate run in its one disposable checkout. A pass, a red asked again and a red asked on a
    starting commit are owned, recorded and charged to the run's budget the same way.

    The checkout is set to a starting commit only after everything the change is owed, and never back: a second tree of
    this repository cost minutes on a loaded computer where setting this one costs seconds, and the paths a failure
    names stay the same."""

    def __init__(self, evidence, worktree, temp_root, timeout, max_output, *, run_pytest, run_web, run_git):
        """``run_pytest(spec, seconds left, *node)``, ``run_web(seconds left, files, **alone)`` and
        ``run_git(args)`` are the runner's own, bound to this checkout."""
        self.evidence, self.worktree, self.temp_root = evidence, worktree, temp_root
        self.timeout, self.max_output = timeout, max_output
        self.run_pytest, self.run_web, self.run_git = run_pytest, run_web, run_git
        self.started, self.asked, self.node = time.monotonic(), 0, ()
        self.unproven = ""  # armed before a session starts, cleared only by that session's own proven reap

    def left(self) -> Optional[float]:
        return None if self.timeout is None else self.timeout - (time.monotonic() - self.started)

    def web(self, files, **alone) -> Optional[dict]:
        from ouroboros.preflight_inventory import launching

        self.unproven = "the node lane did not return, so its teardown is unconfirmed"
        with launching(self.evidence):
            result = self.run_web(self.left(), files, **alone)
        self.evidence["execution"] = (result or {}).get("execution", "not_run")
        self.unproven = (result or {}).get("reap_error") or ""
        if result is not None:
            record_lane(self.evidence, "node", result, returncode=result.get("returncode"), containment_error=self.unproven)
        return result

    def pytest(self, spec, collected=lambda: None):
        from ouroboros.preflight_inventory import launching

        self.unproven = f"the {spec.label} pass did not return, so its teardown is unconfirmed"
        with launching(self.evidence):
            result = self.run_pytest(spec, self.left(), *self.node)
        self.unproven = result[2]
        record_lane(self.evidence, "pytest", result, returncode=result[0], containment_error=result[2],
                     **{"pass": spec.label, "tests_collected": collected()})
        return result

    def _again(self, spec, ids, alone) -> whose.Session:
        """The recorded answers of one more session over exactly ``ids``; a module this tree lacks is not asked."""
        from ouroboros.preflight_inventory import repeat_pass

        web = spec is None
        modules = {node.split("::", 1)[0] for node in ids}
        missing = frozenset(path for path in modules if not (self.worktree / path).is_file())
        ids = [node for node in ids if node.split("::", 1)[0] not in missing]
        left = self.left()
        if not ids or left is not None and left <= 0:
            return whose.Session(collected=not ids, missing=missing)
        self.asked += 1
        if web:
            result = self.web(whose.web_files(ids), alone=True) or {}
            leaked, journal = result.get("reap_error"), result.get("journal")
        else:
            label = f"again-{self.asked}"
            leaked = self.pytest(repeat_pass(spec, ids, label, alone=alone, temp_root=self.temp_root,
                                             inventory_dir=self.evidence["path"]))[2]
            journal = self.evidence["path"] / f"inventory-{label}.jsonl"
        if leaked:
            raise Leaked(_containment_failed(f"again-{self.asked}", leaked, self.max_output))
        return whose.read_session(journal)._replace(missing=missing) if journal else whose.Session(missing=missing)

    def with_change(self, specs, passes, web) -> tuple:
        """``(tries, unanswered)`` of the red lanes: ``passes`` as ``[(spec, session)]``, ``web`` the Node lane's session.
        A test is asked again under the run's own xdist pass, whichever of ``specs`` it was red in."""
        from ouroboros.test_evidence import DURATIONS_POINTER

        (self.temp_root / DURATIONS_POINTER).unlink(missing_ok=True)  # a partial file's time is no weight
        self.alone = next((spec for spec in specs if spec.parallel), specs[0] if specs else None)
        tries, unanswered = whose.attempts(
            [session for _spec, session in passes], lambda index, ids: self._again(passes[index][0], ids, False),
            lambda ids: self._again(self.alone, ids, True))
        if web is not None:
            more, left = whose.attempts([web], lambda _index, ids: self._again(None, ids, True),
                                        lambda ids: self._again(None, ids, True))
            tries, unanswered = {**tries, **more}, unanswered + left
        return tries, unanswered

    def without_change(self, tries, unanswered, starts) -> dict:
        """The settlement, once each starting commit was asked what stayed red with the change and no earlier one explained."""
        answers: list = []
        for commit in starts:
            known = {row["id"] for row in whose.judge(tries, (), answers)["before"]} if answers else set()
            owed = [node for node in whose.persistent(tries) if node not in known]
            if not owed:
                break
            found: dict = {}
            if problem := self._set_to(commit):
                self.evidence.setdefault("evidence_errors", []).append(f"{commit[:12]} was not asked: {problem}")
            else:
                for web in (True, False):
                    if ids := [node for node in owed if node.startswith("web/") is web]:
                        found.update(whose.ask(lambda ids, web=web: self._again(None if web else self.alone, ids, True), ids)[0])
            answers.append((commit, found))
        return whose.judge(tries, unanswered, answers)

    def _set_to(self, commit: str) -> str:
        """Set the checkout to ``commit`` with nothing of the change or of its tests left in it, ignored files included."""
        for args in (["-c", "core.autocrlf=false", "-c", "core.eol=lf", "checkout", "--quiet", "--force", "--detach", commit],
                     ["clean", "-ffdxq"]):
            done = self.run_git(args)
            if done.returncode != 0:
                return done.stderr.strip() or f"git exited {done.returncode}"
        return ""


def settled_block(record: dict, said: str, max_output: int) -> str:
    """The refusal of a run whose reds were asked again: whose each is, then what the lanes printed."""
    broken, open_ = len(record["broken"]), len(record["unsettled"])
    found = "; ".join(filter(None, (f"this change broke {broken} test{'s'[:broken != 1]}" if broken else "",
                                    f"{open_} red test{'s'[:open_ != 1]} not established whose" if open_ else "")))
    return _diagnosis(f"⚠️ PRE_PUSH_TEST_ERROR: {found}", whose.render(record, max_output * 2 // 3), said, max_output)
