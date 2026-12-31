"""The sessions of one gate run in its one disposable checkout, and its red tests asked again there.

``preflight_runner`` assembles the candidate, decides what a lane that did not end red means and mints the proof. This
module owns what every session of a run shares (custody, record, budget) and the questions a red lane leaves: once more
with the change, then on each commit the change started from. What the answers mean is ``preflight_whose``'s.
"""
from __future__ import annotations

import contextlib
from pathlib import Path
import time
from typing import Optional

from ouroboros import preflight_whose as whose
from ouroboros.preflight_diagnosis import _bounded, _diagnosis, lane_block


SHARED_BY_THE_RUN = "shared test "  # opens the owner's line of what one session leaves for the next (tests/_worlds.py)


def record_lane(evidence, lane, result, **facts) -> None:
    """One lane's observed exit/containment, the most memory its tree held, its memory stop, and its separate
    diagnostic errors."""
    fact = result.get if isinstance(result, dict) else lambda name, default: getattr(result, name, default)
    memory = {"peak_rss_bytes": fact("peak_rss_bytes", 0), "overload_stop": str(fact("overload_stop", None) or "")}
    evidence.setdefault("lanes", []).append({"lane": lane, **facts, **{name: seen for name, seen in memory.items() if seen}})
    evidence.setdefault("evidence_errors", []).extend(fact("evidence_errors", ()))
    evidence.setdefault("containment_tokens", []).append(fact("containment_token", ""))


class Stopped(Exception):
    """A session ended the run: a repeat, as a first pass does, by leaving processes alive (``cause``: ``containment``) or
    by being red itself with the change (``pytest_exit``), or any session the memory watch stopped (``memory_stop``)."""

    def __init__(self, message: str, cause: str):
        super().__init__(message)
        self.cause = cause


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
        self.shared = temp_root  # OUROBOROS_TEST_TEMP_ROOT of every session here
        self.started, self.asked, self.node = time.monotonic(), 0, ()
        self.unproven = ""  # armed before a session starts, cleared only by that session's own proven reap

    def left(self) -> Optional[float]:
        return None if self.timeout is None else self.timeout - (time.monotonic() - self.started)

    @contextlib.contextmanager
    def _session(self, name: str):
        """One session's custody until it answers for itself. One that raised after the memory watch had stopped it ends
        the run as that stop, with what it raised in the body; an interrupt stays an interrupt."""
        from ouroboros.preflight_inventory import launching

        self.unproven = f"{name} did not return, so its teardown is unconfirmed"
        try:
            with launching(self.evidence):
                yield
        except Exception as exc:
            if not (stop := getattr(exc, "preflight_lane_stop", None)):
                raise
            cause, refusal = lane_block(name, exc.preflight_lane_teardown, stop, self.max_output, detail=f"it raised: {exc}")
            raise Stopped(refusal, cause) from exc

    def web(self, files, **alone) -> Optional[dict]:
        before = self.evidence.get("execution", "not_run")
        with self._session("the node lane"):
            result = self.run_web(self.left(), files, **alone)
        self.unproven = (result or {}).get("unproven", (result or {}).get("reap_error")) or ""
        if result and result.get("execution") == "executed":
            record_lane(self.evidence, "node", result, returncode=result.get("returncode"), containment_error=self.unproven)
        else:  # An inactive lane or a failed version probe says nothing about earlier launches.
            self.evidence["execution"] = before
        return result

    def warm(self, run, files) -> str:
        """The bytecode warm before the passes (``run(seconds left, files)``): the prefix every pass reads. It decides
        nothing, so the budget is not charged for it, and one that failed or ran out of time leaves the passes cold.
        Returns its block, a tree that outlived it or a memory stop, or ``""``."""
        began = time.monotonic()
        with self._session("the bytecode warm"):
            result = run(None if self.timeout is None else max(0.0, self.left()), files)
        self.started += time.monotonic() - began  # the passes keep the budget the warm found
        self.unproven = result[2] if result else ""
        cause, refusal = lane_block(
            "the warm", self.unproven, getattr(result, "overload_stop", None), self.max_output,
            leak="The bytecode warm collects the candidate's test tree once; a tree it leaves alive survives into the "
                 "passes and past teardown, so its verdict is not accepted. Find what the candidate's collection starts "
                 "and does not wait for.")
        if refusal:
            self.evidence["block_cause"] = "warm_containment" if cause == "containment" else cause
        return refusal or ""

    def pytest(self, spec, collected=lambda: None):
        with self._session(f"the {spec.label} pass"):
            result = self.run_pytest(spec, self.left(), *self.node)
        self.unproven = result[2]
        record_lane(self.evidence, "pytest", result, returncode=result[0], containment_error=result[2],
                     **{"pass": spec.label, "tests_collected": collected()})
        return result

    def _again(self, spec, ids, *, alone, here=True) -> whose.Session:
        """The recorded answers of one more session over exactly ``ids``, ``spec``'s (``None``: the Node lane's); a
        module this tree lacks is not asked."""
        from ouroboros.preflight_inventory import repeat_pass

        web = spec is None
        modules = {node.split("::", 1)[0] for node in ids}
        missing = frozenset(path for path in modules if not (self.worktree / path).is_file())
        ids = [node for node in ids if node.split("::", 1)[0] not in missing]
        left = self.left()
        if not ids or left is not None and left <= 0:
            return whose.Session(collected=not ids, missing=missing, whole=not ids)
        self.asked, said = self.asked + 1, ""
        label = f"again-{self.asked}"
        if web:
            result = self.web(whose.web_files(ids), alone=True) or {}
            code, stop, journal = result.get("returncode"), result.get("overload_stop"), result.get("journal")
        else:
            result = self.pytest(repeat_pass(spec, ids, label, alone=alone, temp_root=self.temp_root,
                                             inventory_dir=self.evidence["path"], here=here))
            (code, said), stop = result[:2], getattr(result, "overload_stop", None)
            journal = self.evidence["path"] / f"inventory-{label}.jsonl"
        cause, refusal = lane_block(f"the {label} pass", self.unproven, stop, self.max_output)
        if refusal:
            raise Stopped(refusal, cause)
        session = whose.read_session(journal, code) if journal else whose.Session()
        if session.itself and here:
            raise Stopped(_diagnosis("⚠️ PRE_PUSH_TEST_ERROR: a repeat of the red tests failed as a session", "A check of the whole "
                                     "session made it red, which no test answers for. Its words are in the output.", said, self.max_output),
                          "pytest_exit")
        return session._replace(missing=missing)

    def with_change(self, red) -> list:
        """``[(spec, tries, unanswered)]`` of the red lanes, ``red`` as ``[(spec, session)]``."""
        from ouroboros.test_evidence import DURATIONS_POINTER

        (self.temp_root / DURATIONS_POINTER).unlink(missing_ok=True)  # a partial file's time is no weight
        return [(spec, *whose.attempts(session, lambda ids, spec=spec: self._again(spec, ids, alone=False),
                                       lambda ids, spec=spec: self._again(spec, ids, alone=True))) for spec, session in red]

    def without_change(self, asked, starts) -> dict:
        """The settlement of ``with_change``'s lanes, once each starting commit was asked what stayed red with the change
        and no earlier one explained."""
        answers: list = [[] for _lane in asked]
        unasked = {}
        for commit in starts:
            owed = []
            for (_spec, tries, _unanswered), seen in zip(asked, answers):
                known = {row["id"] for row in whose.judge(tries, (), seen)["before"]}
                owed.append([node for node in whose.persistent(tries) if node not in known])
            if not any(owed):
                break
            if problem := self._set_to(commit):
                unasked[commit] = problem
            for (spec, _tries, _unanswered), seen, ids in zip(asked, answers, owed):
                seen.append((commit, {} if problem or not ids else whose.ask(
                    lambda ids, spec=spec: self._again(spec, ids, alone=True, here=False), ids, here=False)[0]))
        record = whose.together([whose.judge(tries, unanswered, seen)
                                 for (_spec, tries, unanswered), seen in zip(asked, answers)])
        return {**record, **({"unasked": unasked} if unasked else {})}

    def _forget_built(self) -> str:
        """Remove what this run's sessions built for each other (``tests/_worlds.py``: copies of the source, installed
        bodies): laid out by the changed code, it would answer for a starting commit."""
        from ouroboros.test_environment import SCRATCH_MARKER, retention_markers
        from ouroboros.test_evidence import remove_scratch_tree

        try:
            for marker in list(Path(self.shared).glob(f"*/{SCRATCH_MARKER}")):
                if SHARED_BY_THE_RUN in marker.read_text(encoding="utf-8"):
                    if held := retention_markers(marker.parent):
                        return f"what the change's tests built is kept for you: {held[0].parent.name}"
                    remove_scratch_tree(marker.parent)
        except (OSError, RuntimeError, ValueError) as exc:
            return f"what the change's tests built is still there: {exc}"
        return ""

    def _set_to(self, commit: str) -> str:
        """Set the checkout to ``commit`` with nothing of the change or of its tests left in it, ignored files included.
        One the owner asked to keep (``OUROBOROS_PREFLIGHT_KEEP``, a diagnostic folder inside it) stays as it is."""
        from ouroboros.test_environment import RETENTION_MARKER

        if (self.temp_root / RETENTION_MARKER).exists():
            return "this run's checkout is kept for you as the change's tests left it"
        if problem := self._forget_built():
            return problem
        for args in (["-c", "core.autocrlf=false", "-c", "core.eol=lf", "checkout", "--quiet", "--force", "--detach", commit],
                     ["clean", "-ffdxq"]):
            done = self.run_git(args)
            if done.returncode != 0:
                return done.stderr.strip() or f"git exited {done.returncode}"
        return ""


def beside_earlier_reds(verdict: Optional[str], evidence: dict, max_output: int) -> Optional[str]:
    """The refusal of a run that stopped with red lanes not yet settled (``settled_block`` answers for the others): their
    words stay beside what stopped it, and nothing says whose they are."""
    if not verdict or not evidence.get("said") or "whose" in evidence:
        return verdict
    return _diagnosis(_bounded(verdict, max_output * 2 // 3), "Red earlier in this run, which ended before it could tell whether "
                      "this change broke them:", "\n\n".join(evidence["said"]), max_output)


def settled_block(record: dict, said: str, max_output: int) -> str:
    """The refusal of a run whose reds were asked again: whose each is, then what the lanes printed."""
    broken, open_ = len(record["broken"]), len(record["unsettled"])
    found = "; ".join(filter(None, (f"this change broke {broken} test{'s'[:broken != 1]}" if broken else "",
                                    f"{open_} red test{'s'[:open_ != 1]} not established whose" if open_ else "")))
    return _diagnosis(f"⚠️ PRE_PUSH_TEST_ERROR: {found}", whose.render(record, max_output * 2 // 3), said, max_output)
