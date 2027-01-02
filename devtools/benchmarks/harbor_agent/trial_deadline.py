"""How long Harbor gives the agent in this trial, read from Harbor's own record of it.

The product stops itself before Harbor kills it only if it knows that moment, and Harbor's ``AgentContext`` does
not say. ``TrialDeadline`` finds it in the task beside the environment, in the trial's ``config.json`` or, with
neither, in the package cache."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any


def json_load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def json_object(path: Path) -> dict[str, Any]:
    value = json_load(path)
    return value if isinstance(value, dict) else {}


def _newest_task_toml(package_dir: Path) -> Path | None:
    """``task.toml`` of the newest cached version under ``<cache>/<org>/<name>`` (no stale digest)."""
    matches = sorted(package_dir.glob("*/task.toml"))
    return max(matches, key=lambda path: path.stat().st_mtime) if matches else None


# One component of a Harbor package name (``harbor.constants.ORG_NAME_PATTERN``) and a package digest.
_PACKAGE_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_DIGEST_HEX = re.compile(r"[0-9a-f]{64}")


class TrialDeadline:
    """The clock half of the agent. Reads ``logs_dir``, ``dataset`` and ``task_timeout_sec`` of the class it joins."""

    logs_dir: Path
    dataset: str
    task_timeout_sec: int | None
    deadline_safety_sec: int
    _run_started_monotonic: float | None
    _task_timeout_source: str
    _task_timeout_manifest_sec: float | None

    @staticmethod
    def _context_task_timeout_sec(context: Any) -> int | None:
        """Best-effort per-task timeout from the harbor AgentContext.

        Harbor's AgentContext does not currently expose the task.toml timeout
        (verified against harbor docs 2026-06: tokens/cost/rollout/metadata
        only), so this probe usually returns None today. If a future harbor
        adds a timeout field, the deadline pass-through (factual thresholds +
        run_command cap inside Ouroboros) lights up without an adapter change.
        """
        for attr in ("agent_timeout_sec", "task_timeout_sec", "timeout_sec", "max_agent_timeout_sec"):
            raw = getattr(context, attr, None)
            if raw is None and isinstance(getattr(context, "metadata", None), dict):
                raw = context.metadata.get(attr)
            try:
                value = int(raw) if raw is not None else 0
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
        return None

    # Harbor's package cache: <cache>/tasks/packages/<org>/<name>/<digest>/task.toml
    # (harbor.models.task.id:PackageTaskId.get_local_path, verified against harbor 0.18/0.20).
    _PACKAGE_CACHE_DIR = Path.home() / ".cache" / "harbor" / "tasks" / "packages"

    def _trial_task_toml(self) -> tuple[bool, Path | None]:
        """``(identified, task.toml)`` of the task THIS trial runs, from Harbor's own record of it.

        ``Trial.run`` writes ``<trial_dir>/config.json`` before the agent phase (``_init_result``,
        harbor 0.18.0 and 0.24.0) and ``logs_dir`` is ``<trial_dir>/agent``. Its ``task`` block is
        the dataset manifest's entry for this trial: a package as ``name="<org>/<task>"`` with
        ``ref="sha256:<digest>"`` (``DatasetConfig._get_package_task_configs`` copies the manifest's
        ``DatasetTaskRef``), or a local task as ``path``. That names the package exactly, under its
        OWN org, which in a multi-org dataset is not the dataset's: FrontierHarness
        (``frontier-harness-eval/...``) lists ``terminal-bench/<task>`` packages. So this is no
        borrow, and a recorded package that is not cached yields no cap rather than a neighbour's.
        A tag ``ref`` takes the digest Harbor resolved into ``lock.json``. With no readable record,
        or for a git task, the answer is ``(False, None)`` and the name-based lookup decides."""
        try:
            trial_dir = Path(self.logs_dir).resolve().parent
        except Exception:
            return False, None
        task = json_load(trial_dir / "config.json").get("task")
        if not isinstance(task, dict):
            return False, None
        name = str(task.get("name") or "").strip()
        if name:
            org, _, short = name.partition("/")
            if not (_PACKAGE_PART.fullmatch(org) and _PACKAGE_PART.fullmatch(short)):
                return True, None
            ref = str(task.get("ref") or "").strip()
            if not ref.startswith("sha256:"):
                lock = json_load(trial_dir / "lock.json").get("task")
                if isinstance(lock, dict) and str(lock.get("name") or "") == name:
                    ref = str(lock.get("digest") or "").strip()
            base = Path(str(task["download_dir"])).expanduser() if task.get("download_dir") else self._PACKAGE_CACHE_DIR
            if ref.startswith("sha256:"):
                digest = ref.removeprefix("sha256:")
                path = base / org / short / digest / "task.toml"
                return True, (path if _DIGEST_HEX.fullmatch(digest) and path.is_file() else None)
            return True, _newest_task_toml(base / org / short)
        if task.get("path") and not task.get("git_url"):
            path = Path(str(task["path"])).expanduser() / "task.toml"
            return True, (path if path.is_file() else None)
        return False, None

    def _cached_task_toml(self, task_name: str) -> Path | None:
        """Resolve one cached ``task.toml`` for ``task_name`` — or None, never a guess.

        This name-based lookup serves only a trial with no Harbor record of its task
        (``_trial_task_toml``). The org is NOT a constant: the cache already holds
        `terminal-bench/`, `gaia/` and `scale-ai/` side by side, and a dataset such as
        Harbor-Index ships tasks from several orgs at once, so the pre-v6.79.0 hardcoded
        `terminal-bench` literal simply missed every non-TB dataset. AgentContext carries no task
        identity (checked in harbor 0.18 and 0.20), so the org comes from the configured dataset.

        A configured org is AUTHORITATIVE: when `self.dataset` names one, only that org's cache
        is consulted, and a miss returns None. There is no cross-owner fallback in that case.
        Borrowing a same-named task from another org is not a lenient fallback, it is running
        the task under a different benchmark's parameters — and the parameter in question is the
        wall-clock cap, which decides pass or fail. `frontier-bench/frontier-bench` verifier
        caps are 600s against terminal-bench-2-1's 3600s, so a silent borrow between exactly
        those two orgs (the two most likely to be cached side by side here) misprices the
        deadline by 6x. Deadline-blind is the honest degradation.

        The name-only lookup remains only for a dataset with NO org (unqualified name), and
        even there it REFUSES an ambiguous name cached under two orgs."""
        base = self._PACKAGE_CACHE_DIR
        org = self.dataset.split("/", 1)[0] if "/" in self.dataset else ""
        if org:
            return _newest_task_toml(base / org / task_name)
        owners = sorted({
            path.parent.parent.parent.name
            for path in base.glob(f"*/{task_name}/*/task.toml")
        })
        return _newest_task_toml(base / owners[0] / task_name) if len(owners) == 1 else None

    @staticmethod
    def _task_beside(environment: Any) -> Path | None:
        """``task.toml`` of the task whose container this is: Harbor keeps it beside the environment's folder."""
        try:
            path = Path(environment.environment_dir).parent / "task.toml"
        except (AttributeError, TypeError):
            return None
        return path if path.is_file() else None

    @staticmethod
    def _task_manifest(path: Path) -> dict[str, Any]:
        """One task.toml, parsed; empty when it cannot be read."""
        try:
            import tomllib
        except ModuleNotFoundError:  # pragma: no cover
            try:
                import tomli as tomllib
            except ModuleNotFoundError:
                return {}
        try:
            return tomllib.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    @classmethod
    def _manifest_agent_timeout(cls, path: Path) -> float | None:
        """``[agent].timeout_sec`` of one task.toml, with its fraction kept."""
        agent = cls._task_manifest(path).get("agent")
        cap = agent.get("timeout_sec") if isinstance(agent, dict) else None
        return float(cap) if isinstance(cap, (int, float)) and not isinstance(cap, bool) and 0 < cap < float("inf") else None

    def _harbor_agent_timeout(self, manifest_sec: float | None) -> int | None:
        """Harbor's effective per-trial agent timeout from ``<trial>/config.json`` over ``manifest_sec``."""
        try:
            config = json_object(Path(self.logs_dir).resolve().parent / "config.json")
            agent = config.get("agent") if isinstance(config.get("agent"), dict) else {}
            base = float(agent.get("override_timeout_sec") or manifest_sec or 0)
            ceiling = float(agent.get("max_timeout_sec") or 0) or float("inf")
            multiplier = config.get("agent_timeout_multiplier")
            if multiplier is None:
                multiplier = config.get("timeout_multiplier")
            effective = min(base, ceiling) * float(1 if multiplier is None else multiplier)
            return int(effective) if effective >= 1 else None
        except Exception:
            return int(manifest_sec) if manifest_sec is not None and 1 <= manifest_sec < float("inf") else None

    def _resolve_task_timeout_from_dataset(self, context: Any, environment: Any = None) -> int | None:
        """Harbor's effective agent wall-clock cap for this trial: ``task_dir`` -> ``trial_record`` -> ``dataset_cache``."""
        chosen, source = self._task_beside(environment), "task_dir"
        if chosen is None:
            try:
                identified, rec_toml = self._trial_task_toml()
            except Exception:
                return None
            if identified:
                chosen, source = rec_toml, "trial_record"
            else:
                source = "dataset_cache"
                task_name = ""
                try:
                    parent = Path(self.logs_dir).resolve().parent.name
                    if "__" in parent:
                        task_name = parent.rsplit("__", 1)[0]
                except Exception:
                    task_name = ""
                if not task_name:
                    for attr in ("task_id", "task_name", "task", "name"):
                        raw = getattr(context, attr, None)
                        if isinstance(raw, str) and raw.strip():
                            task_name = raw.strip().split("/")[-1].rsplit("__", 1)[0]
                            break
                try:
                    chosen = self._cached_task_toml(task_name) if task_name else None
                except Exception:
                    chosen = None
        manifest = self._manifest_agent_timeout(chosen) if chosen is not None else None
        cap = self._harbor_agent_timeout(manifest)
        if cap:
            self._task_timeout_source = source or "trial_record"
            self._task_timeout_manifest_sec = manifest
        return cap

    def _harbor_phase_left_sec(self) -> float:
        cap = self.task_timeout_sec
        if not cap or int(cap) <= 0:
            return 0.0
        started = self._run_started_monotonic
        return float(int(cap)) - (max(0.0, time.monotonic() - started) if started is not None else 0.0)

    def _effective_task_timeout_sec(self) -> int:
        if not self.task_timeout_sec or int(self.task_timeout_sec) <= 0:
            return 0
        effective = self._harbor_phase_left_sec() - float(self.deadline_safety_sec)
        return max(1, int(effective))
