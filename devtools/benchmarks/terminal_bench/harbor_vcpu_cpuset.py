"""Disjoint host vCPU allocator (``cpuset``) for concurrent Harbor Docker trials (Harbor 0.18–0.24+).

Prevents CPU time-slicing noise across parallel benchmark containers on multi-core Linux stands by
assigning each trial's compose services a disjoint ``cpuset`` slice under an ``flock`` state file.
Can be imported directly or invoked as a Harbor CLI wrapper:
    python -m devtools.benchmarks.terminal_bench.harbor_vcpu_cpuset <harbor args...>
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any


def parse_cpu_list(spec: str) -> list[int]:
    """Expand a Linux CPU list string such as ``'0-7,16-23'`` into sorted unique integers."""
    cpus: set[int] = set()
    for part in str(spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"invalid CPU range: {part!r}")
            cpus.update(range(lo, hi + 1))
        else:
            cpus.add(int(part))
    return sorted(cpus)


def available_host_cpus(pool_spec: str = "") -> list[int]:
    if pool_spec.strip():
        return parse_cpu_list(pool_spec)
    if hasattr(os, "sched_getaffinity"):
        try:
            return sorted(os.sched_getaffinity(0))
        except OSError:
            pass
    count = os.cpu_count() or 1
    return list(range(count))


class DisjointCPUSetPool:
    """Process-safe ``flock`` allocator mapping trial directory keys to disjoint CPU lists."""

    def __init__(self, state_path: Path, cpus: list[int]) -> None:
        self.state_path = Path(state_path)
        self.cpus = sorted(set(cpus))
        if not self.cpus:
            raise ValueError("CPU pool cannot be empty")

    def _with_state(self, fn: Any) -> Any:
        import fcntl

        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.state_path.with_suffix(self.state_path.suffix + ".lock")
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                raw: dict[str, Any] = {}
                if self.state_path.is_file():
                    try:
                        loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            raw = loaded
                    except ValueError:
                        raw = {}
                allocations: dict[str, dict[str, Any]] = raw.get("allocations") if isinstance(raw.get("allocations"), dict) else {}
                # Reap allocations held by dead host PIDs so a crashed runner never leaks cores.
                live: dict[str, dict[str, Any]] = {}
                for key, entry in allocations.items():
                    pid = int((entry or {}).get("pid") or 0)
                    if pid > 0 and pid != os.getpid():
                        try:
                            os.kill(pid, 0)
                        except ProcessLookupError:
                            continue
                        except PermissionError:
                            pass
                    live[key] = entry
                result = fn(live)
                tmp = self.state_path.with_suffix(f".tmp.{os.getpid()}")
                tmp.write_text(json.dumps({"allocations": live}, sort_keys=True), encoding="utf-8")
                tmp.replace(self.state_path)
                return result
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def acquire(self, key: str, count: int) -> list[int]:
        needed = max(1, int(count))

        def _op(live: dict[str, dict[str, Any]]) -> list[int]:
            existing = live.get(key)
            if isinstance(existing, dict) and isinstance(existing.get("cpus"), list) and len(existing["cpus"]) >= needed:
                return [int(c) for c in existing["cpus"][:needed]]
            used = {int(c) for k, entry in live.items() if k != key for c in (entry.get("cpus") or [])}
            free = [c for c in self.cpus if c not in used]
            if len(free) < needed:
                raise RuntimeError(
                    f"insufficient free vCPUs in pool for {key}: requested {needed}, free {len(free)} of {len(self.cpus)}"
                )
            chosen = free[:needed]
            live[key] = {"cpus": chosen, "pid": os.getpid()}
            return chosen

        return self._with_state(_op)

    def release(self, key: str) -> None:
        self._with_state(lambda live: live.pop(key, None))


_CPUS_LINE_RE = re.compile(r"^([ \t]+)cpus:\s*([0-9.]+)\s*$", re.M)


def inject_cpuset_into_compose_yaml(yaml_text: str, cpus: list[int]) -> str:
    """Add ``cpuset: "a,b,..."`` beside every service ``cpus:`` line in Harbor's resources compose file."""
    if not cpus or "cpuset:" in yaml_text:
        return yaml_text
    cpuset_str = ",".join(str(c) for c in cpus)
    return _CPUS_LINE_RE.sub(lambda m: f'{m.group(0)}\n{m.group(1)}cpuset: "{cpuset_str}"', yaml_text)


def install_harbor_cpuset_patch(state_path: Path | None = None, pool_spec: str | None = None) -> DisjointCPUSetPool:
    """Patch Harbor's Docker environment compose writer (0.18.0 and 0.24.0 ``gpus`` kwarg) and ``stop``."""
    from harbor.environments.docker import docker as harbor_docker

    resolved_state = state_path or Path(
        os.environ.get("OUROBOROS_HARBOR_CPUSET_STATE") or "/tmp/ouroboros-harbor-cpuset.json"
    )
    resolved_spec = pool_spec if pool_spec is not None else os.environ.get("OUROBOROS_HARBOR_CPUSET_CPUS", "")
    pool = DisjointCPUSetPool(resolved_state, available_host_cpus(resolved_spec))

    if getattr(harbor_docker, "_ouroboros_cpuset_patched", False):
        return pool

    def _trial_key_from_compose_path(path: Path) -> str:
        # Harbor writes resource compose files under <trial_dir>/environment/ or <session_dir>/
        resolved = Path(path).resolve()
        return str(resolved.parent)

    if hasattr(harbor_docker, "write_resources_compose_file"):
        orig_write = harbor_docker.write_resources_compose_file

        def _patched_module_write(path: Path, *args: Any, **kwargs: Any) -> Any:
            cpus_val = kwargs.get("cpus", args[0] if args else 1)
            needed = max(1, int(round(float(cpus_val or 1))))
            out = orig_write(path, *args, **kwargs)
            target = Path(out) if isinstance(out, (str, Path)) else Path(path)
            chosen = pool.acquire(_trial_key_from_compose_path(target), needed)
            target.write_text(inject_cpuset_into_compose_yaml(target.read_text(encoding="utf-8"), chosen), encoding="utf-8")
            return out

        harbor_docker.write_resources_compose_file = _patched_module_write
    elif hasattr(harbor_docker.DockerEnvironment, "_write_resources_compose_file"):
        orig_method = harbor_docker.DockerEnvironment._write_resources_compose_file

        def _patched_method(self: Any, *args: Any, **kwargs: Any) -> Any:
            out = orig_method(self, *args, **kwargs)
            cpus_val = getattr(getattr(self, "task_env_config", None), "cpus", None) or 1
            needed = max(1, int(round(float(cpus_val))))
            target = Path(out) if isinstance(out, (str, Path)) else None
            if target is not None and target.is_file():
                chosen = pool.acquire(str(getattr(self, "trial_dir", target.parent)), needed)
                target.write_text(inject_cpuset_into_compose_yaml(target.read_text(encoding="utf-8"), chosen), encoding="utf-8")
            return out

        harbor_docker.DockerEnvironment._write_resources_compose_file = _patched_method

    orig_stop = harbor_docker.DockerEnvironment.stop

    async def _patched_stop(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return await orig_stop(self, *args, **kwargs)
        finally:
            for candidate in (getattr(self, "_env_session_dir", None), getattr(self, "environment_dir", None),
                              getattr(self, "trial_dir", None)):
                if candidate:
                    pool.release(str(Path(candidate).resolve()))

    harbor_docker.DockerEnvironment.stop = _patched_stop
    harbor_docker._ouroboros_cpuset_patched = True
    return pool


def main(argv: list[str] | None = None) -> None:
    if os.name == "posix" and os.environ.get("OUROBOROS_HARBOR_CPUSET", "1") not in ("0", "false", "off"):
        install_harbor_cpuset_patch()
    from harbor.cli.main import app

    sys.argv = ["harbor", *(sys.argv[1:] if argv is None else argv)]
    app()


if __name__ == "__main__":
    main()
