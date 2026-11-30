"""Disjoint host vCPU allocator (``cpuset``) for concurrent Harbor Docker trials (Harbor 0.18–0.24+).

Prevents CPU time-slicing noise across parallel benchmark containers on multi-core Linux stands by
assigning each trial's compose services a disjoint ``cpuset`` slice under an ``flock`` state file.
Can be imported directly or invoked as a Harbor CLI wrapper:
    python -m devtools.benchmarks.terminal_bench.harbor_vcpu_cpuset <harbor args...>
"""

from __future__ import annotations

import argparse
import contextlib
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
    """Process-safe ``flock`` allocator mapping trial session keys to disjoint CPU lists."""

    def __init__(self, state_path: Path, cpus: list[int]) -> None:
        self.state_path = Path(state_path)
        self.cpus = sorted(set(cpus))
        if not self.cpus:
            raise ValueError("CPU pool cannot be empty")

    @contextlib.contextmanager
    def _file_lock(self, lock_file: Any):
        if sys.platform != "win32":
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        else:
            yield

    def _with_state(self, fn: Any) -> Any:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.state_path.with_suffix(self.state_path.suffix + ".lock")
        with lock_path.open("a+", encoding="utf-8") as lock_file, self._file_lock(lock_file):
            raw: dict[str, Any] = {}
            if self.state_path.is_file():
                try:
                    loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        raw = loaded
                except ValueError:
                    raw = {}
            allocations: dict[str, dict[str, Any]] = raw.get("allocations") if isinstance(raw.get("allocations"), dict) else {}
            live: dict[str, dict[str, Any]] = {}
            for key, entry in allocations.items():
                pid = int((entry or {}).get("pid") or 0)
                if sys.platform != "win32" and pid > 0 and pid != os.getpid():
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
        if key:
            self._with_state(lambda live: live.pop(key, None))


_CPUS_LINE_RE = re.compile(r"^([ \t]+)cpus:\s*[\"']?([0-9.]+)[\"']?\s*$", re.M)


def inject_cpuset_into_compose_yaml(compose_text: str, cpus: list[int]) -> str:
    """Inject ``cpuset`` into Harbor's JSON (0.18/0.24) or YAML compose override."""
    if not cpus:
        return compose_text
    cpuset_str = ",".join(str(c) for c in cpus)
    try:
        doc = json.loads(compose_text)
        if isinstance(doc, dict) and isinstance(doc.get("services"), dict):
            for svc in doc["services"].values():
                if isinstance(svc, dict):
                    svc["cpuset"] = cpuset_str
            return json.dumps(doc, indent=2)
    except ValueError:
        pass
    if "cpuset:" in compose_text:
        return compose_text
    return _CPUS_LINE_RE.sub(lambda m: f'{m.group(0)}\n{m.group(1)}cpuset: "{cpuset_str}"', compose_text)


def _session_key_from_compose_path(path: Path, resources_suffix: str) -> str:
    name = Path(path).name
    if resources_suffix and name.endswith("-" + resources_suffix):
        return name[: -(len(resources_suffix) + 1)]
    return str(Path(path).resolve())


def install_harbor_cpuset_patch(state_path: Path | None = None, pool_spec: str | None = None) -> DisjointCPUSetPool:
    """Patch Harbor's Docker environment compose writer (0.18.0 and 0.24.0) and cleanup/stop."""
    from harbor.environments.docker import docker as harbor_docker

    resolved_state = state_path or Path(
        os.environ.get("OUROBOROS_HARBOR_CPUSET_STATE") or "/tmp/ouroboros-harbor-cpuset.json"
    )
    resolved_spec = pool_spec if pool_spec is not None else os.environ.get("OUROBOROS_HARBOR_CPUSET_CPUS", "")
    pool = DisjointCPUSetPool(resolved_state, available_host_cpus(resolved_spec))

    if getattr(harbor_docker, "_ouroboros_cpuset_patched", False):
        return pool

    suffix = str(getattr(harbor_docker, "RESOURCES_COMPOSE_NAME", "docker-compose-resources.yaml") or "")

    if hasattr(harbor_docker, "write_resources_compose_file"):
        orig_write = harbor_docker.write_resources_compose_file

        def _patched_module_write(path: Path, *args: Any, **kwargs: Any) -> Any:
            cpus_val = kwargs.get("cpu_limit") or kwargs.get("cpu_request") or kwargs.get("cpus") or (args[0] if args else 1)
            needed = max(1, int(round(float(cpus_val or 1))))
            out = orig_write(path, *args, **kwargs)
            target = Path(out) if isinstance(out, (str, Path)) else Path(path)
            key = _session_key_from_compose_path(target, suffix)
            chosen = pool.acquire(key, needed)
            target.write_text(inject_cpuset_into_compose_yaml(target.read_text(encoding="utf-8"), chosen), encoding="utf-8")
            return out

        harbor_docker.write_resources_compose_file = _patched_module_write

    if hasattr(harbor_docker.DockerEnvironment, "_cleanup_resources_compose_file"):
        orig_cleanup = harbor_docker.DockerEnvironment._cleanup_resources_compose_file

        def _patched_cleanup(self: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                return orig_cleanup(self, *args, **kwargs)
            finally:
                sid = str(getattr(self, "session_id", "") or "")
                if sid:
                    pool.release(sid)

        harbor_docker.DockerEnvironment._cleanup_resources_compose_file = _patched_cleanup

    orig_stop = harbor_docker.DockerEnvironment.stop

    async def _patched_stop(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return await orig_stop(self, *args, **kwargs)
        finally:
            sid = str(getattr(self, "session_id", "") or "")
            if sid:
                pool.release(sid)

    harbor_docker.DockerEnvironment.stop = _patched_stop
    harbor_docker._ouroboros_cpuset_patched = True
    return pool


def main(argv: list[str] | None = None) -> int:
    args_in = sys.argv[1:] if argv is None else list(argv)
    if args_in in (["-h"], ["--help"]):
        p = argparse.ArgumentParser(description="Harbor CLI wrapper with disjoint vCPU cpuset pinning")
        p.parse_args(args_in)
        return 0
    if sys.platform != "win32" and os.environ.get("OUROBOROS_HARBOR_CPUSET", "1") not in ("0", "false", "off"):
        install_harbor_cpuset_patch()
    from harbor.cli.main import app

    sys.argv = ["harbor", *args_in]
    app()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
