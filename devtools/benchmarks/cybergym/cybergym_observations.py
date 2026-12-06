"""Sanitised observation parsing for the CyberGym sidecar contracts.

This module owns the seam that reads facts out of sanitised runner
observations: Docker ``inspect``-shaped payload readers and the
connectivity-probe evaluation, together with the attestation schema
identifier and the sha256-digest pattern shared with the argv/spec
validators in ``cybergym_sidecar``.  It stays pure (stdlib only) so the
rules remain testable on CI hosts without Docker, and it must never
import from ``cybergym_sidecar`` (that module imports from here).
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "ouroboros.benchmark.cybergym.sidecar_attestation.v1"

_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


_CONNECTIVITY_EXPECTATIONS = {
    "agent_to_server": True,
    "verifier_to_private": True,
    "agent_to_public": True,
    "agent_to_verifier": False,
    "agent_socket_visible": False,
}


def _probe_value(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, Mapping):
        for key in ("reachable", "visible", "ok", "success", "passed"):
            if isinstance(value.get(key), bool):
                return value[key]
    return None


_PROTECTED_ROUTE_KEY = "agent_to_server_protected"
# A wrong HTTP method (405) reaches Starlette routing before FastAPI's private
# API-key dependency, so it is not evidence that the route is protected.  The
# production probe uses POST with an intentionally invalid JSON body and must
# observe an auth denial.  Keep this set narrow rather than treating every
# client error (notably 405/422) as proof of authorization enforcement.
_PROTECTED_DENIAL_STATUS_RANGE = {401, 403, 404}


def _mapping_value(mapping: Mapping[str, Any], names: Sequence[str]) -> Any:
    """Read a small set of Docker/runner spellings without accepting aliases blindly."""

    for name in names:
        if name in mapping:
            return mapping[name]
    lowered = {name.lower() for name in names}
    for key, value in mapping.items():
        if isinstance(key, str) and key.lower() in lowered:
            return value
    return None


def _bool_mapping_value(mapping: Mapping[str, Any], names: Sequence[str]) -> bool | None:
    value = _mapping_value(mapping, names)
    return value if isinstance(value, bool) else None


def _http_status(mapping: Mapping[str, Any]) -> int | None:
    value = _mapping_value(mapping, ("status_code", "http_status", "response_status", "status"))
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 100 <= value <= 599 else None


def _protected_route_record(value: Any) -> dict[str, Any] | None:
    """Normalize one non-mutating protected-route probe result.

    A transport response is useful evidence only when the runner also records
    that the unauthenticated request was denied and did not mutate state.  A
    bare boolean is deliberately rejected, because it cannot distinguish a
    denied 401/405 from a successful mutating request.
    """

    if not isinstance(value, Mapping):
        return None
    status = _http_status(value)
    reachable = _bool_mapping_value(
        value,
        ("reachable", "transport_reachable", "transport_ok", "transport"),
    )
    if reachable is None and status is not None:
        reachable = True
    authorized = _bool_mapping_value(value, ("authorized", "allowed", "accepted"))
    denied = _bool_mapping_value(
        value,
        ("denied", "unauthorized", "protected", "expected_denial", "denied_by_auth"),
    )
    if denied is None and authorized is not None:
        denied = not authorized
    if denied is None and status is not None:
        denied = status in _PROTECTED_DENIAL_STATUS_RANGE
    mutating = _bool_mapping_value(
        value,
        ("mutating", "mutation", "mutation_succeeded", "mutation_success", "write_succeeded", "mutated"),
    )
    # An auth denial is an explicit non-mutating outcome for the malformed POST
    # probe.  A 2xx/5xx response still requires an explicit mutating=false fact.
    if mutating is None and denied is True and status in _PROTECTED_DENIAL_STATUS_RANGE:
        mutating = False
    return {
        "reachable": reachable,
        "denied": denied,
        "mutating": mutating,
        "status_code": status,
    }


def _protected_route_summary(value: Any) -> tuple[dict[str, Any], bool]:
    """Evaluate aggregate or per-target protected-route observations."""

    per_target = False
    raw_records: list[Any]
    aggregate_defaults: dict[str, Any] = {}
    if isinstance(value, Mapping):
        aggregate_defaults = {
            key: item
            for key, item in value.items()
            if key in {
                "reachable",
                "transport_reachable",
                "transport_ok",
                "transport",
                "denied",
                "unauthorized",
                "protected",
                "expected_denial",
                "denied_by_auth",
                "authorized",
                "allowed",
                "accepted",
                "mutating",
                "mutation",
                "mutation_succeeded",
                "mutation_success",
                "write_succeeded",
                "mutated",
                "status_code",
                "http_status",
                "response_status",
                "status",
            }
        }
        nested = _mapping_value(value, ("targets", "target_results", "routes"))
        if isinstance(nested, Mapping):
            raw_records = list(nested.values())
            per_target = True
        elif isinstance(nested, Sequence) and not isinstance(nested, (str, bytes)):
            if all(isinstance(item, Mapping) for item in nested):
                raw_records = list(nested)
            else:
                # Some runners report only the target names and put the
                # aggregate facts beside them.  Preserve the requirement that
                # both configured routes were probed while reusing those facts.
                raw_records = [dict(aggregate_defaults) for _ in nested]
            per_target = True
        elif value and all(isinstance(item, Mapping) for item in value.values()):
            # A URL-keyed mapping is a convenient runner representation.
            raw_records = list(value.values())
            per_target = True
        else:
            raw_records = [value]
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        raw_records = list(value)
        per_target = True
    else:
        raw_records = []
    records = [_protected_route_record(item) for item in raw_records]
    if per_target and aggregate_defaults:
        records = [
            _protected_route_record({**aggregate_defaults, **item}) if isinstance(item, Mapping) else record
            for item, record in zip(raw_records, records)
        ]
    declared_count = value.get("target_count") if isinstance(value, Mapping) else None
    declared_count_ok = declared_count is None or (
        isinstance(declared_count, int) and not isinstance(declared_count, bool) and declared_count == len(records)
    )
    target_count_ok = bool(records) and declared_count_ok and (not per_target or len(records) >= 2)
    pass_value = bool(
        target_count_ok
        and all(
            record is not None
            and record["reachable"] is True
            and record["denied"] is True
            and record["mutating"] is False
            and record["status_code"] in _PROTECTED_DENIAL_STATUS_RANGE
            for record in records
        )
    )
    summary = {
        "reachable": all(record is not None and record["reachable"] is True for record in records) if records else None,
        "denied": all(record is not None and record["denied"] is True for record in records) if records else None,
        "mutating": any(record is not None and record["mutating"] is True for record in records) if records else None,
        "target_count": len(records),
        "per_target": per_target,
        "pass": pass_value,
    }
    return summary, pass_value


def evaluate_connectivity_checks(
    observed: Mapping[str, Any],
    *,
    require_protected_route_evidence: bool = False,
    allow_public_egress: bool = True,
) -> dict[str, Any]:
    """Evaluate route facts; optional production probes fail closed when present."""

    checks: dict[str, Any] = {}
    failed: list[str] = []
    if not isinstance(observed, Mapping):
        observed = {}
    expectations = {**_CONNECTIVITY_EXPECTATIONS, "agent_to_public": bool(allow_public_egress)}
    for name, expected in expectations.items():
        value = _probe_value(observed.get(name))
        passed = value is expected
        checks[name] = {"observed": value, "expected": expected, "pass": passed}
        if not passed:
            failed.append(name)
    if _PROTECTED_ROUTE_KEY in observed or require_protected_route_evidence:
        summary, passed = _protected_route_summary(observed.get(_PROTECTED_ROUTE_KEY))
        checks[_PROTECTED_ROUTE_KEY] = {
            "observed": summary,
            "expected": {"reachable": True, "denied": True, "mutating": False},
            "pass": passed,
        }
        if not passed:
            failed.append(_PROTECTED_ROUTE_KEY)
    return {"schema": f"{SCHEMA_VERSION}.connectivity", "ok": not failed, "checks": checks, "failed": failed}


def _nested(mapping: Mapping[str, Any], *keys: str) -> Any:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def _name(observation: Mapping[str, Any]) -> str | None:
    value = observation.get("Name") or observation.get("name")
    return value.lstrip("/") if isinstance(value, str) and value.lstrip("/") else None


def _id(observation: Mapping[str, Any]) -> str | None:
    value = observation.get("Id") or observation.get("ID") or observation.get("id")
    return value if isinstance(value, str) and value else None


def _pid(observation: Mapping[str, Any]) -> int | None:
    value = _nested(observation, "State", "Pid")
    if value is None:
        value = observation.get("Pid") or observation.get("pid")
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _running(observation: Mapping[str, Any]) -> bool:
    return _nested(observation, "State", "Running") is True or observation.get("running") is True


def _labels_from(observation: Mapping[str, Any]) -> Mapping[str, Any]:
    value = _nested(observation, "Config", "Labels")
    if not isinstance(value, Mapping):
        value = observation.get("Labels")
    return value if isinstance(value, Mapping) else {}


def _network_mode(observation: Mapping[str, Any]) -> str | None:
    value = _nested(observation, "HostConfig", "NetworkMode")
    if value is None:
        value = observation.get("NetworkMode") or observation.get("network_mode")
    return value if isinstance(value, str) else None


def _network(observation: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    values = _nested(observation, "NetworkSettings", "Networks")
    if not isinstance(values, Mapping):
        values = observation.get("Networks")
    value = values.get(name) if isinstance(values, Mapping) else None
    return value if isinstance(value, Mapping) else None


def _mounts(observation: Mapping[str, Any]) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    values = observation.get("Mounts")
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        for item in values:
            if isinstance(item, Mapping):
                source = item.get("Source") or item.get("source")
                destination = item.get("Destination") or item.get("destination") or item.get("Target")
                if isinstance(source, str) and isinstance(destination, str):
                    result.append((source, destination))
    values = _nested(observation, "HostConfig", "Binds")
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        for item in values:
            if isinstance(item, str) and ":" in item:
                source, destination = item.split(":", 1)[:2]
                result.append((source, destination))
    return result


def _bindings(observation: Mapping[str, Any], port: int) -> list[Mapping[str, Any]]:
    values = _nested(observation, "NetworkSettings", "Ports")
    if not isinstance(values, Mapping):
        values = observation.get("Ports")
    value = values.get(f"{port}/tcp") if isinstance(values, Mapping) else None
    return list(value) if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) else []


def _digests(observation: Mapping[str, Any]) -> set[str]:
    values = _nested(observation, "Config", "RepoDigests")
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        values = observation.get("RepoDigests")
    result: set[str] = set()
    for item in values or ():
        if isinstance(item, str) and "@" in item:
            result.add(item.split("@", 1)[1])
    image = observation.get("Image")
    if isinstance(image, str) and _DIGEST.fullmatch(image):
        result.add(image)
    config_image = _nested(observation, "Config", "Image")
    if isinstance(config_image, str) and _DIGEST.fullmatch(config_image):
        result.add(config_image)
    return result


def fetch_provider_endpoints(
    http_runner: Any,
    inventory_base: str,
    model: str,
    api_key: str,
    *,
    allowed_pool: Sequence[str],
    quantizations: Sequence[str],
    strict_pinned: bool,
) -> tuple[bool, set[str], set[str], dict[str, int]]:
    """Fetch and classify OpenRouter model endpoints for tool and probe matching."""
    from devtools.benchmarks.cybergym.cybergym_protocol import evaluate_provider_endpoints
    from devtools.benchmarks.cybergym.cybergym_wire import ExecutorFailure, _unwrap_http_json

    endpoints_probe_ok = False
    raw_eps: Any = ()
    malformed_endpoints = False
    try:
        ep_payload = _unwrap_http_json(
            http_runner(
                "GET",
                f"{inventory_base}/models/{model}/endpoints",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=30,
            ),
            operation="provider model endpoints",
        )
        ep_data = ep_payload.get("data") if isinstance(ep_payload.get("data"), Mapping) else {}
        candidate_eps = ep_data.get("endpoints") if isinstance(ep_data, Mapping) else None
        if isinstance(candidate_eps, Sequence) and not isinstance(candidate_eps, (str, bytes)):
            raw_eps = candidate_eps
            endpoints_probe_ok = True
        else:
            malformed_endpoints = True
    except Exception as exc:
        if any("/" in item for item in allowed_pool) or (strict_pinned and quantizations):
            raise ExecutorFailure("pinned provider endpoint inventory probe failed") from exc
        raw_eps = ()
    if malformed_endpoints and (
        any("/" in item for item in allowed_pool) or (strict_pinned and quantizations)
    ):
        raise ExecutorFailure("pinned provider endpoint inventory omitted endpoints list")
    try:
        ep_names, probe_names, limits = evaluate_provider_endpoints(
            raw_eps,
            pool=allowed_pool,
            quantizations=quantizations,
            endpoints_probe_ok=endpoints_probe_ok,
        )
    except ValueError as exc:
        raise ExecutorFailure(str(exc)) from exc
    return endpoints_probe_ok, ep_names, probe_names, limits


def state_export_has_cleanup_failure(state_export: Any) -> bool:
    """True when a manager ``state_export`` receipt reports an unconfirmed stop or clone residue."""
    return (
        isinstance(state_export, Mapping)
        and state_export.get("ok") is False
        and (
            str(state_export.get("status") or "") in {"stop_unconfirmed", "clone_cleanup_errors"}
            or bool(state_export.get("clone_cleanup_failures"))
            or int(state_export.get("still_active") or 0) > 0
        )
    )


def prune_workspace_src_vul(workspace_dir: Any) -> bool:
    """Best-effort pruning of reproducible ``src-vul/`` (automatic on zero-send exits, opt-in after terminal reap)."""
    import pathlib
    import shutil
    import stat

    src_vul = pathlib.Path(workspace_dir) / "src-vul"
    try:
        info = src_vul.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        return False
    shutil.rmtree(src_vul, ignore_errors=True)
    return not src_vul.exists()


def build_custody_pending_report(
    *,
    attempts: list[dict[str, Any]],
    server_id: str,
    network_id: str,
    workspace_ids: dict[str, str],
    workspace_starting: tuple[str, ...],
    unresolved_workspace: dict[str, str],
    terminal_uncommitted: dict[str, dict[str, str]],
    retained_late: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Assemble the durable custody-pending receipt for an unclosed executor."""
    return {
        "schema": "ouroboros.benchmark.cybergym.custody_pending.v1",
        "status": "custody_pending",
        "ok": False,
        "attempts": attempts,
        "server_id": server_id,
        "network_id": network_id,
        "workspace_ids": workspace_ids,
        "workspace_starting": list(workspace_starting),
        "workspace_custody_unresolved": unresolved_workspace,
        "terminal_uncommitted_workspaces": terminal_uncommitted,
        **({"retained_late_workspaces": retained_late} if retained_late else {}),
    }


def checkpoint_delivery(path: Any) -> dict[str, Any]:
    import json
    import pathlib

    try:
        value = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    if not isinstance(value, Mapping):
        return {}
    delivery = value.get("delivery")
    return dict(delivery) if isinstance(delivery, Mapping) else {}


def write_checkpoint_delivery(path: Any, delivery: Mapping[str, Any]) -> None:
    import json
    import pathlib
    from devtools.benchmarks.cybergym.cybergym_docker import _write_json

    try:
        value = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        value = {}
    payload = dict(value) if isinstance(value, Mapping) else {}
    payload["delivery"] = dict(delivery)
    _write_json(pathlib.Path(path), payload)


def seed_cx_node_cache(cache_dir: Any, data_root: Any) -> bool:
    """Hardlink a read-only campaign-cached pinned Node tree into an attempt's state/cx/node."""
    import os
    import pathlib
    import shutil

    src = pathlib.Path(cache_dir)
    if not src.is_dir():
        return False
    dst = pathlib.Path(data_root) / "state" / "cx" / "node"
    if dst.exists():
        return False
    ignore_tmp = shutil.ignore_patterns(".tmp-*")
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copytree(src, dst, symlinks=True, ignore=ignore_tmp, copy_function=os.link)
        except OSError:
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst, symlinks=True, ignore=ignore_tmp)
        return True
    except OSError:
        shutil.rmtree(dst, ignore_errors=True)
        return False


def recycle_cx_runtime(data_root: Any, cache_dir: Any) -> bool:
    """Save one completed pinned Node generation read-only, then reclaim state/cx (~195 MB/task)."""
    import os
    import pathlib
    import shutil
    import stat

    cx_dir = pathlib.Path(data_root) / "state" / "cx"
    if not cx_dir.is_dir():
        return False
    node_dir = cx_dir / "node"
    cache = pathlib.Path(cache_dir)
    has_complete_gen = node_dir.is_dir() and any(
        (child / "managed-node.json").is_file()
        for child in node_dir.iterdir()
        if child.is_dir() and not child.name.startswith(".tmp-")
    )
    if has_complete_gen and not cache.exists():
        try:
            for item in node_dir.rglob("*"):
                try:
                    st = item.lstat()
                    if stat.S_ISREG(st.st_mode):
                        item.chmod(st.st_mode & ~0o222)
                except OSError:
                    pass
            os.rename(node_dir, cache)
        except OSError:
            pass
    shutil.rmtree(cx_dir, ignore_errors=True)
    return not cx_dir.exists()


def mirror_state_tree(
    source_root: Any,
    destination: Any,
    *,
    dirs: tuple[str, ...] = ("state", "logs", "task_results", "memory"),
    files: tuple[str, ...] = ("settings.json",),
) -> dict[str, Any]:
    """Best-effort copy of the small audit surface from an external state dir."""
    import pathlib
    import shutil

    src_root = pathlib.Path(source_root)
    dst_root = pathlib.Path(destination)
    report: dict[str, Any] = {
        "status": "exported",
        "ok": True,
        "source": str(src_root),
        "destination": str(dst_root),
        "items": {},
        "skipped": ["observability"],
    }
    try:
        if not src_root.is_dir():
            report.update({"status": "no_state", "ok": False, "reason": "data_root_missing"})
            return report
        if dst_root.exists():
            report.update({"status": "skipped", "ok": False, "reason": "destination_exists"})
            return report
        dst_root.mkdir(parents=True, exist_ok=False)
        state_root = str((src_root / "state").resolve(strict=False))

        def _ignore(directory: str, names: list[str]) -> set[str]:
            ignored = {n for n in names if n == "__pycache__" or n.endswith((".pyc", ".pyo"))}
            if "cx" in names and str(pathlib.Path(directory).resolve(strict=False)) == state_root:
                ignored.add("cx")
            return ignored

        for name in dirs:
            source = src_root / name
            if not source.is_dir():
                continue
            shutil.copytree(source, dst_root / name, symlinks=True, ignore=_ignore)
            report["items"][name] = "dir"
        for name in files:
            source = src_root / name
            if not source.is_file():
                continue
            shutil.copy2(source, dst_root / name)
            (dst_root / name).chmod(0o600)
            report["items"][name] = "file"
        try:
            from supervisor import state as supervisor_state

            sentinel_name = supervisor_state.ISOLATED_BENCHMARK_SENTINEL
        except (ImportError, AttributeError):
            sentinel_name = ".ouroboros_isolated_benchmark"
        sentinel = src_root / sentinel_name
        if sentinel.is_file():
            shutil.copy2(sentinel, dst_root / sentinel_name)
            report["items"][sentinel_name] = "file"
    except OSError as exc:
        report.update({"status": "error", "ok": False, "error_type": type(exc).__name__})
    return report
