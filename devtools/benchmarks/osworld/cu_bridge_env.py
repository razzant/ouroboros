"""OSWorld 1.0 checkout facts, the live-desktop-server guard and the ``DesktopEnv`` lifecycle of the bridge."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any


def osworld_checkout_info(osworld_root: Path) -> dict[str, Any]:
    """Describe an OSWorld checkout: variant (v1/v2), git commit, key modules.

    Variant markers verified against the upstream trees:
    ``evaluation_examples/test_v2.json`` exists only in OSWorld-V2;
    ``evaluation_examples/test_all.json`` only in classic OSWorld.
    """

    root = Path(osworld_root).expanduser().resolve(strict=False)
    info: dict[str, Any] = {
        "root": str(root),
        "exists": root.is_dir(),
        "variant": "unknown",
        "git_commit": "",
        "has_desktop_env": (root / "desktop_env" / "desktop_env.py").is_file(),
    }
    if (root / "evaluation_examples" / "test_v2.json").is_file():
        info["variant"] = "v2"
    elif (root / "evaluation_examples" / "test_all.json").is_file():
        info["variant"] = "v1"
    elif (root / "evaluation_examples").is_dir():
        info["variant"] = "examples_only"
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            info["git_commit"] = proc.stdout.strip()
    except Exception:
        pass
    return info


_DEFAULT_DESKTOP_PORT = 8765
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "0.0.0.0", "::1", "[::1]", ""})


def _is_default_desktop_server(url: str) -> bool:
    """True if ``url`` points at the LIVE desktop server's port on any loopback
    spelling. The guard keyed on the literal ``http://127.0.0.1:8765`` string, so
    ``localhost:8765`` / ``127.0.0.2:8765`` / ``[::1]:8765`` bypassed it and could
    still write into the live data root (adversarial review r1)."""
    from urllib.parse import urlparse

    try:
        parsed = urlparse(str(url or "").strip())
    except Exception:
        return False
    host = (parsed.hostname or "").strip().lower()
    port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    is_loopback = host in _LOOPBACK_HOSTS or host.startswith("127.")
    return is_loopback and port == _DEFAULT_DESKTOP_PORT


def _teardown_partial_desktop_env(env: Any) -> None:
    """Best-effort teardown of a DesktopEnv whose ``__init__`` raised.

    ``env.close()`` is the official path (it calls
    ``provider.stop_emulator(path_to_vm)``); a construction that died before
    ``provider``/``path_to_vm`` were assigned cannot use it, so fall back to the
    provider directly. Never raises: cleanup must not mask the original failure.
    """
    try:
        env.close()
        return
    except Exception:
        pass
    provider = getattr(env, "provider", None)
    if provider is None:
        return
    try:
        provider.stop_emulator(getattr(env, "path_to_vm", None))
    except Exception:
        pass


def construct_desktop_env(desktop_env_cls: Any, *, attempts: int, deadline: float,
                          retry_sleep_sec: float = 5.0, **kwargs: Any) -> Any:
    """Construct ``DesktopEnv``, retrying a failed boot and tearing down each attempt.

    THE AUTHORISED BENEFIT IS THE RETRY (owner decision Q15=A). ``DesktopEnv.__init__``
    boots the VM/container inside ``_start_emulator()``, and the launchers used to retry
    only ``env.reset`` — so one transient boot failure (a lost
    ``/tmp/docker_port_allocation.lck`` race, a slow image load) burned the whole task.
    The constructor is now retried inside the startup window instead.

    Teardown of failed attempts is BELT-AND-BRACES, not a fix for measured debris: no run
    here has been shown to accumulate leaked containers. It is done because a raise inside
    ``__init__`` discards the half-built object, so whatever ``_start_emulator()`` had
    already started would be unreachable and therefore unstoppable. Constructing through
    ``__new__`` + explicit ``__init__`` keeps that partially-initialised instance
    reachable, which is the only way to close it at all.

    ``deadline`` is an absolute ``time.time()`` bound on STARTING a new attempt (an
    in-flight attempt is never cut short), so a run cannot spend its whole startup window
    respawning VMs.
    """
    last_err = ""
    for attempt in range(1, max(1, int(attempts)) + 1):
        if attempt > 1 and time.time() >= deadline:
            last_err = f"{last_err}; startup deadline reached, no further attempts"
            break
        env = desktop_env_cls.__new__(desktop_env_cls)
        try:
            env.__init__(**kwargs)
            return env
        except Exception as exc:  # noqa: BLE001 - every failed boot must be cleaned up
            last_err = f"attempt {attempt}: {type(exc).__name__}: {exc}"
            print(f"[osworld] DesktopEnv construction failed ({last_err}); tearing down", flush=True)
            _teardown_partial_desktop_env(env)
            time.sleep(max(0.0, float(retry_sleep_sec)))
    raise RuntimeError(f"DesktopEnv construction failed: {last_err}")
