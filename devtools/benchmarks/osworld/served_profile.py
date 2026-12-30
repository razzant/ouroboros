"""What the operator's bench server serves, held to the settings file it was started on.

The OSWorld 1.0 bridge submits to a server someone else started, so a local file or environment
cannot configure it. ``served_profile`` reads the server at the launcher's ``--ouroboros-url``
back through ``common.run_profile.observe_server`` (a direct request: no proxy, no redirect) and
compares every value the settings file names. Only typed public values come back: no response
body, path or key.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from devtools.benchmarks.common import run_profile


def _document(settings_path: Path) -> dict[str, Any]:
    document = json.loads(settings_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("OSWorld settings must be a JSON object")
    document.pop("_why", None)
    return document


def declared_model(settings_path: Path) -> str:
    """The measured model the settings file names; ``""`` when it names none."""
    try:
        return str(_document(settings_path).get("OUROBOROS_MODEL") or "").strip()
    except (OSError, ValueError):
        return ""


def served_profile(url: str, settings_path: Path, *, data_root: Path | None = None,
                   launcher_owned: Iterable[str] = ()) -> dict[str, Any]:
    """The observation of the server at ``url``; a non-empty ``refuse`` means "do not spend here".

    ``data_root`` is the server's own data root when the launcher knows it: the address must then
    serve that installation. ``launcher_owned`` names settings the launcher itself rewrites between
    tasks (the bridge's per-phase round cap); they are reported as served and listed under
    ``not_compared`` instead of being held to a file value the launcher is about to replace."""
    owned = sorted(set(launcher_owned))
    try:
        document = _document(settings_path)
    except (OSError, ValueError):
        return {"available": False, "refuse": ["declared_settings_unreadable"], "mismatches": [],
                "compared": [], "not_compared": owned}
    expected = {key: value for key, value in (run_profile.expected_values(document) if document else {}).items()
                if key not in owned}
    seen = run_profile.observe_server(
        url, expected=expected, chosen=[key for key in expected if key in document],
        data_root=data_root, attached=True)
    return {**seen, "compared": sorted(expected), "not_compared": owned}
