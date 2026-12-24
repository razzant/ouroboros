"""The recipes of the guide's screens, site/guide/screens. take.py follows them, tests/test_public_site_guide.py checks them.

site/guide/README.md explains what a recipe says.
"""
from __future__ import annotations

import json
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "guide" / "screens"
DEVICES = ("desk", "phone")
BY_HAND = "extra"  # the one part of the pictures without recipes: a live call and the Memory Atlas skill
SHARED = ("rooms", "talk", "state", "answers", "kept")  # merged key by key; of anything else the last word counts
KEYS = {*SHARED, "do", "like", "devices", "theme", "size", "focus", "open", "ready"}


def read(folder: Path = FOLDER) -> dict[str, dict[str, dict]]:
    """{part: {screen: its whole recipe}}: what the world, the part, the screen it is like and the screen itself say, in this order."""
    parts = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.json"))}
    world, found = parts.pop("world"), {}
    for part, shared in parts.items():
        screens = shared.pop("screens")
        found[part] = {}
        for name, screen in screens.items():
            base = screens.get(screen["like"]) if "like" in screen else {}
            if base is None or "like" in base:
                raise ValueError(f"{part}/{name} is like {screen['like']}: there is no such screen, or it is itself like another")
            whole: dict = {"devices": DEVICES, "do": []}
            for layer in (world, shared, base, screen):
                for key, value in layer.items():
                    whole[key] = {**whole.get(key, {}), **value} if key in SHARED else value
            if whole.keys() - KEYS:
                raise ValueError(f"{part}/{name} has a key the tool does not know: {', '.join(sorted(whole.keys() - KEYS))}")
            if not whole["devices"] or set(whole["devices"]) - set(DEVICES):
                raise ValueError(f"{part}/{name}: devices are a list of {' and '.join(DEVICES)}, not {whole['devices']!r}")
            found[part][name] = whole
    return found


def said(value: object, lang: str, names: dict[str, str]) -> object:
    """A recipe in one language: {"ru": ..., "en": ...} becomes its side, {version} and {next} what they stand for."""
    if isinstance(value, dict) and value.keys() & {"ru", "en"}:
        if value.keys() != {"ru", "en"}:
            raise ValueError(f"not in both languages: {json.dumps(value, ensure_ascii=False)[:120]}")
        value = value[lang]
    if isinstance(value, dict):
        return {key: said(item, lang, names) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [said(item, lang, names) for item in value]
    if isinstance(value, str):
        for name, word in names.items():
            value = value.replace(f"{{{name}}}", word)
    return value
