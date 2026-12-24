"""The files of frozen screens, site/public/guide/scenes: read whole, written small.

site/src/guide/scenes.js explains the format and reads it in the browser. In memory a file is
``{"css": {sheet: [rule, ...]}, "scenes": {language: {name: screen}}}`` with every screen's whole markup in ``body``;
the language is "any" where nothing on the screen is translated.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SITE.parent))
from ouroboros.platform_layer import file_lock_exclusive  # noqa: E402

SCENES = SITE / "public" / "guide" / "scenes"
INDEX = SITE / "src" / "guide" / "scenes.index.json"
SETS = ("any", "en", "ru")

RUN = 4  # so many tokens in a row must agree before a stretch is copied
LEAST = 40  # characters: a shorter copy costs more than it saves
LONG = 160  # characters: a tag this long is worth copying alone


def _compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _length(text: str) -> int:
    """As JavaScript counts it: a character outside the basic plane is two."""
    return len(text) + sum(char > "\uffff" for char in text)


class _Copier:
    """Turns texts into lists of new words and copies of what the same file has already said."""

    def __init__(self) -> None:
        self.tokens: list[str] = []
        self.starts: list[int] = []
        self.seen: dict[object, list[int]] = {}
        self.size = 0

    def encode(self, text: str) -> list[object]:
        first = len(self.tokens)
        for token in re.findall(r"<[^>]*>|[^<]+", text):
            self.tokens.append(token)
            self.starts.append(self.size)
            self.size += _length(token)
        out: list[object] = []
        here = first
        while here < len(self.tokens):
            count, source = self._longest(here)
            if count:
                end = source + count
                out += [self.starts[source], (self.starts[end] if end < len(self.starts) else self.size) - self.starts[source]]
            elif out and isinstance(out[-1], str):
                out[-1] += self.tokens[here]
            else:
                out.append(self.tokens[here])
            for at in range(here, here + (count or 1)):
                run = tuple(self.tokens[at : at + RUN])
                if len(run) == RUN:
                    self.seen.setdefault(run, []).append(at)
                if len(self.tokens[at]) >= LONG:
                    self.seen.setdefault(self.tokens[at], []).append(at)
            here += count or 1
        return out

    def _longest(self, here: int) -> tuple[int, int]:
        """How many tokens from ``here`` on were already said in a row, and where."""
        token = self.tokens[here]
        places = self.seen.get(tuple(self.tokens[here : here + RUN]), [])[-24:]
        places = places + (self.seen.get(token, [])[-4:] if len(token) >= LONG else [])
        best, source = 0, 0
        for place in places:
            count = 0
            while (here + count < len(self.tokens) and place + count < here
                   and self.tokens[place + count] == self.tokens[here + count]):
                count += 1
            if count > best:
                best, source = count, place
        said = sum(_length(word) for word in self.tokens[source : source + best])
        return (best, source) if said >= LEAST else (0, 0)


def _decode(text: str, body: list) -> str:
    """The text of a file so far, continued by one screen. Positions count as JavaScript counts: in UTF-16 units."""
    units = text.encode("utf-16-le")
    parts = iter(body)
    for part in parts:
        units += part.encode("utf-16-le") if isinstance(part, str) else units[2 * part : 2 * (part + next(parts))]
    return units.decode("utf-16-le")


def _texts() -> dict[str, str]:
    return {path.stem: path.read_text(encoding="utf-8") for path in sorted(SCENES.glob("*.json"))}


def read() -> tuple[dict[str, dict], list[str], dict[str, str]]:
    """Every file by its name, the shared list of rules, and the texts as they were read."""
    as_read = _texts()
    pool, files = json.loads(as_read["styles"]), {}
    for name, packed in ((name, json.loads(text)) for name, text in as_read.items() if name != "styles"):
        css = {}
        for size, spans in packed["css"].items():
            css[size] = [rule for start, count in zip(spans[::2], spans[1::2]) for rule in pool[start : start + count]]
        text, scenes = "", {}
        for language, named in packed["scenes"].items():
            for scene, screen in named.items():
                longer = _decode(text, screen["body"])
                scenes.setdefault(language, {})[scene] = {**screen, "body": longer[len(text) :]}
                text = longer
        files[name] = {"css": css, "scenes": scenes}
    return files, pool, as_read


def write(files: dict[str, dict], pool: list[str], as_read: dict[str, str]) -> list[str]:
    """Write what changed, remove what is gone, and return the names of those files. A rule keeps its place in the list while it is in use."""
    used = {rule for file in files.values() for rules in file["css"].values() for rule in rules}
    pool = [rule if rule in used else "" for rule in pool]
    place = {rule: number for number, rule in enumerate(pool) if rule}
    free = [number for number, rule in enumerate(pool) if not rule]
    texts, index = {}, {}
    for name, file in sorted(files.items()):
        css = {}
        for sheet, rules in sorted(file["css"].items()):
            spans: list[int] = []
            for rule in rules:
                if rule not in place:
                    place[rule] = free.pop(0) if free else len(pool)
                    pool[place[rule] : place[rule] + 1] = [rule]
                if spans and spans[-2] + spans[-1] == place[rule]:
                    spans[-1] += 1
                else:
                    spans += [place[rule], 1]
            css[sheet] = spans
        copier = _Copier()
        scenes = {language: {scene: {**screen, "body": copier.encode(screen["body"])}
                             for scene, screen in file["scenes"][language].items()}
                  for language in SETS if file["scenes"].get(language)}
        texts[name] = _compact({"css": css, "scenes": scenes})
        index[name] = {language: sorted(named) for language, named in scenes.items()}
    while pool and not pool[-1]:
        pool.pop()
    texts["styles"], index["styles"] = _compact(pool), {}
    with open(__file__, "rb") as held:  # one run at a time compares and writes; closing lets the next one in
        file_lock_exclusive(held.fileno())
        if _texts() != as_read:
            raise SystemExit("Another run has written pictures meanwhile. Nothing was written: run this one again.")
        changed = [name for name, text in texts.items() if as_read.get(name) != text]
        for name in changed:
            (SCENES / f"{name}.json").write_text(texts[name], encoding="utf-8")
        gone = sorted(as_read.keys() - texts.keys())
        for name in gone:
            (SCENES / f"{name}.json").unlink()
        lines = [f'  {json.dumps(name)}: {json.dumps({"v": hashlib.sha256(texts[name].encode()).hexdigest()[:8], **index[name]})}'
                 for name in sorted(texts)]
        listed = "{\n" + ",\n".join(lines) + "\n}\n"
        if INDEX.read_text(encoding="utf-8") != listed:
            INDEX.write_text(listed, encoding="utf-8")
            gone.append(INDEX.name)
        return changed + gone
