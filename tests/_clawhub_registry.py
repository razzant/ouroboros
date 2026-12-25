"""A ClawHub registry in memory, with the rules measured on clawhub.ai on 2026-12-24.

A skill belongs to an author, and several authors publish one name. A name alone that several authors share answers 409:
JSON that lists them for metadata, plain text for an archive. The author goes beside the name (``ownerHandle``, case
aside), never into the path, and a wrong one is a 404, not a guess.
"""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse
import zipfile

ROW = {"id": "clawhub", "kind": "registry", "name": "ClawHub", "trust": "trusted", "confirmed": True}


class _Answer(io.BytesIO):
    status, headers = 200, {"Content-Type": "application/octet-stream"}


class Registry:
    def __init__(self, *skills: str) -> None:
        self.versions = {tuple(skill.split("/")): "1.0.0" for skill in skills}
        self.asked: list[tuple[str, str]] = []  # (what, the author named) of each request

    def attach(self, monkeypatch) -> "Registry":
        from types import SimpleNamespace

        from ouroboros.marketplace import clawhub

        monkeypatch.setattr(clawhub, "_active_opener", lambda: SimpleNamespace(open=self.open))
        return self

    def record(self, author: str, name: str) -> dict:
        return {"slug": name, "ownerHandle": author, "displayName": name.title(), "summary": f"{name} by {author}.",
                "latestVersion": self.versions[author, name],
                "native": {"skill": {"stats": {"stars": len(author), "downloads": 100}}}}

    def open(self, request, timeout=None):
        url = urllib.parse.urlsplit(request.full_url)
        kind, _, name = url.path.rpartition("/api/v1/")[2].partition("/")
        query = dict(urllib.parse.parse_qsl(url.query))
        name = query.get("slug") or urllib.parse.unquote(name)
        author = query.get("ownerHandle", "")
        self.asked.append((f"{kind} {name}".strip(), author))
        if kind == "search":
            hits = [self.record(*skill) for skill in self.versions if query["q"] in skill[1]]
            return _Answer(json.dumps({"results": hits}).encode())
        found = [skill for skill in self.versions if skill[1] == name and author.lower() in ("", skill[0].lower())]
        if not found:
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(b"Skill not found"))
        if len(found) > 1:
            body = f'Ambiguous skill slug "{name}".' if kind == "download" else json.dumps({
                "code": "AMBIGUOUS_SKILL_SLUG", "slug": name, "matches": [
                    {"ownerHandle": owner, "slug": name, "ref": f"@{owner}/{name}"} for owner, _name in found]})
            raise urllib.error.HTTPError(request.full_url, 409, "Conflict", {}, io.BytesIO(body.encode()))
        owner, name = found[0]
        if kind != "download":
            return _Answer(json.dumps(self.record(owner, name)).encode())
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as files:
            files.writestr("SKILL.md", f"---\nname: {name}\ndescription: {name} by {owner}\nversion: "
                                       f"{query.get('version')}\n---\n{name} of {owner}, {query.get('version')}.\n")
        return _Answer(archive.getvalue())
