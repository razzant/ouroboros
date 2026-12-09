#!/usr/bin/env python3
"""Rebuild ``ouroboros/mermaid_env/jsdom-env.tar.gz`` from its lockfile (maintainer tool, never run by the product).

The Mermaid check (``ouroboros/mermaid_check.py``) runs the vendored ``web/mermaid.min.js`` in a jsdom window under
the pin's Node. jsdom and its 27 dependencies travel as Git bytes, so a clean checkout, a wheel, Docker, the app and an
ordinary Update all carry them without npm. This script is how those bytes are made and re-made:

1. read ``ouroboros/mermaid_env/package-lock.json`` (flat: every package at ``node_modules/<name>``, no install script);
2. take each package's registry tarball from ``--tarballs DIR`` (``<name>-<version>.tgz``, a scope's ``@`` and ``/``
   written ``-``) or download it from its ``resolved`` address, and refuse it unless its sha512 equals the lockfile's
   ``integrity``;
3. place every regular file of the tarball's single top folder at ``node_modules/<name>/...`` (a link, device or unsafe
   path refuses the package; npm's ``.bin`` shims are not part of the tree);
4. write one deterministic gzip tar (sorted names, mtime 0, owner 0, mode 0644 or 0755, gzip mtime 0, level 9) and
   ``env.json``: the archive's SHA-256 and size, the tree's SHA-256 (``mode sha256 path`` lines, sorted), counts and the
   package list.

``--check`` rebuilds in memory and compares with the committed ``env.json``: the tree digest must match; the archive
digest matches too wherever the local zlib writes the same stream. Updating jsdom: change ``package.json``, refresh the
lock with ``npm install --package-lock-only --ignore-scripts`` in that folder, run this script, review the diff.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import pathlib
import posixpath
import sys
import tarfile
import urllib.request

REPO = pathlib.Path(__file__).resolve().parents[1]
ENV_DIR = REPO / "ouroboros" / "mermaid_env"
ARCHIVE_NAME = "jsdom-env.tar.gz"
MTIME = 0


def _safe(rel: str) -> bool:
    parts = rel.split("/")
    return bool(rel) and not rel.startswith("/") and all(part not in ("", ".", "..") for part in parts) and "\\" not in rel


def _tarball_name(name: str, version: str) -> str:
    return f"{name.lstrip('@').replace('/', '-')}-{version}.tgz"


def _fetch(name: str, entry: dict, tarballs: pathlib.Path | None) -> bytes:
    if tarballs is not None:
        data = (tarballs / _tarball_name(name, entry["version"])).read_bytes()
    else:
        request = urllib.request.Request(entry["resolved"], headers={"User-Agent": "ouroboros-build-mermaid-env/1"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
    algorithm, _, expected = str(entry.get("integrity") or "").partition("-")
    if algorithm != "sha512" or base64.b64encode(hashlib.sha512(data).digest()).decode() != expected:
        raise SystemExit(f"{name}@{entry['version']}: tarball does not match the lockfile's sha512 integrity")
    return data


def _package_files(name: str, data: bytes) -> dict[str, tuple[bytes, int]]:
    files: dict[str, tuple[bytes, int]] = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as bundle:
        members = bundle.getmembers()
        tops = {member.name.split("/", 1)[0] for member in members}
        if len(tops) != 1:
            raise SystemExit(f"{name}: tarball has {len(tops)} top folders, expected one")
        for member in members:
            if member.isdir():
                continue
            if not member.isreg():
                raise SystemExit(f"{name}: tarball member {member.name!r} is a link or special file")
            rel = member.name.split("/", 1)[1] if "/" in member.name else ""
            path = posixpath.join("node_modules", name, rel)
            if not _safe(rel) or not _safe(path) or path in files:
                raise SystemExit(f"{name}: unsafe or duplicate member {member.name!r}")
            source = bundle.extractfile(member)
            files[path] = (source.read() if source else b"", 0o755 if member.mode & 0o111 else 0o644)
    return files


def tree_sha256(files: dict[str, tuple[bytes, int]]) -> str:
    lines = "".join(f"{mode:o} {hashlib.sha256(body).hexdigest()} {path}\n"
                    for path, (body, mode) in sorted(files.items()))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def build(tarballs: pathlib.Path | None) -> tuple[bytes, dict]:
    lock_bytes = (ENV_DIR / "package-lock.json").read_bytes()
    lock = json.loads(lock_bytes)
    packages = {key[len("node_modules/"):]: entry for key, entry in (lock.get("packages") or {}).items() if key}
    files: dict[str, tuple[bytes, int]] = {}
    for name, entry in sorted(packages.items()):
        if "/node_modules/" in name or entry.get("hasInstallScript") or entry.get("link"):
            raise SystemExit(f"{name}: nested, linked or install-script package; the tree must stay flat and inert")
        files.update(_package_files(name, _fetch(name, entry, tarballs)))
    raw = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=MTIME) as zipped:
        with tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as bundle:
            for path, (body, mode) in sorted(files.items()):
                info = tarfile.TarInfo(path)
                info.size, info.mode, info.mtime, info.uid, info.gid, info.uname, info.gname = (
                    len(body), mode, MTIME, 0, 0, "", "")
                bundle.addfile(info, io.BytesIO(body))
    archive = raw.getvalue()
    manifest = {
        "schema": 1,
        "archive": ARCHIVE_NAME,
        "sha256": hashlib.sha256(archive).hexdigest(),
        "bytes": len(archive),
        "tree_sha256": tree_sha256(files),
        "files": len(files),
        "unpacked_bytes": sum(len(body) for body, _ in files.values()),
        "lockfile_sha256": hashlib.sha256(lock_bytes).hexdigest(),
        "packages": {name: {"version": entry["version"], "license": entry.get("license") or ""}
                     for name, entry in sorted(packages.items())},
    }
    return archive, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--tarballs", type=pathlib.Path, help="folder of the registry tarballs (else download)")
    parser.add_argument("--check", action="store_true", help="compare with the committed env.json, write nothing")
    args = parser.parse_args(argv)
    archive, manifest = build(args.tarballs)
    if args.check:
        committed = json.loads((ENV_DIR / "env.json").read_text(encoding="utf-8"))
        same_tree = committed.get("tree_sha256") == manifest["tree_sha256"]
        same_bytes = committed.get("sha256") == manifest["sha256"]
        print(json.dumps({"tree_matches": same_tree, "archive_matches": same_bytes}))
        return 0 if same_tree else 1
    (ENV_DIR / ARCHIVE_NAME).write_bytes(archive)
    (ENV_DIR / "env.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("sha256", "bytes", "tree_sha256", "files", "unpacked_bytes")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
