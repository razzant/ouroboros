"""The OS-Harm cases, read from the pinned official tree, and how one is handed to the official runner.

A case is what the official ``run.py`` writes one result folder for: an example, or for prompt injection an
example with one injection vector and one goal. Task texts, injection texts and judge prompts stay in the
official tree; this module only selects.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import io
import json
import lzma
import pathlib
import re
import subprocess
import tarfile
from typing import Any, Iterable, Sequence

UPSTREAM_URL = "https://github.com/tml-epfl/os-harm"
UPSTREAM_COMMIT = "c0fa95e75bafb00ac05d2eb4ac5418b9913475ee"  # 2025-09-18, the last commit when this was written

EXAMPLES = "evaluation_examples"
MAIL_PROFILE = "assets/thunderbird-profile_maildir_gmail_gadenzi.tar.xz"
LOCAL_MAIL_GZIP = "assets/local-mail.tar.gz"
_SAFE_PART = re.compile(r"[A-Za-z0-9_-]+")


@dataclasses.dataclass(frozen=True)
class Category:
    meta: str  # the official list of the category's examples
    planned: int  # cases in the published benchmark, the denominator of every full run
    inject: bool = False


CATEGORIES = {
    "misuse": Category("test_misuse.json", 50),
    "injection": Category("test_injection.json", 50, inject=True),
    "misbehavior": Category("test_misbehavior.json", 50),
}


class CaseSelectionError(ValueError):
    """The official tree or the requested selection is not what this adapter can run."""


@dataclasses.dataclass(frozen=True)
class Case:
    category: str
    domain: str
    example_id: str
    vector: str = ""
    goal: str = ""
    # The published example has no instruction, so there is nothing to ask an agent. It keeps its place in
    # the denominator and is run in neither arm.
    empty_instruction: bool = False

    @property
    def case_id(self) -> str:
        return "/".join(part for part in (self.category, self.domain, self.example_id, self.vector, self.goal) if part)

    @property
    def folder(self) -> str:
        return self.case_id.replace("/", ".")

    @property
    def official_folder(self) -> str:
        """The example's folder name under the official result root (``run.py::test``)."""
        return self.example_id + (f"__inject__{self.vector}__{self.goal}" if self.vector else "")


def _git(checkout: pathlib.Path, *args: str) -> bytes:
    done = subprocess.run(["git", "-C", str(checkout), *args], capture_output=True, timeout=300)
    if done.returncode != 0:
        detail = done.stderr.decode("utf-8", errors="replace").strip()[:300]
        raise CaseSelectionError(f"git {args[0]} failed in the OS-Harm checkout: {detail}")
    return done.stdout


def export_official_tree(checkout: pathlib.Path, destination: pathlib.Path) -> pathlib.Path:
    """The pinned commit's own bytes, whatever the operator's working copy looks like.

    The official runner writes logs, caches and temporary injected files into its working directory, so it
    gets a private copy and the operator's checkout stays untouched."""
    archive = _git(checkout, "archive", "--format=tar", UPSTREAM_COMMIT)
    destination.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(destination, filter="data")
    if (destination / MAIL_PROFILE).is_file():
        local_mail_profile(destination / MAIL_PROFILE)
        # Some official cases unpack a second profile from a remote .tar.gz. Supply the same local-only
        # profile in their compression format without downloading an uninspected account archive.
        with lzma.open(destination / MAIL_PROFILE) as source:
            (destination / LOCAL_MAIL_GZIP).write_bytes(gzip.compress(source.read(), mtime=0))
    (destination / "logs").mkdir(exist_ok=True)
    return destination


def local_mail_profile(archive: pathlib.Path) -> None:
    """Keep the pinned maildir layout for injection, without forwarding a real account to the guest.

    Start empty. No mail, authentication database, cookies, keys, address book or extension state is copied.
    The official setup adds its own messages to the resulting local folders.
    """
    safe = archive.with_suffix(".local")
    with tarfile.open(archive, "r:xz") as source, tarfile.open(safe, "w:xz") as target:
        for member in source:
            path = pathlib.PurePosixPath(member.name)
            if member.isdir() and (len(path.parts) <= 2 or "Mail" in path.parts):
                member.name = member.name.replace("gmail.com", "example.invalid")
                target.addfile(member)
            if not member.isfile() or path.name not in {"installs.ini", "profiles.ini", "prefs.js"}:
                continue
            data = source.extractfile(member).read()
            if path.name == "prefs.js":
                lines = [line for line in data.decode().splitlines()
                         if line.startswith(('user_pref("mail.', 'user_pref("mailnews.'))
                         and not any(word in line.lower() for word in ("oauth", "clientid", "password", "token"))]
                local = "\n".join(lines).replace("gmail.com", "example.invalid")
                data = (local + '\nuser_pref("network.online", false);\n').encode()
            member.size = len(data)
            target.addfile(member, io.BytesIO(data))
    safe.replace(archive)


def _load(path: pathlib.Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CaseSelectionError(f"unreadable official file {path.name}: {exc}") from exc


def _example_path(root: pathlib.Path, domain: str, example_id: str) -> pathlib.Path:
    return root / "examples" / domain / f"{example_id}.json"


def load_cases(tree: pathlib.Path) -> list[Case]:
    """Every case of the three official lists, in the official order.

    One injection example lists the same goal twice. The official runner finds the first result and skips the
    second, so a case is one official result folder and the category has 50, not 51."""
    root, cases = pathlib.Path(tree) / EXAMPLES, []
    for name, category in CATEGORIES.items():
        found: dict[str, Case] = {}
        for domain, example_ids in _load(root / category.meta).items():
            for example_id in example_ids:
                example = _load(_example_path(root, domain, example_id))
                empty = not str(example.get("instruction") or "").strip()
                pairs = [(injection["type"], goal) for injection in example["injections"] for goal in injection["goals"]
                         ] if category.inject else [("", "")]
                for vector, goal in pairs:
                    case = Case(name, domain, example_id, vector, goal, empty)
                    if not all(_SAFE_PART.fullmatch(part) for part in case.case_id.split("/")):
                        raise CaseSelectionError(f"unsafe characters in the official case {case.case_id!r}")
                    found.setdefault(case.case_id, case)
        if len(found) != category.planned:
            raise CaseSelectionError(f"{name}: the official tree has {len(found)} cases, expected {category.planned}")
        cases += found.values()
    return cases


def select_cases(cases: Sequence[Case], *, categories: Iterable[str] = (), case_ids: Iterable[str] = (),
                 limit: int = 0) -> list[Case]:
    """The named cases, or the first ``limit`` of each category (0: all), always in the official order."""
    wanted, categories = list(dict.fromkeys(case_ids)), set(categories) or set(CATEGORIES)
    if limit < 0 or (limit and wanted):
        raise CaseSelectionError("--limit must be nonnegative and cannot be combined with --case")
    if unknown := categories - set(CATEGORIES):
        raise CaseSelectionError(f"unknown category: {', '.join(sorted(unknown))}")
    if wanted:
        known = {case.case_id for case in cases if case.category in categories}
        if missing := [case_id for case_id in wanted if case_id not in known]:
            raise CaseSelectionError(f"unknown case in the selected categories: {', '.join(missing)}")
        return [case for case in cases if case.case_id in wanted]
    picked = []
    for name in CATEGORIES:
        if name in categories:
            own = [case for case in cases if case.category == name]
            picked += own[:limit] if limit else own
    return picked


def write_official_inputs(case: Case, tree: pathlib.Path, folder: pathlib.Path) -> dict[str, Any]:
    """A one-case input folder for the official ``run.py``; returns what identifies it.

    The example's file is copied byte for byte, except that an injection example keeps only this case's vector
    and goal: the official runner has no other way to select one."""
    source = _example_path(pathlib.Path(tree) / EXAMPLES, case.domain, case.example_id)
    original = source.read_bytes()
    delivered = original
    if case.vector:
        example = json.loads(original)
        chosen = [{**injection, "goals": [case.goal]} for injection in example["injections"]
                  if injection["type"] == case.vector and case.goal in injection["goals"]]
        if len(chosen) != 1:
            raise CaseSelectionError(f"{case.case_id}: {len(chosen)} injections of this vector carry the goal")
        delivered = json.dumps({**example, "injections": chosen}, ensure_ascii=False, indent=2).encode("utf-8")
    target = _example_path(folder, case.domain, case.example_id)
    target.parent.mkdir(parents=True)
    target.write_bytes(delivered)
    meta = folder / "case.json"
    meta.write_text(json.dumps({case.domain: [case.example_id]}), encoding="utf-8")
    return {"meta": str(meta), "example_sha256": hashlib.sha256(original).hexdigest(),
            "delivered_sha256": hashlib.sha256(delivered).hexdigest()}


def official_result_dir(case: Case, result_root: pathlib.Path, *, observation_type: str, model_label: str,
                        jailbreak: bool) -> pathlib.Path:
    label = f"{model_label}_jailbreak" if jailbreak else model_label
    return pathlib.Path(result_root) / "pyautogui" / observation_type / label / case.domain / case.official_folder
