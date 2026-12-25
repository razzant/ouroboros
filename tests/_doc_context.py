"""Synthetic book and memory inputs for tests that call the real context builder."""

import pathlib


# Unique sentinel placed inside the ARCHITECTURE body so we can prove the full
# body is inlined (max) vs replaced by a structure-only nav map (low).
_ARCH_BODY_SENTINEL = "ARCH_BODY_SENTINEL_XYZ"
_DEV_BODY_SENTINEL = "DEV_BODY_SENTINEL_XYZ"
_BOOKS = {
    "docs/ARCHITECTURE.md": (
        "# Ouroboros v5.5.0 — Architecture\n\nThe map of my body.\n\n## Chapters\n\n"
        "- [Section A](architecture/01-section-a.md)\n- [Section B](architecture/02-section-b.md)\n\n"
        "## Reference Atlas\n\n- [DEVELOPMENT.md](DEVELOPMENT.md) — how a change is made.\n"
        "- [CHECKLISTS.md](CHECKLISTS.md) — the questions my reviewers answer.\n"),
    "docs/architecture/01-section-a.md": (
        "# Section A\n\nWhat section A gives me.\n\n## Mechanism\n\n" + _ARCH_BODY_SENTINEL + " alpha\n"),
    "docs/architecture/02-section-b.md": "# Section B\n\nWhat section B gives me.\n\n## Detail\n\nbeta\n",
    "docs/DEVELOPMENT.md": "# DEVELOPMENT.md — Dev Guide\n\nHow I change.\n\n## Chapters\n\n- [Review](development/01-review.md)\n",
    "docs/development/01-review.md": "# Review\n\nHow a change is reviewed.\n\n## Rules\n\n" + _DEV_BODY_SENTINEL + "\n",
}


def _make_env_and_memory(tmpdir: pathlib.Path, *, legacy: bool = False):
    from ouroboros.agent import Env
    from ouroboros.memory import Memory

    repo_dir = tmpdir / "repo"
    drive_root = tmpdir / "drive"
    repo_dir.mkdir(parents=True, exist_ok=True)
    drive_root.mkdir(parents=True, exist_ok=True)
    for subdir in ["state", "memory", "memory/knowledge", "logs"]:
        (drive_root / subdir).mkdir(parents=True, exist_ok=True)
    (repo_dir / "prompts").mkdir(parents=True, exist_ok=True)
    (repo_dir / "docs").mkdir(parents=True, exist_ok=True)
    (repo_dir / "prompts" / "SYSTEM.md").write_text("You are Ouroboros.", encoding="utf-8")
    (repo_dir / "BIBLE.md").write_text("# Principle 0: Agency", encoding="utf-8")
    if legacy:  # a single-file revision: no Map form, its source navigation stands in
        (repo_dir / "docs" / "ARCHITECTURE.md").write_text(
            "# Ouroboros v5.5.0 — Architecture\n\n## Section A\n\n"
            + _ARCH_BODY_SENTINEL
            + " alpha\n\n### Section A child\n\n#### Section A detail\n\ndetail\n\n"
            + "## Section B\n\nbeta\n",
            encoding="utf-8",
        )
        (repo_dir / "docs" / "DEVELOPMENT.md").write_text("# DEVELOPMENT.md — Dev Guide", encoding="utf-8")
    else:
        for path, text in _BOOKS.items():
            (repo_dir / path).parent.mkdir(parents=True, exist_ok=True)
            (repo_dir / path).write_text(text, encoding="utf-8", newline="\n")
    (repo_dir / "README.md").write_text('[![Version 5.5.0](https://img.shields.io/badge/version-5.5.0-green.svg)](VERSION)', encoding="utf-8")
    (repo_dir / "docs" / "CHECKLISTS.md").write_text("## Change Review Checklist\n| # | item |", encoding="utf-8")
    (drive_root / "state" / "state.json").write_text('{"spent_usd": 0}', encoding="utf-8")
    (drive_root / "memory" / "scratchpad.md").write_text("test scratchpad", encoding="utf-8")
    (drive_root / "memory" / "identity.md").write_text("I am Ouroboros.", encoding="utf-8")
    env = Env(repo_dir=repo_dir, drive_root=drive_root)
    memory = Memory(drive_root=drive_root, repo_dir=repo_dir)
    return env, memory
