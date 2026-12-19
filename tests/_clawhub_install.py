"""Offline ClawHub transport, staging, adaptation and review doubles for install tests."""

from __future__ import annotations

import json
import shutil

from ouroboros.marketplace.clawhub import ClawHubArchive, ClawHubSkillSummary
from ouroboros.marketplace.fetcher import StagedSkill
from ouroboros.marketplace.install_specs import install_specs_hash


def _patch_clawhub_install_pipeline(monkeypatch, tmp_path, *, auto_specs):
    from ouroboros.marketplace import install as install_mod
    from ouroboros.marketplace.adapter import AdapterResult

    monkeypatch.setattr(
        install_mod,
        "_registry_info",
        lambda slug, *, registry_url=None: ClawHubSkillSummary(slug=slug, latest_version="1.0.0"),
    )
    monkeypatch.setattr(
        install_mod,
        "_registry_download",
        lambda slug, *, version=None, registry_url=None: ClawHubArchive(
            slug=slug, version=version or "1.0.0", content=b"archive", sha256="sha"),
    )

    def _fake_stage(_content, *, slug, version, expected_sha256, staging_root):
        staging_dir = tmp_path / f"staging-{slug}-{version}"
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        staging_dir.mkdir(parents=True)
        (staging_dir / "SKILL.md").write_text(
            "---\n"
            f"name: {slug}\n"
            "description: Demo\n"
            "version: 1.0.0\n"
            "type: instruction\n"
            "when_to_use: Test skill.\n"
            "---\n"
            "Demo body.\n",
            encoding="utf-8",
        )
        (staging_dir / ".clawhub.json").write_text(
            json.dumps({"schema_version": 1, "source": "clawhub", "slug": slug, "sanitized_name": "demo"}),
            encoding="utf-8",
        )
        return StagedSkill(slug=slug, version=version, sha256=expected_sha256 or "sha", staging_dir=staging_dir)

    monkeypatch.setattr(install_mod, "_stage_archive", _fake_stage)
    monkeypatch.setattr(
        install_mod,
        "adapt_openclaw_skill",
        lambda *_args, **_kwargs: AdapterResult(
            ok=True,
            sanitized_name="demo",
            target_dirname="demo",
            provenance={
                "source": "clawhub",
                "slug": "demo",
                "sanitized_name": "demo",
                "install_specs": {
                    "schema_version": 1,
                    "auto": list(auto_specs),
                    "manual": [],
                    "specs_hash": install_specs_hash(auto_specs),
                },
            },
        ),
    )
    def reviewed(drive, _repo, name):
        from ouroboros.skill_loader import load_skill, save_review_state, SkillReviewState
        loaded = load_skill(drive / "skills" / "clawhub" / name, drive)
        save_review_state(drive, name, SkillReviewState(status="clean", content_hash=loaded.content_hash))
        return "clean", [], ""
    monkeypatch.setattr(install_mod, "_run_skill_review", reviewed)
    return install_mod
