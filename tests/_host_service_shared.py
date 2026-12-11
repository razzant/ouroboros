"""Shared Host Service test fixtures."""

import json
import pathlib

from ouroboros.gateway.host_service import AUTH_TOKEN_FILENAME
from ouroboros.skill_loader import (
    SkillReviewState, compute_content_hash, requested_skill_permissions, save_enabled, save_review_state, save_skill_grants,
)
from ouroboros.utils import atomic_write_json


def _seed_token(
    data_dir: pathlib.Path,
    skill: str = "test_skill",
    token: str = "token",
    permissions=None,
    review_status: str = "pass",
    subscribe_events=None,
    manifest_permissions=None,
    bundled=False,
    contributes=None,
) -> None:
    topics = list(subscribe_events or ["chat.outbound"])
    manifest_perms = list(manifest_permissions or ["inject_chat", "subscribe_event"])
    declarations = f"contributes: {json.dumps(contributes)}\n" if contributes is not None else ""
    skill_dir = data_dir / "skills" / ("native" if bundled else "external") / skill
    skill_dir.mkdir(parents=True, exist_ok=True)
    if bundled:
        (skill_dir / ".seed-origin").write_text("seeded_from=test\n", encoding="utf-8")
    (skill_dir / "SKILL.md").write_text(
        f"""---
name: {skill}
description: test skill
version: 0.1
type: extension
entry: plugin.py
permissions: [{", ".join(manifest_perms)}]
subscribe_events: [{", ".join(topics)}]
{declarations}---
# Test
""",
        encoding="utf-8",
    )
    (skill_dir / "plugin.py").write_text("def register(api): pass\n", encoding="utf-8")
    content_hash = compute_content_hash(skill_dir, manifest_entry="plugin.py")
    save_review_state(
        data_dir,
        skill,
        SkillReviewState(status=review_status, content_hash=content_hash),
    )
    save_enabled(data_dir, skill, True)
    save_skill_grants(
        data_dir,
        skill,
        [],
        content_hash=content_hash,
        requested_keys=[],
        granted_permissions=list(permissions or []),
        requested_permissions=requested_skill_permissions(manifest_perms, topics),
    )
    atomic_write_json(
        data_dir / "state" / "skills" / skill / AUTH_TOKEN_FILENAME,
        {
            "token": token,
            "content_hash": content_hash,
            "issued_at": "now",
        },
    )
