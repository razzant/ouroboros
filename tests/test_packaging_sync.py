import pathlib
import re

import pytest
from tests._governance_docs_shared import architecture_text
from tests._wheel_layout import wheel_payload

from ouroboros.tools.release_sync import (
    WINDOWS_SETUP_PROOF_ID,
    WINDOWS_ZIP_PROOF_ID,
    _normalize_pep440,
    check_history_limit,
    desktop_download_ids,
    download_links_include_windows_installer,
    is_development_marker,
    published_download_version,
    release_asset_download_url,
    resolve_release_windows_installer,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
_SETUP_DOWNLOAD_URL_RE = re.compile(
    r"(?:https?://|/releases/download/|href=[\"'])[^\s\"'<>)]*Ouroboros-Setup-"
)


def _download_version(version: str, text: str) -> str:
    """The release *text*'s links must name: a release itself, a development marker's last published one."""
    return published_download_version(text) if is_development_marker(version) else version


def test_version_file_and_pyproject_are_synced():
    version = (REPO / "VERSION").read_text(encoding="utf-8").strip()
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    package_json = (REPO / "web" / "package.json").read_text(encoding="utf-8")
    uv_lock = (REPO / "uv.lock").read_text(encoding="utf-8")

    # ``VERSION`` holds the author-facing spelling (``4.50.0-rc.1`` /
    # ``4.50.0``); ``pyproject.toml`` must carry the PEP 440-canonical
    # form (``4.50.0rc1`` / ``4.50.0``) so pip / build / twine accept
    # the project metadata. For stable versions the two forms are
    # identical; for pre-releases ``_normalize_pep440`` collapses the
    # separators.
    pyproject_version = _normalize_pep440(version)
    assert f'version = "{pyproject_version}"' in pyproject
    assert f'"version": "{version}"' in package_json
    assert f'name = "ouroboros"\nversion = "{pyproject_version}"' in uv_lock


def test_web_package_lock_root_entries_match_version():
    """Both root entries of web/package-lock.json (the root object and its
    packages[""] entry) carry VERSION on THIS tree, and the carrier SSOT
    agrees — the pin the blocking gates rely on (rc.15 review MAJOR-1)."""
    import json

    from ouroboros.tools.release_sync import version_carrier_desyncs

    version = (REPO / "VERSION").read_text(encoding="utf-8").strip()
    lock_text = (REPO / "web" / "package-lock.json").read_text(encoding="utf-8")
    lock = json.loads(lock_text)
    assert lock["version"] == version
    assert lock["packages"][""]["version"] == version
    assert version_carrier_desyncs(version, web_package_lock_text=lock_text, detailed=True) == []


def test_push_to_remote_push_tags_compatibility(tmp_path, monkeypatch):
    from supervisor import git_ops
    from tests._workspace_git import git, git_repository

    commands = []
    repo = git_repository(tmp_path / "repo", unborn=True)
    git(repo, "remote", "add", "origin", str(tmp_path / "code-copy"))
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(
        git_ops,
        "_git_network_bounded",
        lambda command, **_kwargs: commands.append(list(command)) or (0, "", ""),
    )

    ok, _ = git_ops.push_to_remote("feature", push_tags=False)
    assert ok is True
    assert commands == [["push", "--no-follow-tags", "-u", "origin", "refs/heads/feature:refs/heads/feature"]]

    commands.clear()
    ok, _ = git_ops.push_to_remote("feature", push_tags=True)
    assert ok is True
    # The legacy boolean never invents evidence that this operation created a tag.
    assert commands == [["push", "--no-follow-tags", "-u", "origin", "refs/heads/feature:refs/heads/feature"]]


def test_readme_version_history_contains_current_version_row():
    version = (REPO / "VERSION").read_text(encoding="utf-8").strip()
    readme = (REPO / "README.md").read_text(encoding="utf-8")

    # A development marker has no row; the release its links name always has one.
    assert (f"| {version} |" in readme) != is_development_marker(version)
    assert f"| {_download_version(version, readme)} |" in readme


def test_release_guidance_accepts_author_facing_and_pep440_forms():
    bible = (REPO / "BIBLE.md").read_text(encoding="utf-8")
    system = (REPO / "prompts" / "SYSTEM.md").read_text(encoding="utf-8")

    assert "PEP 440 canonical form" in bible
    assert "PEP 440 canonical form" in system
    assert "`VERSION` == `pyproject.toml` version == latest git tag" not in bible
    assert "VERSION == pyproject.toml version == latest git tag" not in system


def test_architecture_docs_describe_bundle_bootstrap_not_per_launch_core_sync():
    architecture = architecture_text(REPO)

    assert "scripts/build_repo_bundle.py" in architecture
    assert "repo.bundle" in architecture
    assert "launcher.py" in architecture
    assert "repo_bundle_manifest.json" in architecture
    assert "overwritten from bundle on every launch" not in architecture
    assert "copies workspace to `~/Ouroboros/repo/` on first run" not in architecture


def test_readme_version_history_stays_within_minor_row_limit():
    readme = (REPO / "README.md").read_text(encoding="utf-8")

    # Check all three P9 limits on the real table, independently of historical installer fixtures.
    assert check_history_limit(readme) == []


def test_readme_version_history_rows_render_as_three_cells():
    """GFM splits a table row on EVERY unescaped `|` — including one inside a code
    span. A row that inlines a pipe-separated vocabulary (`a | b`, `PASS|FAIL`)
    unescaped is parsed as 5+ cells against a 3-column table, and GitHub silently
    DROPS everything after the third cell: the v6.78.0 row lost its whole disclosed-
    narrowing tail that way. Every Version History row must carry exactly the 4
    unescaped pipes of a 3-cell row."""
    readme = (REPO / "README.md").read_text(encoding="utf-8")

    rows = [
        line for line in readme.splitlines()
        if re.match(r"^\| \d+\.\d+\.\d+(?:-[0-9A-Za-z.]+)? \|", line)
    ]
    assert len(rows) >= 2, "Version History rows not found"
    offenders = {
        line.split("|")[1].strip(): len(re.findall(r"(?<!\\)\|", line))
        for line in rows
        if len(re.findall(r"(?<!\\)\|", line)) != 4
    }
    assert not offenders, f"escape the inner pipes in these rows: {offenders}"


def test_readme_documents_release_tag_prerequisite_for_build_scripts():
    """The platform build scripts now hard-fail if HEAD is not tagged with
    ``v$(cat VERSION)`` (see tests/test_build_scripts.py). The README must
    document that prerequisite alongside the macOS/Linux/Windows build
    sections so users are not surprised by the new failure mode."""
    readme = (REPO / "README.md").read_text(encoding="utf-8")

    assert "Release tag prerequisite" in readme
    assert "git tag -a" in readme


def test_readme_documents_packaged_cli_installer_and_locked_source_env():
    readme = (REPO / "README.md").read_text(encoding="utf-8")

    assert "Install CLI.command" in readme
    assert "./Ouroboros/bin/install-ouroboros-cli" in readme
    assert r"Ouroboros\bin\install-ouroboros-cli.cmd" in readme
    assert "uv sync --locked --extra browser --group dev" in readme
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    uv_pin = re.search(r'^required-version = "==([^"]+)"$', pyproject, re.MULTILINE)
    assert uv_pin is not None, "pyproject.toml must pin uv to an exact version"
    installer_url = f"https://astral.sh/uv/{uv_pin.group(1)}"
    for path in ("README.md", "docs/install/index.html", "site/install/index.html"):
        guide = (REPO / path).read_text(encoding="utf-8")
        assert "git clone --branch ouroboros https://github.com/razzant/ouroboros.git" in guide
        assert f"{installer_url}/install.sh" in guide
        assert f"{installer_url}/install.ps1" in guide
    assert "ouroboros run --start \"2+2?\"" in readme


def test_legacy_requirements_file_is_only_a_runtime_lock_pointer():
    lines = [
        line.strip()
        for line in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert lines == ["-r requirements-runtime.lock"]


def test_readme_prioritizes_macos_dmg_install_and_model_access():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    version = (REPO / "VERSION").read_text(encoding="utf-8").strip()

    download_pos = readme.index("## Download Ouroboros")
    claudexor_pos = readme.index("Ouroboros bundles [Claudexor]")
    paper_pos = readme.index("The technical report")
    benchmark_chart_pos = readme.index('src="assets/bench-terminal-bench.svg"')
    origin_pos = readme.index("Ouroboros first booted")
    evolution_image_pos = readme.index('src="assets/evolution.png"')
    advanced_pos = readme.index("## Advanced installation")
    assert download_pos < claudexor_pos < paper_pos < benchmark_chart_pos
    assert download_pos < origin_pos < evolution_image_pos < advanced_pos
    assert "You do not need to clone this repository or install Python or uv" in readme
    assert "Ouroboros-<version>.dmg" in readme
    assert "drag `Ouroboros.app` onto the **Applications** shortcut" in readme
    assert 'src="assets/install-macos.png"' in readme
    assert "Codex account as the Main model source" in readme
    assert "supported remote provider API key, or use a local GGUF model" in readme
    assert "https://ouroboros-agent.ai/install/#linux" in readme
    assert (
        "badges%2Fdownloads.json)](https://ouroboros-agent.ai/install/)"
        in readme
    )
    assert "/releases/latest/download/" not in readme
    published = _download_version(version, readme)
    has_setup = resolve_release_windows_installer(REPO, version, published_version=published)
    if has_setup is None:
        has_setup = download_links_include_windows_installer(readme, version=published)
    assert has_setup is not None
    for proof_id in desktop_download_ids(windows_installer=has_setup):
        assert (
            f"[download-{proof_id}]: {release_asset_download_url(proof_id, published)}"
            in readme
        )
    quickstart = readme.split("### Windows quick start", 1)[1].split("### Linux quick start", 1)[0]
    if has_setup:
        # The link definitions start their lines; the quick start's prose also writes "[portable ZIP][download-…]: …".
        assert readme.index(f"\n[download-{WINDOWS_SETUP_PROOF_ID}]:") < readme.index(
            f"\n[download-{WINDOWS_ZIP_PROOF_ID}]:"
        )
        assert "Download for Windows (.exe)" in quickstart
        assert "portable ZIP" in quickstart
    else:
        assert f"[download-{WINDOWS_SETUP_PROOF_ID}]:" not in readme
        assert not _SETUP_DOWNLOAD_URL_RE.search(readme)
        assert "Download for Windows (.zip)" in quickstart
        assert "(.exe)" not in quickstart and "installer" not in quickstart.lower()


def test_install_page_matches_macos_quick_start_and_model_prerequisite():
    install_page = (REPO / "site" / "install" / "index.html").read_text(encoding="utf-8")
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    version = (REPO / "VERSION").read_text(encoding="utf-8").strip()

    assert 'id="macos-quick-start"' in install_page
    assert 'id="windows"' in install_page
    macos_section = install_page.split('id="macos-quick-start"', 1)[1].split(
        "</section>", 1
    )[0]
    assert macos_section.count("<li>") == 3
    assert "Applications</strong> shortcut" in install_page
    assert 'src="/assets/install-macos.png?v=' in install_page
    assert "Codex account as the Main model source" in install_page
    assert "supported remote provider API key, or use a local GGUF model" in install_page
    assert "Normal installation does not require cloning the repository, Python, or uv" in install_page
    assert "verification evidence, not additional installers" in install_page
    assert install_page.index("platform-downloads") < install_page.index(
        "Advanced: headless CLI with uv"
    ) < install_page.index("Develop or run from source")
    published = _download_version(version, install_page)
    has_setup = resolve_release_windows_installer(REPO, version, published_version=published)
    if has_setup is None:
        has_setup = download_links_include_windows_installer(readme, install_page, version=published)
    assert has_setup is not None
    for proof_id in desktop_download_ids(windows_installer=has_setup):
        assert f'data-release-download="{proof_id}"' in install_page
        assert release_asset_download_url(proof_id, published) in install_page
    windows_card = install_page.split('<article id="windows">', 1)[1].split("</article>", 1)[0]
    if has_setup:
        assert install_page.index(f'data-release-download="{WINDOWS_SETUP_PROOF_ID}"') < install_page.index(
            f'data-release-download="{WINDOWS_ZIP_PROOF_ID}"'
        )
        assert "Run the signed per-user installer" in windows_card
    else:
        assert f'data-release-download="{WINDOWS_SETUP_PROOF_ID}"' not in install_page
        assert not _SETUP_DOWNLOAD_URL_RE.search(install_page)
        assert "Extract the ZIP to a permanent folder" in windows_card
        assert "installer" not in windows_card.lower() and "<code>.exe</code>" not in windows_card


def test_system_prompt_lists_bible_in_safety_critical_set():
    """prompts/SYSTEM.md ``Safety-critical files`` section must name EXACTLY
    ``ouroboros.runtime_mode_policy.SAFETY_CRITICAL_PATHS`` — including
    ``BIBLE.md``, which is protected by the hardcoded sandbox. The prompt keeps
    this one exact list (the LLM must recognise the names) and points at
    ``runtime_mode_policy.py`` for the wider protected surface instead of
    mirroring the frozen/release sets, which rotted twice before."""
    from ouroboros.runtime_mode_policy import SAFETY_CRITICAL_PATHS

    system_md = (REPO / "prompts" / "SYSTEM.md").read_text(encoding="utf-8")

    safety_section_start = system_md.find("## Safety-critical files")
    assert safety_section_start != -1
    safety_section_end = system_md.find("\n## ", safety_section_start + 1)
    safety_section = system_md[safety_section_start:safety_section_end]
    assert "`BIBLE.md`" in safety_section
    assert "`ouroboros/safety.py`" in safety_section
    assert "`prompts/SAFETY.md`" in safety_section
    assert "`ouroboros/tools/registry.py`" in safety_section
    named_paths = {
        token for token in re.findall(r"`([^`]+)`", safety_section)
        if "/" in token or token.endswith(".md")
    }
    assert named_paths == set(SAFETY_CRITICAL_PATHS), (
        named_paths ^ set(SAFETY_CRITICAL_PATHS)
    )


def test_safety_prompt_protected_path_list_mirrors_runtime_policy():
    """prompts/SAFETY.md is the ONE prose copy of the protected-path set (the
    LLM supervisor is the only gate for MCP/extension tools, so it needs the
    exact names). It must equal ``PROTECTED_RUNTIME_PATHS`` plus the
    ``ouroboros/contracts/`` prefix — a drifted list silently stops protecting
    whatever was added to the policy module. The marker is the rule's scope:
    the names are protected only under the folders the host states as
    Ouroboros's own repository (``safety_evidence.OWN_REPOSITORY``). Without
    that scope the Supervisor read a project's ``.github/workflows/ci.yml`` as
    protected."""
    from ouroboros.runtime_mode_policy import (
        PROTECTED_RUNTIME_PATH_PREFIXES,
        PROTECTED_RUNTIME_PATHS,
    )
    from ouroboros.safety_evidence import OWN_REPOSITORY

    safety_md = (REPO / "prompts" / "SAFETY.md").read_text(encoding="utf-8")
    marker = f"modifying a protected path under `work.{OWN_REPOSITORY}`:"
    start = safety_md.find(marker)
    assert start != -1, "SAFETY.md lost its protected-path mirror sentence"
    sentence = safety_md[start + len(marker):].split("\n", 1)[0].split("`. ", 1)[0]  # the list ends its sentence
    listed = set(re.findall(r"`([^`]+)`", sentence + "`"))
    expected = set(PROTECTED_RUNTIME_PATHS) | set(PROTECTED_RUNTIME_PATH_PREFIXES)
    assert listed == expected, listed ^ expected


def test_safety_prompt_names_the_key_of_the_owners_passive_words():
    """A wake's observation (``ouroboros/safety_wake.py``) gives the Supervisor the owner's words from other
    conversations under one key, and only the rule that names it keeps them from reading as consent. Renamed on one
    side alone, an answer on another work's card would pass as an answer to this call."""
    safety_md = (REPO / "prompts" / "SAFETY.md").read_text(encoding="utf-8")
    assert "`occasion.wake_observation.passive_owner`" in safety_md


# Siblings of a protected module family that stay editable in Advanced, each with its reason. Every other
# sibling on disk must be protected: a split of a protected module then records whether its new leaf keeps
# the label, instead of dropping it from the list unnoticed, as earlier gaps were (the label-parity blocks
# of runtime_mode_policy.py). A leaf named outside these families is not seen here.
EDITABLE_FAMILY_SIBLINGS = {
    "ouroboros/safety_config.py": "never protected: born from the editable ouroboros/config.py, and the callers "
                                  "of its owner-write check (config.py, gateway/settings.py) stay editable; "
                                  "the owner kept it editable on 08.12.2026",
}
PROTECTED_FAMILY_GLOBS = ("ouroboros/safety*.py", "ouroboros/tools/registry*.py", "supervisor/update_*.py")


def test_every_sibling_of_a_protected_family_is_protected_or_named_editable():
    from ouroboros.runtime_mode_policy import is_protected_runtime_path

    on_disk = {path.relative_to(REPO).as_posix() for pattern in PROTECTED_FAMILY_GLOBS for path in REPO.glob(pattern)}
    unclassified = sorted(path for path in on_disk
                          if not is_protected_runtime_path(path) and path not in EDITABLE_FAMILY_SIBLINGS)
    assert not unclassified, (
        f"new siblings of a protected family: {unclassified}. Protect each in ouroboros/runtime_mode_policy.py "
        "(and the prompts that mirror it), or name it here with the reason it stays editable in Advanced")
    stale = sorted(path for path in EDITABLE_FAMILY_SIBLINGS if path not in on_disk or is_protected_runtime_path(path))
    assert not stale, f"editable siblings that are gone or now protected: {stale}"
    unexplained = sorted(path for path, reason in EDITABLE_FAMILY_SIBLINGS.items() if not reason.strip())
    assert not unexplained, f"editable siblings named without the reason they stay editable: {unexplained}"


def test_architecture_doc_does_not_claim_ensure_managed_repo_fetches():
    """ensure_managed_repo only validates + ensures the managed remote is
    configured; the actual fetch lives in supervisor.git_ops.checkout_and_reset.
    The ARCHITECTURE.md startup flow must not conflate the two."""
    architecture = architecture_text(REPO)

    assert "ensure_managed_repo()" in architecture
    assert "supervisor/git_ops.checkout_and_reset" in architecture


def test_checklists_describe_pep440_spelling_rule():
    checklists = (REPO / "docs" / "CHECKLISTS.md").read_text(encoding="utf-8")

    assert "PEP 440 canonical form" in checklists
    assert "_normalize_pep440" in checklists


def test_server_workers_init_reads_manifest_branches_not_hardcoded_strings():
    """server.py::_run_supervisor must feed ``workers.init`` the
    manifest-driven branch names from ``_runtime_branch_defaults()`` —
    not literal ``"ouroboros"`` / ``"ouroboros-stable"`` strings. A
    packaged bundle built with non-default
    ``--managed-local-branch`` / ``--managed-local-stable-branch`` would
    otherwise bootstrap one branch set and run workers against the old
    hardcoded names."""
    server_py = (REPO / "server.py").read_text(encoding="utf-8")

    assert "workers_init(" in server_py
    assert 'branch_dev="ouroboros", branch_stable="ouroboros-stable"' not in server_py
    # The pair `_run_supervisor` reads from the manifest is the pair it feeds the pool.
    supervisor = server_py.split("def _run_supervisor(", 1)[1].split("\ndef ", 1)[0]
    assert "branch_dev, branch_stable = _runtime_branch_defaults()" in supervisor
    assert "branch_dev=branch_dev, branch_stable=branch_stable" in supervisor


def test_architecture_module_tree_lists_all_live_extension_http_endpoints():
    """The module map keeps an entry for ``ouroboros/gateway/extensions.py``,
    and the §4 endpoint registry (the map entry points there) lists the
    skill routes the module registers, including the Phase 5 review surface
    ``POST /api/skills/{skill}/review``."""
    architecture = architecture_text(REPO)

    # Module map entry for ``gateway/extensions.py``.
    assert re.search(r"^gateway/extensions\.py\b[^\n]* — skills: ", architecture, re.MULTILINE)
    for route in ("toggle", "delete", "review"):
        assert f"| POST | `/api/skills/{{skill}}/{route}` |" in architecture


def test_architecture_doc_lists_valid_extension_route_methods_in_frozen_contracts():
    """Phase 4 ``PluginAPI`` exposes ``VALID_EXTENSION_ROUTE_METHODS`` as
    part of the frozen contract (see ``ouroboros/contracts/plugin_api.py``
    ``__all__`` + ``tests/test_contracts.py``). The ARCHITECTURE §11.1
    frozen-contract table must list it alongside the other Phase 4
    plugin_api exports so the doc/code mirror is accurate."""
    architecture = architecture_text(REPO)

    assert "`VALID_EXTENSION_ROUTE_METHODS` (`tests/test_extensions_api.py`)" in architecture
    assert "set(dispatch.methods) == VALID_EXTENSION_ROUTE_METHODS" in (REPO / "tests/test_extensions_api.py").read_text(encoding="utf-8")


def test_architecture_doc_describes_extension_staging_surface():
    """``_stage_extension_import_tree`` copies a skill's code to a durable
    subdirectory under ``data/state/skills/<name>/``. The architecture book
    names that place where it tells how code is imported (§13)."""
    architecture = architecture_text(REPO)

    assert "__extension_imports/" in architecture


def test_pyproject_includes_provider_svgs():
    marks = {f"web/providers/{path.name}" for path in (REPO / "web" / "providers").iterdir()}

    assert any(name.endswith(".svg") for name in marks) and marks <= wheel_payload()


@pytest.mark.skipif(not (REPO / "Dockerfile").exists(), reason="Dockerfile not present in repo (bundle-only)")
def test_dockerfile_sets_default_file_browser_root():
    dockerfile = (REPO / "Dockerfile").read_text(encoding="utf-8")

    assert "OUROBOROS_FILE_BROWSER_DEFAULT=${APP_HOME}" in dockerfile
