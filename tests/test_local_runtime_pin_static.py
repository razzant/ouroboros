"""The built-in model's engine has one verified version (``local_model_launch.VERIFIED_RUNTIME_VERSION``, owner
decision 07.12.2026): every door that installs llama-cpp-python for a new install names it. The Windows release
bundles the engine at build time from a PowerShell script, which cannot import the constant and keeps a literal."""
from __future__ import annotations

import re
from pathlib import Path

from ouroboros.local_model_launch import VERIFIED_RUNTIME_VERSION

ROOT = Path(__file__).resolve().parents[1]


def test_the_windows_bundle_installs_the_verified_runtime_and_no_other():
    script = (ROOT / "scripts" / "download_python_standalone.ps1").read_text(encoding="utf-8")
    literal = re.search(r'^\s*\$LlamaCppPythonVersion = "([^"]+)"$', script, flags=re.M)
    assert literal and literal.group(1) == VERIFIED_RUNTIME_VERSION
    # Every install of the package in that script takes the literal: none is left to whatever is newest on build day.
    installs = re.findall(r'"(llama-cpp-python\[[^"]*)"', script)
    assert installs == ["llama-cpp-python[server]==$LlamaCppPythonVersion"]
