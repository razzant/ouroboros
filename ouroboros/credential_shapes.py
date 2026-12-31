"""Credential leaf shapes and physical owner locations (leaf module).

Single source for the credential-name dictionaries that previously lived as
three inline copies (tool_access + two in tools/core).

Consumers: MUTATION-side user_files gates (write/edit/shell targets), the
Deliverables/output lexical guards, attachment-staging ingest, and retained runtime-control command policy. File READ authorization does not
consult these shapes: admitted file content is delivered unchanged. An import-
boundary test pins that root read decisions do not import this module.
"""

from __future__ import annotations

import pathlib
import re

SSH_CONTROL_HOME_NAME = ".ouroboros-ssh"

# Conservative directory shapes for capture/ingest, not root authorization.
CREDENTIAL_COMPONENT_NAMES = frozenset({
    ".aws",
    ".azure",
    ".docker",
    ".git",   # v6.52.0: VCS internals hold config + stored credentials
    ".gnupg",
    ".hg",
    ".kube",
    ".netrc",
    SSH_CONTROL_HOME_NAME,
    ".ssh",
    ".svn",
})

# Credential / shell-init / history file names (lowercase).
CREDENTIAL_FILE_NAMES = frozenset({
    ".env",
    ".bash_history",
    ".bash_profile",
    ".bashrc",
    ".dockercfg",
    ".git-credentials",
    ".gitconfig",
    ".htpasswd",
    ".npmrc",
    ".pgpass",
    ".profile",
    ".pypirc",
    ".python_history",
    ".zsh_history",
    ".zprofile",
    ".zshrc",
    "auth.json",
    "credentials",
    "credentials.json",
    "secrets.json",
    "settings.json",
    "token.json",
    "tokens.json",
})

# Runtime-control names retained by the command-policy target predicate.
# These names do not filter file reads, searches or listings.
RUNTIME_SECRET_FILE_NAMES = frozenset({
    ".env",
    ".netrc",
    "auth.json",
    "auth_token.json",
    "credentials",
    "credentials.json",
    "keys.json",
    "secret.json",
    "secrets.json",
    "settings.json",
    "settings.json.lock",
    "token.json",
    "tokens.json",
})


# What an environment loader reads, and its copies: ``.env``, direnv's ``.envrc`` and ``NAME.env``, each also with a
# separated tail (``.env.local``, ``.env-prod``, ``prod.env~``, ``prod.env.bak``), and ``.env`` with letters joined and
# nothing after them (``.envprod``, ``.envbak``). A word that only begins so (envelope, envoy, environment) and a name
# with an ending of its own (``.envoy.yaml``) are ordinary files, and so is source code named after its subject
# (``app.env.ts``; a shell script is not in that list, it often is the values). Examples, templates and type
# declarations of the format hold no values and are made to be shared: they end in one of ``ENV_EXAMPLE_SUFFIXES``.
_ENV_FILE_NAME = re.compile(r"\.env(?!elop|i|oy|y)[a-z]*|\.env(?:rc)?[^a-z].*|.+\.env(?:[^a-z].*)?", re.DOTALL)
_SOURCE_SUFFIXES = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs", ".vue", ".svelte", ".py", ".rb", ".php",
                    ".go", ".rs", ".java", ".kt", ".swift", ".cs", ".md")
ENV_EXAMPLE_SUFFIXES = (".dist", ".j2", ".erb", ".d.ts", *(mark + word for mark in ".-_" for word in (
    "example", "sample", "template", "tpl", "tmpl")))


def is_env_file_name(name: str) -> bool:
    lower = str(name).lower()
    return _ENV_FILE_NAME.fullmatch(lower) is not None and (
        lower.startswith(".env") or not lower.endswith(_SOURCE_SUFFIXES))


def owner_credential_locations(home: pathlib.Path) -> tuple[list[pathlib.Path], list[pathlib.Path]]:
    """The existing host credential locations, independent of project names.

    SSH's ordinary config is a file-level exception; a symlink must still be
    judged by its destination and cannot turn a key into an ordinary config.
    """
    protected = [home / rel for rel in (
        ".ssh", SSH_CONTROL_HOME_NAME, ".aws", ".gnupg", ".netrc", ".pgpass", ".config/gcloud",
        ".docker/config.json", ".kube/config", ".npmrc",
    )]
    config = home / ".ssh" / "config"
    allowed = [config] if not config.is_symlink() and not config.is_dir() else []
    return protected, allowed


def user_files_mutation_shape_reason(resolved: pathlib.Path, home: pathlib.Path) -> str:
    """Keep credential/control writes fenced without banning ordinary configs.

    A project directory named auth, .config or Library is not host authority.
    Known credential leaves and VCS internals retain their own protection;
    root read authorization never calls this mutation-only predicate.
    """
    resolved = pathlib.Path(resolved).resolve(strict=False)
    home = pathlib.Path(home).resolve(strict=False)
    protected, allowed = owner_credential_locations(home)
    if resolved not in allowed and any(resolved.is_relative_to(path.resolve(strict=False)) for path in protected):
        return "path is hidden or credential-like (owner credential location)"
    try:
        parts = resolved.relative_to(home).parts
    except ValueError:
        parts = resolved.parts
    if any(part.lower() in {".git", ".hg", ".svn"} for part in parts):
        return "path is hidden or credential-like (VCS control directory)"
    return ""
