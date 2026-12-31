"""The container recipes are one carrier, and both image modes keep their contracts.

``docker build .`` still yields the immutable image (``python server.py``); the
``managed`` target hosts the common launcher over a released seed with the body and
runtime venv on volumes. ``packaging/docker/compose.yaml`` is the only executable
recipe: every profile restarts on failure only, reaps with an init, names its data and
work roots, and never mounts a volume at the repository bootstrap must create. The guides
point to it instead of repeating it. Real container lifecycle: tests/system_e2e
(``OUROBOROS_E2E_DEEP=container``).
"""

from __future__ import annotations

import html
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
yaml = pytest.importorskip("yaml")


def _stages() -> dict:
    stages, current = {}, None
    for line in (REPO / "Dockerfile").read_text(encoding="utf-8").splitlines():
        match = re.match(r"FROM\s+(\S+)(?:\s+AS\s+(\S+))?", line)
        if match:
            current = match.group(2) or f"<final:{match.group(1)}>"
            stages[current] = {"from": match.group(1), "lines": []}
        elif current:
            stages[current]["lines"].append(line)
    return stages


def _entrypoint(lines) -> list:
    return next((json.loads(line.split("ENTRYPOINT", 1)[1]) for line in lines if line.startswith("ENTRYPOINT")), None)


def test_the_default_target_is_still_the_immutable_image():
    stages = _stages()
    final_name = list(stages)[-1]
    assert final_name.startswith("<final:") and stages[final_name]["from"] == "runtime"
    assert stages[final_name]["lines"] == [] or all(not line.startswith(("ENTRYPOINT", "CMD", "COPY", "RUN"))
                                                     for line in stages[final_name]["lines"])
    assert _entrypoint(stages["runtime"]["lines"]) == ["python", "server.py"]


def test_the_managed_target_hosts_the_launcher_over_a_complete_released_seed():
    stages = _stages()
    managed = stages["managed"]
    assert managed["from"] == "runtime"
    text = "\n".join(managed["lines"])
    assert "COPY --from=ouroboros-seed repo.bundle repo_bundle_manifest.json /opt/ouroboros/seed/" in text
    assert "bundle verify /opt/ouroboros/seed/repo.bundle" in text, "a shallow seed fails the build"
    entry = _entrypoint(managed["lines"])
    assert entry[:3] == ["python", "/app/launcher.py", "--no-ui"]
    assert entry[entry.index("--seed-bundle") + 1] == "/opt/ouroboros/seed"
    # Named for the shipped minor, so an existing volume's venv from another Python stays beside it untouched.
    minor = ".".join(re.search(r'^PY_VERSION="([0-9.]+)"$', (REPO / "scripts" / "download_python_standalone.sh")
                               .read_text(encoding="utf-8"), re.MULTILINE)[1].split(".")[:2])
    assert entry[entry.index("--runtime-venv") + 1] == f"/ouroboros/body/venv-{minor}"
    assert '["--launch-intent", "automatic"]' in text
    layout = dict(re.findall(r"(OUROBOROS_[A-Z_]+|HOME)=(\S+)", text))
    assert layout["OUROBOROS_REPO_DIR"] == "/ouroboros/body/repo"
    assert layout["OUROBOROS_DATA_DIR"] == "/ouroboros/data"
    assert layout["OUROBOROS_PID_FILE"].startswith("/ouroboros/data/"), "a second container sharing data loses the lock"
    for key in ("OUROBOROS_SUBAGENT_PROJECTS_ROOT", "OUROBOROS_SUBAGENT_WORKTREE_ROOT", "OUROBOROS_DELIVERABLES_ROOT"):
        assert layout[key].startswith("/ouroboros/work/")
    assert layout["HOME"] == "/ouroboros/home"


def test_the_compose_carrier_is_the_one_executable_recipe():
    recipe = yaml.safe_load((REPO / "packaging" / "docker" / "compose.yaml").read_text(encoding="utf-8"))
    services = recipe["services"]
    assert set(services) == {"image", "managed", "managed-split"}
    for name, service in services.items():
        assert service["profiles"] == [name], "one profile per volume set"
        assert service["restart"] == "on-failure" and service["init"] is True
        assert service["ports"] == ["127.0.0.1:8765:8765"]
    image = services["image"]
    env = image["environment"]
    assert env["OUROBOROS_LAUNCH_INTENT"] == "automatic"
    assert env["OUROBOROS_DATA_DIR"] == "/data"
    for key in ("OUROBOROS_SUBAGENT_PROJECTS_ROOT", "OUROBOROS_SUBAGENT_WORKTREE_ROOT", "OUROBOROS_DELIVERABLES_ROOT"):
        assert env[key].startswith("/work/")
    # Files opens the work volume, not the image's code tree /app, as the managed image opens its work root.
    assert env.get("OUROBOROS_FILE_BROWSER_DEFAULT") == "/work"
    assert sorted(image["volumes"]) == ["image-data:/data", "image-home:/home/ouroboros", "image-work:/work"]
    roots = [pathlib.PurePosixPath(env[key]) for key in (
        "OUROBOROS_DATA_DIR", "OUROBOROS_SUBAGENT_PROJECTS_ROOT", "OUROBOROS_SUBAGENT_WORKTREE_ROOT",
        "OUROBOROS_DELIVERABLES_ROOT", "HOME", "OUROBOROS_FILE_BROWSER_DEFAULT")]
    targets = [pathlib.PurePosixPath(volume.split(":")[1]) for volume in image["volumes"]]
    assert all(any(root.is_relative_to(target) for target in targets) for root in roots), "a root left the volumes"
    assert all(any(root.is_relative_to(target) for root in roots) for target in targets), "a volume holds no root"
    assert services["managed"]["volumes"] == ["managed:/ouroboros"]
    split = [volume.split(":", 1)[1] for volume in services["managed-split"]["volumes"]]
    assert split == ["/ouroboros/body", "/ouroboros/data", "/ouroboros/work", "/ouroboros/home"]
    assert not any(target.startswith("/ouroboros/body/repo") for target in split)
    assert all(volume.split(":", 1)[0] in recipe["volumes"] for service in services.values()
               for volume in service["volumes"])


_DOORS = ("README.md", "Dockerfile", "docs/DEPLOYMENT.md", "site/index.html", "docs/index.html")
# A `docker run` followed by a flag is a command wherever it stands (after sudo or an assignment too); prose naming
# `docker run` is followed by a backtick or a word, and stays quiet.
_DOCKER_RUN = re.compile(r"\bdocker[ \t]+(?:container[ \t]+)?run[ \t]+-")
_REFUSES_UNSET = re.compile(r'OUROBOROS_NETWORK_PASSWORD="\$\{OUROBOROS_NETWORK_PASSWORD:\?')
_PASSES_ON = re.compile(r"(?:-e|--env)[ =]OUROBOROS_NETWORK_PASSWORD(?=\s|$)")


def _publications(text: str) -> list:
    """(published port, protected) for each -p/--publish on a docker line, continuations joined, quotes stripped.
    Before a compose subcommand `-p` names a project; after `run`/`up`/`create` (and on a plain docker line) it
    publishes, a bare container port included (Docker then maps it on every interface). Protected: the command refuses
    to start without the person's own password (`:?`) and passes it on with a valueless `-e`; a printed one is every
    reader's."""
    found = []
    for line in text.replace("\\\n", " ").splitlines():
        if "docker " in line:
            protected = bool(_REFUSES_UNSET.search(line) and _PASSES_ON.search(line))
            head, *tail = re.split(r"\s(?:run|up|create)\s", line, maxsplit=1)
            scope = tail[0] if tail and "compose" in head else line
            values = (raw.strip("'\"") for raw in re.findall(r"(?:^|\s)(?:-p|--publish)[ =](\S+)", scope))
            found += [(value, protected) for value in values if re.search(r"\d(?:/(?:tcp|udp|sctp))?$", value)]
    return found


def test_every_door_prints_the_recipe_and_publishes_on_loopback_or_behind_a_password():
    """A door prints the Compose recipe, whose named volumes keep memory, settings and history, never a `docker run`
    command, whose container loses them; a publication off 127.0.0.1 refuses to start without the person's password."""
    old = "docker run --rm -p 8765:8765 \\\n  -e OUROBOROS_NETWORK_PASSWORD='choose-a-password' \\\n  ouroboros-web"
    assert _DOCKER_RUN.search(old) and _publications(old) == [("8765:8765", False)]  # the old README door is caught
    prose = "| 7.14.0 | **fix:** doors print the recipe; unlike a bare `docker run`, it keeps memory |"
    assert not _DOCKER_RUN.search(prose)  # a changelog row or a sentence that names the command is no command
    # A printed password protects nothing, compose's own `-p lab2` names a project, a quoted mapping loses its quotes.
    printed = ("OUROBOROS_NETWORK_PASSWORD='shared' docker compose -p lab2 -f packaging/docker/compose.yaml run "
               "-e OUROBOROS_NETWORK_PASSWORD -p \"127.0.0.1:8765:8765\" -p 192.168.1.20:8765:8765 image")
    assert _publications(printed) == [("127.0.0.1:8765:8765", False), ("192.168.1.20:8765:8765", False)]
    # A bare container port publishes on every interface; an assignment or sudo before a plain launch hides nothing.
    assert _publications("docker compose -f packaging/docker/compose.yaml run --rm -p 8765 image") == [("8765", False)]
    assert all(_DOCKER_RUN.search(cmd) for cmd in ("sudo docker run --rm ouroboros-web",
                                                   'X="${X:?}" docker run --rm -p 8765:8765 ouroboros-web'))
    doors = {door: html.unescape((REPO / door).read_text(encoding="utf-8")) for door in _DOORS}
    for door, text in doors.items():
        assert not _DOCKER_RUN.search(text), door
        assert all(value.startswith("127.0.0.1:") or protected for value, protected in _publications(text)), door
    for door in ("README.md", "site/index.html", "docs/index.html", "Dockerfile"):  # where a newcomer starts
        assert "docker compose -f packaging/docker/compose.yaml --profile image up" in doors[door], door
    published = [value for value, _protected in _publications(doors["docs/DEPLOYMENT.md"])]
    assert any(not value.startswith("127.0.0.1:") for value in published), "Exposure publishes further, guarded"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _boot_health(port: str, **proxy: str) -> int:
    env = {**os.environ, "OUROBOROS_SERVER_PORT": port, **proxy}
    completed = subprocess.run(
        [sys.executable, str(REPO / "packaging" / "docker" / "boot_health.py")],
        env=env,
        timeout=10,
        check=False,
    )
    return completed.returncode


def _serve(body: bytes, status: int = 200) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - stdlib handler name
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002 - stdlib signature
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_compose_healthcheck_follows_the_boot_phase_without_a_start_deadline():
    recipe = yaml.safe_load((REPO / "packaging" / "docker" / "compose.yaml").read_text(encoding="utf-8"))
    expected = [
        "CMD",
        "/opt/python-standalone/bin/python3",
        "/app/packaging/docker/boot_health.py",
    ]
    for service in recipe["services"].values():
        health = service["healthcheck"]
        assert health["test"] == expected
        assert health["start_period"] == "0s"
        assert health["timeout"] == "5s"


def test_boot_health_fails_only_when_the_phase_is_failed():
    """A progressing or unreachable boot stays healthy; an explicit failed phase does not."""
    quiet = {
        b'{"status":"ok","boot":{"phase":"starting"}}',
        b'{"status":"ok","boot":{"phase":"serving"}}',
        b'{"status":"ok","boot":{"phase":"ready"}}',
        b'{"status":"ok"}',
        b"not-json",
    }
    servers = []
    try:
        for body in quiet:
            server = _serve(body)
            servers.append(server)
            assert _boot_health(str(server.server_address[1])) == 0
        failed = _serve(b'{"status":"ok","boot":{"phase":"failed","error":"store"}}')
        servers.append(failed)
        assert _boot_health(str(failed.server_address[1])) == 1
        # Docker hands its client's proxy to every container: the check still reads this container's own answer.
        assert _boot_health(str(failed.server_address[1]), http_proxy=f"http://127.0.0.1:{_free_port()}",
                            no_proxy="localhost") == 1
        refused = _serve(b"nope", status=500)
        servers.append(refused)
        assert _boot_health(str(refused.server_address[1])) == 0
        assert _boot_health(str(_free_port())) == 0
    finally:
        for server in servers:
            server.shutdown()
