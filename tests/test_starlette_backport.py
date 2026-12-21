"""Both Python lines get Starlette 1.11.1's two security fixes (``ouroboros/starlette_backport.py``).

Every test expects the upstream behaviour: multipart field names, filenames and text values read as UTF-8 with a
latin-1 fallback whatever charset the request names (Kludex/starlette#3828), and a path or host pattern has an
absolute end anchor (#3830). Only enabling differs, and it follows the Starlette that is loaded, not the Python line:
it patches 1.6.0 once and leaves any other version as it is. An assisted Update tests the new code before its
dependency sync, so Python 3.11+ can still load 1.6.0 here; ``tests/test_python_runtime_pin.py`` holds what each line
installs. The real extension route child is in ``tests/test_extension_route_streaming.py``. The fixtures are tiny
benign forms and paths.
"""

from __future__ import annotations

import codecs
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest
import starlette
from packaging.version import Version
from starlette import formparsers, routing
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.testclient import TestClient

from ouroboros import starlette_backport
from tests._starlette_forms import _BOUNDARY, _FORM, _READ, backport_bindings

REPO = pathlib.Path(__file__).resolve().parents[1]
OLD_STARLETTE = starlette.__version__ == "1.6.0"  # what this process loaded, on whichever Python


def route_anchors(routes) -> list[tuple[str, str]]:
    """Each compiled host or path pattern under ``routes``, depth first in the order the app holds them."""
    found = []
    for route in routes:
        for attr, name in (("host_regex", "host"), ("path_regex", "path")):
            if (regex := getattr(route, attr, None)) is not None:
                found.append((getattr(route, name), regex.pattern))
        found.extend(route_anchors(getattr(route, "routes", None) or ()))
    return found


def _fresh(*args: str):
    """No previous import of the server or another factory may enable the backport for this test."""
    done = subprocess.run([sys.executable, *args], cwd=str(REPO), capture_output=True, text=True,
                          timeout=180, env={**os.environ, "PYTHONPATH": str(REPO)})
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.fixture
def kept(monkeypatch):
    """Every name the backports may rebind is restored after the test."""
    for owner, name in backport_bindings():
        monkeypatch.setattr(owner, name, getattr(owner, name))
    return monkeypatch


@pytest.fixture
def enabled(kept):
    """This process as ``server.py`` leaves it."""
    assert starlette_backport.enable() is OLD_STARLETTE


_ENABLE_TWICE = """
import json
import starlette
from starlette import formparsers, routing
from ouroboros import starlette_backport
before = [formparsers._user_safe_decode, routing.compile_path]
answers = [starlette_backport.enable(), starlette_backport.enable()]
after = [formparsers._user_safe_decode, routing.compile_path]
print(json.dumps({"version": starlette.__version__, "answers": answers,
                  "replaced": [new is not old for new, old in zip(after, before)],
                  "wraps_the_original": getattr(routing.compile_path, "__wrapped__", None) is before[1]}))
"""


def test_enabling_patches_starlette_1_6_0_once_and_leaves_any_other_version_as_it_is():
    fresh = _fresh("-c", _ENABLE_TWICE)
    old = fresh["version"] == "1.6.0"  # that interpreter's own load decides what it expects
    assert old or Version(fresh["version"]) >= Version("1.11.1"), fresh  # unpatched, it has the fixes itself
    assert fresh["answers"] == fresh["replaced"] == [old, old] and fresh["wraps_the_original"] is old, fresh


@pytest.mark.parametrize(("version", "patches"), [("1.6.0", True), ("1.11.1", False)])
def test_both_branches_of_enable_run_whatever_is_installed(kept, version, patches):
    def named_charset(src, codec):  # 1.6.0's decoder obeys the request
        return src.decode(codec)

    def dollar_end(path):  # and its patterns end in ``$``
        return re.compile(f"^{re.escape(path)}$", re.IGNORECASE), path, {}

    kept.setattr(starlette, "__version__", version)
    kept.setattr(formparsers, "_user_safe_decode", named_charset)
    kept.setattr(routing, "compile_path", dollar_end)
    assert starlette_backport.enable() is patches
    compile_path = routing.compile_path
    assert starlette_backport.enable() is patches and routing.compile_path is compile_path
    assert formparsers._user_safe_decode("é".encode(), "latin-1") == ("é" if patches else "Ã©")
    if patches:
        assert formparsers._user_safe_decode(b"\xe9", "utf-8") == "é"  # not UTF-8: latin-1 reads it
    regex, path_format, convertors = compile_path("/price$")
    assert regex.pattern == (r"^/price\$\Z" if patches else r"^/price\$$")
    assert regex.flags & re.IGNORECASE and (path_format, convertors) == ("/price$", {})


async def _echo(request):
    async with request.form() as form:
        return JSONResponse({key: getattr(value, "filename", value) for key, value in form.multi_items()})


@pytest.mark.parametrize("charset", ["latin-1", None, "x-ouroboros-test"])
def test_multipart_text_reads_as_utf8_with_a_latin1_fallback_whatever_charset_the_request_names(enabled, charset):
    looked_up = []

    def record(name):
        if "ouroboros" in name:
            looked_up.append(name)
        return None  # unknown here too

    content_type = f"multipart/form-data; boundary={_BOUNDARY}" + (f"; charset={charset}" if charset else "")
    codecs.register(record)
    try:
        with TestClient(Starlette(routes=[Route("/form", _echo, methods=["POST"])])) as client:
            answer = client.post("/form", content=_FORM, headers={"content-type": content_type})
    finally:
        codecs.unregister(record)
    assert (answer.status_code, answer.json()) == (200, _READ)
    assert looked_up == []  # the request's charset never chooses a codec


async def _params(request):
    return JSONResponse(request.path_params)


def test_ordinary_paths_keep_their_parameters_and_exact_matching(enabled):
    app = Starlette(routes=[
        Route("/users", _params),
        Route("/items/{item_id:int}", _params),
        Route("/files/{rest:path}", _params),
        Mount("/sub", routes=[Route("/item", _params)]),
    ])
    with TestClient(app) as client:
        for path, params in (("/users", {}), ("/items/7", {"item_id": 7}), ("/files/a/b.txt", {"rest": "a/b.txt"}),
                             ("/sub/item", {})):
            answer = client.get(path)
            assert (answer.status_code, answer.json()) == (200, params), path
        assert client.get("/users-extra").status_code == 404


@pytest.mark.parametrize(("path", "pattern", "path_format", "sample"), [
    ("/users", r"^/users\Z", "/users", "/users"),
    ("/items/{item_id:int}", r"^/items/(?P<item_id>[0-9]+)\Z", "/items/{item_id}", "/items/7"),
    ("/files/{rest:path}", r"^/files/(?P<rest>.*)\Z", "/files/{rest}", "/files/a/b.txt"),
    ("{sub}.example.org", r"^(?P<sub>[^/]+)\.example\.org\Z", "{sub}.example.org", "a.example.org"),
    ("/price$", r"^/price\$\Z", "/price$", "/price$"),  # a literal dollar stays escaped: only the anchor changes
])
def test_paths_and_hosts_end_absolutely_and_keep_format_convertors_and_flags(enabled, path, pattern, path_format,
                                                                             sample):
    regex, compiled_format, convertors = routing.compile_path(path)
    assert (regex.pattern, compiled_format) == (pattern, path_format)
    assert regex.match(sample) and not regex.match(sample + "\n")
    if OLD_STARLETTE:  # Starlette 1.6.0's own compile differs only in its final anchor
        own_regex, own_format, own_convertors = routing.compile_path.__wrapped__(path)
        assert own_regex.pattern == pattern.removesuffix(r"\Z") + "$"
        assert (own_regex.flags, own_format, own_convertors) == (regex.flags, compiled_format, convertors)


def _build_routes(consumer, root):
    if consumer == "server":
        import server

        return server.app.app.routes
    if consumer == "peer_door":
        from ouroboros import peer_door

        return peer_door.create_peer_door_app(root).app.routes
    if consumer == "host_service":
        from ouroboros.gateway import host_service

        return host_service.create_host_service_app(root).routes

    # At the real child entry, observe the first code a skill could run, even on a native fixed release.
    assert consumer == "route_child"
    from unittest import mock
    from ouroboros import extension_process_runner as runner

    payload = root / "payload.json"
    payload.write_text(json.dumps(dict(mode="route", drive_root=str(root), repo_dir=str(root), skill_name="order")),
                       encoding="utf-8")
    routes = []

    def load(*args, **kwargs):
        routes.append(Route("/skill", _echo))

    with mock.patch("ouroboros.extension_route_stream.ChildResponseChannel") as channel, mock.patch.multiple(
            runner, _child_import_lease=mock.DEFAULT, _load_child_extension=load, _call_route=mock.DEFAULT):
        runner._child_main(str(payload))
        channel.return_value.error.assert_not_called()
    return routes


@pytest.mark.parametrize("consumer", ["server", "peer_door", "host_service", "route_child"])
def test_every_consumer_enables_before_its_first_route_compiles(tmp_path, consumer):
    """Where Starlette has its own fixes the patterns cannot show the order, so the calls are observed."""
    first, anchors = _fresh("-m", "tests.test_starlette_backport", consumer, str(tmp_path))
    assert first == ["enable", "route"]
    assert anchors and all(pattern.endswith(r"\Z") for _, pattern in anchors), anchors
    if consumer == "server":
        assert anchors[0] == ["/", r"^/\Z"]


if __name__ == "__main__":
    calls = []

    def noted(name, real):
        def call(*args, **kwargs):
            calls.append(name)
            return real(*args, **kwargs)
        return call

    routing.compile_path = noted("route", routing.compile_path)
    starlette_backport.enable = noted("enable", starlette_backport.enable)
    target, folder = sys.argv[1:]
    del sys.argv[1:]
    compiled = route_anchors(_build_routes(target, pathlib.Path(folder)))
    print(json.dumps([calls[:2], compiled]))
