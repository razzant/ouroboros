#!/usr/bin/env python3
"""Hosted macOS compatibility check of managed Update for Starlette and python-multipart."""
from __future__ import annotations

import argparse
import ast
import hashlib
import http.cookiejar
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


SCHEMA = "web-update-witness/4"
ADAPTED_FROM = "standalone managed Update smoke"
LOCK = "requirements-runtime.lock"
SANDBOX = "/usr/bin/sandbox-exec"
PROFILE = ('(version 1)\n(allow default)\n(deny network-outbound (remote ip))\n'
           '(allow network-outbound (remote ip "localhost:*"))\n')
BOOT_MARK = b"Local-dev server start detected"
STUB_MODEL = "openai-compatible::mock-model"
PACKAGES = ("starlette", "python-multipart")
LANES = {
    "310": ("3.10.22", ("1.6.0", "0.0.32"), ("1.6.0", "0.0.32")),
    "312": ("3.12.15", ("1.11.1", "0.0.32"), ("1.11.2", "0.0.37")),
}
FWD = {"X-Forwarded-For": "192.0.2.11", "X-Forwarded-Proto": "http"}  # test client identity, never a destination
COOKIE = "ouroboros_auth"
ASSET = "style.css"
LIMITATIONS = [
    "Runs the real core, dependency sync and Update with a pinned standalone Python on macOS; no native GUI launcher or signed app bundle.",
    "The live HTTP walk uses a loopback connection and the documented same-machine proxy configuration. The proxy client address is synthetic.",
    "Binding inventory is a separate import of the same checkout with the same interpreter/user base, not an inspection inside the live server process.",
    "Ordinary auth, Chat and Files uploads and static-file compatibility; native Windows check is separate.",
    "A local two-commit Git feed is fetched before the run, and the actual server connects only to loopback.",
    "Reaps the exact backend Popen only. On spawned restart fallback or forced stop, retains evidence and does not certify cleanup of other processes.",
]

PROBE = r'''
import hashlib
import importlib.metadata as md
import inspect
import json
import marshal
import os
from pathlib import Path
import site
import sys

result = {"python": sys.version.split()[0], "executable": sys.executable, "prefix": sys.prefix,
          "base_prefix": sys.base_prefix, "user_base": site.getuserbase(),
          "user_site": site.getusersitepackages(), "user_site_enabled": site.ENABLE_USER_SITE is True}
if sys.argv[1] == "installed":
    clone = sys.argv[2]
    sys.path.insert(0, clone)
    import server
    import python_multipart
    from python_multipart import multipart as multipart_impl
    import starlette
    from starlette import formparsers, requests, routing, staticfiles

    def module(m):
        name = getattr(m, "__name__", None)
        path = getattr(m, "__file__", None)
        return {"module": name, "file": os.path.realpath(path) if path else None}

    def binding(obj):
        if obj is None:
            return None
        if inspect.ismodule(obj):
            return module(obj)
        fn = getattr(obj, "__func__", obj)
        code = getattr(fn, "__code__", None)
        try:
            file = code.co_filename if code else inspect.getfile(fn)
        except (OSError, TypeError):
            file = None
        return {"module": getattr(fn, "__module__", None), "name": getattr(fn, "__qualname__", None),
                "file": os.path.realpath(file) if file else None, "line": code.co_firstlineno if code else None,
                "code_sha256": hashlib.sha256(marshal.dumps(code)).hexdigest() if code else None}

    def with_methods(cls, methods):
        return {"class": binding(cls), "methods": {n: binding(getattr(cls, n, None)) for n in methods}}

    distributions = {}
    for dist_name, package in (("starlette", starlette), ("python-multipart", python_multipart)):
        dist = md.distribution(dist_name)
        distributions[dist_name] = {"distribution_version": dist.version,
                                    "import_version": getattr(package, "__version__", None),
                                    "location": str(Path(dist.locate_file("")).resolve()),
                                    **module(package)}
    getter = requests.Request._get_form
    static_methods = ("get_path", "lookup_path", "get_response", "__call__")
    form_methods = ("__init__", "parse")
    parser_links = {}
    for attr in ("FormParser", "MultiPartParser"):
        candidates = {"requests": getattr(requests, attr, None), "formparsers": getattr(formparsers, attr, None),
                      "request_method_globals": getattr(getter, "__globals__", {}).get(attr)}
        parser_links[attr] = {name: with_methods(cls, form_methods) for name, cls in candidates.items()}
        cls = candidates["request_method_globals"] or candidates["requests"] or candidates["formparsers"]
        impl = getattr(getattr(cls, "parse", None), "__globals__", {})
        parser_links[attr]["parse_globals"] = {
            k: binding(impl[k]) for k in ("multipart", "MultipartParser", "QuerystringParser", "parse_options_header")
            if k in impl}
    mounts, selected_mount = {}, None
    for route in server.routes:
        if not isinstance(route, routing.Mount) or route.path not in ("/static", "/onboarding/static"):
            continue
        chain, app, seen = [], route.app, set()
        if route.path == "/static" and getattr(app, "__self__", None) is server.served_ui and (
            getattr(app, "__func__", None) is type(server.served_ui).static
        ):
            selected_mount = binding(app)
        while app is not None and id(app) not in seen and len(chain) < 8:
            seen.add(id(app))
            methods = {name: binding(getattr(app, name, None)) for name in static_methods}
            chain.append({"class": binding(type(app)), "lookup_owner": methods["lookup_path"],
                          "mro": [binding(c) for c in type(app).__mro__[:-1]], "methods": methods})
            next_app = getattr(app, "_app", None)
            app = getattr(app, "app", None) if next_app is None else next_app
        mounts[route.path] = chain
    result.update(server=module(server), distributions=distributions, modules={m.__name__: module(m) for m in (
                      formparsers, requests, routing, staticfiles, multipart_impl)},
                  request_form=binding(getter), formparsers=parser_links,
                  form_namespace={name: binding(getattr(formparsers, name, None)) for name in (
                      "_user_safe_decode", "multipart", "parse_options_header")},
                  multipart_header={n: binding(getattr(m, "parse_options_header", None)) for n, m in (
                      ("implementation", multipart_impl), ("package", python_multipart),
                      ("requests", requests), ("formparsers", formparsers))},
                  multipart_classes={name: with_methods(getattr(multipart_impl, name, None), ("write", "_internal_write", "finalize"))
                                     for name in ("MultipartParser", "QuerystringParser")},
                  staticfiles={"symbol": with_methods(staticfiles.StaticFiles, static_methods), "mounts": mounts,
                               "selected_mount_dispatch": selected_mount},
                  route_compile=binding(routing.compile_path))
print("WITNESS " + json.dumps(result), flush=True)
'''


class Refused(RuntimeError):
    pass


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def within(path, parent):
    return Path(path).resolve().is_relative_to(Path(parent).resolve())


def text(raw):
    return raw.decode("utf-8", "replace").strip()


def note(message):
    print(f"[web-update] {message}", file=sys.stderr, flush=True)


def package_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def port_hint():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class LocalHTTP:
    def __init__(self, port, *, proxy_client=False):
        self.base = f"http://127.0.0.1:{port}"
        self.headers = FWD if proxy_client else {}
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect(),
                                                  urllib.request.HTTPCookieProcessor(self.jar))

    def call(self, method, path, *, headers=None, data=None, form=None, obj=None, timeout=30):
        if not path.startswith("/") or path.startswith("//"):
            raise Refused("witness HTTP accepts same-server paths only")
        hdr = {**self.headers, **(headers or {})}
        if form is not None:
            data = urllib.parse.urlencode(form).encode()
            hdr["Content-Type"] = "application/x-www-form-urlencoded"
        elif obj is not None:
            data = json.dumps(obj).encode()
            hdr["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=hdr)
        try:
            rsp = self.opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            rsp = exc
        with rsp:
            raw = rsp.read((8 << 20) + 1)
            if len(raw) > 8 << 20:
                raise Refused("oversize response in the disposable profile")
            return rsp.getcode(), rsp.headers, raw

    def session_present(self):
        return any(c.name == COOKIE and bool(c.value) and not c.is_expired() for c in self.jar)


def json_body(reply):
    try:
        body = json.loads(reply[2])
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def expired_cookie(headers):
    for line in headers.get_all("Set-Cookie", []):
        cookies = SimpleCookie(line)
        if COOKIE in cookies and cookies[COOKIE]["max-age"] == "0":
            return True
    return False


def upload_body(name, payload):
    boundary = "ourowitness" + uuid.uuid4().hex
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
            'Content-Type: text/plain\r\n\r\n').encode("utf-8")
    return {"Content-Type": f"multipart/form-data; boundary={boundary}"}, body + payload + f"\r\n--{boundary}--\r\n".encode()


class LoopbackModel:
    def __init__(self):
        self.requests = []
        requests = self.requests

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                path = urllib.parse.urlsplit(self.path).path
                requests.append(path)
                if path.rstrip("/").endswith("/models"):
                    payload = {"data": [{"id": "mock-model", "max_model_len": 2000000}]}
                elif path == "/props":
                    payload = {"default_generation_settings": {"n_ctx": 2000000}, "total_slots": 1}
                else:
                    self.send_error(404)
                    return
                raw = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *_args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class Witness:
    def __init__(self, args):
        self.a = args
        self.e = {"schema": SCHEMA, "adapted_from": ADAPTED_FROM, "limitations": LIMITATIONS, "checks": {}}
        self.scratch = self.proc = self.stub = self.console = self.output = None
        self.started = time.monotonic()
        self.phase = "inputs"
        self.version, before, after = LANES[args.lane]
        self.want = {"base": dict(zip(PACKAGES, before)), "head": dict(zip(PACKAGES, after))}
        self.password = "synthetic-" + uuid.uuid4().hex
        self.port = None

    def check(self, name, ok, detail=None):
        self.e["checks"][name] = bool(ok)
        if detail is not None:
            self.e.setdefault("check_details", {})[name] = detail
        if not ok:
            raise Refused(name)

    def run(self, argv, *, env=None, cwd=None, timeout=300, required=True):
        argv = [str(x) for x in argv]
        result = subprocess.run([SANDBOX, "-p", PROFILE, *argv], cwd=cwd or self.scratch / "tmp",
                                env=self.env if env is None else env, stdin=subprocess.DEVNULL,
                                capture_output=True, timeout=timeout)
        if required and result.returncode:
            raise Refused(f"{argv[:5]} exited {result.returncode}: {text(result.stderr)[-1200:]}")
        return result

    def git(self, repo, *args, **opts):
        return self.run([self.git_exe, "-C", repo, *args], env={**self.env, "GIT_OPTIONAL_LOCKS": "0"}, **opts)

    def read_git(self, repo, *args, **opts):
        return text(self.git(repo, *args, **opts).stdout)

    def python(self, *args, **opts):
        # Deliberately not -I/-s: the application's real managed user site must participate.
        return self.run([self.py, "-B", *args], **opts)

    def prepare(self):
        a = self.a
        self.check("macos_sandbox_available", sys.platform == "darwin" and os.uname().machine == "arm64"
                   and Path(SANDBOX).is_file())
        for label in ("base", "head"):
            self.check(label + "_is_hex_sha", bool(re.fullmatch(r"[0-9a-fA-F]{40}", getattr(a, label))))
        self.source = Path(a.source).resolve(strict=True)
        fixture = Path(a.fixture_root).resolve(strict=True)
        self.py = Path(a.python).absolute()  # keep the interpreter's actual launcher spelling
        py_real = self.py.resolve(strict=True)
        self.prefix = py_real.parent.parent
        self.wheels = Path(a.wheelhouse).resolve(strict=True)
        parent = Path(a.scratch_parent).resolve(strict=True)
        self.check("disposable_python_and_offline_wheels",
                   fixture.is_dir() and within(self.py, fixture) and within(self.prefix, fixture)
                   and self.prefix.name == "python-standalone" and not any(p.endswith(".app") for p in py_real.parts)
                   and py_real.is_file() and os.access(py_real, os.X_OK)
                   and self.wheels.is_dir() and within(self.wheels, fixture)
                   and any(w.is_file() for w in self.wheels.glob("*.whl")),
                   {"python": str(self.py), "prefix": str(self.prefix), "wheelhouse": str(self.wheels)})
        self.check("short_scratch_outside_checkout", parent.is_dir() and not within(parent, self.source)
                   and not within(parent, self.prefix) and not within(parent, self.wheels)
                   and not any((p / ".git").exists() for p in (parent, *parent.parents))
                   and len(os.fsencode(parent / "suw-xxxxxxxx" / "data/state/peer")) + 37 <= 96, str(parent))
        if a.json_out:
            output = Path(a.json_out).absolute()
            out_dir = output.parent.resolve(strict=True)
            self.check("output_path_is_new_and_private", within(out_dir, fixture) and not within(out_dir, self.source)
                       and not within(out_dir, self.prefix) and not within(out_dir, self.wheels)
                       and not output.exists() and not output.is_symlink(), str(output))
            self.output = out_dir / output.name
        g = a.git or shutil.which("git")
        self.check("git_binary", bool(g) and Path(g).is_file() and os.access(g, os.X_OK), g)
        self.scratch = Path(tempfile.mkdtemp(prefix="suw-", dir=parent)).resolve()
        self.repo = self.scratch / "repo"
        self.up = self.scratch / "upstream.git"
        self.data = self.scratch / "data"
        self.userbase = self.data / "state/python-userbase"
        self.port_file = self.data / "state/server_port"
        home = self.scratch / "home"
        for rel in ("home", "bin", "tmp", "checks", "browser-files", "data/user_files/Deliverables", "data/state"):
            (self.scratch / rel).mkdir(parents=True, exist_ok=True)
        self.git_exe = self.scratch / "bin/git"
        self.git_exe.symlink_to(Path(g).resolve())
        gitcfg = home / ".gitconfig"
        no_remote = str(self.scratch / "no-remote") + "/"
        no_remote = no_remote.replace("\\", "\\\\").replace('"', '\\"')
        gitcfg.write_text(
            "[user]\n name = Web Update Witness\n email = witness@qa.invalid\n"
            "[init]\n defaultBranch = ouroboros\n[core]\n fsmonitor = false\n"
            "[gc]\n auto = 0\n[maintenance]\n auto = false\n[credential]\n helper =\n"
            "[commit]\n gpgSign = false\n[tag]\n gpgSign = false\n[protocol]\n allow = never\n"
            "[protocol \"file\"]\n allow = always\n"
            + f'[url "{no_remote}"]\n' + "".join(f" insteadOf = {v}\n" for v in (
                "https://", "http://", "ssh://", "git://", "git@")), encoding="utf-8")
        self.env = {  # deliberately not os.environ.copy()
            "PATH": os.pathsep.join(map(str, (self.git_exe.parent, self.py.parent, "/usr/bin", "/bin", "/usr/sbin", "/sbin"))),
            "HOME": str(home), "TMPDIR": str(self.scratch / "tmp"), "SHELL": "/bin/sh",
            "LANG": "en_US.UTF-8", "LC_ALL": "en_US.UTF-8",
            "XDG_CONFIG_HOME": str(home / ".config"), "XDG_CACHE_HOME": str(home / ".cache"),
            "XDG_DATA_HOME": str(home / ".local/share"), "XDG_STATE_HOME": str(home / ".local/state"),
            "PYTHONUSERBASE": str(self.userbase), "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPYCACHEPREFIX": str(self.data / "state/pycache"),
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": str(gitcfg), "GIT_TERMINAL_PROMPT": "0",
            "GIT_ALLOW_PROTOCOL": "file", "GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1",
            "PIP_NO_INDEX": "1", "PIP_FIND_LINKS": self.wheels.as_uri(), "PIP_CONFIG_FILE": os.devnull,
            "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_CACHE_DIR": "1", "PIP_NO_INPUT": "1",
            "PIP_ONLY_BINARY": ":all:", "NO_PROXY": "127.0.0.1,localhost,::1",
        }
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            self.env[key] = self.env[key.lower()] = "http://127.0.0.1:9"
        self.env["no_proxy"] = self.env["NO_PROXY"]
        self.e["inputs"] = {"driver_sha256": sha_file(Path(__file__)), "lane": a.lane,
                            "fixture_root": str(fixture), "requested_base": a.base, "requested_head": a.head,
                            "source": str(self.source), "python": str(self.py), "wheelhouse": str(self.wheels),
                            "scratch": str(self.scratch), "network_profile": PROFILE, "expected": self.want}
        self.e["inputs"]["git_version"] = text(self.run([self.git_exe, "--version"]).stdout)
        note(f"scratch: {self.scratch}")
        facts = self.probe("substrate")
        self.e["interpreter"] = facts
        self.check("expected_standalone_interpreter_and_user_site",
                   facts["python"] == self.version and Path(facts["executable"]).resolve() == py_real
                   and Path(facts["prefix"]).resolve() == Path(facts["base_prefix"]).resolve() == self.prefix
                   and Path(facts["user_base"]).resolve() == self.userbase
                   and facts["user_site_enabled"] and within(facts["user_site"], self.userbase), facts)
        self.stub = LoopbackModel()
        net = ('import sys,urllib.request; o=urllib.request.build_opener(urllib.request.ProxyHandler({})); '
               'print(o.open(sys.argv[1], timeout=5).status)')
        probe = self.python("-c", net, f"http://127.0.0.1:{self.stub.port}/v1/models")
        self.check("sandboxed_interpreter_reached_local_stub", text(probe.stdout) == "200")

    def probe(self, what):
        result = self.python("-c", PROBE, what, self.repo, env=self.profile("probe") if what == "installed" else None)
        lines = [line[8:] for line in text(result.stdout).splitlines() if line.startswith("WITNESS ")]
        if len(lines) != 1:
            raise Refused("missing unique interpreter probe record")
        return json.loads(lines[0])

    def profile(self, label):
        root = self.scratch if label == "live" else self.scratch / "import-profile"
        data = self.data if label == "live" else root / "data"
        (data / "user_files/Deliverables").mkdir(parents=True, exist_ok=True)
        (data / "state").mkdir(exist_ok=True)
        return {**self.env, "OUROBOROS_APP_ROOT": str(root), "OUROBOROS_REPO_DIR": str(self.repo),
                "OUROBOROS_DATA_DIR": str(data), "OUROBOROS_SETTINGS_PATH": str(data / "settings.json"),
                "OUROBOROS_PID_FILE": str(root / "ouroboros.pid"),
                "OUROBOROS_PORT_FILE": str(data / "state/server_port"),
                "OUROBOROS_FILE_BROWSER_DEFAULT": str(self.scratch / "browser-files"),
                "OUROBOROS_USER_FILES_ROOT": str(data / "user_files"),
                "OUROBOROS_DELIVERABLES_ROOT": str(data / "user_files/Deliverables")}

    def make_local_feed(self):
        source = self.source
        self.base, self.head = self.a.base, self.a.head
        self.up = source
        self.check("bare_owned_feed_without_alternates", source.name == "upstream.git"
                   and within(source, self.a.fixture_root)
                   and not (source / "objects/info/alternates").exists()
                   and self.read_git(source, "rev-parse", "--is-bare-repository") == "true")
        details = self.read_git(source, "rev-parse", "refs/heads/witness-base", "refs/heads/ouroboros",
                                self.base + "^{tree}", self.head + "^{tree}").splitlines()
        self.check("pinned_feed_refs_and_parent", details[:2] == [self.base, self.head]
                   and self.read_git(source, "rev-parse", self.head + "^") == self.base)
        base_tree, head_tree = details[2:]
        self.check("bounded_feed_ancestry", (source / "shallow").read_text(encoding="ascii").splitlines() == [self.base]
                   and set(self.read_git(source, "rev-list", "--all", "--max-count=3").splitlines()) == {self.head, self.base})
        manifest = {"identity": "exact_git_objects_shallow_at_base", "base_tree": base_tree, "head_tree": head_tree}
        self.locks = {}
        self.e["source"] = {"base": self.base, "head": self.head, "locks": {}, "feed": manifest}
        for label, commit in (("base", self.base), ("head", self.head)):
            raw = self.git(source, "cat-file", "blob", f"{commit}:{LOCK}").stdout
            path = self.scratch / "checks" / f"{label}.lock"
            path.write_bytes(raw)
            self.locks[label] = path
            self.e["source"]["locks"][label] = {"sha256": digest(raw), "pins": [
                line for line in text(raw).splitlines() if re.match(r"^(starlette|python-multipart)\s*==", line)]}
        self.check("lock_changed", self.locks["base"].read_bytes() != self.locks["head"].read_bytes())
        self.repo.mkdir()
        self.git(self.repo, "init", "-q", "-b", "ouroboros")
        self.git(self.repo, "remote", "add", "managed", str(self.up))
        self.git(self.repo, "fetch", "-q", "--depth=1", "managed",
                 "+refs/heads/witness-base:refs/remotes/managed/ouroboros", timeout=180)
        self.git(self.repo, "checkout", "-q", "-B", "ouroboros", "managed/ouroboros", timeout=180)
        self.git(self.repo, "branch", "--set-upstream-to=managed/ouroboros", "ouroboros", timeout=20)
        self.git(self.repo, "symbolic-ref", "refs/remotes/managed/HEAD", "refs/remotes/managed/ouroboros", timeout=20)
        (self.repo / ".git/ouroboros-managed.json").write_text(json.dumps({
            "managed_remote_name": "managed", "managed_remote_url": str(self.up),
            "managed_remote_branch": "ouroboros", "managed_local_branch": "ouroboros"}), encoding="utf-8")
        self.check("clone_at_base_without_head_object", self.read_git(self.repo, "rev-parse", "HEAD", "HEAD^{tree}").splitlines() == [self.base, base_tree]
                   and self.read_git(self.repo, "symbolic-ref", "--short", "HEAD") == "ouroboros"
                   and not self.read_git(self.repo, "status", "--porcelain", "--untracked-files=all")
                   and self.git(self.repo, "cat-file", "-e", self.head + "^{commit}", required=False).returncode != 0)

    def pip_plan(self, phase, lock):
        plan_path = self.scratch / "checks" / f"pip-{phase}.json"
        self.python("-m", "pip", "install", "--user", "--dry-run", "--quiet", "--report", plan_path, "-r", self.locks[lock])
        planned = {}
        rows = json.loads(plan_path.read_text(encoding="utf-8"))["install"]
        for row in rows:
            info, meta = row["download_info"], row["metadata"]
            url = urllib.parse.urlparse(info["url"])
            wheel = Path(urllib.parse.unquote(url.path))
            sums = info.get("archive_info", {})
            reported = (sums.get("hashes") or {}).get("sha256") or str(sums.get("hash", "")).removeprefix("sha256=")
            self.check(f"{phase}_local_wheel_{package_name(meta['name'])}", url.scheme == "file" and not url.netloc
                       and wheel.suffix == ".whl" and wheel.is_file() and within(wheel, self.wheels)
                       and sha_file(wheel) == reported, {"wheel": wheel.name, "sha256": reported})
            planned[package_name(meta["name"])] = meta["version"]
        self.e.setdefault("pip_plans", {})[phase] = planned
        return planned

    def snapshot(self, label):
        info = self.probe("installed")
        self.e.setdefault("bindings", {})[label] = info
        for name, expected in self.want[label].items():
            got = info["distributions"][name]
            location, loaded = Path(got["location"]), Path(got["file"])
            same_site = within(loaded, location) and (within(location, self.userbase) or within(location, self.prefix))
            expected_site = self.userbase if expected != self.want["base"][name] else self.prefix
            self.check(f"{label}_{name}_loaded_from_fixture", got["import_version"] == got["distribution_version"] == expected
                       and same_site and within(location, expected_site), got)
        self.check(label + "_candidate_module", Path(info["server"]["file"]) == self.repo / "server.py")
        self.check(label + "_parser_bindings_observed", info["request_form"] is not None and all(
            row["requests"]["class"] or row["request_method_globals"]["class"]
            for row in info["formparsers"].values()))
        # The selected file instance is allocated after UI selection during
        # startup; this pre-import names the bound dispatch. The live HTTP
        # walk is the independent byte/MIME check of both actual mounts.
        mounts = info["staticfiles"]["mounts"]
        selected = info["staticfiles"]["selected_mount_dispatch"]
        self.check(label + "_static_mount_bindings_observed", bool(selected and selected["file"] == str(
            self.repo / "ouroboros/server_web.py")) and any(stage["lookup_owner"] for stage in mounts.get("/onboarding/static", [])),
            {"selected_dispatch": selected})
        pi = self.python("-m", "pip", "check", required=False)
        self.e.setdefault("pip_checks", {})[label] = {"rc": pi.returncode, "lines": text(pi.stdout).splitlines()}
        listing = self.python("-m", "pip", "list", "--format=json")
        return {package_name(r["name"]): r["version"] for r in json.loads(listing.stdout)}

    def bootstrap_packages(self):
        # Seed the disposable prefix as the installer does. Runtime sync must use the separate user site.
        self.pip_plan("unseeded_base", "base")
        self.python("-m", "pip", "install", "--quiet", "-r", self.locks["base"])
        self.check("unmodified_managed_user_site_before_update", not (self.userbase / "lib").exists())
        self.check("base_lock_satisfied", not self.pip_plan("seeded_base", "base"))
        self.before = self.snapshot("base")
        self.planned = self.pip_plan("proposed_head", "head")
        wanted_delta = {p: self.want["head"][p] for p in PACKAGES if self.want["base"][p] != self.want["head"][p]}
        self.check("planned_starlette_and_multipart_delta", {p: self.planned[p] for p in PACKAGES if p in self.planned}
                   == wanted_delta, {"wanted": wanted_delta, "all_planned": self.planned})

    def boot(self):
        slot_keys = {"OUROBOROS_MODEL_SAFETY_RECHECK", "OUROBOROS_MODEL_HEAVY"}
        for rev in (self.base, self.head):
            blob = self.git(self.source, "cat-file", "blob", f"{rev}:ouroboros/provider_models.py").stdout
            for node in ast.parse(blob).body:
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if any(isinstance(t, ast.Name) and t.id in ("ACTIVE_MODEL_SETTING_KEYS", "LEGACY_MODEL_SETTING_KEYS") for t in targets):
                        slot_keys.update(ast.literal_eval(node.value))
        main_port, service_port = port_hint(), port_hint()
        while main_port == service_port:
            service_port = port_hint()
        settings = dict.fromkeys(slot_keys, "")
        settings.update({"OUROBOROS_SAFETY_MODE": "off", "OUROBOROS_CONTEXT_MODE": "low", "OUROBOROS_RUNTIME_MODE": "light",
                         "OUROBOROS_TASK_REVIEW_MODE": "off", "OUROBOROS_POST_TASK_EVOLUTION": "false",
                         "OUROBOROS_MAX_WORKERS": 2, "TOTAL_BUDGET": 10.0, "OUROBOROS_PER_TASK_COST_USD": 10.0,
                         "OPENAI_COMPATIBLE_BASE_URL": f"http://127.0.0.1:{self.stub.port}/v1",
                         "OPENAI_COMPATIBLE_API_KEY": "synthetic-stub-key", "OUROBOROS_STARTER_SKILLS": "[]",
                         "OUROBOROS_SUBAGENTS": json.dumps({"enabled": False, "items": []}),
                         "OUROBOROS_MODEL": STUB_MODEL, "OUROBOROS_MODEL_LIGHT": STUB_MODEL,
                         "OUROBOROS_UPDATE_CHANNEL": "development", "OUROBOROS_SERVER_HOST": "127.0.0.1",
                         "OUROBOROS_SERVER_PORT": main_port, "OUROBOROS_HOST_SERVICE_PORT": service_port})
        (self.data / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
        env = {**self.profile("live"), "OUROBOROS_SERVER_HOST": "127.0.0.1", "FORWARDED_ALLOW_IPS": "127.0.0.1",
               "OUROBOROS_SERVER_PORT": str(main_port), "OUROBOROS_HOST_SERVICE_PORT": str(service_port),
               "OUROBOROS_NETWORK_PASSWORD": self.password}
        self.console = (self.scratch / "server-console.log").open("ab")
        self.proc = subprocess.Popen([SANDBOX, "-p", PROFILE, str(self.py), "server.py"], cwd=self.repo, env=env,
                                     stdin=subprocess.DEVNULL, stdout=self.console, stderr=subprocess.STDOUT)
        self.e["owned_backend_pid"] = self.proc.pid
        self.wait_ready(self.base, self.a.boot_timeout)
        self.check("dependency_sync_at_base_boot", any(r.get("type") == "deps_sync_ok"
                   and r.get("reason") == "bootstrap_local_dev" for r in self.rows()))

    def rows(self):
        log = self.data / "logs/supervisor.jsonl"
        try:
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        except FileNotFoundError:
            return []
        rows = []
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                row = None  # keep ordinals through a partial line
            rows.append(row if isinstance(row, dict) else {})
        return rows

    def ready(self, revision):
        if self.proc.poll() is not None:
            return False
        try:
            # server.py writes this per-profile file only after binding its own listener.
            n = int(self.port_file.read_text(encoding="utf-8").strip())
            if not (1 <= n <= 65535) or n == self.stub.port:
                return False
            state = json_body(LocalHTTP(n).call("GET", "/api/state", timeout=6))
        except (OSError, ValueError):
            return False
        served = str(state.get("sha") or "")
        self.e["last_ready_observation"] = {"port": n, "sha": served, "supervisor_ready": state.get("supervisor_ready"),
                                            "workers_total": state.get("workers_total"), "served_ui": state.get("served_ui")}
        ready = (len(served) >= 7 and revision.startswith(served) and state.get("supervisor_ready") is True
                 and isinstance(state.get("workers_total"), int) and state["workers_total"] > 0)
        if ready:
            self.port = n
        return ready

    def wait_ready(self, revision, timeout):
        deadline = time.monotonic() + timeout
        while self.proc.poll() is None and time.monotonic() < deadline:
            if self.ready(revision):
                self.check("server_ready_for_" + revision[:12], True, self.e["last_ready_observation"])
                return
            time.sleep(0.5)
        self.check("server_ready_for_" + revision[:12], False, {"exit": self.proc.poll(),
                   "last": self.e.get("last_ready_observation")})

    def smoke(self, label, rev):
        client = LocalHTTP(self.port, proxy_client=True)
        steps = self.e.setdefault("http", {}).setdefault(label, {})
        prefix = label + "_http_"

        def status(name, reply, expected):
            steps[name] = {"status": reply[0]}
            self.check(prefix + name, reply[0] == expected, steps[name])
            return reply

        status("health", client.call("GET", "/api/health"), 200)
        status("anonymous", client.call("GET", "/api/contract"), 401)
        form_page = status("login_page", client.call("GET", "/auth/login?builtin=1&next=%2F"), 200)
        self.check(prefix + "login_page_is_form", b'action="/auth/login"' in form_page[2])
        status("wrong_password", client.call("POST", "/auth/login", form={"password": "wrong-synthetic", "next": "/"}), 401)
        self.check(prefix + "no_cookie_for_wrong_password", not client.session_present())
        login = status("login_form", client.call("POST", "/auth/login", form={"password": self.password, "next": "/"}), 303)
        self.check(prefix + "login_sets_cookie_and_returns_to_app", login[1].get("Location") == "/" and client.session_present())
        status("authenticated", client.call("GET", "/api/contract"), 200)
        status("index", client.call("GET", "/?builtin=1"), 200)
        asset = self.git(self.repo, "cat-file", "blob", f"{rev}:web/{ASSET}").stdout
        for mount, key in (("/static", "static"), ("/onboarding/static", "onboarding_static")):
            file = status(key, client.call("GET", f"{mount}/{ASSET}"), 200)
            steps[key].update(name=ASSET, bytes=len(file[2]), sha256=digest(file[2]), expected_sha256=digest(asset),
                              media_type=file[1].get_content_type())
            self.check(prefix + key + "_type_and_bytes", bool(asset) and file[1].get_content_type() == "text/css"
                       and file[2] == asset, steps[key])
        filename = f"café-{label}.txt"
        payload = f"Ouroboros Update witness ({label})\nOrdinary file with café in its name.\n".encode("utf-8")
        hdr, data = upload_body(filename, payload)
        reply = status("upload", client.call("POST", "/api/chat/upload", headers=hdr, data=data), 200)
        up = json_body(reply)
        stored_name = str(up.get("filename") or "")
        stored = Path(up["path"]) if isinstance(up.get("path"), str) else None
        owned_file = stored is not None and stored.is_file() and not stored.is_symlink() and (
            stored.resolve().parent == (self.data / "uploads").resolve()) and within(stored, self.data)
        safe_id = bool(re.fullmatch(r"[0-9a-f]{32}_" + re.escape(filename), stored_name))
        steps["upload"].update(name=up.get("display_name"), stored_name=stored_name, size=up.get("size"),
                               sha256=up.get("sha256"), synthesized_file_confined=owned_file)
        self.check(prefix + "upload_name_and_bytes", up.get("ok") is True and safe_id and owned_file
                   and stored.name == stored_name and up.get("display_name") == filename and up.get("size") == len(payload)
                   and up.get("sha256") == digest(payload) and stored.read_bytes() == payload, steps["upload"])
        delete = status("delete_synthetic_upload", client.call("DELETE", "/api/chat/upload", obj={"filename": stored_name}), 200)
        self.check(prefix + "delete_removed_exact_upload", json_body(delete).get("ok") is True and not stored.exists())
        files_reply = status("files_upload", client.call("POST", "/api/files/upload", headers=hdr, data=data), 200)
        files = json_body(files_reply)
        local = self.scratch / "browser-files" / filename
        self.check(prefix + "files_upload_name_and_bytes", files.get("ok") is True and files.get("name") == filename
                   and files.get("path") == filename and files.get("size") == len(payload)
                   and not local.is_symlink() and local.is_file() and local.read_bytes() == payload,
                   {"expected": filename, "response": files, "expected_sha256": digest(payload)})
        downloaded = status("files_download", client.call("GET", "/api/files/download?" + urllib.parse.urlencode({"path": filename})), 200)
        self.check(prefix + "files_download_exact_bytes", downloaded[2] == payload, {"sha256": digest(downloaded[2])})
        logout = status("logout", client.call("POST", "/auth/logout", form={"next": "/"}), 303)
        self.check(prefix + "logout_expires_cookie", logout[1].get("Location") == "/" and expired_cookie(logout[1])
                   and not client.session_present())
        status("after_logout", client.call("GET", "/api/contract"), 401)
        js = status("login_json", client.call("POST", "/auth/login", obj={"password": self.password, "next": "/"}), 200)
        self.check(prefix + "json_login_sets_cookie", json_body(js).get("ok") is True and client.session_present())
        status("after_json_login", client.call("GET", "/api/contract"), 200)

    def apply_update(self):
        self.check("base_owns_ready_listener_before_preflight", self.ready(self.base), self.e.get("last_ready_observation"))
        listen_before = self.listener_stamp()
        local = LocalHTTP(self.port)
        pre = local.call("POST", "/api/update/preflight", obj={}, timeout=300)
        plan = json_body(pre).get("merge_plan") or {}
        self.e["preflight"] = {"status": pre[0], "plan": plan}
        self.check("preflight_exact_clean_range", pre[0] == 200 and plan.get("available") is True and plan.get("kind") == "clean"
                   and plan.get("base_sha") == self.base and plan.get("target_sha") == self.head
                   and plan.get("local_dirty_count") == 0)
        self.check("preflight_fetched_exact_head", self.read_git(self.repo, "rev-parse", "refs/remotes/managed/ouroboros") == self.head)
        mark = len(self.rows())
        self.e["apply_first_log_ordinal"] = mark
        # Exactly one Apply of this pair. A transport timeout stays ambiguous, never retried.
        apply = local.call("POST", "/api/update/apply", timeout=600,
                           obj={"strategy": "auto_merge", "expected_base_sha": self.base, "expected_target_sha": self.head})
        receipt = json_body(apply)
        self.e["apply"] = {"status": apply[0], "body": receipt}
        self.check("apply_acknowledged_restart", apply[0] == 200 and receipt.get("status") == "ok" and receipt.get("restarting") is True)
        deadline = time.monotonic() + self.a.update_timeout
        tx, intent = (self.repo / ".git" / f"ouroboros-update-{name}.json" for name in ("tx", "intent"))
        outcome, evidence = False, {}
        while True:
            fresh = self.rows()[mark:]
            sync = [i for i, r in enumerate(fresh, mark) if r.get("type") == "deps_sync_ok"
                    and r.get("reason") == "managed_update_pre_restart"]
            finalize = [i for i, r in enumerate(fresh, mark) if r.get("type") == "managed_update_finalized"
                        and r.get("head") == self.head]
            errors = [{k: r.get(k) for k in ("type", "reason", "head", "error")} for r in fresh
                      if r.get("type") == "deps_sync_error" or (str(r.get("type") or "").startswith("managed_update_")
                         and re.search(r"failed|rollback|rolled_back|corrupt|blocked|abandoned|unverified", r["type"]))]
            markers = {"transaction_present": tx.exists(), "intent_present": intent.exists()}
            listen_after = self.listener_stamp()
            evidence = {"pid": self.proc.pid, "direct_child_exit": self.proc.poll(), "pre_restart_sync": sync,
                        "finalized_on_head": finalize, **markers, "failure_rows": errors,
                        "listener_receipt_before": listen_before, "listener_receipt_after": listen_after}
            if errors or self.proc.poll() is not None or time.monotonic() >= deadline:
                break
            if (sync and finalize and sync[0] < finalize[0] and not any(markers.values()) and listen_before
                    and listen_after and listen_before != listen_after and self.ready(self.head)):
                outcome = True
                break
            time.sleep(0.5)
        console = self.scratch / "server-console.log"
        starts = console.read_bytes().count(BOOT_MARK)
        evidence["boot_lines"] = starts
        evidence["mode"] = "same_popen_reexec" if outcome and starts >= 2 else "unconfirmed"
        self.e["restart"] = evidence
        self.check("reexec_with_dependency_sync_and_finalization", outcome and starts >= 2, evidence)
        reply = LocalHTTP(self.port).call("GET", "/api/update/status")
        self.e["update_status_after"] = {"status": reply[0], "body": json_body(reply)}
        self.check("update_status_read_after_reexec", reply[0] == 200 and bool(json_body(reply)))

    def listener_stamp(self):
        try:
            st = self.port_file.stat()
        except FileNotFoundError:
            return None
        return {"inode": st.st_ino, "mtime_ns": st.st_mtime_ns}

    def after_checks(self):
        state = {"head": self.read_git(self.repo, "rev-parse", "HEAD"),
                 "tree": self.read_git(self.repo, "rev-parse", "HEAD^{tree}"),
                 "expected_tree": self.read_git(self.source, "rev-parse", self.head + "^{tree}"),
                 "branch": self.read_git(self.repo, "symbolic-ref", "--short", "HEAD"),
                 "porcelain": self.read_git(self.repo, "status", "--porcelain", "--untracked-files=all"),
                 "remote": self.read_git(self.repo, "remote", "get-url", "managed"),
                 "lock_sha256": sha_file(self.repo / LOCK)}
        self.e["checkout_after"] = state
        self.check("exact_clean_head_and_local_remote", state["head"] == self.head and state["tree"] == state["expected_tree"]
                   and state["branch"] == "ouroboros" and not state["porcelain"] and state["remote"] == str(self.up)
                   and state["lock_sha256"] == self.e["source"]["locks"]["head"]["sha256"], state)
        after = self.snapshot("head")
        delta = {p: after.get(p) for p in self.before.keys() | after.keys() if self.before.get(p) != after.get(p)}
        self.e["package_delta"] = delta
        self.check("observed_package_delta_matches_plan", delta == self.planned, {"actual": delta, "planned": self.planned})
        self.check("head_lock_satisfied", not self.pip_plan("final_head", "head"))
        before_check, after_check = (self.e["pip_checks"][name] for name in ("base", "head"))
        self.check("pip_check_no_new_problem", after_check["rc"] == 0 or (
            before_check["rc"] == after_check["rc"] and bool(after_check["lines"])
            and set(after_check["lines"]) <= set(before_check["lines"])), after_check)
        b, h = (self.e["bindings"][k] for k in ("base", "head"))
        self.e["binding_changes_observed"] = {k: b[k] != h[k] for k in (
            "request_form", "formparsers", "form_namespace", "multipart_header", "multipart_classes",
            "staticfiles", "route_compile")}

    def execute(self):
        for phase, step in (("isolation", self.prepare), ("local_feed", self.make_local_feed),
                            ("baseline_packages", self.bootstrap_packages), ("base_boot", self.boot),
                            ("base_http", lambda: self.smoke("base", self.base)), ("update", self.apply_update),
                            ("head_http", lambda: self.smoke("head", self.head)), ("head_readback", self.after_checks)):
            self.phase = phase
            note(phase)
            step()
        self.phase = "complete"

    def finish(self, error):
        cleanup = self.e.setdefault("cleanup", {})
        try:
            if self.proc is not None:
                cleanup["forced"] = False
                if self.proc.poll() is None:
                    self.proc.terminate()  # no PGID, no PID discovery, no unrelated listener signals
                    try:
                        self.proc.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        cleanup["forced"] = True
                        self.proc.kill()
                        self.proc.wait(timeout=15)
                cleanup["direct_child_exit"] = self.proc.returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            cleanup["stop_error"] = str(exc)
        finally:
            if self.console is not None:
                self.console.close()
            if self.stub is not None:
                self.stub.close()
                self.e["stub_requests"] = list(self.stub.requests)
        if cleanup.get("forced") or cleanup.get("stop_error") or (self.phase == "complete" and cleanup.get("direct_child_exit") not in (0, 143)):
            error = error or "ordinary stop of the owned backend was not confirmed"
        self.e.update(verdict="pass" if self.phase == "complete" and error is None else "fail",
                      phase=self.phase, error=error, failed_checks=[key for key, ok in self.e["checks"].items() if not ok],
                      elapsed_seconds=round(time.monotonic() - self.started, 2))
        body = json.dumps(self.e, indent=2, ensure_ascii=False) + "\n"
        print(body, end="", flush=True)
        if self.scratch is not None:
            with (self.scratch / "witness.json").open("x", encoding="utf-8") as out:
                out.write(body)
        if self.output is not None:
            fd = os.open(self.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                out.write(body)
        return 0 if self.e["verdict"] == "pass" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, kwargs in (
        ("source", {"help": "bare two-commit upstream.git inside fixture-root"}), ("base", {"help": "pinned BASE commit"}),
        ("head", {"help": "candidate commit; must descend from BASE"}), ("lane", {"choices": LANES}),
        ("python", {"help": "disposable standalone executable within fixture-root"}),
        ("fixture-root", {"help": "task-owned root containing the interpreter and wheelhouse"}),
        ("wheelhouse", {"help": "local directory of reviewed wheels for both locks"}),
        ("scratch-parent", {"help": "existing short task-owned directory outside Git"}),
    ):
        parser.add_argument("--" + flag, required=True, **kwargs)
    parser.add_argument("--git", default="")
    parser.add_argument("--json-out", default="", help="new evidence path inside fixture-root")
    parser.add_argument("--boot-timeout", type=int, default=300)
    parser.add_argument("--update-timeout", type=int, default=900)
    witness = Witness(parser.parse_args())
    try:
        witness.execute()
        error = None
    except KeyboardInterrupt:
        error = "interrupted"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:1500]
    if error is not None:
        note(f"{witness.phase}: {error}")
    try:
        return witness.finish(error)
    except OSError as exc:
        note(f"evidence/cleanup error; see stdout and scratch: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
