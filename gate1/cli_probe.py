#!/usr/bin/env python3
"""Gate 1 stand-in for the `ouroboros` CLI, reached through the installed .cmd shims in an SSH session.

It prints one JSON line (ASCII, > 2 KB) describing what it received: argv, the stdin bytes and whether
EOF arrived, its own token (user, owner, integrity, elevation), an allowlist of environment values
(never the whole environment), its parent chain and code pages.

Probe options (anywhere in argv; they are part of the argv it reports):
  --probe-exit N       exit with N after printing (stderr gets one line when N != 0)
  --probe-sleep S      do not read stdin; sleep S seconds first (a busy one-shot child)
  --probe-pidfile F    write {"pid", "creation_filetime"} to F before anything else
  --probe-write p8     P8: create files under %LOCALAPPDATA%\\Ouroboros (see p8_write)
  --probe-utf8-out     print the JSON as UTF-8 with a Cyrillic field instead of ASCII
  --probe-identity     P3: resolve the data root and the main port file as the product does and run its
                       "is this my main server" checks against whatever answers there (identity_check)
  --probe-out F        also write the JSON line to F (for runs whose stdout nobody captures)
  --probe-text-stdout  print through the text layer (sys.stdout, its own encoding) with a Cyrillic field, and
                       report that encoding, UTF-8 mode and the Python variables a launcher sets (P14 / PLAN P10)
stdin is read (until EOF or 8 s) only when `--stdin-json` is present. The administrator checks of P12
(CheckTokenMembership, IsUserAnAdmin, token groups) are always reported.
"""
import hashlib
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # g1win.py lives next to this file

try:
    import g1win
except Exception as e:  # the report says why the Win32 facts are missing
    g1win = None
    G1WIN_ERROR = f"{type(e).__name__}: {e}"
else:
    G1WIN_ERROR = None

ENV_ALLOWLIST = ("PATH", "LOCALAPPDATA", "APPDATA", "USERPROFILE", "USERNAME", "USERDOMAIN", "SystemRoot", "ComSpec")
# Fixed names that a launcher (packaging/cli/ouroboros.cmd) sets; values carry no secret. No prefix matching.
PY_ENV_ALLOWLIST = ("PYTHONUTF8", "PYTHONIOENCODING", "PYTHONPYCACHEPREFIX", "PYTHONDONTWRITEBYTECODE",
                    "OUROBOROS_PACKAGED_BUNDLE_ROOT")
TEXT_LABEL = "Мультибрейн ✓ проверка"
PAD = ("gate1-cli-pad-0123456789abcdef-" * 100)[:2600]
STDIN_DEADLINE_S = 8.0
T0 = time.monotonic()


def env_allowlist() -> dict:
    out = {k: os.environ.get(k) for k in ENV_ALLOWLIST}
    out["PSModulePath_present"] = "PSModulePath" in os.environ
    return out


def opt(argv: list, name: str, default=None):
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv):
            return argv[i + 1]
    return default


def read_stdin(deadline_s: float):
    chunks, state = [], {"eof": False, "error": None, "first_byte_ms": None, "eof_ms": None}

    def pump():
        try:
            fd = sys.stdin.fileno() if sys.stdin is not None else None
            if fd is None:
                state["error"] = "no stdin handle"
                return
            while True:
                data = os.read(fd, 65536)
                if not data:
                    state["eof"] = True
                    state["eof_ms"] = round((time.monotonic() - T0) * 1000, 1)
                    return
                if state["first_byte_ms"] is None:
                    state["first_byte_ms"] = round((time.monotonic() - T0) * 1000, 1)
                chunks.append(data)
        except Exception as e:
            state["error"] = f"{type(e).__name__}: {e}"

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    t.join(deadline_s)
    data = b"".join(list(chunks))
    state["timed_out"] = t.is_alive()
    return data, state


def canonical_sha(obj) -> str:
    """SHA-256 of the parsed JSON value in one canonical spelling: equal for equal values, whatever the
    transport did to whitespace, line endings or a BOM."""
    text = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def stdin_facts(data: bytes, state: dict) -> dict:
    out = dict(state, length=len(data), sha256=hashlib.sha256(data).hexdigest(),
               head_hex=data[:48].hex(), tail_hex=data[-16:].hex(), bom=data.startswith(b"\xef\xbb\xbf"))
    try:
        text = data.decode("utf-8")
        out["utf8_ok"] = True
        try:
            out["parsed_sha"] = canonical_sha(json.loads(text))
            out["json_ok"] = True
        except ValueError as e:
            out["json_ok"] = False
            out["json_error"] = str(e)[:200]
            try:  # what a reader that accepts a BOM (utf-8-sig) would have got
                out["parsed_sha_utf8_sig"] = canonical_sha(json.loads(data.decode("utf-8-sig")))
            except (ValueError, UnicodeDecodeError):
                pass
    except UnicodeDecodeError as e:
        out["utf8_ok"] = False
        out["utf8_error"] = str(e)[:200]
    return out


def http_health(port: int, timeout: float = 3.0) -> dict:
    """GET /api/health on 127.0.0.1:port, the request every `ouroboros` CLI command sends first
    (cli._client); also which PID accepted the connection (one combined table read)."""
    import socket
    t0 = time.monotonic()
    out = {"port": port}
    try:
        s = socket.create_connection(("127.0.0.1", int(port)), timeout=timeout)
    except OSError as e:
        out.update(connected=False, error=f"{type(e).__name__}: {e}")
        return out
    out["connected"] = True
    try:
        local = s.getsockname()[1]
        if g1win is not None:
            try:
                row = g1win.find_row(g1win.tcp_snapshot(), "ESTABLISHED", lport=int(port), rport=local,
                                     raddr="127.0.0.1")
                out["accepted_by_pid"] = row["pid"] if row else None
            except Exception as e:
                out["accepted_by_error"] = f"{type(e).__name__}: {e}"
        s.sendall(b"GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        s.settimeout(timeout)
        data = b""
        while len(data) < 65536:
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
        head, _, body = data.partition(b"\r\n\r\n")
        parts = head.split(b" ", 2)
        out["status"] = int(parts[1]) if head.startswith(b"HTTP/") and len(parts) > 1 and parts[1].isdigit() else None
        try:
            out["json"] = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            out["body_head"] = body[:60].decode("latin-1")
    except OSError as e:
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        s.close()
    out["ms"] = round((time.monotonic() - t0) * 1000, 1)
    return out


def serves_data_root(port: int, roots: dict) -> dict:
    """server_process.serves_data_root -> runtime_service_identity, for a main server: a binding in
    <data>/state/server_port.bindings.json with this port, a host that reaches 127.0.0.1, a live PID and
    an equal Windows creation time prove "main"; an unreadable identity is "unknown"; no binding for the
    port but the port file naming it is "unknown" (the optional launcher record is not emulated)."""
    out = {"emulates": "ouroboros/server_process.serves_data_root (main server, Windows fingerprint)"}
    try:
        with open(roots["bindings_file"], encoding="utf-8") as f:
            bindings = json.load(f)
        out["bindings"] = "read"
    except FileNotFoundError:
        bindings, out["bindings"] = {}, "missing"
    except (OSError, ValueError) as e:
        bindings, out["bindings"] = {}, f"unreadable: {type(e).__name__}: {e}"[:200]
    for kind, b in (bindings.items() if isinstance(bindings, dict) else []):
        if not isinstance(b, dict) or b.get("port") != int(port):
            continue
        host = str(b.get("host") or "")
        if host not in ("127.0.0.1", "0.0.0.0", "::"):
            continue
        pid = int(b.get("pid") or 0)
        recorded = (b.get("fingerprint") or {}).get("creation_time")
        out.update(kind=kind, pid=pid, host=host, birth_recorded=recorded)
        facts = g1win.process_facts(pid, token=True) if g1win else {"open": "g1win unavailable"}
        out["open"] = facts.get("open")
        out["server_token_user"] = (facts.get("token") or {}).get("user_sid")
        out["server_integrity"] = (facts.get("token") or {}).get("integrity")
        if facts.get("open") != "ok" or not facts.get("creation_filetime"):
            out.update(identity="unknown", why="the binding's process cannot be opened: " + str(facts.get("open")))
            return out
        seen = str(facts["creation_filetime"])
        out["birth_seen"] = seen
        out.update(identity=kind if seen == str(recorded) else "unknown",
                   why="" if seen == str(recorded) else "creation time differs from the binding")
        return out
    try:
        main_port = int(open(roots["port_file"], encoding="utf-8").read().strip())
    except (OSError, ValueError):
        main_port = None
    out.update(identity="unknown" if main_port == int(port) else "",
               why="no binding names this port" + ("; the port file does (unverified)" if main_port == int(port)
                                                    else ""))
    return out


def identity_check() -> dict:
    """P3: what a CLI command in this session would reach and whether the product would call it ours."""
    roots = g1win.product_roots() if g1win else {"error": G1WIN_ERROR}
    out = {"roots": roots, "steps": []}
    if g1win is None:
        out["verdict"] = "g1win unavailable"
        return out
    for key in ("data_root", "port_file", "bindings_file"):
        path = roots[key]
        try:
            exists = os.path.exists(path)
        except OSError:
            exists = None
        item = {"path": path, "exists": exists}
        if exists:
            sec = g1win.file_security(path)
            item.update({k: sec.get(k) for k in ("owner", "owner_sid", "label", "error") if k in sec})
        out[key + "_facts"] = item
    try:
        port = int(open(roots["port_file"], encoding="utf-8").read().strip())
        out["port"] = port
    except FileNotFoundError:
        out["verdict"] = "no port file (no main server has run for this data root)"
        return out
    except PermissionError as e:
        out["verdict"] = f"port file not readable: {e}"[:300]
        return out
    except (OSError, ValueError) as e:
        out["verdict"] = f"port file unusable: {type(e).__name__}: {e}"[:300]
        return out
    out["health"] = http_health(port)
    out["serves_data_root"] = serves_data_root(port, roots)
    body = out["health"].get("json") if isinstance(out["health"].get("json"), dict) else {}
    same_root = bool(body.get("data_root")) and os.path.normcase(os.path.abspath(body["data_root"])) == \
        os.path.normcase(os.path.abspath(roots["data_root"]))
    out["health_names_this_data_root"] = same_root
    if not out["health"].get("connected"):
        out["verdict"] = "nothing answers on the port file's port"
    elif out["serves_data_root"].get("identity") == "main":
        out["verdict"] = "main (identity proven)"
    else:
        out["verdict"] = ("answers but identity not proven: " + str(out["serves_data_root"].get("why"))
                          + ("; the answer is not this data root's server" if not same_root else ""))
    return out


def p8_write() -> dict:
    """P8: what an elevated SSH session leaves behind in the user's profile.
    - new directory %LOCALAPPDATA%\\Ouroboros\\gate1-p8 with three new files;
    - atomic replacement (temp file + os.replace) of gate1-p8-medium\\medium-overwritten.json, a file
      that a medium-integrity process of the same account created beforehand;
    - security (owner, label) of all of them and of the shim's pycache directory."""
    base = os.path.join(os.environ.get("LOCALAPPDATA") or "", "Ouroboros")
    out, new_dir = {"base": base}, os.path.join(base, "gate1-p8")
    try:
        os.makedirs(new_dir, exist_ok=True)
        for name in ("ssh-new-read.json", "ssh-new-replace.json", "ssh-new-delete.json"):
            path = os.path.join(new_dir, name)
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"written_by": "ssh-session", "pid": os.getpid(), "name": name}))
            out[name] = path
    except OSError as e:
        out["new_error"] = f"{type(e).__name__}: {e}"
    target = os.path.join(base, "gate1-p8-medium", "medium-overwritten.json")
    try:
        tmp = target + ".tmp-ssh"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps({"written_by": "ssh-session-replace", "pid": os.getpid()}))
        os.replace(tmp, target)
        out["replaced_medium_file"] = target
    except OSError as e:
        out["replace_error"] = f"{type(e).__name__}: {e}"
    if g1win is not None:
        sec = {}
        for path in (new_dir, os.path.join(new_dir, "ssh-new-read.json"), target,
                     os.path.join(base, "pycache.noindex")):
            sec[path] = g1win.file_security(path) if os.path.exists(path) else "missing"
        out["security"] = sec
    return out


def main() -> int:
    argv = sys.argv[1:]
    code = int(opt(argv, "--probe-exit", "0") or 0)
    pidfile = opt(argv, "--probe-pidfile")
    res = {"cli": "gate1-cli-probe", "argv": argv, "pid": os.getpid(), "exe": sys.executable, "cwd": os.getcwd(),
           "python": sys.version.split()[0], "g1win_error": G1WIN_ERROR}
    if pidfile:
        try:
            facts = g1win.process_facts(os.getpid(), token=False) if g1win else {}
            with open(pidfile, "w", encoding="utf-8") as f:
                json.dump({"pid": os.getpid(), "creation_filetime": facts.get("creation_filetime"),
                           "parents": g1win.parent_chain(depth=4) if g1win else None}, f)
        except Exception as e:
            res["pidfile_error"] = f"{type(e).__name__}: {e}"
    sleep_s = opt(argv, "--probe-sleep")
    if sleep_s:
        end = time.monotonic() + float(sleep_s)
        while time.monotonic() < end:
            time.sleep(0.2)
        res["slept_s"] = float(sleep_s)
    elif "--stdin-json" in argv:
        res["stdin"] = stdin_facts(*read_stdin(STDIN_DEADLINE_S))
    res["env"] = env_allowlist()
    if g1win is not None:
        for key, fn in (("token", g1win.own_token_facts), ("parents", lambda: g1win.parent_chain(depth=6)),
                        ("code_pages", g1win.code_pages), ("admin", g1win.admin_checks)):
            try:
                res[key] = fn()
            except Exception as e:
                res[key + "_error"] = f"{type(e).__name__}: {e}"
    if opt(argv, "--probe-write") == "p8":
        res["p8"] = p8_write()
    if "--probe-identity" in argv:
        try:
            res["identity"] = identity_check()
        except Exception as e:
            res["identity"] = {"verdict": f"check crashed: {type(e).__name__}: {e}"}
    utf8_out = "--probe-utf8-out" in argv
    text_out = "--probe-text-stdout" in argv
    if utf8_out:
        res["utf8_label"] = TEXT_LABEL
    if text_out:
        res["text_label"] = TEXT_LABEL
        res["py_env"] = {k: os.environ.get(k) for k in PY_ENV_ALLOWLIST}
        res["stdout_encoding"] = getattr(sys.stdout, "encoding", None)
        res["stdout_errors"] = getattr(sys.stdout, "errors", None)
        res["utf8_mode"] = sys.flags.utf8_mode
        res["dont_write_bytecode"] = sys.dont_write_bytecode
        res["pycache_prefix"] = sys.pycache_prefix
    res["pad"] = PAD
    res["pad_sha256"] = hashlib.sha256(PAD.encode("ascii")).hexdigest()
    res["exit_code"] = code
    res["ms"] = round((time.monotonic() - T0) * 1000, 1)
    line = json.dumps(res, ensure_ascii=not (utf8_out or text_out), separators=(",", ":"), default=str) + "\n"
    data = line.encode("utf-8")
    out_file = opt(argv, "--probe-out")
    if out_file:
        try:
            with open(out_file, "wb") as f:
                f.write(data)
        except OSError as e:
            sys.stderr.write(f"gate1-cli-probe: --probe-out failed: {e}\n")
    if text_out:  # the product's path: print() through the console/pipe encoding Python chose
        try:
            sys.stdout.write(line)
            sys.stdout.flush()
        except Exception as e:  # e.g. UnicodeEncodeError under a legacy code page
            try:
                sys.stderr.write(f"gate1-cli-probe: text stdout failed: {type(e).__name__}: {e}\n")
                sys.stderr.flush()
            except Exception:
                pass
            code = code or 3
    else:
        try:
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
        except Exception:
            pass
    if code:
        try:
            sys.stderr.write(f"gate1-cli-probe: exiting with {code}\n")
            sys.stderr.flush()
        except Exception:
            pass
    os._exit(code)  # the stdin reader may still block; do not wait for it


if __name__ == "__main__":
    main()
