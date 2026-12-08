#!/usr/bin/env python3
"""Gate 1 probe: real Windows OpenSSH Server facts for inbound MultiBrain links (a Windows Ouroboros
hosting links through the system sshd). Runs on a GitHub windows-2025 runner as the runner account A
(administrator, elevated). Nothing here is product code.

  python gate1/probe_gate1.py --out gate1-out --distro Ubuntu-24.04 --deadline-minutes 42 ...
  python gate1/probe_gate1.py --child P5 --out gate1-out        (internal: one probe, secrets on stdin)

Order: S0 inventory, directories, keys (generated here), accounts B and C; S1 the WSL1 opener; S0b first
logons of B, C and A at medium integrity; P1 (installs/starts sshd and reads its pristine state); S2 key
placement and sshd logging; then P2..P16 each in its own child process (a Job kills what it leaves behind),
P9 last because it rewrites sshd_config. After every child the orchestrator restores the baseline (sshd
config, administrators_authorized_keys, the owner of C's authorized_keys, DefaultShell, registry, firewall,
user processes). Output: gate1-out/<probe>.json, report.json,
state.json (no secrets), logs/. --only runs a subset (the workflow splits the probes over two runners;
P1 and the setup run in both). The PLAN-INBOUND P13 TLS stack gate is tls_stack_probe.py, its own job.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
import traceback
import winreg
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import g1lib as L  # noqa: E402
import g1win  # noqa: E402

ORDER = ["P2", "P3", "P4", "P5", "P6", "P7", "P8", "P10", "P11", "P12", "P13", "P14", "P15", "P16", "P2b", "P9"]
CAPS_MIN = {"P1": 10, "P2": 4, "P3": 4, "P4": 6, "P5": 7, "P6": 4, "P7": 3, "P8": 3, "P10": 6, "P11": 4,
            "P12": 3, "P13": 3, "P14": 6, "P15": 6, "P16": 5, "P2b": 5, "P9": 6}
PIP_PINS = ("uvicorn==0.52.1 httpx==0.28.1 httpcore==1.0.9 h11==0.16.0 anyio==4.14.2 sniffio==1.3.1 idna==3.18 "
            "certifi==2026.10.23 httptools==0.8.0 uvloop==0.22.1 click==8.4.2 cryptography==51.0.1 cffi==2.1.1 "
            "pycparser==3.0 typing-extensions==4.16.0 exceptiongroup==1.3.1;python_version<'3.11'")
BUNDLE_SHIM = (
    "@echo off\r\n"
    "rem Ouroboros packaged CLI shim (Gate 1 stand-in for packaging/cli/ouroboros.cmd: runs cli_probe.py)\r\n"
    "setlocal\r\n"
    'set "PY=@@PYTHON@@"\r\n'
    'set "SCRIPT=@@SCRIPT@@"\r\n'
    'set "PYTHONDONTWRITEBYTECODE=1"\r\n'
    "if defined LOCALAPPDATA (\r\n"
    '    set "PYTHONPYCACHEPREFIX=%LOCALAPPDATA%\\Ouroboros\\pycache.noindex"\r\n'
    ") else (\r\n"
    '    set "PYTHONPYCACHEPREFIX=%USERPROFILE%\\Ouroboros\\pycache.noindex"\r\n'
    ")\r\n"
    'if defined PYTHONPYCACHEPREFIX if not exist "%PYTHONPYCACHEPREFIX%" mkdir "%PYTHONPYCACHEPREFIX%" >nul 2>nul\r\n'
    '"%PY%" -I "%SCRIPT%" %*\r\n'
    "exit /b %ERRORLEVEL%\r\n")


def icacls(path, *args) -> dict:
    return L.brief(L.run(["icacls.exe", str(path), *args], timeout=60), 600)


def account_sid(name: str) -> str | None:
    r = L.ps(f"(New-Object System.Security.Principal.NTAccount('{name}')).Translate("
             "[System.Security.Principal.SecurityIdentifier]).Value", timeout=60)
    value = r["stdout"].strip()
    return value if value.startswith("S-1-") else None


def uac_policy() -> dict:
    out = {}
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System") as k:
            for name in ("EnableLUA", "ConsentPromptBehaviorAdmin", "FilterAdministratorToken",
                         "LocalAccountTokenFilterPolicy", "PromptOnSecureDesktop", "EnableVirtualization"):
                try:
                    out[name] = winreg.QueryValueEx(k, name)[0]
                except OSError:
                    out[name] = None
    except OSError as e:
        out["error"] = str(e)
    return out


def windows_version() -> dict:
    out = {"getwindowsversion": str(sys.getwindowsversion())}
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion") as k:
            for name in ("ProductName", "DisplayVersion", "CurrentBuild", "UBR", "EditionID", "InstallationType"):
                try:
                    out[name] = winreg.QueryValueEx(k, name)[0]
                except OSError:
                    pass
    except OSError as e:
        out["error"] = str(e)
    return out


def package_versions() -> dict:
    from importlib import metadata
    out = {"python": sys.version.split()[0], "executable": sys.executable}
    for name in ("uvicorn", "httpx", "httpcore", "h11", "anyio", "httptools", "cryptography", "colorama"):
        try:
            out[name] = metadata.version(name)
        except Exception:
            out[name] = None
    return out


# ----------------------------------------------------------------------------- setup

def make_key(path: Path, comment: str) -> dict:
    for p in (path, Path(str(path) + ".pub")):
        if p.exists():
            p.unlink()
    r = L.run([L.KEYGEN_EXE, "-q", "-t", "ed25519", "-N", "", "-C", comment, "-f", path], timeout=60)
    out = {"rc": r["rc"], "stderr": L.clip(r["stderr"], 300), "path": str(path)}
    if r["rc"] == 0:
        out["pub"] = Path(str(path) + ".pub").read_text(encoding="ascii").strip()
        out["fingerprint"] = L.run([L.KEYGEN_EXE, "-l", "-f", str(path) + ".pub"], timeout=30)["stdout"].strip()
    return out


def create_account(name: str, password: str) -> dict:
    """A local standard account (member of Users only; S2 decides OpenSSH Users membership). Run 1 lost both
    accounts: powershell.exe inherited the runner's PowerShell 7 PSModulePath, could not autoload
    Microsoft.PowerShell.Security (ConvertTo-SecureString), New-LocalUser then failed and the script still
    printed 'created' with rc 0. Now: sanitized PSModulePath, ErrorActionPreference Stop, the SID is the proof."""
    script = ("$ErrorActionPreference = 'Stop'; "
              "$p = ConvertTo-SecureString $env:GATE1_PW -AsPlainText -Force; "
              f"New-LocalUser -Name {name} -Password $p -AccountNeverExpires -PasswordNeverExpires "
              "-UserMayNotChangePassword | Out-Null; "
              f"Add-LocalGroupMember -SID S-1-5-32-545 -Member {name}; 'created'")
    env = dict(os.environ, GATE1_PW=password)
    env.pop("PSModulePath", None)
    r = L.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], timeout=120, env=env)
    out = L.scrub(L.brief(r, 600))
    out["sid"] = account_sid(name)
    if not out["sid"]:  # fallback without PowerShell modules; the password reaches net.exe only via argv
        r2 = L.run(["net.exe", "user", name, password, "/add", "/expires:never", "/passwordchg:no"], timeout=60)
        out["net_user_fallback"] = {"rc": r2["rc"], "stderr": L.scrub(L.clip(r2["stderr"].replace(password, "***"),
                                                                             300))}
        out["sid"] = account_sid(name)
    out["ok"] = bool(out["sid"])
    return out


def sanitize_psmodulepath() -> dict:
    """The runner's step shell is PowerShell 7; its PSModulePath makes a powershell.exe (5.1) child fail to
    autoload core modules (run 1: ConvertTo-SecureString). Every child of this harness rebuilds its own."""
    before = os.environ.pop("PSModulePath", None)
    return {"removed": before is not None,
            "had_ps7_entries": bool(before and "powershell\\7" in before.lower())}


def setup_dirs(state: dict) -> dict:
    res = {}
    for d in (L.CODE_DIR, L.BUNDLE_BIN, *(L.WORK / a for a in ("A", "Am", "B", "C"))):
        d.mkdir(parents=True, exist_ok=True)
    res["gate1_acl"] = icacls(L.GATE1, "/inheritance:r", "/grant:r", "*S-1-5-32-544:(OI)(CI)F",
                              "*S-1-5-18:(OI)(CI)F", "*S-1-5-32-545:(OI)(CI)RX")
    for f in HERE.glob("*.py"):
        shutil.copy2(f, L.CODE_DIR / f.name)
    shim = BUNDLE_SHIM.replace("@@PYTHON@@", sys.executable).replace("@@SCRIPT@@", str(L.CODE_DIR / "cli_probe.py"))
    (L.BUNDLE_BIN / "ouroboros.cmd").write_bytes(shim.encode("ascii"))
    res["bundle_shim"] = str(L.BUNDLE_BIN / "ouroboros.cmd")
    return res


def grant_work(state: dict) -> dict:
    out = {}
    for acct, sid in (("B", state["B"]["sid"]), ("C", state["C"]["sid"]), ("Am", state["A"]["sid"])):
        if sid:
            out[acct] = icacls(L.WORK / acct, "/grant", f"*{sid}:(OI)(CI)M")
    return out


def find_distro(want: str) -> dict:
    listed = L.run(["wsl.exe", "--list", "--quiet"], timeout=120, env=L.WSL_ENV)
    names = [n.strip() for n in listed["stdout"].replace("\x00", "").splitlines() if n.strip()]
    chosen = next((n for n in names if n.lower() == want.lower()), None) or next(
        (n for n in names if "ubuntu" in n.lower() and want.rsplit("-", 1)[-1] in n), None)
    return {"names": names, "chosen": chosen, "list": L.brief(listed, 400),
            "version": L.brief(L.run(["wsl.exe", "--version"], timeout=60, env=L.WSL_ENV), 600)}


def setup_wsl(state: dict, logs: Path) -> dict:
    found = find_distro(state["distro_wanted"])
    res = {"lookup": found}
    if not found["chosen"] and not found["names"]:
        res["usable"] = False
        return res
    wsl = L.Wsl(found["chosen"])
    b64 = {n: base64.b64encode((HERE / f).read_bytes()).decode() for n, f in (
        ("GATE1_WSL_TOOL_B64", "wsl_tool.py"), ("GATE1_STREAM_DOOR_B64", "stream_door.py"),
        ("GATE1_STREAM_CLIENT_B64", "stream_client.py"), ("GATE1_MAKE_CERT_B64", "make_cert.py"))}
    prefix = "".join(f"{k}='{v}'\n" for k, v in b64.items()) + f"GATE1_PIP_PINS=\"{PIP_PINS}\"\n"
    script = (HERE / "linux_setup.sh").read_bytes().decode("utf-8").replace("\r\n", "\n")
    r = wsl.run(prefix + script, timeout=900)
    (logs / "wsl-setup.log").write_text(r["stdout"] + "\n--- stderr\n" + r["stderr"], encoding="utf-8")
    kv = L.parse_kv(r["stdout"])
    res.update(rc=r["rc"], seconds=r["seconds"], tail=L.clip(r["stdout"][-1500:], 1500),
               pub=kv.get("GATE1_WSL_PUB"), venv=kv.get("GATE1_VENV"), ssh_version=kv.get("GATE1_SSH_VERSION"),
               kernel=kv.get("GATE1_KERNEL"))
    try:
        res["versions"] = json.loads(kv.get("GATE1_VERSIONS") or "{}")
    except ValueError:
        res["versions"] = kv.get("GATE1_VERSIONS")
    res["usable"] = bool(res["pub"])
    res["distro"] = found["chosen"]
    return res


OPENSSH_USERS_SID = "S-1-5-32-585"


def openssh_users_membership(state: dict, sshd: L.Sshd) -> dict:
    """Run 1 fact: the in-box sshd_config says AllowGroups administrators "openssh users". A standard user who
    is only in Users is therefore refused before any key is tried. Observe that refusal for B (A's key is in
    B's authorized_keys), then add B and C to BUILTIN\\OpenSSH Users and observe the same login succeed."""
    out = {"allowgroups_lines": [x.strip() for x in sshd.config().splitlines()
                                 if x.strip().lower().startswith("allowgroups")]}
    b = state.get("B") or {}
    if not b.get("sid"):
        out["error"] = "account B does not exist"
        return out
    out["group"] = L.ps_json(f"Get-LocalGroup -SID {OPENSSH_USERS_SID} | Select-Object Name, SID")

    def attempt():
        mark = sshd.log_mark()
        r = L.win_ssh(state, "whoami", user=b["name"])
        time.sleep(0.5)
        return {"rc": r["rc"], "out": r["stdout_bytes"].decode("utf-8", "replace").strip()[:200],
                "stderr": L.clip(r["stderr"], 300),
                "sshd_log": sshd.log_since(mark, "allowgroups|not allowed|group|invalid user|denied", 12)}

    out["before"] = attempt()
    adds = {}
    for acct in ("B", "C"):
        name = (state.get(acct) or {}).get("name")
        if name and (state.get(acct) or {}).get("sid"):
            adds[acct] = L.brief(L.ps(f"$ErrorActionPreference='Stop'; Add-LocalGroupMember -SID {OPENSSH_USERS_SID} "
                                      f"-Member {name}; 'added'", 60), 300)
    out["add"] = adds
    out["after"] = attempt()
    out["members"] = L.ps_json(f"Get-LocalGroupMember -SID {OPENSSH_USERS_SID} | ForEach-Object {{ $_.Name }}")
    return out


def setup_sshd_keys(state: dict, sshd: L.Sshd, wsl: L.Wsl | None, actors: L.Actors) -> dict:
    """S2: key placement, logging to a file at DEBUG1, restart, known_hosts, smoke logins."""
    res = {}
    keys = [state["A"]["pub"]]
    if state["B"].get("pub"):
        keys.append(state["B"]["pub"])
    if state.get("wsl", {}).get("pub"):
        keys.append(state["wsl"]["pub"])
    L.ADMIN_KEYS.write_bytes(("".join(k + "\r\n" for k in keys)).encode("ascii"))
    state["admin_keys_b64"] = base64.b64encode(L.ADMIN_KEYS.read_bytes()).decode("ascii")  # public keys only
    res["admin_keys_acl"] = icacls(L.ADMIN_KEYS, "/inheritance:r", "/grant:r", "*S-1-5-32-544:F", "*S-1-5-18:F")
    res["admin_keys_lines"] = len(keys)
    a_ssh = Path(state["A"]["profile"]) / ".ssh"
    a_ssh.mkdir(exist_ok=True)
    (a_ssh / "authorized_keys").write_bytes((state["A"]["pub2"] + "\r\n").encode("ascii"))
    res["a_user_authorized_keys"] = "kA2 only (an administrator's profile file: expected to be ignored)"
    base = sshd.config()
    state_dir = Path(state["out"])
    (state_dir / "logs" / "sshd_config.pristine").write_text(base, encoding="utf-8")
    text = sshd.with_global_lines(["SyslogFacility LOCAL0", "LogLevel DEBUG1"], base)
    sshd.write_config(text)
    (state_dir / "logs" / "sshd_config.baseline").write_text(text, encoding="utf-8")
    res["restart"] = sshd.restart()
    res["effective_A"] = {k: v for k, v in sshd.effective(state["A"]["name"])["config"].items()
                          if k in ("loglevel", "syslogfacility", "authorizedkeysfile", "strictmodes")}
    if wsl is not None:
        ks = wsl.run("ssh-keyscan -t ed25519 -p 22 127.0.0.1 2>/dev/null > /tmp/gate1/known_hosts; "
                     "cat /tmp/gate1/known_hosts", user="opener", timeout=60)
        line = next((x for x in ks["stdout"].splitlines() if x.startswith("127.0.0.1 ")), "")
        res["known_hosts"] = line[:120]
    else:
        line = ""
    if not line:  # fall back to the host key file itself
        pub = (L.PD_SSH / "ssh_host_ed25519_key.pub").read_text(encoding="ascii").split()
        line = f"127.0.0.1 {pub[0]} {pub[1]}"
        res["known_hosts_source"] = "ssh_host_ed25519_key.pub"
    for acct in ("A", "B", "C"):
        (L.WORK / acct / "known_hosts").write_bytes((line + "\r\n").encode("ascii"))
    state["A"]["known_hosts"] = str(L.WORK / "A" / "known_hosts")
    state["known_hosts_line"] = line
    res["allowgroups"] = state["allowgroups"] = openssh_users_membership(state, sshd)
    smoke = {}
    if wsl is not None:
        for acct in ("A", "B"):
            r = wsl.ssh(state[acct]["name"], "whoami", timeout=60)
            smoke[f"wsl_to_{acct}"] = {"rc": r["rc"], "out": r["stdout_bytes"].decode("utf-8", "replace").strip(),
                                       "stderr": L.clip(r["stderr"], 300)}
    r = L.win_ssh(state, "whoami")
    smoke["winA_to_A"] = {"rc": r["rc"], "out": r["stdout_bytes"].decode("utf-8", "replace").strip(),
                          "stderr": L.clip(r["stderr"], 300)}
    r = L.win_ssh(state, "whoami", user=state["B"]["name"])
    smoke["winA_to_B"] = {"rc": r["rc"], "out": r["stdout_bytes"].decode("utf-8", "replace").strip(),
                          "stderr": L.clip(r["stderr"], 300)}
    if state["B"].get("key"):
        argv = [str(L.SSH_EXE), "-F", "none", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                "-o", f"UserKnownHostsFile={L.WORK / 'B' / 'known_hosts'}", "-o", "IdentitiesOnly=yes",
                "-i", state["B"]["key"], "-T", f"{state['A']['name']}@127.0.0.1", "whoami"]
        smoke["winB_to_A"] = actors.run("B", "ssh_run", {"argv": argv, "timeout": 60}, timeout=90).get("result")
    res["smoke"] = smoke
    return res


# ----------------------------------------------------------------------------- cleanup between probes

def gate1_python_pids() -> list:
    me, out = os.getpid(), []
    for p in g1win.toolhelp_processes():
        if p["exe"].lower() in ("python.exe", "pythonw.exe") and p["pid"] != me:
            cmd = g1win.process_cmdline(p["pid"]) or ""
            if str(L.CODE_DIR).lower() in cmd.lower() or "probe_gate1.py --child" in cmd:
                out.append(p["pid"])
    return out


def cleanup(state: dict, sshd: L.Sshd, wsl: L.Wsl | None, baseline_config: str, baseline_shell) -> dict:
    res = {}
    for acct in ("B", "C"):
        if state.get(acct, {}).get("name"):
            res[f"kill_{acct}"] = L.kill_user_processes(state[acct]["name"])
    res["kill_gate1_python"] = [g1win.terminate_pid(p) for p in gate1_python_pids()]
    for p in g1win.toolhelp_processes():
        if p["exe"].lower() == "ssh.exe":
            res.setdefault("kill_ssh_exe", []).append(g1win.terminate_pid(p["pid"]))
    if wsl is not None:
        res["wsl_kill_opener"] = L.brief(wsl.run("pkill -KILL -u opener; sleep 0.3; echo done", timeout=60), 200)
    try:
        if L.Sshd.get_default_shell() != baseline_shell:
            L.Sshd.set_default_shell(baseline_shell)
            res["default_shell_restored"] = True
    except OSError as e:
        res["default_shell_error"] = str(e)
    try:
        for name in ("OUROBOROS_DATA_DIR",):
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_ALL_ACCESS) as k:
                try:
                    winreg.DeleteValue(k, name)
                    res["user_env_removed"] = name
                except FileNotFoundError:
                    pass
    except OSError as e:
        res["user_env_error"] = str(e)
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Lsa", 0,
                            winreg.KEY_ALL_ACCESS) as k:
            want = state.get("nodefaultadminowner_baseline")
            try:
                cur = winreg.QueryValueEx(k, "NoDefaultAdminOwner")[0]
            except FileNotFoundError:
                cur = None
            if cur != want:
                if want is None:
                    winreg.DeleteValue(k, "NoDefaultAdminOwner")
                else:
                    winreg.SetValueEx(k, "NoDefaultAdminOwner", 0, winreg.REG_DWORD, int(want))
                res["nodefaultadminowner_restored"] = want
    except OSError as e:
        res["lsa_error"] = str(e)
    want_keys = base64.b64decode(state.get("admin_keys_b64") or "")
    try:
        if want_keys and L.ADMIN_KEYS.read_bytes() != want_keys:
            L.ADMIN_KEYS.write_bytes(want_keys)
            res["admin_keys_restored"] = icacls(L.ADMIN_KEYS, "/inheritance:r", "/grant:r", "*S-1-5-32-544:F",
                                                "*S-1-5-18:F")
    except OSError as e:
        res["admin_keys_error"] = str(e)
    c_keys = Path((state.get("C") or {}).get("profile") or "") / ".ssh" / "authorized_keys"
    if (state.get("C") or {}).get("sid") and c_keys.is_file():
        owner = g1win.file_security(str(c_keys)).get("owner_sid")
        if owner != state["C"]["sid"]:
            res["c_keys_owner_restored"] = icacls(c_keys, "/setowner", f"*{state['C']['sid']}")
    res["firewall_rule_removed"] = L.brief(L.ps("Remove-NetFirewallRule -Name gate1-block-22 -ErrorAction "
                                                "SilentlyContinue; 'ok'", 60), 100)
    try:
        if sshd.config() != baseline_config:
            sshd.write_config(baseline_config)
            res["sshd_config_restored"] = sshd.restart()
    except OSError as e:
        res["sshd_config_error"] = str(e)
    status = sshd.status()
    if str(status.get("Status")) not in ("4", "Running"):
        res["sshd_started"] = sshd.start()
    res["latest_service"] = L.brief(L.ps("$s = Get-Service gate1sshdlatest -ErrorAction SilentlyContinue; "
                                         "if ($s) { Stop-Service gate1sshdlatest -Force -ErrorAction SilentlyContinue;"
                                         " sc.exe delete gate1sshdlatest | Out-Null; 'removed' } else { 'none' }", 90),
                                   100)
    return res


# ----------------------------------------------------------------------------- children

def run_child(name: str, out: Path, state_path: Path, passwords: dict, deadline: float, logs: Path) -> dict:
    remaining = deadline - time.monotonic()
    cap = min(CAPS_MIN.get(name, 4) * 60, max(0.0, remaining - 60))
    if cap < 45:
        return {"skipped": f"global deadline: {int(remaining)} s left, cap {int(cap)} s"}
    job = g1win.kill_on_close_job()
    t0 = time.monotonic()
    out_log = open(logs / f"{name}.stdout.log", "wb")
    p = subprocess.Popen([sys.executable, "-u", str(HERE / "probe_gate1.py"), "--child", name, "--out", str(out),
                          "--state", str(state_path)], stdin=subprocess.PIPE, stdout=out_log,
                         stderr=subprocess.STDOUT, creationflags=L.NO_WINDOW, cwd=str(HERE.parent))
    assign = g1win.assign_to_job(job, int(p._handle))
    try:
        p.stdin.write(json.dumps({"passwords": passwords}).encode())
        p.stdin.close()
    except OSError:
        pass
    try:
        code = p.wait(cap)
        timed_out = False
    except subprocess.TimeoutExpired:
        code, timed_out = None, True
    g1win.api().k32.CloseHandle(job)  # kill-on-close: the child and everything it started
    out_log.close()
    return {"exit_code": code, "timed_out": timed_out, "cap_s": int(cap), "job_assign": assign,
            "seconds": round(time.monotonic() - t0, 1)}


def child_main(args) -> int:
    import probes_ports
    import probes_remote
    import probes_sessions
    import probes_setup
    import probes_streams
    secret = json.loads(sys.stdin.read() or "{}")
    passwords = secret.get("passwords") or {}
    L.SECRETS.extend(v for v in passwords.values() if v)
    state = json.loads(Path(args.state).read_text(encoding="utf-8"))
    out = Path(args.out)
    L.LOG_FILE = out / "logs" / f"{args.child}.log"
    job = None
    try:
        job = g1win.kill_on_close_job()
    except OSError:
        pass
    ctx = Ctx(state, out, passwords, job)
    fn = {**probes_sessions.PROBES, **probes_ports.PROBES, **probes_streams.PROBES, **probes_remote.PROBES,
          **probes_setup.PROBES}[args.child]
    title, expectation, body = fn
    rec = L.Record(args.child, title, expectation, out)
    try:
        body(ctx, rec)
        rec.finish()
    except L.PreconditionError as e:  # a setup precondition, not a probe defect: remaining checks stay NOT_PROVEN
        rec.note("precondition_failed", f"{e}\n{traceback.format_exc()[-1500:]}")
        rec.finish()
    except Exception as e:  # noqa: BLE001
        rec.finish(error=f"{type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}")
    print("GATE1-RECORD " + L.scrub_text(json.dumps({k: rec.data[k] for k in ("probe", "verdict", "completed",
                                                                               "seconds")})), flush=True)
    return 0


class Ctx:
    """What a probe body gets: state (no secrets), output folders, the WSL opener, sshd and the actors."""

    def __init__(self, state: dict, out: Path, passwords: dict, job):
        self.state, self.out, self.logs = state, out, out / "logs"
        self.wsl = L.Wsl(state["wsl"]["distro"]) if state.get("wsl", {}).get("usable") else None
        self.sshd = L.Sshd()
        self.actors = L.Actors(state, passwords, job)
        self.A, self.B, self.C = state["A"], state["B"], state["C"]


# ----------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="gate1-out")
    ap.add_argument("--distro", default="Ubuntu-24.04")
    ap.add_argument("--wsl-setup-outcome", default="")
    ap.add_argument("--pip-outcome", default="")
    ap.add_argument("--latest-openssh-outcome", default="")
    ap.add_argument("--deadline-minutes", type=float, default=42.0)
    ap.add_argument("--only", default="", help="comma-separated probes (default: all)")
    ap.add_argument("--child")
    ap.add_argument("--state")
    args = ap.parse_args()
    if args.child:
        return child_main(args)

    t_start = time.monotonic()
    deadline = t_start + args.deadline_minutes * 60
    out = Path(args.out).resolve()
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    L.LOG_FILE = logs / "orchestrator.log"
    report = {"schema": "windows-peer-gate1/1", "started_utc": L.now(), "setup": {}, "probes": {},
              "inputs": {"distro": args.distro, "wsl_setup_outcome": args.wsl_setup_outcome,
                         "pip_outcome": args.pip_outcome, "latest_openssh_outcome": args.latest_openssh_outcome}}

    def save():
        L.write_json(out / "report.json", L.scrub(report))

    passwords = {"B": "Aa1!" + secrets.token_urlsafe(8)[:10], "C": "Aa1!" + secrets.token_urlsafe(8)[:10]}
    L.SECRETS.extend(passwords.values())
    sshd = L.Sshd()
    state = {"out": str(out), "python": sys.executable, "distro_wanted": args.distro,
             "latest_openssh_outcome": args.latest_openssh_outcome}
    setup = report["setup"]
    fatal = None
    try:
        L.log("S0 inventory")
        setup["psmodulepath"] = sanitize_psmodulepath()
        me = g1win.own_token_facts()
        a_name = os.environ.get("USERNAME", "")
        state["A"] = {"name": a_name, "sid": me.get("user_sid"), "profile": os.environ.get("USERPROFILE"),
                      "localappdata": os.environ.get("LOCALAPPDATA")}
        setup["inventory"] = {"windows": windows_version(), "packages": package_versions(), "token": me,
                              "admin": g1win.admin_checks(), "uac_policy": uac_policy(),
                              "ssh_V": L.clip(L.run([L.SSH_EXE, "-V"], timeout=30)["stderr"], 200),
                              "sshd_file_version": L.ps("(Get-Item $env:SystemRoot\\System32\\OpenSSH\\sshd.exe "
                                                        "-ErrorAction SilentlyContinue).VersionInfo.FileVersion",
                                                        60)["stdout"].strip(),
                              "shells": {p: os.path.exists(p) for p in (
                                  r"C:\Program Files\PowerShell\7\pwsh.exe", r"C:\Program Files\Git\bin\bash.exe")}}
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Lsa") as k:
                state["nodefaultadminowner_baseline"] = winreg.QueryValueEx(k, "NoDefaultAdminOwner")[0]
        except OSError:
            state["nodefaultadminowner_baseline"] = None
        setup["nodefaultadminowner_baseline"] = state["nodefaultadminowner_baseline"]
        save()
        L.log("S0 directories and code")
        setup["dirs"] = setup_dirs(state)
        state["bundle_shim"] = setup["dirs"]["bundle_shim"]
        L.log("S0 keys (generated on this runner; only public halves are recorded)")
        keydir = Path(os.environ.get("RUNNER_TEMP", str(L.GATE1))) / "gate1-keys"
        keydir.mkdir(parents=True, exist_ok=True)
        setup["keydir_acl"] = icacls(keydir, "/inheritance:r", "/grant:r", f"*{state['A']['sid']}:(OI)(CI)F",
                                     "*S-1-5-18:(OI)(CI)F", "*S-1-5-32-544:(OI)(CI)F")
        ka, ka2 = make_key(keydir / "kA", "gate1-kA"), make_key(keydir / "kA2", "gate1-kA2")
        setup["keys"] = {"kA": {k: ka.get(k) for k in ("rc", "fingerprint", "stderr")},
                         "kA2": {k: ka2.get(k) for k in ("rc", "fingerprint", "stderr")}}
        state["A"].update(key=str(keydir / "kA"), key2=str(keydir / "kA2"), pub=ka.get("pub"), pub2=ka2.get("pub"),
                          known_hosts=str(L.WORK / "A" / "known_hosts"))
        L.log("S0 accounts B (non-admin) and C (non-admin attacker); passwords are never recorded")
        for acct, prefix in (("B", "g1b"), ("C", "g1c")):
            name = prefix + secrets.token_hex(3)
            created = create_account(name, passwords[acct])
            state[acct] = {"name": name, "sid": created.get("sid")}
            setup[f"account_{acct}"] = created
        setup["work_acl"] = grant_work(state)
        save()

        L.log("S1 WSL opener")
        try:
            state["wsl"] = setup_wsl(state, logs)
        except Exception as e:  # noqa: BLE001
            state["wsl"] = {"usable": False, "error": f"{type(e).__name__}: {e}"}
        setup["wsl"] = state["wsl"]
        save()

        L.log("S0b first logons: B and C (profiles, keys, Install CLI), A at medium integrity")
        job = g1win.kill_on_close_job()
        actors = L.Actors(state, passwords, job)
        b_keys = [k for k in (state["wsl"].get("pub"), state["A"]["pub"]) if k]
        init_b = actors.run("B", "init_account", {"authorized_keys": b_keys, "keygen": "gate1-kB",
                                                  "bundle_shim": state["bundle_shim"]}, timeout=180)
        setup["init_B"] = init_b
        envb = (init_b.get("identity") or {}).get("env") or {}
        state["B"].update(profile=envb.get("USERPROFILE"), localappdata=envb.get("LOCALAPPDATA"),
                          key=(init_b.get("keygen") or {}).get("path"), pub=(init_b.get("keygen") or {}).get("pub"),
                          known_hosts=str(L.WORK / "B" / "known_hosts"))
        init_c = actors.run("C", "init_account", {"authorized_keys": [k for k in (state["wsl"].get("pub"),) if k]},
                            timeout=180)
        setup["init_C"] = init_c
        envc = (init_c.get("identity") or {}).get("env") or {}
        state["C"].update(profile=envc.get("USERPROFILE"), localappdata=envc.get("LOCALAPPDATA"))
        init_am = actors.run("Am", "init_account", {"bundle_shim": state["bundle_shim"]}, timeout=180)
        setup["init_Am"] = init_am
        state["A"]["medium_env"] = (init_am.get("identity") or {}).get("env")
        a_shim = Path(state["A"]["localappdata"] or "C:\\gate1-no-localappdata") / "Ouroboros" / "bin" / "ouroboros.cmd"
        state["A"]["shim_installed_by"] = "medium" if a_shim.exists() else None
        if not a_shim.exists():
            # Run 1: the medium launch died (0xC0000142) and every shell/args probe lost its target. Install A's
            # shim elevated instead so P4/P14 still measure the shells; P8 (medium writes) stays NOT_PROVEN.
            setup["init_A_elevated_fallback"] = actors.run("A", "install_cli", {"bundle_shim": state["bundle_shim"]},
                                                           timeout=120)
            state["A"]["shim_installed_by"] = "elevated fallback" if a_shim.exists() else None
        setup["A_shim_installed_by"] = state["A"]["shim_installed_by"]
        g1win.api().k32.CloseHandle(job)
        state_path = out / "state.json"
        L.write_json(state_path, state)
        save()

        L.log("P1 (installs/starts sshd, reads its pristine state)")
        report["probes"]["P1"] = {"run": run_child("P1", out, state_path, passwords, deadline, logs)}
        report["probes"]["P1"]["record"] = summary_of(out / "P1.json")
        save()
        if not sshd.listening():
            fatal = "sshd is not listening after P1: no SSH probe can run"
        else:
            L.log("S2 key placement and sshd logging")
            job = g1win.kill_on_close_job()
            actors = L.Actors(state, passwords, job)
            setup["S2"] = setup_sshd_keys(state, sshd, L.Wsl(state["wsl"]["distro"]) if state["wsl"].get("usable")
                                          else None, actors)
            g1win.api().k32.CloseHandle(job)
            L.write_json(state_path, state)
            save()
    except Exception as e:  # noqa: BLE001
        fatal = f"setup crashed: {type(e).__name__}: {e}"
        setup["traceback"] = traceback.format_exc()[-3000:]
    report["fatal"] = fatal
    save()

    wsl = L.Wsl(state["wsl"]["distro"]) if state.get("wsl", {}).get("usable") else None
    baseline = sshd.config() if not fatal else None
    baseline_shell = L.Sshd.get_default_shell()
    only = [x.strip() for x in args.only.split(",") if x.strip()]
    for name in ORDER:
        if only and name not in only:
            continue
        if fatal:
            report["probes"][name] = {"skipped": fatal}
            continue
        L.log(f"{name} start")
        entry = {"run": run_child(name, out, out / "state.json", passwords, deadline, logs)}
        entry["record"] = summary_of(out / f"{name}.json")
        try:
            entry["cleanup"] = L.scrub(cleanup(state, sshd, wsl, baseline, baseline_shell))
        except Exception as e:  # noqa: BLE001
            entry["cleanup_error"] = f"{type(e).__name__}: {e}"
        report["probes"][name] = entry
        L.log(f"{name}: {entry['record']}")
        save()

    L.log("teardown: delete B and C with their profiles")
    td = {}
    for acct in ("B", "C"):
        name = (state.get(acct) or {}).get("name")
        sid = (state.get(acct) or {}).get("sid")
        if not name:
            continue
        td[acct] = L.brief(L.ps(
            f"Remove-LocalUser -Name {name} -ErrorAction SilentlyContinue; "
            f"Get-CimInstance Win32_UserProfile | Where-Object SID -eq '{sid}' | Remove-CimInstance "
            "-ErrorAction SilentlyContinue; 'done'", 120), 300)
    report["teardown"] = td
    report["finished_utc"] = L.now()
    report["seconds"] = round(time.monotonic() - t_start, 1)
    records = {n: summary_of(out / f"{n}.json") for n in ["P1"] + ORDER}
    report["summary"] = records
    save()
    incomplete = [n for n, r in records.items() if not r.get("completed") and (not only or n in only or n == "P1")]
    L.log(f"done: fatal={fatal} incomplete={incomplete}")
    return 1 if fatal or incomplete else 0


def summary_of(path: Path) -> dict:
    data = L.read_json(path)
    if not data:
        return {"completed": False, "verdict": None, "note": "no record file"}
    return {"verdict": data.get("verdict"), "completed": data.get("completed"), "seconds": data.get("seconds"),
            "error": (data.get("error") or "")[:300] or None,
            "checks": {c["id"]: c["verdict"] for c in data.get("checks", [])}}


if __name__ == "__main__":
    sys.exit(main())
