#!/usr/bin/env python3
"""Gate 1 probe P14 (PLAN-INBOUND §4 P7, P8 and P10): what an opener meets when it runs commands on a Windows
host through the system sshd before and while it uses the `ouroboros` CLI there.

os_probe      the planned safe OS/shell probe (`uname -s`, `echo %COMSPEC%`, `echo $PSVersionTable.PSVersion.Major`)
              under every installed DefaultShell from both clients, classified as PLAN §2.7 item 2 describes
ssh_banner    what `ssh -v` prints as the remote software version, for comparison with the probe
args_b64      `ouroboros link --args-b64 <base64url>` through the planned discovery command under cmd.exe,
              Windows PowerShell and pwsh: spaces, & | % quotes $() and Cyrillic; 1, 5 and 16 KiB payloads
discovery     PLAN §2.7 item 4 as account B: only location 1, only location 2 (the shipped shim), only PATH,
              nothing (exit 127 + ouroboros_cli_not_found), under cmd.exe (direct and `call`) and PowerShell
packaged_shim packaging/cli/ouroboros.cmd as shipped and with the planned PYTHONUTF8/PYTHONIOENCODING lines, over
              SSH: session environment, exit codes, stdout encoding and purity; `git` on the session PATH

The CLI behind every shim is the Gate 1 stand-in (cli_probe.py); the product's packaged_cli.py is not here.
"""
from __future__ import annotations

import base64
import contextlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import g1lib as L
import g1win
import pcommon as pc
from probes_sessions import SHELLS

# packaging/cli/ouroboros.cmd at e0e360f8 (windows-peer-4963), byte for byte (CRLF)
SHIPPED_SHIM = (
    "@echo off\r\nrem Ouroboros packaged CLI shim\r\nsetlocal\r\nset \"ROOT=%~dp0..\"\r\n"
    "if exist \"%ROOT%\\repo.bundle\" goto root_found\r\nif exist \"%ROOT%\\_internal\\repo.bundle\" (\r\n"
    "  set \"ROOT=%ROOT%\\_internal\"\r\n  goto root_found\r\n)\r\n"
    "  echo ouroboros: could not locate packaged bundle root 1>&2\r\n  exit /b 2\r\n:root_found\r\n"
    "if exist \"%ROOT%\\python-standalone\\python.exe\" (\r\n  set \"PY=%ROOT%\\python-standalone\\python.exe\"\r\n"
    ") else (\r\n  set \"PY=%ROOT%\\python-standalone\\python3.exe\"\r\n)\r\nset \"PYTHONPATH=%ROOT%\"\r\n"
    "set \"OUROBOROS_PACKAGED_BUNDLE_ROOT=%ROOT%\"\r\nset \"PYTHONDONTWRITEBYTECODE=1\"\r\nif defined LOCALAPPDATA (\r\n"
    "    set \"PYTHONPYCACHEPREFIX=%LOCALAPPDATA%\\Ouroboros\\pycache.noindex\"\r\n) else (\r\n"
    "    set \"PYTHONPYCACHEPREFIX=%USERPROFILE%\\Ouroboros\\pycache.noindex\"\r\n)\r\n"
    "if defined PYTHONPYCACHEPREFIX if not exist \"%PYTHONPYCACHEPREFIX%\" mkdir \"%PYTHONPYCACHEPREFIX%\" >nul 2>nul\r\n"
    "\"%PY%\" -P -m ouroboros.packaged_cli %*\r\nexit /b %ERRORLEVEL%\r\n")
SHIPPED_SHIM_SHA256 = "ec23944b3ece99e82c18c979a75061306eb61e3e0aff02868b0c42a4c50423d5"
PY_LINE = "\"%PY%\" -P -m ouroboros.packaged_cli %*\r\n"
PLAN_SHIM = SHIPPED_SHIM.replace(PY_LINE, "set \"PYTHONUTF8=1\"\r\nset \"PYTHONIOENCODING=utf-8\"\r\n" + PY_LINE)
TEXT_LABEL = "Мультибрейн ✓ проверка"  # cli_probe.TEXT_LABEL

OS_STEPS = (("uname", "uname -s"), ("comspec", "echo %COMSPEC%"), ("psversion", "echo $PSVersionTable.PSVersion.Major"))
EXPECTED_CLASS = {"cmd": ("windows", "cmd"), "powershell": ("windows", "powershell"),
                  "pwsh": ("windows", "powershell"), "bash": ("unknown", None)}
CANDIDATES_CMD = (r"%LOCALAPPDATA%\Ouroboros\bin\ouroboros.cmd", r"%LOCALAPPDATA%\Programs\Ouroboros\bin\ouroboros.cmd",
                  r"%USERPROFILE%\AppData\Local\Ouroboros\bin\ouroboros.cmd",
                  r"%USERPROFILE%\AppData\Local\Programs\Ouroboros\bin\ouroboros.cmd")
NASTY = "R&D box | 50% \"quoted\" 'single' %PATH% %USERNAME% $(whoami) `tick` ^caret <in >out ;semi, comma=eq"
PAYLOAD = {"subcommand": "invite", "args": ["--label", NASTY, "--note", "Привет, Мультибрейн ✓ 🧪 «кавычки»"]}


def b64url(obj) -> str:
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def unb64url(text: str):
    return json.loads(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)).decode("utf-8"))


def sized_payload(kib: int) -> dict:
    """A payload whose JSON is about kib KiB: the label repeated (keeps every metacharacter in it)."""
    note = (NASTY + " Привет ✓ ") * (kib * 1024 // (len(NASTY.encode("utf-8")) + 20) + 1)
    raw = note.encode("utf-8")[: kib * 1024 - 80].decode("utf-8", "ignore")
    return {"subcommand": "show", "args": ["--note", raw]}


def cmd_discovery(tail: str, call: bool = False) -> str:
    """PLAN §2.7 item 4 as one cmd.exe line: four fixed locations, then PATH (ouroboros.cmd, ouroboros.exe),
    else `ouroboros_cli_not_found` on stderr and exit 127. `call` keeps the batch's exit code in cmd's hands."""
    c = "call " if call else ""
    fixed = [f'if exist "{p}" ({c}"{p}" {tail})' for p in CANDIDATES_CMD]
    path = (f"(where /q ouroboros.cmd 2>nul & if not errorlevel 1 ({c}ouroboros.cmd {tail}) else "
            f"(where /q ouroboros.exe 2>nul & if not errorlevel 1 (ouroboros.exe {tail}) else "
            "(>&2 echo ouroboros_cli_not_found& exit 127)))")
    return " else ".join(fixed) + " else " + path


def ps_discovery(tail: str) -> str:
    """The same search for a PowerShell DefaultShell, with no double quote anywhere (none reaches a native
    command line, so Windows PowerShell 5.1's argument quoting never applies)."""
    return ("$t = @('Ouroboros\\bin\\ouroboros.cmd', 'Programs\\Ouroboros\\bin\\ouroboros.cmd'); $c = $null; "
            "foreach ($b in @($env:LOCALAPPDATA, (Join-Path ([string]$env:USERPROFILE) 'AppData\\Local'))) { "
            "if (-not $c -and $b) { foreach ($s in $t) { $p = Join-Path $b $s; "
            "if (-not $c -and (Test-Path -LiteralPath $p)) { $c = $p } } } }; "
            "if (-not $c) { $g = Get-Command -Name ouroboros.cmd, ouroboros.exe -CommandType Application "
            "-ErrorAction SilentlyContinue | Select-Object -First 1; if ($g) { $c = $g.Source } }; "
            f"if ($c) {{ & $c {tail}; exit $LASTEXITCODE }} else {{ "
            "[Console]::Error.WriteLine('ouroboros_cli_not_found'); exit 127 }")


def plan_classify(uname: dict, comspec: dict, psv: dict) -> tuple:
    """PLAN §2.7 item 2, strictly: exact `Darwin`/`Linux` with exit 0 -> posix; `\\cmd.exe` in the COMSPEC echo
    and no literal %COMSPEC% -> windows/cmd; a literal %COMSPEC% and a bare integer PowerShell version ->
    windows/powershell; anything else -> unknown (the product refuses to send a command)."""
    first = (uname.get("text") or "").strip().splitlines()
    if uname.get("rc") == 0 and first and first[0].strip() in ("Darwin", "Linux"):
        return ("posix", None)
    cs = (comspec.get("text") or "").strip().lower()
    if "\\cmd.exe" in cs and "%comspec%" not in cs:
        return ("windows", "cmd")
    if cs == "%comspec%" and (psv.get("text") or "").strip().isdigit():
        return ("windows", "powershell")
    return ("unknown", None)


def raw_call(ctx, client: str, acct: str, command: str, verbose: bool = False, timeout: float = 60.0) -> dict:
    user = ctx.state[acct]["name"]
    if client == "wsl":
        r = ctx.wsl.ssh(user, command, opts="-v" if verbose else "", timeout=timeout)
    else:
        r = L.win_ssh(ctx.state, command, user=user, verbose=verbose, timeout=timeout)
    out = r.get("stdout_bytes") or b""
    return {"rc": r.get("rc"), "out": out, "text": out.decode("utf-8", "replace"), "stderr": r.get("stderr") or "",
            "seconds": r.get("seconds"), "timed_out": r.get("timed_out")}


def brief(res: dict, out_limit: int = 200) -> dict:
    err = [x for x in (res.get("stderr") or "").splitlines() if x.strip() and not x.startswith("debug")]
    return {"rc": res.get("rc"), "stdout": (res.get("text") or "").strip()[:out_limit],
            "stderr_first": err[0][:200] if err else "", "seconds": res.get("seconds")}


def cli_of(res: dict):
    """The stand-in's JSON object out of stdout (tolerates banners); None if absent."""
    return L.cli_json(res.get("out") or b"")


def purity(res: dict) -> dict:
    """Is stdout exactly one UTF-8 JSON document (what a strict parser of the product would need)?"""
    raw = res.get("out") or b""
    out = {"length": len(raw), "ends": raw[-2:].hex()}
    try:
        text = raw.decode("utf-8")
        out["utf8"] = True
    except UnicodeDecodeError as e:
        out.update(utf8=False, error=str(e)[:120])
        return out
    try:
        json.loads(text.strip())
        out["single_json"] = True
    except ValueError as e:
        out.update(single_json=False, error=str(e)[:120], head=text[:160])
    return out


def with_shell(path):
    L.Sshd.set_default_shell(path)
    time.sleep(0.2)


def is_reparse_point(path: Path) -> bool:
    """A junction or symlink (lstat attributes; works on every Python version)."""
    try:
        return bool(os.lstat(path).st_file_attributes & 0x400)  # FILE_ATTRIBUTE_REPARSE_POINT
    except (OSError, AttributeError):
        return False


# ----------------------------------------------------------------------------- B's install locations

class BLayout:
    """Account B's four install situations: location 1 (the installed user shim), location 2 (the shipped
    shim in an Inno-style root with a junction to the runner's Python), PATH only, nothing."""

    def __init__(self, ctx):
        self.ctx = ctx
        lad = Path(ctx.state["B"]["localappdata"])
        self.loc1 = lad / "Ouroboros" / "bin" / "ouroboros.cmd"
        self.loc1_hidden = self.loc1.with_name("ouroboros.cmd.gate1-hidden")
        self.root2 = lad / "Programs" / "Ouroboros"
        self.pathbin = L.WORK / "B" / "pathbin"
        self.on_path = False
        self.loc1_bytes = self.loc1.read_bytes() if self.loc1.exists() else None
        self.log: list = []

    def hide_loc1(self):
        if self.loc1.exists():
            os.replace(self.loc1, self.loc1_hidden)
            self.log.append("location 1 hidden")

    def restore_loc1(self):
        if self.loc1_hidden.exists():
            os.replace(self.loc1_hidden, self.loc1)
            self.log.append("location 1 restored")

    def make_root2(self, shim_text: str) -> dict:
        (self.root2 / "bin").mkdir(parents=True, exist_ok=True)
        (self.root2 / "ouroboros").mkdir(exist_ok=True)
        (self.root2 / "repo.bundle").write_bytes(b"")
        (self.root2 / "ouroboros" / "__init__.py").write_text("", encoding="ascii")
        target = L.CODE_DIR / "cli_probe.py"
        (self.root2 / "ouroboros" / "packaged_cli.py").write_text(
            "# Gate 1 stand-in for ouroboros/packaged_cli.py: hands over to the probe CLI\n"
            "import runpy\nimport sys\n"
            f"TARGET = r\"{target}\"\nsys.argv = [TARGET] + sys.argv[1:]\n"
            "runpy.run_path(TARGET, run_name=\"__main__\")\n", encoding="ascii")
        self.write_shim(shim_text)
        junction = self.root2 / "python-standalone"
        made = {"python_home": str(Path(sys.executable).parent)}
        if not junction.exists():
            made["mklink"] = L.brief(L.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(junction),
                                            str(Path(sys.executable).parent)], timeout=30), 300)
        made["python_exe_visible"] = (junction / "python.exe").exists()
        self.log.append("location 2 created")
        return made

    def write_shim(self, text: str) -> None:
        (self.root2 / "bin" / "ouroboros.cmd").write_bytes(text.encode("ascii"))

    def remove_root2(self) -> dict:
        out = {}
        junction = self.root2 / "python-standalone"
        with contextlib.suppress(OSError):
            if is_reparse_point(junction):
                os.rmdir(junction)  # the link only, never the runner's Python behind it
                out["junction_removed"] = True
        if self.root2.exists() and not is_reparse_point(junction):
            shutil.rmtree(self.root2, ignore_errors=True)
            out["root_removed"] = not self.root2.exists()
        with contextlib.suppress(OSError):
            (self.root2.parent).rmdir()  # Programs, if we created it and it is empty
        self.log.append("location 2 removed")
        return out

    def path_add(self) -> dict:
        self.pathbin.mkdir(parents=True, exist_ok=True)
        shim = f'@echo off\r\nrem Gate 1 PATH-only shim\r\ncall "{L.BUNDLE_BIN / "ouroboros.cmd"}" %*\r\n'
        (self.pathbin / "ouroboros.cmd").write_bytes(shim.encode("ascii"))
        res = self.ctx.actors.run("B", "user_path", {"add": str(self.pathbin)}, timeout=60)
        self.on_path = True
        self.log.append("PATH entry added")
        return {k: res.get(k) for k in ("result", "error", "exit_code")}

    def path_remove(self) -> dict:
        res = self.ctx.actors.run("B", "user_path", {"remove": str(self.pathbin)}, timeout=60)
        self.on_path = False
        with contextlib.suppress(OSError):
            (self.pathbin / "ouroboros.cmd").unlink()
        self.log.append("PATH entry removed")
        return {k: res.get(k) for k in ("result", "error", "exit_code")}

    def restore(self) -> dict:
        out = {}
        for name, fn in (("path", self.path_remove if self.on_path else None), ("root2", self.remove_root2),
                         ("loc1", self.restore_loc1)):
            if fn is None:
                continue
            try:
                out[name] = fn()
            except Exception as e:  # noqa: BLE001
                out[name] = f"{type(e).__name__}: {e}"
        out["loc1_present"] = self.loc1.exists()
        return out


def discovery_calls(ctx, scenario: str, tail_argv: list, b64: str) -> dict:
    """The three command forms as B (Windows ssh.exe as A with kA into B), under the shell each form is for."""
    tail = " ".join(["link", "--args-b64", b64, "--probe-exit", "3"])
    forms = (("cmd_direct", None, cmd_discovery(tail)), ("cmd_call", None, cmd_discovery(tail, call=True)),
             ("powershell", SHELLS[1][1], ps_discovery(tail)))
    out = {}
    for name, shell, command in forms:
        with_shell(shell)
        r = raw_call(ctx, "win", "B", command)
        cli = cli_of(r)
        item = {"rc": r["rc"], "ran": cli is not None, "stderr": L.clip(r["stderr"].strip(), 300)}
        if cli is not None:
            item.update(argv_ok=cli.get("argv") == tail_argv, exit_ok=r["rc"] == 3,
                        env={k: (cli.get("env") or {}).get(k) for k in ("LOCALAPPDATA", "USERPROFILE")})
        else:
            item["stdout_head"] = r["text"][:200]
            item["not_found_sentinel"] = "ouroboros_cli_not_found" in r["stderr"]
        if scenario == "none":
            item["ok"] = cli is None and r["rc"] == 127 and "ouroboros_cli_not_found" in r["stderr"]
        else:
            item["ok"] = bool(cli is not None and item.get("argv_ok") and item.get("exit_ok"))
        out[name] = item
    return out


def packaged_runs(ctx, clients: list) -> dict:
    """The shim in location 2 called directly (no discovery) under cmd.exe and PowerShell: exit codes 3 and 0
    with ASCII JSON, then the text path (print through sys.stdout) with a Cyrillic label."""
    forms = {"cmd": (None, '"%LOCALAPPDATA%\\Programs\\Ouroboros\\bin\\ouroboros.cmd" {args}'),
             "powershell": (SHELLS[1][1], "& (Join-Path $env:LOCALAPPDATA 'Programs\\Ouroboros\\bin\\ouroboros.cmd') "
                                         "{args}; exit $LASTEXITCODE")}
    out = {}
    for shell_name, (shell, template) in forms.items():
        with_shell(shell)
        for client in clients:
            for label, args, want in (("exit3", "link --probe-exit 3", 3), ("exit0", "link --probe-exit 0", 0),
                                      ("text", "link --probe-text-stdout --probe-exit 0", 0)):
                if client == "wsl" and label != "text":
                    continue
                r = raw_call(ctx, client, "B", template.format(args=args))
                cli = cli_of(r)
                item = {"rc": r["rc"], "exit_ok": r["rc"] == want, "ran": cli is not None, "purity": purity(r),
                        "stderr": L.clip(r["stderr"].strip(), 300)}
                if cli is not None:
                    item.update(env={k: (cli.get("env") or {}).get(k) for k in ("LOCALAPPDATA", "USERPROFILE")},
                                py_env=cli.get("py_env"), stdout_encoding=cli.get("stdout_encoding"),
                                utf8_mode=cli.get("utf8_mode"), pycache_prefix=cli.get("pycache_prefix"),
                                dont_write_bytecode=cli.get("dont_write_bytecode"), exe=cli.get("exe"),
                                text_label_ok=(cli.get("text_label") == TEXT_LABEL) if label == "text" else None)
                else:
                    item["stdout_head"] = r["text"][:200]
                out[f"{shell_name}/{client}/{label}"] = item
    return out


# ----------------------------------------------------------------------------- the probe

def p14(ctx, rec):
    for cid, exp in (
            ("os_probe_classifies", "the planned constant probe classifies DefaultShell cmd.exe as windows/cmd and "
                                    "Windows PowerShell as windows/powershell from both clients; `uname -s` never "
                                    "answers Darwin/Linux there"),
            ("args_b64_round_trip", "`link --args-b64 <base64url>` (spaces & | % quotes $() ` ^ < > Cyrillic, emoji) "
                                    "reaches the CLI as exactly that argv and decodes to the same JSON under cmd.exe, "
                                    "Windows PowerShell and pwsh, from both clients"),
            ("args_b64_max_size_fits", "PLAN v2's `--label-b64` cap (512 B UTF-8; tested with a 1 KiB payload) reaches "
                                       "the CLI under cmd.exe and Windows PowerShell; the v1 16 KiB cap is recorded "
                                       "as a fact (run 1: cmd.exe refuses 8359 chars, 'The command line is too long')"),
            ("discovery_finds_each_location", "as B, the planned search finds location 1, location 2 and PATH, each "
                                              "alone, under cmd.exe and PowerShell, and the CLI's exit code (3) arrives"),
            ("discovery_not_found_127", "with no CLI anywhere the search prints ouroboros_cli_not_found on stderr and "
                                        "exits 127 under cmd.exe and PowerShell"),
            ("session_profile_env", "LOCALAPPDATA and USERPROFILE are set in B's SSH sessions and point into B's "
                                    "profile"),
            ("shipped_shim_exit_codes", "the shipped packaging/cli/ouroboros.cmd runs the packaged module over SSH "
                                        "and its exit codes 3 and 0 reach the client under cmd.exe and PowerShell"),
            ("plan_shim_utf8_stdout", "with PYTHONUTF8=1 and PYTHONIOENCODING=utf-8 added, text printed through "
                                      "sys.stdout arrives as one pure UTF-8 JSON document with the Cyrillic label "
                                      "intact under cmd.exe and PowerShell")):
        rec.declare(cid, exp)
    baseline = L.Sshd.get_default_shell()
    clients = ["win"] + (["wsl"] if ctx.wsl is not None else [])
    rec.obs("clients", clients)
    over = pc.run_deadline(270)
    shells = [(n, p) for n, p in SHELLS if p is None or os.path.exists(p)]
    rec.obs("shells", {n: p or "(unset: cmd.exe)" for n, p in shells})
    try:
        with rec.step("os_probe"):
            table = {}
            for shell, path in shells:
                with_shell(path)
                for client in clients:
                    steps = {name: raw_call(ctx, client, "A", command) for name, command in OS_STEPS}
                    got = plan_classify(steps["uname"], steps["comspec"], steps["psversion"])
                    table[f"{shell}/{client}"] = {"steps": {k: brief(v) for k, v in steps.items()},
                                                  "class": list(got), "expected": list(EXPECTED_CLASS[shell])}
                rec.obs("os_probe", table)
            need = [k for k in table if k.split("/")[0] in ("cmd", "powershell")]
            rec.check("os_probe_classifies",
                      all(table[k]["class"] == table[k]["expected"] for k in need) if need else None,
                      {k: {"class": v["class"], "uname": v["steps"]["uname"]} for k, v in table.items()})
            rec.info("os_probe_other_shells", {k: v["class"] for k, v in table.items()
                                               if k.split("/")[0] not in ("cmd", "powershell")},
                     "fact: what the strict classifier makes of pwsh (expected windows/powershell) and Git bash "
                     "(expected unknown: the product would refuse to send a command)")
        with rec.step("ssh_banner"):
            with_shell(None)
            banner = {}
            for client in clients:
                r = raw_call(ctx, client, "A", "echo gate1-banner", verbose=True)
                lines = [x.strip() for x in r["stderr"].splitlines()
                         if "remote software version" in x or "Local version string" in x]
                banner[client] = {"lines": lines[:4], "rc": r["rc"]}
            rec.info("ssh_v_remote_version", banner,
                     "fact: the server's software version as `ssh -v` reports it (compare with the OS probe)")
        with rec.step("args_b64"):
            b64 = b64url(PAYLOAD)
            argv = ["link", "--args-b64", b64, "--probe-exit", "3"]
            tail = " ".join(argv)
            rt = {}
            for shell, path in shells:
                if shell == "bash":
                    continue
                with_shell(path)
                command = cmd_discovery(tail) if shell == "cmd" else ps_discovery(tail)
                for client in clients:
                    r = raw_call(ctx, client, "A", command)
                    cli = cli_of(r)
                    got = (cli or {}).get("argv") or []
                    decoded = None
                    with contextlib.suppress(Exception):
                        decoded = unb64url(got[2]) == PAYLOAD
                    rt[f"{shell}/{client}"] = {"rc": r["rc"], "ran": cli is not None, "argv_ok": got == argv,
                                               "decoded_equal": decoded, "exit_ok": r["rc"] == 3,
                                               "stderr": L.clip(r["stderr"].strip(), 200),
                                               **({} if cli else {"stdout_head": r["text"][:160]})}
            rec.obs("args_b64", {"b64_length": len(b64), "payload": PAYLOAD, "runs": rt})
            rec.check("args_b64_round_trip",
                      all(v["argv_ok"] and v["decoded_equal"] for v in rt.values()) if rt else None,
                      {k: {x: v[x] for x in ("rc", "argv_ok", "decoded_equal", "exit_ok")} for k, v in rt.items()})
            sizes = {}  # one direct call each: the discovery chain above repeats the tail six times
            direct = {"cmd": '"%LOCALAPPDATA%\\Ouroboros\\bin\\ouroboros.cmd" {t}',
                      "powershell": "& (Join-Path $env:LOCALAPPDATA 'Ouroboros\\bin\\ouroboros.cmd') {t}; "
                                    "exit $LASTEXITCODE"}
            for shell, path in shells[:2]:
                with_shell(path)
                for kib in (1, 5, 6, 16):
                    if over():
                        sizes[f"{shell}/{kib}KiB"] = {"skipped": "P14 time budget spent"}
                        continue
                    big = b64url(sized_payload(kib))
                    command = direct[shell].format(t=f"link --args-b64 {big} --probe-exit 0")
                    r = raw_call(ctx, "win", "A", command)
                    got = (cli_of(r) or {}).get("argv") or []
                    sizes[f"{shell}/{kib}KiB"] = {"b64_chars": len(big), "command_chars": len(command), "rc": r["rc"],
                                                  "argv_ok": got == ["link", "--args-b64", big, "--probe-exit", "0"],
                                                  "stderr": L.clip(r["stderr"].strip(), 200)}
            rec.obs("args_b64_sizes", sizes)
            rec.info("args_b64_discovery_chain_chars", len(cmd_discovery(tail)),
                     "fact: characters of the cmd.exe discovery line for the small payload (cmd.exe stops at 8191)")
            top = [v for k, v in sizes.items() if k.endswith("/1KiB") and "skipped" not in v]
            rec.check("args_b64_max_size_fits", all(v["argv_ok"] for v in top) if len(top) == 2 else None, sizes)
            rec.info("args_b64_v1_cap_16KiB", {k: v for k, v in sizes.items() if k.endswith("/16KiB")},
                     "fact: the rejected v1 cap (16 KiB JSON) per shell")
            rec.info("args_b64_largest_fitting",
                     {shell: max((int(k.split("/")[1][:-3]) for k, v in sizes.items()
                                  if k.startswith(shell + "/") and v.get("argv_ok")), default=None)
                      for shell, _ in shells[:2]},
                     "fact: the largest tested payload (KiB of JSON) that arrived intact per shell, one direct call")
        if not ctx.state.get("B", {}).get("localappdata"):
            rec.obs("discovery_abort", "B has no recorded LOCALAPPDATA (its first logon failed)")
            return
        layout = BLayout(ctx)
        disc, pack, envs = {}, {}, []
        try:
            b64 = b64url(PAYLOAD)
            argv = ["link", "--args-b64", b64, "--probe-exit", "3"]
            with rec.step("discovery"):
                layout_before = g1win.tree_listing(str(layout.loc1.parent.parent), 200)
                disc["location1"] = discovery_calls(ctx, "location1", argv, b64)
                layout.hide_loc1()
                disc["location2_setup"] = layout.make_root2(SHIPPED_SHIM)
                disc["location2"] = discovery_calls(ctx, "location2", argv, b64)
                with rec.step("packaged_shipped"):
                    pack["shipped"] = packaged_runs(ctx, clients)
                    rec.obs("packaged", pack)
                with rec.step("packaged_plan"):
                    layout.write_shim(PLAN_SHIM)
                    pack["plan"] = packaged_runs(ctx, clients)
                    rec.obs("packaged", pack)
                with_shell(None)
                git = raw_call(ctx, "win", "B", "where git")
                rec.info("git_on_session_path", brief(git, 400),
                         "fact: whether `git` is on B's SSH session PATH (PLAN P10: link must not need it)")
                layout.remove_root2()
                disc["path_setup"] = layout.path_add()
                disc["path"] = discovery_calls(ctx, "path", argv, b64)
                disc["none_setup"] = layout.path_remove()
                disc["none"] = discovery_calls(ctx, "none", argv, b64)
                rec.obs("discovery", disc)
                rec.obs("profile_ouroboros_tree", {"before": layout_before,
                                                   "after": g1win.tree_listing(str(layout.loc1.parent.parent), 200)})
        finally:
            rec.obs("layout_restore", {"steps": layout.log, "restore": layout.restore()})
        found = {s: disc.get(s) for s in ("location1", "location2", "path")}

        def form_ok(v) -> bool:  # PowerShell, and at least one of the two cmd.exe forms (which one is recorded)
            return bool(v) and v["powershell"]["ok"] and (v["cmd_direct"]["ok"] or v["cmd_call"]["ok"])

        rec.check("discovery_finds_each_location",
                  all(form_ok(v) for v in found.values()) if all(found.values()) else None,
                  {s: {k: {x: f.get(x) for x in ("rc", "ran", "argv_ok", "exit_ok", "ok")} for k, f in (v or {}).items()}
                   for s, v in found.items()})
        none = disc.get("none")
        rec.check("discovery_not_found_127", form_ok(none) if none else None, none)
        for group in (disc.get("location1"), disc.get("location2"), disc.get("path")):
            envs += [f.get("env") for f in (group or {}).values() if f.get("env")]
        envs += [v.get("env") for p in pack.values() for v in p.values() if v.get("env")]
        prof = str(ctx.state["B"].get("profile") or "?").lower()
        rec.check("session_profile_env",
                  all(e.get("LOCALAPPDATA") and e.get("USERPROFILE") and str(e["USERPROFILE"]).lower() == prof
                      and str(e["LOCALAPPDATA"]).lower().startswith(prof) for e in envs) if envs else None,
                  {"sessions": len(envs), "distinct": sorted({json.dumps(e, sort_keys=True) for e in envs})[:4],
                   "B_profile": ctx.state["B"].get("profile")})
        shipped = pack.get("shipped") or {}
        codes = {k: v for k, v in shipped.items() if k.endswith(("/exit3", "/exit0"))}
        rec.check("shipped_shim_exit_codes",
                  all(v["ran"] and v["exit_ok"] for v in codes.values()) if len(codes) == 4 else None,
                  {k: {x: v.get(x) for x in ("rc", "ran", "exit_ok", "purity", "stderr")} for k, v in codes.items()})
        rec.info("shipped_shim_text_stdout", {k: {x: v.get(x) for x in ("rc", "ran", "stdout_encoding", "utf8_mode",
                                                                          "text_label_ok", "purity", "stderr")}
                                              for k, v in shipped.items() if k.endswith("/text")},
                 "fact: the shipped shim (no PYTHONUTF8): which encoding Python picks for a piped stdout in an SSH "
                 "session and whether a Cyrillic JSON line survives print()")
        plan = {k: v for k, v in (pack.get("plan") or {}).items() if k.endswith("/text")}
        rec.check("plan_shim_utf8_stdout",
                  all(v["ran"] and v["exit_ok"] and v.get("text_label_ok") and v["purity"].get("single_json")
                      for v in plan.values()) if plan else None,
                  {k: {x: v.get(x) for x in ("rc", "stdout_encoding", "utf8_mode", "py_env", "text_label_ok",
                                             "purity", "stderr")} for k, v in plan.items()})
        rec.info("shim_python_env", {k: {x: v.get(x) for x in ("py_env", "pycache_prefix", "dont_write_bytecode", "exe")}
                                     for p in pack.values() for k, v in p.items() if v.get("ran")},
                 "fact: PYTHONPYCACHEPREFIX, PYTHONDONTWRITEBYTECODE and the bundle root as the packaged module sees them")
    finally:
        L.Sshd.set_default_shell(baseline)


PROBES = {
    "P14": ("remote commands on a Windows host: safe OS probe, --args-b64, CLI discovery, the packaged shim over SSH",
            "the constant probe tells cmd.exe from PowerShell; base64url arguments pass every shell untouched; the "
            "planned search finds each install location and exits 127 when there is none; the packaged shim keeps "
            "exit codes and, with PYTHONUTF8, prints pure UTF-8 JSON (PLAN-INBOUND P7, P8, P10)", p14),
}
