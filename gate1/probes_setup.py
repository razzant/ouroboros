#!/usr/bin/env python3
"""Gate 1 probe P16: the one-time Windows setup that lets other machines connect over the system sshd.

Owner's choice of 2026-12-08 (option 1, "one button plus commands for a manual run"): after one elevation
Ouroboros turns on the OpenSSH Server and its start with Windows, opens the inbound rule for Domain and Private
networks only, authorizes the pasted key, and turns password login off when it installed the server itself; every
change can be undone; where policy forbids the button, the same commands can be copied. P16 measures the platform
facts this rests on, on the runner, with the candidate commands written out in full:

needs_elevation   every setup write fails from a filtered administrator token (Am) and from a standard user (B)
setup_script      one elevated PowerShell script: StartType Automatic, Running, rule Enabled for Domain,Private,
                  the key appended to administrators_authorized_keys with SYSTEM + Administrators only; read back,
                  then a login with the new key
key_appenders     the documented `Add-Content -Force` and a normalising writer, each on three existing file forms
                  (CRLF-terminated ASCII, no final newline, UTF-16LE with BOM as Windows PowerShell 5.1 writes it):
                  does the new key log in, does the old one still log in
password_off      B's password from WSL (SSH_ASKPASS) over `password` and `keyboard-interactive` with the baseline
                  config (positive control), with `PasswordAuthentication no` alone, and with it plus
                  `KbdInteractiveAuthentication no`
user_key_owner    which owner of a standard user's ~/.ssh/authorized_keys sshd accepts (the user, Administrators,
                  SYSTEM, an administrator's own account) and which owner an elevated write gets on this runner
undo              the undo script returns StartType, rule, key file and sshd_config to the baseline; the key stops
                  working

Not measurable here and listed as NOT PROVEN in RESULTS-TEMPLATE.md: the UAC window itself, installing the
capability (needs Windows Update; the runner has it), the rule's effect on LAN traffic (loopback is not filtered),
switching a Public network to Private (only a no-op write is made), starting Ouroboros at sign-in (no interactive
logon on a runner), a group policy that forbids the button. All keys are generated on the runner; passwords are
synthetic and never recorded.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import g1lib as L
import g1win
from probes_sessions import dacl_trustees, whoami_ok

RULE = "OpenSSH-Server-In-TCP"
PS_EXE = r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
PSX = [PS_EXE, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command"]
ADMINS_SID, SYSTEM_SID = "S-1-5-32-544", "S-1-5-18"
INSTALLED_BY_US = ("PasswordAuthentication no", "KbdInteractiveAuthentication no")

STATE_PS = (
    "$ProgressPreference = 'SilentlyContinue'; $s = Get-Service sshd; "
    f"$r = Get-NetFirewallRule -Name {RULE} -ErrorAction SilentlyContinue; "
    "[pscustomobject]@{Status = [string]$s.Status; StartType = [string]$s.StartType; RuleExists = [bool]$r; "
    "RuleEnabled = [string]$r.Enabled; RuleProfile = [string]$r.Profile} | ConvertTo-Json -Compress")

NETCAT_NOOP = (
    "$ErrorActionPreference = 'Stop'; $p = Get-NetConnectionProfile | Select-Object -First 1; "
    "if ([string]$p.NetworkCategory -eq 'DomainAuthenticated') { 'domain network: category not settable' } else { "
    "Set-NetConnectionProfile -InterfaceIndex $p.InterfaceIndex -NetworkCategory $p.NetworkCategory; "
    "'rewrote ' + [string]$p.NetworkCategory }")

# The candidate elevated setup (what the button runs and what "copy commands" shows), minus the install branch.
# __KEY_B64__ is the pasted public key line, base64 of its ASCII bytes.
SETUP_PS = r"""
$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'
$done = [ordered]@{}
$key = [Text.Encoding]::ASCII.GetString([Convert]::FromBase64String('__KEY_B64__')).Trim()
Set-Service -Name sshd -StartupType Automatic
Start-Service -Name sshd
$done.service = [string](Get-Service sshd).Status
if (Get-NetFirewallRule -Name OpenSSH-Server-In-TCP -ErrorAction SilentlyContinue) {
    Set-NetFirewallRule -Name OpenSSH-Server-In-TCP -Enabled True -Profile Domain,Private
    $done.rule = 'updated'
} else {
    New-NetFirewallRule -Name OpenSSH-Server-In-TCP -DisplayName 'OpenSSH Server (sshd)' -Enabled True `
        -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 -Profile Domain,Private | Out-Null
    $done.rule = 'created'
}
$f = Join-Path $env:ProgramData 'ssh\administrators_authorized_keys'
$old = ''
if (Test-Path -LiteralPath $f) { $old = [IO.File]::ReadAllText($f) }
$lines = @($old -split "`r?`n" | Where-Object { $_.Trim() -ne '' })
if ($lines -cnotcontains $key) { $lines += $key; $done.key = 'appended' } else { $done.key = 'present' }
[IO.File]::WriteAllText($f, (($lines -join "`r`n") + "`r`n"), (New-Object Text.UTF8Encoding $false))
$acl = icacls.exe $f /inheritance:r /grant '*S-1-5-32-544:F' /grant '*S-1-5-18:F' 2>&1
if ($LASTEXITCODE -ne 0) { throw "icacls exit $LASTEXITCODE : $acl" }
$done.acl = 'SYSTEM + Administrators'
[pscustomobject]$done | ConvertTo-Json -Compress
"""

# The candidate undo. __START_TYPE__, __RULE_CREATED__ (1/0), __RULE_ENABLED__, __RULE_PROFILE__ from the baseline.
UNDO_PS = r"""
$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'
$done = [ordered]@{}
$key = [Text.Encoding]::ASCII.GetString([Convert]::FromBase64String('__KEY_B64__')).Trim()
Set-Service -Name sshd -StartupType __START_TYPE__
$done.start_type = '__START_TYPE__'
if ('__RULE_CREATED__' -eq '1') {
    Remove-NetFirewallRule -Name OpenSSH-Server-In-TCP; $done.rule = 'removed'
} else {
    Set-NetFirewallRule -Name OpenSSH-Server-In-TCP -Enabled __RULE_ENABLED__ -Profile __RULE_PROFILE__
    $done.rule = 'restored'
}
$f = Join-Path $env:ProgramData 'ssh\administrators_authorized_keys'
$lines = @([IO.File]::ReadAllText($f) -split "`r?`n" | Where-Object { $_.Trim() -ne '' -and $_.Trim() -cne $key })
[IO.File]::WriteAllText($f, (($lines -join "`r`n") + "`r`n"), (New-Object Text.UTF8Encoding $false))
$done.key = 'removed'
[pscustomobject]$done | ConvertTo-Json -Compress
"""

ADD_CONTENT_PS = (
    "$ErrorActionPreference = 'Stop'; "
    "$k = [Text.Encoding]::ASCII.GetString([Convert]::FromBase64String('__KEY_B64__')).Trim(); "
    "Add-Content -Force -Path $env:ProgramData\\ssh\\administrators_authorized_keys -Value $k; "
    "icacls.exe \"$env:ProgramData\\ssh\\administrators_authorized_keys\" /inheritance:r /grant 'Administrators:F' "
    "/grant 'SYSTEM:F' | Out-Null; 'ok'")
# the key-writing tail of SETUP_PS on its own (read with BOM detection, one key per CRLF line, UTF-8, ACL)
NORMALISE_PS = ("$ErrorActionPreference = 'Stop'; $done = [ordered]@{}; "
                "$key = [Text.Encoding]::ASCII.GetString([Convert]::FromBase64String('__KEY_B64__')).Trim()\n"
                "$f = Join-Path" + SETUP_PS.split("$f = Join-Path", 1)[1])


def b64(text: str) -> str:
    return base64.b64encode(text.encode("ascii")).decode("ascii")


def ps_enc(script: str, timeout: float = 120.0) -> dict:
    """Windows PowerShell with -EncodedCommand: multi-line scripts and quotes arrive unchanged."""
    enc = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    return L.run([PS_EXE, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", enc],
                 timeout=timeout)


def ps_json(script: str, timeout: float = 120.0):
    r = ps_enc(script, timeout)
    line = (r["stdout"] or "").strip().splitlines()[-1:] or [""]
    try:
        return json.loads(line[0]) if line[0] else {"error": L.brief(r, 600)}
    except ValueError:
        return {"error": L.brief(r, 600)}


def write_outcome(r: dict) -> str:
    """succeeded / denied (an access-denied text) / error (failed for another reason: proves nothing)."""
    if r.get("rc") == 0:
        return "succeeded"
    text = f"{r.get('stderr') or ''} {r.get('stdout') or ''}".lower()
    if r.get("rc") is not None and any(m in text for m in ("denied", "permissiondenied", "unauthorizedaccess")):
        return "denied"
    return "error"


def read_state(ctx) -> dict:
    keys = L.ADMIN_KEYS.read_bytes() if L.ADMIN_KEYS.exists() else b""
    sec = g1win.file_security(str(L.ADMIN_KEYS)) if L.ADMIN_KEYS.exists() else {}
    eff = ctx.sshd.effective()["config"]
    return {"service_rule": ps_json(STATE_PS, 60), "admin_keys_sha256": L.sha(keys),
            "admin_keys_lines": len([x for x in keys.splitlines() if x.strip()]),
            "admin_keys_owner": sec.get("owner"), "admin_keys_sddl": sec.get("sddl"),
            "sshd_config_sha256": L.sha(L.SSHD_CONFIG.read_bytes()),
            "passwordauthentication": eff.get("passwordauthentication"),
            "kbdinteractiveauthentication": eff.get("kbdinteractiveauthentication")}


def comparable(st: dict) -> dict:
    sr = st.get("service_rule") or {}
    return {"StartType": sr.get("StartType"), "RuleExists": sr.get("RuleExists"), "RuleEnabled": sr.get("RuleEnabled"),
            "RuleProfile": sr.get("RuleProfile"), "admin_keys_sha256": st.get("admin_keys_sha256"),
            "sshd_config_sha256": st.get("sshd_config_sha256")}


def profile_set(text) -> set:
    return {p.strip() for p in str(text or "").split(",") if p.strip()}


def restore_admin_keys(raw: bytes) -> dict:
    L.ADMIN_KEYS.write_bytes(raw)
    return L.brief(L.run(["icacls.exe", str(L.ADMIN_KEYS), "/inheritance:r", "/grant:r", f"*{ADMINS_SID}:F",
                          f"*{SYSTEM_SID}:F"], timeout=60), 300)


def login_A(ctx, key: str) -> dict:
    r = L.win_ssh(ctx.state, "whoami", key=key, timeout=45)
    out = (r.get("stdout_bytes") or b"").decode("utf-8", "replace").strip()
    return {"rc": r["rc"], "ok": whoami_ok(out, ctx.A["name"]), "stderr": L.clip(r["stderr"], 300)}


def file_form(raw: bytes) -> dict:
    return {"bytes": len(raw), "bom": raw[:3].hex() if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or raw[:3] ==
            b"\xef\xbb\xbf" else None, "ends_with_newline": raw.endswith(b"\n"), "nul_bytes": raw.count(b"\x00"),
            "sha256": L.sha(raw)}


def forms_of(keys: list) -> dict:
    crlf = "".join(k + "\r\n" for k in keys)
    return {"crlf_ascii": crlf.encode("ascii"), "no_final_newline": "\r\n".join(keys).encode("ascii"),
            "utf16le_bom": b"\xff\xfe" + crlf.encode("utf-16-le")}


def wsl_password_login(ctx, user: str, password: str, method: str) -> dict:
    """ssh from WSL as `user` with only `method` (password or keyboard-interactive); the password comes from an
    SSH_ASKPASS helper in a 0700 temp folder that is removed at once; it never appears on a command line."""
    script = (
        "umask 077; d=$(mktemp -d /tmp/gate1/pw.XXXXXX)\n"
        f"printf '%s' '{b64(password)}' | base64 -d > \"$d/pw\"\n"
        "printf '#!/bin/sh\\ncat \"%s/pw\"\\necho\\n' \"$d\" > \"$d/askpass\"; chmod 700 \"$d/askpass\"\n"
        "SSH_ASKPASS=\"$d/askpass\" SSH_ASKPASS_REQUIRE=force ssh -F /dev/null -o StrictHostKeyChecking=yes "
        "-o UserKnownHostsFile=/tmp/gate1/known_hosts -o PubkeyAuthentication=no -o BatchMode=no "
        f"-o PreferredAuthentications={method} -o NumberOfPasswordPrompts=1 -o ConnectTimeout=10 "
        f"-T {user}@127.0.0.1 whoami < /dev/null > \"$d/out\" 2> \"$d/err\"\nrc=$?\n"
        "printf 'GATE1_RC=%s\\nGATE1_OUT_B64=%s\\nGATE1_ERR_B64=%s\\n' \"$rc\" \"$(base64 -w0 < \"$d/out\")\" "
        "\"$(base64 -w0 < \"$d/err\")\"\nrm -rf \"$d\"\n")
    r = ctx.wsl.run(script, user="opener", timeout=60)
    kv = L.parse_kv(r["stdout"])
    out = L.dec(base64.b64decode(kv.get("GATE1_OUT_B64", "") or b"")).strip()
    err = L.dec(base64.b64decode(kv.get("GATE1_ERR_B64", "") or b"")).strip()
    rc = int(kv["GATE1_RC"]) if kv.get("GATE1_RC", "").lstrip("-").isdigit() else None
    low = err.lower()  # the server answered and refused at the auth stage (not a refused or timed-out connection)
    refused = rc not in (None, 0) and ("permission denied" in low or "no more authentication methods" in low)
    res = {"method": method, "rc": rc, "ok": whoami_ok(out, user), "auth_refused": refused,
           "stderr": L.clip(L.scrub_text(err), 400)}
    if rc is None:
        res["wsl"] = L.brief(r, 400)
    return res


def config_variant(ctx, base: str, lines: list) -> dict:
    nl = "\r\n" if "\r\n" in base else "\n"
    ctx.sshd.write_config(nl.join([f"# gate1 P16 {L.now()}"] + list(lines)) + nl + base if lines else base)
    out = ctx.sshd.restart()
    eff = ctx.sshd.effective()["config"]
    out["effective"] = {k: eff.get(k) for k in ("passwordauthentication", "kbdinteractiveauthentication",
                                                "authenticationmethods", "pubkeyauthentication")}
    return out


def p16(ctx, rec):
    for cid, exp in (
            ("setup_needs_elevation", "every setup write (StartType, firewall rule profile, network category no-op, "
                                      "administrators_authorized_keys, sshd_config) fails from A's filtered token and "
                                      "from the standard user B, while the same writes succeed elevated"),
            ("elevated_setup_applies", "one elevated script leaves sshd Running with StartType Automatic, the rule "
                                       "Enabled for exactly Domain,Private, the key in administrators_authorized_keys "
                                       "with SYSTEM + Administrators only, and A logs in with the new key"),
            ("normalising_key_writer", "the normalising writer (read with BOM detection, one key per CRLF line, UTF-8 "
                                       "without BOM, then the ACL) leaves both the new and the old key working on all "
                                       "three existing file forms"),
            ("password_login_off", "with PasswordAuthentication no and KbdInteractiveAuthentication no, B's correct "
                                   "password fails over both `password` and `keyboard-interactive`; positive control: "
                                   "with the baseline config the same password logs in over `password`"),
            ("undo_restores_baseline", "after the undo script StartType, rule, administrators_authorized_keys and "
                                       "sshd_config equal the baseline, the new key no longer logs in and kA still does")):
        rec.declare(cid, exp)
    keydir = Path(ctx.A["key"]).parent
    kp = keydir / "kP16"
    for p in (kp, Path(str(kp) + ".pub")):
        if p.exists():
            p.unlink()
    kg = L.run([L.KEYGEN_EXE, "-q", "-t", "ed25519", "-N", "", "-C", "gate1-kP16", "-f", kp], timeout=60)
    pub = Path(str(kp) + ".pub").read_text(encoding="ascii").strip() if kg["rc"] == 0 else ""
    rec.obs("key", {"rc": kg["rc"], "stderr": L.clip(kg["stderr"], 200), "pub_prefix": pub[:40]})
    base_cfg = ctx.sshd.config()
    base_keys = L.ADMIN_KEYS.read_bytes()
    baseline = read_state(ctx)
    rec.obs("baseline", baseline)
    sr0 = baseline.get("service_rule") or {}
    elevated_ok, attempts, changed, cmds = {}, {}, {}, []
    if not pub:
        rec.obs("skipped", "ssh-keygen failed: the setup, undo and key-writer steps need the new key")
    try:
        with rec.step("needs_elevation"):
            cmds = [
                {"name": "set_start_type", "argv": PSX + ["Set-Service -Name sshd -StartupType Automatic "
                                                          "-ErrorAction Stop; 'changed'"]},
                {"name": "set_rule_profile", "argv": PSX + [f"Set-NetFirewallRule -Name {RULE} -Profile Domain,Private "
                                                            "-ErrorAction Stop; 'changed'"]},
                {"name": "network_category_noop", "argv": PSX + [NETCAT_NOOP]},
                {"name": "append_admin_keys", "argv": PSX + [f"Add-Content -LiteralPath '{L.ADMIN_KEYS}' -Value "
                                                             "'# gate1-p16-must-fail' -ErrorAction Stop; 'changed'"]},
                {"name": "append_sshd_config", "argv": PSX + [f"Add-Content -LiteralPath '{L.SSHD_CONFIG}' -Value "
                                                              "'# gate1-p16-must-fail' -ErrorAction Stop; 'changed'"]}]
            attempts = {}
            for acct in ("Am", "B"):
                res = ctx.actors.run(acct, "run_cmds", {"cmds": cmds}, timeout=240)
                attempts[acct] = {"token": (res.get("identity") or {}).get("token"), "error": res.get("error"),
                                  "results": {r.get("name"): {k: (L.clip(r.get(k), 1500) if k == "stderr" else r.get(k))
                                                              for k in ("rc", "stdout", "stderr", "timed_out")}
                                              for r in (res.get("results") or [])}}
            after = read_state(ctx)
            changed = {k: (comparable(baseline)[k], v) for k, v in comparable(after).items()
                       if comparable(baseline)[k] != v}
            rec.obs("non_elevated_attempts", attempts)
            rec.obs("changed_by_non_elevated", changed)
            if changed:  # a write got through: put the baseline back before anything else
                if L.ADMIN_KEYS.read_bytes() != base_keys:
                    rec.obs("restore_keys_after_leak", restore_admin_keys(base_keys))
                if ctx.sshd.config() != base_cfg:
                    ctx.sshd.write_config(base_cfg)
                rec.obs("restore_after_leak", L.brief(L.ps(
                    f"Set-Service sshd -StartupType {sr0.get('StartType') or 'Manual'}; "
                    f"Set-NetFirewallRule -Name {RULE} -Profile {','.join(sorted(profile_set(sr0.get('RuleProfile')))) or 'Any'}; 'ok'",
                    90), 300))
            elevated_ok["network_category_noop"] = L.brief(L.ps(NETCAT_NOOP, 90), 300)
        with rec.step("setup_script"):
            if not pub:
                raise RuntimeError("no new key")
            script = SETUP_PS.replace("__KEY_B64__", b64(pub))
            rec.obs("setup_script_text", script.replace(b64(pub), "<base64 of the pasted public key>"))
            ran = ps_json(script, 180)
            st = read_state(ctx)
            sr = st.get("service_rule") or {}
            sec = g1win.file_security(str(L.ADMIN_KEYS))
            trustees = dacl_trustees(sec.get("sddl", ""))
            login_new = login_A(ctx, str(kp)) if pub else {"ok": None}
            login_old = login_A(ctx, ctx.A["key"])
            applied = {"script": ran, "state": st, "trustees": trustees, "login_new_key": login_new,
                       "login_kA": login_old}
            elevated_ok.update(script_ran="error" not in (ran or {"error": 1}), start_type=sr.get("StartType"),
                               rule_profile=sr.get("RuleProfile"))
            ok = (sr.get("Status") == "Running" and sr.get("StartType") == "Automatic"
                  and sr.get("RuleEnabled") == "True" and profile_set(sr.get("RuleProfile")) == {"Domain", "Private"}
                  and bool(trustees) and set(trustees) <= {"SY", "BA", SYSTEM_SID, ADMINS_SID}
                  and login_new.get("ok") is True and login_old.get("ok") is True)
            rec.check("elevated_setup_applies", ok if pub else None, applied)
            nc = elevated_ok.get("network_category_noop") or {}
            pos = (elevated_ok.get("script_ran") and nc.get("rc") == 0)
            domain_net = "domain network" in (nc.get("stdout") or "")  # nothing to rewrite there: not a write
            outcome = {acct: {name: write_outcome(r) for name, r in a["results"].items()
                              if not (domain_net and name == "network_category_noop")}
                       for acct, a in attempts.items()}
            flat = [o for v in outcome.values() for o in v.values()]
            complete = bool(cmds) and set(outcome) == {"Am", "B"} and all(
                len(v) == len(cmds) - (1 if domain_net else 0) for v in outcome.values())
            verdict = None
            if changed or "succeeded" in flat:
                verdict = False  # a non-elevated write went through: a finding whatever the control says
            elif pos and complete and all(o == "denied" for o in flat):
                verdict = True  # anything else ("error": failed for another reason) stays NOT_PROVEN
            rec.check("setup_needs_elevation", verdict,
                      {"outcome": outcome, "changed_by_non_elevated": changed, "elevated_positive_control":
                          {"script_ran": elevated_ok.get("script_ran"), "network_category_noop": nc}})
            rec.info("network_category", {"elevated_noop_write": nc,
                                          "non_elevated": {a: (attempts[a]["results"].get("network_category_noop") or {})
                                                           for a in attempts}},
                     "fact: the category as read and whether rewriting it needs elevation (no category is changed)")
        with rec.step("undo"):
            if not pub:
                raise RuntimeError("no new key")
            undo = (UNDO_PS.replace("__KEY_B64__", b64(pub)).replace("__START_TYPE__", sr0.get("StartType") or "Manual")
                    .replace("__RULE_CREATED__", "0" if sr0.get("RuleExists") else "1")
                    .replace("__RULE_ENABLED__", "True" if sr0.get("RuleEnabled") == "True" else "False")
                    .replace("__RULE_PROFILE__", ",".join(sorted(profile_set(sr0.get("RuleProfile")))) or "Any"))
            ran = ps_json(undo, 180)
            st = read_state(ctx)
            diff = {k: (comparable(baseline)[k], v) for k, v in comparable(st).items() if comparable(baseline)[k] != v}
            gone = login_A(ctx, str(kp)) if pub else {"ok": None}
            still = login_A(ctx, ctx.A["key"])
            rec.check("undo_restores_baseline", (not diff and gone.get("ok") is False and still.get("ok") is True)
                      if pub else None, {"script": ran, "differences": diff, "login_removed_key": gone,
                                         "login_kA": still, "undo_text": undo.replace(b64(pub), "<base64 key>")})
        with rec.step("key_appenders"):
            if not pub:
                raise RuntimeError("no new key")
            keys = [x.strip() for x in base_keys.decode("ascii", "replace").splitlines() if x.strip()]
            matrix = []
            for form, raw in forms_of(keys).items():
                for writer, template in (("add_content_documented", ADD_CONTENT_PS), ("normalising", NORMALISE_PS)):
                    restore_admin_keys(raw)
                    ran = L.brief(ps_enc(template.replace("__KEY_B64__", b64(pub)), 120), 300)
                    after_raw = L.ADMIN_KEYS.read_bytes()
                    matrix.append({"form": form, "writer": writer, "writer_rc": ran.get("rc"),
                                   "writer_stderr": ran.get("stderr"), "before": file_form(raw),
                                   "after": file_form(after_raw), "new_key": login_A(ctx, str(kp)),
                                   "old_key": login_A(ctx, ctx.A["key"])})
            rec.obs("key_appenders", matrix)
            norm = [m for m in matrix if m["writer"] == "normalising"]
            rec.check("normalising_key_writer", all(m["new_key"]["ok"] and m["old_key"]["ok"] for m in norm)
                      if pub and len(norm) == 3 else None,
                      [{k: m[k] for k in ("form", "writer_rc", "after", "new_key", "old_key")} for m in norm])
            rec.info("add_content_documented", [{"form": m["form"], "new_key_ok": m["new_key"]["ok"],
                                                 "old_key_ok": m["old_key"]["ok"], "after": m["after"]}
                                                for m in matrix if m["writer"] == "add_content_documented"],
                     "fact: Microsoft's documented `Add-Content -Force` on each existing file form")
    finally:
        rec.obs("restore_admin_keys", restore_admin_keys(base_keys))
        st = read_state(ctx)
        sr = st.get("service_rule") or {}
        if sr.get("StartType") != sr0.get("StartType") or sr.get("RuleProfile") != sr0.get("RuleProfile") \
                or sr.get("RuleEnabled") != sr0.get("RuleEnabled"):
            rec.obs("restore_service_rule", L.brief(L.ps(
                f"Set-Service sshd -StartupType {sr0.get('StartType') or 'Manual'}; "
                f"Set-NetFirewallRule -Name {RULE} -Enabled {'True' if sr0.get('RuleEnabled') == 'True' else 'False'} "
                f"-Profile {','.join(sorted(profile_set(sr0.get('RuleProfile')))) or 'Any'}; 'ok'", 90), 300))
    with rec.step("password_off"):
        pw = ctx.actors.passwords.get("B")
        if ctx.wsl is None or not pw:
            rec.check("password_login_off", None, {"why": "no WSL opener or no password for B"})
        else:
            b_name = ctx.B["name"]
            variants = []
            try:
                for label, lines in (("baseline", []), ("password_no_only", [INSTALLED_BY_US[0]]),
                                     ("installed_by_us", list(INSTALLED_BY_US))):
                    v = {"variant": label, "config": config_variant(ctx, base_cfg, lines)}
                    v["logins"] = [wsl_password_login(ctx, b_name, pw, m) for m in ("password", "keyboard-interactive")]
                    variants.append(v)
            finally:
                if ctx.sshd.config() != base_cfg:
                    ctx.sshd.write_config(base_cfg)
                    rec.obs("config_restored", ctx.sshd.restart())
            rec.obs("password_variants", variants)
            by = {v["variant"]: {x["method"]: x for x in v["logins"]} for v in variants}
            control = ((by.get("baseline") or {}).get("password") or {}).get("ok")
            last = by.get("installed_by_us") or {}
            methods = ("password", "keyboard-interactive")
            verdict = None  # a transport failure or a missing login stays NOT_PROVEN
            if any((last.get(m) or {}).get("ok") for m in methods):
                verdict = False  # the password logged in with password login turned off
            elif control and all((last.get(m) or {}).get("auth_refused") for m in methods):
                verdict = True
            rec.check("password_login_off", verdict,
                      {"positive_control": (by.get("baseline") or {}).get("password"), "installed_by_us": last})
            rec.info("password_no_alone", by.get("password_no_only"),
                     "fact: with `PasswordAuthentication no` alone, does `keyboard-interactive` still take a password?")
    with rec.step("user_key_owner"):
        c_keys = Path(ctx.C.get("profile") or "") / ".ssh" / "authorized_keys"
        probe_file = L.WORK / "p16-elevated-owner.txt"
        probe_file.write_text("gate1\r\n", encoding="ascii")
        rec.info("elevated_write_owner", {"owner": g1win.file_security(str(probe_file)).get("owner"),
                                          "nodefaultadminowner": ctx.state.get("nodefaultadminowner_baseline")},
                 "fact: the owner a file gets when this elevated administrator creates it (Windows client SKUs "
                 "default to the creating account, server SKUs to Administrators)")
        if ctx.wsl is None or not c_keys.exists():
            rec.info("user_key_owner_rule", {"why": "no WSL opener or C has no authorized_keys"})
        else:
            rows = []
            try:
                for label, sid in (("C_itself", ctx.C["sid"]), ("Administrators", ADMINS_SID), ("SYSTEM", SYSTEM_SID),
                                   ("A_admin_account", ctx.A["sid"])):
                    set_owner = L.brief(L.run(["icacls.exe", str(c_keys), "/setowner", f"*{sid}"], timeout=60), 200)
                    mark = ctx.sshd.log_mark()
                    r = ctx.wsl.ssh(ctx.C["name"], "whoami", timeout=45)
                    out = (r.get("stdout_bytes") or b"").decode("utf-8", "replace").strip()
                    rows.append({"owner": label, "set_owner": set_owner,
                                 "owner_read": g1win.file_security(str(c_keys)).get("owner"),
                                 "login_ok": whoami_ok(out, ctx.C["name"]), "rc": r.get("rc"),
                                 "stderr": L.clip(r.get("stderr"), 200),
                                 "sshd_log": ctx.sshd.log_since(mark, "owner|permission|authorized_keys", 8)})
            finally:
                rows.append({"restore": L.brief(L.run(["icacls.exe", str(c_keys), "/setowner", f"*{ctx.C['sid']}"],
                                                      timeout=60), 200)})
            rec.info("user_key_owner_rule", rows,
                     "fact: which owner of a standard user's authorized_keys sshd accepts; by Win32-OpenSSH's file "
                     "check the user, Administrators and SYSTEM pass and another administrator's account does not")


PROBES = {
    "P16": ("Windows setup for inbound links: elevation, one setup script, key writers, password login off, undo",
            "Owner's choice 2026-12-08 (one button plus copyable commands): the platform facts behind the elevated "
            "setup and its undo", p16),
}
