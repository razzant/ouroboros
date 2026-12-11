"""Windows hosting: the Copy commands, the steps of a Setup plan as text the owner pastes into PowerShell.

They perform what the elevated setup script does, with its own functions (``win_hosting_script``): system paths in a
block for a PowerShell window opened with Run as administrator, the account's own key file in a block for that
account's own normal window. The text holds no double quote, no ``>`` and no localized group name (SIDs instead); a
key line is added in ASCII and every other line of a key file is kept byte for byte.
"""

from __future__ import annotations

from ouroboros.win_hosting_script import (
    CAPABILITY,
    CONFIG_PS,
    EXPECT_PS,
    INIT_PS,
    KEYS_PS,
    NETWORK_ID,
    PASSWORD_LINES,
    RULE_NAME,
    RULE_PS,
    SID_ADMINS,
    SID_OPENSSH_USERS,
    SID_SYSTEM,
    USER_SID,
    WRITE_PS,
    ps_quote,
)


def _comment(text: str) -> str:
    return "# " + text


def _key_lines(plan: dict, target: str, *, own: bool) -> list[str]:
    """Write the key into ``target`` under the one trust rule of stored key lines (``Get-KeysFileProblem``, as
    ``win_hosting.keys_file_problem``): lines another account could have changed are never carried into the file the
    block then protects. Such a file stays as it is and the block stops before any change, as Setup refuses it."""
    sid = plan["target_sid"]
    trusted = f"@({ps_quote(sid)}, {ps_quote(SID_SYSTEM)}, {ps_quote(SID_ADMINS)})"
    what = "your key file" if own else "the shared admin key file"
    guard = [f"$bad = Get-KeysFileProblem $f {trusted}", f"if ($bad) {{ throw ('{what} stays as it is: ' + $bad) }}"]
    return [f"$k = [Text.Encoding]::ASCII.GetString([Convert]::FromBase64String({ps_quote(plan['key_b64'])}))",
            f"$f = {target}", *guard,
            "$null = Update-KeysFile $f $k @()"]


def _checked(path: str, args: str, what: str) -> str:
    """One native call in the Copy block (fixed arguments); a non-zero exit code stops the block, where ``exit``
    would close the administrator window."""
    return f"& {ps_quote(path)} {args}; if ($LASTEXITCODE) {{ throw ('{what} exited with code ' + $LASTEXITCODE) }}"


def _icacls(paths: dict, *args: str) -> str:
    return _checked(paths["icacls"], " ".join(args), "icacls")


# Steps that install the SSH server or edit sshd_config: the account's block, which those facts decide, is made only
# from a plan read after them, so it always runs the full check (``_expect_lines``) and never a key path read before.
_SERVER_EDITS = frozenset({"install_capability", "password_off"})
_SERVICE_LINES = ["Set-Service -Name sshd -StartupType Automatic", "Start-Service -Name sshd"]
_WRITER = "# The key file writer Ouroboros uses: it adds one line and keeps every other line byte for byte."


def _literal(value: object) -> str:
    """A ``$true``/``$false``/``$null`` or quoted string for one fact the plan was made from."""
    return "$null" if value is None else ("$true" if value else "$false") if isinstance(value, bool) else ps_quote(str(value))


def _expect_lines(plan: dict) -> list[str]:
    """Stop before the first change when the SSH server, its settings or the administrators' key file are no longer
    what the plan was made from, with Setup's own check (``Test-ChangedSinceCheck``). Both blocks run it: those facts
    decide whether Ouroboros may change the server and which key file sshd reads for the account, so commands copied
    earlier never edit a server set up by hand since nor write a key file sshd no longer reads."""
    expect, paths = dict(plan["params"].get("expect") or {}), plan["paths"]
    return [*EXPECT_PS.strip().splitlines(),
            _comment("Stop here, before any change, if the SSH server or its settings changed since Ouroboros read them."),
            f"if (Test-ChangedSinceCheck {_literal(expect.get('service_exists'))} {_literal(expect.get('config_sha256'))} "
            f"{ps_quote(paths['sshd_config'])} {_literal(expect.get('admin_keys_exists'))} {ps_quote(paths['admin_keys'])}) "
            "{ throw 'the SSH server or its settings changed since these commands were copied, so nothing was changed: "
            "press Copy commands again' }"]


def _admin_lines(plan: dict) -> list[str]:
    """The elevated steps of ``plan`` in the setup script's order, on system paths only, after the check that the
    computer is still as the plan read it."""
    paths, sid, actions = plan["paths"], plan["target_sid"], list(plan["actions"])
    if not actions:
        return []
    lines: list[str] = _expect_lines(plan)
    if "admin_key" in actions or "password_off" in actions:
        lines += WRITE_PS.strip().splitlines()
    if "admin_key" in actions:
        lines += [_WRITER, *KEYS_PS.strip().splitlines()]
    if "password_off" in actions:
        lines += CONFIG_PS.strip().splitlines()
    gate = bool(plan.get("own_install")) and "service" in actions
    if "firewall" in actions or "install_capability" in actions or gate:
        lines += RULE_PS.strip().splitlines()
    if "install_capability" in actions:
        lines += [*INIT_PS.strip().splitlines(),
                  _comment("Install the OpenSSH Server that comes with Windows, then write its configuration and"),
                  _comment("host keys before it ever starts; a configuration already there is kept."),
                  f"if (-not (Test-Path -LiteralPath {ps_quote(paths['sshd'])})) "
                  f"{{ Add-WindowsCapability -Online -Name {ps_quote(CAPABILITY)} | Out-Null }}",
                  f"Initialize-SshServer {ps_quote(paths['ssh_dir'])} {ps_quote(paths['sshd_config'])} "
                  f"{ps_quote(paths['sshd_config_default'])} {ps_quote(paths['ssh_keygen'])} {ps_quote(paths['icacls'])}"]
    if "password_off" in actions:
        lines += [_comment("Turn off password login on the SSH server Ouroboros installed."),
                  f"$edited = Add-ConfigBlock {ps_quote(paths['sshd_config'])}"]
    if "admin_key" in actions:
        lines += [_comment("Authorize the other computer's key for every administrator account on this computer."),
                  *_key_lines(plan, ps_quote(paths["admin_keys"]), own=False),
                  _icacls(paths, "$f", "/setowner", f"*{SID_ADMINS}"),
                  _icacls(paths, "$f", "/inheritance:r", "/grant:r", f"*{SID_ADMINS}:F", "/grant:r", f"*{SID_SYSTEM}:F")]
    if "add_585" in actions:
        lines += [_comment("Let this account sign in over SSH: add it to the OpenSSH Users group, by SID."),
                  f"try {{ Add-LocalGroupMember -SID {ps_quote(SID_OPENSSH_USERS)} -Member {ps_quote(sid)} }} "
                  "catch { if ([string]$_.FullyQualifiedErrorId -notlike 'MemberExists*') { throw } }"]
    if "network_private" in actions:
        for network in plan["networks"]:
            ident = network.get("id") if isinstance(network, dict) else None
            if not (isinstance(ident, str) and NETWORK_ID.fullmatch(ident)):
                raise ValueError("a network is named by its connection profile id")
            lines += [_comment("Mark a network you ticked as a home or work (Private) network."),
                      f"Get-NetConnectionProfile | Where-Object {{ [string]$_.InstanceID -ceq {ps_quote(ident)} -and "
                      "[string]$_.NetworkCategory -ceq 'Public' } | Set-NetConnectionProfile -NetworkCategory Private"]
    if "firewall" in actions:
        lines += [_comment("Open TCP port 22 on home and work networks only, never on public ones."),
                  "$fw = Set-SshRule",
                  "if ($fw.result -like 'skipped*') { Write-Warning ('the firewall rule ' + "
                  f"{ps_quote(RULE_NAME)} + ' is not an inbound rule for TCP port 22 only, so it stays as it is') }}"]
    if "password_off" in actions or gate:
        lines += [_comment("Check the configuration before the server runs with it."),
                  _checked(paths["sshd"], "-t", "sshd -t")]
    if gate:
        lines += [_comment("Start it only when nothing lets it answer on a public network."),
                  f"$open = Get-SshExposure {ps_quote(paths['sshd'])}", "if ($open) { throw $open }"]
    if "service" in actions:
        restart = " elseif ($edited) { Restart-Service -Name sshd }" if "password_off" in actions else ""
        lines += [_comment("Start the SSH server now and whenever Windows starts."), _SERVICE_LINES[0],
                  "if ([string](Get-Service -Name sshd).Status -cne 'Running') { Start-Service -Name sshd }" + restart]
    elif "password_off" in actions:
        lines.append("if ($edited -and [string](Get-Service -Name sshd).Status -ceq 'Running') "
                     "{ Restart-Service -Name sshd }")
    return lines


def _user_lines(plan: dict) -> list[str]:
    """The account's own key file, written by that account in its own unelevated window, after the same full check as
    the elevated block: the SSH server and the settings that make sshd read this file are still as Ouroboros read
    them (``_expect_lines``)."""
    paths, sid = plan["paths"], plan["target_sid"]
    if not USER_SID.fullmatch(sid):
        raise ValueError("the target account is not a user SID")
    return ["$ErrorActionPreference = 'Stop'",
            f"if ([Security.Principal.WindowsIdentity]::GetCurrent().User.Value -cne {ps_quote(sid)}) "
            "{ throw 'this block is for the account Ouroboros sets up: open PowerShell as that account' }",
            "if (([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole("
            "[Security.Principal.SecurityIdentifier]'S-1-5-32-544')) "
            "{ throw 'this block runs in a normal PowerShell window, without Run as administrator' }",
            *_expect_lines(plan), *WRITE_PS.strip().splitlines(), _WRITER,
            *KEYS_PS.strip().splitlines(),
            "$sshDir = Join-Path $HOME '.ssh'",
            "if (-not (Test-Path -LiteralPath $sshDir)) { New-Item -ItemType Directory -Path $sshDir | Out-Null }",
            *_key_lines(plan, "Join-Path $sshDir 'authorized_keys'", own=True),
            _icacls(paths, "$f", "/inheritance:r", "/grant:r", f"*{sid}:F", "/grant:r", f"*{SID_SYSTEM}:F",
                    "/grant:r", f"*{SID_ADMINS}:F")]


def _note_lines(plan: dict) -> list[str]:
    """Comment lines for what Copy commands leave to the owner: a server set up outside Ouroboros, password login
    on a server it adopted, and a key file Ouroboros does not write."""
    paths, lines = plan["paths"], []
    manual = [item for item in plan.get("manual", ()) if item in ("service_running_auto", "firewall_rule")]
    if manual:
        lines += [_comment("This SSH server was set up outside Ouroboros, which leaves it as it is."),
                  _comment("To change it yourself, in a PowerShell window opened with Run as administrator:")]
        if "service_running_auto" in manual:
            lines += [_comment("  " + line) for line in _SERVICE_LINES]
        if "firewall_rule" in manual:
            lines.append(_comment(f"  let the firewall rule {RULE_NAME} admit inbound TCP port 22 on Domain and "
                                  "Private networks only."))
    if plan.get("ownership") in ("adoptable", "ours") and not plan.get("own_install"):
        lines += [_comment("Password login on this SSH server stays as it was. To turn it off, add these lines"),
                  _comment(f"at the top of {paths['sshd_config']} and restart the sshd service:"),
                  *(_comment("  " + line) for line in PASSWORD_LINES)]
    if plan.get("key_by_hand"):
        if plan.get("key_file_by_match"):  # which block applies to this account is not read here: name no file
            probe = ps_quote(f"user={plan.get('login_name') or 'NAME'},host=localhost,addr=127.0.0.1")
            lines += [_comment("sshd_config sets AuthorizedKeysFile inside a Match block, so which file sshd reads for"
                               " this account"),
                      _comment("depends on that block; Ouroboros names none and writes no key. To see it, run in a"
                               " PowerShell window"),
                      _comment(f"opened with Run as administrator: & {ps_quote(paths['sshd'])} -T -C {probe} |"
                               " Select-String authorizedkeysfile"),
                      _comment("then add this line to that file:")]
        elif plan.get("key_file") != "unknown":  # a custom file, or an administrator's own file without the Match block
            lines += [_comment(f"sshd reads this account's keys from {plan.get('key_file_value') or 'another file'},"
                               " a file Ouroboros does not write."),
                      _comment("To let the other computer sign in, add this line to that file:")]
        else:
            lines += [_comment("Ouroboros could not read which key file sshd uses for this account, so it writes no"
                               " key."),
                      _comment("The AuthorizedKeysFile lines of sshd_config name it; add this line to that file:")]
        lines.append(_comment("  " + " ".join(str(plan.get("key_line", "")).split()[:2])))
    return lines


def copy_commands(plan: dict) -> str:
    """The Copy commands for ``plan``: the elevated steps in a block for a PowerShell window opened with Run as
    administrator (system paths only, in the setup script's order), then the account's own key file in a block for a
    normal window of that account; when the elevated block installs the server or edits sshd_config, the second block
    comes from a later Copy, read from the computer that block leaves. Each block runs as one script block, so a
    failed step stops the rest and leaves the window open; neither holds a blank line, which would end a pasted block
    early."""
    admin = _admin_lines(plan)
    lines = [_comment("Ouroboros: let your other computers connect to this one over SSH.")]
    if admin:
        lines += [_comment("Open PowerShell with Run as administrator, paste this block and press Enter."),
                  _comment("Each step checks what is already in place and can run again; a failed step stops the rest."),
                  "& {", "$ErrorActionPreference = 'Stop'", *admin, "}"]
    lines += _note_lines(plan)
    if plan.get("user_key") and admin and _SERVER_EDITS & set(plan["actions"]):
        lines += [_comment("Your own key file comes in a second block, made from the SSH server the block above"),
                  _comment("leaves: once it has run, press Copy commands again in Ouroboros for that block.")]
    elif plan.get("user_key"):
        lines += [_comment(("Then open" if admin else "Open") + " a normal PowerShell window as this account, without"
                           " Run as administrator,"),
                  _comment("paste this block and press Enter: it writes the key file in this account's own profile."),
                  "& {", *_user_lines(plan), "}"]
    lines.append(_comment("These commands fit this computer as Ouroboros read it just now. Afterwards open Ouroboros,"))
    lines.append(_comment("Settings, Host computer: the card reads this computer again."))
    return "\n".join(lines) + "\n"
