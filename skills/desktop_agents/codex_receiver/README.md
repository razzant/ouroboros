# Local Codex peer inbox

This optional receiver lets Ouroboros offer a signed message to a particular **running Codex turn**. It uses two Codex command hooks and one local stdio MCP server. You choose where to configure them and what to approve. Desktop agents does not install the receiver, write Codex settings, or change trust, tool approvals or credentials.

## Configure one scope

Use local Codex on macOS or Linux and an absolute path to a trusted Python 3.10+ executable. Run Codex and Ouroboros as the same OS user. The default Ouroboros data directory is `~/Ouroboros/data` (resolved by Python for that user). For another installation, add `--data-root '/absolute/path/to/data'` after the mode in both hook commands and append `"--data-root", "/absolute/path/to/data"` to the MCP `args` array. Use the same root that the sending installation uses, with no `..` components. An MCP tool call cannot set this path.

1. Start with a trusted test folder and synthetic chats. Keep a private copy of the reviewed [`inbox.py`](inbox.py) in a permanent directory you own, outside repos, the app, its data and skill directories, caches, temporary folders and test or task workspaces. The copy must outlive every Codex configuration that references it, including after Update, Uninstall, Reset all data and test cleanup. Name it `inbox-<sha256>.py` using the SHA-256 of its contents. Verify the copy's bytes before using it. Keep its directory owner-only (`0700`), keep the file readable only by you, and never edit a copy in place. Codex does not check the file against its name.
2. Choose **one** Codex scope for both hooks and the server. Add the entries to the existing files without replacing unrelated settings:

   | Scope | Command hooks | Stdio MCP |
   |---|---|---|
   | Selected trusted test folder | `.codex/hooks.json` | `.codex/config.toml` |
   | User scope, only if you separately choose profile-wide reach | `$CODEX_HOME/hooks.json` | `$CODEX_HOME/config.toml` |

   When `CODEX_HOME` is unset, the user directory is `~/.codex`. Project entries apply to that trusted project layer (including its subdirectories), not just one chat. User entries can apply across projects, including outside trusted projects, and to other local Codex clients sharing that profile. Codex combines matching hooks from multiple sources. Use one definition per event and one MCP entry: do not register this receiver in both scopes, duplicate the hooks inline under `[hooks]`, or leave an earlier receiver enabled alongside it.
3. Edit the two files yourself. Replace the example paths with literal absolute paths to the interpreter and the **same** reviewed copy in all three commands. The command hooks take shell-quoted literal paths; the MCP command and arguments are separate TOML strings. Use no path lookup, shell expansion, or executable from the project itself.

```json
{
  "hooks": {
    "PreModelRequest": [{"hooks": [{
      "type": "command",
      "command": "'/absolute/bin/python3' -I -B '/absolute/private/inbox-SHA256.py' pre-model-request || exit 1",
      "timeout": 1
    }]}],
    "PostToolUse": [{"hooks": [{
      "type": "command",
      "command": "'/absolute/bin/python3' -I -B '/absolute/private/inbox-SHA256.py' post-tool-use || exit 1",
      "timeout": 1
    }]}]
  }
}
```

```toml
[mcp_servers.ouroboros_peer_inbox]
command = "/absolute/bin/python3"
args = ["-I", "-B", "/absolute/private/inbox-SHA256.py", "mcp"]
default_tools_approval_mode = "prompt"
```

Keep `|| exit 1` last, **after** any `--data-root` argument. Python exits with code 2 when it cannot open a script. Codex interprets that code as hook feedback and can replace a tool's result. With the default `Continue` failure policy, the shell's exit code 1 reports a failed hook and Codex keeps the tool result. Leave blocking on failure off for both hooks. If the receiver goes missing, disable its entries and inspect the paths before re-enabling it.

4. In the Codex desktop app, select **Review hooks** in the composer or open **Hooks** in **Settings**. In **Settings**, check that `ouroboros_peer_inbox` appears under **MCP servers**. In the Codex CLI, use `/hooks` to check the hooks and `/mcp` to check the server. Review and trust the two exact hook commands yourself. The example prompts while you review the tool. For delivery without per-letter prompts, only you can choose a persistent approval for this server's `read_letter` alone through Codex's normal controls, if your policy permits it. Keep the general approval policy unchanged. If approval is still required each time, unattended delivery is unavailable. Review the interpreter, script bytes, data root and configuration on every change; for changed bytes use a new hash-named copy and review both updated hooks. Use a fresh test turn after loading changes: already-open turns may retain the old configuration.

The resolved `state/skills/desktop_agents` directory under the selected data root must belong to you. Each ancestor must belong to you or root and may not be group- or world-writable unless sticky. The watcher creates the `codex-inbox` directory privately (`0700`). If the resolved path is inaccessible or exceeds the 103-byte Unix socket limit for a turn locator, use an appropriate private data location; do not change shared directory permissions to make it work.

## What crosses the boundary

- `PreModelRequest` announces only a digest of a matching main thread and turn to the watcher. `PostToolUse` can add only a fixed availability notice after a supported tool finishes. Codex can supply tool arguments, results and transcript paths in hook input; the receiver does not use or forward those fields. Neither hook carries the letter or approves an action.
- Only the separate `read_letter` stdio tool can take the text. It takes no arguments and matches the exact turn using host metadata. Taking a letter consumes the pending offer and attempts to acknowledge delivery, so the tool declares `readOnlyHint: false` and `idempotentHint: false`. The result is labelled as a peer message and has no user authority. Codex may retain it in the transcript, send it as model context, or use it under its own [memory settings](https://learn.chatgpt.com/docs/customization/memories#app-configure-local-memories). Approve reads only in chats where that disclosure is appropriate.
- The skill keeps offered text in watcher memory and hands it over through a local one-use Unix socket. It creates no external endpoint and the receiver stores no letter file. Other software already running as your OS user is outside this boundary. An acknowledgment means the receiver flushed a tool result for Codex; check the addressed turn to see whether the model used it. An offer can remain available after the sender's wait. Follow the same reference; if the receipt is unconfirmed, do not resend or switch transports.
- The receiver needs another supported tool boundary in that turn, matching metadata, and a timely approved call. It does not interrupt long commands, wake idle chats, queue a new turn, or attribute a shared reply. The native MCP metadata that ties the tool call to the hook (`params._meta.threadId` and matching `x-codex-turn-metadata` with `thread_id` and `turn_id`) was observed on an isolated Codex CLI 0.178.0 App Server. The direct configuration loaded in a separate, isolated App Server test using a bundled 0.178.0-alpha.5 executable. Delivery and approvals in an actual Desktop chat still need qualification. Missing or incompatible metadata leaves the letter unavailable. Windows and cloud-run hooks are outside this receiver's scope.

## Disable or remove

Disable both hooks using Codex's hook controls, or remove only their two entries from the chosen layer. Disable or remove `mcp_servers.ouroboros_peer_inbox` in that same layer. Reload Codex when it will not interrupt work. Verify the hooks and tool no longer appear in a fresh turn before removing the private script copy. Turning Desktop agents Off stops its offers but leaves your Codex configuration in place. A tool result already written stays subject to Codex's own history and retention; disconnecting cannot recall it.

Codex references: [command hooks, scopes and review](https://learn.chatgpt.com/docs/hooks) · [local stdio MCP, scopes and approvals](https://learn.chatgpt.com/docs/extend/mcp).
