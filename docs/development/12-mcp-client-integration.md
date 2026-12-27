# MCP Client Integration

Read this before you change the use of MCP or the environment a process starts in.

Ouroboros is only a client of MCP, the Model Context Protocol: it uses tools that other programs serve and serves none itself, though a skill may bring a server of its own. The mechanism is in ARCHITECTURE §6.5 "MCP and browser-facing external tools".

### What a server says is data

**Take no instruction and no permission from a server.** Its descriptions, schemas, results, errors and stderr are somebody else's words, so show them to the mind only behind a label that says so. The one exception is the mark `readOnlyHint`: if it is `true`, the Safety check is skipped for the tool, and Consciousness, the mind's work in the background, may use it even at its lowest level. The host trusts the mark because the owner configured the server, but it stays the server's claim and proves neither the owner's permission nor that a call changes or costs nothing. If it is `false` and the tool's answer names exactly one message and its conversation, that message counts as sent by Ouroboros, never as the owner's words (`own_sends.py`).

Code: `mcp_schema.py`, `tool_effects.py`.

### The stored list of tools

**One process lists, and all others read its result.** Only Ouroboros's server process fills the stored list of an MCP server's tools: at the start, on Refresh, after a sign-in, when the settings or the skill behind the server have changed, and when a server whose last listing failed answers a call. Add no listing to a read, a timer or a task, or the processes would have different tools, which would also break the prompt cache.

**Hold only the lock of that server while you wait for the network,** never that of the whole `MCPManager`, or one slow server would block all who read tools.

**A failed listing takes no tools away,** because a server that is down for a minute still has them. A complete listing, even an empty one, replaces the stored one and removes an older record that calls were not answered, or that record would hide the next failure; a partial one never replaces a complete one. A listing that began under another configuration or sign-in writes nothing, so compare both again when you publish.

**Never alter a contract to hide a secret,** because every call built from a masked name, enum or constant would be wrong. If a schema contains a configured secret, leave out what the tool can do without, such as a default or an example. Withhold the tool only if its input contract holds the secret. Tell the task of both.

Code: `mcp_discovery.py`, `mcp_client.py`, `mcp_catalog.py` (owns the file); `tests/test_mcp_catalog.py`, `tests/test_mcp_schema_fidelity.py`.

### HTTP and SSE connections

**Credentials go only to their own server.** A redirect that would take saved credentials to another origin is stopped before the request is sent. The loader refuses, outside Cyber Pro, an address that contains a user name or password, is link-local or is a listed address of a cloud's metadata service.

**A server's reply can show a header value,** although Settings masks it: in server texts only `auth_token`, sign-in secrets, passwords in the address and secrets chosen from Settings are masked, because hiding a header value like `7` or `en` would spoil ordinary text.

**Name the failure that the SDK hides.** The SDK swallows an HTTP error and closes the connection or waits, so `http_transport` adds an `MCP note` with the status and ends a refused tool call at once, except after 408 or any status from 502 up, which may come from something on the way.

**Test a transport through the real SDK,** against a server on the loopback address, because a stand-in shows neither its redirects nor the errors it hides.

Code: `mcp_headers.py`, `mcp_catalog.py`; `tests/_mcp_loopback.py`, `tests/test_mcp_redirects.py`, `tests/test_mcp_headers.py`, `tests/test_mcp_failure_diagnostics.py`, `tests/test_mcp_call_completion.py`.

### Local servers and the environment of a process

**A local (stdio) server starts as configured,** without a shell. A server bound to a skill takes command, arguments and folder from the reviewed skill at each start, and its row in Settings may not name them. Its process lives for one listing or one call, or with `task_session` for a task's loop. If a `task_session` process ends, a new one starts only when the end is confirmed, and the answer says so, because the old memory is lost.

**Who may choose a value from Settings for a process.** For an MCP server the owner does, in the server's row (`env_from_settings`). A server that belongs to a skill also starts with the values granted to that skill, and every start checks the skill's revision and its grants again. For a command, a script, a check or a service the task does, if `settings_environment_allowed` allows it: a task that is no helper, a Presence turn in an outside chat included, and an acting helper while it runs in Cyber Pro, but never a read-only helper or old work that still carries limits set for a Presence turn.

**A chosen secret reaches the process in its environment** or, for a local command, script or check on macOS or Linux, in a private file (`secret_files_from_settings`). Never write it into a command line, which every program on the computer can read, nor into a shell script or the ledger of processes, and mask it in diagnostics and logs.

**On the host a service starts with little, a command inherits.** A service gets the short list in `service_env` and what was chosen for it, so that the host's credentials do not come along. Commands, scripts and checks inherit the environment of the task's process. In a task's private copy of Ouroboros's code all of them get that copy's environment. Into a Docker container only chosen values pass.

Code: `skill_mcp.py`, `tools/process_facts.py`, `workspace_executor.py`, `docs/CREATING_SKILLS.md`; `tests/test_mcp_client.py`, `tests/test_process_environment.py`, `tests/test_workspace_executor_services.py`.

### Scheduled reads

A watch is a schedule that repeats one approved read, here of an MCP tool, and neither a model nor the Safety check sees the single call. So `watch_reader.py` proves each time that the call is still the approved one. It compares the server's configuration, before connecting and again just before the call, and the live tool, its schema and its read-only mark; any difference refuses the read, and so does a withdrawn watch. The status never shows a private value or the server's words.

- One poll makes at most one call, and over HTTP it follows no redirect.
- Only a standalone server can be watched: one without `task_session`, a skill or a stored sign-in, and without a model provider's key in its environment. A later change of its saved credentials makes the watch `unavailable`; the watch never moves to the other account.

Code: `watch_reader.py`; `tests/test_watch_reader.py`.
