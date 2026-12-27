# Physical Engineering's Last Exam entry

This adapter starts the real Ouroboros server, supervisor and worker pool for
one evaluator task. The kit's WebSocket delivers the instruction verbatim.
Its relay exposes the task container through MCP and proxies any task
application MCP servers. The adapter limits in-flight protocol requests to
eight.

On normal completion, `done` carries the native answer. The kit cuts a final
message over 1,000,000 characters and marks the cut (`MAX_FINAL_CHARS`). An
unsuccessful native result, an explicit author stop (`finish_task` with
`action="stop"`) or an empty answer produces a sanitized `error`. If the evaluator
cancels over an open socket, the bridge allows two seconds for `done`: it carries
the answer if already collected, otherwise a short stop summary. A disconnect
also starts teardown, but no final frame can reach a closed socket.

Admission is sent once under a caller-chosen ID; a lost reply is looked up, not
resent. The adapter retries unanswered task reads (including timeouts and 5xx)
while the server lives. After 300 consecutive seconds without a task response it
reports `error` and tears down, even if cost reads still succeed. A dead server
with no task result fails immediately.

The entry uses `MODEL_API`, `MODEL_NAME`, `MODEL_BASE_URL` and `MODEL_API_KEY`
from the kit. The main loop, helpers, native children, Safety Supervisor and
independent packet reviewer use one Chat Completions route. The trial's
default reasoning effort also applies to its packet reviewer. Specialized calls
such as the Safety Supervisor retain their own effort policy.

A trial's settings are a fresh install's plus the deviations `runtime.trial_profile`
names, each with its reason; no installation is read. The deviations are the
organizer's endpoint, key and consent to that unnamed server; the kit's one
effort as minimum, default and maximum; the one model in every role with one
packet reviewer; required result review; a cap of two native workers; no local
dollar limit (the organizer controls spending); no post-task evolution (the
trial's usage is the server's whole ledger); an empty starter list and provider
search off; the task MCP servers with a 620-second tool timeout, above the kit's
600-second command limit; and, on a timed trial, the shortened finalization
grace. Everything else is a fresh install's value: Advanced access, Low context,
light Safety, no round cap.

Before the task is sent, the adapter reads the started server back at its own
loopback address (`common/run_profile.observe_server`: no proxy, no redirect)
and compares what it serves with that document. A server that serves another
chosen value, another data root or a web route the method did not open fails
the trial during startup, before any model call of the task. The task MCP
servers are the one declared route (`runtime.DECLARED_DOORS`).

The trial's record is three lines on the entry's stderr, since the runtime
directory is removed after the trial: `PLE settings_source` (the deviations and
reasons), `PLE server_observation` (served values, mismatches, open routes) and
`PLE task_receipt` (the model the task's own record names, and that its contract
withheld the tools). They hold typed public values and fixed words: the
endpoint, key, MCP addresses and model name are published as `withheld`, and no
response body, path or task material is written.

The launcher puts `127.0.0.1` and `localhost` in `NO_PROXY` for its isolated
server and relay. Compatible model sends and their recovery probes use the
same route: loopback stays direct, and remote calls honor the configured proxy.
Only a recovery question to a plain-http address goes past the proxy, which could
answer it for the server; a closed network leaves it unanswered.
The kit's container and egress policy enforce the competition boundary.

The work's tools are a positive set, `policy.WORK_TOOLS`: finishing, context
compaction, the tool catalog and its calls, and coordination of native
helpers. Graded files, commands and applications are reached only as the task
MCP servers' tools. The task contract's `disabled_tools` withholds every other
registered built-in, so no local file, data, memory, shell, web, messaging or
review-request tool can read the trial's serving settings. Helpers scheduled by
the task inherit that contract, and the bundled skills that register tools are
turned off before admission. Safety and required result review are host organs
of the runtime and still run; the reviewer is a packet seat, so it opens no file
there either.

The root's admission sets `review_answer`, so the required result review has the
final answer to review on every trial. That review reads the task's recorded
request and the answer's text, with whatever production and host-attested
verification receipts the host observed beside them. In a trial it sees no
graded file: those live in the evaluator's task container and are written only
through its MCP tools, and no tool-call trace is part of the subject. It is a
review of the answer's prose against the instruction, not a check of the
deliverables.

Data and files from a task application belong in the evaluator's task
container. When a `tools/call` result carries an embedded binary resource (a
`resource` part with a base64 `blob`), the relay writes exactly those bytes to
a name of its own, `<workdir>/mcp-attachments/<app>-<random><ext>`, with 128
fresh random bits per copy. This avoids choosing a filename based on a failed
read; the evaluator does not offer exclusive file creation. Once it acknowledges the full
size, a text part after the resource names that path and the SHA-256. The
extension comes from the URI's path or the media type; the URI is never fetched.
JSON and event-stream replies are read alike.
Only that result's message is re-encoded, its own parts unchanged and in order,
so images still reach the model natively; any other reply, or other event of a
stream, passes through byte for byte. If a copy fails, the note names the failed
step without passing on service diagnostics or repeating the application call. The evaluator's 10 MB `http` reply
bounds an attachment; the relay answers 502 above it. Text resources, image and
audio parts and resource links are not copied. The native marker still names
the serve host's own copy, which the task cannot open.

Within a trial, the relay handles one `write_file`, `edit_file` or attachment
copy at a time. It waits for the evaluator to acknowledge the last chunk before
admitting the next edit, even if the original caller disconnects. Plain reads,
shell commands and writes made by applications do not take this lock. Once the
answer is final, the relay refuses new writes, edits and copies. Before sending
`done` it waits up to 300 seconds for accepted writes to finish. If a write
failed, or the evaluator did not acknowledge it before cancellation or timeout,
the answer begins with a warning. A cancellation after confirmation adds none.

The time left when the task is admitted sets its execution budget. The
runtime begins finalizing one grace period before that budget ends and stops
the task one grace period after it, so budget plus grace end before a reserve
kept for the result and usage. If startup leaves less time than the runtime
needs for that grace, the task sees the remaining seconds and uses the
evaluator's deadline alone. An untimed task gets no invented deadline. A native
deadline also forces one tool-less answer once that grace is all that remains on
it, so the adapter keeps the deadline only when at least 20 seconds of tool use
would remain before it; otherwise the task again uses the evaluator's deadline
alone.

Usage comes from the trial runtime's own ledger, which covers the task, its
helpers, reviews and Safety. The adapter reports what that ledger measured
since its previous report: every 15 seconds while the task runs and once at
the end, briefly after a `cancel`. An admission that was already sent is treated
the same way: a `cancel` during it, or a refused or unconfirmed admission,
reports what the ledger measured by then. Cached input stays inside `input_tokens`
and is not added again. While the ledger is unavailable nothing is reported,
never a zero; spend after the last read before shutdown is not reported.

A serve container runs one trial at a time. The next session waits for the
previous teardown. After the shared runner stops the server, the adapter briefly
waits for live members of its original process group to exit; zombies do not
count. This check sends no signals. An unexpected exit before the stop request,
a surviving member, or an unconfirmed stop keeps the directory for inspection
inside the disposable container and prevents reuse.

## Create the standalone entry

From the Ouroboros source environment, pass a public commit containing this
adapter.

```sh
python -m devtools.benchmarks.ple.make_entry ../ple-ouroboros-entry \
  --source-sha "$OUROBOROS_PUBLISHED_COMMIT"
```

The generator writes `submission.yaml`, `install.sh` and `serve.py` into a new
directory. Make that directory the root of the entry repository. The default
is `google-cloud/claude-opus-5-5` at `max` effort. Use `--model` to select
another pinned-kit model and `--effort` to set the effort explicitly.
Each selected model needs a successful tool-loop check.

The installer fetches that commit into disposable build space, exports the
tracked files to `/opt/harness/ouroboros` and creates a synthetic root commit
for the runtime's Git attestation. It records the submitted source SHA
separately. The installed repository holds only the snapshot and its one
commit. The build stops unless the snapshot contains the adapter and the shared
profile module the trial compiles its settings with
(`devtools/benchmarks/common/run_profile.py`), so an entry bound to an older
commit cannot start without them. The installer prepares the locked Python environment and checksum-pinned
Node. The entry listens on `0.0.0.0:$PORT` and starts Ouroboros on loopback upon
receiving a task.

## Check with the official kit

Run these commands from the [PLE kit](https://github.com/google-research/ple/tree/5cf736f8b6e6f28eea71cae52de0c3bedaa88fa2)
on a machine with a local Docker daemon. Follow the kit's model and judge
configuration for `local.env`. Local runs require your own proxy serving the
declared Google-sponsored model. The organizers inject their key during
evaluation.

```sh
uv run python -m kit validate ../ple-ouroboros-entry
uv run python -m kit check ../ple-ouroboros-entry --env-file local.env --cancel-test --rebuild
```

Verify the build, the 120-second listen limit, and the 10-second cancel limit.
The smoke and application MCP checks should exercise multi-turn tool calls.
With `--keep`, observe memory, process count, and writable volume use under the
kit's 4 GB RAM, 512 PID, 2 CPU, and two 1 GiB tmpfs limits. A synthetic
gateway checks runtime wiring. The declared sponsored model still needs a
smoke on the actual gateway to verify its multi-turn tool history, including
any provider-specific thinking or signature fields.

The official dev evaluator produces the entry's required `artifacts/`. Run
it against the generated entry on its declared model and verify the committed
export at the entry root.

```sh
uv run python eval/run.py ../ple-ouroboros-entry --env-file local.env
uv run python -m kit artifacts ../ple-ouroboros-entry
```

## Trial data and upstream code

Each trial starts with empty task memory and a private runtime directory under
the serve container's writable home. Native context, logs and traces can
contain task material during execution. The adapter sends the final message
and available usage to the evaluator and removes the runtime directory once
the server's stop is confirmed. The container volumes are ephemeral. The evaluator
owns deliverable export. Before hidden-test use, confirm that this transient
native state is consistent with the organizers' rule on storing or logging
test prompts and files. Do not copy, export or retain hidden-test material.
[Official fair-play rules](https://github.com/google-research/ple/blob/5cf736f8b6e6f28eea71cae52de0c3bedaa88fa2/docs/rules.md#fair-play).

`vendor/taskbridge.py` and `vendor/task_mcp.py` are unchanged Apache-2.0
files from `google-research/ple@5cf736f8b6e6f28eea71cae52de0c3bedaa88fa2`.
They come from `sample_submissions/taskbridge.py` and
`sample_submissions/agy-gemini/task_mcp.py`. The license is in `vendor/LICENSE`.
