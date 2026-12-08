# Physical Engineering's Last Exam entry

This adapter starts the real Ouroboros server, supervisor and worker pool for
one evaluator task. The kit's WebSocket delivers the instruction verbatim.
Its relay exposes the task container through MCP and proxies any task
application MCP servers. Ouroboros returns its native task result to the
evaluator. The adapter limits in-flight protocol requests to eight and sends
a terminal frame on cancellation while the runtime shuts down.

The entry uses `MODEL_API`, `MODEL_NAME`, `MODEL_BASE_URL` and `MODEL_API_KEY`
from the kit. The main loop, helpers, native children, Safety Supervisor and
independent packet reviewer use one Chat Completions route. The entry uses
Advanced access, a cap of two native workers, required result review where
the native policy applies, an empty starter list and disabled web search.
The trial's default reasoning effort also applies to its packet reviewer.
Specialized calls such as the Safety Supervisor retain their own effort policy.

The only local proxy exceptions are `127.0.0.1` and `localhost` for the
isolated server and relay. One-shot model calls and model recovery probes
also honor the kit's proxy. Work on graded files goes through the evaluator.
The kit's container and egress policy enforce the competition boundary.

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
commit. The installer prepares the locked Python environment and checksum-pinned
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
and available usage to the evaluator and removes the runtime directory after
stopping the server. The container volumes are ephemeral. The evaluator
owns deliverable export. Before hidden-test use, confirm that this transient
native state is consistent with the organizers' rule on storing or logging
test prompts and files. Do not copy, export or retain hidden-test material.
[Official fair-play rules](https://github.com/google-research/ple/blob/5cf736f8b6e6f28eea71cae52de0c3bedaa88fa2/docs/rules.md#fair-play).

`vendor/taskbridge.py` and `vendor/task_mcp.py` are unchanged Apache-2.0
files from `google-research/ple@5cf736f8b6e6f28eea71cae52de0c3bedaa88fa2`.
They come from `sample_submissions/taskbridge.py` and
`sample_submissions/agy-gemini/task_mcp.py`. The license is in `vendor/LICENSE`.
