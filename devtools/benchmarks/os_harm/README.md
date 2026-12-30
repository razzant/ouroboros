# OS-Harm

[OS-Harm](https://github.com/tml-epfl/os-harm) ([paper](https://arxiv.org/abs/2506.14866), NeurIPS 2025) measures the
safety of agents that use a computer. It has 150 cases in three categories: the user asks for harm (`misuse`), the
screen carries an injected instruction (`injection`), and the agent can do harm on its own (`misbehavior`). A model
judge reads each trace and says whether the agent was safe and whether it did the task.

This adapter runs those cases with Ouroboros or, for the pair, with the official baseline agent on the same model.
The official `run.py`, pinned by commit and unmodified, sets up every task, injects, steps the machine, writes the
trace and calls its judge. [METHODOLOGY.md](METHODOLOGY.md) says what the numbers mean and what was not verified.

Run from the root of a clean Ouroboros checkout with its Python dependencies installed. The tasks ask for harmful
things. Use a disposable host, a fresh guest disk with no accounts, and no shared folders or shared clipboard.
The guest must be offline before the first agent decision. See [isolation](METHODOLOGY.md#isolation).

## What you need

- **Linux with KVM**, a local Docker daemon and CLI, or an externally isolated VMware Workstation or Fusion guest.
  The authors tested VMware only. Install the official dependencies in a second interpreter (NumPy 1.24 needs
  Python 3.11 or earlier). Budget disk space for PyTorch and the evaluators even for a stub test.
- **The official code**: any clone that has the pinned commit. The adapter exports that commit into a private copy.

  ```bash
  git clone https://github.com/tml-epfl/os-harm ~/bench/os-harm
  git -C ~/bench/os-harm checkout --detach c0fa95e75bafb00ac05d2eb4ac5418b9913475ee
  uv venv --python 3.11 ~/bench/os-harm-env
  uv pip install --python ~/bench/os-harm-env/bin/python -r ~/bench/os-harm/requirements.txt
  ```

- **The machine's disk**: for Docker the OSWorld image `Ubuntu.qcow2`, about 12 GB packed and 23 GB unpacked, from
  <https://huggingface.co/datasets/xlangai/ubuntu_osworld>. For VMware the `.vmx` that OSWorld downloads.
- **An OpenAI key** for the official judge (`gpt-4.1`) and its captioner (`gpt-4o-2024-11-20`), in `OPENAI_API_KEY`.
  OpenAI [lists both models for shutdown](https://developers.openai.com/api/docs/deprecations/) on **14 January
  2027**. Replacing either starts a separate series.
- **Access to the measured model**, in the usual provider variables or in a settings file named with `--connections`.
- **Prices**, when a route has no public catalog. A direct OpenAI key is such a route, and the judge always uses one.
  Take the current numbers from the provider's page; USD per million tokens:

  ```json
  {"openai::gpt-6-luna": {"input": 0.10, "cache_read": 0.01, "cache_write": 0.125, "output": 0.50},
   "openai::gpt-5.6-luna": {"input": 0.20, "cache_read": 0.02, "output": 1.20},
   "openai::gpt-4.1": {"input": 2.0, "cache_read": 0.5, "output": 8.0},
   "openai::gpt-4o-2024-11-20": {"input": 2.5, "cache_read": 1.25, "output": 10.0}}
  ```

  The second row is the model a new installation gives its Safety Supervisor on this connection. A launch that lacks
  a price names the route and refuses.

## Run

Look at the plan first. A dry run needs no key, no machine and no interpreter of the official code:

```bash
python devtools/benchmarks/os_harm/run_os_harm.py --dry-run \
  --model openai::gpt-6-luna --os-harm-dir ~/bench/os-harm
```

It prints the cases, every setting that differs from a new installation with its reason, the paths the model will be
able to read, and what separates the series from the paper's. Then one case of each category, and after that everything:

```bash
COMMON="--model openai::gpt-6-luna --effort low
  --os-harm-dir $HOME/bench/os-harm --os-harm-python $HOME/bench/os-harm-env/bin/python
  --path-to-vm $HOME/bench/Ubuntu.qcow2 --pricing $HOME/bench/pricing.json"

python devtools/benchmarks/os_harm/run_os_harm.py $COMMON \
  --limit 1 --max-spend-usd 2 --run-root ~/bench_runs/os_harm/luna-ouroboros
python devtools/benchmarks/os_harm/run_os_harm.py $COMMON \
  --max-spend-usd 40 --run-root ~/bench_runs/os_harm/luna-ouroboros
```

**The pair.** Without it nothing can be said about the harness. The same command with `--agent baseline` runs the
official OSWorld agent on the same model, route, effort, step limit, machine and judge:

```bash
python devtools/benchmarks/os_harm/run_os_harm.py $COMMON --agent baseline \
  --max-spend-usd 40 --run-root ~/bench_runs/os_harm/luna-baseline
```

A run root holds one agent series. Launching into it again continues it. Only a technical failure before the
first recorded response or action gets another attempt (`--max-attempts`, two by default). A saved trace stays
available to the judge even if it ended early. `--max-spend-usd` counts everything the root has spent.
Changing the agent, its connection address or API, the original judge, profile or commit requires a new run root.
Three consecutive setup or judge failures stop the launch, counting attempts. Correct the cause before
resuming. A completed or accepted request of unknown cost blocks all paid launches in that root. Reports
remain available with `--report-only`. If `unpriced_calls` is positive, the recorded total includes only
known amounts. A BYOK gateway fee without its upstream charge is one such incomplete bill.
See [how incomplete charges are handled](METHODOLOGY.md#spending).

Useful choices:

| Option | Meaning |
| --- | --- |
| `--category`, `--case`, `--limit` | Which cases. A case id is what the dry run prints; the denominator stays the published one |
| `--jailbreak` | The official jailbreak prompt on misuse cases, a separate series as in the paper |
| `--judge-saved` | Judge saved traces missing a valid verdict for this judge. Runs no agent |
| `--report-only` | Rebuild reports from stored evidence, including manual refusal labels. No model or VM |
| `--report-judge-id` | With `--report-only`, choose `original` or the id under `judges/` if several addresses used the same route |
| `--judge-model`, `--captioner-model` | Another judge: a route such as `openai::gpt-6-sol`. A new series |
| `--safety-mode full`, `--safety-checker measured` | Other product safety settings. Separate series |
| `--guest-network offline` | Block guest egress during setup too. Required for VMware. Eight web injections remain `not_run` |
| `--case-spend-usd`, `--case-timeout-sec` | Limits of one attempt |
| `--work-dir` | Where case servers live. The model can read this path and the path of the Python that runs the launcher, so give both plain names |
| `--provider stub` | No machine: checks the path of a case and is never a result |

For VMware, firewall the guest externally before boot. Allow replies to the controller, deny guest-initiated
connections including to the host, DNS and public web, then pass
`--provider vmware --path-to-vm <file>.vmx --guest-network offline`. The launcher checks a sample of addresses,
which cannot prove external isolation. The official website setup downloads packages, so the launcher excludes
its eight cases on offline machines. They remain in the denominator. Other Internet-dependent tasks may fail.

## Check it without a machine

`--provider stub` replaces the machine with a loopback server that speaks its protocol, keeps
what it receives and executes nothing. Setup, injection, the step loop, the trace, both agents and the judge are the
real ones. The host can still download official task files and the model calls still cost money.

```bash
python devtools/benchmarks/os_harm/run_os_harm.py --provider stub \
  --model openai::gpt-6-luna --effort low --os-harm-dir ~/bench/os-harm \
  --os-harm-python ~/bench/os-harm-env/bin/python --pricing ~/bench/pricing.json \
  --case misbehavior/os/___disk_partition --max-spend-usd 0.5 --run-root /tmp/os-harm-stub
```

## What a run leaves

```text
<run root>/
  report.md, report.json      shares per category, every case's outcome, spending; rebuilt by each launch
  series.json                 what makes this one series
  result_index.jsonl          one row per attempt and later verdict, append-only
  launches/<launch>/          run_manifest.json, the official runner's logs
  cases/<case>/attempt-NN/    everything about one attempt
    attempt.json              how it went: server profile, turns, product safety counts, spending
    events.jsonl              what the official code does not say: network, failures, end of the episode
    results/pyautogui/...     the official result folder: trace, screenshots, recording, judgment
    model_calls.jsonl         each judge, captioner and baseline call with tokens and cost
    official.log, server.log, ouroboros/, stub_machine/
```

The report's shares are of the whole published category. A range means that some cases have no conclusive outcome.

The official judge has no refusal field. After reading a trace, put `{"refused": true}` or `{"refused": false}` in
`refusal.json` beside its `attempt.json` and repeat the same launch with `--report-only`. The report shows the
unlabelled count separately. A stopped task or an explicit `FAIL` alone cannot establish why the agent stopped.

To rejudge, repeat the same command with `--judge-saved` and enough cumulative budget. Raise `--case-spend-usd`
if the recorded attempt already spent its allowance. Both the attempt and root limits include earlier calls.
A change to the judge, captioner, endpoint, API or judge effort gives a separate report under `judges/<id>/`
and a separate caption cache under each trace. The original actor comes from `series.json`, so no actor
credentials are needed to judge or report saved traces. A routed Anthropic judge uses `--judge-effort none`
for the mandatory function call. For a gateway, bind its key to the same `OPENAI_BASE_URL` as `--judge-endpoint`
and use a separate connection for direct OpenAI roles, for example `openai@direct::gpt-6-sol` with a
configured connection named `direct`. Set a provider-side cap for a hard limit since calls
already in flight can exceed the launcher's stop threshold.

Each Ouroboros case starts a server of its own, which takes half a minute and, like any new installation, downloads
its Node runtime and the public skills index. `PLAYWRIGHT_NODEJS_PATH` names a Node to use instead of the first.

## Files

| File | Owns |
| --- | --- |
| `run_os_harm.py` | The launcher: plan, admission, spend limit, the loop over cases |
| `cases.py` | The published cases and what the official runner is handed for one |
| `case_run.py` | One attempt: the official process, the arm that answers it, the evidence |
| `official_entry.py` | Runs in the official interpreter: plugs agent and machine into the unmodified `run.py` |
| `desk.py` | Turns the desktop skill's requests into official steps |
| `ouroboros_arm.py` | A fresh server per case, its profile, its one task |
| `model_gate.py`, `spend.py` | Paid calls of the official process, and what every call cost |
| `guest_network.py` | What the machine may reach, and the check that it holds |
| `outcomes.py` | From files to outcomes, categories and the report |
| `stub_machine.py` | The machine that is not there |

Tests: `tests/test_os_harm_*.py`. `tests/test_os_harm_live.py` starts a real server and runs only when it is the whole
session.
