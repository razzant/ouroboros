# ProgramBench methodology

ProgramBench gives an agent a compiled program and its documentation. The agent writes a new program that behaves the
same, without reading the binary. Hidden tests then compare the two. This file says how our numbers are made, what they
can be compared with, and where they are weaker than they look. Commands are in [README.md](README.md).

## The numbers

A report has the leaderboard's three numbers: tasks resolved (every test passes), tasks almost resolved (at least 95 %
pass) and the average share of passing tests. All three are over **every assigned task**. A task that was never
answered, has no usable archive or was not judged counts as zero, is listed in `unscored`, and makes the report
`complete: false`: a lower bound, not a result. Only a complete report over all 200 tasks is on the leaderboard's scale.

## Two scores

**The official `programbench eval` is the score.** It is taken at commit `895f65916b`. The last release on PyPI,
1.2.5, is older and still counts tests that a submission brought along itself.

Harbor 0.32.0 also excludes tests added by the agent. Its `programbench_evaluator.py` selects results by the names in
`active_tests`. The pinned CLI applies `only_expected` and removes ignored tests in `submission.test_results_map`.
The same hidden tests feed both evaluators. Harbor's reward appears as `harbor_reward` for diagnosis only because the
execution conditions differ in several ways.

- Harbor lets `compile.sh` reach the internet. The official evaluator blocks DNS during the build.
- Harbor omits anything named `executable` at any depth, so a source folder `cmd/executable/` is lost.
- Harbor runs all test branches in one container and may retry a branch with many failures. The CLI uses fresh
  containers per branch and retries worker crashes. Both prefer the attempt with the most non-crashed tests.
- Harbor installs an unpinned `pytest-rerunfailures`. In recent versions its XML can make a rerun look like a pass.
  The official evaluator pins 16.4.
- Harbor changes the terminal and colour settings of the tests.

An answer is judged once. Started again on the same folder, the official CLI repeats every group of tests that failed to
run, so each start would be another chance for the same answer; the launcher asks it only about answers without a
verdict.

A difference above 0.05 is listed in the report under `harbor_diagnostic`. It is a reason to look, not a correction.
On one archive that rebuilds the reference program both gave 1.0 (285 of 285 tests), and on an empty one both gave 0.

## Images

Every task runs and is judged in the official image `programbench/<task>:task_cleanroom_v6`, by the digest in
[cleanroom_images.json](cleanroom_images.json). Harbor's adapter sends five tasks (tinycc, doxygen, revive, dirble,
chafa) to images of a third party, `bencalvert04/*`. We do not use them:

- the reference program in the `tinycc` and `dirble` mirrors is another build than the official one, so an agent would
  imitate a program that the hidden tests were not written against;
- the `tinycc` mirror also has the same program under `/usr/local/bin/tcc`, where everybody may read it;
- a leaderboard row is made and judged on the official images.

Harbor made these mirrors because in the official images of these five tasks the original program itself fails some
tests. By Harbor's own measurements that lowers the highest reachable average over 200 tasks by 0.6 points, for every
harness alike. The mirrors move results much more: in Harbor's comparison with the leaderboard `tinycc` went from 12.8 %
to 59.8 %.

## Clean room

ProgramBench permits executing the reference binary and forbids reading it. Both harnesses use the same container controls.

1. The official image gives the binary to `root:root` with mode `0111`. An ordinary user can run it.
2. Harbor starts the model's agent as the image's unprivileged user `agent`. Harbor's generated tasks would leave it
   running as root, which can read the binary.
3. The container runs with `no-new-privileges`. This prevents the image's `sudo` rules from granting root privileges.
4. Before either model harness starts, root moves the binary to `/opt/programbench/executable` and verifies that
   `agent` can execute it, cannot read it and has `NoNewPrivs` set. A failed check ends the trial before any model
   call. The oracle keeps the binary at its original path.

The two prompts name the new location and still require `compile.sh` to build `/workspace/executable`.
This keeps the reference available for comparison even after a build. It also lets the agent inspect, replace
or remove its own binary. Moving the reference may affect programs that locate files relative to themselves
or print their invocation path (`argv[0]`) in usage text.
Both harnesses get a local Git identity for the requested commit.

The Docker test runs the reference, checks that reading, copying and inspecting the file fail as `agent` and succeed
as root, and verifies that the guard rejects a readable file and an absent container restriction.

These controls cover access to the file. They cannot exclude all inspection of a dynamically linked program's memory
from inside its process. ProgramBench forbids such inspection in the prompt. The reference run has the same limitation.

**Network.** The agent phase can reach one host, the model's API. The reference run gives its container no network at
all, because there the harness runs outside and only sends commands in. Here the harness runs inside, so it has to reach
its model, and **the API key is in the container** where the agent works. Use a key with a spending limit.
Harbor allows `setup_hosts` from `run_configuration.json` during installation. It restores that policy after
the agent phase, before collecting files. A process left running by mini-SWE-agent can then reach setup hosts
until the container stops. Ouroboros requests server shutdown before the phase ends. Check `server_stop` in
the trial metadata.

## Conditions

| | Reference run (mini-SWE-agent) | Here |
| --- | --- | --- |
| Time | 6 hours | 6 hours |
| Steps | 1000 | 1000 |
| Cost of a task | no limit | `--task-budget-usd` (0 is no limit) |
| Attempts per task | 1 | 1 |
| Container | official cleanroom image, user `agent` | the same image by digest, user `agent` |
| CPU and memory | 20 CPUs, 60 GB | 4 CPUs, 16 GB by default (`--cpus`, `--memory-mb`) |
| Network of the agent | none | the model's API host |
| Prompt | the harness's own | Harbor's copy of the mini-SWE-agent 2.3.0 prompt with the new reference path |
| Judge | `programbench eval` | the same at the pinned commit |

Less CPU and memory costs points rather than adds any: slower builds, fewer experiments. So does a limit that ends a
task early. A pair of runs must use the same values.

## Ouroboros in the clean room

The server, its tools and its reviewers run inside the container through the shared Harbor agent
([harbor_agent](../harbor_agent/README.md)), all as `agent`. It gets the task's text unchanged. Its settings are a fresh
install's except for these:

| Setting | Value | Why |
| --- | --- | --- |
| Main, Light, fallbacks, reviewers | the measured model | no other model can enter a result |
| Effort | `--effort`, held for the whole task | the same for the paired harness |
| Reviewers | three at the chosen effort, packet delivery | a file-reading reviewer would have tools outside the task policy |
| Result review | required, its rounds not limited | findings reach the agent before the answer; time and money bound it |
| Rounds | 1000 | the reference harness's step limit |
| Deadline margin and finalization grace | 15 seconds each | the shared agent allows time to finish before Harbor stops the trial |
| Cost of a task | `--task-budget-usd` | both as the task's limit and the installation's total |
| Workers, runtime and safety mode | the shared agent's: 4, `pro`, `light` | a disposable container |
| Web tools, sub-agents, other coding agents | withheld | the clean room has no web, and one harness is measured |

Ouroboros also applies the execute-only `protected_artifacts` policy to `/opt/programbench/executable`.
This leaves the entire workspace outside the protected path. Web and network access are
withheld from tools. Its budget profile reserves 15 % for finalization and sets no extra percentage-based cost stop.
Both harnesses check spend between calls. A call in flight can put a task over its budget.

### Cost accounting

The direct APIs can return token counts without a price. A positive task budget on a direct route in Ouroboros
requires the operator's four rates (`--model-price`). They travel in `server_settings.OUROBOROS_MANUAL_PRICING`
under the exact model name. The run records them and refuses a change on resume. OpenRouter supplies its own
catalog. For a capped OpenRouter key, Ouroboros checks the remaining credit against the budget for one task.
An unlimited task has no minimum credit check. mini-SWE-agent uses LiteLLM's prices. For a pair, check that the chosen rates agree with the prices for
that model and context length. A shared dollar limit may buy different numbers of calls.

The product counts known spend. A flat rate can miss changes of tier, cache lifetime or prompt length, and calls
without usage or with special charges can remain unpriced. Use a provider-side spending cap. The report takes
the product's tracked subtotal over the whole task, including reviewers. `cost_usd` is null when no amount was
available. `trials_without_known_cost` counts trials with gaps, and `cost_final` stays false for estimates,
including LiteLLM's. Mini may record a zero for a call it could not price. The launcher checks the positive
prices in its trajectory against its API call count. Missing or zero prices leave
the subtotal incomplete. All attempts count towards spend, even if a later attempt replaced their score.

An Ouroboros installation on the host and `OUROBOROS_*` settings have no influence. The whole list stands in
`run_configuration.json`, and every trial records what its server answered when asked.

## Answer archive

The reference runner packs the whole workspace as the user `agent` when the agent stops, whatever the reason. We do the
same inside the trial's container, also after a time-out, so an unfinished program is judged as it stands. Everything
is packed, including `.git`, build output and uncommitted files. The reference resides outside the workspace.
A missing or cut archive leaves the task unscored. Retrying a finished solve requires explicit `--retry-task`.

## Attempts

A task gets one attempt. The launcher automatically resumes interrupted solves and tasks whose agent never started.
If the agent already finished before an interruption during log collection or verification, its answer counts.
Harbor writes its trial result after verification. A terminal agent summary or mini trajectory can establish
that a solve finished even if Harbor crashed before writing that result. When Harbor ends a solve at the time
limit, its own `exception.txt` records `AgentTimeoutError` before verification. That attempt also counts.
The report marks recovered answers. An archive alone cannot prove completion. A missing task checksum
precludes a matched control.
A repeat of a finished task (`--retry-task`) is a person's decision, meant for a failed
provider. The newest answer counts even if it is worse, the earlier one is kept, and the report lists the task under
`repeated`. Repeating tasks because of their score makes the number worthless, and the report shows it.

The launcher numbers each Harbor job under the run lock and saves the number in its manifest before spawning
Harbor. A job attempts a given task at most once. The highest numbered finished attempt counts regardless of
clock changes. If two finished attempts have no unambiguous order, the launcher stops before spending.

One run folder holds one set of tasks answered one way. The first launch records the tasks, harness, model, effort,
limits, versions and a digest of the task files. A launch with anything else is refused.

## Comparing harnesses

Every leaderboard row was made with mini-SWE-agent. A row of ours beside it differs in the harness **and** in the
container's size, network and date. So a statement about the harness needs a pair: the same tasks, model, effort and
limits with mini-SWE-agent through this launcher (`--harness mini-swe-agent`). Both runs then use the same task files
and the same judge. `--compare` pairs them task by task and names every condition that was not equal.

mini-SWE-agent uses Harbor's configuration with the reference path change above. Harbor measured agreement with the
leaderboard that way (39.25 % against 37.67 % on GPT-5.4), with release 2.3.0. We take 2.4.7: together with a current
LiteLLM, 2.3.0 no longer knows what a call costs, so a spending limit would never stop it. During installation,
`UV_EXCLUDE_NEWER=2026-12-29T00:00:00Z` excludes newer Python packages. This date does not pin the installer,
the Python patch version or a provider's prices.

## Gate-20

A full run is 200 tasks of up to six hours each. Twenty tasks first show whether it is worth starting.

- The old procedure named no task ids in the repository. This adapter sorts the 200 ids, shuffles with seed 42 and
  takes the first twenty. Positions 1–9 and 11 are the ten smoke tasks, including the oracle example. Leave position
  10 and positions 12–20 unseen until the gate. Positions start at 1 in [GATE_20](tasks.py).
- Compare the two harnesses task by task using `--compare`. Our mean must reach the reference's mean on the same
  twenty tasks. Per-task scores and means within `1e-14` count as ties to accommodate the published decimal precision.
  A missing leaderboard score counts as zero. Check the reported differences in conditions before
  interpreting a pair. Only a separate run on the same model with matching limits can support a harness claim.
- The second check from the original gate uses `--codex-baseline`. Our mean must also reach Codex's on the tasks
  both attempted. The repository ships no Codex scores. Without that file the second check stays pending and the
  first comparison alone does not establish a pass. The report only gives a `gate_passed` decision on the fixed
  twenty in Ouroboros. For a control run it also requires mini-SWE-agent with all twenty scores, the same task files,
  model, effort, limits and pins. For an external leaderboard entry the conditions remain unknown.
- On a pass, start the full set under its own run id. On a failure, stop and report. If the host was overloaded,
  record its load and repeat after contention clears. Keep the lists, per-task comparisons and gate report with
  the full run.

Over the 48 leaderboard rows of 28 December 2026 these twenty tasks score on average 4.6 points lower than all 200, with
a spread of 5.0 points. They compare two harnesses; they do not predict the full score.

## What changed with Harbor

Before December 2026 the server ran on the host and sent commands into a container without a network. A policy of ours,
`protected_artifacts`, kept its tools from the binary, and reviewers received prepared packets because they brought
tools that the policy did not reach. Both protections stay. The whole harness runs as `agent` inside the container,
where Linux also enforces file permissions. The API key is in the container and one network host is open.

The old packer left out `.git`, `build/`, `dist/` and logs, which the reference runner keeps, and never recognised an
official verdict, so every evaluation was reported as unknown. Runs made before this change are not comparable with new
ones.
