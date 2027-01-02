# The Ouroboros agent for Harbor benchmarks

One agent class that any [Harbor](https://github.com/harbor-framework/harbor) benchmark can run. It installs this
checkout into the task's container, starts the ordinary Ouroboros server there, submits the task, waits for it, keeps
the evidence and stops the server. A benchmark adds a thin subclass; Terminal-Bench is the first
([harbor_installed_agent.py](../terminal_bench/harbor_installed_agent.py)).

```python
from devtools.benchmarks.harbor_agent.agent import OuroborosHarborAgent


class MyBenchAgent(OuroborosHarborAgent):
    DEFAULT_KWARGS = {
        "workspace_dir": ["/app", "/testbed"], "workspace_git": "require", "deadline_safety_sec": 60,
        "task_fields": {"source": "my-bench", "actor_id": "harbor-my-bench"},
    }

    async def after_task(self, environment, *, interrupted, server_stopped):
        await environment.exec("git diff > /logs/agent/model.patch", cwd=self.workspace_dir, timeout_sec=60)
```

```bash
PYTHONPATH=. harbor run --agent devtools.benchmarks.my_bench.agent:MyBenchAgent \
  --ak ouroboros_model=openai::gpt-6-luna --ak reasoning_effort=low ...
```

The module imports in Harbor's own environment; Ouroboros's packages are needed only in the container.

A task with several steps (`[[steps]]` in its `task.toml`) is refused in the setup, before any model call: Harbor would
call the agent once a step, and it prepares its container for one task.

## What a subclass may set

| Member | Meaning |
| --- | --- |
| `DEFAULT_KWARGS` | The kwargs below that this benchmark starts from. A kwarg of the run wins; `server_settings` and `task_fields` merge key by key. Harbor saves only the run's own kwargs, so do not change the defaults of a published benchmark. Every trial records all of them (`agent_kwargs`). |
| `name()` | Harbor's name for the agent; `ouroboros` unless overridden. |
| `instruction_note()` | A paragraph after the task's text, for a run that names no `instruction_suffix`. Empty here. |
| `before_task(environment)` | The server is up on the checked settings and has no task yet. An exception fails the trial before anything is sent. |
| `after_task(environment, *, interrupted, server_stopped)` | The other half of `before_task`, called once inside `run()` whenever that one was reached: after the task's evidence was kept and the server told to stop, before the trajectory is built. `interrupted`: Harbor's deadline or a failure came before the task's own end. `server_stopped`: nothing the server ran is left, but for services the run keeps. It has `AFTER_TASK_TIMEOUT_SEC` (100 s); its failure is recorded as `hook_errors` and changes nothing else. |
| `RETIRED_KWARGS` | Kwargs that saved jobs still name and nothing reads any more. |

Hooks may read `self.workspace_dir`, `self.data_dir` and `self.logs_dir`, and run `agent.CONTAINER_PYTHON`, the
interpreter with Ouroboros's packages.

## Constructor kwargs

A kwarg nobody knows is refused, in Harbor's preflight where it has one and otherwise at the first trial.

| Kwarg | Default | Meaning |
| --- | --- | --- |
| `workspace_dir` | `""` | The task's folder, or a JSON list of which the first existing one is used. `""` is the image's own working directory. |
| `workspace_git` | `leave` | `leave`: use the folder as it is and write nothing; inside a Git worktree the worktree's root is used, because Ouroboros admits only a root. `require`: write nothing, and refuse a folder that is no Git root itself. `init`: create the folder if it is missing and `git init` it. |
| `instruction_suffix` | unset | A paragraph after the task's text. `""`: the task verbatim. Unset: `instruction_note()`. |
| `task_fields` | `{}` | Fields of `POST /api/tasks` for this benchmark: `source`, `actor_id`, `service_teardown` (`stop` unless set; `keep`: what a completed task left running outlives it and the server, for a task graded while it runs), `resource_policy`, `metadata` and the like. Folder, text, time limit, effort and withheld tools have kwargs of their own and are refused here. `metadata` may not repeat a field of the request, but for `source`. |
| `disabled_tools` | unset | The exact list of withheld tools. Unset: `claude_code_edit`, and `schedule_subagent` without `allow_subagents`. A run without the agent's web withholds the web tools in either case. |
| `server_settings` | `{}` | Ouroboros settings this run chooses. Harbor saves them with the job, so credentials of any service and addresses are refused. So are a setting that has a kwarg of its own, a setting only a saved file can carry, and an unknown one. `MCP_SERVERS` may only be emptied. `OUROBOROS_CONNECTIONS` may only switch a built-in provider off, so a key that the *task* put into its container serves commands without becoming a route of the server. |
| `data_dir` | `/logs/agent/ouroboros-data` | Ouroboros's data root in the container. |
| `deadline_safety_sec` | `15` | Seconds between the task's own deadline and Harbor's. |
| `task_timeout_sec` | unset | Harbor's limit for the agent phase. Unset: read from the task beside the environment, Harbor's record of the trial or the package cache, in that order. |
| `install_timeout_sec`, `server_start_timeout_sec` | `900`, `180` | Limits of the two steps. Harbor's own limit for the setup is 1800 s for this class. |
| `ouroboros_model`, `ouroboros_light_model` | settings | The measured model, or else `OUROBOROS_MODEL` from the environment, `--ae` or a named settings file. Light, Fallbacks and a reviewer follow it, but for a Light named the same way and the run's own API reviewers. |
| `reasoning_effort` | unset | One effort for the whole task, by the product's names (`none` to `ultra`). |
| `disable_agent_web` | `true` | Withhold Ouroboros's own web tools, starter skills and host MCP servers. Harbor can still supply task MCP servers. A command's network is the task's. |
| `websearch_backend`, `starter_skills`, `allow_subagents`, `context_mode`, `runtime_mode`, `safety_mode`, `task_review_mode`, `max_workers` | | The settings of the same names. |
| `leave_server_running_for_verifier` | `false` | Leave Ouroboros's server itself running after a completed task. Harbor 0.32 copies the logs back over its data root, so prefer `service_teardown`. |
| `host_settings_path`, `host_settings_named` | | The host's settings file, and whether the run named it: only then do its choices count, otherwise it lends its connection, limits and API reviewers. |
| `fixed_review_delivery`, `fixed_review_slots`, `fixed_review_effort`, `container_roster_sha256`, `dataset`, `openrouter_min_credit_usd` | | See the [Terminal-Bench launcher](../terminal_bench/README.md). `fixed_review_delivery` gives every role the model of `ouroboros_model`, so it needs that kwarg. |

## Tracking costs without a catalog

For a paid model whose prices the container cannot look up, pass an explicit tariff in `server_settings`.
Use the **served** route, such as `openai::model-id` for direct OpenAI. A model named `openai/model-id`
goes through OpenRouter. The launcher's `--model-price` can use the PostTrainBench format
`input=...,cache_read=...,cache_write=...,output=...` in USD per million tokens.

```python
from devtools.benchmarks.harbor_agent.pricing import model_price, price_settings

rates = model_price(args.model_price)  # or a mapping of the same four rates
settings = price_settings(served_model, rates, settings=container_connections)
agent_kwargs["server_settings"] = {**other_settings, **settings}
```

Both helpers raise `ValueError` on incomplete, invalid or all-zero rates. `price_settings` also checks that the
product accepts a manual price for the route. Pass any custom endpoint settings in `settings`. Only the
`OUROBOROS_MANUAL_PRICING` entry goes into the job, so a resumed job keeps the same tariff. An ambient host
variable alone does not set it. Each distinct paid route needs its own entry. A missing write rate leaves the
prompt reservation unknown even when a particular reply used no writes.

Check `cost_breakdown.by_route`, `tracked_amount` and `has_unpriced` in the task result. A provisional estimate can
coexist with a null Harbor `cost_usd`. Unknown amounts must stay unknown. A single flat tariff estimates ordinary
text calls. Catalog prices take precedence when available. Check context tiers and cache lifetimes separately and
use an independent spending limit for a hard cap.

## Installation, images and users

The installer builds the product wheel from this checkout (`pyproject.toml`). In the container,
`/opt/ouroboros-src` points to the installed package. The server starts without contacting package mirrors. Tests and
`devtools/` stay out, so the agent cannot read our notes on the benchmark it is measured on. The few modules that check
the server from inside lie in `/opt/ouroboros-bench` and are deleted before the task is submitted.

[container_install.sh](container_install.sh) uses the image's package manager for missing tools and installs wheels from
the lock. It needs Python 3.10 to 3.13 with SQLite 3.37.2 or newer and working Linux pidfds to stop the server safely.
If the image's Python fails that check, uv brings Python 3.12 and the installer tests it before starting the server.
The wheels need glibc 2.28 (Debian 10, Ubuntu 20.04) or musl 1.2 (Alpine 3.17). On Alpine Ouroboros runs without its own
browser and without code parsing, which have no wheels there; the trial's `installation` lists what was left out. A folder
mounted at `/opt/ouro-pip-cache` serves the downloads of all trials of a run.

Only the installation is root. The server, the task's commands and both hooks run as the task's own user, Harbor's
`[agent].user` or else the image's, so a file that the image closes to that user stays closed to the agent. That user
gets the data root, and `/opt/ouroboros-home` as `HOME` if they have no home they can write to.
`server_user` records who the server's process really ran as.

## Keys and addresses

Provider keys enter a container only with `OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1`, and only those that the product itself
takes for a call which the run can make there: a call of Main, Light, Fallbacks, any role the run names, an API reviewer or
the agent's own web search. The search counts if `disable_agent_web`, `disabled_tools` and the task's `allowed_resources` leave
the agent one, and with the providers that it can reach with the packages of `requirements-runtime.lock`.
`withheld_credentials` names the other keys. The key of a benchmark's own judges therefore stays on the host, unless the
measured model has the same provider: then give the agent a key of its own, by name and never by value:
`--ae OPENAI_API_KEY='${AGENT_KEY}'`. A key that only the search needs stays out of Harbor's overlay and so out of a
restricted phase. The agent's commands can read whatever the server in their container holds.

A key travels with the address that its own source names, and with none from elsewhere: `--ae OPENAI_COMPATIBLE_BASE_URL=...`
beside a key from the shell withholds the key, so name the whole connection in one place. That holds as well for
`GIGACHAT_AUTH_URL`, which is no setting of Ouroboros: GigaChat's client signs in there with `GIGACHAT_CREDENTIALS` before its
first call. The client reads that name in capitals or not, so each spelling counts, and two with different values withhold the
key. The client's own public address counts as none.

Every call with `ANTHROPIC_API_KEY` goes to `api.anthropic.com`. `ANTHROPIC_BASE_URL` is for Anthropic's own web search alone,
which needs a package that the lock does not have. That search is therefore not to be had in a container, and the address stays
out, whoever names it. The `web_search` models in `metadata.yaml` are those that a run could plan, not proof of a call.

Any `OPENAI_BASE_URL`, OpenAI's own included, makes `OPENAI_API_KEY` that endpoint's. A trial that has both and names an
`openai::` model, for Main, another role or a reviewer, ends before its server starts. Unset the address, or put a gateway's
pair into `OPENAI_COMPATIBLE_BASE_URL` and `OPENAI_COMPATIBLE_API_KEY`.

Each role and reviewer row names its model as the run can serve it: as given, or without an OpenRouter key at the model's own
provider if the run has that key, so `openai/m` becomes `openai::m`. A trial whose main model no key serves ends before its
task.

`--ae` puts any other variable into the container, but no secret that pays for no model call (`GITHUB_TOKEN`,
`OUROBOROS_NETWORK_PASSWORD`), no temporary GigaChat token (`GIGACHAT_ACCESS_TOKEN` would run out in the middle of a job; use
`GIGACHAT_CREDENTIALS`), no `MCP_SERVERS`, and no second model beside `fixed_review_delivery`, which pins every role. Nor does
one of these names, or a key's, get in with small letters.

A container has no saved settings, so the product sends `openai::` models through Chat Completions there. An installation
starts on Responses when its OpenAI key is first saved in the settings. The two can differ in what a model does and costs.
`OPENAI_API_SURFACE` (`responses` or `chat_completions`) chooses, from the environment, `--ae`, a named settings
file or `server_settings`. A trial records a choice under `settings_source.deviations`.

[network.py](network.py) works without Harbor. `model_endpoints(env)` names every API address that a container
configured by `env` sends model requests to, Main's first, as the runtime's own resolver answers;
`agent.model_endpoints()` does it for an agent's whole configuration. In a restricted phase Harbor opens Main's host by
itself, and none if Main has no key. A launcher that restricts the phase for more models passes each `host` as
`--allow-agent-host`, and for GigaChat also the host of its sign-in, `ngw.devices.sberbank.ru` unless `GIGACHAT_AUTH_URL`
names another. `INSTALL_HOSTS` is what the installation may contact when the setup phase has an allowlist.

## What each trial records

In `result.json`, under the agent's metadata: `agent_kwargs`, `installation`, `instruction` (`added` names what follows the
task's text: `nothing`, or `instruction_note` or `instruction_suffix` and `skills_note` joined by `+`, with their digest and
length), `workspace`, `settings_source`, `withheld_credentials`, `server_observation`, `server_user`,
`review_pool`, `task_timeout_*`, `server_stop`, `hook_errors`, `task_receipt`, `summary`. In `agent/`: the instruction, the runner's log, the task's result, the server's
output, `trajectory.json` and the data root unless `data_dir` moves it.

Harbor 0.32 skips grading after a pre-task `HealthcheckError`. The benchmark decides how to count the missing reward.
Terminal-Bench 4.1 scores that assigned attempt as zero. A task that ran out of its money (`TOTAL_BUDGET`, `OUROBOROS_PER_TASK_COST_USD`, a
`budget_profile`) pauses in the product until its owner resumes it. One whose provider refuses the key or its account waits
for its owner too, and so does one that asks a question without a limit to the wait. A trial has no owner, so each of these
is its end, not a wait until Harbor's deadline, and what the task did so far is graded. `summary` then has `status`
`failed` and one of these as its `reason_code`:

| `reason_code` | Ended by | Also in `summary` |
| --- | --- | --- |
| `budget_exhausted` | the task's or the server's own money limit | |
| `provider_unavailable` | a provider that refuses the key or its account | `infra_failed`, and `owner_wait` with the `role`, `model`, `reason` and `refusal_code` of the refusal |
| `owner_answer_needed` | an unlimited question to the owner | |

Benchmarks read these fields, so they are part of this interface.
