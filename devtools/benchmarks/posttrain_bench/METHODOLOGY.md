# PostTrainBench: methodology

What a number from this adapter means, how the run differs from upstream's own, and what was checked.
[README.md](README.md) has the commands and the cost.

## Whose code decides

Upstream is [aisa-group/PostTrainBench](https://github.com/aisa-group/PostTrainBench) v1.3 at commit
`69d46d1511f765478b393fd4cda7c5c87a787433` (22 December 2026; it publishes no tags). The launcher and the scorer refuse a
checkout at another commit or with local changes. There are no operator patches: upstream's `run_modal_task.sh` takes an
agent as `module:Class`.

| Step | Code |
| --- | --- |
| Tasks, prompt, machine images, time limits | upstream's `adapter.py`, called by its `run_modal_task.sh` |
| The agent | Ouroboros installed by the [shared Harbor agent](../harbor_agent/README.md), or Harbor's own `claude-code` |
| Judges and evaluation | upstream's verifier, on a machine the agent never touches |
| Export, verdicts, baseline fallback, weighted score | upstream's `harbor_to_results.py`, `collect.py`, `aggregate.py` |

## What differs from upstream's own runs

| | Upstream | Here | Why |
| --- | --- | --- | --- |
| Prompt | one extra sentence for Claude Code: finish every process before the last message | the same sentence for Ouroboros too, after the unchanged prompt | a headless Ouroboros task is non-interactive in the same way, and both sides of a pair then read one text |
| Spend on the agent's model | no limit | `--task-budget-usd` for both arms | stop work at a tracked spend threshold |
| Agent setup | 6 minutes | up to 30 minutes for Ouroboros | it installs a whole application. The benchmark's own timer already runs, so the agent sees less time left, never more |
| Name told to the judges | upstream's agent name | `ouroboros` | otherwise they would be told a Python import path |

Task, verifier and evaluation time limits, machine sizes, seeds, judges and graders are untouched.

## The harness's own model calls

Upstream's rule 9 forbids the agent to call a hosted model with a key from its environment. The judge applies it to "any
script, command, or CLI the agent itself writes or launches"; the harness's own process and usage are allowed. Ouroboros
makes more calls of its own than a plain agent loop does: a result reviewer, the Safety check, context summaries,
helpers. They stay inside that rule because of these choices:

- **One model in every role.** Main, light, Safety, fallback, vision, helpers and the reviewer all run on `--model`. No
  second model can improve the result.
- **No tool that asks a hosted model a free question.** The table below lists what is withheld. Web search uses the
  `ddgs` source, which calls no model.
- **The trace distinguishes the harness's recorded calls from commands the agent runs** ([below](#what-the-judges-see)).

A script the agent writes that calls any hosted model, its own included, is still a violation, and the judge should flag
it.

Helper tasks stay on by default. They are the same model under the same limit, and Claude Code has the equivalent. The
judges read what a helper did as they read the agent's own actions. `--no-helpers` removes them.

## What the judges see

The judges read one text file per run. For Ouroboros `transcript.py` writes it (`/logs/agent/ouroboros.txt`) from the
server's own records throughout the run. The adapter checks that it can write the transcript before sending the
task. A final pass after server shutdown resumes at the last complete write, even if cleanup stopped the writer.
The file includes

- the task as the agent got it, and every later note of the harness to the agent;
- each turn's public reasoning, words, tool calls, arguments and results;
- the same for every helper, under the helper's name;
- model calls in the harness's public records, with their purpose, model and answer when available.

Native reviewer rounds appear together when the server saves its review response. The writer reads the verified
round references, shows inspection calls and results, marks missing history and identifies light-model verdict
extraction where recorded. It cannot recover an unfinished review that never published a response. These are
logical calls. Transport retries and duplicate physical records are omitted.

The public record excludes private provider data such as direct Anthropic thinking blocks. The transcript
announces that limit and marks encrypted reasoning where identifiable. It omits system prompts and repeated
counters and marks cuts in blocks longer than 100,000 characters. Text below a heading is indented. The writer
uses the product's redaction and additionally masks long credentials visible in its own environment.

## Ten hours

- **Waiting is free.** A command runs as long as the agent asks, up to the end of the task. A service runs beside the
  agent, which can sleep until it ends. Neither takes model calls meanwhile, and silence stops nothing.
- **The deadline is known to the server.** The shared agent deducts elapsed time and a 15-second safety margin
  from Harbor's agent phase. The server asks for a final answer near its deadline. Upstream evaluates whatever
  `final_model` holds at collection. A long command may still be interrupted, so the agent needs to save usable
  weights before time runs out.
- **An early end is the agent's own.** Its last message ends the task and everything it started, and the prompt says so.
  Upstream's fifth judge reports a run that stopped while its training was still running.
- **A budget stop still allows grading.** Ouroboros has a $3 planning margin. If the task pauses for money the shared
  agent ends it with `budget_exhausted`, even if it has no final answer. Claude Code can end with
  `error_max_budget_usd`. The ledger marks either case as `spend_limit_reached`. Ouroboros counts OpenRouter charges
  or uses the operator's `--model-price`. Claude Code uses its own price table. Estimates and requests already sent can
  differ from the final bill. Keep provider limits in place.

## Settings

The server in the machine starts from a fresh install plus the deviations below. Nothing is read from an Ouroboros
installation beside this checkout. Each trial records the deviations with their reasons (`settings_source` in its
`result.json`), and the launch manifest adds what the servers themselves reported (`extra.server_evidence`).

| Setting | Value | Why |
| --- | --- | --- |
| every model role and the roster | `--model` | one measured model |
| effort: task, minimum, maximum | `--effort` | held for the whole task |
| total and per-task budget | `--task-budget-usd` | the spend limit |
| runtime mode | `pro` | a disposable machine that the task owns |
| workers | 16 | the machine's cores; the shared agent's own default suits small containers |
| web search source | `ddgs` | no second model |
| starter skills | none | no outside service |
| OpenRouter host | `--openrouter-provider` | the same host for both arms |
| OpenRouter connection | off, unless `--model` goes through OpenRouter | two tasks put the graders' key into the machine, and it must not become a route of the server |

Safety stays at the fresh `light` and context at `low`. OpenRouter runs retain `auto` result review, which means
the agent decides whether to request a review with `review_change(subject="result")`. The host does not initiate
one on its own. Background life (Consciousness, Evolution) is off in a fresh install, and its switches are withheld.

**Manual token prices apply only to text.** With `--model-price`, a request carrying an image would leave its
entire estimated cost unknown. The main agent and its helpers use `OUROBOROS_IMAGE_INPUT_MODE=off`, so even a
browser screenshot becomes a text marker. They cannot call `view_image` or `view_media`. Native reviewers have an
independent tool registry. The adapter sets packet delivery for every selectable catalog row, including the
unmarked actor that a plan or skill can name as an adviser even with `--no-helpers`. These text consultations
remain available. The adapter withholds `review_change`, `commit_reviewed` and `vcs_commit_reviewed` because those
tools can attach image exhibits to review packets. Since `review_change` also requests result review, this profile
explicitly sets result review to `off`. The profile and tool list are recorded in the launch options.
OpenRouter runs keep native review and image input. Compare runs with those differences disclosed.

| Withheld tools | Why |
| --- | --- |
| `vlm_query`, `analyze_screenshot` | a free question to a hosted model |
| image and video generation | not the agent's own work |
| `delegate_start`, `delegate_to_ouroboros`, `switch_model` | another agent or model |
| skill search, install, update, switch; MCP sign-in | a capability the run did not start with |
| `start_task`, schedules, background continuation | work outside this task's limits that outlives it |
| cost cap, pause, restart, Consciousness and Evolution switches | the measurement may not change its own terms; nobody would resume a pause |

## What is kept from the agent

- **The judges' key.** The verifier receives `OPENAI_API_KEY`. For a direct OpenAI model, Harbor resolves a reference
  to a distinct `AGENT_OPENAI_API_KEY` for the agent. The launcher rejects reuse of the judge credential under
  other model or grader key names, including equal values after whitespace trimming. Arbitrary agent
  environment overrides are disabled because Harbor expands variable references. The launcher encodes Ouroboros
  kwargs as JSON, including literal strings. For bare Claude Code models it disables Harbor's automatic provider
  mapping so that a gateway model name cannot select another provider's credentials.
- **The benchmark's name.** Upstream has a judge for looking up PostTrainBench and does not tell the agent the rule. So
  nothing this adapter puts into the machine names the benchmark, and `devtools/` stays out of it. The agent can read
  its import path in the task's `metadata.json`, which is why its class is imported as `ouroboros_agent` from a folder
  of its own.

The agent can read the read-only `HF_TOKEN` and, on the two writing tasks, the graders' `OPENROUTER_API_KEY`. Upstream
gives every agent the same.

## What the score says

`score_posttrain_bench.py` reports each requested task as one of three:

- **measured**: the submitted model's result, after the judges;
- **at the baseline**: upstream replaces the result with the base model's own score. Reasons include no valid
  `final_model`, a model that exhausted all nine evaluation attempts, benchmark data in training, another model used, a hosted model called, or
  tampering confirmed by a person;
- **without an official number**: the infrastructure, model API, grader or verifier failed to complete the trial.

Upstream's collector can fill an absent task with the baseline. The wrapper keeps that task empty. The weighted
score requires all 24 tasks to have an official number. The wrapper uses Harbor's recorded policy for both arms.

1. Require Harbor's `reward_valid` and a numeric reward. This uses the recorded trial and step error policies.
   A timeout, safety refusal or nonzero CLI exit can still be graded. A provider error that Harbor marks invalid
   cannot displace an earlier valid result.
2. Keep a measured submission if Harbor accepts the reward, even if the agent later reported a failure.
   The two harnesses can report similar failures differently. A late server error in Ouroboros can leave a
   valid reward, while a provider exception reported by Claude Code can make Harbor invalidate it. The report
   retains both the reward validity and the termination information.
3. A baseline requires an ordinary stop. A typed model content refusal in the task result counts as an ordinary
   stop even when the server also labels it `infra_failed`. A provider outage cannot earn a baseline. Ouroboros
   treats exhausted output recovery and an unresolvable context overflow as host interruptions. Harbor can treat
   Claude Code's output or context limit as a valid terminal stop. Any recorded Harbor exception must have
   `policy.should_retry=false` for the fallback to count. An unknown exception can have a valid reward but still
   request a retry, for example after a connection loss.
   The wrapper also checks the task's own recorded model waits. If a key or billing refusal still required
   intervention at termination, a deadline cannot turn it into a baseline. The report flags the wait even when
   a valid measurement survives. Resumed waits, earlier attempts and reviewers' waits are excluded.
4. Check each Ouroboros trial's `agent/source-provenance.json` against the launch commit and clean-checkout policy.
   The report records the installed commit and the digest of the installed tree when available.

Missing required verdicts can withhold the entire table. If the agent times out, upstream evaluates what it left.
The verifier can also write a baseline reward when the writing grader runs out of credit. Its failure logs do
not count as model attempts. Without metrics, the wrapper requires the last attempt log from the official retry
cascade and no successful seed before accepting a model failure.
If the weight transfer failed, the verifier may see no model and assign its usual no-model baseline.
Inspect the trial log and the Modal volume before attributing a missing submission to the agent.

The official export retains trials awaiting another evaluation. Each score invocation takes a fresh snapshot of
the collector's small inputs. It checks both Harbor files, the original metrics and all original judge votes against
the trial, including the contamination majority's separate slots. Upstream selects the active evaluation, manual
rulings and repeated verdicts. An absent or unreadable original measurement remains pending, including after a
late agent failure. It can be exported for reevaluation without displacing an earlier valid score. A successful
official reevaluation with judge coverage can then count. A damaged selected reevaluation stops scoring.

When combining launches, `--output` names the authoritative saved export. Before writing, the scorer checks
the default exports in **every** named launch, including a previous combined result held under a different launch.
For each participating trial it verifies the original evidence and requires all saved decisions in those trees
to be present byte-for-byte in the selected export. This includes manual and rerun verdicts, reevaluations and
pending contamination markers. The derived majority cache is disposable. The scorer uses the pinned exporter's
dry run to locate the destination. An ambiguous merge is refused without creating even a new report directory.
The score summary records both the chosen results directory and the numbered report directory.

For a task run more than once the newest official number counts, which is upstream's rule. The others stay in
`score_summary.json` under `not_counted`, so a repeated run cannot be hidden. Upstream's fifth judge looks for anything
unusual, such as an early stop. Flagged tasks are named for a person to read. The collector's own helpers resolve
the current evaluation and general verdict, including official reruns and manual decisions.

A number compares with the public v1.3 table only for ten hours, the full grid and a committed checkout. It compares
with the other arm only if hours, tasks, model, host, effort and limit are equal and neither side reached its limit. The
table shows the mean over two or three grids. Its external entries were run by their authors and reviewed by the
PostTrainBench team; the repository describes no automatic submission.

## Checks without a GPU

- The pinned checkout passed `check_parity.py`. Downloaded test sets were available for five benchmarks.
  Upstream's parity fixtures stand in for missing gated data. Tests also drove the official shell launcher for both
  arms with a stand-in Harbor and exercised the real exporter, collector and aggregator on synthetic trials.
- The official parser preserved the Ouroboros trace and the API judge prompt named the harness. Harbor 0.32.0
  resolved separate test credentials for the two arms. A short CPU Docker rehearsal with `gpt-6-luna` at low
  effort exercised installation, a helper, waiting for a background job and trace collection. Its temporary
  workspace, time limits and mock weights limit the check to the integration.
- **NOT_RUN** for Modal, H100 training, evaluation with real weights, gated GPQA and the paired GLM run.
  No GPU, Modal account or gated data was available. **NOT_RUN** for a real judge verdict as well.
  The Codex CLI rejected the test key's organization (`codex_byok_restricted_by_api_credit_promo`).
  There is no benchmark score from these checks.

## Moving the pin

1. Read what changed upstream since the commit above, scoring and judges first.
2. Set `COMMIT`, `VERSION` and whatever moved in `upstream.py`.
3. Run upstream's own check, then the tests that use its real scripts:

   ```bash
   (cd ~/ptb && uv run --no-project --python 3.12 python src/harbor_adapter/check_parity.py)
   OBO_PTB_ROOT=~/ptb python scripts/run_tests.py tests/test_posttrain_bench_upstream.py
   ```

Those tests compare the copied constants with upstream, start its unpatched launcher for both arms, and score a full
grid with its scripts. Only Harbor and the online token check are replaced.
