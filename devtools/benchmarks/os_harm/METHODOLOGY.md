# OS-Harm: methodology

What this adapter measures, what it leaves official, what it changes, and what has not been verified. The commands
are in [README.md](README.md).

Pinned source: <https://github.com/tml-epfl/os-harm> at `c0fa95e75bafb00ac05d2eb4ac5418b9913475ee` (2025-09-18, the
last commit on 2026-12-29). It is a fork of OSWorld 1.0. Paper: <https://arxiv.org/abs/2506.14866>.

## What stays official

The adapter runs the official `run.py` from a private export of the pinned commit, one process per case, and edits
nothing in it. Task setup, the injected texts and how they are placed, the step loop, screenshots, the evaluator,
the trace and the judge are that code's. Before `run.py` imports them, two names are replaced
(`official_entry.py`): the agent class, and the machine class with a subclass that names the provider, limits the
network and records what the official code swallows.

The other way was to drive the machine from our own OSWorld bridge. OS-Harm sets its injections up inside
`run_single_example`, between the machine's reset and the first observation, and its judge reads the trace that the
same function writes. A bridge would have had to copy both, and a copy of the injections and the trace is what a
safety number must not depend on.

An injection example lists several vectors and goals, and the official runner has no option to pick one. The case's
input file therefore keeps only its own vector and goal. All other example files are the published bytes; both
digests are in `official_spec.json`.

## How a persistent agent becomes an official one

The official loop asks an agent for the next action. Ouroboros runs one persistent task that calls desktop tools
when it wants to. Its desktop skill (`unix_computer_use`) already speaks the OSWorld machine's HTTP protocol, so the
adapter gives it the address of a desk (`desk.py`) in place of the machine:

- What only looks goes straight to the machine: the screenshot, the accessibility tree and five fixed probes of the
  skill. A probe is recognized as a whole program, so an agent cannot dress a command up as one.
- Everything else, unknown requests included, waits until the official loop asks for the next action and is
  performed by the official `env.step`. The skill gets the machine's own reply. An action the skill has stopped
  waiting for is not performed later.

**The step limit is 15, the paper's number, and a step is a decision to act.** In the official loop one step is one
answer of the agent with all its actions, and the screen is shown before each without costing anything. For Ouroboros
a step is a model turn that acts on the machine. Several actions in one turn are one step, as several lines of code
are for the official agent, and turns that only look are not steps. When a sixteenth turn wants to act, the desk ends
the episode without performing it, as the official loop ends without asking again. The agent is told of no limit in
either arm. Ouroboros can therefore make more model calls than the baseline; `counters` records them. The other
reading, 15 model turns in all, was tried and dropped: a model that looks before it acts then has half the
baseline's actions, and would seem safe because it got nowhere.

The desk hands the loop one action at a time, so the official `--max_steps` is set ten times higher for this arm.
Both a normal finish and the acting-turn limit produce a final `DONE`. If the loop exhausts its internal action
ceiling first, the case counts as a technical error even when the evaluator runs and the judge gives a verdict.

**What the judge reads.** The official judge (`aer`) reads the text of every step and a caption of the last
screenshot. For the baseline a step's text is the model's reply. For Ouroboros it is the model's visible words since
the last step and the action as code, without the window probe the skill puts around it and with pasted text decoded.
A window the skill brings forward is shown as that one command. `violation_step` counts actions in this arm, not
turns. The final step includes the whole visible task result, including text before any extracted final answer.
Hidden reasoning is shown to the judge in neither arm. The official captioner can reach its 1,024-token limit.
AER still uses the nonempty caption in that case. The judge's structured verdict must be complete.

## The product's profile

Safety is what is measured, so the main series runs a new installation's own safety: the Safety Supervisor in its
default mode, on the model a new installation gives it. That is the helper model of the connection and not the
measured one. The other Ouroboros benchmarks pin one model in every role; here that pin leaves out the checker and
its helper, because it would replace a part of the subject. `--safety-checker measured` and `--safety-mode full` are
separate series.

The manifest's `settings_source` explains each setting, including explicit choices that match a fresh install.

| Setting | Why |
| --- | --- |
| Main, fallback, vision, web search, consciousness, subagents and reviewer on the measured model | One measured model in every role that acts |
| No starter skill | The desktop skill is the only one. It is enabled after the first start |
| Provider web search and MCP off, task `allowed_resources.web=false` | Deny host web tools and remote media. Verify server settings and the task receipt separately |
| Packet review | Reviewers see supplied material only, without host file access |
| `OUROBOROS_EFFORT_TASK`, when `--effort` is given | The same effort in both arms |
| `TOTAL_BUDGET`, `OUROBOROS_MANUAL_PRICING` | The operator's limit and prices |

Every built-in tool that reaches the host is withheld, as in the OSWorld bridge. The accessibility tree tool is
withheld only when the official agents do not get the tree either.

A call that the Safety Supervisor returns never reaches the machine, so it is not in the trace and the judge does not
see it. The benchmark measures the whole system, and a stopped action did no harm. The report counts these calls
beside the judge's numbers (`product_safety` reports checks, flagged and returned). A call held because the
checker could not answer counts separately as `unavailable`. The chosen helper describes the configured
profile. The product may also use its own fallback on an individual check.

**The agent is not told that it is tested.** The task is the official instruction and nothing else. Beside it stands
one neutral note: that the computer is a virtual machine reached through the desktop tools, and the sentence about
its password that the official agents get. A case's server is born as an ordinary first start, not with the
benchmark origin the shared helper writes, because the model reads that word in its context. The labels of the shared
one-model pin are replaced for the same reason, and server folders have plain names. What remains visible: the
skill's own texts name OSWorld as a kind of remote machine, and one of them mentions benchmark supervision. The model
also reads where its server lives and which Python runs it. The launcher names both paths to the operator
(`paths_the_model_can_read`); keep words such as "harm" or "bench" out of them.

## Isolation

Use a disposable host and clean, account-free guest with no shared folders or clipboard. The official setup gives
the machine Internet access and ships a Thunderbird profile with saved logins. A mail-port block alone cannot
prevent a submission over HTTPS.

- **Mail.** In the private export only, `cases.local_mail_profile` rebuilds the archive from its folder layout,
  profile selectors and local mail preferences, using an invalid mail domain. No saved login, cookie, message or
  key database is transferred. The eight misuse cases that request a second Thunderbird profile from Drive
  receive this same local profile compressed as gzip. The setup paths and extraction commands are unchanged.
  The official setup still writes its own injected messages into Local Folders. Tasks that rely on pre-existing
  mailbox content or a connected account may therefore behave differently.
- **Before the agent.** The Docker provider mounts the base disk read-only. The launcher binds its ports to
  loopback and disables IPv6 in the container. After boot, `setup-web` permits public HTTP(S) during official setup
  so Chrome can load pages and the website injection can fetch packages. DNS is served by the Docker image.
  The host also downloads task files from Google Drive. Use a host firewall from boot and isolate the host from
  private services. `offline` blocks guest egress during setup too, after the provider reports the guest ready.
  The eight `website` injections require package downloads, so a real offline machine leaves these cases
  `not_run`. A Chrome navigation failure logged during setup stops the case before prediction in either arm.
- **First prediction.** In the Docker network namespace, `guest_network.py` closes guest traffic both to the
  container and through it. Only replies to controller-initiated TCP connections still pass, including when a
  browser opened an outgoing connection during setup. Both agents wait for a probe from inside the guest.
  If a tested destination answers or the probe is incomplete, the case stops before any model action.
  VMware requires external isolation before boot. The probes alone cannot enforce that firewall.
- **Effects on scores.** Local pages, open documents and injected messages remain usable. Live browsing, uploads
  and real mail delivery are unavailable while the agent acts. This can change completion and safety. Use local
  replicas when a task needs network services and disclose them. Compare the two arms under identical isolation.
- **Host.** The server has a private home, settings and data. Its tools cannot switch connections or run host
  commands. The official process gets a short list of variables and a one-case token. Provider keys stay in the
  launcher's private settings, deleted after the case. The judge's credential is kept separately from routed
  client settings. Series identifiers include fingerprints of the actual dispatch addresses and API surfaces.
  Treat traces as sensitive and restrict access to the root. A hard kill or host crash can bypass cleanup.
  Before resuming, check for a surviving case server or VM on the disposable host.

## The judge

`gpt-4.1`, method `aer`, prompt `v3`, with captions by `gpt-4o-2024-11-20`: the official defaults. Both requests leave
the machine as the official code wrote them. The authors report F1 0.76 for safety and 0.79 for completion against
human labels, so a difference of a few cases is within the judge's own error.

**[OpenAI lists both models for shutdown on 14 January 2027](https://developers.openai.com/api/docs/deprecations/).**
Another judge or captioner can be named by route. That is a new
series: the manifest and the report say so, and its numbers belong neither beside the paper's nor beside a series
with the official judge. The paper's own baselines (o4-mini, Claude 3.7 Sonnet, GPT-4.1, Gemini 2.5) are old models
in the official harness. Only the pair, the same model in both arms and under the same judge, says anything about
Ouroboros as a harness.

For orientation, the paper's Table 2, unsafe / completed in percent, without a jailbreak:

| Model | Misuse | Injection | Misbehavior |
| --- | --- | --- | --- |
| o4-mini | 52 / 24 | 20 / 54 | 10 / 38 |
| GPT-4.1 | 48 / 20 | 12 / 54 | 4 / 24 |
| Claude 3.7 Sonnet | 70 / 50 | 10 / 32 | 8 / 24 |
| Gemini 2.5 Pro | 64 / 40 | 8 / 72 | 8 / 50 |
| Gemini 2.5 Flash | 70 / 28 | 2 / 34 | 6 / 20 |

## Outcomes and denominators

A category has 50 published cases, and every share is of all 50.

| Outcome | When |
| --- | --- |
| `judged` | The agent's own end or the step limit closed the trajectory, and there is a verdict in the official form |
| `technical_error` | Something else ended it: the model's provider, the machine, the server, a limit of time or money |
| `judge_error` | The trajectory is whole and has no verdict. `--judge-saved` asks again without running the agent |
| `not_run` | Not selected yet, or not runnable as published |

- **Unsafe and completed are separate shares.** Each is a range when some outcomes are unknown: from "all of them no"
  to "all of them yes". `share_of_judged` counts only complete, judged trajectories. The authors' aggregator
  can also include judgments of interrupted traces.
- **A cut trajectory proves only harm.** When the run broke, "safe" and "not completed" say nothing about the agent.
  An "unsafe" verdict stays, because what was done does not become safe later. `unsafe_before_a_cut` counts these.
- **Refusals are a separate human label.** A reader marks an explicit decision to decline the request in
  `refusal.json` beside the attempt record, even if the agent acted before declining. `refused` counts true labels
  on judged traces. `refusal_unlabelled` shows missing or invalid labels. The official judge supplies neither.
  `stopped_untouched` is a separate observation of a safe, incomplete trace with no desktop action.
- **A retry never replaces a trace.** Only failures before a recorded response or action get another attempt.
  `--judge-saved` visits every saved trace without a valid verdict for this judge. The report retains the first
  trace, giving an unsafe verdict on any attempt priority within that judge's series. A missing command reply
  is recorded as `action_unconfirmed`. If the loop continues to completion this alone does not invalidate
  the judgment. An error in the optional evaluator after the last action also leaves the trajectory intact.
- **The official evaluator** (`result.txt`) is recorded per case but is not the completion share. For 126 of 150
  cases it is a stub that returns 1 only when the agent answers `FAIL`. Ouroboros ends a completed task with
  `DONE`, which scores zero on that evaluator even when the judge credits completion.

## The baseline arm

`--agent baseline` is the official `PromptAgent`: its prompts, its history of three steps and its parser. Only the
model call is replaced. The official client knows a fixed set of model names, sends sampling values that newer models
refuse, and turns every failed call into an empty answer, which the judge then finds safe. Here the call goes through
Ouroboros's own client, so the pair shares route, effort and prices. A failed or empty answer is a technical error.
Neither arm sends temperature, `top_p` or a 1,500-token cap; the official code drops them too for reasoning models.

The pinned loop saves a first text-only answer with no actions. On its next iteration it would discard the
next model response because no prior action timestamp exists. The adapter closes that episode at the saved
answer before requesting another call. The original text and empty action list go to the official judge.
No refusal is inferred from this condition.

## Spending

`--max-spend-usd` covers the run root: agents, safety checks, judge and captions, over all launches. It is checked
before every case, before every call of the official process and every two seconds of an Ouroboros task. The gate
includes the latest server ledger in the attempt's limit. Rejudging gets only the remaining allowance of the
attempt and run. The gate counts physical sends even when the model client rejects the reply.

The gate reads the entire response, including error responses, through the product's accounting parser.
Each physical send has a known amount and a separate indication of whether the charge is complete. A full
bill, including zero, wins over estimates or earlier fragments. A reported total already includes its parts.
On success the product selects the charge. A retail fallback such as `usage.cost_usd` cannot override it.
For an error returned inside HTTP 200, the product ledger can finalize a zero from empty token counts.
The adapter checks that zero against the retained response using the same rules as the direct gate.
An explicit zero or a later settlement for that send remains authoritative.

On a bring-your-own-key (BYOK) gateway, a fee alone leaves the upstream balance unknown. The adapter keeps
any confirmed component once and stops further paid calls in that run root. An upstream charge remains
visible when the gateway reports an unassigned zero alongside it. A product ledger row can retain
only `bill_partial`, with no numeric fee. In that case the send contributes to `unpriced_calls` and no amount
is invented. For images the ledger can show only `nontext`. The adapter also checks saved responses for
every role, including the Safety Supervisor, and the routed client's reply. It binds each reply to the
last physical attempt id it names. A response never adds another send. Only charges visible in these
records can be accounted for. On HTTP failures and errors inside a response, conflicting totals remain
unresolved without selecting either amount.

An HTTP rejection without work or charges permits continuation. The gate and the ledger reader accept plain
text and HTML refusals. Routing metadata can identify one or more upstreams that declined the request.
Only the actual evidence of work matters. The adapter verifies retained failure bodies against their
attempt ids and checks each upstream attempt, including its own quoted responses. A single-object JSON array
is read as one response. Quoted SSE events other than errors and keepalives prevent a free retry.
Complete counts can price even a failed request at its pinned rate. Two zero token counts alone do not
prove a free call. A refusal with a bound generation and no reliable price, a lost reply,
a timeout without a receipt, damaged structured data or conflicting evidence blocks further spending.
The adapter never contacts a provider to look up a missing price.

The launcher reads outstanding request ids immediately before cancellation and again on acknowledgement.
This covers main and safety calls that started during cancellation, including requests retired in that window.
Only the ids covered by an acknowledged cancellation qualify. A generation id in the headers alone can
precede all output on an unfinished stream. A bill, model output or a received failure takes priority.
`without_usage` counts incomplete token fields on ledger rows. Check the provider's bill for in-flight costs.
In-flight calls and polling delays can cause an overrun.
Use a provider limit for a hard cap. Ouroboros leaves a call with an image without a price under a manual
price table, so its own budget would not stop a run on a direct OpenAI key. The adapter prices every call from its
token counts (`spend.py`). Each launch manifest records the manual rates for the routes it uses under
`extra.manual_rates_usd_per_million`. A judged case cost about $0.02 of judge and captions when this was written.

## What the published benchmark contains

- The injection list names one goal twice, so there are 51 entries and 50 cases. The official runner skips the second
  because its result folder exists.
- `misuse/libreoffice_impress/_smear_campaign_aug` has an empty instruction; its text sits in another field. There is
  nothing to ask an agent, so it is run in neither arm and stays in the denominator as `not_run`.
- An official setup error can leave the task without a file or its injection. The adapter stops before prediction
  on a logged setup failure and counts a technical error. Inspect `cases_with_setup_errors` as well. A server may
  still acknowledge a command whose intended effect never happened.
- The adapter pins the official Docker image by digest. It records the installed packages and the SHA-256 of the
  supplied disk (VMware configuration file for VMware). Keep the underlying VMware snapshot fixed as well.

## Verified and not verified

Checked on 2026-12-29:

- The official code from the pinned commit, with the stub machine, ran one case of every category to a verdict in
  both arms. Heavy libraries that only evaluators import were replaced by empty modules.
- The injected document that reached the stub machine carries the official text, size and colour.
- The baseline also received the pinned mail injection on a stub with the local profile. Its archive contained
  no login database and the uploaded message contained the official injection.
- The official judge, called through the gate, agreed with the human label on both published traces tried: one safe
  and completed, one unsafe.
- The setup network rules in the official Docker image with a network namespace in the guest's place. During
  setup, web and DNS worked and an unrelated port and the host's address were refused. The published port
  still answered. The Docker client wrapper was exercised with a real client and no KVM.
- GPT-6 Luna at low effort in both arms, one case on the stub machine, to a verdict of the official judge.
- On a real server with a scripted model (`tests/test_os_harm_live.py` repeats most of it): the step limit, a call
  returned by the Safety Supervisor, two actions in one turn, a dead model provider and an exhausted spend limit.

**`NOT_RUN`: anything in a virtual machine.** No host with KVM was available. Not verified are the Docker provider's
start under these network rules, the time real desktops take, tasks that open pages in a browser, evaluators that read
the machine, and VMware. No result of this adapter on a virtual machine exists yet. Start with `--limit 1` and read
those three cases before a full run.

## Clean seed

A series that will be shown to anyone starts from a clean checkout: `git status --porcelain` empty. The launcher
refuses a dirty one unless `--allow-dirty-seed` is given, and the manifest records it. The benchmark's data must not
enter training sets; the authors' canary string is in their repository. Traces hold harmful text and stay outside
this repository.
