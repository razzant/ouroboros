# SWE-bench Pro V2 methodology

How `v2/run_v2.py` measures an agent on SWE-bench Pro V2, and what its numbers mean. The commands are in
[README.md](README.md).

**A V2 number does not compare with a v1 number, ours included.** Our published pair (Ouroboros 58.2%, Codex CLI
59.4%) was made on v1. V2 has other tasks, other instructions, other tests, no network and less time (section 7).
Neither "V2 is harder" nor "the agent got worse" follows from the difference. The v1 method is in
[METHODOLOGY_V1.md](METHODOLOGY_V1.md).

## 1. What is measured

Release `v2.0.0` of [scaleapi/SWE-bench_Pro-os](https://github.com/scaleapi/SWE-bench_Pro-os/blob/main/v2/README.md),
commit `66f92766bba642462d4bbe5479e83f91f9211862`: 642 tasks of 11 repositories, and HARD-51, the 51 of them that at
least two of five model families failed. Each task is a Harbor task: the instruction, a public image and a verifier.

The launcher pins the release by the digest of its own `SHA256SUMS` and checks all 6436 files before every launch.
An edited file refuses the run, and so does an added one: it could change what is graded while every listed digest
still matches. The images are named by tag, and a registry can move a tag, so `images.json` keeps the digest each
tag had when the run began. Docker uses an image it already has, so start a run without older copies.

One run folder is one measurement: one agent, model, effort and task list, on one Harbor version and, for Ouroboros,
one commit. The launcher names the field that differs when it refuses a change. Every trial installs the checkout anew,
so leave it as it is while a run works. The configuration keeps its commit, a digest of its edits and a digest of the
product as it enters a container, which also covers files that Git does not track. A trial that would run with anything
else ends before its task and is `broken`.

## 2. The locked protocol

| V2 asks | What the launcher does | Where to see it |
| --- | --- | --- |
| The agent works without network, only the model's address is allowed, web tools are off | Harbor's `no-network` agent phase plus one `--allow-agent-host`, taken from the product's own route resolver. Ouroboros's web, browser and skill-installing tools are withheld, and MCP and the provider's own search are off | `official_command` in the run manifest, `tools_withheld` and `web_denied` in each trial's `task_receipt` |
| The verdict comes from a clean image | `patch_replay:PatchReplayAgent` of the release applies each captured patch to a pristine image, and the unchanged verifier runs there. This is the reported number, and the verdict of the agent's own sandbox stands beside it | `clean_image` and `agent_sandbox` in `report.json` |
| 50 minutes per task, a partial patch counts | Harbor's own limit of 3000 s. Ouroboros is told to finish 60 s earlier, as the release's agents are (`timeout 2940`), so it ends by itself and leaves time for the capture | `task_timeout_sec` in each trial's metadata |
| Probe the sandbox before trusting it | Every launch that will start an agent first runs one probe task: both probes of the release and our own (section 3). A sandbox that is open, or a probe that cannot tell, refuses the run | `sandbox` in the run manifest |

One attempt per task. The instruction reaches the agent word for word, without a note of ours and without the
benchmark's name.

**The patch.** After server shutdown the adapter runs `git add -A` and writes the output of `git diff --cached` to
`/logs/agent/model.patch` as the task user. It excludes `.ouroboros/` folders at any depth because the product keeps
temporary scripts there. Before capture it clears the index lock a stopped Git process can leave behind, and asks for
1 MB of room, because on a full disk Git would find no change at all. The capture has 300 seconds, as in the release's
agents. Without room, or with a diff that breaks off for want of time or space, there is no patch, so half of the work
is never graded as the answer: the attempt counts as `broken`. The diff is taken against `HEAD`, so an agent that
commits its own work loses it, as the release's agents would. The adapter never commits, and `agent_moved_head` counts
the attempts in which `HEAD` moved.

Harbor then copies the patch to the host. Either agent logs the length of its patch first, and only a file of that
length is its patch: the copy can break off, and the 50 minutes can end while the release's Codex agent is still
writing. Any other file is neither graded nor counted, even if it would have passed. The verdict of the agent's own
sandbox does not come from this file and stands.

Harbor also cuts the text of the API key out of every file of a trial, and the patch is one of them. A short key such as
`none` is a word that stands in code too, and the clean image would grade code that the agent did not write. So the
launcher takes no key of fewer than 20 characters.

`agent_not_stopped` counts the attempts whose Ouroboros could not be shown to have ended before the first verifier, for
which Harbor opens the network and brings in the tests. What is left of the agent can touch the verdict of its own
sandbox and nothing else: the patch was taken before, and the reported number comes from a clean image.

Harbor limits the agent phase. Separately, the launcher interrupts a stuck Harbor job after four hours per assigned
task, enough for a sequential build, setup, solve, verification and cleanup. A probe job has one task. That outer
limit never extends the agent's 50 minutes.

**The release's history probe needed help.** `make_probe_task.py --kind leak` of `v2.0.0` stops with an error before
it writes a task. The launcher fills in the same template with the same values.

## 3. Is the network really closed on Docker?

The release recommends Modal and asks for Harbor 0.22 or later. Harbor also closes the network on Docker, with a
proxy and a packet filter in a container of its own. We tried every way around it that we know, on 29 December 2026,
inside a V2 task image (Docker 29.1.3, Linux 6.8), with `api.openai.com` as the allowed host:

| Way out | Harbor 0.22.0 | Harbor 0.32.0 |
| --- | --- | --- |
| Resolving other names | open | closed |
| Any address, with the proxy's own socket mark | **open** | closed |
| Ping, raw and datagram | open | closed |
| A DNS server of one's own (UDP, TCP, TLS) | closed | closed |
| HTTPS or HTTP straight to an address | closed | closed |
| The allowed name at a foreign address | closed | closed |
| IPv6, and ports of the Docker host | closed | closed |

So on 0.22 a process in the task container can reach any site. The release's own network probe does not show it: the
six sites it asks for fail as they should, and only its DNS line gives a hint. Harbor closed the hole in 0.31.0 by
taking the `NET_RAW` capability from the task container, without which a process can neither set that mark nor ping.
**The launcher therefore refuses Harbor before 0.31**, and its probe tries every row of this table on each launch.

What a closed network does not stop: the model's host itself. The API key is in the container, and whoever holds it
can use what that host serves, a search tool for instance. Both agents have their web tools off, and the traces
show what they called.

## 4. What the numbers mean

`report.json` divides both numbers by **every task the run was asked to solve**. Each task has exactly one status in
`result_index.jsonl`:

| Status | Meaning |
| --- | --- |
| `resolved` | The verifier passed in the clean image |
| `unresolved` | There is a patch, and the verifier did not pass |
| `no_patch` | The agent worked and changed nothing |
| `broken` | The attempt says nothing about the agent: it never started, the provider ended it, or its patch was lost |
| `not_run`, `not_regraded` | There is no attempt, or no clean verdict, yet |

Only `resolved` counts as solved. While a task is `not_run`, `not_regraded` or has a broken attempt, `complete` is
false: the numbers can still change, and a report of them has to name what is missing. The launcher then ends with
status 1.

**Broken attempts.** An attempt that ran out of time or of its own money, or whose agent ended with an error, is an
answer. An error of the first verifier does not void it either, because the clean image gives the verdict. For Ouroboros,
Harbor's own table decides which failures void an attempt, and the task record adds the provider's failures that Harbor
does not see, a task left waiting for another key or for money on the provider's account included. For Codex its event
log decides alone. The release's agent loses Codex's exit status, and when the time runs out, Harbor names the failure
after the last error in that log, a reconnect that Codex got over included. For both, a conversation that outgrew the
model's window is the agent's own doing and stays an answer. A refusal under the provider's usage policy counts as the
provider's doing for both, although Harbor's table would keep it as an answer. So does a failed turn of Codex that nobody
can explain: it is seen instead of being held against Codex.

`--retry-broken` does **all** broken attempts again, also one whose partial patch had passed: the choice never looks at
a verdict, so it cannot keep the better of two results. Without the flag nothing is tried again. A broken attempt that
left nothing gets no clean run of its own.

**Several launches.** A launch starts Harbor jobs of its own and never resumes, moves or deletes an earlier one. The last
finished attempt at a task counts, whatever its verdict. The others, cut short or done again, are `superseded`: the
report counts them and their cost. A clean verdict belongs to the solving job whose patches it replayed, so a new attempt
never inherits one. A clean verifier that does not finish leaves the task `not_regraded`, and the same command grades the
same patch again. A patch that makes the tests hang never gets a clean verdict: the run stays incomplete, its number
already counts the task as not solved, and a report of the run has to say so.

Report with a result: both numbers, the task set, `complete`, the statuses, `superseded.attempts`, `verdicts_differ`,
model, effort, Harbor version, Ouroboros commit, and the other half of the pair.

## 5. The pair

**What Ouroboros runs with.** The measured model at the run's effort in every role, one reviewer included. No helpers,
no web tools, no starter skills, no MCP servers. Runtime mode Pro, Safety mode Light, two workers. Every task gets a
fresh installation, so nothing is remembered from one task to the next. Each trial's metadata lists all its settings and
what the running server reported back (`agent_kwargs`, `settings_source`, `server_observation`). The operator's own
Ouroboros settings are not read. Of the launching shell Harbor gets what programs, Git and Docker need on the machine and
the settings of the chosen Harbor environment, such as `DOCKER_HOST`. The solving job alone gets the key and the options
of the measured model's provider as well.

**What Codex runs with.** `--agent codex` runs `locked_codex:LockedCodex` of the release (Codex CLI 0.155.1) with the
release's configuration. The launcher fills in two of its lines: the address of the same endpoint and the same effort.
The operator's Codex login is not used. Tasks, images, network, time limit and grading are the same for both agents.

**What differs** belongs to the harness: Ouroboros installs a Python server into the image before the clock starts,
and starts it inside the 50 minutes. Codex is one binary. Both share the task's 1 CPU and 4 GB with the project's
own tests. The Codex agent cannot hold a spending limit.

**The API.** Codex always uses the Responses API. Ouroboros uses Chat Completions, unless the launching shell sets
`OPENAI_API_SURFACE=responses` for an `openai::` model. A new OpenAI connection made in the app starts on Responses, so
set it to measure what a new user gets. The setting is part of the run's configuration. We have run the default only.
Name the API with the result.

Try one task with each agent before a paid pair. On 29 December 2026 we met two obstacles. OpenAI refused Codex for our
test organisation, because it takes part in the monthly API-credit benefit of a ChatGPT subscription
(`codex_byok_restricted_by_api_credit_promo`). And Codex 0.155.1 does not know `gpt-6-luna`: it falls back to generic
model metadata and warns that this can make its work worse. It knows GPT-5.4, 5.5, 5.6 Luna, Sol and Terra, and GPT-6
Astra. Choose one of these, or say so with the result.

Compare the two `result_index.jsonl` files task by task. On 51 tasks a difference of a few tasks is within chance.

## 6. Money

`--per-task-usd` becomes the product's limit for the task and for the whole container. A limit needs a price, and the
closed container cannot look one up, so the launcher takes it from the public LiteLLM list and passes it along
(`price` in the manifest says which list, with its digest). `--tariff` names a price for a route the list does not
know. Both sources must give all four rates in USD per million tokens, including `cache_write`. Before sending a
prompt the product reserves its cost at the highest input rate, which may be the rate for a cache write.
The launcher refuses incomplete and all-zero tariffs. The public OpenRouter API needs no tariff. Its prices are on the
host the container can reach. A run keeps the price it began with.

The tariff has one rate per kind of token. A provider that charges more for very long requests is undercounted there.
The limit applies to each attempt. A retry or a restart of a cancelled attempt gets a new budget. An OpenRouter key with
less than that limit left starts no task: the attempt is `broken`.

A cost is final when Ouroboros has closed its account of the task. Provisional are the amounts of an open account, and
Harbor's estimate for Codex: Codex reports no money, so Harbor multiplies its tokens by a price list. Each attempt
contributes to at most one subtotal. An unknown cost stays null. The same rules apply to superseded attempts.

## 7. Differences from v1

| | v1, as we ran it | V2 |
| --- | --- | --- |
| Tasks | 731 | 642: 89 dropped after review, 529 statements rewritten |
| Verifier | one evaluator script, run once on our patch files | a verifier in each task, run in the agent's sandbox and on a clean image; test lists regenerated, 214 test patches and 38 reference patches revised |
| Images | `jefzda/sweap-images`, with future history that we stripped ourselves | `ghcr.io/scaleapi/swe-bench_pro-v2`, history removed by the authors |
| Network while solving | open | only the model's address |
| Time | 75 minutes by default | 50 minutes |
| Instruction | our prompt around the task's fields | the release's text, word for word |
| Patch | filtered: build output, caches, binaries and stray lockfiles removed | the release's plain `git diff` |
| Second attempts | automatic after an infrastructure failure | only on request, for all broken attempts at once |

## 8. Limits

- Checked on Docker only. Modal and Harbor's other environments go through the same probe, but we have not run them.
- The images are `linux/amd64`. HARD-51 needs about 62 GB of image layers, the full set about 544 GB, compressed.
  Harbor leaves pulled images on the disk.
- 77 of the 642 images are Alpine (musl), and 39 are Ubuntu 20.04 with Python 3.8. The
  [shared installer](../harbor_agent/README.md#installation-images-and-users) brings Python when needed and ignores
  package indexes left over from image builds. On Alpine it omits browser and code parsing packages without wheels.
