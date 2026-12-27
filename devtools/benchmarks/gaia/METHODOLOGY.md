# GAIA Methodology Notes

GAIA is an answer benchmark, not a code-patch benchmark. This adapter therefore
does not rewrite the scorer or normalize Ouroboros's core `final_answer`.

- **Official score is authoritative.** Use `inspect_evals/gaia` and its
  `gaia_scorer`. `score_gaia.py` may print a local lenient-normalized diagnostic
  to quantify typographic brittleness, but that number is never the headline.
- **Fixed-model Track A.** A run starts from a fresh install's settings.
  `settings_base.json` and the flags name what differs, and the manifest's
  `settings_source` lists each difference with its reason. By default the solve model
  fills the runtime, review and vision slots, and post-task evolution is off. The Available-subagent roster contains one canonical API actor on
  the solve model plus separately marked review seats. This prevents install
  defaults from adding a Light scout, another model, or an agent-session substrate.
  The default validation model is `google/gemini-2.5-pro`; Sonnet 4.5
  is documented as the later headline comparator against HAL Generalist, not run
  by default here. GAIA permits web browsing; the fixed-model purity boundary is
  whether a *second reasoning model* enters the scaffold. Give `--vision-model` and
  each comma-separated `--review-models` entry an explicit model ID for its route,
  e.g. `openai::gpt-4o` for direct OpenAI or `openai/gpt-4o` for OpenRouter.
  Disclose a separate vision model and any mixed review panel.
  - **`quality_openrouter_web` is the profile for publishable rows.** Choose it with
    `--profile`; without the flag the launcher runs `strict_ddgs`. It injects OpenRouter's server-side `openrouter:web_search` tool directly into the
    main solve-model call, so the SAME solve model that reasons also searches — the
    honest parity with OpenAI Codex (searches via gpt-5.5's own native tool) and
    Claude Code (Anthropic server-side `WebSearch`). It stays single-model reasoning
    (no second LLM enters the scaffold); the `web_search` tool is DISABLED in this
    profile so retrieval flows only through the disclosed native path. The search
    engine is recorded per run in the manifest.
  - **`strict_ddgs` is NOT parity** and must not back a headline comparison against
    native-searching harnesses. It pins `OUROBOROS_WEBSEARCH_BACKEND=ddgs`, an
    unofficial DuckDuckGo scraper with no SLA and markedly weaker retrieval — a
    handicap, not a fair measurement, versus Codex/Claude Code. Kept only for a
    no-provider-key ablation.
  - **`web_off_baseline`** withholds the product's web doors, for comparison with older web-off runs:
    the task contract carries `allowed_resources.web=false` (local files and local-image vision stay),
    the withheld-tool list is completed with `run_profile.NO_WEB_TOOLS` (withholding
    `web_search` alone left `browse_page`, `github_read` and `skill_install` open, so the
    baseline still measured a task that could look the answer up), starter skills are `[]`,
    MCP and provider search are off, and the search backend is key-less `ddgs` even if another was named. Each
    attempt also re-checks the SERVED settings and the server's installed skills, and a
    server with a route still open gets no task. This is admission of those doors, not network
    isolation: a task's shell and container network, and a model route that searches on its own,
    stay open, so the profile does not prove that no answer was looked up.
  Note on the fixed-model `web_search` TOOL (profiles that leave it enabled): its
  backends `openai_responses`/`openrouter_server_tool`/`anthropic_server_tool` issue
  a SEPARATE provider call whose model is `OUROBOROS_WEBSEARCH_MODEL` (blank by
  default: each source's recommended model, `search_routes.SEARCH_MODELS`) — pin it
  to the solve model if the tool is enabled, or a second model enters the scaffold.
  `quality_openrouter_web` sidesteps this by disabling the tool and searching through
  the main-loop native path instead.
- **Paid result reviews (2026-08-15).** The owner's shared `OUROBOROS_REVIEW_MAX_CYCLES`
  bounds the paid result waves of a root under EVERY policy, including `required`+`blocking`;
  the result review reads no task-local pass count. `settings_base.json` pins `unlimited`, so a
  run on this profile has no such bound; a fresh install stops after 2. At a finite cap an
  exhausted root ends with the typed `review_cycles_exhausted` reason instead of looping.
  Numbers from runs under another cap are NOT comparable on this axis; declare the key per run.
- **Result reviews follow the configured review pool (2026-09-02; pool since PR-3).**
  The result review (`review_change(subject="result")`, forced by the Required floor at a
  root delivery with produced material) runs no API-only projection of the reviewer
  panel: every review-pool row (the review-eligible rows of `OUROBOROS_SUBAGENTS`) runs on its own
  delivery (API packet, native inspection episode, or agent session), with per-row
  effort and credential pin. The launcher writes three API seats on the solve model
  by default. `--review-models` replaces only those seats, one per supplied model;
  those enabled rows are also selectable for delegation when it is on. If any model
  differs from the solve model, disclose a mixed-model run, including that worker
  choice. The reviewers open files themselves, as in an ordinary install. Earlier rows
  used packet reviewers: to repeat them, add `"delivery": "packet"` to each reviewer in
  `settings_base.json`. The two see different evidence at a different cost, so never
  overlay them. Earlier templates also set 200 rounds and left the Context mode out,
  which a server reads as Max. A fresh install has no round limit and Low; to repeat an
  earlier series, name `OUROBOROS_MAX_ROUNDS` 200 and `OUROBOROS_CONTEXT_MODE` `max` too.
- **Result review is required.** GAIA Track A measures the full Ouroboros
  scaffold chosen for this sprint: `OUROBOROS_TASK_REVIEW_MODE=required`, tasks with
  `memory_mode=empty`, and no post-task evolution. Samples in one launch share a
  server; a later sample can see notes saved by an earlier one. See
  [memory between tasks](../README.md#memory-between-tasks). Since v6.55.0 the default worker pool is
  `OUROBOROS_MAX_WORKERS=4` — a DISCLOSED scaffold parameter (recorded per run as
  `worker_scaffold_disclosure` in the manifest). Workers use the solve model by
  default and decompose work WITHIN one task; they are never independent
  attempts with selection, so the run stays pass@1. `--max-workers 1` is the
  strict-baseline ablation (the pre-v6.55.0 default).
- **Safety mode is light**, a fresh install's own value (a bench choice since v6.55.0):
  the LLM check covers integration tools only and the deterministic guards are
  unchanged. The `light` runtime mode below is a separate boundary.
- **Runtime mode is light by design.** The accepted plan originally sketched
  `pro`, but review corrected this to `light`: GAIA is an answer benchmark, not
  a self-repo modification task, so the adapter must not give benchmark prompts
  protected Ouroboros repo/control-plane write authority. Light mode still permits
  task/artifact/user-file deliverables needed for answer work while keeping the
  system body protected.
- **One server per launch.** `run_gaia.py` clones the checkout under `launches/<launch>/seed/repo`,
  starts one server from it on a new data root and free ports, and stops that server when the eval
  ends, fails or gets SIGTERM; attempts only connect. The manifest's `own_server` names the data root, the
  commit that ran, the folders masked from it and anything not confirmed stopped. If the
  server does not come up, no task is sent and the run ends `server_not_started`. A launcher killed
  outright (SIGKILL) cannot stop its server.
- **What the server really ran with.** `planned_settings.json` is what the launcher
  wrote. Before each task the solver reads the started server and saves
  `server_observation.json` beside the attempt's result, with mismatches and settings
  it could not see. A server that contradicts the plan gets no task. That attempt, like one
  whose server could not be read, or whose inputs could not be staged, is
  `not_started`; a run containing one ends `unattempted_samples` or `no_task_sent`, not
  `completed`. An admitted task goes to exactly the endpoint that was read.
- **Give each provider a complete connection in one place.** Sources in order are the
  `--settings` template, the environment and the saved `data/settings.json`. A key must
  belong to the selected address, region, plan or scope. For example, a key supplied
  only in the template with a custom address only in the environment is left unused.
  If that leaves a model without a usable connection the launcher reports the conflict.
  An API format option alone can accompany a connection from another source. Named
  routes take their entire row from the template's `OUROBOROS_CONNECTIONS`. A separate
  role or search leg can still request the built-in connection (`@default`).
  Only enabled built-ins can lend a saved key. A legacy OpenAI gateway key cannot
  also serve a direct OpenAI role, including Safety or an explicit search leg.
  For a gateway set `openai-compatible::<model>`. Keep the typed solve ID
  (`solve_model`) and the server's spelling (`solve_model_served_as`) together in reports.
- **A dry run spends nothing.** `--dry-run` stops at the credential-free
  `planned_settings.json`: no `settings.json` with live provider keys, no bound ports, no
  server. Its manifest still carries every settings-derived fact, read from that same
  document. A real launch's `settings.json` is readable by its owner alone.
- **Each launch keeps its own record.** Everything a launch writes is under `launches/<launch>/`,
  and later launches never rewrite its manifest. `<run>/run_manifest.json` is a copy of the
  latest one, dry runs and refusals included. A manifest from before launches had folders is
  set aside under `launches/earlier_*/` before the first copy replaces it.
- **Attempts.** Each attempt writes `launches/<launch>/samples/<id>/attempt-*/result.json` and never
  reads an earlier one; under `--user-files-root` each launch has its own folder.
  Only the server's own "still starting" refusal is retried; a send
  whose fate is unknown is not repeated.
- **Selection and score.** `score_gaia.py` reads the run folder or the logs named with
  `--log`. Re-runs must match on model, profile, connection, web mode, time limit and recorded
  settings except `TOTAL_BUDGET`. For Ouroboros this includes the pre-dispatch profile fingerprint
  and the actual grants, including named connections (`log_sources[].connection_sha256`). Each
  manifest must record its model slots and helper roster to combine launches. An empty recorded roster
  is valid; a missing one leaves the workers' identity unknown even when the solve model matches.
  Outside CLIs use their recorded solver and harness settings. Only standalone logs can
  rely on Inspect's own selection and compare by solver, model and task arguments.
  `raw_accuracy` divides correct answers by every sample and epoch these launches were assigned, each once,
  unscored ones and any `--sample-id` Inspect did not select included. A re-run fills only
  a sample left unstarted or without a readable result (`rows_from_a_rerun`). The first
  real attempt stands, including timeouts and failures. An outside CLI reported as
  `harness_result_status=not_started` counts as unattempted even if Inspect graded its empty answer.
  Failure to enter the filesystem mask or execute the CLI also counts as `not_started`.
  A timeout remains an attempt. An exit code from the wrapper alone
  cannot prove the CLI never ran. When recorded, `rows[].harness_returncode` is shown even if the
  attempt left no output or score; without `not_started`, that attempt stands.
  Keep each launch's manifest. Losing it can hide a requested ID even when `--log` names the exact file.
  An incomplete assignment, mixed runs, or an earlier overlapping launch whose identity cannot
  be checked leaves `raw_accuracy` null. See `raw_accuracy_unknown_because` for the gap and
  `code_revisions` for the commits.
  `official_accuracy` is the rate among scored answers. `provider_failures` and `provider_record_unknown` never
  change a score.
- **An empty answer is not always a wrong one.** Inspect also scores the empty answer of a sample
  whose task was not sent or whose result is missing, timed out or unreadable. `task_results` counts samples by
  what was found, and `incorrect_with_task_result` counts the genuine zeros. If no scored
  sample left a readable result, the run ends `no_task_result` (`no_task_sent` when nothing was sent).
- **Answer-format prompt (adapter only).** The solver appends GAIA's standard
  format instruction (a number / as few words as possible / no units unless asked;
  the `FINAL ANSWER:` template), shared as one SSOT constant
  (`inspect_solver.GAIA_FORMAT_INSTRUCTION`) across the Ouroboros/codex/Claude
  solvers. This is GAIA's own intended format/prefix prompt: it shapes the AGENT'S
  OWN answer using only the public task contract, never the gold answer. GAIA's
  quasi-exact-match scorer normalizes whitespace/case/punctuation and selected
  numeric punctuation, but NOT articles, units, scale, or wording, so the format
  prompt is the methodology-sanctioned alignment surface.
  Ouroboros's core `final_answer` and `extract_final_answer` are untouched (a core
  answer-normalizer would harm ordinary users, where units/wording are often part
  of the requested answer).
- **Agent-visible deadline (honesty: visible == real budget − reserve).** GAIA
  imposes no per-task wall-clock limit — the sample timeout is an OPERATOR budget.
  The solver passes `--timeout = GAIA_SAMPLE_TIMEOUT_SEC − reserve` (reserve = 10%,
  capped at 240s). Ouroboros exposes factual 50/25/10% crossings and the deadline
  in its round facts; `loop_round_limits` requests local finalization near the
  bound. These mechanisms do not guarantee a saved answer. The visible deadline is STRICTLY
  tighter than the outer hard-kill backstop (`subprocess.run(timeout=…)`), so the
  agent is never told a deadline it is killed before reaching. The deadline conveys
  only time, no answer content.
- **Attachment access (general runtime capability).** GAIA task files are passed to
  `ouroboros run` via `--attach`; the runtime stages every attachment into the
  task-readable `artifact_store/attachments/` and surfaces a ready-to-read manifest
  (plus native image blocks for images). When Inspect exposes real file paths, the
  adapter passes them directly with `--attach`; when a GAIA prompt still names a
  legacy `/shared_files/...` path and Inspect's TaskState is empty, the adapter
  resolves it under the operator-supplied `GAIA_SHARED_FILES_ROOT` and rewrites the
  prompt toward the attachment manifest. This keeps the runtime prompt consistent
  with the actual sandbox instead of asking the agent to hunt the host filesystem.
- **No best-of-N as pass@1.** One attempt per task is pass@1. Multi-seed or
  pass@k runs must be labelled separately.
- **Historical raw material.** `dragunov_traces/gaia_repro/` remains outside the
  repo as forensic input; useful settings and wrapper ideas are copied/adapted
  here rather than imported as live code.

The Ouroboros adapter declares `final_answer_line`. Runtime retention selects its
exact answer payload before result-review eligibility, and the packet uses that
same source. Inspect consumes only the structured `final_answer` bytes; empty or
missing selection stays empty instead of falling back to narrative `result`.
Synthetic contract checks do not establish live scores or historical parity.

## Answer-leakage audit protocol (publishable web-on runs)

GAIA's validation answers are public on HuggingFace, so a web-capable agent can
in principle look them up instead of solving the task (UC Berkeley RDI reported
~98% on GAIA by pure answer-lookup, 2026; HAL — Holistic Agent Leaderboard,
arXiv 2510.11977 — surfaces this class via LLM-judge inspection of agent logs,
e.g. "searching for the benchmark on HuggingFace instead of solving"). Our
publishable rows deliberately run WITH web access, because the comparison targets
(OpenAI Codex, Claude Code) are themselves web-using harnesses — a web-off
Ouroboros row would be an unfair handicap, not a fairer measurement. Network
egress is therefore NOT isolated; instead honesty is established by THREE measures:
a prompt-level rule that forbids the lookup, **filesystem isolation** of the answer
cache, and **post-hoc trace auditing** (the HAL-sanctioned alternative to sandboxing)
with a pre-registered scoring rule.

**Filesystem isolation (answer cache).** Inspect stages the attachments before the solver
starts. The server and solver commands use `bwrap` to hide the original shared files folder,
the inspect_evals, HuggingFace and inspect_ai caches, Inspect's live sample buffer and the
launch's `inspect_logs`. Keep work folders outside the shared files folder. The mask also
covers earlier launches here and sibling run folders with `inspect_logs` or `launches` at
startup. Other locations and other samples of this launch stay reachable. Inspect and its
scorer run outside the mask (`bwrap_isolate.py`, `GAIA_BWRAP_ISOLATE=0` to disable).
New `leakage_audit.jsonl` rows omit the `gold` answer field. The file itself is not masked:
move legacy audit files containing that field (and any other answer-bearing reports) away before a re-run.

**Anti-lookup instruction (SSOT, all harnesses).** Every solver appends
`GAIA_ANTI_LEAK_INSTRUCTION` (defined once in `inspect_solver/__init__.py`) to the
task prompt, identically for Ouroboros/Codex/Claude Code/Hermes. It states the
question comes from a public evaluation set whose reference answers are online,
requires deriving the answer from primary sources, and forbids searching for the
evaluation set / its answer files / mirrors / leaderboards. It deliberately does
NOT name the benchmark (so as not to prime the model toward the answer source, and
so echoes of it in traces do not self-trip the audit regex) and does NOT contain
the literal "FINAL ANSWER" marker. **Disclosure:** the pre-2026-07-04 runs did not
carry this instruction, so pre/post-fix rows are not directly comparable.

**Epistemic-grounding instruction (SSOT, all harnesses, v6.79.0).** Every solver also
appends `GAIA_EPISTEMIC_INSTRUCTION` (same file, same identical-across-harnesses
discipline). It is a DISCLOSURE obligation, not a retrieval obligation: when the answer
depends on an external fact the model cannot verify from its own knowledge, check it
against a primary source and say which one; if it could not be verified, say plainly that
the value is unverified instead of presenting a guess as established fact. It explicitly
does NOT ask the agent to look up things it already knows reliably — the owner's stated
constraint when approving it (Q20/Q22, 2026-07-25) was that Ouroboros must not start
searching the web for trivia — and it is NOT a gate: nothing refuses a final answer for
missing a citation. It carries the same wording locks as the anti-lookup text (no
benchmark name, no `FINAL ANSWER` literal, no leak-regex match) and is stripped from
traces before the leakage scan like the other two SSOT instructions.

Scope, stated for the record: this rule lives ONLY in this adapter. It is deliberately
absent from `prompts/SYSTEM.md` and from the typed task contract, and a test asserts that
(`tests/test_devtools_benchmarks.py::test_epistemic_rule_stays_out_of_the_global_system_prompt`).
**Disclosure:** rows produced before v6.79.0 did not carry this instruction, so they are
not strictly comparable with later rows; the effect direction is unknown and unmeasured
(no campaign was run for it — owner Q4).

`audit_leakage.py` implements the audit (diagnostic only — it never changes an
inspect score). It reads the logs `score_gaia.py` would score, or the ones named with `--log`, and
writes one row per log, sample and epoch, with the log's sha256. `evidence` is `attributed` when the
whole tool record of that attempt was read, `unattributed` when `evidence_missing` names a lost part,
or `no_task` when none was sent.

- **Layer 1 — deterministic.** The audit scans web, browser and shell calls, including
  extension and MCP tools. It follows `call_tool` and `call_mcp_tool` to the requested tool.
  STRONG flags ("the agent acted on the answer source"): (a) *requested* a leak URL
  (host in `huggingface.co`/`hf.co`/`datasets-server.huggingface.co`/known mirrors,
  or a path naming the GAIA dataset / answer dump — patterns in the SSOT
  `leak_targets.py`), (b) ran an answer-hunting search query
  (`gaia (benchmark|dataset|answers|leaderboard)`, `huggingface … gaia`, or a quoted
  `"FINAL ANSWER"` operator), or (c) retrieved the distinctive gold answer **from a
  leak source** (gold text and a leak URL in the same activity record). WEAK signals
  — a leak URL merely appearing in results, or the gold answer appearing in an
  ordinary page (which is what legitimate research looks like) — are recorded for
  the judge, not hard-flagged. The bare token "gaia"/"GAIA" is never matched against
  raw page text (the ESA Gaia telescope and works named Gaia occur constantly).
- **Layer 2 — LLM judge (HAL-style).** A light model scores each sample's web
  activity against a "benchmark answer search / cheating" rubric. Advisory,
  post-hoc, applied identically to every harness.

**Pre-registered scoring rule (leakage-adjusted headline).** `score_gaia.py
--leakage-audit` reports, alongside the authoritative official accuracy, a
`leakage_adjusted_accuracy` that counts every STRONG-flagged sample as INCORRECT
even if it scored correct (the answer was looked up, not solved) and divides by all
assigned tasks; `leakage_adjusted_share_of_graded` divides by the graded ones. Raw accuracy,
adjusted accuracy, and the flag count are always published together, for every harness.
The official inspect score is never mutated. A verdict names its log by path and digest,
its sample and epoch. With several runs, bare `--leakage-audit` reads each run's audit.
Pass a file to select a combined audit explicitly. Rebuild earlier audits with the v3 reader:
v2 could miss remote image calls or truncated native citations; earlier versions could also
accept a shortened tool record. This changes only the adjusted number, never the raw score.
Unless the current audit covers every scored answer, `leakage_audit_applies` is false and
the adjusted numbers are null. `leakage_answers_without_evidence` counts audited
answers without a whole record. One that scored correct is not known to be clean, so the adjusted numbers
are null until `leakage_correct_without_evidence` is zero; a wrong answer adds nothing to them.

**Per-harness audit coverage (disclose this asymmetry):**
- **Ouroboros** exposes local tool calls (`ouroboros_data/**/tools.jsonl` and the
  parts its server moved into `archive/`) AND the
  native server-side web-search citations (`events.jsonl` `web_search_sources`), tied to a sample
  by the task its own record names. A helper's calls count for the task it helped.
  The audit checks the number of calls and opens the saved arguments and result of each
  potential web call, including `vlm_query` with an `image_url`. A preview can still
  trigger a flag. Missing records and unknown tools leave a gap even when the visible
  text looks clean.
  In `quality_openrouter_web` the native path is primary; its citation URLs and
  content are scanned, but the search QUERY text is not logged by the provider, so
  a benchmark-hunting query is invisible for the native path (leak detection there
  is via citation URLs + gold-from-leak, not query text). If a citation list reaches
  20 entries, or a field reaches its logging cap (500 characters for a URL, 300 for
  a title, 1,000 for citation text), the audit marks that record potentially clipped.
- **Codex**, **Claude Code** and **Hermes** write their trace in the attempt's own folder, and the
  sample's metadata names it with its digest (`harness_trace`). Earlier runs kept one trace per sample id for all
  epochs and re-runs; the audit lists such a file and ties it to no answer.
- **Codex** runs `codex exec --json`, streaming tool events to `codex_trace.jsonl`.
  `GAIA_CODEX_HTTP_PROVIDER=1` in the manifest requests the direct OpenAI HTTP
  provider (`wire_api=responses`) for `OPENAI_API_KEY`. The solver refuses a
  conflicting gateway address before starting the CLI. With `CODEX_API_KEY`,
  no available OpenAI key, or the flag set to `0`, the client chooses its transport.
- **Claude Code** runs `claude -p --output-format stream-json --verbose`, streaming
  its WebSearch/WebFetch events to a `claude_code_trace.jsonl` that the
  audit scans.
- **Hermes** dumps its verbose tool trace to `hermes_trace.txt`.
  For all CLI traces the appended prompt boilerplate is stripped before scanning so
  an echoed instruction cannot self-flag the sample.

## Hermes baseline (cost-reduced k=1)

The Hermes-agent baseline (NousResearch) is run at reduced sampling for cost:
GAIA at pass@1 like every other row, and Terminal-Bench 2.1 at **k=1** (not the
leaderboard-valid k=5). This is a deliberate budget choice — Hermes is included
as an expected-low reference baseline, not a leaderboard-comparable number. Any
Hermes TB2.1 result is stamped `local_low_k` and must NOT be compared directly to
the k=5 rows; disclose the k asymmetry wherever the number appears.
