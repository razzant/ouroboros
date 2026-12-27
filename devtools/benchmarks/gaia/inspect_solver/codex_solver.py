"""Inspect solver that drives **OpenAI Codex CLI** (`codex exec`) as a GAIA harness.

Part of the multi-harness GAIA comparison rig (sibling of ``claude_code_solver``).
Codex is OpenAI-lane (model-locked to OpenAI providers in practice); default model
is gpt-5.5. Use the HTTP override for a direct OpenAI API key and leave
client-managed authentication on its own transport.

Driver self-test:  python3.11 codex_solver.py "What is 7 times 8?"
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

if str(pathlib.Path(__file__).resolve().parents[4]) not in sys.path:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))

from devtools.benchmarks.gaia.inspect_solver.claude_code_solver import _extract_final_answer  # noqa: E402
from devtools.benchmarks.gaia.inspect_solver.harness_auth import OPENAI_HTTP_BASE, prepare_api_key  # noqa: E402
from devtools.benchmarks.gaia.inspect_solver.ouroboros_solver import (  # noqa: E402
    _attachment_paths_from_state,
    _state_prompt,
    new_attempt_dir,
)
from devtools.benchmarks.gaia.inspect_solver import (  # noqa: E402
    GAIA_ANTI_LEAK_INSTRUCTION,
    GAIA_EPISTEMIC_INSTRUCTION,
    GAIA_FORMAT_INSTRUCTION,
    invoke_harness,
    trace_metadata,
    write_trace,
)

try:
    from inspect_ai.solver import Generate, TaskState, solver
except Exception:  # pragma: no cover
    Generate = Any  # type: ignore
    TaskState = Any  # type: ignore

    def solver(fn):  # type: ignore
        return fn


def run_codex(
    prompt: str,
    sample_id: str = "sample",
    attachments: list[pathlib.Path] | None = None,
    workdir: pathlib.Path | None = None,
    trace_path: pathlib.Path | None = None,
) -> dict:
    model = os.environ.get("GAIA_CODEX_MODEL", "gpt-5.5")
    # Reasoning effort: codex's own default is "xhigh" (from ~/.codex/config.toml). For an
    # apples-to-apples comparison with Ouroboros we pin "high" by default; `-c key=value`
    # overrides the config value. Set GAIA_CODEX_EFFORT=xhigh to reproduce the codex default.
    effort = os.environ.get("GAIA_CODEX_EFFORT", "high")  # low|medium|high|xhigh
    timeout_sec = float(os.environ.get("GAIA_SAMPLE_TIMEOUT_SEC", "3600") or "3600")
    work = pathlib.Path(workdir) if workdir else pathlib.Path(tempfile.mkdtemp())
    work.mkdir(parents=True, exist_ok=True)

    full_prompt = prompt
    if attachments:
        names = ", ".join(p.name for p in attachments)
        full_prompt += f"\n\nProvided file(s) are in your current working directory: {names}"
    if "FINAL ANSWER:" not in full_prompt:
        full_prompt += GAIA_FORMAT_INSTRUCTION
    # Anti-lookup rule (SSOT, identical across harnesses; see METHODOLOGY.md).
    if GAIA_ANTI_LEAK_INSTRUCTION not in full_prompt:
        full_prompt += GAIA_ANTI_LEAK_INSTRUCTION
    # Epistemic-grounding disclosure rule (SSOT, adapter-only; see METHODOLOGY.md).
    if GAIA_EPISTEMIC_INSTRUCTION not in full_prompt:
        full_prompt += GAIA_EPISTEMIC_INSTRUCTION

    last_msg = work / ".codex_last_message.txt"
    # --json streams JSONL events (tool/web-search activity) to stdout: without it
    # `codex exec` is a black box and the leakage audit scores the row clean by
    # construction. The final answer still comes from `-o last_message.txt`.
    cmd = ["codex", "exec", full_prompt, "--json",
           "--skip-git-repo-check", "--dangerously-bypass-approvals-and-sandbox",
           "-C", str(work), "-o", str(last_msg)]
    # Transport/auth fix (codex-cli >= 0.142): the default `openai` provider uses a
    # WebSocket transport to /v1/responses that does NOT carry OPENAI_API_KEY for
    # API-key (non-ChatGPT-login) auth, so a service-account key 401s ("Missing
    # bearer"). Define a custom HTTP provider hitting the SAME OpenAI endpoint/model
    # over the `responses` HTTP wire API, which authenticates from OPENAI_API_KEY.
    # This is transport-only: identical endpoint (api.openai.com), model, and direct
    # OpenAI routing — it does not align/relocate the endpoint. Disable via
    # GAIA_CODEX_HTTP_PROVIDER=0 if a future codex build fixes WS API-key auth.
    env = dict(os.environ)
    use_http = env.get("GAIA_CODEX_HTTP_PROVIDER", "1") != "0" and not env.get("CODEX_API_KEY", "").strip()
    if use_http and (refusal := prepare_api_key(env, "openai", fixed_endpoint=True)):
        return refusal
    if use_http and env.get("OPENAI_API_KEY", "").strip():
        cmd[3:3] = [
            "-c", 'model_providers.openai_http.name="OpenAI HTTP"',
            "-c", f'model_providers.openai_http.base_url="{OPENAI_HTTP_BASE}"',
            "-c", 'model_providers.openai_http.env_key="OPENAI_API_KEY"',
            "-c", 'model_providers.openai_http.wire_api="responses"',
            "-c", 'model_provider="openai_http"',
        ]
    if effort:
        cmd[2:2] = ["-c", f"model_reasoning_effort={effort}"]  # override config.toml default
    if model:
        cmd[2:2] = ["--model", model]  # insert before the prompt is fine; codex parses flags anywhere

    # Without DEVNULL codex exec waits on stdin.
    proc = invoke_harness(cmd, timeout=timeout_sec, cwd=str(work), env=env, stdin=subprocess.DEVNULL)
    if isinstance(proc, dict):
        return proc

    # pure JSONL event dump for audit_leakage
    trace_sha256 = write_trace(trace_path, proc.stdout) if trace_path is not None and proc.stdout else ""
    result_text = ""
    try:
        if last_msg.exists():
            result_text = last_msg.read_text(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if not result_text:
        result_text = proc.stdout or ""
    return {
        "final_answer": _extract_final_answer(result_text),
        "returncode": proc.returncode,
        "raw": result_text[:4000],
        "trace_sha256": trace_sha256,
        "effort": effort,
        "stderr_tail": (proc.stderr or "")[-2000:],
    }


@solver
def codex_solver():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        sample_id = str(getattr(state, "sample_id", "") or getattr(state, "id", "") or "sample")
        # A folder per attempt: a re-run or another epoch must not read this one's files or trace.
        sample_dir = new_attempt_dir(sample_id, root_env="GAIA_HARNESS_RUN_ROOT", benchmark="gaia_harness")
        workdir = sample_dir / "workdir"
        prompt = _state_prompt(state)
        attachments = _attachment_paths_from_state(state, sample_dir, prompt)
        for a in attachments:
            try:
                workdir.mkdir(parents=True, exist_ok=True)
                dest = workdir / a.name
                _n = 1
                while dest.exists() and dest.resolve() != a.resolve():  # collision-safe: never clobber a sibling
                    dest = workdir / f"{a.stem}-{_n}{a.suffix}"
                    _n += 1
                if a.resolve() != dest.resolve():
                    dest.write_bytes(a.read_bytes())
            except Exception:
                pass
        trace = sample_dir / "codex_trace.jsonl"
        result = run_codex(prompt, sample_id=sample_id, attachments=attachments, workdir=workdir,
                           trace_path=trace)
        if getattr(state, "metadata", None) is None:
            state.metadata = {}
        state.metadata.update(trace_metadata(trace, result))  # what audit_leakage.py reads for this answer
        state.metadata["codex_raw"] = result.get("raw", "")
        state.metadata["codex_stderr"] = result.get("stderr_tail", "")
        state.metadata["codex_effort"] = result.get("effort", "")
        if getattr(state, "output", None) is None:
            state.output = SimpleNamespace(completion="")
        state.output.completion = result["final_answer"]
        return state

    return solve


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "What is 7 times 8?"
    print(json.dumps(run_codex(q, sample_id="selftest"), indent=2)[:1500])
