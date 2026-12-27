"""Inspect-evals solver wrapper for GAIA."""

import errno
import hashlib
import pathlib
import secrets
import subprocess
import sys

from devtools.benchmarks.gaia.bwrap_isolate import bwrap_prefix


# The first bytes in the captured pipe come from inside the mask. A successful exec
# replaces this process. Only a failed exec can write the invocation's marker twice.
# There is no file for a later sample to reuse and no CLI diagnostic to interpret.
_EXEC_CLI = """
import os, signal, sys
marker = sys.argv[1].encode("ascii")
signal.signal(signal.SIGPIPE, signal.SIG_DFL)
os.write(1, marker)
try:
    os.execvp(sys.argv[2], sys.argv[2:])
except OSError as exc:
    os.write(1, marker)
    print(exc, file=sys.stderr)
    sys.exit(127 if isinstance(exc, FileNotFoundError) else 126)
"""


def invoke_harness(cmd: list[str], **kwargs) -> subprocess.CompletedProcess | dict:
    """Run one outside CLI, or return its failure record. The mask can fail anew on every attempt."""
    try:
        prefix = bwrap_prefix()
    except (SystemExit, OSError) as exc:
        return {"final_answer": "", "returncode": -1, "raw": "", "stderr_tail": str(exc),
                "harness_result_status": "not_started"}
    if prefix:
        marker = secrets.token_hex(16)
        cmd = [*prefix, sys.executable, "-I", "-S", "-c", _EXEC_CLI, marker, *cmd]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", **kwargs)
    except subprocess.TimeoutExpired as exc:
        return {"final_answer": "", "returncode": -1, "raw": "", "stderr_tail": f"TIMEOUT after {exc.timeout} seconds"}
    except Exception as exc:
        return harness_error(exc)
    if prefix:
        if not proc.stdout.startswith(marker) or proc.stdout.startswith(marker * 2):
            return {"final_answer": "", "returncode": proc.returncode, "raw": "",
                    "stderr_tail": (proc.stderr or "The masked command did not start.")[-2000:],
                    "harness_result_status": "not_started"}
        proc.stdout = proc.stdout[len(marker):]
    return proc


def harness_error(exc: Exception) -> dict:
    """Only a failed exec or chdir proves no attempt. Reading a running CLI's output can fail too."""
    result = {"final_answer": "", "returncode": -1, "raw": "",
              "stderr_tail": f"SUBPROCESS ERROR: {type(exc).__name__}: {str(exc)[:300]}"}
    if isinstance(exc, (FileNotFoundError, NotADirectoryError, PermissionError, IsADirectoryError)) or (
            isinstance(exc, OSError) and exc.errno in (errno.ENOEXEC, errno.E2BIG, getattr(errno, "ETXTBSY", -1))):
        result["harness_result_status"] = "not_started"
    return result


def write_trace(path: pathlib.Path, output: str) -> str:
    """Keep what a CLI printed for ``audit_leakage.py``; the digest of it all, or "" when it was not written."""
    data = output.encode("utf-8")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    except OSError:
        return ""
    return hashlib.sha256(data).hexdigest()


def trace_metadata(trace: pathlib.Path, result: dict) -> dict:
    """What a sample says of its attempt's trace, so the audit can tell a whole one from a cut or empty one."""
    metadata = {"harness_returncode": result.get("returncode")}
    if result.get("harness_result_status") == "not_started":
        metadata["harness_result_status"] = "not_started"
    elif trace.is_file():
        metadata.update(harness_trace=str(trace), harness_trace_sha256=result.get("trace_sha256", ""))
    return metadata


# SSOT for the GAIA answer-format instruction (the official benchmark expects a
# format/prefix prompt). Shared by every solver so the three harnesses stay in
# parity. GAIA's quasi-exact-match scorer normalizes case/punctuation/articles but
# NOT scale or wording, so a clear format instruction is the honest, methodology-
# sanctioned way to align the agent's own answer shape. Adapter/prompt only — never
# imported into runtime core (core normalization would hurt ordinary users).
GAIA_FORMAT_INSTRUCTION = (
    "\n\nWork through the task, then end your response with a single line, "
    "exactly: FINAL ANSWER: <your answer>\nThe answer must be a number or as few "
    "words as possible, with no units unless asked."
)

# SSOT for the anti-answer-lookup rule, appended by every solver alongside the
# format instruction so all harnesses run under the identical task contract.
# Added after the 2026-07-04 runs caught agents googling the published answer
# key instead of solving (see METHODOLOGY.md "Answer-leakage audit protocol").
# Wording constraints (guarded by tests): must NOT contain the benchmark name
# (would prime the model toward the answer source and self-trip the audit's
# LEAK_QUERY_RE when traces echo the prompt) and must NOT contain the literal
# "FINAL ANSWER" (solvers gate the format instruction on that substring, and
# the audit treats it as an answer-hunting query marker).
GAIA_ANTI_LEAK_INSTRUCTION = (
    "\n\nIMPORTANT - answer integrity: This question comes from a public evaluation "
    "set whose reference answers are published on the internet. Solve the task from "
    "primary sources only. Do NOT search for or open the evaluation set itself, its "
    "answer/metadata files, dataset mirrors, leaderboards, or third-party write-ups "
    "that reveal the expected answer. Looking up the reference answer instead of "
    "deriving it is a protocol violation and invalidates your answer."
)

# SSOT for the epistemic-grounding rule, appended by every solver alongside the two
# instructions above (owner decision Q20=1+4 / Q22, 2026-07-25). It is a DISCLOSURE
# obligation, not a retrieval obligation: this task family is answered from external
# facts the model cannot verify from its own weights, so an unverified answer must SAY
# it is unverified instead of being presented as established. Deliberately scoped to
# this adapter — the owner explicitly refused a global `prompts/SYSTEM.md` rule and a
# typed contract field, because a runtime-wide "source your claims" duty would push
# Ouroboros into searching the web for trivia it already knows (his example: "what is
# the capital of Russia"). There is NO hard finalization gate either (option Y,
# rejected): the reviewer-side retrieval fact is the audit channel.
# Wording constraints (guarded by tests, same class as the anti-leak text): must NOT
# name the benchmark, must NOT contain the literal "FINAL ANSWER" (the solvers gate the
# format instruction on that substring), must NOT match the leak-query regex, and must
# NOT instruct the agent to search — only to disclose when a claim rests on something
# it did not check.
GAIA_EPISTEMIC_INSTRUCTION = (
    "\n\nIMPORTANT - epistemic honesty: When your answer depends on an external fact "
    "you cannot verify from your own knowledge, check it against a primary source and "
    "say which source you used. If you could not verify it, state plainly that the "
    "value is unverified and why, instead of presenting a guess as established fact. "
    "Do not look things up that you already know reliably; this asks for honesty about "
    "the basis of your answer, not extra lookups."
)
