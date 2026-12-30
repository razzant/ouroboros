"""A running plain-text transcript of the work one Ouroboros server does.

It reads the server's own call records (``observability/calls``) and writes what a reader needs to follow the work:
public reasoning, words, tool calls and results, the same for every helper task, and recorded calls and notes of
the harness itself, marked as such. All text below a heading is indented, so the output of a command cannot pass
for a heading. The records are redacted before they are stored; credentials found in this process's environment are
masked once more.

It runs beside the server from the server's own source and only reads its data::

    python transcript.py --data-root DATA --output FILE --state FILE [--until STOP_FILE]

With ``--until`` it keeps following until that file exists and then makes a last pass. Without it, it makes one pass:
whatever an earlier run with the same ``--state`` has not written yet. An earlier run may have been killed at any moment:
the state names the length it vouches for, and what lies beyond is written again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shlex
import sys
import time
from typing import Any, Iterable, Iterator

from ouroboros.anthropic_native_custody import public_custody_projection
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.observability import read_call_payload
from ouroboros.platform_layer import file_lock_exclusive
from ouroboros.redaction import redact_call_projection

BLOCK_LIMIT = 100_000  # characters of one block; a cut is announced where it is made
PASS_SECONDS = 5.0
READ_ATTEMPTS = 6  # a record can be busy for a moment while the server writes beside it

# Copies and halves of what other records show whole.
_SKIPPED_TYPES = frozenset({"physical_llm_candidate", "physical_stream", "physical_response", "tool_dispatch", "working_parts",
                            "openrouter_generation_price", "context_reclaim_checkpoint"})
_SKIPPED_ENDINGS = ("_request", "_prompt")
_ROUND_FACTS = "[CONTEXT_FACTS]"  # the harness's counters, repeated in every request
_SECRET_NAME = re.compile(r"(API_?KEY|TOKEN|SECRET|PASSWORD|CREDENTIALS?)", re.I)


def indented(text: str, by: int) -> str:
    pad = " " * by
    return "\n".join((pad + line).rstrip() for line in (text or "").splitlines())


def cut(text: str) -> str:
    if len(text) <= BLOCK_LIMIT:
        return text
    head = BLOCK_LIMIT * 3 // 4
    return (f"{text[:head]}\n[... {len(text) - BLOCK_LIMIT} characters are left out of this transcript here ...]\n"
            f"{text[head - BLOCK_LIMIT:]}")


def words(content: Any) -> str:
    """The readable text of a message's content, which is a string or a list of parts."""
    if isinstance(content, str):
        return content
    parts = content if isinstance(content, list) else []
    return "\n".join(str(part.get("text") or "") if part.get("type") in (None, "text") else f"[{part.get('type')}]"
                     for part in parts if isinstance(part, dict) and part.get("type") != "thinking")


def reasoning(message: dict) -> str:
    for key in ("reasoning_content", "reasoning"):
        if isinstance(message.get(key), str) and message[key].strip():
            return message[key]
    content, details = message.get("content"), message.get("reasoning_details")
    found = [str(part.get("thinking") or "") for part in content if isinstance(part, dict)] if isinstance(content, list) else []
    details = [row for row in details if isinstance(row, dict)] if isinstance(details, list) else []
    found += [str(row.get("text") or row.get("summary") or "") for row in details]
    if text := "\n".join(part for part in found if part.strip()):
        return text
    return "(the provider returned this reasoning only in encrypted form)" if details else ""


def arguments(raw: Any) -> str:
    """A call's arguments, complete; a shell command as it would be typed, long strings with their own lines."""
    try:
        values = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return str(raw)
    if not isinstance(values, dict):
        return json.dumps(values, ensure_ascii=False)
    lines = []
    for name, value in values.items():
        if name == "cmd" and isinstance(value, list) and all(isinstance(part, str) for part in value):
            shell = len(value) == 3 and value[0].endswith("sh") and value[1].startswith("-") and value[1].endswith("c")
            lines.append(f"$ {value[2] if shell else shlex.join(value)}")
        elif isinstance(value, str):
            lines.append(f"{name}:\n{indented(value, 2)}" if "\n" in value else f"{name}: {value}")
        else:
            lines.append(f"{name}: {json.dumps(value, ensure_ascii=False)}")
    return "\n".join(lines)


def masks(environ: Any) -> dict[str, str]:
    """Mask long credentials even when entirely alphabetic. Short constants such as 'inspectai' are ordinary words."""
    return {value: name for name, value in environ.items() if _SECRET_NAME.search(name) and len(value) >= 16}


class Transcript:
    """Writes each call record once, in the order the server made them."""

    def __init__(self, data_root: pathlib.Path, output: pathlib.Path, state: pathlib.Path, *, environ: Any = os.environ) -> None:
        self.data_root, self.output, self.state_path = data_root.resolve(), output, state
        self.hidden = masks(environ)
        self.failed: dict[str, int] = {}
        try:
            saved = json.loads(state.read_text(encoding="utf-8"))
            if output.stat().st_size < saved["size"]:
                saved = {}  # someone cut the file: all of it is written again
        except (OSError, ValueError, KeyError):
            saved = {}
        with output.open("ab") as out:
            out.truncate(saved.get("size", 0))
        self.written: set[str] = set(saved.get("written") or ())
        self.turns: dict[str, int] = dict(saved.get("turns") or {})
        self.notes: set[str] = set(saved.get("notes") or ())
        self.main_task: str = str(saved.get("main_task") or "")

    # What there is to read

    def _roots(self) -> Iterator[pathlib.Path]:
        """The server's data and the folder each task keeps its own records in."""
        yield self.data_root
        yield from sorted(self.data_root.glob("state/headless_tasks/*/data"))

    def _new(self) -> list[tuple[str, pathlib.Path, dict, str]]:
        found: dict[str, tuple[str, pathlib.Path, dict, str]] = {}
        for root in self._roots():
            for path in root.glob("observability/calls/*/*.json"):
                key = f"{path.parent.name}/{path.name}"
                if key in self.written or key in found:
                    continue
                try:
                    manifest = json.loads(path.read_text(encoding="utf-8"))
                    kind, created = str(manifest["call_type"]), str(manifest["created_at"])
                except (OSError, ValueError, KeyError, TypeError):
                    continue  # replaced or removed under us; the next pass looks again
                if kind in _SKIPPED_TYPES or (kind != "llm_request" and manifest["call_id"].endswith(_SKIPPED_ENDINGS)):
                    self.written.add(key)
                else:
                    found[key] = (created, root, manifest, key)
        return sorted(found.values(), key=lambda row: row[0])

    def _payload(self, root: pathlib.Path, manifest: dict) -> dict:
        payload = read_call_payload(root, task_id=manifest["task_id"], call_id=manifest["call_id"])[1]
        return payload if isinstance(payload, dict) else {"result": payload}

    # What is written

    def _who(self, task: str) -> str:
        return "" if task == self.main_task else f"helper {task[:8]}, "

    def _for(self, task: str) -> str:
        return f"helper {task[:8]}" if self._who(task) else "the agent"

    def _heading(self, title: str, manifest: dict, *facts: str) -> str:
        moment = str(manifest["created_at"])[:19].replace("T", " ")
        return " | ".join([title, *(fact for fact in facts if fact), f"{moment} UTC"])

    def _request(self, manifest: dict, payload: dict) -> Iterable[str]:
        """The instruction and what the harness told the model since its last turn; tool results have their own block."""
        messages = [row for row in payload.get("messages") or () if isinstance(row, dict)]
        last = max((index for index, row in enumerate(messages) if row.get("role") == "assistant"), default=-1)
        task = manifest["task_id"]
        for row in messages[last + 1:]:
            text = words(row.get("content")).strip()
            mark = f"{task}:{hashlib.sha256(text.encode('utf-8', errors='replace')).hexdigest()[:16]}"
            if row.get("role") != "user" or not text or text.startswith(_ROUND_FACTS) or mark in self.notes:
                continue
            first = not any(note.startswith(f"{task}:") for note in self.notes)
            self.notes.add(mark)
            title = f"Task as given to {self._for(task)}" if first else f"Harness note to {self._for(task)}"
            yield f"{self._heading(title, manifest)}\n{indented(cut(text), 2)}\n"

    def _turn(self, manifest: dict, message: dict) -> Iterable[str]:
        task = manifest["task_id"]
        self.turns[task] = self.turns.get(task, 0) + 1
        yield self._heading(f"Assistant: {self._who(task)}turn {self.turns[task]}", manifest)
        yield from self._assistant(message)

    @staticmethod
    def _assistant(message: dict) -> Iterable[str]:
        if thought := reasoning(message):
            yield f"  [thinking]\n{indented(cut(thought), 4)}"
        if said := words(message.get("content")).strip():
            yield indented(cut(said), 2)
        for call in message.get("tool_calls") or ():
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            yield indented(f"Tool call: {function.get('name')} ({call.get('id')})", 2)
            yield indented(cut(arguments(function.get("arguments"))), 4)

    def _result(self, manifest: dict, payload: dict) -> Iterable[str]:
        facts = payload.get("result_meta") if isinstance(payload.get("result_meta"), dict) else {}
        took = facts.get("duration_ms")
        yield self._heading(f"Tool result: {self._who(manifest['task_id'])}{manifest.get('tool')} ({manifest.get('tool_call_id')})",
                            manifest, str(manifest.get("status") or ""), f"{took / 1000:.1f} s" if isinstance(took, (int, float)) else "")
        yield indented(cut(str(payload.get("result") or "")), 4)

    def _review_source(self, root: pathlib.Path, task: str, ref: dict) -> dict:
        """Only actor-readable references in this task's data store, verified by the product."""
        for place in dict.fromkeys((root, self.data_root)):
            try:
                return json.loads(read_actor_source_bytes(place, task, ref, anchor=self.data_root))
            except FileNotFoundError:
                continue
        raise FileNotFoundError("missing review source")

    def _review_rounds(self, root: pathlib.Path, manifest: dict, usage: dict, label: str) -> Iterable[str]:
        """The response contains the collected verdict. Each recorded inspection round has a separate source."""
        task = manifest["task_id"]
        try:
            history = self._review_source(root, task, usage["native_history_source"])
            refs = history["round_sources"]
            if not isinstance(refs, list):
                refs = []
        except (OSError, ValueError, KeyError, TypeError):
            refs = []
        for index, ref in enumerate(refs, 1):
            yield self._heading(f"Harness: {label}, review round {index}", manifest)
            try:
                record = self._review_source(root, task, ref)
                messages = redact_call_projection(public_custody_projection(record["messages"])).value
            except (OSError, ValueError, KeyError, TypeError) as exc:
                yield f"  [round unavailable: {type(exc).__name__}]"
                continue
            for row in messages:
                if row.get("role") == "assistant":
                    yield from self._assistant(row)
                elif row.get("role") == "tool":
                    yield indented(f"Tool result ({row.get('tool_call_id')})", 2)
                    yield indented(cut(words(row.get("content"))), 4)
        if usage.get("native_source_gap") or len(refs) != usage.get("native_rounds", len(refs)):
            yield f"  [review history incomplete: {len(refs)} round sources available]"

    def _harness(self, root: pathlib.Path, manifest: dict, payload: dict) -> Iterable[str]:
        """Recorded model work of the harness. A native review can cover many calls and a verdict extraction."""
        kind = re.sub(r"_(response|error)$", "", str(manifest["call_type"]))
        label = f"{kind} on {manifest.get('model') or 'the same model'}"
        message = payload.get("message") if isinstance(payload.get("message"), dict) else {}
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        if usage.get("native_rounds") or usage.get("delivery") == "native_tool_rounds":
            yield from self._review_rounds(root, manifest, usage, label)
            label += ", collected verdict"
        yield self._heading(f"Harness: {label}", manifest, "failed" if payload.get("error") else "")
        answer = words(message.get("content")).strip() or str(payload.get("error") or "")
        if (native := words(message.get("native_transcript")).strip()) and native != answer:
            yield indented(cut(native), 2)
        if usage.get("verdict_method") == "light_model_extraction":
            model = (usage.get("extraction") or {}).get("model") or "the light model"
            yield self._heading(f"Harness: verdict extraction on {model}", manifest)
        yield indented(cut(answer or json.dumps(public_custody_projection(payload), ensure_ascii=False, default=str)[:2000]), 2)

    def _block(self, root: pathlib.Path, manifest: dict, payload: dict) -> str:
        kind, opening = manifest["call_type"], ""
        if kind == "llm_request" and not self.main_task:
            self.main_task = manifest["task_id"]
            tools = [str((row.get("function") or row).get("name")) for row in payload.get("tools") or () if isinstance(row, dict)]
            opening = (f"Session start: Ouroboros, task {self.main_task}\n  Model: {payload.get('model')}\n"
                       f"  Tools: {', '.join(tools)}\n"
                       "  Assistant and Tool result are the agent's own turns and what its tools returned. A helper is a task the "
                       "agent started; it runs on the same harness.\n"
                       "  Harness marks recorded calls and notes of Ouroboros itself. Review rounds share the report time.\n"
                       "  Only public reasoning is available. Private provider data, including direct Anthropic thinking "
                       "blocks, is omitted.\n\n")
        if kind == "llm_request":
            lines = list(self._request(manifest, payload))
        elif kind == "llm_response":
            lines = list(self._turn(manifest, payload.get("message") or {}))
        elif kind in ("tool_call", "tool_timeout"):
            lines = list(self._result(manifest, payload))
        else:
            lines = list(self._harness(root, manifest, payload))
        text = "\n".join(line for line in lines if line).rstrip()
        for value, name in self.hidden.items():
            text = text.replace(value, f"[{name} is hidden]")
        return opening + (f"{text}\n\n" if text else "")

    def write_new(self) -> int:
        """One pass: append what is new and remember it. Returns how many records it wrote."""
        count = 0
        with self.output.open("a", encoding="utf-8", errors="replace") as out:
            for _created, root, manifest, key in self._new():
                try:
                    block = self._block(root, manifest, self._payload(root, manifest))
                except Exception as exc:  # noqa: BLE001 - one unreadable record may not end the transcript
                    self.failed[key] = self.failed.get(key, 0) + 1
                    if self.failed[key] < READ_ATTEMPTS:
                        if not self.main_task and manifest["call_type"] == "llm_request":
                            break  # establish the primary task before assigning subsequent turns to helpers
                        continue
                    block = f"{self._heading(f'Record {key} cannot be read ({type(exc).__name__})', manifest)}\n\n"
                out.write(block)
                self.written.add(key)
                count += 1
        temporary = self.state_path.with_suffix(".new")
        temporary.write_text(json.dumps({
            "size": self.output.stat().st_size, "written": sorted(self.written), "turns": self.turns,
            "notes": sorted(self.notes), "main_task": self.main_task}), encoding="utf-8")
        temporary.replace(self.state_path)
        return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--state", required=True, type=pathlib.Path)
    parser.add_argument("--until", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)
    with args.state.with_suffix(".lock").open("a") as lock:
        file_lock_exclusive(lock.fileno())  # one writer at a time; a killed one lets go by itself
        transcript = Transcript(args.data_root, args.output, args.state)
        while args.until is not None and not args.until.exists():
            try:
                transcript.write_new()
            except OSError as exc:  # a full disk or a vanished folder now need not be one at the next pass
                print(f"pass failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            time.sleep(PASS_SECONDS)
        # What is still busy now is given its last chance here.
        for _ in range(READ_ATTEMPTS):
            transcript.write_new()
            if not transcript.failed.keys() - transcript.written:
                break
            time.sleep(0.5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
