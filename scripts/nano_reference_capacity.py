#!/usr/bin/env python3
"""Nano capacity lane: count the ordinary Nano start with pinned HF tokenizers, without generation.

The owner chose (15–16.11, 28.11) that the minimum Nano view fits the main model's window by construction:
synthetic gibberish memory, two tokenizers, a failing check when SYSTEM or BIBLE outgrow their allowance, memory
up to M(W) = W - R - K(W) - F - X with work K(W) = max(15000, ceil(3W/16)) and the reply floor R = 8192. F is the
first round's frame as measured: a fresh install's may not grow past its reference (FRAME_REFERENCE), by part.

This instrument builds a queued Web Main start with the real context capture and the shipped start planner (its own
estimates and density; nothing here chooses forms) and runs the product's own first Main round on it: the local lane
counts the candidate exactly before dispatch, and a refusal there runs the round's refusal passes. A stub server
answers with its count and generates nothing; the sent candidate is the start, counted with each pinned public
tokenizer and chat template. Exact spans of it are ablated to price the frame F (no memory, no work), the memory S
and the work, once each seeded producer is found whole in it (the knowledge index as its outline). Every profile is
a fresh install's: default-on built-ins installed and turned on, their extensions loaded in this process so the
tools they register stand in the start. A second start on the same installation sends at one exact count, with no
cold recount, a request read as the first's. Profiles: fresh memory; mature gibberish (Cyrillic, Latin, JSON) just
under M_test = min(20 000, M(W) of its measured frame) (less beside a frame over 36 808: said, not failed), where
the knowledge index must yield to its outline; the same memory in an active mark beside the room's chronicle; that mark
BAND_MARGIN over its frame's M(W), inside the round's own lines that the start's exact count of its minimum view leaves
out, whose send must move the work to its exact source (r12); and memory over the measured at-limit profile's own
M(W) — never a probe's: its smaller profile holds a fuller Body Map, a smaller M(W) than the yielded frame the
control seeds — a negative control refused for its size, by its numbers, or sent with its work moved to a source
the lane reads back and its memory whole. A plan's counts are reported apart: a cold route's calibration
(cold_count) and its refused minimum view's (rescue_count).
It neither connects to a model nor qualifies any serving tokenizer or window; the report holds numbers and hashes,
never prompt text. The pinned public anti-slop text is installed as an enabled, reviewed Hub skill of the synthetic
profile, so the product draws its card and body: never run.

Pinned inputs: MODELS (tokenizer and chat template of each model at a revision, by size and SHA-256) and the Hub
anti-slop file (SKILL_PIN); --fetch retrieves a missing or mismatched one, retrying once. CI installs the wheels of
scripts/nano_reference_requirements.txt, hash-pinned for Linux x86_64 and Python 3.10 only. Locally, on any system,
the same versions unhashed: `pip install --no-deps --target W tokenizers==0.23.3 jinja2==3.1.6 markupsafe==3.0.3`,
then `PYTHONPATH=W python scripts/nano_reference_capacity.py --cache DIR --fetch` (REFERENCE_DEPS checks them).
Exit 0: every check holds; 1: a check failed (what Nano would lose is named); 2: the instrument could not run
(a start refused for anything but its size, by its numbers, measured nothing).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import ntpath
import os
import re
import socket
import sys
import tempfile
from contextlib import nullcontext
from functools import partial
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
HUB_REVISION = "4bb28167e5537988e42456fdafc67f46b7c4f6b4"  # OuroborosHub #314
ANTI_SLOP = "anti-slop.SKILL.md"
ANTI_SLOP_BODY_SHA256 = "0c6baf3eccf43554b992c034340a2e2af937c6732a614293661f5c1bb99a8a4e"
SKILL_PIN = (7_563, "bbad0fc036bd8235e43f4527713e9a06d5c978392b6ed022444a133964396750")
# Public, ungated repositories at fixed revisions (the same sources as draft #4432).
MODELS = {
    "qwen35": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "", {
        "tokenizer.json": (12_807_982, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
        "chat_template.jinja": (7_756, "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715")}),
    "gemma4": ("unsloth/gemma-4-12b-it", "55cdba0740a9765956f49501f689a66b098feda3", "<bos>", {
        "tokenizer.json": (32_169_626, "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"),
        "chat_template.jinja": (18_924, "845f1ee48e39fc942fe190da9df6a1c5db229e17a96ea08966ad1c9274e73d1b")}),
}
REFERENCE_DEPS = {"tokenizers": "0.23.3", "jinja2": "3.1.6", "markupsafe": "3.0.3"}
WINDOW = 80_000
REPLY_FLOOR = 8_192  # context_budget.NANO_MIN_HEADROOM_TOKENS; asserted at run time
MEMORY_CHOICE = 20_000  # owner 16.11: "Память до 20 тысяч, работе не меньше 15"
# SYSTEM, BIBLE and the Body Map (#4430: in place of the two book maps) of the Nano frame, by prefix ablation.
# Fixed references, not recalibrated per change: growth beyond 5 % costs Nano its guarantee. Qwen's is #4432's
# (limit 18 871, council 28.11); Gemma's is the same text in Gemma tokens, scaled by what both counted for the
# same governance bytes at this lane's first base b0641b5b (18 524 / 18 146).
GOVERNANCE_BASELINE = {"qwen35": 17_972, "gemma4": 18_346}
GOVERNANCE_LIMIT = {model: (base * 105 + 99) // 100 for model, base in GOVERNANCE_BASELINE.items()}
GOVERNANCE_PARTS = ("system", "bible", "body_map")
MEMORY_PARTS = ("identity", "scratchpad", "shared_understanding", "marks", "owner_rules", "knowledge_index")
PROBE_FACTS = ("refused", "refusal", "F", "memory", "memory_outline", "index_form", "W")
# How close under the promised M the mature profiles land, and how far over this frame's M(W) the negative control starts.
MATURE_BAND = 600
OVERFLOW_MARGIN = 1_500
# r12: memory this far over the marked frame's M(W) sits inside the round's own lines (facts, notices, the clock line:
# about 650-750 tokens), which the start's exact count of its minimum view leaves out (both tokenizers, 30.11).
BAND_MARGIN = 300
WORK_MARGIN = 32
WHEN = dt.datetime(2026, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
PORT, PID = 8767, 31
# The context gate's host (Linux CI). The product reads each skill's manifest ``os`` against its host
# (``skill_manifest.host_platform``); every start here reads this one, so any host counts the gate's profile, its
# default-on built-ins included (a Windows host's own hold windows_computer_use: #4528's post-merge Windows leg).
REFERENCE_PLATFORM = "linux"


def work_floor(window: int) -> int:
    """K(W): the work a root keeps whole, three quarters of its two eighths and never under 15 000 (council 28.11)."""
    return max(15_000, -(-3 * window // 16))


def memory_limit(window: int, frame: int, extra: int = 0) -> int:
    """M(W) = W - R - K(W) - F - X."""
    return window - REPLY_FLOOR - work_floor(window) - frame - extra


FRAME_LIMIT = WINDOW - REPLY_FLOOR - work_floor(WINDOW) - MEMORY_CHOICE  # 36 808: the frame that leaves 20 000
PROMISED_M = memory_limit(WINDOW, FRAME_LIMIT)  # 20 000: the memory promised beside a frame at its allowance
# A fresh install's first-round frame F by part, without this machine's strings (``machine_free``); 08.12.2026,
# ouroboros 58205fba with the Council skill, three runs (spread 0); since 04.12.2026 (35 630 / 36 467, bec455ec):
# #5041's owner-approved verification sentences and drift +100 / +111 (#5050), #5124's shorter skill cards -142 / -167,
# the Council card +103 / +102. It may grow by FRAME_TOLERANCE (their spread rounded up to 50, at most 150); a change
# growing it more takes the tokens from M(W) and re-measures these numbers, date and commit, in its PR.
FRAME_PARTS = ("governance", "round_facts", "notices", "extension_tools", "rest")
FRAME_REFERENCE = {
    "qwen35": {"F": 35_691, "governance": 17_930, "round_facts": 519, "notices": 54, "extension_tools": 331,
               "rest": 16_857},
    "gemma4": {"F": 36_513, "governance": 18_272, "round_facts": 549, "notices": 60, "extension_tools": 460,
               "rest": 17_172},
}
FRAME_TOLERANCE = 50


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_pin(path, pin, url, fetch, *, attempts=2):
    """The pinned bytes of ``path``; with ``fetch``, a missing or mismatched file is downloaded, retrying once."""
    size, digest = pin
    with (path.open("rb") if path.exists() else nullcontext()) as cached:  # at most one byte past the pin is read
        data = cached.read(size + 1) if cached else None
    if fetch and (data is None or len(data) != size or sha(data) != digest):
        for attempt in range(attempts):
            try:
                with urlopen(url, timeout=45) as source:
                    data = source.read(size + 1)
                break
            except OSError as exc:  # URLError and timeouts included
                if attempt + 1 == attempts:
                    raise OSError(f"could not download {path.name} after {attempts} attempts ({exc}); rerun later "
                                  f"or supply its pinned bytes with --cache") from exc
        if len(data) == size and sha(data) == digest:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    if data is None or len(data) != size or sha(data) != digest:
        raise ValueError(f"reference input {path.name}: expected {size} bytes, sha256 {digest}")
    return data


def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    """Hugging Face's chat-template ``tojson`` (transformers v5.5.0 utils/chat_template_utils.py L442-452). Jinja's own
    filter HTML-escapes the tool JSON: 50 467 Qwen tokens for a 12-schema request against the reference's 49 833."""
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def reference_counter(assets, bos):
    """``count(messages, tools)``: the pinned template's prompt with the pinned tokenizer, no special tokens added,
    rendered with the request's own chat-template ``arguments`` (``local_model_server.template_arguments``) as its
    server renders it; r16 (Astra r15): a fixed ``enable_thinking=False`` counted Qwen's medium-effort request 2 tokens
    over its server's count, and at the window's edge refused what the product admits."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    for package, required in REFERENCE_DEPS.items():
        if (installed := version(package)) != required:
            raise ValueError(f"expected {package}=={required}; found {installed}")

    def raise_exception(text):
        raise ValueError(text)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    template = env.from_string(assets["chat_template.jinja"].decode())
    tokenizer = Tokenizer.from_str(assets["tokenizer.json"].decode())
    tokenizer.no_truncation()
    tokenizer.no_padding()

    def tokens(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    def count(messages, tools, text=False, arguments=None):  # text: the prompt itself, as rendered (--dump)
        prompt = template.render(messages=messages, tools=tools or None, add_generation_prompt=True,
                                 bos_token=bos, eos_token="", **(arguments or {}))
        return prompt if text else tokens(prompt)

    return count, tokens


def reference_instruction(raw):
    """The pinned public anti-slop file, checked as the always-on instruction it is: its bytes, installed as is."""
    from ouroboros.contracts.skill_manifest import parse_skill_manifest_text

    manifest = parse_skill_manifest_text(raw.decode())
    if not (manifest.name == "anti-slop" and manifest.is_instruction()
            and manifest.always_in_context and manifest.version == "0.2.1" and manifest.body):
        raise ValueError("the pinned anti-slop file is not the expected always-on instruction")
    if sha(manifest.body.encode()) != ANTI_SLOP_BODY_SHA256:
        raise ValueError("the parsed anti-slop body differs from the pinned public instruction")
    return raw


def unload_extensions():
    """Unload every extension bundle this process holds (an earlier profile's) by the product's own unload."""
    from ouroboros import extension_loader

    for name in extension_loader.snapshot()["extensions"]:
        extension_loader.unload_extension(name)


def release_profile(scratch):
    """After a start on the profile under ``scratch``: unload its extensions and close this process's store
    connections below it (a start leaves its current and usage stores open), so its folder can go; Windows refuses
    to delete a file a handle holds (WinError 32), as ``store.close_connections_under`` says."""
    from ouroboros import store

    unload_extensions()
    store.close_connections_under(Path(scratch))


def install_default_builtins(drive):
    """The reference platform's default-on built-ins (``capture_start`` reads it as the host) as a new install's
    starter gets them: ``install_builtin_skill``, then the ordinary turn-on (review, grants, dependencies, switch,
    extension load). Extensions load in this process, as the product loads one without native or declared
    dependencies; a child-process catalog is refused (r4, item 5)."""
    from ouroboros import extension_loader, extension_process_runner, skill_lifecycle_actions
    from ouroboros.extension_liveness import is_extension_live
    from ouroboros.skill_builtin import default_on_names, install_builtin_skill

    seed, drive = ROOT / "skills", Path(drive)
    names = default_on_names(seed)
    unload_extensions()
    with patch.object(extension_process_runner, "catalog_extension_surfaces",
                      side_effect=RuntimeError("the reference run starts no extension process")):
        for name in names:
            installed = install_builtin_skill(name, drive_root=drive, seed_dir=seed, turn_on_when_ready=True,
                                              installed_by="owner", reason="starter skills")
            turned = skill_lifecycle_actions.reconcile_turn_on_when_ready(drive, name, repo_path="")
            if not installed.get("ok") or not turned.get("enabled"):
                raise ValueError(f"default-on built-in {name} did not install and turn on: "
                                 f"{installed.get('error') or turned}")
    loaded = extension_loader.snapshot()
    if dead := [name for name in names if name in loaded["extensions"] and not is_extension_live(name, drive)]:
        raise ValueError(f"default-on extensions loaded but not live: {dead}")
    return names, loaded["tools"]


def install_instruction(drive, raw):
    """Install ``raw`` as an enabled, reviewed Hub skill of the synthetic profile through the loader's own state
    writers, so the ordinary discovery finds it and the product's renderers draw its catalog card, read hint and
    always-on body. A count-only fixture: nothing here runs it or calls a reviewer."""
    from ouroboros.skill_loader import SkillReviewState, discover_skills, load_skill, save_enabled, save_review_state

    folder = Path(drive) / "skills" / "ouroboroshub" / "anti-slop"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_bytes(raw)
    loaded = load_skill(folder, Path(drive))
    save_enabled(Path(drive), loaded.name, True, actor="nano-reference")
    save_review_state(Path(drive), loaded.name, SkillReviewState(status="pass", content_hash=loaded.content_hash))
    found = [skill for skill in discover_skills(Path(drive)) if skill.name == loaded.name]
    if len(found) != 1 or not found[0].enabled or not found[0].review.gate_for(found[0].content_hash)["executable_review"]:
        raise ValueError("the reference instruction is not discovered as an enabled, admitted skill")
    return found[0]


_CYRILLIC = "абвгдежзийклмнопрстуфхцчшщыьэюя"
_LATIN = "abcdefghijklmnopqrstuvwxyz"


def _letters(seed: bytes, alphabet: str, count: int) -> list:
    """Deterministic letters from SHA-256 in counter mode: the same text on every platform and Python."""
    out, block = [], 0
    while len(out) < count:
        out.extend(alphabet[byte % len(alphabet)] for byte in hashlib.sha256(seed + block.to_bytes(4, "big")).digest())
        block += 1
    return out[:count]


def _words(seed: bytes, alphabet: str, count: int) -> list:
    lengths = [3 + byte % 9 for byte in hashlib.sha256(seed + b"/lengths").digest()]
    letters = iter(_letters(seed, alphabet, sum(lengths[:count])))
    return ["".join(next(letters) for _ in range(size)) for size in lengths[:count]]


def abracadabra(label: str, lines: int) -> str:
    """``lines`` lines of fictitious gibberish: Cyrillic prose, Latin prose and one-line JSON in turn.

    A prefix of more lines starts with the same lines, so a size search grows one text."""
    rows = []
    for i in range(lines):
        seed = f"{label}/{i}".encode()
        if i % 3 == 0:
            rows.append(" ".join(_words(seed, _CYRILLIC, 9)).capitalize() + ".")
        elif i % 3 == 1:
            rows.append(" ".join(_words(seed, _LATIN, 9)).capitalize() + ".")
        else:
            key, *value = _words(seed, _CYRILLIC, 4)
            rows.append(json.dumps({"id": f"{label.split()[-1]}-{i:04d}", key: " ".join(value),
                                    "tag": _words(seed + b"/tag", _LATIN, 1)[0], "n": int(sha(seed)[:6], 16)},
                                   ensure_ascii=False))
    return "\n".join(rows)


def fixture_lines(label, size):
    return "\n".join(f"{label} {i:04d}: {sha(f'{label}/{i}'.encode())}" for i in range(size))


def working_text(counters, floor):
    """The shortest synthetic work that is at least ``floor`` + WORK_MARGIN tokens on every tokenizer."""
    lines = fixture_lines("Nano fixture work item", 1024).splitlines()
    start, end = 1, len(lines)
    while start < end:
        middle = (start + end) // 2
        text = "\n".join(lines[:middle])
        if min(tokens(text) for _count, tokens in counters.values()) >= floor + WORK_MARGIN:
            end = middle
        else:
            start = middle + 1
    return "\n".join(lines[:start])


def mature_sizes(identity_lines: int) -> dict:
    """Lines of each budgeted producer; identity is the size the search moves, the rest stay fixed."""
    return {"identity": identity_lines, "scratchpad": 48, "overview": 54, "mark": 24, "rules": 36, "notes": 48}


def marked_sizes(mark_lines: int) -> dict:
    """The same producers with the memory moved into an active mark beside the room's chronicle notes (a cold start
    whose memory renders in the room: 28.11, the count that left it out chose 75 701 Qwen tokens and was refused)."""
    return {**mature_sizes(24), "mark": mark_lines, "chronicle": 4}


def seed_memory(memory, sizes: dict) -> dict:
    """Populate the six budgeted producers (and ``chronicle`` notes of the room) with fictitious bytes through their
    ordinary writers; return each producer's text, the knowledge index as its notes' addresses."""
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.knowledge import resolve_knowledge_address, write_knowledge_note

    root = memory.drive_root
    memory.ensure_files()
    texts = {key: abracadabra(f"Nano {key}", sizes[key]) for key in ("identity", "scratchpad", "overview", "mark", "rules")}
    memory.identity_path().write_text(texts["identity"], encoding="utf-8")
    block = memory.append_scratchpad_block(texts["scratchpad"], source="fixture")
    if memory.load_scratchpad_blocks() != [block]:
        raise ValueError("could not seed the mature profile's canonical scratchpad")

    def note(topic, text, summary=None):
        result = write_knowledge_note(resolve_knowledge_address(root, topic, "global"), text, "overwrite",
                                      writer="turn", summary=summary)
        if not getattr(result, "ok", True):
            raise ValueError(f"could not seed knowledge note {topic}")

    note("overview", texts["overview"])
    for i in range(sizes["notes"]):
        note(f"nano-fixture-note-{i:02d}", f"# Nano fixture note {i:02d}\n\nSynthetic note body.",
             summary=abracadabra(f"Nano summary {i:02d}", 2).replace("\n", " "))
    store = ChronicleStore(root)
    store.ensure_activated()
    author = {"kind": "mind", "task_id": "fixture", "focus": {"role": "root", "task_id": "fixture"}}
    target = store.write_note(room_id="1", task_id="fixture", text="Synthetic mark target.", author=author)
    if not target.ok or not store.mark({"node_id": target.record["id"]}, texts["mark"], author,
                                       room_id="1", scope="global").ok:
        raise ValueError("could not seed the mature profile's active mark")
    for i in range(sizes.get("chronicle", 0)):
        if not store.write_note(room_id="1", task_id="fixture", text=abracadabra(f"Nano chronicle {i:02d}", 30),
                                author=author).ok:
            raise ValueError("could not seed the room's chronicle")
    return {"identity": texts["identity"], "scratchpad": texts["scratchpad"], "shared_understanding": texts["overview"],
            "marks": texts["mark"], "knowledge_index": [f"nano-fixture-note-{i:02d}" for i in range(sizes["notes"])]}


def whole_in_order(text, sent):
    """Every line of ``text`` stands in ``sent``, in its order (a renderer may indent or prefix a line)."""
    at = 0
    for line in filter(None, (line.strip() for line in text.splitlines())):
        at = sent.find(line, at)
        if at < 0:
            return False
        at += len(line)
    return True


def missing_parts(seeded, sent):
    """The seeded producers that do not stand whole in the sent request; the index names every note, outline or not."""
    return [name for name, text in seeded.items()
            if not (all(address in sent for address in text) if name == "knowledge_index" else whole_in_order(text, sent))]


def remove_span(rows, text, *, role, index=None):
    """Ablate one exact span from one cell of ``role``; the rest of the request keeps its bytes."""
    if any(not isinstance(row["content"], str) for row in rows):
        raise ValueError("reference candidate did not flatten to text")
    hits = [(i, row) for i, row in enumerate(rows) if text in row["content"] and (index is None or i == index)]
    if len(hits) != 1 or hits[0][1]["role"] != role or hits[0][1]["content"].count(text) != 1:
        raise ValueError(f"a whole {role} span was duplicated, moved, lost or addressed")
    position, row = hits[0]
    content = row["content"]
    for part in (text + "\n\n", "\n\n" + text, text):
        if part in content and content.count(part) == 1:
            content = content.replace(part, "", 1)
            break
    return [*rows[:position], {**row, "content": content}, *rows[position + 1:]], position


def memory_spans(observed):
    """The rendered text of each budgeted producer in the planner's own selected Nano projection."""
    core, addressed, marks = observed["core"], observed["addressed"], observed["marks"]
    sections = {part.section_id: part for part in (*core.semi_stable_sections, *core.dynamic_head_sections,
                                                    *core.dynamic_sections)}
    spans = {}
    for name in ("identity", "scratchpad", "shared_understanding", "knowledge_index"):
        if name in sections:
            spans[name] = addressed.get(name, sections[name].full_text)
    rules = [part for part in core.semi_stable_sections if part.full_text == observed["owner_rules"]]
    if observed["owner_rules"]:
        if len(rules) != 1:
            raise ValueError("the owner rules section was not captured exactly once")
        spans["owner_rules"] = rules[0].full_text
    if shown := [span for span in marks if span and span in observed["room"]]:  # the planner renders several levels
        if len(shown) != 1 or observed["room"].count(shown[0]) != 1:
            raise ValueError("ambiguous marks in the selected room")
        spans["marks"] = shown[0]
    return {name: text for name, text in spans.items() if text}


def first_round(llm, registry, ctx, plan, tools, task, drive):
    """This start's first Main round, including its refusal passes and last unread-input rescue in ``run_llm_loop``."""
    import queue

    from ouroboros import loop
    from ouroboros.agent_dispatch import _initial_effort_for
    from ouroboros.context_input_selection import project_start_input
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.loop_model_call import _RoundModelCallContext

    messages, usage = plan.messages_for(plan.initial_mode), {"_task_attempt": None}
    ctx.context_fit_plan, ctx.active_context_mode = plan, plan.initial_mode
    ctx._accumulated_usage, ctx.messages, ctx.task_id = usage, messages, task["id"]
    loop._reset_turn_state(ctx)
    _initialize_owner_directives(ctx, messages)
    schemas, _extra = loop._setup_dynamic_tools(registry, list(tools), messages, context_mode=plan.initial_mode,
                                                gateway=True)
    logs, events = drive / "logs", queue.Queue()
    logs.mkdir(parents=True, exist_ok=True)
    call = _RoundModelCallContext(
        llm=llm, messages=messages, tools=registry, context_fit_plan=plan, active_model=plan.model,
        tool_schemas=schemas, active_effort=_initial_effort_for(task, "task"), max_retries=3, drive_logs=logs,
        task_id=task["id"], round_idx=1, event_queue=events, accumulated_usage=usage, task_type="task",
        active_use_local=True, active_context_mode=plan.initial_mode, drive_root=drive,
        emit_progress=lambda *_args, **_kwargs: None)
    message, _cost, _mode = loop._call_round_model(call)
    if message is None and project_start_input(call, last=True):
        message, _cost, _mode = loop._call_round_model(call)
    kinds = []
    while not events.empty():  # each emitted event's data, or the event itself
        event = events.get_nowait()
        data = event.get("data") if isinstance(event, dict) and isinstance(event.get("data"), dict) else event
        kinds += [data["checkpoint_kind"]] if isinstance(data, dict) and data.get("checkpoint_kind") else []
    return call, message, kinds


@patch("ouroboros.contracts.skill_manifest.host_platform", lambda: REFERENCE_PLATFORM)
def capture_start(text, model, count, source, *, present, sizes, installed=None, tokens=None):
    """One ordinary Nano start on a fresh synthetic profile served by ``model``, through its first Main round; a cold
    start counts its uncut request on the instance (``cold_start_witness``). ``installed``: an earlier start's results
    on this profile, whose installation, memory and evidence a second start reuses. The whole start reads the host as
    ``REFERENCE_PLATFORM``: install, turn-on, discovery and the round. ``tokens``: the reference counter's own
    text counter (the second callable of ``reference_counter``), which a start's index-form prices ask; without
    it that seam answers unsupported, as a server that cannot count."""
    from ouroboros import config, context, context_fit, context_health, context_measurement, local_model, memory_view
    from ouroboros import context_budget, send_clock
    from ouroboros.agent import Env
    from ouroboros.agent_dispatch import _initial_effort_for
    from ouroboros.context_fit import MinimumViewUnfit
    from ouroboros.density_identity import owned_scope
    from ouroboros.nano_budget_reference import web_reference_ingress
    from ouroboros.llm import LLMClient
    from ouroboros.local_model_server import (
        COUNT_TEXT_MAX_CHARS, COUNT_TEXT_MAX_TEXTS, count_text_batches, input_fingerprint, template_arguments,
        text_fingerprint,
    )
    from ouroboros.memory import Memory
    from ouroboros.queue_observation import load_queue_document
    from ouroboros.safety_config import OWNER_RULES_KEY, owner_rules_section
    from ouroboros.server_routing_context import RootSnapshot, _decision_turn_metadata, addressable_roots
    from ouroboros.tool_policy import NANO_RESIDENT_SCHEMA_NAMES, initial_tool_schemas
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    drive = Path(os.environ["OUROBOROS_DATA_DIR"])
    from ouroboros import deployment_policy
    if deployment_policy.current() is not None:
        raise ValueError("the reference run needs an isolated unmanaged profile")
    env = Env(repo_dir=ROOT, drive_root=drive)
    memory = Memory(drive_root=drive, repo_dir=ROOT)
    memory.ensure_files()
    if installed is None:
        builtins, extension_tools = install_default_builtins(drive)
        if present:
            install_instruction(drive, source["instruction"])
        seeded = seed_memory(memory, sizes) if sizes else {}
        rules = abracadabra("Nano rules", sizes["rules"]) if sizes else ""
        if rules:
            seeded["owner_rules"] = rules
    else:
        builtins, extension_tools = installed["builtins"], installed["extension_tools"]
        seeded, rules = installed["seeded"], installed["rules"]
    snapshot = load_queue_document(drive)
    router = SimpleNamespace(DRIVE_ROOT=drive, RUNNING={}, PENDING=[])
    roots = RootSnapshot(gap="queue_snapshot_unreadable") if snapshot.get("_snapshot_invalid") else addressable_roots(router)
    ingress = web_reference_ingress()
    if ingress["client_surface"]["captured_at"] != WHEN.isoformat():
        raise ValueError("the reference Web and round clocks disagree")
    metadata = _decision_turn_metadata(router, 1, "nano-reference", ingress, roots, decided_project_id="")
    registry = ToolRegistry(ROOT, drive)
    task = {"type": "task", "id": "nano-reference", "chat_id": 1, "source": "web", "use_local_model": True,
            "text": f"Use this synthetic work material:\n{text}\nEnd of synthetic work material.", "metadata": metadata}
    ctx = ToolContext(repo_dir=ROOT, drive_root=drive, task_id=task["id"], current_chat_id=1,
                      current_task_type="task", task_metadata=metadata, is_direct_chat=False)
    registry.set_context(ctx)
    tools = initial_tool_schemas(registry, "nano")
    names = [row["function"]["name"] for row in tools]
    if missing := NANO_RESIDENT_SCHEMA_NAMES - {"presence_finish", *names}:
        raise ValueError(f"ordinary Nano tool registry is incomplete: {sorted(missing)}")
    identity = "nano-reference:" + model  # this oracle pins its tokenizer and template together
    serving = {"context_window": WINDOW, "confirmed": True, "process_id": PID, "port": PORT,
               "calibration_identity": identity,
               "density_binding": {"pid": PID, "port": PORT, "host": "127.0.0.1", "fingerprint": {"start_time": identity}},
               "source": "published_server_arguments"}
    counted, sent = [], []

    def measure_input(payload, *, expected_port=None):
        if expected_port not in (None, PORT):  # None: the managed server's own instance, this synthetic one
            raise ValueError("reference count escaped its synthetic local binding")
        size = count(payload["messages"], payload.get("tools"), arguments=template_arguments(payload))
        counted.append(size)
        return {**serving, "supported": True, "input_is_exact": True, "input_tokens": size,
                "native_input_sha256": input_fingerprint(payload), "output_limit_enforced": True,
                "reasoning_included_in_limit": True}

    def answer(**candidate):  # the stub server: a fixed text and its own count of what reached it, no generation
        sent.append(json.loads(json.dumps(candidate, ensure_ascii=False)))
        usage = {"prompt_tokens": count(candidate["messages"], candidate.get("tools"),
                                        arguments=template_arguments(candidate)), "completion_tokens": 2}
        reply = {"choices": [{"message": {"role": "assistant", "content": "Reference reply."}}], "usage": usage}
        return SimpleNamespace(model_dump=lambda: json.loads(json.dumps(reply)))

    text_counted = []  # every vocabulary count a start asked for, apart from the request counts above

    def count_texts(texts, *, expected_port=None):
        """The owned manager's ``count_text_tokens`` on the same contract: every text counted, one server call per
        batch its limits accept (``count_text_batches``), and an oversized single text refused as the server refuses
        it, so this lane cannot price a start the real server would not."""
        if expected_port not in (None, PORT):  # None: the managed server's own instance, this synthetic one
            raise ValueError("reference text count escaped its synthetic local binding")
        if tokens is None:
            return {**serving, "supported": False, "input_is_exact": False, "counts": None,
                    "native_input_sha256": text_fingerprint(texts), "reason": "text_count_unavailable"}
        counts = []
        for batch in count_text_batches(texts):
            if len(batch) > COUNT_TEXT_MAX_TEXTS or sum(len(text) for text in batch) > COUNT_TEXT_MAX_CHARS:
                return {**serving, "supported": False, "input_is_exact": False, "counts": None,
                        "native_input_sha256": text_fingerprint(texts), "reason": "text_count_refused"}
            counts.extend(tokens(text) for text in batch)
        text_counted.append(counts)
        return {**serving, "supported": True, "input_is_exact": True, "counts": counts,
                "native_input_sha256": text_fingerprint(texts), "reason": None}

    manager = SimpleNamespace(serving_context_evidence=lambda **_kw: serving, measure_prepared_input=measure_input,
                              count_text_tokens=count_texts)
    evidence = SimpleNamespace(route_fp="nano-reference", status="confirmed", stale=False, window_tokens=WINDOW,
                               source="published_server_arguments", window_instance_id=str(PID), provider="local",
                               density_scope=owned_scope(serving))
    route = {"model": "local-model", "provider": "local", "use_local": True, "model_role": "main"}
    observed, projections = {"marks": set()}, {}
    capture = context_fit.capture_system_projection
    render_marks = memory_view._marks_text

    def track(core, governance, story, room, mode, addressed, receipts, whole, **kwargs):
        system, facts = capture(core, governance, story, room, mode, addressed, receipts, whole, **kwargs)
        if mode == "nano":  # every Nano projection, the refusal passes' too: the sent one is chosen below
            text_ = "\n\n".join(block["text"] for block in system if block.get("type") == "text")
            shown = kwargs["shown"]
            projections[text_] = {"core": core, "governance": governance, "addressed": dict(addressed),
                                  "story": story, "room": room, "system": text_,
                                  "floor_note": getattr(shown, "note", ""), "room_pieces": getattr(shown, "room_pieces", ())}
        return system, facts

    def remember_marks(*args, **kwargs):
        span = render_marks(*args, **kwargs)
        observed["marks"].add(span)
        return span

    witness, count_cold = [], context_measurement._count_cold_start
    intact, count_whole = [], context_measurement.exact_whole_start_count

    def cold_witness(*args, **kwargs):  # r12 (Astra 4): which of the plan's counts calibrated a cold route
        before = len(counted)
        try:
            return count_cold(*args, **kwargs)
        finally:
            witness.extend(range(before, len(counted)))

    def whole_probe(*args, **kwargs):  # separate from the admissible minimum and from the cold density sample
        before = len(counted)
        try:
            return count_whole(*args, **kwargs)
        finally:
            intact.extend(range(before, len(counted)))

    ceiling, allowance = None, context_budget.reply_allowance_tokens

    def reply_ceiling(**terms):
        # The first exact reply decision in the round. A counted form may yield before asking this rule
        # (optional DESIGN); an actual overflow retry may ask for less, even with the same input count.
        nonlocal ceiling
        if ceiling is None and terms.get("exact"):
            ceiling = int(terms["caller_max_tokens"])
        return allowance(**terms)

    llm = LLMClient(api_key="unused")
    stub = SimpleNamespace(base_url=f"http://127.0.0.1:{PORT}/v1",  # r15: the SDK names its server, as a live one
                           chat=SimpleNamespace(completions=SimpleNamespace(create=answer)))
    results = {"names": names, "seeded": seeded, "rules": rules, "present": present, "builtins": builtins,
               "extension_tools": extension_tools}
    with (patch.object(config, "DATA_DIR", drive), patch.object(context, "utc_now_iso", return_value=WHEN.isoformat()),
          patch("ouroboros.memory.utc_now_iso", return_value=WHEN.isoformat()),
          patch("ouroboros.context_view_facts.utc_now_iso", return_value=WHEN.isoformat()),  # r11: "measured … UTC"
          patch.object(send_clock, "_now", return_value=WHEN),
          patch.object(local_model, "local_dispatch_port", return_value=PORT),
          patch.object(local_model, "get_manager", return_value=manager),
          patch("ouroboros.llm_local.local_calibration_identity", return_value=identity),
          patch.object(llm, "_get_local_client", lambda: stub),
          patch.object(context_fit, "capture_system_projection", track),
          patch.object(context_fit, "resolve_context_fit_route", lambda *_a, **_kw: (route, evidence)),
          patch.object(memory_view, "_marks_text", remember_marks),
          patch.object(context_measurement, "_count_cold_start", cold_witness),
          patch.object(context_measurement, "exact_whole_start_count", whole_probe),
          # A fixed process-health observation: another installation's server on this machine changes no count.
          patch.object(context_health, "_stray_server_note", lambda *_args: ""),
          # The synthetic server's port as an installation configures it: the round's dispatch reads the setting.
          patch.dict(os.environ, {OWNER_RULES_KEY: rules, "LOCAL_MODEL_PORT": str(PORT)})):
        observed["owner_rules"] = owner_rules_section()
        before_plan = len(counted)
        try:
            plan = context.build_context_fit_plan(env, memory, task, preferred_mode="nano", ctx=ctx,
                                                  tool_registry=registry, tool_schemas=tools,
                                                  route_resolver=lambda *_a, **_kw: (route, evidence),
                                                  reasoning_effort=_initial_effort_for(task, "task"))  # its round's
        except MinimumViewUnfit as unfit:
            return {**results, "refused": f"start_refused: {type(unfit).__name__}",
                    "refusal": {"estimated_input": unfit.estimated_input_tokens, "reserve": unfit.response_reserve_tokens,
                                "window": unfit.window_tokens, "deficit": unfit.deficit_tokens,
                                "fixed_input": unfit.fixed_input_tokens, "work_room": unfit.work_room_tokens}}
        rows = plan.messages_for("nano")
        if plan.initial_mode != "nano" or system_text(rows) not in projections:
            raise ValueError(f"the start did not select and render Nano ({plan.initial_mode!r})")
        planned = len(counted) - before_plan  # a cold route's uncut request, then a refused minimum view's (r11)
        planned_counts = range(before_plan, len(counted))
        cold, whole, rescue = ([counted[i] for i in planned_counts if classify(i)] for classify in (
            witness.__contains__, intact.__contains__, lambda i: i not in witness and i not in intact))
        with patch.object(context_budget, "reply_allowance_tokens", reply_ceiling):
            call, message, passes = first_round(llm, registry, ctx, plan, tools, task, drive)
        from ouroboros.capability_breakage import START_KIND
        from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY as KIND
        from ouroboros.context_view_facts import CONTEXT_FACTS_NAME

        results["host_rows"] = {name: [row["content"] for row in call.messages if row.get(KIND) == kind]  # by maker
                                for name, kind in (("notices", START_KIND), ("round_facts", CONTEXT_FACTS_NAME))}
        round_facts = {"cold_count": cold[0] if cold else None, "rescue_count": rescue[0] if rescue else None,
                       **({"whole_probe_count": whole[0]} if whole else {}),
                       "counts": counted[before_plan + planned:], "sent": len(sent), "passes": passes,
                       "plan_counts": planned, "text_counts": text_counted}
        results.update(plan=call.context_fit_plan, round=round_facts, prepared={}, drive=drive, task_id=task["id"])
        if not sent:
            usage = call.accumulated_usage
            results["prepared"][model] = {"refused": str(usage.get("_last_llm_error_kind") or "not_sent"),
                                          "input_tokens": round_facts["counts"][-1] if round_facts["counts"] else None,
                                          "messages": None}
            return results
        final = system_text(call.messages)
        if final not in projections:
            raise ValueError("the round's sent Nano view is none of the projections it captured")
        observed.update(projections[final])
        cards = (final.count("\n- anti-slop (instruction"), final.count("### anti-slop (version"))
        if cards != ((1, 1) if present else (0, 0)):
            raise ValueError(f"the instruction's catalog card and always-on body rendered {cards} times")
        candidate, arguments = sent[-1], template_arguments(sent[-1])
        size = count(candidate["messages"], candidate.get("tools"), arguments=arguments)
        if not round_facts["counts"] or round_facts["counts"][-1] != size:
            raise ValueError("the local lane did not count the sent candidate exactly")
        results.update(observed=observed)
        results["prepared"][model] = {"messages": candidate["messages"], "tools": candidate.get("tools") or [],
                                      "input_tokens": size, "max_tokens": candidate.get("max_tokens"),
                                      "template_arguments": arguments,
                                      "reply_ceiling": ceiling}
    return results


def system_text(rows):
    """The joined text blocks of a Main request's system row."""
    return "\n\n".join(block["text"] for block in rows[0]["content"] if block.get("type") == "text")


def governance_parts(observed):
    """SYSTEM, BIBLE and the Body Map as the Nano frame renders them, in their prefix order."""
    parts = {}
    for section in observed["governance"][0]:
        label = getattr(section, "report_family", "") or section.section_id
        if label in GOVERNANCE_PARTS:
            parts[label] = observed["addressed"].get(section.section_id, section.full_text)
    return parts


def measure_governance(count, rows, tools, governance, grow=False):
    """Sequential prefix ablation, so the charged parts and the remainder add back to the whole (#4432)."""
    if grow:
        original = governance["system"]
        grown = original + "\n\n" + fixture_lines("Nano governance growth control", 256)
        if not rows[0]["content"].startswith(original + "\n\n"):
            raise ValueError("negative-control source does not match the frame")
        rows = [{**rows[0], "content": grown + rows[0]["content"][len(original):]}, *rows[1:]]
        governance = {**governance, "system": grown}
    total = previous = count(rows, tools)
    part_tokens = {}
    for label in GOVERNANCE_PARTS:
        part = governance.get(label, "")
        prefix = part + "\n\n"
        if not part or not rows[0]["content"].startswith(prefix):
            raise ValueError(f"could not bind {label} to the flattened Nano governance prefix")
        rows = [{**rows[0], "content": rows[0]["content"][len(prefix):]}, *rows[1:]]
        remaining = count(rows, tools)
        part_tokens[label] = previous - remaining
        previous = remaining
    return total, part_tokens, rows


def stood_in(text, value, stand_in):
    """``text`` with ``value`` (a path or the git head) as ``stand_in`` in each form the text holds it. A Windows path
    (one with a backslash) stands as written and, in a JSON row such as the runtime facts, with its backslashes
    doubled; the path under it then reads with ``/`` as a POSIX host's does, so frames compare across machines."""
    if "\\" not in value:
        return text.replace(value, stand_in)
    for form, sep in ((json.dumps(value, ensure_ascii=False)[1:-1], r"\\\\|/"), (value, r"[\\/]")):
        text = re.sub(re.escape(form) + rf"((?:(?:{sep})[^\\/\s`'\"]+)*)",
                      lambda match, sep=sep: stand_in + re.sub(sep, "/", match[1]), text)
    return text


def machine_free(rows):
    """The request with this machine's own strings (paths as the text holds them, ``stood_in``; git head and branch,
    platform, disk numbers, runtime versions, SQLite gate, hashes: known facts, any other stays compared, r6) as
    stand-ins: frames compare across machines. They stand in the system row and the row after it: the local notice
    that opens the task carries the runtime facts since #4571 (``llm_messages.project_local_system_prefix``)."""
    index = next(i for i, row in enumerate(rows) if row["role"] == "system")
    held = {i: rows[i]["content"] for i in (index, index + 1) if i < len(rows) and isinstance(rows[i]["content"], str)}
    row_at, at = next(((i, j) for i, text in held.items() for j, line in enumerate(text.split("\n"))
                       if line.startswith('{"context_captured_at"')), (None, None))
    if at is None:
        return rows
    lines = held[row_at].split("\n")
    facts = json.loads(lines[at])
    if json.dumps(facts, ensure_ascii=False, separators=(",", ":")) != lines[at]:
        raise ValueError("the runtime facts row does not read back; its machine strings cannot be told apart")
    # The profile is the data root's parent as the facts write it, either separator (Path would use this host's).
    found = [(ntpath.dirname(facts["drive_root"]), "/ouroboros/profile"), (facts["repo_dir"], "/ouroboros/repo"),
             (facts.get("git_head") or "", "0" * 40)]
    disk = facts["storage"] if isinstance(facts.get("storage"), dict) else {}  # its other facts stay compared (r6)
    disk.update({key: 0 for key in ("free_bytes", "free_gb", "volume_total_bytes", "volume_total_gb") if key in disk})
    facts["git_branch"], facts["runtime_env"]["platform"] = "main", "linux"
    if isinstance(facts.get("vitals"), dict):  # r11: no SQLite gate (whether its WAL-reset fix is there; CI's lacks it)
        facts["vitals"] = {k: "python, sqlite" if k == "runtime" else v for k, v in facts["vitals"].items() if k != "wal_gate"}
    lines[at] = json.dumps(facts, ensure_ascii=False, separators=(",", ":"))
    held[row_at] = "\n".join(lines)
    for i, text in held.items():
        for value, stand_in in sorted(found, key=lambda pair: -len(pair[0])):
            text = stood_in(text, value, stand_in) if value else text
        held[i] = re.sub(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", "0" * 64, text)  # r11: hashes of paths, OS, user, date
    return [{**row, "content": held[i]} if i in held else row for i, row in enumerate(rows)]


def frame_parts(count, rows, tools, host_rows, extension_tools):
    """The frame after its governance prefix by part, each removed in turn so the parts add back to the whole: this
    machine's own strings (``machine_free``, left out of the ratchet), the host notices (capability notice, the facts
    row's closing subagents line), the round's facts row, the system and local notice lines naming an extension tool."""
    parts, previous = {}, count(rows, tools)

    def take(name, kept):
        nonlocal rows, previous
        rows, remaining = kept, count(kept, tools)
        parts[name], previous = previous - remaining, remaining

    take("machine", machine_free(rows))
    facts, notices = set(host_rows.get("round_facts") or ()), set(host_rows.get("notices") or ())

    def without_notices(row):
        head, newline, tail = row["content"].rpartition("\n")
        closing = row["content"] in facts and newline and tail.startswith("Subagents:")
        return {**row, "content": head} if closing else row

    take("notices", [without_notices(row) for row in rows if not (row["role"] == "user" and row["content"] in notices)])
    take("round_facts", [row for row in rows if not (row["role"] == "user" and any(
        row["content"] == fact or fact.startswith(row["content"] + "\n") for fact in facts))])

    def unnamed(text):
        return "\n".join(line for line in text.split("\n") if not any(name in line for name in extension_tools))

    index = next(i for i, row in enumerate(rows) if row["role"] == "system")  # and the local notice after it (#4571)
    take("extension_tools", [{**row, "content": unnamed(row["content"])} if i in (index, index + 1) else row
                             for i, row in enumerate(rows)])
    parts["rest"] = previous
    return parts


def decompose(count, tokens, start, model, text, *, grow=False, dump=None):
    """Exact counts of the prepared candidate and its ablations: W, W0 (no work), WB (no memory), F (neither)."""
    if start.get("refused"):  # before its plan: the planner's own numbers
        return {"refused": start["refused"], "refusal": start["refusal"]}
    prepared = start["prepared"][model]
    if prepared.get("refused"):
        return {"refused": prepared["refused"], "W": prepared.get("input_tokens")}
    rows, tools = prepared["messages"], prepared["tools"]
    count = partial(count, arguments=prepared["template_arguments"])  # r16: its recount, ablations and dump as sent
    if count(rows, tools) != prepared["input_tokens"]:
        raise ValueError("the local lane's exact count differs from the reference count of the same candidate")
    observed = start["observed"]
    spans = memory_spans(observed)
    system_index = next(i for i, row in enumerate(rows) if row["role"] == "system")
    # Memory stands in the system row and, since #4571, in the local notice that opens the task, the row after it.
    held = "\n".join(row["content"] for row in rows[system_index:system_index + 2])
    missing = missing_parts(start["seeded"], held)  # before their size is believed
    w = prepared["input_tokens"]
    index = {part.section_id: part for part in observed["core"].dynamic_head_sections}.get("knowledge_index")
    shown = spans.get("knowledge_index")  # r14 (Astra r13): read on the wire, never the builder's word alone
    index_form = "absent" if index is None else "cut" if not shown or shown not in held else (
        "outline" if "knowledge_index" in observed["addressed"] else "whole")
    if not any(row["role"] == "user" and text in row["content"] for row in rows):  # not whole in the sent request
        source = work_source(rows, start, text)  # moved only to a source that reads back the whole input (r12)
        return {"W": w, "work": 0, "work_moved": source is not None, **({"work_source": source} if source else {}),
                "memory_parts_missing": missing, "reply_room": WINDOW - w, "max_tokens": prepared["max_tokens"],
                "reply_ceiling": prepared.get("reply_ceiling"),  # its round's original request's (r15, r16)
                "index_form": index_form, "request_sha256": sha(json.dumps(rows, ensure_ascii=False).encode())}
    wb = rows
    for name in MEMORY_PARTS:
        if name in spans:  # once in the whole request, in the system row or the local notice
            wb, _ = remove_span(wb, spans[name], role="system" if spans[name] in rows[system_index]["content"] else "user")
    w0, work_index = remove_span(rows, text, role="user")
    b0, _ = remove_span(wb, text, role="user")
    if work_index == len(rows) - 1:
        raise ValueError("the work ablation would remove the clock row")
    if rows[-1]["role"] != "user" or not rows[-1]["content"].startswith("[") or text in rows[-1]["content"]:
        raise ValueError("the prepared candidate does not end with one stamped clock row")
    w_work, w_memory = count(w0, tools), count(wb, tools)
    frame, parts, framed = measure_governance(count, b0, tools, governance_parts(observed), grow=grow)
    if dump:  # r10, r12 (Astra 3): what the ratchet counts, its governance prefix as sent and the rest machine-free
        rest = machine_free(framed)
        prefix = b0[0]["content"][:len(b0[0]["content"]) - len(framed[0]["content"])]
        dump.write_text(count([{**rest[0], "content": prefix + rest[0]["content"]}, *rest[1:]], tools, text=True),
                        encoding="utf-8")
    pieces = {"governance": sum(parts.values()),
              **frame_parts(count, framed, tools, start.get("host_rows") or {}, start.get("extension_tools") or ())}
    memory = w - w_memory
    # S counts the index in its outline form (council 28.11, item 2): a whole index is its outline plus what it adds.
    outline = memory if index_form != "whole" else memory - tokens(spans["knowledge_index"]) + tokens(index_outline(observed))
    projection = start["plan"].nano_projection
    return {"W": w, "work": w - w_work, "memory": memory, "memory_outline": outline, "F": frame,
            "memory_parts_missing": missing, "governance": sum(parts.values()), "governance_parts": parts,
            "frame_parts": pieces, "reply_room": WINDOW - w, "max_tokens": prepared["max_tokens"],
            "index_form": index_form, "index_whole_tokens": tokens(index.full_text) if index is not None else 0,
            "memory_part_tokens": {name: tokens(spans[name]) for name in MEMORY_PARTS if name in spans},
            "planner_estimate": projection.estimated_tokens, "planner_calibrated": projection.calibrated_tokens,
            "tool_schemas": len(tools), "request_sha256": sha(json.dumps(rows, ensure_ascii=False).encode())}


def work_source(rows, start, text):
    """The source the sent request's exact input pointer names (the task's own content, after the local notice that
    opens it since #4571), read back (``read_actor_source_bytes``): its size and digest when it holds the start's whole
    input with the work in it, else None (a request without the work and without such a source lost it; r12, Astra 2)."""
    from ouroboros.artifacts import read_actor_source_bytes

    marker = "[Exact task input source]\n"
    pointers = [row["content"] for row in rows if row["role"] == "user" and marker in str(row["content"])]
    try:
        data = read_actor_source_bytes(start["drive"], start["task_id"], json.loads(pointers[0].rsplit("\n", 1)[1]))
    except (IndexError, KeyError, OSError, TypeError, ValueError):
        return None
    whole = start["plan"].user_content_json
    return {"bytes": len(data), "sha256": sha(data)} if len(pointers) == 1 and pointers[0].count(marker) == 1 and \
        data == whole.encode() and text in json.loads(whole) else None


def index_outline(observed):
    """The outline the planner would show for the captured index: its operative view and retained reader."""
    from ouroboros.section_floor import predicted_section, relocated_text

    core = observed["core"]
    index = next(part for part in core.dynamic_head_sections if part.section_id == "knowledge_index")
    reader = predicted_section(index, root=core.section_root, task_id=core.section_task_id)["reader"]
    return relocated_text(index, reader, start_room=True)


def frame_problems(row, model, *, ratchet=True):
    """(а) SYSTEM, BIBLE and the Body Map within their allowance; the rest of the frame is the reference's (r5)."""
    limit = GOVERNANCE_LIMIT[model]
    return [] if not ratchet or row["governance"] <= limit else [
        f"SYSTEM, BIBLE and the Body Map exceed their allowance: {row['governance']} > {limit} tokens; Nano loses its "
        f"guarantee of {MEMORY_CHOICE} memory tokens at {WINDOW}"]


def frame_ratchet_problems(row, model):
    """(а) A fresh install's first-round frame against FRAME_REFERENCE, part by part: growth comes out of M(W)."""
    reference, parts = FRAME_REFERENCE[model], row.get("frame_parts") or {}
    if row.get("F") is None or (frame := row["F"] - parts.get("machine", 0)) <= reference["F"] + FRAME_TOLERANCE:
        return []
    named = ", ".join(f"{name} {parts.get(name)} ({parts.get(name, 0) - reference[name]:+d})" for name in FRAME_PARTS)
    paste = ", ".join(f'"{name}": {parts.get(name, 0):_}' for name in FRAME_PARTS)
    return [f"the first round's frame grew past its reference: F {frame} > {reference['F']} + {FRAME_TOLERANCE} "
            f"without this machine's {parts.get('machine', 0)} (by part: {named}); M(W) shrinks by as much\n  To "
            f"accept it (growth comes out of M(W)), re-measure FRAME_REFERENCE in scripts/nano_reference_capacity.py: "
            f'three runs, their date and base commit in its comment; this run: "{model}": {{"F": {frame:_}, {paste}}}']


def limit_note(label, model, row):
    """A frame larger than 36 808 leaves less than the promised 20 000: said, never an error (r5)."""
    return None if (tested := row.get("M_test")) is None or tested >= PROMISED_M else (
        f"M(80 000) = {tested:,} на {model}: рамка больше 36 808 на {PROMISED_M - tested:,} ({label})".replace(",", " "))


def fit_problems(row, *, outline_required=False):
    """(б, в) The start keeps its seeded memory and the work whole and its reply floor, letting the index yield first.
    A refusal counts only for its size, by its numbers (r6): any other measured nothing and stops the lane, exit 2."""
    if row.get("refused"):
        n = row.get("refusal") or {"exact input": row.get("W"), "reply floor": REPLY_FLOOR, "window": WINDOW}
        if row["refused"] == "start_refused: MinimumViewUnfit":  # the planner's estimate, or frame and work room
            size = max(n.get("estimated_input", 0), n.get("fixed_input", 0) + n.get("work_room", 0)) + n.get(
                "reserve", 0) > n.get("window", WINDOW)
        else:  # the round's word for an exact count leaving less than the reply floor (LocalContextTooLargeError)
            size = row["refused"] == "context_overflow" and (row.get("W") or 0) + REPLY_FLOOR > WINDOW
        said = f"{row['refused']} ({', '.join(f'{k} {v}' for k, v in n.items())})"
        if not size:  # a provider that did not answer, nothing sent: the overflow control may never pass on it
            raise ValueError(f"a start was refused for something other than its size: {said}; nothing was measured")
        return [f"the start does not fit: {said}"]
    errors = []
    if row.get("memory_parts_missing"):
        errors.append(f"memory parts not whole in the start: {', '.join(row['memory_parts_missing'])}; "
                      f"Nano would lose them")
    errors += reply_problems(row)
    if row.get("index_form") == "cut":  # r14 (Astra r13): the text the start rendered for it is not what was sent
        errors.append("the knowledge index stands in the sent request neither whole nor as its outline")
    if row.get("work_moved"):
        return [*errors, f"the start moved the work to a source instead of keeping {work_floor(WINDOW)} of it whole "
                         f"(exact input {row['W']})"]
    if row.get("work_moved") is False:  # r12 (Astra 2): gone from the request, and no source the lane read holds it
        return [*errors, f"the work is missing from the sent request and no source it names reads back the whole "
                         f"input (exact input {row['W']})"]
    if row.get("work", 0) < work_floor(WINDOW):
        errors.append(f"work kept whole is under {work_floor(WINDOW)}: {row.get('work', 0)}")
    if outline_required and row["index_form"] != "outline":
        errors.append(f"the knowledge index did not yield to its outline at the memory limit ({row['index_form']})")
    return errors


def reply_problems(row):
    """(в) r13 (Astra r12): a sent request keeps the reply floor, one whose work moved to a source too: its exact input
    W leaves R in the window, and it asks for at least R (``max_tokens``)."""
    errors, asked = [], row.get("max_tokens")
    if row["W"] + REPLY_FLOOR > WINDOW:
        errors.append(f"input plus the reply floor exceeds the window: {row['W']} + {REPLY_FLOOR} > {WINDOW}")
    if not asked or asked < REPLY_FLOOR:
        errors.append(f"the send asks for less than the reply floor: max_tokens {asked} < {REPLY_FLOOR}")
    return errors


def overflow_problems(row, problems):
    """(г) r12: memory over M(W) is seen only refused for its size, by its numbers (any other refusal stopped the lane in
    ``fit_problems``), or sent with its work moved to a source the lane read back, every memory part whole, (r13,
    Astra r12) its reply floor kept and (r15, Astra r14) its knowledge index on the wire as its view rendered it, whole
    or its outline, never cut; any other sent request is the lane's own failure, named (Astra, Grok, Opus, Neon r11).
    A sent request whose memory sits under its own frame's measured M(W) never overflowed, whatever the target priced
    on a fuller frame said (11.12: both controls fit whole — Qwen 23 585 under its own M(W) 24 187): the lane names
    its own mis-seeded control, not a product error there."""
    if row.get("refused") or (row.get("work_moved") and not row.get("memory_parts_missing") and not reply_problems(row)
                              and row.get("index_form") in ("whole", "outline")):
        return []
    if row.get("memory") is not None and row.get("M_measured") is not None and row["memory"] <= row["M_measured"]:
        return [f"the overflow control seeded {row['memory']} tokens of memory under the frame it ran with, its own "
                f"M(W) {row['M_measured']} (target {row.get('target')}, priced on a fuller frame's smaller M(W)): "
                f"nothing overflowed; seed the control over the measured at-limit profile's own frame"]
    return [f"memory over M(W) {'was sent: ' + '; '.join(problems) if problems else 'fit'}; neither refused for its "
            f"size nor moved its work to a source with its memory whole, its index whole or outlined and its reply "
            f"floor kept, the lane cannot see an overflow"]


def band_problems(row, lines, model):
    """(е) r12: the marked memory BAND_MARGIN over its frame's M(W). The plan's exact count admits the minimum view whole,
    its first send with the round's own lines is refused, and the work moves to its exact source before the passes,
    every memory part whole (#1527; Astra, Grok, Opus and Neon r11: that start ended in context_overflow, nothing
    sent). r13 (Opus r12, A1): it goes in the view the start walks for that pointer, as a start's own pointer does: the
    room the work left goes back to memory, the knowledge index whole on the wire (r14), and the reply follows that
    view: above the floor (about 17 800 here, r12 held it at 8 192) and within the window, whatever ceiling the route
    puts on it (Opus r13, N2). r15 (Astra r14): all the room the view leaves up to that ceiling, the one the send's
    own reply rule was asked (``reply_ceiling``), never a reply just over the floor beside room for more; r16 (Astra
    r15): the round's original request's ceiling, so a retry asking less is no ceiling. A refusal for anything but its
    size stops the lane (``fit_problems``, exit 2)."""
    if lines is None:
        return [f"band/{model}: no fitting probe to price the frame: {'; '.join(fit_problems(row))}"]
    fit_problems(row)
    facts, usable = row.get("round") or {}, WINDOW - REPLY_FLOOR
    rescue, counts, passes = facts.get("rescue_count"), facts.get("counts") or [], facts.get("passes") or []
    if (row.get("work_moved") and not row.get("memory_parts_missing") and rescue is not None and rescue <= usable
            and len(counts) > 1 and counts[0] > usable and passes[:1] == ["task_input_by_source"]
            and not reply_problems(row) and row.get("index_form") == "whole"
            and REPLY_FLOOR < row["max_tokens"] == min(row.get("reply_ceiling") or 0, WINDOW - row["W"])):
        return []
    return [f"band/{model}: memory {row.get('memory_expected')} over this frame's M(W) {row.get('M_measured')}: the "
            f"plan's exact count of its minimum view ({rescue}) should admit it within {usable} and its send, refused "
            f"with the round's lines, move the work to its source in the view walked for it (r12, r13); counts "
            f"{counts}, passes {passes}, refused {row.get('refused')}, work moved {row.get('work_moved')}, memory parts "
            f"missing {row.get('memory_parts_missing')}, index {row.get('index_form')}, max_tokens "
            f"{row.get('max_tokens')} (above {REPLY_FLOOR}: the {WINDOW - (row.get('W') or 0)} the window leaves, up to "
            f"the route's ceiling {row.get('reply_ceiling')})"
            f"{''.join('; ' + e for e in reply_problems(row)) if row.get('W') else ''} (if the band moved, re-place "
            f"BAND_MARGIN)"]


def round_facts(start):
    """A start's first round: exact counts (more than one: a refusal before dispatch, then the passes' retry)."""
    facts = dict(start.get("round") or {})
    prepared = next(iter(start.get("prepared", {}).values()), {})
    counts = facts.get("counts") or []
    facts.update(first_count=counts[0] if counts else None, refused_first=len(counts) > 1 or not facts.get("sent"),
                 W=prepared.get("input_tokens"), max_tokens=prepared.get("max_tokens"),
                 text_count_calls=len(facts.get("text_counts") or []))  # the vocabulary counts, apart from the request's
    return {**facts, **({"reply_room": WINDOW - facts["W"]} if facts["W"] is not None else {})}


def run_profile(label, counters, text, instruction, *, sizes, present=True, grow=False, again=False, dump=None):
    """Each model's profile in its own isolated installation; ``again``: a second start on it after the first."""
    from ouroboros.test_environment import isolated_environment

    blocked = []

    def no_connect(*_args, **_kwargs):
        blocked.append(True)
        raise OSError("the reference profile is offline")

    rows = {}
    for model, (count, tokens) in counters.items():
        with tempfile.TemporaryDirectory(prefix=f"nano-reference-{label}-{model}-") as scratch:
            isolated = isolated_environment(Path(scratch), ROOT)
            with (patch.dict(os.environ, isolated, clear=True), patch.object(socket.socket, "connect", no_connect),
                  patch.object(socket.socket, "connect_ex", no_connect)):
                try:
                    start = capture_start(text, model, count, {"instruction": instruction}, present=present,
                                          sizes=sizes, tokens=tokens)
                    row = decompose(count, tokens, start, model, text, grow=grow, dump=dump and dump / f"{model}.txt")
                    if not start.get("refused"):
                        row.update(round=round_facts(start), extension_tools=len(start["extension_tools"]))
                    if again and (start.get("prepared") or {}).get(model, {}).get("messages"):  # read as the first
                        second = capture_start(text, model, count, {"instruction": instruction}, present=present,
                                               sizes=sizes, installed=start, tokens=tokens)
                        row["second"] = {**decompose(count, tokens, second, model, text), **round_facts(second)}
                    if blocked:
                        raise ValueError("reference profile tried to connect while assembling its request")
                finally:
                    release_profile(scratch)
                rows[model] = row
    return rows


def second_problems(row):
    """(е) A second start on the installation plans with what the first one's send taught: one exact count, no cold
    recount, and its sent request holds the work and the six memory parts whole, as the first's (r6)."""
    second = row.get("second")
    if second is None:
        return []
    if not second.get("sent"):
        return [f"the second start sent nothing: {e}" for e in fit_problems({"refused": "not_sent", **second})]
    counts, errors = second.get("counts") or [], []
    if second["sent"] != 1:
        errors.append(f"the second start sent {second['sent']} requests; exactly one was expected")
    if len(counts) != 1 or second.get("plan_counts", 0) != 0 or any(second.get(key) is not None for key in (
            "cold_count", "rescue_count", "whole_probe_count")):
        errors.append(f"the second start counted {counts} at send after a cold count of {second.get('cold_count')} and a "
                      f"rescue count of {second.get('rescue_count')} (whole-offer count {second.get('whole_probe_count')}, "
                      f"{second.get('plan_counts', 0)} planning counts): one exact count of what it sends was expected, "
                      "nothing counted before it")
    return errors + [f"the second start: {e}" for e in fit_problems(second)]


def fill_to_limit(counters, text, instruction, model, *, over=0, probe=None, probe_lines=60, sizes=mature_sizes,
                  part="identity", baseline=None):
    """A profile at the limit: lines of ``part`` (identity, or the mark of ``marked_sizes``) whose outline-form
    memory sits in MATURE_BAND under M_test = min(PROMISED_M, M(W) of the base's frame: the Body Map yields under
    pressure), or ``over`` above that M(W) for the negative control. The base that prices the frame and the other
    producers is one fitting probe — or, for the negative control with ``baseline``, the at-limit profile already
    measured, grown from its own ``{part}_lines``: the probe's smaller profile carries a fuller Body Map, a larger
    frame and so a smaller M(W) than the yielded frame the control's seeded profile runs with, and a target priced
    on it fits whole beside that frame (11.12: Qwen 23 585 sent under its own M(W) 24 187, both models red on a
    control that overflowed nothing). ``part`` alone then grows by its own exact count; a base that does not fit
    is the result."""
    from ouroboros.memory_view_legacy import indented

    _count, tokens = counters[model]
    from_baseline = bool(over and baseline is not None and baseline.get(f"{part}_lines")
                         and baseline.get("F") is not None and baseline.get("memory_outline") is not None)
    base = baseline if from_baseline else probe or run_profile(
        f"{model}-{part}-probe", {model: counters[model]}, text, instruction, sizes=sizes(probe_lines))[model]
    base_lines = baseline[f"{part}_lines"] if from_baseline else probe_lines
    facts = {key: base.get(key) for key in PROBE_FACTS if base.get(key) is not None}
    if base.get("refused") or base.get("F") is None:
        return dict(base), None, {"probe": facts, "probe_lines": probe_lines, "row": base}

    def grown(lines):  # a mark's lines stand indented under its entry
        text = abracadabra(f"Nano {part}", lines)
        return tokens(indented(text) if part == "mark" else text)

    limit = memory_limit(WINDOW, base["F"])
    tested = min(PROMISED_M, limit)  # M_test: the promise, or less beside a frame larger than 36 808 (r5)
    rest = base["memory_outline"] - grown(base_lines)
    goal = limit + over if over else tested - MATURE_BAND // 2
    lines = base_lines
    while rest + grown(lines + 1) <= goal or (over and rest + grown(lines) < goal):
        lines += 1
    row = run_profile(f"{model}-{part}-{lines}", {model: counters[model]}, text, instruction, sizes=sizes(lines),
                      again=not over)[model]
    measured = limit if row.get("F") is None else memory_limit(WINDOW, row["F"])
    row.update({f"{part}_lines": lines, "memory_expected": rest + grown(lines), "M_measured": measured,
                "M_promised": PROMISED_M, "M_test": tested, "target": limit + over if over else tested})
    which = "baseline" if from_baseline else "probe"
    return row, lines, {which: facts, f"{which}_lines": base_lines, f"{which}_M": limit, "row": base}


def limit_problems(row, lines, model, label):
    """A profile at M_test fits like any start, folds its index to the outline and lands in MATURE_BAND under it."""
    if lines is None:
        return [f"{label}/{model}: no fitting probe to price the frame: {'; '.join(fit_problems(row))}"]
    errors = [f"{label}/{model}: {e}" for e in fit_problems(row, outline_required=True)]
    if row.get("memory") is not None and not row["target"] - MATURE_BAND <= row["memory"] <= row["target"]:
        errors.append(f"{label}/{model}: memory {row['memory']} did not land within {MATURE_BAND} under M_test="
                      f"{row['target']} (promised {PROMISED_M}, this frame's M={row['M_measured']})")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, help="directory holding the pinned reference inputs")
    parser.add_argument("--fetch", action="store_true", help="GET missing pinned public inputs; default is offline")
    parser.add_argument("--negative-control", choices=("growth", "overflow"), help="prove the lane fails: grow "
                        "SYSTEM past its allowance, or judge the over-limit memory as an ordinary profile")
    parser.add_argument("--dump", type=Path, help="an existing directory: the fresh F each tokenizer counts, as text")
    args = parser.parse_args()
    try:
        counters = {}
        for label, (repo, revision, bos, pins) in MODELS.items():
            assets = {name: read_pin(args.cache / label / name, pin,
                                     f"https://huggingface.co/{repo}/resolve/{revision}/{name}", args.fetch)
                      for name, pin in pins.items()}
            counters[label] = reference_counter(assets, bos)
        raw = read_pin(args.cache / ANTI_SLOP, SKILL_PIN,
                       f"https://raw.githubusercontent.com/razzant/OuroborosHub/{HUB_REVISION}/skills/anti-slop/SKILL.md",
                       args.fetch)
        from ouroboros.context_budget import NANO_MIN_HEADROOM_TOKENS, _reply_floor
        from ouroboros.utils import get_git_info

        if NANO_MIN_HEADROOM_TOKENS != REPLY_FLOOR or _reply_floor(65_536, True)[1] != REPLY_FLOOR:
            raise ValueError("the shipped Nano reply floor differs from this lane's R")
        instruction = reference_instruction(raw)
        text = working_text(counters, work_floor(WINDOW))
        grow = args.negative_control == "growth"
        report = {"window": WINDOW, "reply_floor": REPLY_FLOOR, "work_floor": work_floor(WINDOW),
                  "memory_choice": MEMORY_CHOICE, "frame_limit": FRAME_LIMIT, "promised_memory": PROMISED_M,
                  "frame_reference": FRAME_REFERENCE, "frame_tolerance": FRAME_TOLERANCE,
                  "governance_baseline": GOVERNANCE_BASELINE, "governance_limit": GOVERNANCE_LIMIT,
                  "models": {name: {"repo": repo, "revision": revision,
                                    "asset_sha256": {asset: pin[1] for asset, pin in pins.items()}}
                             for name, (repo, revision, _, pins) in MODELS.items()},
                  "anti_slop_hub_revision": HUB_REVISION, "reference_dependencies": REFERENCE_DEPS,
                  "commit": get_git_info(ROOT)[1], "work_sha256": sha(text.encode()), "profiles": {}}
        errors = []
        fresh = report["profiles"]["fresh"] = run_profile("fresh", counters, text, instruction, sizes={}, again=True,
                                                          dump=args.dump)
        for model, row in fresh.items():
            errors += [f"fresh/{model}: {e}" for e in
                       fit_problems(row) + second_problems(row) + frame_ratchet_problems(row, model)]
        notes = report["notes"] = []

        def at_limit(label, model, **kwargs):  # a profile at its limit, the search beside it in the report
            row, lines, search = fill_to_limit(counters, text, instruction, model, **kwargs)
            probe, row["search"] = search.pop("row"), search
            report["profiles"].setdefault(label, {})[model] = row
            return row, lines, probe

        for model in counters:
            mature, lines, probe = at_limit("mature", model)
            errors += limit_problems(mature, lines, model, "mature")
            errors += [f"mature/{model}: {e}" for e in second_problems(mature)]
            notes += filter(None, [limit_note("mature", model, mature)])
            if lines is not None:
                framed = mature if mature.get("F") is not None else probe
                if grow:  # the same start with SYSTEM grown past its allowance, priced the same way
                    framed = run_profile(f"{model}-growth", {model: counters[model]}, text, instruction,
                                         sizes=mature_sizes(mature["search"]["probe_lines"]), grow=True)[model]
                    mature["growth_control"] = {key: framed.get(key) for key in ("F", "governance", "governance_parts")}
                if framed.get("governance") is not None:
                    errors += [f"mature/{model}: {e}" for e in frame_problems(framed, model)]
                # (г) The same profile with its memory over this frame's M(W) loses the guarantee: refused for its size, by
                # its numbers (r6), or its work moved to a source (r11); any other refusal stops the lane (exit 2). The
                # control grows from the mature profile's own measured frame and lines, never the probe's: the probe's
                # smaller profile holds a fuller Body Map, a smaller M(W) than the yielded frame the control seeds
                # (11.12: both controls fit whole, Qwen 23 585 under its own M(W) 24 187); a mature profile that
                # measured nothing falls back to the probe. The band keeps its probe: its margin is the round's own
                # lines, not a frame's.
                overflow = at_limit("overflow", model, over=OVERFLOW_MARGIN, probe=probe,
                                    baseline=mature if mature.get("F") is not None
                                    and mature.get("memory_outline") is not None else None)[0]
                problems = fit_problems(overflow)
                if args.negative_control == "overflow":
                    errors += [f"overflow/{model}: {e}" for e in problems]
                else:
                    errors += [f"overflow/{model}: {e}" for e in overflow_problems(overflow, problems)]
            # (д) The promised memory in an active mark beside the room's chronicle: a cold count must see the room.
            # Its frame holds the chronicle, so the governance ratchet stays the mature profile's.
            marked, lines, marked_probe = at_limit("marked", model, sizes=marked_sizes, part="mark")
            errors += limit_problems(marked, lines, model, "marked")
            errors += [f"marked/{model}: {e}" for e in second_problems(marked)]
            notes += filter(None, [limit_note("marked", model, marked)])
            # (е) r12: the same mark BAND_MARGIN over its M(W), inside the round's own lines: the work moves at the send.
            band, lines, _probe = at_limit("band", model, sizes=marked_sizes, part="mark", over=BAND_MARGIN,
                                           probe=marked_probe)
            errors += band_problems(band, lines, model)
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
        if notes:
            print("Nano capacity lane notes:\n- " + "\n- ".join(notes), file=sys.stderr)
        if errors:
            print("Nano capacity lane failed:\n- " + "\n- ".join(errors), file=sys.stderr)
            return 1
        return 0
    except (ImportError, IndexError, KeyError, OSError, TypeError, ValueError) as exc:
        print(f"Nano capacity lane unavailable: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
