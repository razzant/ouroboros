#!/usr/bin/env python3
"""Nano capacity lane: count the ordinary Nano start with pinned HF tokenizers, without generation.

The owner chose (15–16.11, 28.11) that the minimum Nano view fits the main model's window by construction:
synthetic gibberish memory, two tokenizers, a failing check when SYSTEM or BIBLE outgrow their allowance, memory
up to M(W) = W - R - K(W) - F - X with work K(W) = max(15000, ceil(3W/16)) and the reply floor R = 8192.

This instrument builds a queued Web Main start with the real context capture and the shipped start planner
(its own estimates and density; nothing here chooses forms), prepares the local candidate the local lane would
send, and counts it with each pinned public tokenizer and chat template. Exact spans of the prepared candidate are
ablated to price the frame F (no memory, no work), the memory S and the work, once each seeded producer is found
whole in it (the knowledge index as its outline). Every profile is a fresh install's: its default-on built-ins
installed and turned on by their own installer. Profiles: fresh memory; mature gibberish (Cyrillic, Latin, JSON)
just under the promised M = W - R - K(W) - 36 808 (20 000 at 80 000), where the knowledge index must yield to its
outline; the same memory held in an active mark beside the room's chronicle; and memory over this frame's measured
M(W), a negative control the lane must see as a start that does not fit. It neither connects to a model nor
qualifies any serving tokenizer or window; the report holds numbers and hashes, never prompt text. The pinned
public anti-slop text is installed as an enabled, reviewed Hub skill of the synthetic profile, so the product
draws its card and body: a count-only fixture, never run.

Pinned inputs: MODELS (tokenizer and chat template of each model at a revision, by size and SHA-256) and the Hub
anti-slop file (SKILL_PIN); --fetch retrieves a missing or mismatched one, retrying once. CI installs the wheels of
scripts/nano_reference_requirements.txt, hash-pinned for Linux x86_64 and Python 3.10 only. Locally, on any system,
the same versions unhashed: `pip install --no-deps --target W tokenizers==0.23.3 jinja2==3.1.6 markupsafe==3.0.3`,
then `PYTHONPATH=W python scripts/nano_reference_capacity.py --cache DIR --fetch` (REFERENCE_DEPS checks them).
Exit 0: every check holds; 1: a check failed (what Nano would lose is named); 2: the instrument could not run.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import socket
import sys
import tempfile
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
        "chat_template.jinja": (7_756, "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"),
    }),
    "gemma4": ("unsloth/gemma-4-12b-it", "55cdba0740a9765956f49501f689a66b098feda3", "<bos>", {
        "tokenizer.json": (32_169_626, "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"),
        "chat_template.jinja": (18_924, "845f1ee48e39fc942fe190da9df6a1c5db229e17a96ea08966ad1c9274e73d1b"),
    }),
}
REFERENCE_DEPS = {"tokenizers": "0.23.3", "jinja2": "3.1.6", "markupsafe": "3.0.3"}
WINDOW = 80_000
REPLY_FLOOR = 8_192  # context_budget.NANO_MIN_HEADROOM_TOKENS; asserted at run time
MEMORY_CHOICE = 20_000  # owner 16.11: "Память до 20 тысяч, работе не меньше 15"
# SYSTEM, BIBLE and the two book maps of the Nano frame at the memory limit, measured by sequential prefix ablation.
# Fixed references, not recalibrated per change: growth beyond 5 % costs Nano its guarantee. Qwen's is #4432's
# (limit 18 871, council 28.11); Gemma's is the same text in Gemma tokens, scaled by what both counted for the
# same governance bytes at this lane's first base b0641b5b (18 524 / 18 146).
GOVERNANCE_BASELINE = {"qwen35": 17_972, "gemma4": 18_346}
GOVERNANCE_LIMIT = {model: (base * 105 + 99) // 100 for model, base in GOVERNANCE_BASELINE.items()}
GOVERNANCE_PARTS = ("system", "bible", "architecture_map", "development_map")
MEMORY_PARTS = ("identity", "scratchpad", "shared_understanding", "marks", "owner_rules", "knowledge_index")
# How close under the promised M the mature profiles land, and how far over this frame's M(W) the negative control starts.
MATURE_BAND = 600
OVERFLOW_MARGIN = 1_500
WORK_MARGIN = 32
WHEN = dt.datetime(2026, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
PORT, PID = 8767, 31


def work_floor(window: int) -> int:
    """K(W): the work a root keeps whole, three quarters of its two eighths and never under 15 000 (council 28.11)."""
    return max(15_000, -(-3 * window // 16))


def memory_limit(window: int, frame: int, extra: int = 0) -> int:
    """M(W) = W - R - K(W) - F - X."""
    return window - REPLY_FLOOR - work_floor(window) - frame - extra


FRAME_LIMIT = WINDOW - REPLY_FLOOR - work_floor(WINDOW) - MEMORY_CHOICE  # 36 808: the frame that leaves 20 000
PROMISED_M = memory_limit(WINDOW, FRAME_LIMIT)  # 20 000: the memory promised beside a frame at its allowance


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_pin(path, pin, url, fetch, *, attempts=2):
    """The pinned bytes of ``path``; with ``fetch``, a missing or mismatched file is downloaded, retrying once."""
    size, digest = pin
    data = None
    if path.exists():
        with path.open("rb") as source:
            data = source.read(size + 1)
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
    """``count(messages, tools)``: the pinned template's prompt with the pinned tokenizer, no special tokens added."""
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

    def count(messages, tools):
        prompt = template.render(messages=messages, tools=tools or None, add_generation_prompt=True,
                                 enable_thinking=False, bos_token=bos, eos_token="")
        return tokens(prompt)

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


def install_default_builtins(drive):
    """This host's default-on built-ins, as a new install's starter gets them: ``install_builtin_skill`` asking to
    turn on when ready, then the ordinary turn-on (its review, grant, conflict and dependency checks and the switch
    it writes). Only their extension processes are not started, so no card names a tool a running one registers."""
    from ouroboros import skill_lifecycle_actions
    from ouroboros.skill_builtin import default_on_names, install_builtin_skill

    seed, drive = ROOT / "skills", Path(drive)
    names = default_on_names(seed)
    with patch.object(skill_lifecycle_actions, "_reconcile", lambda *_args, **_kwargs: {"action": None}):
        for name in names:
            installed = install_builtin_skill(name, drive_root=drive, seed_dir=seed, turn_on_when_ready=True,
                                              installed_by="owner", reason="starter skills")
            turned = skill_lifecycle_actions.reconcile_turn_on_when_ready(drive, name, repo_path="")
            if not installed.get("ok") or not turned.get("enabled"):
                raise ValueError(f"default-on built-in {name} did not install and turn on: "
                                 f"{installed.get('error') or turned}")
    return names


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
        topic = f"nano-fixture-note-{i:02d}"
        note(topic, f"# Nano fixture note {i:02d}\n\nSynthetic note body.", summary=abracadabra(f"Nano summary {i:02d}", 2)
             .replace("\n", " "))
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
    shown = [span for span in marks if span and span in observed["room"]]  # the planner renders several levels
    if shown:
        if len(shown) != 1 or observed["room"].count(shown[0]) != 1:
            raise ValueError("ambiguous marks in the selected room")
        spans["marks"] = shown[0]
    return {name: text for name, text in spans.items() if text}


def capture_start(text, model, count, source, *, present, sizes):
    """Build one ordinary Nano start on a fresh synthetic profile served by ``model`` and prepare its local candidate.

    The tokenizer serves the whole start, as one installation's model does: a cold start counts its uncut request
    on the instance (``context_measurement.cold_start_witness``), so each model plans on its own profile and evidence."""
    from ouroboros import config, context, context_fit, context_health, local_model, memory_view, send_clock
    from ouroboros import usage_accounting as ua
    from ouroboros.agent import Env
    from ouroboros.client_surface import normalize_client_surface
    from ouroboros.context_budget import OWNER_NANO_TARGET_TOKENS, LocalContextTooLargeError
    from ouroboros.context_fit import MinimumViewUnfit
    from ouroboros.llm import LLMClient
    from ouroboros.local_model_server import input_fingerprint
    from ouroboros.loop_llm_call import MAIN_LOOP_MAX_TOKENS
    from ouroboros.memory import Memory
    from ouroboros.physical_attempt_context import PhysicalAttemptContext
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
    builtins = install_default_builtins(drive)
    if present:
        install_instruction(drive, source["instruction"])
    seeded = seed_memory(memory, sizes) if sizes else {}
    rules = abracadabra("Nano rules", sizes["rules"]) if sizes else ""
    if rules:
        seeded["owner_rules"] = rules
    snapshot = load_queue_document(drive)
    router = SimpleNamespace(DRIVE_ROOT=drive, RUNNING={}, PENDING=[])
    roots = RootSnapshot(gap="queue_snapshot_unreadable") if snapshot.get("_snapshot_invalid") else addressable_roots(router)
    surface = normalize_client_surface({"ua": "Synthetic Web Main sizing probe", "pywebview": False,
        "narrow_layout": False, "coarse_pointer": False, "viewport": {"w": 1440, "h": 900},
        "interface_size": 100, "device_pixel_ratio": 1, "captured_at": WHEN.isoformat(), "timezone": "UTC"})
    metadata = _decision_turn_metadata(router, 1, "nano-reference", {"source": "web", "origin_suppressed": True,
        "client_surface": {**surface, "received_at": WHEN.isoformat()}}, roots, decided_project_id="")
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
    serving = {"context_window": WINDOW, "confirmed": True, "process_id": PID, "port": PORT,
               "source": "published_server_arguments"}
    def measure_input(payload, *, expected_port=None):
        if expected_port != PORT:
            raise ValueError("reference count escaped its synthetic local binding")
        size = count(payload["messages"], payload.get("tools"))
        return {**serving, "supported": True, "input_is_exact": True, "input_tokens": size,
                "native_input_sha256": input_fingerprint(payload), "output_limit_enforced": True,
                "reasoning_included_in_limit": True}

    manager = SimpleNamespace(serving_context_evidence=lambda **_kw: serving, measure_prepared_input=measure_input)
    evidence = SimpleNamespace(route_fp="nano-reference", status="confirmed", stale=False, window_tokens=WINDOW,
                               source="published_server_arguments", window_instance_id=str(PID), provider="local")
    route = {"model": "local-model", "provider": "local", "use_local": True, "model_role": "main"}
    observed = {"marks": set()}
    capture = context_fit.capture_system_projection
    render_marks = memory_view._marks_text

    def track(core, governance, story, room, mode, addressed, receipts, whole, **kwargs):
        system, facts = capture(core, governance, story, room, mode, addressed, receipts, whole, **kwargs)
        if mode == "nano":
            observed.update(core=core, governance=governance, addressed=dict(addressed), story=story, room=room,
                            system="\n\n".join(block["text"] for block in system if block.get("type") == "text"))
        return system, facts

    def remember_marks(*args, **kwargs):
        span = render_marks(*args, **kwargs)
        observed["marks"].add(span)
        return span

    physical = PhysicalAttemptContext(profile="owner_nano", rendered_mode="nano", measurement_basis="cold_estimate",
        route_fp="nano-reference", round_id="nano-reference:round:1", target_total_tokens=OWNER_NANO_TARGET_TOKENS,
        capacity_total_tokens=WINDOW, context_target_miss=False, automatic_pass_used=False)
    results = {"names": names, "seeded": seeded, "rules": rules, "present": present, "builtins": builtins}
    with (patch.object(config, "DATA_DIR", drive),
          patch.object(context, "utc_now_iso", return_value=WHEN.isoformat()),
          patch("ouroboros.memory.utc_now_iso", return_value=WHEN.isoformat()),
          patch.object(send_clock, "_now", return_value=WHEN),
          patch.object(local_model, "local_dispatch_port", return_value=PORT),
          patch.object(local_model, "get_manager", return_value=manager),
          patch.object(LLMClient, "_get_local_client", side_effect=ValueError("generation forbidden")),
          patch.object(context_fit, "capture_system_projection", track),
          patch.object(memory_view, "_marks_text", remember_marks),
          # A fixed process-health observation: another installation's server on this machine changes no count.
          patch.object(context_health, "_stray_server_note", lambda *_args: ""),
          patch.dict(os.environ, {OWNER_RULES_KEY: rules})):
        observed["owner_rules"] = owner_rules_section()
        try:
            plan = context.build_context_fit_plan(env, memory, task, preferred_mode="nano", ctx=ctx,
                                                  tool_registry=registry, tool_schemas=tools,
                                                  route_resolver=lambda *_a, **_kw: (route, evidence))
        except MinimumViewUnfit as unfit:
            return {**results, "refused": f"start_refused: {type(unfit).__name__}",
                    "refusal": {"estimated_input": unfit.estimated_input_tokens, "reserve": unfit.response_reserve_tokens,
                                "window": unfit.window_tokens, "deficit": unfit.deficit_tokens}}
        if plan.initial_mode != "nano" or "core" not in observed:
            raise ValueError(f"the start did not select and render Nano ({plan.initial_mode!r})")
        rows = plan.messages_for("nano")
        if "\n\n".join(block["text"] for block in rows[0]["content"] if block.get("type") == "text") != observed["system"]:
            raise ValueError("the planner's Nano rows differ from its captured Nano projection")
        cards = (observed["system"].count("\n- anti-slop (instruction"), observed["system"].count("### anti-slop (version"))
        if cards != ((1, 1) if present else (0, 0)):
            raise ValueError(f"the instruction's catalog card and always-on body rendered {cards} times")
        results.update(plan=plan, observed=observed, prepared={})
        with ua.bind_physical_attempt_context(physical), send_clock.MainSendClock(send_clock.SendClockPolicy("UTC")).bound():
            try:
                target, candidate = LLMClient(api_key="unused")._prepared_local_candidate(
                    rows, tools, MAIN_LOOP_MAX_TOKENS, "auto", None, "", queued=False,
                    base_url=f"http://127.0.0.1:{PORT}/v1")
            except LocalContextTooLargeError as refused:
                facts = refused.refused_candidate or {}
                results["prepared"][model] = {"refused": "exact_reply_shortfall",
                                              "input_tokens": facts.get("input_tokens"), "messages": None}
                return results
        measured = target.get("local_input_measurement") or {}
        if not measured.get("input_is_exact"):
            raise ValueError("the local lane did not count the prepared candidate exactly")
        results["prepared"][model] = {"messages": candidate["messages"], "tools": candidate.get("tools") or [],
                                      "input_tokens": measured["input_tokens"], "max_tokens": candidate.get("max_tokens")}
    return results


def governance_parts(observed):
    """SYSTEM, BIBLE and the book maps as the Nano frame renders them, in their prefix order."""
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
    return total, part_tokens


def decompose(count, tokens, start, model, text, *, grow=False):
    """Exact counts of the prepared candidate and its ablations: W, W0 (no work), WB (no memory), F (neither)."""
    prepared = start["prepared"][model]
    if prepared.get("refused"):
        return {"refused": prepared["refused"], "W": prepared.get("input_tokens")}
    rows, tools = prepared["messages"], prepared["tools"]
    if count(rows, tools) != prepared["input_tokens"]:
        raise ValueError("the local lane's exact count differs from the reference count of the same candidate")
    observed = start["observed"]
    spans = memory_spans(observed)
    system_index = next(i for i, row in enumerate(rows) if row["role"] == "system")
    missing = missing_parts(start["seeded"], rows[system_index]["content"])  # before their size is believed
    w = prepared["input_tokens"]
    if not any(row["role"] == "user" and text in row["content"] for row in rows):  # the planner gave the work a source
        return {"W": w, "work": 0, "work_moved": True, "memory_parts_missing": missing, "reply_room": WINDOW - w,
                "request_sha256": sha(json.dumps(rows, ensure_ascii=False).encode())}
    wb = rows
    for name in MEMORY_PARTS:
        if name in spans:
            wb, _ = remove_span(wb, spans[name], role="system", index=system_index)
    w0, work_index = remove_span(rows, text, role="user")
    b0, _ = remove_span(wb, text, role="user")
    if work_index == len(rows) - 1:
        raise ValueError("the work ablation would remove the clock row")
    if rows[-1]["role"] != "user" or not rows[-1]["content"].startswith("[") or text in rows[-1]["content"]:
        raise ValueError("the prepared candidate does not end with one stamped clock row")
    w_work, w_memory = count(w0, tools), count(wb, tools)
    frame, parts = measure_governance(count, b0, tools, governance_parts(observed), grow=grow)
    sections = {part.section_id: part for part in observed["core"].dynamic_head_sections}
    index = sections.get("knowledge_index")
    index_form = "absent" if index is None else "outline" if "knowledge_index" in observed["addressed"] else "whole"
    memory = w - w_memory
    # S counts the index in its outline form (council 28.11, item 2): a whole index is its outline plus what it adds.
    outline = memory if index_form != "whole" else memory - tokens(spans["knowledge_index"]) + tokens(index_outline(observed))
    projection = start["plan"].nano_projection
    return {"W": w, "work": w - w_work, "memory": memory, "memory_outline": outline, "F": frame,
            "memory_parts_missing": missing,
            "governance": sum(parts.values()), "governance_parts": parts, "reply_room": WINDOW - w,
            "max_tokens": prepared["max_tokens"], "index_form": index_form,
            "index_whole_tokens": tokens(index.full_text) if index is not None else 0,
            "memory_part_tokens": {name: tokens(spans[name]) for name in MEMORY_PARTS if name in spans},
            "planner_estimate": projection.estimated_tokens, "planner_calibrated": projection.calibrated_tokens,
            "tool_schemas": len(tools), "request_sha256": sha(json.dumps(rows, ensure_ascii=False).encode())}


def index_outline(observed):
    """The outline the planner would show for the captured index: its operative view and retained reader."""
    from ouroboros.section_floor import predicted_section, relocated_text

    core = observed["core"]
    index = next(part for part in core.dynamic_head_sections if part.section_id == "knowledge_index")
    reader = predicted_section(index, root=core.section_root, task_id=core.section_task_id)["reader"]
    return relocated_text(index, reader, start_room=True)


def frame_problems(row, model, *, ratchet=True):
    """(а) The frame and its governance: growth beyond the allowance costs Nano its 20 000 of memory."""
    errors, limit = [], GOVERNANCE_LIMIT[model]
    if ratchet and row["governance"] > limit:
        errors.append(f"SYSTEM, BIBLE and book maps exceed their allowance: {row['governance']} > {limit} tokens; "
                      f"Nano loses its guarantee of {MEMORY_CHOICE} memory tokens at {WINDOW}")
    reserve = max(0, limit - row["governance"]) if ratchet else 0
    if row["F"] + reserve > FRAME_LIMIT:
        errors.append(f"frame F plus the unspent governance allowance exceeds {FRAME_LIMIT}: {row['F']} + {reserve}; "
                      f"Nano would keep less than {MEMORY_CHOICE} memory tokens at {WINDOW}")
    return errors


def fit_problems(row, *, outline_required=False):
    """(б, в) The start keeps its seeded memory and the work whole and its reply floor, letting the index yield first."""
    if row.get("refused"):
        numbers = row.get("refusal") or {"exact input": row.get("W")}
        return [f"the start does not fit: {row['refused']} ({', '.join(f'{k} {v}' for k, v in numbers.items())})"]
    errors = []
    if row.get("memory_parts_missing"):
        errors.append(f"memory parts not whole in the start: {', '.join(row['memory_parts_missing'])}; "
                      f"Nano would lose them")
    if row.get("work_moved"):
        return [*errors, f"the start moved the work to a source instead of keeping {work_floor(WINDOW)} of it whole "
                         f"(exact input {row['W']})"]
    if row["work"] < work_floor(WINDOW):
        errors.append(f"work kept whole is under {work_floor(WINDOW)}: {row['work']}")
    if row["W"] + REPLY_FLOOR > WINDOW:
        errors.append(f"input plus the reply floor exceeds the window: {row['W']} + {REPLY_FLOOR} > {WINDOW}")
    if outline_required and row["index_form"] != "outline":
        errors.append(f"the knowledge index did not yield to its outline at the memory limit ({row['index_form']})")
    return errors


def run_profile(label, counters, text, instruction, *, sizes, present=True, grow=False):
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
                start = capture_start(text, model, count, {"instruction": instruction}, present=present, sizes=sizes)
                if blocked:
                    raise ValueError("reference profile tried to connect while assembling its request")
                rows[model] = ({"refused": start["refused"], "refusal": start["refusal"]} if start.get("refused")
                               else decompose(count, tokens, start, model, text, grow=grow))
    return rows


PROBE_FACTS = ("refused", "refusal", "F", "memory", "memory_outline", "index_form", "W")


def fill_to_limit(counters, text, instruction, model, *, over=0, probe=None, probe_lines=60, sizes=mature_sizes,
                  part="identity"):
    """A profile at the limit: lines of ``part`` (identity, or the mark of ``marked_sizes``) whose outline-form
    memory S sits in MATURE_BAND under the promised M (PROMISED_M, beside a frame at its allowance), or ``over``
    above the measured M(W) of this frame for the negative control. One fitting probe (``probe``: an earlier one of
    the same profile) prices the frame and the other producers; ``part`` alone then grows, by its own exact count as
    it renders, so the start at that size is judged by the planner's own choice. A probe that does not fit (refused,
    or its work moved to a source) is the result, its facts copied into the search: the report keeps its numbers.

    The measured M(W) uses the probe's frame: the start's optional book maps yield under pressure, so the frame
    beside a mature memory is the one measured, not the fresh start's."""
    from ouroboros.memory_view_legacy import indented

    _count, tokens = counters[model]
    probe = probe or run_profile(f"{model}-{part}-probe", {model: counters[model]}, text, instruction,
                                 sizes=sizes(probe_lines))[model]
    facts = {key: probe.get(key) for key in PROBE_FACTS if probe.get(key) is not None}
    if probe.get("refused") or probe.get("F") is None:
        return dict(probe), None, {"probe": facts, "probe_lines": probe_lines, "row": probe}

    def grown(lines):  # a mark's lines stand indented under its entry
        text = abracadabra(f"Nano {part}", lines)
        return tokens(indented(text) if part == "mark" else text)

    limit = memory_limit(WINDOW, probe["F"])
    rest = probe["memory_outline"] - grown(probe_lines)
    goal = limit + over if over else PROMISED_M - MATURE_BAND // 2
    lines = probe_lines
    while rest + grown(lines + 1) <= goal or (over and rest + grown(lines) < goal):
        lines += 1
    row = run_profile(f"{model}-{part}-{lines}", {model: counters[model]}, text, instruction, sizes=sizes(lines))[model]
    measured = limit if row.get("F") is None else memory_limit(WINDOW, row["F"])
    row.update({f"{part}_lines": lines, "memory_expected": rest + grown(lines), "M_measured": measured,
                "M_promised": PROMISED_M, "target": limit + over if over else PROMISED_M})
    return row, lines, {"probe": facts, "probe_lines": probe_lines, "probe_M": limit, "row": probe}


def limit_problems(row, lines, model, label):
    """A profile at the promised M fits like any start, folds its index to the outline and lands in MATURE_BAND
    under it."""
    if lines is None:
        return [f"{label}/{model}: no fitting probe to price the frame: {'; '.join(fit_problems(row))}"]
    errors = [f"{label}/{model}: {e}" for e in fit_problems(row, outline_required=True)]
    if row.get("memory") is not None and not row["target"] - MATURE_BAND <= row["memory"] <= row["target"]:
        errors.append(f"{label}/{model}: memory {row['memory']} did not land within {MATURE_BAND} under the promised "
                      f"M={row['target']} (this frame's M={row['M_measured']})")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, help="directory holding the pinned reference inputs")
    parser.add_argument("--fetch", action="store_true", help="GET missing pinned public inputs; default is offline")
    parser.add_argument("--negative-control", choices=("growth", "overflow"),
                        help="prove the lane fails: grow SYSTEM past its allowance, or judge the over-limit "
                             "memory as an ordinary profile")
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

        if NANO_MIN_HEADROOM_TOKENS != REPLY_FLOOR or _reply_floor(65_536, True)[1] != REPLY_FLOOR:
            raise ValueError("the shipped Nano reply floor differs from this lane's R")
        instruction = reference_instruction(raw)
        text = working_text(counters, work_floor(WINDOW))
        grow = args.negative_control == "growth"
        report = {"window": WINDOW, "reply_floor": REPLY_FLOOR, "work_floor": work_floor(WINDOW),
                  "memory_choice": MEMORY_CHOICE, "frame_limit": FRAME_LIMIT, "promised_memory": PROMISED_M,
                  "governance_baseline": GOVERNANCE_BASELINE, "governance_limit": GOVERNANCE_LIMIT,
                  "models": {name: {"repo": repo, "revision": revision,
                                    "asset_sha256": {asset: pin[1] for asset, pin in pins.items()}}
                             for name, (repo, revision, _, pins) in MODELS.items()},
                  "anti_slop_hub_revision": HUB_REVISION, "reference_dependencies": REFERENCE_DEPS,
                  "work_sha256": sha(text.encode()), "profiles": {}}
        errors = []
        fresh = run_profile("fresh", counters, text, instruction, sizes={})
        report["profiles"]["fresh"] = fresh
        for model, row in fresh.items():
            errors += [f"fresh/{model}: {e}" for e in fit_problems(row)]
        for model in counters:
            mature, lines, trials = fill_to_limit(counters, text, instruction, model)
            probe = trials.pop("row")
            mature["search"] = trials
            report["profiles"].setdefault("mature", {})[model] = mature
            errors += limit_problems(mature, lines, model, "mature")
            if lines is not None:
                framed = mature if mature.get("F") is not None else probe
                if grow:  # the same start with SYSTEM grown past its allowance, priced the same way
                    framed = run_profile(f"{model}-growth", {model: counters[model]}, text, instruction,
                                         sizes=mature_sizes(trials["probe_lines"]), grow=True)[model]
                    mature["growth_control"] = {key: framed.get(key) for key in ("F", "governance", "governance_parts")}
                if framed.get("governance") is not None:
                    errors += [f"mature/{model}: {e}" for e in frame_problems(framed, model)]
                # (г) The same profile with its memory over this frame's M(W): its start must not fit, and the lane sees it.
                overflow, _, search = fill_to_limit(counters, text, instruction, model, over=OVERFLOW_MARGIN,
                                                    probe=probe)
                search.pop("row")
                overflow["search"] = search
                report["profiles"].setdefault("overflow", {})[model] = overflow
                problems = fit_problems(overflow)
                if args.negative_control == "overflow":
                    errors += [f"overflow/{model}: {e}" for e in problems]
                elif not problems:
                    errors.append(f"overflow/{model}: memory over M(W) still started; the lane cannot see an overflow")
            # (д) The promised memory in an active mark beside the room's chronicle: a cold count must see the room.
            # Its frame holds the chronicle, so the governance ratchet stays the mature profile's.
            marked, lines, search = fill_to_limit(counters, text, instruction, model, sizes=marked_sizes, part="mark")
            search.pop("row")
            marked["search"] = search
            report["profiles"].setdefault("marked", {})[model] = marked
            errors += limit_problems(marked, lines, model, "marked")
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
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
