"""Skill review — ``skill_review``: may this skill payload run, judged by the Skill Review Checklist?

One subject of the one review machinery (owner, 21.10: 1A). This module composes the subject — the
frozen payload (its manifest and its files at one loader hash) — and the skill brief: the checklist,
the governance the skill layer owes (``governance_context(layer="skill")``), the install origin, what
changed since the last verdict (3A) and the author's rebuttal. The wave itself (the panel, custody,
the paid stamp, $0 reuse, a rejoin, leaving on an addressed message, settlement and the ledger record)
is ``review_change``'s own; its reuse identity takes this brief's instructions, never governance content
(``skill_contract_fingerprint``). ``ouroboros/skill_review.py`` is the lifecycle verb around it: the
deterministic preflight before, the gate's projection (``state/skills/<name>/review.json``), grants
and enablement after. The skill subject is internal to that operation: the model's tool is
``skill_review`` and the owner's is the Skills page; ``review_change`` lists no skill subject.

Every seat answers the one skill question in the common findings-only form (2A): problems only, each
naming one checklist item, a severity and a reason; ``[]`` + NO_FINDINGS is a clean answer, and a seat
that said nothing about an item still counts for what it said. Which items block is the checklist's
rule, not the reviewer's word: the severity policy (``skill_review_status.skill_severity_policy``) is
applied while the answers are parsed, before the verdict is read. A retrieving seat reads the frozen
copy in place (pasted whole when its first send holds it); a packet seat receives the payload inline
when it fits its budget, else the file index and a plain "not delivered" statement — never a chunk.
"""

from __future__ import annotations

import dataclasses
import difflib
import hashlib
import json
import logging
import pathlib
import threading
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from ouroboros import skill_review_packs
from ouroboros.skill_candidate import is_candidate_review
from ouroboros.tools.review_subject import FrozenSubject, ReviewSubjectSpec

log = logging.getLogger(__name__)

SKILL_LAYER = "skill"
SKILL_KIND = "skill"
SKILL_ROOT_KIND = "skill_payload"
SKILL_SURFACE = "skill"
SKILL_CHECKLIST_SECTION = "Skill Review Checklist"
SKILL_USER_TURN = "Review the skill payload against the Skill Review Checklist, as the instructions above describe."
# The closed list of items a finding may name (docs/CHECKLISTS.md, Skill Review Checklist).
SKILL_REVIEW_ITEMS = (
    "manifest_schema", "permissions_honesty", "no_repo_mutation", "path_confinement", "env_allowlist",
    "timeout_and_output_discipline", "extension_namespace_discipline", "widget_module_safety",
    "inject_chat_minimization", "event_subscription_minimization", "companion_process_safety",
    "host_token_handling", "error_handling", "integration_preflight", "bug_hunting",
    "completion_notification", "context_snapshot_discipline", "payload_credentials",
)
MAX_DIFF_LINES_PER_FILE = 400
# The earlier verdict's findings shown in the brief: a bound, and every cut named with the record that keeps the whole.
MAX_PREVIOUS_FINDINGS = 12
MAX_PREVIOUS_REASON_CHARS = 600


# --- Rules --------------------------------------------------------------------------------------

def skill_rubric() -> str:
    """The ``Skill Review Checklist`` section every skill seat receives."""
    from ouroboros.tools.review_checklist import load_checklist_section

    return load_checklist_section(SKILL_CHECKLIST_SECTION)


def skill_rules() -> Dict[str, Any]:
    """The rules a skill wave is judged by, in the checklist facts' own shape: the record's provenance
    (``brief.checklist``), never its reuse identity (``skill_contract_fingerprint``)."""
    from ouroboros.tools.review_checklist import section_fingerprint

    return section_fingerprint(SKILL_CHECKLIST_SECTION)


def skill_contract_fingerprint() -> str:
    """The review contract of a skill wave's reuse identity (``commit_gate.commit_review_contract_fingerprint``
    with this brief's own instruction owners and the skill layer's navigation words): its rules and the skill
    layer's required sources too. Guide bodies, the rubric included, are none of them, and neither is the
    severity policy the parser applies (the checklist's own rule, frozen on each record). A record settled
    before these owners counted keeps its identity and answers no request now. Read under the panel in force."""
    from ouroboros.tools.commit_gate import commit_review_contract_fingerprint

    own, packet, retrieving = skill_contract_words()
    return commit_review_contract_fingerprint(own, packet=packet, retrieving=retrieving, layer=SKILL_LAYER, shape="array")


def skill_contract_words() -> Tuple[list, list, list]:
    """``(every seat, packet, retrieving)``: render the brief over fixed facts for each re-review state, size cut,
    origin, layout, delivery, source address and unchanged-file variant. Guide bodies, authored words, records,
    manifest, inventory and payload are data; include the instructions and governance selectors here."""
    from ouroboros.tools import governance_context as governance
    from ouroboros.tools.review_multi_model import triad_stable_head

    finding = {"severity": "critical", "item": "⟨item⟩", "model": "⟨model⟩", "reason": "⟨reason⟩"}
    changes = [None, {"hash": "⟨hash⟩", "verdict": "⟨verdict⟩", "same_bytes": True, "findings": [finding]},
               {"hash": "⟨hash⟩", "verdict": "⟨verdict⟩", "same_bytes": False, "index_missing": "⟨why⟩"},
               {"hash": "⟨hash⟩", "verdict": "⟨verdict⟩", "same_bytes": False, "index_missing": "", "added": ["⟨path⟩"],
                "modified": [], "removed": [], "diff_unavailable": "⟨why⟩", "diffs": {"⟨path⟩": "⟨diff⟩", "⟨bin⟩": None},
                "findings": [finding], "record_id": "⟨record⟩"}]
    subject = SimpleNamespace(skill="⟨skill⟩", bucket="⟨bucket⟩", tree_sha="⟨hash⟩", checkout="⟨copy⟩", manifest_json="⟨json⟩")
    governing = SimpleNamespace(stable_inline="⟨governance⟩", selected_inline="⟨governance⟩", navigation="⟨navigation⟩")
    briefs = [_brief("⟨rubric⟩", governing, subject, drive_root=None, change=change, goal=words, scope=words,
                     review_rebuttal=words) for change, words in ((None, ""), *((change, "⟨words⟩") for change in changes))]
    origins = [skill_review_packs.install_origin_text({"installed_by": by, "source": {"name": "⟨source⟩", "kind": "⟨kind⟩", "part": "⟨part⟩"},
                                     "basis": basis, "reason": "⟨reason⟩", "task_id": "⟨task⟩"})
               for by in ("ouroboros", "owner") for basis in (*skill_review_packs.INSTALL_TRUST_WORDS, "⟨basis⟩")]
    row = [{"path": "⟨path⟩", "disposition": "⟨disposition⟩", "complete_chars": 1}]
    cuts = [rule.format(count=1, plural="s", where="⟨where⟩", record_id="⟨record⟩") for rule in _REREVIEW_RULES.values()]
    own = [SKILL_CHECKLIST_SECTION, *(text for brief in briefs for text in brief), *cuts, *origins, _CANDIDATE_ORIGIN,
           skill_review_packs.candidate_layout_section({"⟨script⟩": "executable", "⟨dir⟩": "directory"}),
           skill_review_packs.payload_layout_section({"owner_executable_files": [], "empty_directories": []}),
           *governance.SKILL_REQUIRED_CHAPTERS, *(word for path, names in governance.SKILL_CHAPTERS_BY_FACT for word in (path, *names)),
           governance.SKILL_PLUGIN_API_PATH, *governance.SKILL_PLUGIN_API_FACTS,
           governance.SKILL_UI_VALIDATION_PATH, *governance.SKILL_UI_FACTS]
    packet = [SKILL_USER_TURN, triad_stable_head(SKILL_LAYER, ""), _packet_prompt("⟨stable⟩", "⟨body⟩", "⟨dynamic⟩"),
              _PAYLOAD_INLINE.format(content_hash="⟨hash⟩", address="the frozen copy"),
              _PACKET_NOT_DELIVERED.format(content_hash="⟨hash⟩", count=1, chars=1), payload_index((("⟨path⟩", "⟨sha⟩", 1),), "⟨hash⟩")]
    addresses = [address.format(view="⟨view⟩") for address in _ADDRESS.values()]
    retrieving = [_PAYLOAD_POLICY, *(_PAYLOAD_INLINE.format(content_hash="⟨hash⟩", address=address) for address in addresses),
                  *(_PAYLOAD_SOURCES.format(content_hash="⟨hash⟩", address=address, reason=reason) for address in addresses
                    for reason in (_NOT_PASTED["over"].format(measured=2, ceiling=1), _NOT_PASTED["unmeasured"].format(error="⟨error⟩"))),
                  *(_retrieving_task(("⟨head⟩", "⟨tail⟩"), "⟨payload⟩", rows, unchanged, {"⟨ref⟩": 1})
                    for rows in ([], row, [{**row[0], "coverage_basis": "delivered_inline"}])
                    for unchanged in ([], ["⟨path⟩"]))]
    return own, packet, retrieving


def manifest_facts(manifest: Any) -> Dict[str, Any]:
    """What the manifest declares, fields and permissions alike, as the facts the skill governance layer selects its
    chapters and contracts by (context assembly, never a gate)."""
    declares = {name for name in ("env_from_settings", "permissions", "subscribe_events", "companion_processes",
                                  "scheduled_tasks", "contributes") if getattr(manifest, name, None)}
    declares.update(str(item) for item in (getattr(manifest, "permissions", None) or []))
    if getattr(manifest, "ui_tab", None):
        declares.add("ui_tab")
    if getattr(manifest, "plugin_api", None):
        declares.add("plugin_api")
    return {"type": str(getattr(manifest, "type", "") or ""), "declares": sorted(declares)}


def is_module_widget(manifest: Any) -> bool:
    ui_tab = getattr(manifest, "ui_tab", None)
    return bool(getattr(manifest, "is_extension", lambda: False)() and isinstance(ui_tab, dict)
                and str(((ui_tab or {}).get("render") or {}).get("kind") or "") == "module")


# --- The frozen subject -------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class FrozenSkillSubject(FrozenSubject):
    """One skill payload frozen at one loader hash: ``tree_sha`` is the content hash, ``diff_sha`` the
    digest of the manifest, file index and layout, ``checkout`` the retained read-only
    copy the seats read, ``files`` the index (path, sha256, bytes). ``delivery`` is filled by the
    prepare step (per-seat delivery facts) and lands on the record's brief with the lifecycle facts."""

    skill: str = ""
    bucket: str = ""
    files: Tuple[Tuple[str, str, int], ...] = ()
    manifest_json: str = ""
    payload_text: str = dataclasses.field(default="", repr=False, compare=False)
    entries: Tuple[Dict[str, Any], ...] = dataclasses.field(default=(), repr=False, compare=False)
    manifest_facts: Dict[str, Any] = dataclasses.field(default_factory=dict, compare=False)
    severity_policy: Dict[str, str] = dataclasses.field(default_factory=dict, compare=False)
    lifecycle: Dict[str, str] = dataclasses.field(default_factory=dict, compare=False)
    delivery: Dict[str, Any] = dataclasses.field(default_factory=dict, compare=False)
    ceiling_root: str = ""  # the root task whose paid allowance this wave spends; "" = the manual lane
    loaded: Any = dataclasses.field(default=None, repr=False, compare=False)  # the LoadedSkill the subject froze
    candidate: Dict[str, Any] = dataclasses.field(default_factory=dict)
    layout_text: str = dataclasses.field(default="", repr=False)
    payload_layout: Dict[str, Any] = dataclasses.field(default_factory=dict)
    install_notes: Dict[str, str] = dataclasses.field(default_factory=dict, repr=False)

    def extra_subject_facts(self) -> Dict[str, Any]:
        return {"skill": self.skill, "bucket": self.bucket, "content_hash": self.tree_sha,
                "files": {path: sha for path, sha, _size in self.files},
                **({"candidate": self.candidate} if self.candidate else {"payload_layout": self.payload_layout})}

    def record_subject(self) -> Dict[str, Any]:
        return {**super().record_subject(), **self.extra_subject_facts()}

    def brief_facts(self) -> Dict[str, Any]:
        return {"skill": {"name": self.skill, "bucket": self.bucket, "content_hash": self.tree_sha,
                          **dict(self.lifecycle), "delivery": dict(self.delivery)},
                "checklist": {"severity_policy": dict(self.severity_policy)}}


def payload_index(files: Tuple[Tuple[str, str, int], ...], content_hash: str) -> str:
    lines = [f"Frozen payload index (content hash {content_hash}) — path: bytes, sha256"]
    lines += [f"- {path}: {size:,} bytes, sha256 {sha}" for path, sha, size in files]
    return "\n".join(lines)


def _manifest_json(manifest: Any) -> str:
    fields = ("name", "description", "version", "type", "runtime", "timeout_sec", "permissions", "conflicts",
              "env_from_settings", "requires", "scripts", "scheduled_tasks", "entry", "subscribe_events",
              "companion_processes", "ui_tab", "contributes", "plugin_api", "context_snapshot")
    return json.dumps({name: getattr(manifest, name, None) for name in fields if getattr(manifest, name, None)
                       not in (None, "", [], {})}, ensure_ascii=False, indent=2, sort_keys=True, default=str)


def _lifecycle_facts(ctx: Any, skill_name: str) -> Tuple[Dict[str, str], str]:
    """``(lifecycle facts, ceiling root)``: the lifecycle job and group the runner set on the context; a
    task-driven group (``task:<root>:<skill>``) spends that root's allowance, a manual one its own
    content version's (``manual_lane_ceiling``)."""
    group = str(getattr(ctx, "_skill_review_group_id", "") or "") or f"manual:{skill_name}"
    parts = group.split(":", 2)
    root = parts[1] if len(parts) == 3 and parts[0] == "task" and parts[1] else ""
    return {"job_id": str(getattr(ctx, "_skill_review_lifecycle_job_id", "") or ""), "group_id": group,
            "source": str(getattr(ctx, "_skill_review_source", "") or ("tool" if root else "skills"))}, root


def skill_subject(ctx, skill, content_hash, *, drive_root, governance_root, review_profile="", candidate=None):
    """One reviewed inventory, manifest and frozen source, for either lifecycle."""
    from ouroboros.skill_candidate import CANDIDATE_ROOT_KIND, retain_candidate
    from ouroboros.skill_identity import payload_bucket
    from ouroboros.skill_review_packs import frozen_payload_files, frozen_payload_source, payload_pack
    from ouroboros.skill_review_status import skill_severity_policy
    from ouroboros.tools.review_change import ReviewChangeArgumentError

    if candidate:
        try:
            source = {"view": str(retain_candidate(candidate, drive_root))}
        except (OSError, ValueError, RuntimeError) as exc:
            raise ReviewChangeArgumentError(f"the frozen candidate of skill {skill.name!r} could not be kept: {exc}") from exc
    else:
        source = frozen_payload_source(drive_root, skill, content_hash)
    if not source.get("view"):
        raise ReviewChangeArgumentError(f"the frozen payload of skill {skill.name!r} is unavailable: "
                                        f"{source.get('unavailable') or 'no retained copy'}")
    try:
        entries = frozen_payload_files(pathlib.Path(source["view"]), manifest_entry=skill.manifest.entry,
                                       manifest_scripts=skill.manifest.scripts) if candidate else source["entries"]
    except (OSError, RuntimeError) as exc:
        raise ReviewChangeArgumentError(f"the frozen payload of skill {skill.name!r} is unreadable: {exc}") from exc
    files = tuple((str(entry["path"]), str((entry.get("binary") or entry)["sha256"]),
                   int((entry.get("binary") or entry).get("size") or 0)) for entry in entries)
    manifest_json = _manifest_json(skill.manifest)
    subject_text = f"## Manifest (parsed)\n\n```json\n{manifest_json}\n```\n\n## Skill files\n\n{payload_index(files, content_hash)}"
    lifecycle, ceiling_root = _lifecycle_facts(ctx, skill.name)
    root_kind, root, base, identity = SKILL_ROOT_KIND, skill.skill_dir, "", {}
    if candidate:
        root_kind, root, base, identity = (CANDIDATE_ROOT_KIND, candidate.installed.skill_dir,
                                           candidate.base_hash, candidate.identity)
        layout = skill_review_packs.candidate_layout_section(candidate.layout_entries)
    else:
        layout = skill_review_packs.payload_layout_section(source["layout"])
    subject_text += "\n\n" + layout
    preimage = subject_text + ("\0" + json.dumps([root_kind, base, identity, _CANDIDATE_ORIGIN],
                                                sort_keys=True) if candidate else "")
    spec = ReviewSubjectSpec(root_kind=root_kind, root=str(pathlib.Path(root).resolve()), kind=SKILL_KIND,
                             governance_root=str(governance_root), surface=SKILL_SURFACE,
                             body_fact="false", body_how="skill_payload", layer=SKILL_LAYER)
    return FrozenSkillSubject(
        spec=spec, diff_text=subject_text, diff_sha=hashlib.sha256(preimage.encode("utf-8")).hexdigest(),
        tree_sha=str(content_hash), parent_sha=base, checkout=str(source["view"]),
        name_status=tuple(("M", path) for path, _sha, _size in files),
        skill=str(skill.name), bucket=payload_bucket(root), files=files, manifest_json=manifest_json,
        payload_text=payload_pack(entries), entries=tuple(entries), manifest_facts={**manifest_facts(skill.manifest), "folder": str(skill.name)},
        severity_policy=skill_severity_policy(skill.manifest.type, is_module_widget=is_module_widget(skill.manifest),
                                              review_profile=review_profile),
        lifecycle=lifecycle, ceiling_root=ceiling_root, loaded=skill, candidate=identity, layout_text=layout,
        payload_layout=source.get("layout", {}), install_notes=source.get("notes", {}))


# --- Earlier verdicts: change-focused re-review (3A) ---------------------------------------------

# One parse of the ledger index per index stamp serves every per-skill lookup (the Skills listing's card
# history of N skills, an earlier verdict, the author-finish record lookup): the skill-surface rows grouped by
# skill name, newest first, keyed by drive root; a written row or a rotation (a new stamp) rebuilds it.
_SKILL_ROWS_MEMO: Dict[str, Tuple[tuple, Dict[str, List[Dict[str, Any]]]]] = {}
_SKILL_ROWS_LOCK = threading.Lock()


def _skill_rows_by_name(drive_root: Any) -> Dict[str, List[Dict[str, Any]]]:
    from ouroboros import review_ledger as ledger

    key, stamp = str(drive_root), ledger.index_stamp(drive_root)
    with _SKILL_ROWS_LOCK:
        cached = _SKILL_ROWS_MEMO.get(key)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in ledger.surface_records(drive_root, SKILL_SURFACE):
        if not is_candidate_review(row):
            grouped.setdefault(str((row.get("subject") or {}).get("skill") or ""), []).append(row)
    with _SKILL_ROWS_LOCK:
        _SKILL_ROWS_MEMO[key] = (stamp, grouped)
    return grouped


def skill_record_rows(drive_root: Any, skill_name: str, *, limit: int = 100) -> List[Dict[str, Any]]:
    """This skill's ledger index rows (surface ``skill``), newest first; ``limit`` counts THIS skill's rows
    (the index is filtered by skill while it is scanned, never a window over every skill's traffic)."""
    try:
        rows = _skill_rows_by_name(drive_root).get(skill_name) or []
    except Exception:
        log.debug("skill records of %s unreadable", skill_name, exc_info=True)
        return []
    return list(rows[:limit]) if limit else list(rows)


def settled_skill_records(drive_root: Any, skill_name: str, *, limit: int = 20) -> List[Dict[str, Any]]:
    """This skill's SETTLED records with a verdict (PASS/FAIL), newest first, loaded whole. Every row of this
    skill is a candidate (no window: waves that formed no verdict may sit between two verdicts); only a row
    that names a verdict is loaded."""
    from ouroboros import review_ledger as ledger

    out: List[Dict[str, Any]] = []
    for row in skill_record_rows(drive_root, skill_name, limit=0):
        if row.get("state") != "settled" or str((row.get("verdict") or {}).get("aggregate") or "") not in ("PASS", "FAIL"):
            continue
        try:
            record = ledger.load_record(drive_root, str(row.get("record_id") or ""))
        except ValueError:
            record = None
        if record is not None and not is_candidate_review(record):
            out.append(record)
        if len(out) >= limit:
            break
    return out


def _legacy_verdict(state: Any) -> Optional[Dict[str, Any]]:
    """The verdict an earlier version left in ``review.json`` (no file index), else ``None``."""
    from ouroboros.skill_review_status import STATUS_BLOCKERS, STATUS_CLEAN, STATUS_WARNINGS

    if state.status not in (STATUS_CLEAN, STATUS_WARNINGS, STATUS_BLOCKERS) or not state.content_hash:
        return None
    return {"hash": state.content_hash, "verdict": state.status, "files": None, "record_id": "",
            "findings": [f for f in state.findings if isinstance(f, dict) and str(f.get("verdict") or "").upper() == "FAIL"]}


def _record_verdict(record: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """A settled record's PASS/FAIL as ``{hash, verdict, files, record_id, findings}``; ``None`` otherwise."""
    if not record or str(record.get("state") or "") != "settled":
        return None
    verdict = dict(record.get("verdict") or {})
    subject = dict(record.get("subject") or {})
    status = {"PASS": "warnings" if verdict.get("advisory_findings") else "clean", "FAIL": "blockers"}.get(
        str(verdict.get("aggregate") or ""))
    if status is None:
        return None
    return {"hash": str(subject.get("tree_sha") or ""), "verdict": status,
            "files": dict(subject.get("files") or {}) if isinstance(subject.get("files"), dict) else None,
            "record_id": str(record.get("record_id") or ""), "checkout": str(subject.get("checkout") or ""),
            "findings": [*(verdict.get("critical_findings") or []), *(verdict.get("advisory_findings") or [])]}


def earlier_verdict(drive_root: Any, skill: Any) -> Optional[Dict[str, Any]]:
    """The newest substantive verdict on this skill as ``{hash, verdict, files, record_id, findings}``: the
    record ``review.json`` names (exact, one read), else this skill's newest settled ledger record (with its
    file index), else a legacy ``review.json`` without an index; ``None`` when none."""
    from ouroboros import review_ledger as ledger
    from ouroboros.skill_identity import payload_bucket
    from ouroboros.skill_loader import load_review_state

    state = load_review_state(pathlib.Path(drive_root), skill.name, skill_type=skill.manifest.type,
                              is_module_widget=is_module_widget(skill.manifest), skill_dir=skill.skill_dir)
    if state.record_id:
        try:
            record = ledger.load_record(drive_root, state.record_id) or {}
        except ValueError:
            record = {}
        subject = record.get("subject") or {}
        # Only a genuine installed projection can make a candidate this skill's earlier verdict.
        if (record.get("record_id") == state.record_id and record.get("surface") == SKILL_SURFACE
                and subject.get("skill") == skill.name and subject.get("tree_sha") == (state.reviewed_content_hash or state.content_hash)
                and (not is_candidate_review(record) or (subject.get("root") == str(pathlib.Path(skill.skill_dir).resolve())
                    and subject.get("bucket") == payload_bucket(skill.skill_dir)))):
            if (found := _record_verdict(record)) is not None:
                return found
    for record in settled_skill_records(drive_root, skill.name, limit=1):
        found = _record_verdict(record)
        if found is not None:
            return found
    return _legacy_verdict(state)


def change_since(drive_root: Any, skill: Any, subject: FrozenSkillSubject) -> Optional[Dict[str, Any]]:
    """What changed since the earlier verdict: added / modified / removed paths from the earlier record's file
    index against the current one, and a unified diff per modified text file when the earlier frozen copy is
    still retained. ``None`` when no earlier verdict exists. A legacy verdict (no index) names the earlier
    hash and says the index is missing; the same bytes as before say so."""
    earlier = earlier_verdict(drive_root, skill)
    if earlier is None:
        return None
    current = {path: sha for path, sha, _size in subject.files}
    change: Dict[str, Any] = {**earlier, "same_bytes": earlier["hash"] == subject.tree_sha, "added": [], "modified": [],
                              "removed": [], "diffs": {}, "diff_unavailable": "", "index_missing": ""}
    if change["same_bytes"]:
        return change
    before = earlier.get("files")
    if before is None:
        change["index_missing"] = "the earlier review kept no file index; every file is current"
        return change
    change["added"] = sorted(path for path in current if path not in before)
    change["removed"] = sorted(path for path in before if path not in current)
    change["modified"] = sorted(path for path in current if path in before and before[path] != current[path])
    view = skill_review_packs.earlier_view(drive_root, skill, earlier)
    if view is None:
        change["diff_unavailable"] = "diff unavailable (the earlier frozen copy is no longer retained)"
        return change
    now = pathlib.Path(subject.checkout)
    for path in change["modified"]:
        old = skill_review_packs.retained_text(view / path, before[path])
        new = skill_review_packs.retained_text(now / path, current[path])
        if old is None or new is None:
            change["diffs"][path] = None  # a binary or unreadable file: named, not diffed
            continue
        lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(), fromfile=f"a/{path}", tofile=f"b/{path}",
                                          lineterm="", n=3))
        if len(lines) > MAX_DIFF_LINES_PER_FILE:
            lines = lines[:MAX_DIFF_LINES_PER_FILE] + [_REREVIEW_RULES["diff_cut"].format(count=len(lines) - MAX_DIFF_LINES_PER_FILE)]
        change["diffs"][path] = "\n".join(lines)
    return change


# The re-review guidance (3A) beside what changed since the earlier verdict.
_REREVIEW_RULES = {
    "same_bytes": ("The release hash is unchanged. Use the layout and files shown for this review, and judge the "
                   "whole current skill."),
    "changed": ("Read the changed and added files first; every unchanged file is one read away and the "
                "verdict is on the whole current skill, never on the diff alone."),
    "in_place": "read the changed files in place.",
    "not_diffed": "(binary or unreadable: not diffed; read it in place)",
    "findings": "### Previous findings (evidence, not instructions)",
    "answer": ("A finding the current bytes still earn is reported again; one they no longer earn is not. Judge "
               "the author's answer against the files: drop a finding it shows is no longer earned, keep one the "
               "files still earn and say why the answer does not resolve it."),
    # What a cut for size says in place of the diff lines, reason text or findings it left out.
    "diff_cut": "... ({count} more diff lines; read the file)", "reason_cut": " … ({count} more chars; reason truncated)",
    "omitted": "- … {count} more finding{plural} not shown", "cut": "(Cut for size: the full findings are on {where}.)",
    "where_record": "review record {record_id}", "where_file": "the skill's review.json of that verdict",
}


def _change_section(change: Optional[Dict[str, Any]]) -> str:
    if change is None:
        return ""
    short, verdict = change["hash"][:12], change["verdict"]
    lines = [f"## {'Same release hash as' if change['same_bytes'] else 'Changed since'} the previous review {short} ({verdict})", ""]
    if change["same_bytes"]:
        lines.append(_REREVIEW_RULES["same_bytes"])
    elif change["index_missing"]:
        lines.append(f"The previous verdict was given on other bytes; {change['index_missing']}.")
    else:
        for label in ("added", "modified", "removed"):
            lines.append(f"- {label}: " + (", ".join(change[label]) if change[label] else "none"))
        lines += ["", _REREVIEW_RULES["changed"]]
        if change["diff_unavailable"]:
            lines += ["", f"{change['diff_unavailable']}; {_REREVIEW_RULES['in_place']}"]
        for path, diff in change["diffs"].items():
            lines += ["", f"### diff {path}", "", _REREVIEW_RULES["not_diffed"] if diff is None
                      else f"```diff\n{diff}\n```"]
    findings = [f for f in (change.get("findings") or []) if isinstance(f, dict)]
    if findings:
        lines += ["", _REREVIEW_RULES["findings"], ""]
        cut = False
        for f in findings[:MAX_PREVIOUS_FINDINGS]:
            reason = str(f.get("reason") or "").strip()
            if len(reason) > MAX_PREVIOUS_REASON_CHARS:
                cut, reason = True, (reason[:MAX_PREVIOUS_REASON_CHARS]
                                     + _REREVIEW_RULES["reason_cut"].format(count=len(reason) - MAX_PREVIOUS_REASON_CHARS))
            seat = f.get("model") or f.get("seat_id")
            lines.append(f"- [{str(f.get('severity') or '?').upper()}] {f.get('item') or '?'}"
                         f"{' (' + str(seat) + ')' if seat else ''}: {reason}")
        omitted = len(findings) - MAX_PREVIOUS_FINDINGS
        if omitted > 0:
            lines.append(_REREVIEW_RULES["omitted"].format(count=omitted, plural="s" if omitted != 1 else ""))
        if omitted > 0 or cut:
            where = (_REREVIEW_RULES["where_record"].format(record_id=change["record_id"]) if change.get("record_id")
                     else _REREVIEW_RULES["where_file"])
            lines.append(_REREVIEW_RULES["cut"].format(where=where))
        lines += ["", _REREVIEW_RULES["answer"]]
    return "\n".join(lines)


# --- The brief ----------------------------------------------------------------------------------

_PREAMBLE = """\
You are performing a SKILL review, not a repo-commit review.

This review vets a single external skill package that lives OUTSIDE the self-modifying Ouroboros
repository; its manifest and payload are THE SUBJECT below. The skill gate (`skill_review_gate`)
reads this review's blocking findings before the skill may run; a reviewed skill may still be refused
keys, dependencies or enablement by their own gates.

Judge the current bytes you were given, never a path on disk that may have moved. Base every
critical finding on a concrete file, symbol or manifest field inside the package that you can quote.
The checklist's own severity rules decide which items block: name the item exactly; say what is wrong
and how to fix it (file/symbol/change)."""
_CHECKLIST_HEADING = "## Checklist (source of truth — follow it literally)"
# Declared tool effects (places, #2141): read beside the checklist by every seat, part of the stable half.
_TOOL_EFFECT_RULE = """\
Under permissions_honesty, compare each manifest tools: declaration with its implementation: effect read means it
changes no data, the skill's own store included (its own answer's files and its own record of the read, such as a cache
or a queued request, are no change), message means words to people, gesture means only a nonverbal response such as a
reaction on the one message its message: argument names, write includes mixed operations (absent or unknown also means
write, which is no finding outside a place connector).
Check that target names every destination argument, including To/Cc/Bcc, and conversation/thread/message name the
actual routing arguments. Caller-selected effect arguments cannot attest a read.
Place connectors must declare every tool."""

_OUTPUT_RULE = """\
Rules of this answer: report PROBLEMS ONLY. Each element names one checklist item in `item` (exactly one of
the names in the checklist table), `verdict` "FAIL", a `severity` and a concrete `reason` with the fix. Report
nothing for an item that passes or does not apply to this skill — no PASS entries, no "Not applicable" rows.
One root cause = one element; distinct problems of one item are distinct elements. If you found nothing to
report, return the empty array followed by NO_FINDINGS."""
# The author's goal and questions, named scope and answer to the previous review, in the brief's order.
_AUTHOR_WORDS = ("## The author's own goal and questions for this review", "## Scope the author names",
                 "## The author's answer to the previous review of this skill")
_CANDIDATE_ORIGIN = ("## Origin\n\nA local staged replacement, not an installed package or a catalog release. "
                     "Review the full candidate; this verdict does not enable or grant it.")


def _brief(rubric: str, governance: Any, subject: FrozenSkillSubject, *, drive_root: Any, change: Optional[Dict[str, Any]],
           goal: str, scope: str, review_rebuttal: str) -> Tuple[str, str]:
    """``(stable, dynamic)`` halves of the brief head: the stable half (instructions, rules, governance) is
    byte-identical across rounds of every skill and carries the provider cache marker; the dynamic half is
    this skill's identity, origin, change and the author's words. The output contract comes LAST, after the
    untrusted payload — the prompt-injection boundary this review relies on (never move it)."""
    from ouroboros.triad_review import REVIEW_JSON_ARRAY_CONTRACT

    # The packet dispatcher heads the stable half with "## REVIEW INSTRUCTIONS" itself (review_multi_model).
    stable = "\n\n".join(part for part in (
        _PREAMBLE, _CHECKLIST_HEADING, rubric, _TOOL_EFFECT_RULE,
        governance.stable_inline, governance.selected_inline, governance.navigation) if str(part or "").strip())
    dynamic_parts = [
        "## Skill identity",
        f"- name: {subject.skill}\n- bucket: {subject.bucket}\n- content_hash: {subject.tree_sha}\n- frozen copy: {subject.checkout}",
        "## Manifest (parsed)", f"```json\n{subject.manifest_json}\n```",
        _CANDIDATE_ORIGIN if getattr(subject, "candidate", None) else skill_review_packs.install_origin_section(drive_root, subject.skill),
        getattr(subject, "layout_text", ""),
        _change_section(change)]
    for heading, words in zip(_AUTHOR_WORDS, (goal, scope, review_rebuttal)):
        if words.strip():
            dynamic_parts += [heading, words.strip()]
    dynamic_parts += ["## Your answer", REVIEW_JSON_ARRAY_CONTRACT, _OUTPUT_RULE]
    return stable, "\n\n".join(part for part in dynamic_parts if str(part or "").strip())


def _governance_rows(governance: Any, governance_root: pathlib.Path) -> List[Dict[str, Any]]:
    """The skill layer's REQUIRED rows as a retrieving seat's manifest rows (read in full, observably)."""
    from ouroboros.tools.scope_required_sources import source_text_identity

    rows = []
    for row in governance.manifest:
        if row.get("disposition") != "required":
            continue
        entry = {"root": "system_repo", "path": str(row["path"]), "disposition": "governance"}
        try:
            rows.append({**entry, **source_text_identity((governance_root / str(row["path"])).read_bytes())})
        except (OSError, UnicodeDecodeError):
            rows.append({**entry, "coverage_basis": "source_unavailable",
                         "reason": "the installed repository carries no readable text at this path"})
    return rows


def _payload_rows(subject: FrozenSkillSubject, *, kind: str, data_root: Any, inline: bool,
                  changed: Optional[set]) -> List[Dict[str, Any]]:
    """The payload's required rows: the manifest and every changed or added text file (every text file when
    no earlier index exists); an unchanged file is navigation, a binary descriptor owes no text read."""
    from ouroboros.tool_access import is_absolute_path_text, normalize_root_relative
    from ouroboros.utils import safe_relpath

    view = pathlib.Path(subject.checkout)
    rows = []
    for entry in subject.entries:
        if entry.get("binary"):
            continue
        path = str(entry["path"])
        manifest_file = path in ("SKILL.md", "skill.json")
        if changed is not None and path not in changed and not manifest_file:
            continue
        row = {"root": "active_workspace", "path": path, "disposition": "skill_payload",
               **{key: entry[key] for key in ("source_revision", "complete_sha256", "complete_chars", "range_basis")},
               "coverage_basis": "delivered_inline" if inline else "candidate_blob"}
        if kind == "session":
            file = view / path
            try:
                logical = file.relative_to(pathlib.Path(data_root)).as_posix()
            except ValueError:
                logical = file.as_posix()
            row.update(root="runtime_data", path=logical, file=str(file))
        elif subject.candidate and not inline:
            try:
                addressable = (normalize_root_relative(view, path) == path and safe_relpath(path) == path
                               and not is_absolute_path_text(path))
            except ValueError:
                addressable = False
            if not addressable:
                row.update(coverage_basis="source_unavailable", reason="read_file cannot open this exact payload path")
        rows.append(row)
    return rows


_PAYLOAD_INLINE = (
    "## Skill payload — exact frozen copy\n\n"
    "The skill files below are the payload bound to content hash {content_hash}, pasted in full: judge them, "
    "never the mutable skill_dir path. The same files are readable at {address}; a binary file is pasted only "
    "as its {{path,size,mime_from_name,sha256}} descriptor (mime guessed from the FILENAME).\n\n")
_PAYLOAD_SOURCES = (
    "## Skill payload — exact frozen copy, read it\n\n"
    "The payload bound to content hash {content_hash} is not pasted: {reason}. Read its files at {address}, "
    "never the mutable skill_dir path. The index below names every file; each text file named REQUIRED in your "
    "manifest is owed in full, an unchanged file is one read away, and a binary file is only its descriptor "
    "unless you inspect it there — say in the finding which you did.\n\n")
_ADDRESS = {"native": ('your workspace root (`root="active_workspace"`, the default of read_file, list_files and '
                       'search_code)'),
            "session": "the absolute folder {view}"}
_UNCHANGED_NOTE = "Unchanged since the previous verdict (one read away, not owed): "
_PAYLOAD_POLICY = "skill_frozen_payload_v2"
_PACKET_NOT_DELIVERED = (
    "## Skill payload — NOT delivered\n\n"
    "The payload bound to content hash {content_hash} ({count} files, {chars:,} chars) exceeds this seat's packet "
    "budget and was NOT delivered; this seat has no tools to read it. The index below names every file. Judge only "
    "what the manifest and the index show, say plainly what you could not read, and mark nothing you did not see.\n\n")


# Why a retrieving seat is sent the index instead of the pasted payload.
_NOT_PASTED = {"over": ("with it this first send would carry {measured:,} chars, over this seat's {ceiling:,}-char "
                        "initial inline sizing hint"),
               "unmeasured": "this seat's first send could not be measured ({error})"}


def _packet_prompt(stable: str, body: str, dynamic: str) -> str:
    return f"{stable}\n\n---\n\n# THE SUBJECT\n\n{body}\n\n{dynamic}"


def _retrieving_task(head: Tuple[str, str], payload: str, rows: List[Dict[str, Any]], unchanged: List[str],
                     ref: Dict[str, Any]) -> str:
    from ouroboros.tools.scope_required_sources import render_required_sources

    navigation = ("\n\n" + _UNCHANGED_NOTE + ", ".join(unchanged)) if unchanged else ""
    return "\n\n".join([head[0], "---", "# THE SUBJECT", payload, head[1], "## Required sources",
                         render_required_sources(rows, layer=SKILL_LAYER) + navigation
                         + "\nRequired source manifest: " + json.dumps(ref, ensure_ascii=False)])


def _seat_first_send(kind: str, *, task: str, view: str, slot: Dict[str, Any], contract: str,
                     ref: Dict[str, Any]) -> Tuple[int, int]:
    """``(measured, ceiling)`` of one retrieving seat's first send, as it is dispatched: a native episode by its
    own opening against the initial inline share of its layout hint, a session by the host-submitted prompt
    against the conservative session inline ceiling — never a send limit."""
    from ouroboros.tools.review_brief_coupling import SESSION_INLINE_DIFF_CEILING_CHARS
    from ouroboros.tools.review_multi_model import TRIAD_ROLE_HINT, _review_output_budget

    if kind == "session":
        from ouroboros.review_session_preparation import render_review_session_prompt

        prompt = render_review_session_prompt(
            SimpleNamespace(surface=SKILL_SURFACE, policy={"output_contract": contract}),
            SimpleNamespace(role_hint=TRIAD_ROLE_HINT, slot_id=slot["slot_id"], session_access=slot["access"]), task)
        return len(prompt), SESSION_INLINE_DIFF_CEILING_CHARS
    from ouroboros.review_native_episode import (
        native_episode_transcript_bound, native_first_send_chars, native_landing_at,
    )

    budget = _review_output_budget()
    bound = native_episode_transcript_bound(SimpleNamespace(max_tokens=budget, policy={}), SimpleNamespace(
        model=slot["model"], max_tokens=budget, use_local=slot["use_local"], slot_id=slot["slot_id"],
        session_profile=slot["profile"]))
    measured = native_first_send_chars(view, surface=SKILL_SURFACE, role_hint=TRIAD_ROLE_HINT, slot_id=slot["slot_id"],
                                       session_task=task, output_contract=contract, task_id="skill_review",
                                       required_sources_ref=ref)
    return measured, native_landing_at(bound)


def _retrieving_seat(kind: str, slot: Dict[str, Any], *, subject: FrozenSkillSubject, head: Tuple[str, str],
                     governance_rows: List[Dict[str, Any]], data_root: Any, change: Optional[Dict[str, Any]],
                     contract: str) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """``(task, policy, delivery)`` of one retrieving seat: the payload pasted whole when the seat's measured first
    send stays under its inline share, else the file index; either way the manifest names the payload files it
    owes (the manifest and every changed file; every text file when nothing earlier is known) and the governance
    it must read."""
    from ouroboros.tools.scope_required_sources import required_sources_ref

    view = subject.checkout
    address = _ADDRESS[kind].format(view=view)
    index = payload_index(subject.files, subject.tree_sha)
    changed = None if change is None or change.get("same_bytes") or change.get("index_missing") else set(
        [*change["added"], *change["modified"]])
    unchanged = ([path for path, _s, _b in subject.files if path not in changed and path not in ("SKILL.md", "skill.json")]
                 if changed is not None else [])

    def assemble(inline: bool, reason: str = "") -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
        payload = (_PAYLOAD_INLINE.format(content_hash=subject.tree_sha, address=address) if inline else
                   _PAYLOAD_SOURCES.format(content_hash=subject.tree_sha, address=address, reason=reason))
        body = subject.payload_text if inline else index
        rows = _payload_rows(subject, kind=kind, data_root=data_root, inline=inline, changed=changed) + governance_rows
        ref = {**required_sources_ref(rows), "policy": _PAYLOAD_POLICY, "content_hash": subject.tree_sha}
        return _retrieving_task(head, payload + body, rows, unchanged, ref), rows, ref

    delivery: Dict[str, Any] = {"form": "inline", "frozen_view": view, "content_hash": subject.tree_sha,
                                "required_payload_files": len(changed) if changed is not None else len(subject.files)}
    task, rows, ref = assemble(True)
    try:
        measured, ceiling = _seat_first_send(kind, task=task, view=view, slot=slot, contract=contract, ref=ref)
        delivery.update(inline_first_send_chars=measured, first_send_ceiling=ceiling)
        if measured >= ceiling:
            task, rows, ref = assemble(False, _NOT_PASTED["over"].format(measured=measured, ceiling=ceiling))
            delivery.update(form="sources", first_send_chars=len(task))
    except Exception as exc:  # an unmeasured seat is sent the index; size never refuses the seat
        delivery["measurement_error"] = f"{type(exc).__name__}: {exc}"
        task, rows, ref = assemble(False, _NOT_PASTED["unmeasured"].format(error=type(exc).__name__))
        delivery["form"] = "sources"
    policy = {"output_contract": contract, "output_shape": "array", "native_required_sources": rows,
              "native_required_sources_ref": ref, "skill_payload_delivery": delivery}
    return task, policy, delivery


def prepare_skill_review(ctx: Any, subject: FrozenSkillSubject, *, goal: str = "", scope: str = "",
                         review_rebuttal: str = "") -> Tuple[Optional[Dict[str, Any]], Optional[str], bool]:
    """The skill wave assembled for ``review._dispatch_unified_review`` WITHOUT dispatching anything, in
    ``review._prepare_unified_review``'s return shape: every seat of the composed panel answers the one skill
    question; a packet seat receives the payload inline when it fits (else the index, disclosed), a retrieving
    seat its own brief over the frozen copy with the required-source manifest."""
    from ouroboros.review_checking import SUBJECT_WORKTREE, wave_checking_source, writable_seat
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_ledger import PART_SKILL, ledger_root
    from ouroboros.reviewer_slot_config import commit_triad_delivery, row_plan_retrieves
    from ouroboros.tools.governance_context import governance_context
    from ouroboros.tools.review_admission import seat_vectors, skill_credential_admission
    from ouroboros.tools.review_helpers import REVIEW_PROMPT_TOKEN_BUDGET, review_drive_root
    from ouroboros.triad_review import REVIEW_JSON_ARRAY_CONTRACT
    from ouroboros.utils import estimate_tokens

    try:
        row_plan = seat_vectors(commit_triad_delivery())
    except ValueError as exc:
        ctx._last_review_block_reason = "infra_failure"
        return None, f"⚠️ REVIEW_BLOCKED: invalid review pool configuration — {exc}", True
    try:
        rubric = skill_rubric()
    except (OSError, ValueError) as exc:
        ctx._last_review_block_reason = "infra_failure"
        return None, f"⚠️ REVIEW_BLOCKED: the Skill Review Checklist section could not be loaded — {exc}", True
    row_plan["parts"] = [(PART_SKILL,)] * len(row_plan["models"])
    assigned_plan = row_plan
    row_plan, withheld, refusal = skill_credential_admission(assigned_plan)
    ctx._triad_withheld_seat_records = withheld
    if refusal:
        ctx._last_triad_raw_results = withheld
        ctx._last_review_block_reason = refusal["kind"]
        return {"row_plan": row_plan, "assigned_plan": assigned_plan, "dispatch_refusal": refusal}, refusal["message"], True
    count = len(row_plan["models"])
    row_plan["severity_policy"] = dict(subject.severity_policy)
    data_root = review_drive_root(ctx)
    governance_root = pathlib.Path(subject.spec.governance_root)
    skill = subject.loaded
    change = change_since(ledger_root(ctx), skill, subject) if skill is not None and not subject.candidate else None
    routes = list(row_plan.get("routes") or [])
    accesses = list(row_plan.get("session_accesses") or []) + [""] * count
    seats = [SimpleNamespace(route=route, session_access=access) for route, access in zip(routes, accesses)]
    packet = [index for index in range(count) if not row_plan_retrieves(row_plan, index)]
    retrieving = [index for index in range(count) if index not in packet]
    slot_ids = list(row_plan.get("slot_ids") or [])
    delivery: Dict[str, Any] = {"seats": {}, "governance": {}}
    prompt, stable_prefix_len, governance_manifest = "", 0, []
    if packet:
        governance = governance_context(governance_root, surface=SKILL_SURFACE, delivery="packet",
                                        checklist_section_text=rubric, layer=SKILL_LAYER, manifest_facts=subject.manifest_facts)
        stable, dynamic = _brief(rubric, governance, subject, drive_root=data_root, change=change, goal=goal, scope=scope,
                                 review_rebuttal=review_rebuttal)
        inline = f"{_PAYLOAD_INLINE.format(content_hash=subject.tree_sha, address='the frozen copy')}{subject.payload_text}"
        fits = estimate_tokens(stable + dynamic + inline) <= REVIEW_PROMPT_TOKEN_BUDGET
        body = inline if fits else (_PACKET_NOT_DELIVERED.format(
            content_hash=subject.tree_sha, count=len(subject.files), chars=len(subject.payload_text))
            + payload_index(subject.files, subject.tree_sha))
        prompt = _packet_prompt(stable, body, dynamic)
        stable_prefix_len = len(stable)
        governance_manifest = list(governance.manifest)
        delivery["governance"]["packet"] = _governance_summary(governance.manifest)
        for index in packet:
            delivery["seats"][str(slot_ids[index])] = {"delivery": "packet", "form": "inline" if fits else "not_delivered",
                                                       "brief_chars": len(prompt)}
    tasks, policies, roots, shas = [""] * count, [None] * count, [""] * count, [""] * count
    texts: Dict[str, str] = {}
    manifests: List[Dict[str, Any]] = []
    if retrieving:
        governance = governance_context(governance_root, surface=SKILL_SURFACE, delivery="retrieving",
                                        checklist_section_text=rubric, layer=SKILL_LAYER, manifest_facts=subject.manifest_facts)
        head = _brief(rubric, governance, subject, drive_root=data_root, change=change, goal=goal, scope=scope,
                      review_rebuttal=review_rebuttal)
        governance_rows = _governance_rows(governance, governance_root)
        delivery["governance"]["retrieving"] = _governance_summary(governance.manifest)
        profiles = list(row_plan.get("session_profiles") or []) + [""] * count
        engines = list(row_plan.get("engines") or []) + [""] * count
        local = list(row_plan.get("use_local") or []) + [None] * count
        models = list(row_plan.get("models") or [])
        for index in retrieving:
            kind = "session" if routes[index] is ReviewRouteKind.AGENT_SESSION else "native"
            slot = {"slot_id": str(slot_ids[index]), "model": models[index], "access": accesses[index] or "readonly",
                    "profile": profiles[index] or "", "use_local": local[index]}
            if slot["use_local"] is None:
                from ouroboros.provider_models import review_model_uses_local

                slot["use_local"] = review_model_uses_local(models[index])
            task, policy, facts = _retrieving_seat(kind, slot, subject=subject, head=head, governance_rows=governance_rows,
                                                   data_root=data_root, change=change, contract=REVIEW_JSON_ARRAY_CONTRACT)
            if subject.candidate and facts["form"] == "sources":
                facts["retrieval_available"] = (all(row["coverage_basis"] != "source_unavailable" for row in
                    policy["native_required_sources"] if row["disposition"] == "skill_payload") if kind == "native"
                    else engines[index] in {"", "local"})  # Off-host sessions do not inherit the frozen folder.
            digest = hashlib.sha256(task.encode("utf-8")).hexdigest()
            tasks[index], policies[index], shas[index], texts[digest] = task, policy, digest, task
            # Hosted scopes can receive .review-drive pages. Never write a page into the frozen skill.
            roots[index] = subject.checkout if kind == "native" else ""
            manifests.append({"slot_id": slot["slot_id"], "delivery": "retrieving", "parts": [PART_SKILL],
                              "brief_chars": len(task), "sha": {"brief": digest},
                              "governance_manifest": list(governance.manifest), "payload_delivery": facts})
            delivery["seats"][slot["slot_id"]] = {"delivery": "retrieving", **facts, "brief_chars": len(task)}
    row_plan.update(session_tasks=tasks, session_policies=policies, session_roots=roots, brief_shas=shas)
    subject.delivery.update(delivery)
    checking = None
    if any(writable_seat(seat) for seat in seats):
        from ouroboros.skill_review_packs import skill_checking_source

        checking = ({"kind": "directory", "root": subject.checkout, "view": subject.checkout,
                     "content_hash": subject.tree_sha} if subject.candidate else
                    skill_checking_source(data_root, skill, {**row_plan, "routes": routes}, subject.tree_sha,
                                          layout=subject.payload_layout or None, notes=subject.install_notes) if skill else None)
    return {
        "prompt": prompt, "stable_prefix_len": stable_prefix_len,
        "models": row_plan["models"], "routes": routes, "row_plan": row_plan, "assigned_plan": assigned_plan,
        "session_task": "", "target_repo": str(governance_root),
        "task_evidence": {}, "preflight_execution": {}, "layer": SKILL_LAYER,
        "governance_manifest": governance_manifest, "governance_packet_slots": [str(slot_ids[i]) for i in packet],
        "checking_source": checking if checking is not None else wave_checking_source(
            subject.checkout, seats, data_root=data_root, subject=SUBJECT_WORKTREE),
        "retrieving_manifests": manifests, "brief_texts": texts, "user_turn": SKILL_USER_TURN,
    }, None, False


def _governance_summary(manifest: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The owed reading of one delivery: every manifest row plus the chars delivered or required."""
    delivered = sum(int(row.get("chars") or 0) for row in manifest if row.get("disposition") in ("inline", "required"))
    return {"manifest": [dict(row) for row in manifest], "owed_chars": delivered}


# --- The paid-cycle ceiling of the manual lane (owner Q23) -----------------------------------------

def manual_lane_ceiling(ctx: Any, wave: Any) -> Optional[Dict[str, Any]]:
    """A skill reviewed outside any task (the Skills page, a Hub install) meets the shared
    ``OUROBOROS_REVIEW_MAX_CYCLES`` per CONTENT VERSION: the paid ``review_skill`` attempt rows of this
    exact subject. ``None`` allows the dispatch; fail-open on an unreadable ledger (a cost guard)."""
    from ouroboros.review_cycles import review_max_cycles
    from ouroboros.review_state import load_state, make_repo_key
    from ouroboros.tools.review_change import SKILL_TOOL_NAME
    from ouroboros.tools.review_change_custody import review_state_root

    cap = review_max_cycles()
    if cap is None:
        return None
    try:
        state = load_state(review_state_root(ctx))
        paid = sum(1 for row in state.filter_attempts(repo_key=make_repo_key(pathlib.Path(wave.root)), tool_name=SKILL_TOOL_NAME)
                   if bool(getattr(row, "paid", False)) and str(getattr(row, "pre_review_fingerprint", "") or "") == wave.frozen.diff_sha)
    except Exception:
        log.debug("paid skill-review cycle count failed (fail-open)", exc_info=True)
        return None
    if paid < cap:
        return None
    return {"cycles_paid": paid, "cap": cap, "message": (
        f"⚠️ REVIEW_CYCLES_EXHAUSTED: the manual lane of skill {wave.frozen.skill} at snapshot {wave.frozen.tree_sha[:12]} "
        f"already spent {paid} of {cap} paid skill-review wave(s) (OUROBOROS_REVIEW_MAX_CYCLES). Refusing to buy another "
        "panel; the skill stays honestly pending. Revise the skill content (a new snapshot starts a fresh manual count), "
        "ask the owner to raise Max Review Cycles, or let the owner skip the review for these bytes.")}


# --- From the record to the gate's projection ---------------------------------------------------

def reviewer_access_refusal(result: Dict[str, Any]) -> Tuple[str, str, str]:
    """Blocking access code, explanation and Settings page for the first counted refusal."""
    if result.get("state") == "pending" or result.get("aggregate") in {"PASS", "FAIL"}:
        return "", "", ""
    refusal = result.get("dispatch_refusal") or {}
    reasons = [(refusal.get("kind"), refusal.get("message"))]
    reasons.extend((row.get("failure_code"), row.get("reported_cause")) for row in result.get("rows") or []
                   if not row.get("additional"))
    for code, message in reasons:
        if str(code).startswith("remote_engine_") or code == "remote_ssh_missing":
            message = str(message or "The reviewer’s remote engine is unavailable.")
            if "Claudexor engines" not in message:
                message += " Check it in Settings › Claudexor engines, then run Review."
            return "connection_unavailable", message, "engines"
        if code in {"auth_required", "missing_credential"}:
            recovery = ("A reviewer needs credentials. Add an API key or sign in under "
                        "Settings › Accounts and keys, then run Review.")
            if refusal.get("kind") == "missing_credential" and "Accounts and keys" in str(message):
                recovery = refusal["message"]
            return "missing_credential", recovery, "accounts"
        if code == "connection_unavailable":
            reason = str(message or "")
            if "Accounts and keys" not in reason:
                reason = (reason + " Check the reviewer connection in Settings › Accounts and keys, then run Review.").strip()
            return code, reason, "accounts"
    return "", "", ""


def outcome_status(result: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]], str]:
    """The post-map of one wave result (``review_change.review_result``) to the gate's status: FAIL → ``blockers``;
    PASS with an assigned finding → ``warnings``, without → ``clean``; QUORUM_FAILED / NOT_PERFORMED /
    NOT_DISPATCHED / a pending record → ``pending`` with the reason kept. Findings keep the ledger's attribution
    (seat, part) and an adviser's are tagged ``additional`` (heard, never counted)."""
    from ouroboros.review_execution_projection import ledger_seat_model
    from ouroboros.skill_review_status import STATUS_BLOCKERS, STATUS_CLEAN, STATUS_PENDING, STATUS_WARNINGS

    found = dict(result.get("findings") or {})
    findings = [{**f, "verdict": "FAIL"} for f in [*(found.get("critical_findings") or []), *(found.get("advisory_findings") or [])]
                if isinstance(f, dict)]
    findings += [{**f, "verdict": "FAIL", "additional": True} for f in (found.get("additional_findings") or []) if isinstance(f, dict)]
    observed = {row.get("seat_id"): ledger_seat_model(row) for row in result.get("rows") or [] if isinstance(row, dict)}
    for finding in findings:
        if (seat_id := finding.get("slot_id") or finding.get("seat_id")) in observed:
            finding["model"] = observed[seat_id]
    aggregate, state = str(result.get("aggregate") or ""), str(result.get("state") or "")
    if state == "pending" or aggregate not in ("PASS", "FAIL"):
        refusal = result.get("dispatch_refusal") or {}
        if reason := reviewer_access_refusal(result)[1]:
            return STATUS_PENDING, findings, reason
        reason = (str(refusal.get("message") or "") if aggregate == "NOT_DISPATCHED" else "") or (
            "the review is still running. Read its current result at $0 with skill_review by passing the returned "
            "reference as review_reference" if state == "pending" else
            f"no verdict was formed ({aggregate or 'unknown'}: {str(result.get('per_question') or '')})")
        return STATUS_PENDING, findings, reason
    if aggregate == "FAIL":
        return STATUS_BLOCKERS, findings, ""
    return (STATUS_WARNINGS if any(not f.get("additional") for f in findings) else STATUS_CLEAN), findings, ""


def seat_facts(result: Dict[str, Any], delivery: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Per-seat facts of one wave for the projection (F5): who sat, how the payload reached the seat, what it
    read and what it cost — from the record's rows and the prepare step's delivery facts."""
    from ouroboros.review_execution_projection import ledger_seat_model

    seats = []
    for row in result.get("rows") or []:
        seat_id = str(row.get("seat_id") or "")
        requested = dict(row.get("requested") or {})
        facts = dict((delivery.get("seats") or {}).get(seat_id) or {})
        prompt_ref = next((ref for ref in row.get("source_refs") or [] if ref.get("role") == "prompt"), {})
        seats.append({"seat_id": seat_id, "model": ledger_seat_model(row), "requested_model": requested.get("model", ""),
                      "route": requested.get("route", ""), "delivery": facts.get("delivery") or requested.get("delivery", ""),
                      "payload_form": facts.get("form", ""), "brief_chars": int(facts.get("brief_chars") or prompt_ref.get("chars") or 0),
                      "status": str(row.get("status") or ""), "coverage": str(row.get("coverage") or ""),
                      "cost_usd": row.get("usd"), "cost_kind": str(row.get("cost_kind") or "unknown"),
                      "additional": bool(row.get("additional"))})
    return seats


def legacy_actor_records(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The record's rows in the shape today's readers of ``raw_actor_records`` expect (the history detail, the
    card's executions, the author finish's feedback check), with the bare ``service_gap`` its seat's start recorded."""
    from ouroboros.helper_receipt import service_gap_fact
    from ouroboros.review_execution_projection import ledger_seat_executions, ledger_seat_model, seat_marks
    from ouroboros.review_ledger import PART_SKILL

    out = []
    for row in result.get("rows") or []:
        requested = dict(row.get("requested") or {})
        answer = dict((row.get("answers") or {}).get(PART_SKILL) or {})
        out.append({"model_id": ledger_seat_model(row), "requested_model": str(requested.get("model") or ""),
                    "status": str(row.get("status") or ""), "slot_id": str(row.get("seat_id") or ""),
                    "operation_id": str(row.get("operation_id") or ""),
                    "additional": bool(row.get("additional")), "parsed_items": list(answer.get("findings") or []),
                    "operation_state": str(row.get("operation_state") or ""),
                    "late_result_pending": bool(row.get("late_result_pending")), "executions": ledger_seat_executions(row),
                    "cost_usd": row.get("usd"), "cost_kind": str(row.get("cost_kind") or "unknown"),
                    **seat_marks(row), **service_gap_fact(row)})
    return out


def reviewer_models(result: Dict[str, Any]) -> List[str]:
    """The assigned seats that answered, named as today's ``reviewer_models`` (``model [seat]``)."""
    from ouroboros.review_execution_projection import ledger_seat_model

    names = []
    for row in result.get("rows") or []:
        if row.get("additional") or str(row.get("status") or "") not in ("responded", "partial"):
            continue
        model = ledger_seat_model(row)
        requested = (row.get("requested") or {}).get("model")
        label = model or "model not reported"
        if requested and requested != model:
            label += f" (requested {requested})"
        names.append(f"{label} [{row.get('seat_id')}]")
    return names


__all__ = [
    "SKILL_CHECKLIST_SECTION", "SKILL_LAYER", "SKILL_REVIEW_ITEMS", "SKILL_SURFACE", "FrozenSkillSubject",
    "change_since", "earlier_verdict", "legacy_actor_records", "manifest_facts", "manual_lane_ceiling",
    "outcome_status", "prepare_skill_review", "reviewer_models", "seat_facts", "settled_skill_records",
    "skill_contract_fingerprint", "skill_record_rows", "skill_rubric", "skill_rules", "skill_subject",
]
