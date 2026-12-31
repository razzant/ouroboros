"""What a consciousness wake-up may do, and how that authority follows its work.

Three autonomy levels (owner decision В10', PLAN 5.4): ``observe`` researches,
keeps internal notes and may read or stop/restore existing schedules while remaining
resource-narrowed, ``act`` (the default) starts and steers work but may not evolve,
restart, change settings (including Main/room models) or switch its own alarm.
``full`` is an owner turn in everything the install's runtime mode allows. A wake carries the level it
started under as ``metadata.consciousness_autonomy`` beside its origin label
``metadata.initiator = "consciousness"``; both are inherited by everything the
wake starts (a promoted root, a follow-up, a subagent, an evolution cycle)
through ``consciousness_origin_metadata``, so a second generation never
falls out of the level or the allowance.

One helper derives the level's two structural consequences at task build
(``apply_consciousness_authority``): the contract's ``disabled_tools`` (an
exception list, never an allowlist — a new READ tool is available to Observe
by default) and ``runtime_mode_cap`` (Act/Observe run under ``light`` even on
an advanced/pro/cyber_pro install: owner decision В21=A, "may write, but not
into its own repository"). The registry reads both from the task metadata;
for a consciousness-origin task the disabled list is enforced at DISPATCH ONLY
(В31=B) so the schema prefix stays byte-identical to an owner turn's and the
provider prompt cache is shared (``registry_guards._disabled_tools``).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping

from ouroboros.runtime_limits import CONSCIOUSNESS_AUTONOMY_LEVELS, get_consciousness_autonomy
from ouroboros.settings_scales import VALID_RUNTIME_MODES
from ouroboros.tool_capabilities import FOREGROUND_MUTATIVE_TOOLS, OBSERVE_WORLD_MUTATION_TOOLS

CONSCIOUSNESS_INITIATOR = "consciousness"
# Ledger category of a wake's own rows vs the rows of the work it started.
CONSCIOUSNESS_CATEGORY = "consciousness"
CONSCIOUSNESS_TASK_CATEGORY = "consciousness_task"
LEVELS = CONSCIOUSNESS_AUTONOMY_LEVELS
LEVEL_OBSERVE, LEVEL_ACT, LEVEL_FULL = LEVELS

# Act withholds the runtime's own posture: evolution, restart, the one
# settings writer and its own alarm's switch. Place configuration is withheld on
# the ARGUMENTS instead (``PLACE_READ_ACTIONS``): its reads are reads.
ACT_DISABLED: tuple[str, ...] = (
    "toggle_evolution", "request_restart", "set_tool_timeout",
    "toggle_consciousness",
)
# The two ``configure_presence`` actions every level keeps: a place and the rooms it
# captured (the one model-facing reader of them). Every other action edits the
# owner's place configuration (16.09: "конфигурация"), which below Full
# ``observe_argument_refusal`` refuses for Act and Observe alike.
PLACE_READ_ACTIONS: frozenset[str] = frozenset({"list", "inspect"})
# Names Observe keeps even though they have mutating shapes,
# because each has a real read-only or own-work path that withholding the NAME
# would destroy along with the mutation. What the name may then be asked to DO
# is narrowed by ``observe_argument_refusal`` at dispatch, on the arguments.
OBSERVE_ARGUMENT_NARROWED: frozenset[str] = frozenset({
    # Research children and delegated research sessions: read-only shapes only.
    "schedule_subagent", "delegate_start",
    # Its own task artifacts and project workpad/journal — not owner files,
    # not source, not the runtime's own controls.
    "write_file", "edit_text", "journal_write", "workpad_write",
    # Its own children: starting one is narrowed above, and a mind that may start
    # a child must be able to stop the one it started (the nanny's other half).
    "cancel_task",
    "manage_schedules",  # reads and lifecycle controls remain; authoring does not
    "configure_presence",  # its reads remain, for Act too (``PLACE_READ_ACTIONS``)
    "skill_sources",  # listing remains, for Act too (``action="list"``); settings mutations require Full
    "switch_model",  # own-work choices remain; room/Main writes require Full, for Act too
})
# Observe withholds every verb that starts work or changes the world beyond
# this mind's own memory (the table beside ``ROUTING_VERBS``) plus publication.
OBSERVE_DISABLED: tuple[str, ...] = ACT_DISABLED + tuple(sorted(
    (OBSERVE_WORLD_MUTATION_TOOLS | FOREGROUND_MUTATIVE_TOOLS)
    - set(ACT_DISABLED)
    - OBSERVE_ARGUMENT_NARROWED
))
# The nanny verb of a running campaign is never withheld (owner decision В12 A).
NEVER_DISABLED: frozenset[str] = frozenset({"tell_task"})
# The only file roots Observe may write: its own task drive and artifact store.
# Both are already confined by the file tools; this is what it is ALLOWED to
# choose, not a new path authority.
OBSERVE_WRITE_ROOTS: frozenset[str] = frozenset({"task_drive", "artifact_store"})


def normalize_level(value: Any) -> str:
    """The closed level enum; an unknown value falls back to the owner's setting."""
    text = str(value or "").strip().lower()
    return text if text in LEVELS else get_consciousness_autonomy()


def disabled_tools_for(level: Any) -> list[str]:
    """The contract's ``disabled_tools`` for a level (Full: none)."""
    normalized = normalize_level(level)
    if normalized == LEVEL_FULL:
        return []
    names = OBSERVE_DISABLED if normalized == LEVEL_OBSERVE else ACT_DISABLED
    return [name for name in names if name not in NEVER_DISABLED]


def runtime_mode_cap_for(level: Any) -> str:
    """``light`` for Act/Observe (the per-task mode cap), ``""`` = no cap for Full."""
    return "" if normalize_level(level) == LEVEL_FULL else "light"


def is_consciousness_origin(metadata: Any) -> bool:
    """Whether a task (metadata mapping) was started by consciousness or its tree."""
    source = metadata if isinstance(metadata, Mapping) else {}
    return str(source.get("initiator") or "").strip() == CONSCIOUSNESS_INITIATOR


# Why a consciousness turn runs: its own clock, or a focus in a place room.
# A host fact stamped at the wake's start; descendants never inherit it (they
# are work the wake started, not the wake).
WAKE_CAUSE_OWN_CLOCK = "own_clock"
WAKE_CAUSE_FOCUS = "focus"
WAKE_CAUSES = (WAKE_CAUSE_OWN_CLOCK, WAKE_CAUSE_FOCUS)

# Whose life a piece of work belongs to: the owner's work or consciousness
# (own wakes, place focuses and everything they start). Host-minted at root
# admission and inherited by value; never accepted from tool arguments.
WORK_KIND_OWNER = "owner"
WORK_KIND_CONSCIOUSNESS = "consciousness"
WORK_KINDS = (WORK_KIND_OWNER, WORK_KIND_CONSCIOUSNESS)


def wake_cause(metadata: Any) -> str:
    """The typed wake cause of a consciousness turn, ``""`` for anything else."""
    source = metadata if isinstance(metadata, Mapping) else {}
    cause = str(source.get("wake_cause") or "").strip()
    return cause if cause in WAKE_CAUSES else ""


def is_own_clock_wake(metadata: Any) -> bool:
    """A consciousness turn its own clock started (the census's only "live wake")."""
    return is_consciousness_origin(metadata) and wake_cause(metadata) == WAKE_CAUSE_OWN_CLOCK


def is_focus_wake(metadata: Any) -> bool:
    """A consciousness turn focused on a place room."""
    return is_consciousness_origin(metadata) and wake_cause(metadata) == WAKE_CAUSE_FOCUS


def work_kind(metadata: Any) -> str:
    """Whose work this is: ``owner`` only with a positive owner fact, else ``consciousness``.

    Order: the host-minted ``work_kind`` stamp; a consciousness origin; an owner
    ingress mark. Unknown provenance is not the owner's.
    """
    source = metadata if isinstance(metadata, Mapping) else {}
    stamped = str(source.get("work_kind") or "").strip()
    if stamped in WORK_KINDS:
        return stamped
    if is_consciousness_origin(source) or any(key in source for key in (
        "presence", "presence_binding_authority", "presence_root_carrier",
    )):
        return WORK_KIND_CONSCIOUSNESS
    if source.get("owner_ingress") or source.get("origin_message_ref") or source.get("origin_suppressed"):
        return WORK_KIND_OWNER
    return WORK_KIND_CONSCIOUSNESS


FOCUS_TRANSPORT_KEY = "focus_transport"
# A run declared the work its own (``mine``); inherited with the consciousness stamp, never from a template.
OWN_DECLARED = "own_declared"
FOCUS_ROUTE_FIELDS = ("provider", "account_id", "conversation_id", "thread_id")


def focus_evidence(focus: Any) -> Any:
    """Use the focus facts in evidence, including for a saved focus that carried transport inside it."""
    if isinstance(focus, Mapping) and "transport" in focus:
        return {key: value for key, value in focus.items() if key != "transport"}
    return focus


def consciousness_origin_metadata(parent_metadata: Any, *, started_root: bool = False,
                                  owner_basis: Any = None) -> Dict[str, Any]:
    """Copy host origin by value, never the wake identity itself.

    Children keep the root's kind/cause; independent roots use ``started``. A root a consciousness
    focus starts is its own work unless ``owner_basis`` is the host-verified cite of my human's words
    (``owner_words.cited_owner_basis``): no host flag and no argument mint owner kind. Such a root names the wake or
    own work it began in (``origin_wake_task_id``), so the Off notice can list it. The focus itself remains consciousness.
    """
    from copy import deepcopy

    source = parent_metadata if isinstance(parent_metadata, Mapping) else {}
    kind = work_kind(source)
    cited = started_root and is_consciousness_origin(source) and isinstance(owner_basis, Mapping) and owner_basis.get("basis") == "cited"
    if cited:
        kind = WORK_KIND_OWNER
    inherited = {"work_kind": kind}
    # Work a letter began keeps its link and agent author in all it starts (``peer_letters.CARRIED``).
    from ouroboros.peer_letters import CARRIED

    letter = CARRIED if isinstance(source.get("peer_letter"), Mapping) else ()
    for key in ("focus", "schedule_writer_kind", "origin_wake_task_id", *letter):
        if key in source:
            inherited[key] = deepcopy(source[key])
    focus = inherited.get("focus")
    transport = source.get(FOCUS_TRANSPORT_KEY) or (focus.get("transport") if isinstance(focus, Mapping) else None)
    if isinstance(transport, Mapping):
        inherited[FOCUS_TRANSPORT_KEY] = deepcopy(transport)
    if "focus" in inherited:
        inherited["focus"] = focus_evidence(focus)
    if wake_cause(source) or cited and not inherited.get("origin_wake_task_id"):
        inherited["origin_wake_task_id"] = str(source.get("task_id") or source.get("origin_wake_task_id") or "")
    if kind == WORK_KIND_OWNER:
        return inherited
    inherited["consciousness_cause"] = "started" if started_root else str(source.get("consciousness_cause") or wake_cause(source) or "started")
    if not is_consciousness_origin(source):
        return inherited
    return {**inherited,
        "initiator": CONSCIOUSNESS_INITIATOR,
        "usage_category": CONSCIOUSNESS_TASK_CATEGORY,
        "consciousness_autonomy": normalize_level(source.get("consciousness_autonomy")),
        **({OWN_DECLARED: True} if source.get(OWN_DECLARED) is True else {}),
    }


def declared_own_origin(caller_metadata: Any) -> Dict[str, Any]:
    """The stamp of a root or schedule its caller declared its own (``mine: true``), from any caller.

    The same stamp a consciousness-origin start carries: initiator, ``consciousness_task`` category,
    ``started`` cause and a level (the caller's own inside a consciousness tree, else the installed one),
    so the allowance, the own-task cap and the switch see it, plus ``own_declared`` (the scheduler keeps such
    a schedule due while own time is off). A time-born caller's scheduling fact rides on with the new author
    (``schedule_writer_kind``: the room's decision for timed work still binds); its old writer kind does not.
    A typed argument, never a text reading.
    """
    source = dict(caller_metadata) if isinstance(caller_metadata, Mapping) else {}
    if source.get("schedule_writer_kind"):
        source["schedule_writer_kind"] = WORK_KIND_CONSCIOUSNESS
    level = source.get("consciousness_autonomy") if is_consciousness_origin(source) else None
    return consciousness_origin_metadata({**source, "work_kind": WORK_KIND_CONSCIOUSNESS, OWN_DECLARED: True,
                                          "initiator": CONSCIOUSNESS_INITIATOR, "consciousness_autonomy": level},
                                         started_root=True)


def is_declared_own(metadata: Any) -> bool:
    """Own work a run declared (``mine``): consciousness origin and kind with the ``own_declared`` mark."""
    return (is_consciousness_origin(metadata) and work_kind(metadata) == WORK_KIND_CONSCIOUSNESS
            and isinstance(metadata, Mapping) and metadata.get(OWN_DECLARED) is True)


def is_own_work(metadata: Any) -> bool:
    """Work positively recorded as the mind's own: a consciousness origin of consciousness kind, declared or not.
    The fact the Off/Panic dispatch hold reads (``consciousness_carriers.is_autonomous_work``); anything else,
    unknown provenance included, is not the mind's own."""
    return is_consciousness_origin(metadata) and work_kind(metadata) == WORK_KIND_CONSCIOUSNESS


def schedule_author(record: Any) -> str:
    """Assignment provenance, never the text supplier or a legacy last editor."""
    if not isinstance(record, Mapping):
        return "unknown"
    origin = record.get("writer_origin")
    if is_declared_own(origin):
        return "own"  # legacy explicit declarations already meant assignment, not edit
    from ouroboros.peer_letters import letter_origin

    letter = letter_origin(origin)
    if letter and letter.get("place_id") and letter.get("letter_id"):
        return "owner" if origin.get("owner_adopted") is True else "peer"  # the host stamped letters before the writer flag
    if record.get("assignment_writer_recorded") is not True:
        return "unknown"
    if record.get("writer_kind") == WORK_KIND_OWNER:
        return "owner"
    return "own" if is_own_work(origin) else "unknown"


def schedule_owner_corpus(record: Mapping[str, Any]) -> list:
    """The one durable home of a schedule's owner words: its next occurrence's ``task.metadata.owner_corpus`` (a
    note's template holds only that metadata). The lifecycle stamp and the Off disclosure read nothing else."""
    corpus = ((record.get("task") or {}).get("metadata") or {}).get("owner_corpus") if isinstance(record, Mapping) else None
    return [row for row in corpus if isinstance(row, Mapping)] if isinstance(corpus, list) else []


def stamp_schedule_writer(record: Dict[str, Any], writer_kind: str, writer_metadata: Any,
                          *, started_root: bool, same_work: bool = False, agent: bool = False,
                          declare: bool = False, adopt: bool = False) -> None:
    """Persist the next occurrence's origin from host writer facts, never the template: the one rule of who a
    schedule row belongs to, which every writer calls (``record`` still holds the row's prior origin).

    Declared own work (``own_declared``): only ``declare`` (``mine``, at creation or re-assignment) declares a row,
    with the stamp ``declared_own_origin`` builds alone and no ``continuation_of`` (its runs take a task slot). An
    editor's inherited mark is never copied onto a row. A same-assignment operation keeps its exact stored
    provenance (including absence), for either door, even when the owner requested that step. The explicit owner action and a
    genuinely new agent assignment stamp a new origin. An agent replacing a declared row without an owner
    basis keeps the declaration with its current autonomy. The owner door's explicit ``adopt`` can change
    future assignment ownership without dropping a related letter's origin; that origin is not owner consent.
    """
    source = {key: value for key, value in (writer_metadata.items() if isinstance(writer_metadata, Mapping) else ())
              if key != OWN_DECLARED}  # an editor's inherited mark is never copied onto a row
    if declare:
        record.pop("continuation_of", None)
        record.update(writer_kind=WORK_KIND_CONSCIOUSNESS, writer_origin=declared_own_origin(source),
                      assignment_writer_recorded=True)
        return
    basis = source.get("owner_basis") if started_root else None
    if same_work:
        return
    recorded = record.get("writer_origin")
    if agent and is_declared_own(recorded) and not source.get("owner_basis") and (
            writer_kind != WORK_KIND_OWNER):
        record.update(writer_kind=WORK_KIND_CONSCIOUSNESS, writer_origin=declared_own_origin(source),
                      assignment_writer_recorded=True)
        return
    if adopt:
        from ouroboros.peer_letters import CARRIED, letter_origin

        if letter_origin(recorded) is not None:
            source.update({key: recorded[key] for key in CARRIED if key in recorded})
    kind = WORK_KIND_OWNER if writer_kind == WORK_KIND_OWNER else WORK_KIND_CONSCIOUSNESS
    origin = consciousness_origin_metadata({**source, "work_kind": kind}, started_root=started_root, owner_basis=basis)
    if adopt and "peer_letter" in origin:
        origin["owner_adopted"] = True
    record.update(writer_kind=origin["work_kind"], writer_origin=origin, assignment_writer_recorded=True)


def _scheduled_writer_kind(record, raw_metadata) -> str:
    from ouroboros.schedule_contract import RESERVED_TEMPLATE_FIELDS

    writer_kind = record.get("writer_kind")
    if writer_kind not in {"owner", "consciousness"}:
        legacy = {k: v for k, v in raw_metadata.items() if k not in RESERVED_TEMPLATE_FIELDS}
        writer_kind = work_kind({"owner_ingress": record.get("source") == "owner", **legacy})
    return writer_kind


def schedule_requires_own_time(record: Mapping[str, Any]) -> bool:
    """The future admission rule, separate from who authored a legacy schedule.

    A timed task with positive, stored autonomous execution facts would already wait at the worker gate.
    Hold it before consuming its firing instead. Notes have no worker gate to carry forward.
    """
    origin = record.get("writer_origin")
    if is_declared_own(origin):
        return True
    if record.get("assignment_writer_recorded") is True:
        if record.get("writer_kind") == WORK_KIND_OWNER:
            return False
        if is_own_work(origin):
            return True
    if record.get("kind") == "notify":
        return False
    raw = (record.get("task") or {}).get("metadata")
    if not isinstance(raw, Mapping):
        raw = {}
    if "writer_origin" not in record and not is_consciousness_origin(raw):
        return False
    from ouroboros.schedule_contract import RESERVED_TEMPLATE_FIELDS

    metadata = {key: value for key, value in raw.items() if key not in RESERVED_TEMPLATE_FIELDS}
    stamp_scheduled_work({"metadata": metadata}, record, raw)
    return is_own_work(metadata)


def stamp_scheduled_work(task: Dict[str, Any], record: Mapping[str, Any], raw_metadata: Mapping[str, Any]) -> None:
    """Apply the stored host execution origin, distinct from assignment authorship on legacy rows."""
    from copy import deepcopy

    writer_kind = _scheduled_writer_kind(record, raw_metadata)
    task["metadata"].pop(OWN_DECLARED, None)  # only the host writer's origin may declare the fired work
    if "writer_origin" in record:
        for key in ("initiator", "usage_category", "consciousness_autonomy", "consciousness_cause",
                    "origin_wake_task_id", "focus", FOCUS_TRANSPORT_KEY):
            task["metadata"].pop(key, None)
    task["metadata"].update(deepcopy(record.get("writer_origin") or {}))
    task["metadata"].update(work_kind=writer_kind, schedule_writer_kind=writer_kind)


def apply_consciousness_authority(task: Dict[str, Any]) -> Dict[str, Any]:
    """Derive the level's two structural consequences onto a consciousness-origin task's metadata.

    Called BEFORE the contract is attached (``attach_task_contract`` reads
    ``metadata.disabled_tools`` into the contract when the contract has none).
    ``disabled_tools`` is only derived when the producer set none, so an
    explicit list (a test, a narrower parent) stands here, and dispatch adds
    Observe's current exclusions to it; the mode cap is always the level's.
    Any other task is returned untouched.
    """
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else None
    if metadata is None or not is_consciousness_origin(metadata):
        return task
    level = normalize_level(metadata.get("consciousness_autonomy"))
    metadata["consciousness_autonomy"] = level
    if metadata.get("disabled_tools") is None:
        metadata["disabled_tools"] = disabled_tools_for(level)
    metadata["runtime_mode_cap"] = runtime_mode_cap_for(level)
    task["metadata"] = metadata
    return task


def task_disabled_tools(task: Mapping[str, Any]) -> frozenset[str]:
    """Every name a task record withholds: its own list, its metadata's and its contract's; at
    dispatch the registry adds Observe's current exclusions."""
    metadata = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    contract = task.get("task_contract") if isinstance(task.get("task_contract"), Mapping) else {}
    if not contract and isinstance(metadata.get("task_contract"), Mapping):
        contract = metadata["task_contract"]
    names: set[str] = set()
    for source in (task, metadata, contract):
        raw = source.get("disabled_tools")
        if isinstance(raw, (list, tuple)):
            names.update(str(name).strip() for name in raw if str(name).strip())
    return frozenset(names)


def task_mode_capped_light(task_metadata: Any) -> bool:
    """Whether a task carries the light per-task cap (an Act/Observe consciousness tree). The
    cap is the LEVEL's, not the install's: such a tree may write, but never into its own
    repository — a self_worktree child or a system-repo patch integration is refused in every
    install mode, the mutative-subagent toggle included (В21=A, PLAN §5.4)."""
    metadata = task_metadata if isinstance(task_metadata, Mapping) else {}
    return str(metadata.get("runtime_mode_cap") or "").strip().lower() == "light"


def effective_runtime_mode(install_mode: str, task_metadata: Any) -> str:
    """The stricter of the install's runtime mode and the task's ``runtime_mode_cap``.

    Rank light < advanced < pro < cyber_pro (``settings_scales``). The three
    light gates of the tool dispatcher read this instead of the bare install
    mode; ``get_runtime_mode()`` itself never changes.
    """
    from ouroboros.runtime_mode_policy import runtime_mode_at_least

    metadata = task_metadata if isinstance(task_metadata, Mapping) else {}
    cap = str(metadata.get("runtime_mode_cap") or "").strip().lower()
    if cap in VALID_RUNTIME_MODES and runtime_mode_at_least(str(install_mode), cap):
        return cap
    return str(install_mode)


def task_runtime_mode(ctx: Any) -> str:
    """The mode the running work acts under: the install's, narrowed by the work's own cap.

    What this work may CHANGE of Ouroboros asks here. How far the install's file tools reach, what they read and the
    guards against a slip of the hand follow the install and ask ``get_runtime_mode()``."""
    from ouroboros.config import get_runtime_mode

    return effective_runtime_mode(get_runtime_mode(), getattr(ctx, "task_metadata", None))


def is_observe_origin(task_metadata: Any) -> bool:
    """Whether this task runs under a consciousness wake at the Observe level.

    The one predicate every dispatch-time narrowing asks, so "what Observe is"
    is decided here rather than re-derived, slightly differently, per call site.
    """
    metadata = task_metadata if isinstance(task_metadata, Mapping) else {}
    return (is_consciousness_origin(metadata)
            and normalize_level(metadata.get("consciousness_autonomy")) == LEVEL_OBSERVE)


def observe_argument_refusal(task_metadata: Any, name: str, args: Mapping[str, Any]) -> str:
    """The refusal text for an Observe call whose ARGUMENTS ask for mutation; '' to allow.

    Observe keeps the names in ``OBSERVE_ARGUMENT_NARROWED`` visible because each
    has a genuine read-only or own-work use. This is the seam that stops the
    same name from carrying back the authority the level removed: a write root
    outside its own drive, a mutating child, a writing delegated session. The
    positive path is deliberately left open — a refusal here is about the
    arguments, never about the tool.

    The protected dispatch guard asks this on every call, so it also carries the
    narrowings Act shares: below Full, ``configure_presence`` lists and inspects
    places (``PLACE_READ_ACTIONS``), ``skill_sources`` lists sources only (``action="list"``),
    and ``switch_model`` writes no room, new-work or Main choice
    and no standing route preference.
    """
    tool = str(name or "").strip()
    values = args if isinstance(args, Mapping) else {}
    metadata = task_metadata if isinstance(task_metadata, Mapping) else {}
    if (tool == "configure_presence" and is_consciousness_origin(metadata)
            and normalize_level(metadata.get("consciousness_autonomy")) != LEVEL_FULL
            and str(values.get("action") or "") not in PLACE_READ_ACTIONS):  # exact, as the tool matches it
        return (
            "⚠️ RESOURCE_CONSTRAINT_BLOCKED: below Full autonomy a wake lists and inspects "
            "places, it does not change one; your human changes a place on its sheet or by "
            "a word in Main, a Full wake with configure_presence."
        )
    if (tool == "skill_sources" and is_consciousness_origin(metadata)
            and normalize_level(metadata.get("consciousness_autonomy")) != LEVEL_FULL
            and str(values.get("action") or "list").strip().lower() != "list"):
        return (
            "⚠️ RESOURCE_CONSTRAINT_BLOCKED: below Full autonomy a wake lists skill sources, "
            "it does not add, re-trust or remove one; your human changes sources in Extensions -> "
            "Sources or by a word in Main, a Full wake with skill_sources."
        )
    if (tool == "switch_model" and is_consciousness_origin(metadata)
            and normalize_level(metadata.get("consciousness_autonomy")) != LEVEL_FULL):
        # Two distinct owner surfaces: a model choice lives in the Model capsule, a
        # standing route preference in Costs -> Provider preferences (its Clear).
        standing = (" Standing route preferences stay too; your human clears one with Clear "
                    "in Costs -> Provider preferences.")
        if str(values.get("scope") or "") in {"room", "new", "main"}:
            return (
                "⚠️ RESOURCE_CONSTRAINT_BLOCKED: below Full autonomy a wake does not change Main, "
                "a room's model or the model new work starts on; your human changes them in the "
                "Model capsule or by a word in Main, a Full wake may carry the cite."
                + (standing if str(values.get("route_scope") or "").strip().lower() == "standing" else "")
            )
        if str(values.get("route_scope") or "").strip().lower() == "standing":
            return (
                "⚠️ RESOURCE_CONSTRAINT_BLOCKED: below Full autonomy a wake does not save or clear "
                "a standing route preference; your human clears one with Clear in Costs -> Provider "
                "preferences or answers by a word in Main, a Full wake may carry the cite."
            )
    if not is_observe_origin(task_metadata):
        return ""
    if tool in {"write_file", "edit_text"}:
        # The file tools already confine a resolved path inside the chosen base;
        # this decides which base Observe may choose at all.
        root = str(values.get("root") or "active_workspace").strip()
        if root not in OBSERVE_WRITE_ROOTS:
            return (
                "⚠️ RESOURCE_CONSTRAINT_BLOCKED: Observe may write its own task_drive or "
                "artifact_store only; use the cognitive-memory or project-note tools for "
                "everything else it wants to keep."
            )
    elif tool == "schedule_subagent":
        surface = str(values.get("write_surface") or "").strip().lower()
        if surface not in ("", "read_only") or bool(values.get("may_mutate")):
            return (
                "⚠️ RESOURCE_CONSTRAINT_BLOCKED: Observe may schedule read-only research "
                "children only; omit write_surface and may_mutate."
            )
    elif tool == "delegate_start":
        # An omitted access is the READ-ONLY shape here (``_derive_authority``
        # pins it), so only an explicit write request is refused; the default
        # root spelled out is the omitted one.
        if (str(values.get("root") or "").strip() not in {"", "active_workspace"}
                or str(values.get("access") or "").strip().lower() == "workspace_write"):
            return (
                "⚠️ RESOURCE_CONSTRAINT_BLOCKED: Observe may start a delegated read-only "
                "research session only; leave root active_workspace and access readonly."
            )
    elif tool == "manage_schedules":
        if str(values.get("action") or "list").strip().lower() == "update":
            return (
                "⚠️ RESOURCE_CONSTRAINT_BLOCKED: Observe may list, get, disable, delete or restore "
                "schedules, not rewrite one; report the change you would make."
            )
    return ""
