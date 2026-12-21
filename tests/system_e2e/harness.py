"""SystemHarness — the Ф0 skeleton of the v7next deep-integration suite (plan §8).

Not a test module (pytest collects ``test_*.py`` only) — this is the machinery the
``tests/system_e2e/test_*`` scenario modules drive: a KEYLESS isolated real-server
stack (roast F21), a scriptable loopback stub model whose review-organ branch sits
BEFORE the finalization-turn check (roast F22 / plan §8), and readers for the durable
artifacts every scenario asserts against. The direct precedent is
``tests/fixtures_e2e_cancellation.py`` on the ``ouroboros_v7_wip`` reference branch
(same split, same stub idiom, same 0600 settings write); this file generalizes it from
the cancellation protocol to the whole system surface and hardens the egress story.

KEYLESS LANE CONTRACT (F21). The mock lane must be structurally unable to spend money
or leak an operator credential into a child the scenarios do not control:

* the isolated ``settings.json`` is built from scratch (never copied from live
  settings), pins EVERY model-slot key the tree declares
  (``provider_models.ACTIVE_MODEL_SETTING_KEYS`` + legacy) so a new upstream slot is
  pinned by construction, and carries exactly one "credential" — the loopback stub's
  non-secret placeholder pair;
* ``KeylessIsolatedServer`` strips every provider credential the tree knows about
  (``server_runner._PROVIDER_ENV_KEYS`` ∪ ``provider_models.ALL_PROVIDER_CREDENTIAL_KEYS``)
  plus all proxy variables from the child environment, ON TOP of the base
  ``IsolatedServer`` sanitization — the base ``_is_secret_env_key`` deliberately
  EXEMPTS provider keys (benchmark servers need them), which for this lane is exactly
  the ANTHROPIC_API_KEY hole the plan names;
* an un-pinned slot therefore routes to a slug whose provider has no credential and
  fails loudly instead of silently reaching a paid provider.

Full egress interception (socket-level deny + evidence) is Ф4 scope, not Ф0.
"""

from __future__ import annotations

from tests import _dialogue as dialogue_test

import contextlib
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from devtools.benchmarks.common.server_runner import (  # noqa: E402
    IsolatedServer,
    _PROVIDER_ENV_KEYS,
    _api,
    _api_status,
    _is_secret_env_key,
    alarm_deferred,
    supervisor_state_is_ready,  # noqa: F401 (re-export: THE readiness contract)
)
from ouroboros.provider_models import (  # noqa: E402
    ACTIVE_MODEL_SETTING_KEYS,
    ALL_PROVIDER_CREDENTIAL_KEYS,
    CONNECTIONS_KEY,
    LEGACY_MODEL_SETTING_KEYS,
    PROVIDER_KINDS,
)
from ouroboros.tools.scope_review_contract import SCOPE_REQUIRED_ITEMS  # noqa: E402
from tests.candidate_checkout import (  # noqa: E402
    CandidateCheckout, CandidateError, assert_served_candidate,
    require_candidate_interpreter, verify_checkout,
)

LANE_MOCK = "mock"
LANE_CONTAINER = "container"  # real Docker through an explicitly named context (test_s39)

# The scenario inventory of this suite (plan §8) — the manifest is DATA and the pin
# is a gen/verify pair: an id losing its test is red (a scenario must be retired
# deliberately, not by deletion), and a NEW ``test_s<N>_*`` test without a manifest
# row is red too (an undeclared scenario is invisible to the lane budget).
# Scenarios land WITH their phases (roast F22); Ф0 carried S1-S2, Ф4 lane 1 adds the
# first mandatory surfaces (plan §8: boot/identity/WS, egress hardening first,
# typed tools + safety, cost-truth).
SCENARIOS = {
    "S1": ("boot / identity / WS chat / port-file / task contract smoke", LANE_MOCK),
    "S2": ("review-organ smoke: commit_reviewed triad+scope on a doc-only diff", LANE_MOCK),
    "S3": ("egress hardening: poisoned parent credentials never reach the server tree", LANE_MOCK),
    "S4": ("typed tools + safety: protected-path denial has zero side effects", LANE_MOCK),
    "S5": ("cost-truth (ABI-3): public task projections carry honest-only cost names", LANE_MOCK),
    # Ф4 wave 2 (plan §8: subagent-дерево, cancellation, managed update core).
    "S6": ("subagent tree: lineage truth, wait_tasks quiescence, child-result handoff, root cost rollup", LANE_MOCK),
    "S7": ("cancellation: live task -> typed cancelled terminal, owed answer, honest cost, drained intents", LANE_MOCK),
    "S8": ("cancellation cascade: parent+child torn down with no orphan processes in the live tree", LANE_MOCK),
    "S9": ("managed update ff on a local managed repo: dirty-work stash insurance + honest boot-finalize", LANE_MOCK),
    "S10": ("managed update rollback: typed future/null-marker refusals + byte-for-byte tree restore", LANE_MOCK),
    # Ф4 wave 3b (plan §8: delegated transport + skills lifecycle).
    "S11": ("delegated transport: full nanny run over FakeClaudexorDaemon, wire/custody truth, typed refusals", LANE_MOCK),
    "S12": ("delegated no-orphans: SIGKILL mid-run -> boot holds saved parent and preserves live run -> later boot settles its completion once, one physical attempt", LANE_MOCK),
    # S13 carries TWO tests: the full lifecycle across a restart, and the
    # hot-adoption variant that removes the restart (W3B-F1) — enable after boot
    # must reach the workers already running, not only the pool's next generation.
    "S13": ("skills lifecycle E2E: payload -> stub review -> grants -> enable -> dispatch -> disable/delete + Model Experience; hot-adoption variant: enable after boot dispatches in an ALREADY-SPAWNED worker with no restart", LANE_MOCK),
    # Ф4 wave 3a (plan §8: commit triad+scope after critical feedback +
    # stale-rejection; the two enforcement classes it once pinned became one when
    # Blocking retired). Renumbered at integration: the parallel
    # wave-3b lane claimed S11-S13 first; S14 (plan review) retired with its engine.
    "S15": ("commit triad+scope, critical feedback: red verdicts return before Git, the author's explicit continuation goes over them with a durable override, commit lands", LANE_MOCK),
    "S16": ("commit triad+scope, revision: a red outcome returns before Git (HEAD unmoved), an identical resubmit returns it again at $0, the revised diff's clean PASS returns first too and lands on the author's continuation; post-verdict revalidation", LANE_MOCK),
    # S17 (the acceptance loop) retired with the task-acceptance machine.
    # Ф4 wave 4 (plan §8 remainder: update variations, chat-lineage cancel,
    # absorb kill-recovery, delegated interactive answer).
    "S18": ("managed update carrier path: diverged fork, span-confined VERSION conflict auto-resolved, carriers transferred to the official version", LANE_MOCK),
    "S19": ("managed update conflicting: typed budget refusal at the assisted gate, tree byte-identical, dirty work restored", LANE_MOCK),
    "S20": ("managed update crash mid-apply: boot-finalize honesty across stash-crash / half-written tx / applied-but-unrestarted", LANE_MOCK),
    "S21": ("cancellation with chat lineage: outbox-delivered receipt, chat.jsonl row, cancel_receipt block, intent forensics", LANE_MOCK),
    "S22": ("evolution absorb kill-recovery: explicit Cyber Pro in-place authoring, SIGKILL after the reviewed commit, markerless boot reconcile absorbs once, never twice", LANE_MOCK),
    "S23": ("delegated interactive answer: waiting_on_user -> delegate_answer -> run continues; wire + custody truth", LANE_MOCK),
    # Ф4 wave 5: the MUTATING delegated runs the earlier waves carried and never
    # landed (ADOPTION row DEFER-E2E-DELEG-MUT). The one delegation branch that
    # changes the owner's tree on behalf of an external harness.
    "S24": ("delegated MUTATING run, clean pull-in: private snapshot provisioned, harness edits it, containment facts read from the attempt record, integrate_delegated_patch(apply) stages into the live workspace — which is untouched until that call", LANE_MOCK),
    "S25": ("delegated MUTATING run, conflicting pull-in: the live tree drifts on a patched path, apply is REFUSED typed, and snapshot + patch survive as the nanny's own resolution material", LANE_MOCK),
    # v7 follow-up Ф1 (sprint plan §5.1 Ф1-B, D-05 chat-turn addressability): the
    # in-process DIRECT-CHAT turn — no queue row, no worker process — stopped by
    # the owner through the same cancel endpoint the UI drives, caught MID-ROUND
    # on an event-gated model hold (ModelGate), never a timed race.
    "S26": ("direct-chat owner stop: an in-flight direct turn is addressable (running list + activity snapshot), stop-now mid-round records intent and answers 202 pending (teardown_unconfirmed) with the cooperative control armed ONCE (a repeat is idempotent), the turn ends at its next step with ZERO further model rounds under the owner-stop reason, the chat concludes, custody settles already_settled against the turn's own terminal, and a later stop is the typed 404", LANE_MOCK),
    "S27": ("ordinary Main/Project capability: real stdio MCP reads and writes, correct built-in room target, and a second native turn completes while the first model call is held", LANE_MOCK),
    # Serial addressed turns (owner 2026-09-23 21:12: the GENERAL capability of
    # continuable addressed participant turns, native children and session agents,
    # with an explicit end of participation; planning the first consumer). Stub
    # models prove the HOST wiring only — never a live model's or vendor's quality.
    "S28": ("serial addressed turns, NATIVE: A->B->A peer contributions through forward_to_worker + await_messages (a contribution does not end participation; FINAL only after the awaited reply), selected originals addressed to the planning parent and present in its plan evidence, sibling-only originals absent", LANE_MOCK),
    "S29": ("serial addressed turns, SESSION: one fake-engine run pauses twice; a native child's original is relayed byte-exact through delegate_answer free_text, the run resumes in the SAME session (continuation=same_session on every waiting payload, the re-wait included) and echoes the exact bytes; the codex-shaped input_required terminal names continuation=new_physical_run and is continued by a NEW start", LANE_MOCK),
    # Wave 8: the exact mid-run budget pause / owner Resume lifecycle (#1196) as a
    # real consumer: priced stub, tiny wallet, the ledger fence pauses the task
    # nonterminally under its own id; an increase wakes nothing; Resume grants once.
    "S30": ("exact budget pause -> owner Resume, MANAGED root: priced rounds hit the global ledger fence, the task parks nonterminal under its SAME id (durable paused row + PENDING _budget_pause carrier, no task_done, no paid wrap-up, /api/state budget_paused); Resume while exhausted is the typed 409; raising TOTAL_BUDGET alone wakes nothing (bounded watch); Resume after the increase mints ONE single-use grant, the loop consumes it, the task completes with cumulative rounds/spend and task_done exactly once; a repeated Resume is the typed 404", LANE_MOCK),
    "S31": ("exact budget pause -> owner Resume, DIRECT owner-chat turn: an ordinary WS chat turn hits the known-spend dispatch fence mid-turn, the live actor ends and its own record parks inline as the PENDING _budget_pause carrier with _is_direct_chat under the SAME id (no second actor, no task_done, no paid wrap-up; census direct_chat/budget_paused); a budget increase wakes nothing; Resume mints one grant, a pooled worker continues the checkpoint without a graceful-threshold refresh, and the turn concludes in the chat (durable chat row + keyed final frame over the same /ws); a repeated Resume is the typed 404", LANE_MOCK),
    "S32": ("exact budget pause survives the physical epoch: a paused MANAGED root rides a GRACEFUL server SIGTERM (the lifespan teardown's kill_workers ran: server_shutdown row) untouched — no task_done, no cancel, the same paused row and PENDING _budget_pause carrier in the final snapshot; the next boot parks the SAME id again unheld and un-dispatched (census budget_paused, public detail scheduled/budget_paused, Resume still the typed 409 while exhausted); after the increase one Resume grant completes the same id with cumulative rounds/spend", LANE_MOCK),
    # Presence resilience: Host responsiveness and turn custody under real waits.
    # FOUR tests: executor starvation alone, a held Host authentication alone,
    # both together, and the owner's Panic under the combined load.
    "S33": ("Presence waits keep owner controls answering: 12 events (2 held at the model, slot and same-conversation waits) on a 12-thread default executor and/or one held Host authentication; while held, /api/state, a v1 receipt and the owner's Stop (durable cancel intent, cancelled terminal) answer inside 10s/15s windows (health alone never passes); a disconnected turn and its retry are ONE model call and a later replay answers the same projection; Panic under the combined load ends the whole tree", LANE_MOCK),
    # #1539 own-body candidates: the smallest real consumer of the authoring seam.
    "S36": ("own-body candidate on a real server: the root's first body write in the installation's spelling binds a candidate, later repo/… and absolute serving spellings reach the same candidate files, the serving clone is byte-identical, a refused resume is the typed CANDIDATE_MISSING in the tool log, and a process in the candidate sees its isolated data root", LANE_MOCK),
    "S37": ("restart-bound adoption on one real server: a reviewed candidate commit, request_restart(adopt_commit) arms on the stop evidence, the in-place re-exec switches the clean serving checkout before its imports, generation B settles it adopted and verifies the restart on the serving SHA", LANE_MOCK),
    "S38": ("evolution crash between the candidate commit and its receipts: the supervisor's cycle commits in its candidate through the review organ (its clean outcome returned first, the commit its explicit continuation), the tree is SIGKILLed and the post-commit receipts removed; a fresh boot recovers the exact commit and its reviewed provenance at worker boot and does not absorb it (the serving checkout never held it)", LANE_MOCK),
    # Deployment: both container modes on real Docker, keyless (stub models through an exec relay).
    "S39": ("container lifecycle: the managed image boots a released seed into a body checkout and runtime venv on volumes (parent and split layouts), keeps code, packages and data across recreation, stays stopped after Panic until an owner start, refuses a mounted repository and a second container on shared data; the immutable image admits one server per data volume and, networkless, serves onboarding, a project, a task with a child and an artifact across a restart; an Update adding a local-wheel dependency survives an offline recreation, a task imports it, and rollback restores the old lock with the package disclosed", LANE_CONTAINER),
    # #1729/#1730 in real processes: the owner's doors on one live task that keeps its id (no retry exists since #1376).
    "S40": ("owner Pause / Resume / Stop on one live task, same id: after a Pause and a consumed Resume (and without them) the same id runs again and continues its saved work; a Pause of the running task fences its logical root, a model write served after the acceptance never lands while one before it did, one Resume reopens the tree and Stop ends it Cancelled with no late effect and no successor row", LANE_MOCK),
    "S41": ("live skill-smoke adapter: ordinary author, one independent rebuttal, immutable payload, true/unknown criticism red, tool-policy and identity controls", LANE_MOCK),
    "S42": ("direct Project turn across an application stop: a WS turn in a Project room writes in the room, the tree is SIGTERMed while its next model round is held, the next boot restores the same id with its saved working state, one owner Resume over HTTP releases the stop hold and the Project verification, and a worker continues the saved loop to a completed result carrying the continuation's answer; in a folderless room the resumed write still lands in the turn's task drive after a sibling start_task gives the room its first folder (#2547)", LANE_MOCK),
    "S43": ("the production-shaped stand, real half (tests/_stand.py; its counted half: tests/test_stand_counts.py): a root restored with paused trees, pending rows, held runs, schedules, markers, rooms and a story; real tasks, owner turns and a Presence burst held at the model; no server stack runs cognition (E1), the door and the controls answer and Panic ends the whole tree under load (E5, E9), the owner is answered with no pool: a worker storm, a refused spawn, a marker window (E7), Stop finalizes then kills a carrier (E9); WAL and PERSIST (E10)", LANE_MOCK),
    # #3396 in real processes: the launcher stops reading a running server's pipe.
    "S44": ("a server in the launcher's shape whose output pipe, once it is ready, is full and unread: a task still completes through its worker and Quit over the stop pipe exits 0 inside the launcher's grace; the base tree stalls on the same pipe", LANE_MOCK),
    # The first «Multibrain» step on the two-install stand (two_isolated_servers).
    "S45": ("two installations of one owner: introduction at both owner doors, a letter refused until the six digits are confirmed on each side, A's delegate_to_ouroboros letter becomes one link-key-authored root on B under its ceiling, B's ask_sender question wakes A asleep in delegate_wait and delegate_answer's answer wakes the same root, B's result returns into A's work; B never starts work on A, B's pause refuses A's next letter before any work and B's revocation makes A's key link_unknown", LANE_MOCK),
    "S46": ("two installations of one owner exchange standalone messages: B, which may not start work on A, writes A a note; with A's consciousness Off the note is saved in the link's room as heard, with no model call and no task there; with it On the next note starts one focus turn whose reply returns to B once, never as the owner's words, and each sender's room shows its words delivered only from the receiver's typed answer", LANE_MOCK),
    "S47": ("Linux terminal: discover the running installation, join the caller's Project, steer a held turn and render its progress, detach before the answer, then reopen saved history and recall the answer in a new turn", LANE_MOCK),
}

MOCK_SLUG = "openai-compatible::mock-model"
# The three DISTINCT reviewer slugs of the per-seat scenarios: seat t<i> rides
# ``<MOCK_SLUG>-t<i>``, so ``default_slot_binder`` (the wire ``model`` field) names
# the seat that made the call and a ReviewScript step can answer per seat.
DISTINCT_MOCK_MODEL_IDS = tuple(f"mock-model-t{i}" for i in (1, 2, 3))

# ---------------------------------------------------------------------------
# Prompt markers the stub classifies review-organ calls by (roast F22).
#
# These are VERBATIM literals from the tree under test and WILL drift with upstream:
#   REVIEWER_SLOT_MARKER   — ouroboros/review_execution.py::_render_prompt_parts
#   TRIAD_USER_MARKER      — ouroboros/tools/review.py::_dispatch_unified_review
#   TWO_PART_SURFACE       — ouroboros/triad_review.py::REVIEW_OUTPUT_SHAPES (the commit gate's
#                            native inspection episode names it on its "Surface:" line)
#   PLAN_REVIEW_MARKER     — ouroboros/tools/plan_packet.py::_ROLE (the stable prompt's first line)
#   NATIVE_EPISODE_MARKER  — ouroboros/review_native_episode.py::episode_prompt
# The default-lane marker-pin test greps them out of the source files so drift is a
# named test failure, not a silently mute stub.
# ---------------------------------------------------------------------------
REVIEWER_SLOT_MARKER = "You are an independent Ouroboros reviewer slot."
TRIAD_USER_MARKER = "Review the staged diff and context provided in the instructions above."
# The one wave's native inspection episode (one brief, two parts — contract B):
# classified by the surface NAME on its prompt line, never by a packet marker.
TWO_PART_SURFACE = "multi_model_review"
SKILL_REVIEW_MARKER = "You are performing a SKILL review, not a repo-commit review."
PLAN_REVIEW_MARKER = (
    "You are one independent participant of the council that weighs an INTENTION before the work"
)
# Deliberately the FIRST source line of the two-literal prompt head only: the
# marker-pin test greps the SOURCE file, where the concatenated sentence is
# split across adjacent string literals.
NATIVE_EPISODE_MARKER = (
    "You are an independent Ouroboros reviewer slot running a bounded"
)
FINALIZATION_MARKERS = ("[OWNER_STOP]", "[FINALIZE_NOW]")

# The native inspection episode names its surface on a dedicated prompt line
# (review_native_episode.episode_prompt); the stub parses it so an advisory
# pre-review episode and any future native surface classify by NAME.
_SURFACE_LINE_RE = re.compile(r"^Surface: ([A-Za-z_]+)$", re.MULTILINE)

# A pool row delivers as a packet or as a native episode (catalog ``delivery``),
# and both forms of ONE surface answer that surface's output contract — so the
# stub names the native episode by the SAME kind as the surface's packet: a
# scripted verdict or a call count reaches a native seat and a packet seat alike.
# The native skill-review episode carries only the dynamic tail of the skill
# pack (skill_review_passes: the stable prefix with SKILL_REVIEW_MARKER stays
# behind); its surface line is the only name it has. An unknown surface stays a
# typed ``native_episode``.
_NATIVE_SURFACE_KINDS = {
    TWO_PART_SURFACE: "two_part_review",   # the commit gate's one brief of two parts (contract B)
    "skill_review": "skill_review",
    "advisory_review": "advisory_review",
}

MARKER_SOURCES = {
    REVIEWER_SLOT_MARKER: "ouroboros/review_execution.py",
    TRIAD_USER_MARKER: "ouroboros/tools/review_multi_model.py",   # TRIAD_USER_TURN: the one literal the send and the admission share
    SKILL_REVIEW_MARKER: "ouroboros/tools/review_skill.py",
    PLAN_REVIEW_MARKER: "ouroboros/tools/plan_packet.py",
    NATIVE_EPISODE_MARKER: "ouroboros/review_native_episode.py",
}
# The finish door's two ways of naming the retained answer (``loop_delivery._delivery_control_prompt`` and
# ``hold_completion_response``), read by ``retained_answer_selection``.
RETAINED_ANSWER_MARKERS = ("The complete answer is retained as ", "Retained answer_sha256=")
MARKER_SOURCES.update({marker: "ouroboros/loop_delivery.py" for marker in RETAINED_ANSWER_MARKERS})


# ---------------------------------------------------------------------------
# Opt-in gate
# ---------------------------------------------------------------------------

def lane_enabled(lane: str) -> bool:
    selected = str(os.environ.get("OUROBOROS_E2E_DEEP") or "").strip().lower()
    return selected == lane


def require_lane(lane: str) -> None:
    if not lane_enabled(lane):
        pytest.skip(
            f"set OUROBOROS_E2E_DEEP={lane} to run the {lane} deep-integration lane "
            "(spawns a real isolated server; see tests/system_e2e/)"
        )


# ---------------------------------------------------------------------------
# Message flattening: review prompts arrive as block lists (cached_prompt_blocks),
# agent-loop prompts as plain strings — marker checks must see both.
# ---------------------------------------------------------------------------

def message_text(message) -> str:
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(block.get("text") or "")
            for block in content
            if isinstance(block, dict)
        )
    return ""


_NOTICE_END_LINE = re.compile(r"\[END SYSTEM NOTICE(?: [1-9]\d*)?\]")


class NoticeFrameError(AssertionError):
    """A user turn opens with the local notice's own header but not with its whole frame: an unexpected wire."""


def _opens_paged(text: str) -> str:
    """The end line a paged local send's first message names (the notice's whole header, and that end line nowhere
    after it), else ""."""
    from ouroboros.llm_messages import HOST_CONTEXT_NOTICE_LOCAL, LOCAL_NOTICE_END

    lead, trail = HOST_CONTEXT_NOTICE_LOCAL.split(LOCAL_NOTICE_END)
    opening = "[SYSTEM NOTICE]\n" + lead
    named = _NOTICE_END_LINE.match(text, len(opening)) if text.startswith(opening) else None
    paged = named and text.startswith(trail + "\n\n", named.end()) and text.find("\n" + named.group(0), named.end()) < 0
    return named.group(0) if paged else ""


def _paged_notice(text: str, end: str):
    """How a user turn of a paged local send (``ouroboros.local_request_pages``) carries the notice: ``"skip"`` for its
    host text alone (the first message, which opens with the notice's header and holds no end line, or a later page
    under its continuation header), the person's text after the end line for the turn's message (its continuation
    header, the rest, the end line ``end`` its first message named, a blank line), None for any other text. The end
    line is one neither the record nor the person's words hold (``local_notice_end``): its first occurrence ends it."""
    from ouroboros.local_request_pages import PAGE_HEAD, TURN_HEAD

    if text.startswith(PAGE_HEAD):
        return "skip"
    if text.startswith(TURN_HEAD):
        closing = text.find("\n" + end + "\n\n")
        if closing < 0:
            raise NoticeFrameError(f"a turn's message without its end line {end}: {text[:200]!r}")
        return text[closing + len(end) + 3:]
    return None


def _after_local_notice(text: str):
    """``text`` past the host context notice it opens with, framed exactly as ``ouroboros.llm_messages.local_notice``
    frames it (``[SYSTEM NOTICE]``, ``HOST_CONTEXT_NOTICE_LOCAL`` naming the end line, a blank line, the body, the end
    line), and the blank line ``_opened_by_notice`` puts before the person's content; None when ``text`` does not open
    with that header. The end line is the one the header names: ``local_notice_end`` picks one neither the body nor the
    content holds, so its first occurrence after the header closes the notice and a quoted end line stays content."""
    from ouroboros.llm_messages import HOST_CONTEXT_NOTICE_LOCAL, LOCAL_NOTICE_END

    lead, trail = HOST_CONTEXT_NOTICE_LOCAL.split(LOCAL_NOTICE_END)
    opening = "[SYSTEM NOTICE]\n" + lead
    if not text.startswith(opening):
        return None
    named = _NOTICE_END_LINE.match(text, len(opening))
    if not named or not text.startswith(trail + "\n\n", named.end()):
        raise NoticeFrameError(f"local notice header without its end line: {text[:200]!r}")
    end = named.group(0)
    closing = text.find("\n" + end, named.end() + len(trail) + 2)
    if closing < 0:
        raise NoticeFrameError(f"local notice never reaches its end line {end}: {text[:200]!r}")
    rest = text[closing + 1 + len(end):]
    if rest and not rest.startswith("\n\n"):
        raise NoticeFrameError(f"local notice end line {end} not followed by a blank line: {rest[:200]!r}")
    return rest[2:]


def _without_local_notice(message: dict) -> dict:
    """The first non-system message of a call with the local notice cut off, every other byte of it kept: a string
    content (the notice alone, or leading it), or a list whose first text part leads with it or is it."""
    content = message.get("content")
    if isinstance(content, str):
        rest = _after_local_notice(content)
        return message if rest is None else {**message, "content": rest}
    if isinstance(content, list) and content and isinstance(content[0], dict) and isinstance(content[0].get("text"), str):
        rest = _after_local_notice(content[0]["text"])
        if rest is None:
            return message
        parts = ([{**content[0], "text": rest}] if rest else []) + list(content[1:])
        return {**message, "content": parts}
    return message


def turn_texts(body: dict) -> list:
    """A model call's user rows, in order, as the stub's actor reads them. A local route (a loopback stub names
    llama.cpp) opens the call's first message after the system one with the host context notice (#4571:
    ``ouroboros.llm_messages.project_local_system_prefix``: memory, the works at hand and recent activity, closed by
    the end line its header names), so other works' inputs and markers ride in front of the turn's own. That notice,
    and only it, is cut off by its exact frame, from that first message only; every other row stays whole, an owner's
    words that begin like host text included (each stub still finds its own work by its own marker). A row with no
    text left (a notice alone) is not listed. A half-framed notice raises ``NoticeFrameError``. These stands are
    loopback (local) routes, where the notice is always sent: on a route that sends none, a first message that itself
    begins with a whole quoted notice frame would lose that quote, so a stand on another route must not use this
    reader unchanged. The strict-template
    copy of #4770 (adjacent user turns joined by ``\\n\\n---\\n\\n``) keeps the notice at the same place. A paged send
    (``ouroboros.local_request_pages``) carries the notice over several messages: its pages are skipped, and the turn's
    own message keeps what follows the end line (the person's words, then the host rows glued after them)."""
    texts, first, paged = [], True, ""  # paged: the end line of a paged send whose turn's message is still ahead
    for message in body.get("messages") or []:
        if not isinstance(message, dict) or message.get("role") == "system":
            continue
        if first:
            first = False
            if message.get("role") == "user":
                if paged := _opens_paged(message_text(message)):
                    continue  # host text alone: the notice goes on in the messages after it
                message = _without_local_notice(message)
        elif paged and message.get("role") == "user":
            cut = _paged_notice(message_text(message), paged)  # a later page, or the turn's message after the end line
            if cut == "skip":
                continue
            if cut is not None:
                message, paged = {**message, "content": cut}, ""
        if message.get("role") != "user":
            continue
        text = message_text(message)
        if text.strip():
            texts.append(text)
    if paged:  # a header without its end line and no turn's message after it: a half-framed notice
        raise NoticeFrameError(f"local notice never reaches its end line {paged}")
    return texts


def stand_inputs(body: dict) -> list[tuple[str, str]]:
    """Input heads for the browser stands' marker-routed model stubs, not a parser for arbitrary owner text.

    These fixtures put their prompts on the first line of a user row. Bracketed and heading-led rows are context
    in this fixture grammar (Reply, program history, clock, return facts, etc.), except the named input frames
    below. Never look inside such a row or split on TURN_SEPARATOR: a quoted body can contain that separator too.
    Keep only the input line for evidence, excluding any host suffix, quote, image or history glued after it.
    """
    from ouroboros.loop_messages import _owner_marked_content

    tag = _owner_marked_content("").rstrip()
    inputs = []
    for index, text in enumerate(turn_texts(body)):
        text = text.lstrip()
        if text == tag or text.startswith((tag + " ", tag + "\n")):
            kind, text = "live", text[len(tag):].lstrip()
        elif index == 0 and text.startswith("[OBJECTIVE_AUTHOR] "):
            # An authored objective starts after the closed heading (context.build_user_content).
            head, end, text = text.partition(" [/OBJECTIVE_AUTHOR]\n\n")
            if not end or "\n" in head:
                continue
            kind = "objective"
        elif index == 0 and text.startswith("[CONTINUE] Continue was requested for task "):
            kind = "continue"  # owner_continue.work_order_text; its predecessor's words are not this input
        elif text.startswith(("[", "#")):
            continue
        else:
            kind = "plain"
        inputs.append((kind, text.partition("\n")[0]))
    return inputs


def stand_marker(inputs, identify):
    """Newest separate opening supersedes earlier ones; an unmarked live follow-up keeps its current work."""
    for kind, line in reversed(inputs):
        marker = identify(line)
        if marker or kind != "live":
            return marker
    return ""


def stand_prompt_facts(inputs):
    """Capture the opening and recent input heads, independently of which marker the stand selected."""
    shown = inputs if len(inputs) <= 4 else inputs[:1] + inputs[-3:]
    return {"inputs": [{"kind": kind, "text": line[:512], "chars": len(line), "clipped": len(line) > 512}
                       for kind, line in shown], "omitted": len(inputs) - len(shown)}


def body_text(body: dict) -> str:
    return "\n".join(message_text(m) for m in (body.get("messages") or []))


def classify_call(body: dict) -> str:
    """Name the branch a chat-completion body belongs to.

    Returns one of: ``safety``, ``skill_review``, ``two_part_review``, ``triad_review``,
    ``reviewer_slot``, ``plan_review``, ``advisory_review``, ``native_episode``,
    ``finalization``, ``agent``. ORDER MATTERS (roast F22):
    every review-organ branch is checked BEFORE the finalization-turn check,
    because a review packet may quote a transcript that itself contains a
    finalization marker — a stub that answered such a packet with a final chat
    answer would silently break the review organ mid-scenario. The native
    inspection episode (a TOOL-BEARING review call — review_native_episode)
    must also be classified here, or it would fall through to the agent branch
    and eat a scenario's script steps.
    """
    fmt = body.get("response_format")
    if isinstance(fmt, dict) and fmt.get("type") == "json_object":
        return "safety"
    user_tail = "\n".join(
        message_text(m) for m in (body.get("messages") or [])
        if isinstance(m, dict) and m.get("role") == "user"
    )
    full = body_text(body)
    # Skill review FIRST among the marker branches: its pack embeds whole
    # governance docs and the payload under review, either of which could quote
    # another branch's marker; its own opening sentence is the most specific.
    if SKILL_REVIEW_MARKER in full:
        return "skill_review"
    if TRIAD_USER_MARKER in user_tail:
        return "triad_review"
    if PLAN_REVIEW_MARKER in full:
        return "plan_review"
    if NATIVE_EPISODE_MARKER in full:
        match = _SURFACE_LINE_RE.search(full)
        return _NATIVE_SURFACE_KINDS.get(match.group(1) if match else "", "native_episode")
    if REVIEWER_SLOT_MARKER in full:
        return "reviewer_slot"
    if any(marker in full for marker in FINALIZATION_MARKERS):
        return "finalization"
    return "agent"


# Every kind the review-organ/safety branch owns: calls of these kinds never
# consume an agent script step or a ReplayModel fixture row, and a scenario's
# ReviewScript may override their canned answers.
REVIEW_KINDS = frozenset({
    "safety", "two_part_review", "triad_review", "reviewer_slot",
    "plan_review", "advisory_review", "native_episode",
})


# ---------------------------------------------------------------------------
# Canned review-organ verdicts (all-clean). Shapes come from the tree's own parsers:
# triad — triad_review.REVIEW_JSON_ARRAY_CONTRACT ([] + NO_FINDINGS sentinel);
# two-part — triad_review.REVIEW_TWO_PART_OBJECT_CONTRACT: one object {change, change_clean,
# coupling}, the coupling matrix per scope_review_contract.normalize_scope_items (required
# matrix, every row carries a reason); reviewer slot — review_execution's "Return JSON
# with keys" list.
# ---------------------------------------------------------------------------

TRIAD_CLEAN_TEXT = "[]\nNO_FINDINGS"


def canned_review_answer(kind: str) -> dict | None:
    """The canned assistant message for a review-organ/safety ``kind``, else None.

    ONE derivation shared by ``ScriptedStubModel`` (via ``scripted_completion``) and
    ``ReplayModel``: both models must answer the review organ identically, and the
    review-organ branch must sit BEFORE any script/fixture consultation (roast F22).
    """
    if kind == "safety":
        return {"role": "assistant",
                "content": json.dumps({"status": "SAFE", "reason": "stub"})}
    if kind == "two_part_review":
        return {"role": "assistant", "content": two_part_clean_text()}
    if kind in ("triad_review", "skill_review"):
        return {"role": "assistant", "content": TRIAD_CLEAN_TEXT}
    if kind == "reviewer_slot":
        return {"role": "assistant", "content": reviewer_slot_clean_text()}
    if kind == "plan_review":
        # The planning organ's reply contract (plan_packet.PLAN_REPLY_CONTRACT, parsed by
        # plan_record.parse_reply): prose plus the participant's own objections and
        # withdrawals; a clean answer raises nothing. Nobody votes, so no verdict token.
        return {"role": "assistant", "content": json.dumps(
            {"prose": "Stub participant: no objection to starting as planned.", "objections": [], "withdrawn": []})}
    if kind in ("advisory_review", "native_episode"):
        # The advisory episode's clean predicate (triad_review.empty_array_is_verified_clean)
        # accepts the bare empty array + NO_FINDINGS sentinel as a verified-clean verdict.
        return {"role": "assistant", "content": TRIAD_CLEAN_TEXT}
    return None


def skill_review_clean_text() -> str:
    """All-PASS skill-review verdict over the tree's OWN checklist items.

    The item list is imported from the skill subject module (its ``SKILL_REVIEW_ITEMS``
    is the closed list a finding may name),
    so an upstream checklist change re-derives the canned verdict instead of
    silently failing coverage. Lazy import: the skill-review module tree is heavy
    and only skill scenarios pay for it.
    """
    from ouroboros.tools.review_skill import SKILL_REVIEW_ITEMS

    return json.dumps([
        {
            "item": item,
            "verdict": "PASS",
            "severity": "advisory",
            "reason": "Stub skill reviewer: checked and clean for the scripted E2E payload.",
        }
        for item in SKILL_REVIEW_ITEMS
    ])


def two_part_clean_text() -> str:
    """Contract B, all clean: no change findings and a full PASS coupling matrix."""
    return json.dumps({
        "change": [], "change_clean": True,
        "coupling": [
            {
                "item": item,
                "verdict": "PASS",
                "severity": "advisory",
                "reason": "Stub coupling reviewer: checked and clean for this scripted smoke diff.",
            }
            for item in sorted(SCOPE_REQUIRED_ITEMS)
        ],
    })


def reviewer_slot_clean_text() -> str:
    return json.dumps({"verdict": "PASS", "findings": [], "summary": "stub reviewer slot: clean."})


class ReviewScript:
    """Ordered per-kind verdict queues for review-organ calls (wave 3a).

    The wave-1 stub answers every review-organ call with the canned ALL-CLEAN
    verdict; the review-surface scenarios need the organ to say something else
    first (a REVISE plan finding, a critical triad FAIL)
    and only then converge. A ReviewScript maps ``kind`` (a ``REVIEW_KINDS``
    member) to an ORDERED queue of verdicts; each review call of that kind
    consumes one entry, and an exhausted or absent queue falls back to the
    canned all-clean answer — so a scenario scripts exactly the red rounds it
    means to and the organ converges by construction.

    Entry forms: ``str`` (assistant content), ``dict`` (full assistant
    message), or ``callable(body) -> str | dict | None`` — the same
    dynamic-argument contract script steps use (a hook may also carry a
    scenario side effect, e.g. mutating the staged tree to prove the
    post-verdict freshness gate; ``None`` falls back to canned).
    ``served`` records ``(kind, message)`` in consumption order;
    ``assert_consumed()`` is the integrity gate a scripted-review scenario must
    end with (an unserved red verdict = the organ never ran = red).
    """

    def __init__(self, steps: dict) -> None:
        unknown = sorted(set(steps or {}) - REVIEW_KINDS)
        if unknown:
            raise ValueError(f"ReviewScript kinds must be review-organ kinds: {unknown}")
        self.steps = {kind: list(queue) for kind, queue in (steps or {}).items()}
        self.served: list = []

    def __call__(self, kind: str, body: dict):
        queue = self.steps.get(kind)
        if not queue:
            return None
        step = queue.pop(0)
        if callable(step):
            step = step(body)
        if step is None:
            return None
        message = ({"role": "assistant", "content": str(step)}
                   if isinstance(step, str) else dict(step))
        self.served.append((kind, message))
        return message

    def consumed(self) -> bool:
        return not any(self.steps.values())

    def assert_consumed(self) -> None:
        leftover = {kind: len(queue) for kind, queue in self.steps.items() if queue}
        assert not leftover, f"ReviewScript verdicts never served: {leftover}"


_RETAINED_ANSWER_RE = re.compile("(?:" + "|".join(map(re.escape, RETAINED_ANSWER_MARKERS)) + ")([0-9a-f]{64})")
_TAIL_OWNER_SOURCE_RE = re.compile(r'"owner_source_sha256": "([0-9a-f]{64})"')


def retained_answer_selection(body: dict) -> dict | None:
    """The author's selection of its held answer, when the host has just returned a final at the finish door.

    Since #3280 the one pre-delivery notice also fires on a turn whose only effect is a written file (a write no
    longer counts as its own check). That notice leaves the next tool-less answer fresh
    (``loop_delivery._note_delivery_facts``): prose answered again is delivered as written. A hold that arms
    delivery control (a result review, a refused selection) still holds prose (``selection_required``) until the
    author selects complete bytes or the retained ``answer_sha256`` with ``finish_task``, as a model obeying the
    control prompt does. ``None`` unless the rows after the last assistant row name a retained answer and
    ``finish_task`` is offered, so an ordinary round still reads its script."""
    if not any((row.get("function") or {}).get("name") == "finish_task" for row in body.get("tools") or []
               if isinstance(row, dict)):
        return None
    messages = [m for m in body.get("messages") or [] if isinstance(m, dict)]
    last = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
    tail = "\n".join(message_text(m) for m in messages[last + 1:])
    retained = _RETAINED_ANSWER_RE.findall(tail)
    if not retained:
        return None
    arguments = {"action": "finish", "answer_sha256": retained[-1]}
    owner = _TAIL_OWNER_SOURCE_RE.findall(tail)
    if owner:
        arguments["acceptance_subject"] = {"owner_source_sha256": owner[-1]}
    return {"tool": "finish_task", "arguments": arguments}


def scripted_completion(body: dict, seq: int, script_next, final_answer: str,
                        review_next=None, *, select_retained: bool = False) -> tuple[str, dict]:
    """The stub's whole decision function, pure so the default lane can pin it.

    ``script_next`` is a callable returning the next scripted tool step (or None when
    the script is exhausted); it is only consulted on plain agent turns. A step may
    itself be a CALLABLE ``step(body) -> step-dict`` — the wave-2 dynamic-argument
    contract: a scenario cannot know a server-minted child task id statically, so the
    step derives its arguments from the prompt the server actually sent (e.g. parse
    the ``schedule_subagent`` receipt out of the transcript to build ``wait_tasks``
    arguments). ``review_next(kind, body)`` (wave 3a, usually a ``ReviewScript``)
    may override the canned answer of a review-organ call; it is consulted ONLY for
    ``REVIEW_KINDS`` — the review-organ branch still sits BEFORE the finalization
    check and review calls still never consume agent script steps. With
    ``select_retained`` a round the finish door returned selects the held answer
    (``retained_answer_selection``) instead of consuming a step. Returns
    ``(kind, message)`` where message is the OpenAI-style assistant message.
    """
    kind = classify_call(body)
    if review_next is not None and kind in REVIEW_KINDS:
        scripted = review_next(kind, body)
        if scripted is not None:
            return kind, scripted
    canned = canned_review_answer(kind)
    if canned is not None:
        return kind, canned
    if kind == "finalization":
        return kind, {"role": "assistant", "content": final_answer}
    step = (retained_answer_selection(body) if select_retained and body.get("tools") else None)
    if step is None:
        step = script_next(body) if body.get("tools") else None
    if callable(step):
        step = step(body)
    if step is None:
        return "final", {"role": "assistant", "content": final_answer}
    if "final" in step:
        return "final", {"role": "assistant", "content": str(step["final"])}
    call = {"name": str(step["tool"]),
            "arguments": json.dumps(step.get("arguments") or {})}
    return "agent", {
        "role": "assistant", "content": "still working",
        "tool_calls": [{"id": f"call_{seq}", "type": "function", "function": call}],
    }


class ModelGate:
    """An event-gated HOLD on the loopback model: "the model is still thinking".

    An owner-control scenario needs a turn that is provably INSIDE a model round
    when the owner acts, and that stays there until the scenario says otherwise —
    a stub answering in microseconds cannot be caught mid-round, and a latency
    sleep would only turn the catch into a race. ``match(body)`` selects the
    call to hold: the FIRST match sets ``arrived`` (the scenario's proof that the
    round is in flight) and blocks that request thread until the scenario sets
    ``release`` — bounded by ``timeout``: expiry sets ``timed_out`` and raises
    ``TimeoutError`` in the request thread (the held call fails loudly), so a
    broken scenario fails by name instead of hanging the lane or silently
    resuming the round. Every later match passes through untouched; ``matched``
    counts them all (the scenario's "how many rounds did this turn get" fact)
    and ``held`` stays at one. The hold runs OUTSIDE the model's call lock (see
    ``LoopbackModelServer.do_POST``), so unrelated calls and the scenario's own
    readers (``kinds()``) never wait behind it.
    """

    def __init__(self, match, *, timeout: float = 180.0) -> None:
        self.match = match
        self.timeout = float(timeout)
        self.arrived = threading.Event()
        self.release = threading.Event()
        self.matched = 0
        self.held = 0
        self.timed_out = False
        self._lock = threading.Lock()

    def __call__(self, body: dict) -> None:
        if not self.match(body):
            return
        with self._lock:
            self.matched += 1
            if self.held:
                return
            self.held += 1
        self.arrived.set()
        if not self.release.wait(self.timeout):
            self.timed_out = True
            raise TimeoutError(
                f"ModelGate: the scenario never released the held round within {self.timeout:.0f}s")


class StubHttpError(Exception):
    """A scenario's deliberate provider failure: the model answers this HTTP status
    instead of a completion (a 503 is the provider's own transient refusal), never
    the loud ``e2e_script_error`` 500 of a broken step."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = int(status)


class LoopbackModelServer:
    """Shared HTTP plumbing of the loopback OpenAI-compatible model servers.

    Subclasses implement ``_answer(body, seq) -> (kind, message)``; this base owns the
    socket, the /models capability answer, the call ledger and the completion
    envelope, using JSON or complete SSE according to the request. One base,
    two models (``ScriptedStubModel`` / ``ReplayModel``), so the wire shape and
    the window evidence can never drift between them.
    """

    def __init__(self, *, latency_sec: float = 0.0, gate: "ModelGate | None" = None) -> None:
        self.latency_sec = latency_sec
        self.gate = gate
        self.window_tokens = 2_000_000  # what /models advertises (below); a test may set its own before the first probe
        self.calls: list = []          # (kind, body) in arrival order
        self._lock = threading.Lock()
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 - stdlib callback name
                if self.path.rstrip("/").endswith("/models"):
                    # The default is >=1M ON PURPOSE: the capability-evidence /models probe stores
                    # this as a CONFIRMED window, which (a) sizes the triad fit
                    # budget (a 400K window under the cold 1.65 density floor caps
                    # input at ~202K — BELOW the ~226K governance pack, so every
                    # commit_reviewed would return without a verdict, nothing
                    # dispatched), and (b) keeps the seats' absolute output reserves
                    # (reviewer_window). A window is sizing only, never a condition
                    # of a review's authority (owner 2026-09-17, BIBLE P3).
                    return self._send({"data": [
                        {"id": model_id, "max_model_len": outer.window_tokens}
                        for model_id in outer._model_ids()
                    ]})
                if self.path == "/props":
                    # Names its program, as llama.cpp's own document does (``server_window.PROGRAM_DOCUMENTS``): a
                    # private compatible server that names none sends only with its connection's consent.
                    return self._send({"default_generation_settings": {"n_ctx": outer.window_tokens}, "total_slots": 1})
                self.send_error(404)

            def do_POST(self):  # noqa: N802 - stdlib callback name
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads((self.rfile.read(length) or b"{}").decode("utf-8"))
                except ValueError:
                    body = {}
                if not isinstance(body, dict):
                    body = {}
                if outer.gate is not None:
                    # Before the call lock on purpose: a held round must not
                    # block the model's other callers or the scenario's readers.
                    outer.gate(body)
                if outer.latency_sec:
                    time.sleep(outer.latency_sec)
                try:
                    completion = outer._completion(body)
                except StubHttpError as exc:
                    return self._send({"error": {"message": str(exc), "type": "server_error"}}, status=exc.status)
                except Exception as exc:  # a scenario-script bug must fail LOUDLY, never hang the client
                    import traceback

                    sys.stderr.write("LoopbackModelServer: scenario step raised\n" + traceback.format_exc())
                    return self._send({"error": {"message": f"scenario step raised {type(exc).__name__}: {exc}",
                                                 "type": "e2e_script_error"}}, status=500)
                return self._send(completion, stream=bool(body.get("stream")))

            def _send(self, payload, *, stream=False, status=200):
                content_type = "application/json"
                if stream:
                    content_type = "text/event-stream"
                    choices = []
                    for choice in payload["choices"]:
                        delta = dict(choice["message"])
                        if delta.get("tool_calls"):
                            delta["tool_calls"] = [dict(call, index=index)
                                                   for index, call in enumerate(delta["tool_calls"])]
                        choices.append({"index": choice["index"], "delta": delta,
                                        "finish_reason": choice["finish_reason"]})
                    common = {"id": payload["id"], "model": payload["model"],
                              "object": "chat.completion.chunk"}
                    frames = [{**common, "choices": choices},
                              {**common, "choices": [], "usage": payload["usage"]}]
                    data = ("".join("data: " + json.dumps(frame) + "\n\n" for frame in frames)
                            + "data: [DONE]\n\n").encode("utf-8")
                else:
                    data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                self.wfile.flush()

            def log_message(self, *_args):
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _model_ids(self) -> list[str]:
        return ["mock-model"]

    def _answer(self, body: dict, seq: int) -> tuple[str, dict]:
        raise NotImplementedError

    def _completion(self, body: dict) -> dict:
        with self._lock:
            seq = len(self.calls) + 1
            kind, message = self._answer(body, seq)
            self.calls.append((kind, body))
        return {
            "id": f"stub-{seq}",
            "object": "chat.completion",
            "model": str(body.get("model") or "mock-model"),
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    def kinds(self) -> list[str]:
        with self._lock:
            return [kind for kind, _ in self.calls]

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._server.shutdown()
        self._server.server_close()


class ScriptedStubModel(LoopbackModelServer):
    """Keep-alive OpenAI-compatible stub model with an ordered per-scenario script.

    Extends the ``StubModelServer`` idiom of the cancellation harness: instead of one
    fixed keepalive tool, a scenario hands the stub an ORDERED list of tool steps
    (``{"tool": name, "arguments": {...}}``); each plain agent turn consumes one step,
    and an exhausted script yields the tool-less final answer. Review-organ calls
    (triad / scope / reviewer-slot) NEVER consume script steps — they are
    classified by prompt markers and answered with canned all-clean verdicts, and that
    classification runs BEFORE the finalization-turn check (roast F22). Safety
    supervisor calls (json_object response_format) always get a SAFE verdict.

    Every call is recorded as ``(kind, body)`` in ``self.calls``; ``self.kinds()``
    gives the observed branch sequence a scenario asserts against.
    """

    def __init__(self, script=None, *, final_answer: str = "Final answer: scripted scenario complete.",
                 latency_sec: float = 0.0, review_script: "ReviewScript | None" = None,
                 gate: "ModelGate | None" = None, model_ids=None,
                 select_retained: bool = False) -> None:
        super().__init__(latency_sec=latency_sec, gate=gate)
        self.script = list(script or [])
        # Opt-in: a scenario whose turn writes and then answers plainly meets the finish door's one
        # notice (#3280); see ``retained_answer_selection``. Off by default so scripts that select
        # their own completion keep consuming their scripted finish_task step.
        self.select_retained = bool(select_retained)
        self.final_answer = final_answer
        self.review_script = review_script
        # As on ReplayModel: extra wire ids to advertise on /models, so the
        # capability-evidence window probe confirms a window for each distinct slot route.
        self._explicit_model_ids = [str(m) for m in model_ids] if model_ids else None
        self._script_index = 0

    def _model_ids(self) -> list[str]:
        if self._explicit_model_ids is not None:
            return sorted(set(self._explicit_model_ids) | {"mock-model"})
        return super()._model_ids()

    def _next_step(self, _body) -> dict | None:
        if self._script_index >= len(self.script):
            return None
        step = self.script[self._script_index]
        self._script_index += 1
        return step

    def _answer(self, body: dict, seq: int) -> tuple[str, dict]:
        return scripted_completion(body, seq, self._next_step, self.final_answer,
                                   review_next=self.review_script, select_retained=self.select_retained)

    def script_consumed(self) -> bool:
        with self._lock:
            return self._script_index >= len(self.script)


# ---------------------------------------------------------------------------
# ReplayModel — deterministic (lineage, slot, attempt)-bound fixtures (plan §8).
# ---------------------------------------------------------------------------

# Scenario prompts plant the lineage tag in the text the model sees (a task
# description flows into the agent prompt verbatim); the LAST occurrence wins so a
# child task's own tag beats a parent transcript quoting it.
LINEAGE_TAG_RE = re.compile(r"\[E2E-LINEAGE:([A-Za-z0-9_.-]+)\]")
REPLAY_ROOT_LINEAGE = "root"


def default_lineage_binder(body: dict) -> str:
    matches = LINEAGE_TAG_RE.findall(body_text(body))
    return matches[-1] if matches else REPLAY_ROOT_LINEAGE


def default_slot_binder(body: dict) -> str:
    """The slot identity is the requested model id — scenarios pin DISTINCT stub
    slugs per model slot in settings, so the wire's ``model`` field names the slot
    that made the call (no guessing from prompt shape)."""
    return str(body.get("model") or "")


class HeldStep:
    """Marker a CALLABLE ReplayModel step returns to serve ``step`` now and be
    consulted AGAIN on the next call of the same (lineage, slot).

    The attempt ordinal does not advance, so a wait that must repeat a
    timing-dependent number of times (until a mailbox delivery is visible in the
    transcript) keeps ONE fixture row instead of guessing the count — the
    ReplayModel twin of the wave-3a ``_Again`` hold for the scripted stub.
    ``assert_consumed()`` still requires the held row to have been served.
    """

    __slots__ = ("step",)

    def __init__(self, step: dict) -> None:
        self.step = step


class ReplayModel(LoopbackModelServer):
    """Loopback model whose every non-review answer is BOUND to (lineage, slot, attempt).

    The fixture is a mapping ``{(lineage, slot, attempt): step}`` where ``attempt`` is
    the 1-based ordinal of the fixture-consulted call for that (lineage, slot) pair,
    and ``step`` is one of::

        {"tool": name, "arguments": {...}}   # scripted tool call
        {"final": "answer text"}             # tool-less final answer
        {"message": {...}}                   # raw OpenAI-style assistant message
        callable(body) -> one of the above   # dynamic step (server-minted ids)

    A CALLABLE row is the wave-2 dynamic-argument contract shared with the scripted
    stub: it receives the request body and returns the concrete step, so a fixture
    can reference values only the server mints at runtime (a child task id, an exact
    result hash) by parsing them out of the transcript the model was actually shown.

    Review-organ and safety calls are answered canned (same branch order as the
    scripted stub, review BEFORE finalization — roast F22) and NEVER consume the
    fixture or advance attempt counters. A call with no fixture row is a MISS: it is
    recorded and answered with a loud text (so the server under test cannot hang),
    and ``assert_consumed()`` — which every ReplayModel scenario must call — fails on
    ANY miss and on ANY unconsumed fixture row (недоеденная фикстура = красный).

    ``model_ids`` overrides the /models advertisement for scenarios whose
    ``slot_binder`` returns compound slot names that are NOT wire model ids (the
    default derivation would then advertise garbage and omit the real ids the
    capability-evidence window probe needs).
    """

    def __init__(self, fixture, *, lineage_binder=None, slot_binder=None,
                 latency_sec: float = 0.0, model_ids=None) -> None:
        super().__init__(latency_sec=latency_sec)
        self.fixture = dict(fixture or {})
        for key in self.fixture:
            if not (isinstance(key, tuple) and len(key) == 3 and isinstance(key[2], int)):
                raise ValueError(f"ReplayModel fixture key must be (lineage, slot, attempt): {key!r}")
        self._lineage_binder = lineage_binder or default_lineage_binder
        self._slot_binder = slot_binder or default_slot_binder
        self._explicit_model_ids = [str(m) for m in model_ids] if model_ids else None
        self._attempts: dict = {}      # (lineage, slot) -> calls consulted so far
        self.consumed: list = []       # keys served, in order
        self.misses: list = []         # keys asked for but absent from the fixture

    def _model_ids(self) -> list[str]:
        if self._explicit_model_ids is not None:
            return sorted(set(self._explicit_model_ids) | {"mock-model"})
        # Advertise every slot slug the fixture names (plus the default), so the
        # capability-evidence /models probe confirms a window for each slot route.
        ids = {"mock-model"} | {str(slot) for _, slot, _ in self.fixture}
        return sorted(ids)

    def _answer(self, body: dict, seq: int) -> tuple[str, dict]:
        kind = classify_call(body)
        canned = canned_review_answer(kind)
        if canned is not None:
            return kind, canned
        lineage = str(self._lineage_binder(body))
        slot = str(self._slot_binder(body))
        attempt = self._attempts.get((lineage, slot), 0) + 1
        self._attempts[(lineage, slot)] = attempt
        key = (lineage, slot, attempt)
        step = self.fixture.get(key)
        if step is None:
            self.misses.append(key)
            return "replay_miss", {
                "role": "assistant",
                "content": f"REPLAY_MISS: no fixture row for {key!r} — the scenario "
                           "fixture and the server's call pattern disagree.",
            }
        self.consumed.append(key)
        if callable(step):
            step = step(body)
            if isinstance(step, HeldStep):
                self._attempts[(lineage, slot)] = attempt - 1  # consult this row again
                step = step.step
        if "message" in step:
            return "replay", dict(step["message"])
        if "final" in step:
            return "replay_final", {"role": "assistant", "content": str(step["final"])}
        call = {"name": str(step["tool"]),
                "arguments": json.dumps(step.get("arguments") or {})}
        return "replay", {
            "role": "assistant", "content": "still working",
            "tool_calls": [{"id": f"call_{seq}", "type": "function", "function": call}],
        }

    def assert_consumed(self) -> None:
        """The fixture-integrity gate every ReplayModel scenario must end with."""
        with self._lock:
            leftover = sorted(set(self.fixture) - set(self.consumed))
            misses = list(self.misses)
        problems = []
        if misses:
            problems.append(f"missed keys (no fixture row): {misses}")
        if leftover:
            problems.append(f"unconsumed fixture rows: {leftover}")
        assert not problems, "ReplayModel fixture mismatch: " + "; ".join(problems)


# ---------------------------------------------------------------------------
# Egress-hardening probes (Ф4: the mock lane must PROVE, not assume, that no
# provider credential reaches the child server process).
# ---------------------------------------------------------------------------

# Every way the runtime tree reads an environment variable by literal name.
_ENV_READ_RE = re.compile(
    r"""(?:os\.(?:environ(?:\.get)?[\[(]|getenv\()|\bruntime_setting\()\s*["']([A-Z0-9_]+)["']"""
)
_CREDENTIAL_SHAPE_RE = re.compile(r"(API_KEY|CREDENTIALS|TOKEN|SECRET|PASSWORD)")
RUNTIME_TREE_GLOBS = ("ouroboros/**/*.py", "supervisor/**/*.py", "server.py")


def runtime_credential_env_key_reads() -> set:
    """Every credential-shaped env key the RUNTIME TREE actually reads.

    Built from the source (not from a hand-kept list), so a provider credential
    added upstream tomorrow lands in the strip-coverage pin automatically instead of
    silently reaching a keyless child. Includes reads through ``os.environ[...]``,
    ``os.environ.get``, ``os.getenv`` and the task-captured ``runtime_setting``.
    """
    keys: set = set()
    for pattern in RUNTIME_TREE_GLOBS:
        for path in sorted(REPO_ROOT.glob(pattern)):
            try:
                source = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for name in _ENV_READ_RE.findall(source):
                if _CREDENTIAL_SHAPE_RE.search(name):
                    keys.add(name)
    # The resolver reads every kind's secret settings and the added-key rows by name through the
    # kind table, which no literal shows (``provider_connections.connection_values``).
    keys.update(flat for spec in PROVIDER_KINDS.values() for _field, flat, secret in spec.fields if secret)
    return keys | {CONNECTIONS_KEY}


def proc_environ(pid: int) -> dict:
    """The live environment of a running process (Linux /proc; POSIX-only probe)."""
    raw = pathlib.Path(f"/proc/{pid}/environ").read_bytes()
    env: dict = {}
    for chunk in raw.split(b"\x00"):
        if b"=" in chunk:
            key, _, value = chunk.partition(b"=")
            env[key.decode("utf-8", "replace")] = value.decode("utf-8", "replace")
    return env


def process_tree_pids(root_pid: int) -> list:
    """``root_pid`` plus every live descendant (Linux /proc children walk)."""
    pids, queue = [], [int(root_pid)]
    while queue:
        pid = queue.pop()
        pids.append(pid)
        for children_file in pathlib.Path(f"/proc/{pid}/task").glob("*/children"):
            try:
                queue.extend(int(child) for child in children_file.read_text().split())
            except (OSError, ValueError):
                continue
    return pids


def _read_proc_environ_bytes(pid) -> bytes:
    """Raw ``/proc/<pid>/environ`` bytes, or ``b""`` when it cannot be read.

    The single read seam of both /proc environ oracles below, so the empty-window
    behaviour they must survive can be pinned deterministically.
    """
    try:
        return pathlib.Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return b""


def wait_pid_env_value(pid: int, value: str, timeout: float = 10.0) -> bool:
    """True once ``/proc/<pid>/environ`` carries *value*, within a bounded window.

    THE POSITIVE ORACLE. ``Popen`` returns as soon as the exec SUCCEEDED — the
    CLOEXEC error pipe closes inside ``execve`` — but the kernel publishes the NEW
    image's ``env_start``/``env_end`` later in that same exec path, so a read that
    lands in that window sees an EMPTY environ for a live, correctly marked child.
    A positive claim ("this child carries the marker") must therefore poll THE ONE
    pid until its environ becomes readable or a deadline passes; scanning all of
    /proc again would only re-roll the same window against a moving target.

    The negative oracle (``pids_with_env_value`` as the no-orphans postcondition)
    deliberately keeps its SINGLE scan: an orphan that survived a teardown was
    execed long before the scan, so the post-exec window cannot hide it, while a
    wait there would only slow every clean teardown down.
    """
    needle = str(value).encode()
    deadline = time.monotonic() + float(timeout)
    while True:
        if needle in _read_proc_environ_bytes(pid):
            return True
        if not pathlib.Path(f"/proc/{pid}").exists():
            return False
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)


def pids_with_env_value(value: str) -> list:
    """Every live pid whose /proc environ carries *value* (readable procs only).

    The no-orphans oracle of the cancellation scenarios: every isolated-server
    descendant carries the scenario's unique ``OUROBOROS_DATA_DIR`` in its
    environment, so after a (cascade) cancel every pid this scan finds must still
    be INSIDE the live server tree — a killed worker's subprocess that survived
    teardown would show up here reparented outside it. Same-uid procs only by
    construction (/proc environ of other users is unreadable), which covers the
    whole tree an isolated server can have spawned.

    NEGATIVE-USE ORACLE: one scan, no waiting (see ``wait_pid_env_value`` for why
    a positive claim about a just-spawned child needs a bounded wait instead).
    """
    needle = str(value).encode()
    found = []
    for pid_dir in pathlib.Path("/proc").iterdir():
        if not pid_dir.name.isdigit():
            continue
        if needle in _read_proc_environ_bytes(pid_dir.name):
            found.append(int(pid_dir.name))
    return found


def secret_values_in_parent_env() -> dict:
    """{env key: value} for every non-trivial credential-shaped value the PARENT
    (pytest) environment currently carries — the values that must never be observed
    in a keyless child, regardless of what variable name they might travel under."""
    out = {}
    for key, value in os.environ.items():
        if not _CREDENTIAL_SHAPE_RE.search(key):
            continue
        if key in STRIPPED_PROVIDER_ENV_KEYS or _is_secret_env_key(key):
            if len(str(value or "").strip()) >= 8:  # too-short values collide by chance
                out[key] = str(value)
    return out


# ---------------------------------------------------------------------------
# Zero-side-effects snapshots (typed tools + safety surface)
# ---------------------------------------------------------------------------

def repo_tree_fingerprint(clone: pathlib.Path, tracked_paths: tuple = ()) -> dict:
    """A comparable snapshot of an isolated clone: HEAD, porcelain status, and the
    exact bytes-hash of every named tracked path. Denial-of-write scenarios take it
    before and after and require EQUALITY — zero side effects, not "looks clean"."""
    clone = pathlib.Path(clone)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(clone),
                          check=True, capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=str(clone),
                            check=True, capture_output=True, text=True).stdout
    hashes = {
        rel: hashlib.sha256((clone / rel).read_bytes()).hexdigest()
        for rel in tracked_paths
    }
    return {"head": head, "status": status, "hashes": hashes}


# ---------------------------------------------------------------------------
# Cost-truth (ABI-3): deep scan for the retired alias spellings in a PUBLIC
# projection. Keys come from the tree's own COST_ALIAS_PAIRS, never a literal.
# ---------------------------------------------------------------------------

def retired_cost_alias_paths(payload) -> list:
    from ouroboros.cost_projection import COST_ALIAS_PAIRS

    retired = {legacy for _honest, legacy in COST_ALIAS_PAIRS}
    found: list = []

    def walk(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in retired:
                    found.append(f"{path}.{key}")
                walk(value, f"{path}.{key}")
        elif isinstance(node, list):
            for index, value in enumerate(node):
                walk(value, f"{path}[{index}]")

    walk(payload, "$")
    return found


# ---------------------------------------------------------------------------
# Keyless isolated server (roast F21)
# ---------------------------------------------------------------------------

# Everything the child environment must NOT carry in the keyless lane. The env union
# closes the documented hole: IsolatedServer._is_secret_env_key EXEMPTS provider keys,
# so an inherited ANTHROPIC_API_KEY survives the base sanitization by design.
STRIPPED_PROVIDER_ENV_KEYS = frozenset(_PROVIDER_ENV_KEYS) | frozenset(ALL_PROVIDER_CREDENTIAL_KEYS) | {CONNECTIONS_KEY}
PROXY_ENV_KEYS = frozenset({
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
})


class KeylessIsolatedServer(IsolatedServer):
    """``IsolatedServer`` whose child env can never carry a provider credential.

    The base class keeps ``_PROVIDER_ENV_KEYS`` in the child on purpose (benchmark
    servers authenticate from them). This lane's contract is the opposite: the ONLY
    provider config a scenario server may see is what the scenario's settings.json
    says, and that file only ever names the loopback stub.

    Browser callers pass a CandidateCheckout to retain the dirty snapshot until
    its contained process tree is proven gone. Plain Path callers keep the
    mutable HEAD-clone contract used by self-modification E2E scenarios.
    """

    def __init__(self, clone, *args, **kwargs):
        self.candidate = clone if isinstance(clone, CandidateCheckout) else None
        self._candidate_container = None
        self._candidate_cleanup_error = ""
        super().__init__(self.candidate.path if self.candidate else clone, *args, **kwargs)

    def _env(self) -> dict:
        env = super()._env()
        for key in list(env):
            if key in STRIPPED_PROVIDER_ENV_KEYS or key in PROXY_ENV_KEYS:
                env.pop(key, None)
        return env

    def start(self, ready_timeout: float = 180):
        if self.candidate is None:
            return super().start(ready_timeout)
        from ouroboros.process_containment import ProcessContainer

        if self._candidate_container is not None or self._candidate_cleanup_error:
            raise CandidateError("CANDIDATE_CUSTODY: previous server tree was not released")
        verify_checkout(self.clone, self.candidate)
        self._patch_settings_ports()
        env = self._env()
        python = sys.executable
        if os.name == "nt":
            # As in the shared UI fixture, the base interpreter owns the serving
            # PID; the venv launcher would return a different parent PID.
            python = str(getattr(sys, "_base_executable", sys.executable))
            site = pathlib.Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages"
            if site.is_dir():
                env["PYTHONPATH"] = os.pathsep.join([str(site), env.get("PYTHONPATH", "")])
        require_candidate_interpreter(python, env, self.clone)
        self._candidate_container = ProcessContainer()
        self.candidate.hold()
        self.proc = None
        try:
            self.proc = self._candidate_container.spawn(
                [python, "server.py"], cwd=self.clone, env=env,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            self._wait_ready(ready_timeout)
            assert_served_candidate(self.base_url, self.clone, self.data_root,
                                    self.proc.pid, self.candidate)
        except BaseException:
            self.stop()
            raise
        return self

    def stop(self) -> None:
        if self.candidate is None:
            return super().stop()
        if self._candidate_cleanup_error:
            raise CandidateError(self._candidate_cleanup_error)
        container, self._candidate_container = self._candidate_container, None
        if container is None:
            return
        # A scenario's timeout alarm landing in here is held until the container is reaped: the
        # reap consumes its handles once, so an alarm inside it would leave members running.
        with alarm_deferred():
            try:
                try:
                    super().stop()
                finally:
                    try:
                        error = container.reap()
                    finally:
                        container.close()
                    if error:
                        raise CandidateError(f"CANDIDATE_RETAINED: process cleanup failed: {error}")
                    if self.proc is not None:
                        self.proc.wait(timeout=5)
            except BaseException as exc:
                from ouroboros.test_environment import retain_tree

                self._candidate_cleanup_error = f"CANDIDATE_RETAINED: {exc}"
                retain_tree(self.data_root, self._candidate_cleanup_error)
                raise
            self.candidate.release()


# The pool rows of ``keyless_review_catalog``: seat ``t<i>`` is catalog row
# ``review-t<i>`` — a reviewer's seat id IS its catalog row id, so the durable wave
# artifacts (plan-review actors, finding ids ``<row>:<id>``) name seats by these.
KEYLESS_REVIEW_ROWS = ("review-t1", "review-t2", "review-t3")
# The rows that deliver as PACKETS (contract A: the JSON array + NO_FINDINGS); the
# remaining row keeps the catalog default, a native inspection episode (contract B).
KEYLESS_PACKET_ROWS = KEYLESS_REVIEW_ROWS[:2]


def keyless_review_catalog(*, distinct_models: bool = False) -> str:
    """The ``OUROBOROS_SUBAGENTS`` catalog whose rows marked Reviewer are the whole
    review pool, every one an API route onto the loopback stub.

    The review pool is the enabled catalog rows marked Reviewer (``review_eligible``),
    and a never-configured catalog reads the factory reviewers instead: live
    OpenRouter routes that dispatch with no credential and deterministically block
    at pack assembly keyless. So the keyless lane pins THIS catalog. Three rows keep
    the shipped panel's width. The catalog itself is switched off: review stays on
    for rows marked Reviewer, while delegation stays as unconfigured as on a bare
    keyless install.

    The panel is MIXED on purpose: ``KEYLESS_PACKET_ROWS`` deliver as packets
    (``delivery: packet`` — the triad/skill packet the stub classifies
    by its marker) and the last row keeps the catalog default, a native inspection
    episode (the stub classifies it by its ``Surface:`` line). One wave therefore
    exercises both delivery classes end to end and their aggregate: a scripted red
    packet verdict blocks beside a clean native seat, and a hooked native seat
    (the post-verdict freshness probe) runs beside clean packets.

    ``distinct_models=True`` pins row ``review-t<i>`` to its own slug
    (``DISTINCT_MOCK_MODEL_IDS``) so a per-seat ReviewScript can tell the seats
    apart on the wire; the stub must advertise those ids (``model_ids``). A
    scenario that passes its own catalog owns its pool: it marks its own reviewers
    or reviews nothing — ``keyless_review_rows()`` are the rows to add to such a
    roster when the scenario still reviews.
    """
    return json.dumps({"enabled": False, "items": keyless_review_rows(distinct_models=distinct_models)})


def keyless_review_rows(*, distinct_models: bool = False) -> list:
    """The reviewer rows of ``keyless_review_catalog`` (see there), as catalog items."""
    items = []
    for i, row_id in enumerate(KEYLESS_REVIEW_ROWS, 1):
        row = {
            "subagent_id": row_id,
            "recommended_use": "Keyless reviewer on the loopback stub.",
            "route": {"kind": "api_model", "target_id": f"{MOCK_SLUG}-t{i}" if distinct_models else MOCK_SLUG},
            "review_eligible": True,
        }
        if row_id in KEYLESS_PACKET_ROWS:
            row["delivery"] = "packet"
        items.append(row)
    return items


# The stub's own connection: its address, its placeholder key, and the consent a scenario gives for a server that
# names no program (``ouroboros/llm_ollama_guard.py``). None of them is a provider credential.
STUB_CONNECTION_KEYS = frozenset(flat for _field, flat, _secret in PROVIDER_KINDS["openai-compatible"].fields)


def keyless_settings(stub: ScriptedStubModel, **overrides) -> dict:
    """The isolated settings.json for a keyless scenario server.

    Every model-slot key the TREE declares is pinned — un-listed keys default to the
    empty string (slot disabled / no fallback), the live loop slots to the stub slug,
    and the review pool through catalog rows marked Reviewer (``keyless_review_catalog``;
    the retired comma keys in the ACTIVE list are pinned empty for hygiene but are
    dropped by ``load_settings`` either way). Deriving the
    slot list from ``provider_models`` (instead of an enumerated literal, as the
    cancellation-harness precedent did) means an upstream slot added tomorrow is
    pinned by construction rather than silently defaulting to a live OpenRouter
    route. Overrides carrying a real provider credential are a scenario bug and are
    refused loudly.
    """
    forbidden = (set(ALL_PROVIDER_CREDENTIAL_KEYS) - STUB_CONNECTION_KEYS) & set(overrides)
    if forbidden:
        raise ValueError(
            f"keyless lane: overrides must not carry provider credentials: {sorted(forbidden)}"
        )
    cfg: dict = {key: "" for key in (*ACTIVE_MODEL_SETTING_KEYS, *LEGACY_MODEL_SETTING_KEYS)}
    cfg.update({
        # Disk-authored keys: config.apply_settings_to_env cannot author these from
        # the environment, so they have to be in the file, written fresh.
        "OUROBOROS_SAFETY_MODE": "off",
        "OUROBOROS_CONTEXT_MODE": "low",
        "OUROBOROS_RUNTIME_MODE": "light",
        "OUROBOROS_TASK_REVIEW_MODE": "off",
        "OUROBOROS_POST_TASK_EVOLUTION": "false",
        "OUROBOROS_MAX_WORKERS": 4,
        "TOTAL_BUDGET": 10.0,
        "OUROBOROS_PER_TASK_COST_USD": 10.0,
        "OPENAI_COMPATIBLE_BASE_URL": stub.base_url,
        "OPENAI_COMPATIBLE_API_KEY": "stub-key-not-a-credential",
        "OUROBOROS_SUBAGENTS": keyless_review_catalog(),
        # A fresh root with a ready provider would clone the skill hub from GitHub at boot
        # (#1995); no scenario is about the starter, so the lane stays off the network.
        "OUROBOROS_STARTER_SKILLS": "[]",
    })
    for slot in ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT"):
        cfg[slot] = MOCK_SLUG
    cfg.update(overrides)
    return cfg


def assert_settings_keyless(settings: dict) -> None:
    """Fail loudly if a scenario's settings smuggle a provider credential."""
    offending = sorted(
        key for key in settings
        if key in ALL_PROVIDER_CREDENTIAL_KEYS and key not in STUB_CONNECTION_KEYS and str(settings[key] or "").strip()
    )
    assert not offending, f"keyless settings carry provider credentials: {offending}"
    base = str(settings.get("OPENAI_COMPATIBLE_BASE_URL") or "")
    assert base.startswith("http://127.0.0.1:"), f"stub base_url is not loopback: {base!r}"


def clone_repo(destination: pathlib.Path) -> pathlib.Path:
    """One throwaway clone of the checkout under test.

    A clone (not the working tree) is what the runtime is allowed to run against: the
    server owns its repo directory, so an E2E server must never be pointed at a live
    worktree. The commit identity is pinned locally so reviewed-commit scenarios never
    depend on the operator's global git config.
    """
    clone = pathlib.Path(destination) / "clone"
    # Full-history transport clone: omit unreachable source objects, not history
    # or refs. No alternates; source deletion cannot invalidate this checkout.
    subprocess.run(["git", "clone", "--no-local", "-q", str(REPO_ROOT), str(clone)],
                   check=True, capture_output=True)
    subprocess.run(["git", "checkout", "-B", "ouroboros"], cwd=str(clone),
                   check=True, capture_output=True)
    subprocess.run(["git", "remote", "remove", "origin"], cwd=str(clone),
                   check=False, capture_output=True)
    subprocess.run(["git", "config", "user.name", "SystemHarness"], cwd=str(clone),
                   check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "system-harness@e2e.invalid"],
                   cwd=str(clone), check=True, capture_output=True)
    return clone


def write_settings_file(settings_path: pathlib.Path, settings: dict) -> None:
    """0600-before-content settings write (carried over from the v7_wip harness: a
    default-umask write_text once briefly published a live key world-readable; this
    lane never holds a live key, but the shape must not regress when a paid lane
    reuses it)."""
    fd = os.open(settings_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    if hasattr(os, "fchmod"):
        os.fchmod(fd, 0o600)  # O_CREAT's mode only applies on creation
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(settings, indent=2))
    if not hasattr(os, "fchmod"):
        os.chmod(settings_path, 0o600)


def start_server(clone, root, settings: dict, *, ready_timeout: float = 300) -> KeylessIsolatedServer:
    assert_settings_keyless(settings)
    # A body write prepares a candidate checkout under this root (#1539): keep it in the scenario.
    settings = {"OUROBOROS_SUBAGENT_WORKTREE_ROOT": str(pathlib.Path(root) / "worktrees"), **settings}
    data_root = pathlib.Path(root) / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    settings_path = data_root / "settings.json"
    write_settings_file(settings_path, settings)
    server = KeylessIsolatedServer(clone, data_root, settings_path)
    server.start(ready_timeout=ready_timeout)
    return server


# ---------------------------------------------------------------------------
# Two-install stand: A and B of one checkout, running at the same time.
# The seam the cross-install scenarios (the first «Multibrain» step: two installs
# of one owner meet and exchange work) build on. Each install is a full keyless
# stack of its own — data dir, ports, loopback stub — so nothing is shared but the
# clone they boot from.
# ---------------------------------------------------------------------------

class IsolatedInstall:
    """One install of the two-install stand: its server, its stub, and the names a
    cross-install scenario reads.

    ``base_url`` and ``data_dir`` are the install's OWN HTTP root and data root;
    ``api`` / ``api_status`` call that root over the same owner HTTP surface the UI
    drives (``server_runner._api`` / ``_api_status``), and ``submit`` posts a task
    to it and waits until the supervisor runs it. The wrapped ``server`` keeps the
    harness's stop / attestation / pid facts a scenario asserts after teardown, and
    ``stub`` is the install's own model-call ledger.
    """

    def __init__(self, server: KeylessIsolatedServer, stub: ScriptedStubModel) -> None:
        self.server = server
        self.stub = stub

    @property
    def base_url(self) -> str:
        return self.server.base_url

    @property
    def data_dir(self) -> pathlib.Path:
        return self.server.data_root

    def api(self, method: str, path: str, payload: dict | None = None, *, timeout: float = 60) -> dict:
        return _api(self.base_url, method, path, payload, timeout=timeout)

    def api_status(self, method: str, path: str, payload: dict | None = None, *, timeout: float = 60) -> dict:
        return _api_status(self.base_url, method, path, payload, timeout=timeout)

    def submit(self, description: str, **kwargs) -> str:
        return submit_running(self.server, description, **kwargs)


@contextlib.contextmanager
def two_isolated_servers(clone, root, *, ready_timeout: float = 300):
    """Two keyless installs (A, B) of one checkout, up AT THE SAME TIME; yields ``(a, b)``.

    Each install owns its data dir (``root/a``, ``root/b``), its free ports —
    ``IsolatedServer`` picks a fresh ``free_port()`` per server, never a shared or
    fixed one, so the two cannot race for a port — and its own loopback stub, so
    model calls and durable artifacts stay separate. Any engine dir a scenario
    installs lands under that install's own ``data_dir``. BOTH servers are stopped
    on exit, in ``finally``: when the second start fails the first is already up,
    and a half-built stand must never orphan the install that did start.
    """
    root = pathlib.Path(root)
    servers: list = []
    stubs: list = []
    try:
        installs = []
        for name in ("a", "b"):
            stub = ScriptedStubModel()
            stub.__enter__()
            stubs.append(stub)
            server = start_server(clone, root / name, keyless_settings(stub),
                                  ready_timeout=ready_timeout)
            servers.append(server)
            installs.append(IsolatedInstall(server, stub))
        yield installs[0], installs[1]
    finally:
        for server in reversed(servers):
            server.stop()
        for stub in reversed(stubs):
            stub.__exit__(None, None, None)


# ---------------------------------------------------------------------------
# ArtifactOracle: readers of the durable artifacts every scenario asserts against.
# Never an HTTP 200 on its own, never a harness exit code (AGENTS.md: the exit code
# is not the run status) — scenarios read back what the owner and watchdog read.
# ---------------------------------------------------------------------------

class ArtifactOracle:
    def __init__(self, data_root) -> None:
        self.data_root = pathlib.Path(data_root)

    def task_drive(self, task_id: str) -> "ArtifactOracle":
        """The oracle for a HEADLESS task's forked drive root.

        On this tree a headless task's ToolContext drive root is
        ``state/headless_tasks/<task_id>/data`` under the server's data root, so the
        durable review evidence (state/advisory_review.json, the
        advisory_review_bypassed event, the review ledger record) lands THERE, not in
        the server-level files. Falls back to the server root when the task has no
        forked drive (e.g. a direct-chat turn)."""
        forked = self.data_root / "state" / "headless_tasks" / str(task_id) / "data"
        return ArtifactOracle(forked) if forked.is_dir() else self

    # -- json state files ---------------------------------------------------

    def _json(self, relpath: str) -> dict:
        path = self.data_root / relpath
        if not path.exists():
            return {}
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}

    def queue_snapshot(self) -> dict:
        return self._json("state/queue_snapshot.json")

    def state(self) -> dict:
        return self._json("state/state.json")

    def advisory_review(self) -> dict:
        return self._json("state/advisory_review.json")

    def review_ledger_records(self) -> list:
        """Every review ledger record under this root (state/review_ledger/*.json)."""
        ledger = self.data_root / "state" / "review_ledger"
        return [self._json(f"state/review_ledger/{path.name}") for path in sorted(ledger.glob("*.json"))]

    def cancel_intents(self) -> dict:
        blob = self._json("state/cancel_intents.json")
        return blob.get("intents") if isinstance(blob.get("intents"), dict) else {}

    def terminal_deliveries(self) -> dict:
        """The owed-answer outbox (state/terminal_deliveries.json): the durable
        registry a cancel settles AGAINST — an unowed terminal answer is a contract
        violation, so cancellation scenarios read this file, not the chat."""
        return self._json("state/terminal_deliveries.json")

    def task_result(self, task_id: str) -> dict:
        from ouroboros.task_results import load_task_result
        return load_task_result(self.data_root, task_id) or {}

    def child_task_ids(self, parent_task_id: str) -> list:
        """Direct children from the canonical current-facts store (#1733)."""
        from ouroboros.task_store import task_facts
        return list(task_facts(self.data_root, where="parent_task_id=?", params=(str(parent_task_id),)))

    def copy_records(self) -> list:
        """Every private copy's record (``state/private_copies/<name>.json``, one file per copy)."""
        folder = self.data_root / "state" / "private_copies"
        return [self._json(f"state/private_copies/{path.name}") for path in sorted(folder.glob("*.json"))
                if not path.name.startswith(".")]

    def body_candidate(self, task_id: str = "") -> dict:
        """One authoring candidate; callbacks before submit returns may omit its owner."""
        rows = [row for row in self.copy_records()
                if row.get("kind") == "body_candidate" and (not task_id or row.get("task_id") == task_id)]
        assert len(rows) == 1, rows
        return rows[0]

    def tree_blackboard(self, root_task_id: str) -> list:
        """Rows of the task-tree ledger (task_trees/<root>/blackboard.jsonl)."""
        return self._jsonl(f"task_trees/{root_task_id}/blackboard.jsonl")

    # -- jsonl logs -----------------------------------------------------------

    def _jsonl(self, relpath: str, *, type_filter: str = "") -> list:
        path = self.data_root / relpath
        if relpath in {"logs/chat.jsonl", "logs/progress.jsonl"}:
            return [row for row in dialogue_test.log_rows(path)
                    if not type_filter or str(row.get("type") or "") == type_filter]
        if not path.exists():
            return []
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            if type_filter and type_filter not in line:
                continue  # cheap pre-filter, exact check below
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            if type_filter and str(row.get("type") or "") != type_filter:
                continue
            rows.append(row)
        return rows

    def events(self, event_type: str = "") -> list:
        return self._jsonl("logs/events.jsonl", type_filter=event_type)

    def supervisor_rows(self, row_type: str = "") -> list:
        return self._jsonl("logs/supervisor.jsonl", type_filter=row_type)

    def tools_rows(self) -> list:
        return self._jsonl("logs/tools.jsonl")

    def chat_bytes(self) -> bytes:
        path = self.data_root / "logs" / "chat.jsonl"
        return dialogue_test.log_bytes(path)

    def running_ids(self) -> set:
        return {
            str(row.get("id") or "")
            for row in (self.queue_snapshot().get("running") or [])
            if isinstance(row, dict)
        }

    def running_row(self, task_id: str) -> dict:
        """The published RUNNING row of ``task_id``, or ``{}`` when the snapshot names none."""
        return next((row for row in (self.queue_snapshot().get("running") or [])
                     if isinstance(row, dict) and str(row.get("id") or "") == str(task_id)), {})

    def pending_rows(self, task_id: str) -> list:
        """Every published PENDING row of ``task_id``: a task id owns at most one queue row."""
        return [row for row in (self.queue_snapshot().get("pending") or [])
                if isinstance(row, dict) and str(row.get("id") or "") == str(task_id)]

    # -- boot surface ---------------------------------------------------------

    def server_port(self) -> int:
        """The loopback port the server DURABLY claims (state/server_port).

        The port-file honesty check: this must equal the port the driver actually
        talks to — a stale or absent file strands every ``ouroboros`` CLI attach.
        """
        path = self.data_root / "state" / "server_port"
        try:
            return int(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return 0


def ws_url(server: IsolatedServer) -> str:
    """The WS chat endpoint of an isolated server (the SAME surface the SPA opens)."""
    return f"ws://{server.host}:{server.port}/ws"


# ---------------------------------------------------------------------------
# Small drivers
# ---------------------------------------------------------------------------

def wait_until(predicate, timeout: float, interval: float = 0.5):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval)
    return last


def submit_running(server: IsolatedServer, description: str, *,
                   workspace_root: str = "", timeout: float = 120) -> str:
    """Submit a task and wait until the supervisor actually has it RUNNING.

    ``workspace_root`` submits the task as an EXTERNAL-WORKSPACE task (the server's
    own submit sets ``workspace_mode=external`` with it), which is what gives its
    root agent the mutating delegated shape the delegation-mutation scenarios need.
    """
    task_id = server.submit(description, workspace_root=str(workspace_root or ""))
    assert task_id, "submit returned no task id"
    oracle = ArtifactOracle(server.data_root)
    running = wait_until(lambda: task_id in oracle.running_ids(), timeout)
    assert running, f"task {task_id} never reached the RUNNING set"
    return task_id


def conversation_turn_row(oracle: ArtifactOracle, task_id: str, *, timeout: float = 30) -> dict:
    """The RUNNING row of an owner Main/room turn, held by a conversation-lane worker carrier.

    Since #2654 an owner turn is not an in-process actor without a queue row: routing
    admits it to a ``WORKERS`` slot with ``lane="conversation"``
    (``supervisor/conversation_lane.py``), publishing its RUNNING row first and never
    PENDING, outside ``MAX_WORKERS`` and the folder lanes, with ``_execution_owner``
    naming its origin (``direct``) and carrier (``worker``); a ready carrier process
    holds it. Fails by name on a missing row (the retired in-process actor), a PENDING
    row, a project-lane or pooled row, a disclosed inline executor, or a slot no live
    custodied worker process backs. Returns the row with ``carrier_pid`` added.
    """
    from ouroboros.task_carrier import EXECUTOR_WORKER, LANE_CONVERSATION
    from tests._shared import live_worker_slots

    def held() -> dict:
        row = oracle.running_row(task_id)
        return row if row.get("worker_id") is not None else {}

    row = wait_until(held, timeout) or oracle.running_row(task_id)
    assert row, f"the turn {task_id} has no RUNNING row: {oracle.queue_snapshot().get('running')}"
    assert not oracle.pending_rows(task_id), f"the turn {task_id} is also PENDING: {oracle.pending_rows(task_id)}"
    owner = (row.get("task") or {}).get("_execution_owner") or {}
    assert (owner.get("kind"), owner.get("lane"), owner.get("executor")) == (
        "direct", LANE_CONVERSATION, EXECUTOR_WORKER), f"not a conversation-lane worker turn: {row}"
    assert row.get("worker_id") is not None, f"no carrier holds the turn {task_id}: {row}"
    slots = live_worker_slots(oracle.data_root)
    carrier = slots.get(int(row["worker_id"]))
    assert carrier, f"slot {row['worker_id']} of {task_id} has no live custodied worker process: {slots}"
    return {**row, "carrier_pid": carrier}


def wait_durable_result(oracle: ArtifactOracle, task_id: str, *, timeout: float = 180) -> dict:
    """Wait for ``task_results/<id>.json`` to reach a TERMINAL status and return it.

    The HTTP task view can report ``completed`` while the durable terminal write is
    still in flight behind post-task processing (observed live on this tree: the
    stored row said ``scheduled`` seconds after the API said ``completed``). A
    scenario that asserts the durable record must wait for the record, not for the
    HTTP answer.
    """
    terminal = {"completed", "failed", "cancelled", "rejected_duplicate"}
    stored = wait_until(
        lambda: (
            oracle.task_result(task_id)
            if str(oracle.task_result(task_id).get("status") or "") in terminal
            else None
        ),
        timeout,
    )
    assert stored, (
        f"task {task_id} durable result never reached a terminal status: "
        f"{oracle.task_result(task_id)!r}"
    )
    return stored
