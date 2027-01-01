"""Structural contracts for the semantic-no-op core tool extraction.

``tools/core.py`` keeps a re-export facade, matching the shell facade, so
existing importers retain the exact leaf objects. The catalog schema hash
pins the current tool schemas and the handler map pins their owners.
The leaves are non-catalog owners without backedges into the facade.
"""

from __future__ import annotations

import ast
import hashlib
import json
import pathlib

from ouroboros.contracts.skill_payload_policy import is_skill_control_plane_path
from ouroboros.delegate_reply import REPLY_TO_SCHEMA
from ouroboros.link_actions import _MAX_LINK_ACTIONS, LinkActionsValidationError, validate_link_actions
from ouroboros.test_selection import direct_imports
from ouroboros.tools import cards, core, core_artifacts, core_file_tools, core_secret_paths, core_task_mail, edit_ops
from ouroboros.tools.registry import ToolContext
from ouroboros.tools.registry_core import ToolRegistry
from ouroboros.tools.tool_result import ToolResult
from tests._file_tools import repo_list, repo_read


# The facade's leaves. ``edit_ops`` supplies it too, but registers tools of its own, so it is not one of them.
_LEAVES = (core_file_tools, core_artifacts, core_task_mail, cards, core_secret_paths)

_MOVED_NAMES = frozenset({
    "_ListingFailure",
    "_MAX_DOCUMENT_FILE_BYTES",
    "_MAX_PHOTO_FILE_BYTES",
    "_MAX_VIDEO_FILE_BYTES",
    "_SKILL_OWNER_STATE_FILENAMES",
    "_access_or_block",
    "_coerce_line_window",
    "_coerce_start_char",
    "_detect_document_mime",
    "_detect_image_mime",
    "_detect_video_mime",
    "_direct_resource_binding",
    "_is_cognitive_data_path",
    "_is_skill_owner_state_target",
    "_list_dir",
    "_list_files",
    "_list_user_files_dir",
    "_profile_roots_hint",
    "_read_file",
    "_render_line_slice",
    "_root_display_path",
    "_send_file",
    "_send_photo",
    "_send_video",
})


def test_core_leaves_are_non_catalog_owners_without_core_backedges():
    # The leaves are read by the reader that also selects tests. Statements written by hand come first: if it stopped
    # seeing one of these forms, a leaf could import its facade that way and pass below.
    leaf = "ouroboros/tools/cards.py"
    for source in (
        "import ouroboros.tools.core",
        "import json, ouroboros.tools.core as facade, os",
        "from ouroboros.tools.core import get_tools",
        "from ..tools import core",
        "from ouroboros.tools import cards, core as facade, registry",
        "def late():\n    from . import cards, core as facade, registry",
        "if TYPE_CHECKING:\n    from .core import ToolEntry as Entry",
    ):
        assert core.__name__ in direct_imports(source, leaf), source
    neighbour = "from . import core_artifacts as core"
    assert core.__name__ not in direct_imports(neighbour, leaf), neighbour
    for module in _LEAVES:
        source_path = pathlib.Path(module.__file__)
        text = source_path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        assert not any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "get_tools"
            for node in tree.body
        )
        # The registry takes whatever a discovered module offers under this name, however it was bound.
        assert not hasattr(module, "get_tools"), f"{module.__name__} would register tools of its own"
        assert core.__name__ not in direct_imports(text, module.__name__.replace(".", "/") + ".py"), (
            f"{module.__name__} imports its facade")


def _canonical(value):
    """``value`` as compact canonical JSON. Schemas equal in Python can still differ there (``True == 1``), while
    a tuple and a list are the same array."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def test_core_catalog_schema_bytes_and_handler_owners_are_stable():
    entries = core.get_tools()
    assert tuple(entry.name for entry in entries) == (
        "read_file",
        "list_files",
        "write_file",
        "edit_text",
        "send_photo",
        "send_video",
        "send_file",
        "send_links",
        "show_card",
        "search_code",
        "escalate",
        "forward_to_worker",
    )
    # The parts that other modules supply stand in the entries as their suppliers hold them now. A copy kept in the
    # assembly would leave the digest below green while its supplier moves on.
    schemas = {entry.name: entry.schema for entry in entries}
    fields = {name: schema["parameters"]["properties"] for name, schema in schemas.items()}
    assert _canonical(schemas["show_card"]) == _canonical(cards.SHOW_CARD_TOOL_SCHEMA)
    assert _canonical(schemas["escalate"]) == _canonical(core_artifacts.ESCALATE_TOOL_SCHEMA)
    assert _canonical(fields["escalate"]["reply_to"]) == _canonical(REPLY_TO_SCHEMA)
    assert _canonical(fields["forward_to_worker"]["reply_to"]) == _canonical(REPLY_TO_SCHEMA)
    assert fields["send_links"]["links"]["maxItems"] == _MAX_LINK_ACTIONS
    assert {name: own["root"]["description"] for name, own in fields.items() if "root" in own} == {
        "read_file": edit_ops._FILE_ROOT_DESCRIPTION,
        "list_files": edit_ops._FILE_ROOT_REF,
        "write_file": edit_ops._FILE_ROOT_REF,
        "edit_text": edit_ops._FILE_ROOT_REF,
        "search_code": edit_ops._FILE_ROOT_REF,
    }
    # edit_text takes the item that edit_batch publishes, less the path, which the call itself names.
    batch = next(entry.schema for entry in edit_ops.get_tools() if entry.name == "edit_batch")
    published, taken = batch["parameters"]["properties"]["edits"]["items"], fields["edit_text"]["edits"]["items"]
    assert _canonical(taken["properties"]) == _canonical(
        {name: field for name, field in published["properties"].items() if name != "path"})
    assert _canonical(taken["required"]) == _canonical([name for name in published["required"] if name != "path"])
    schema_bytes = _canonical([entry.schema for entry in entries]).encode()
    # Rolled for P1-9 (owner Q7=B): the escalate description states the ABCD rule and
    # QuizOption gained the optional `recommended` boolean. Rolled again for owner
    # decision 6C (structural-health wave 2): the forward_to_worker description now
    # names its second addressee, any host-listed independent root, delivered as a
    # message from an independent task. Rolled again for owner decision В17a=A: the
    # escalate description stops promising expiry at task end (a late answer reaches
    # the chat as an ordinary owner message) and the optional `max_wait_minutes`
    # bound joins its parameters. Rolled again for the owner's "autonomy first" decision:
    # the escalate description states when waiting is worth it (an irreversible or costly
    # next step, or a choice that is the owner's to make) and that waiting questions of one
    # batch share one wait, ended by the first incoming message; 935 -> 932 bytes. Rolled
    # again for owner decision 7A: the read_file description states that an absolute path
    # with no root selects the permitted root holding it (one sentence replaced, 103 -> 100
    # bytes). Rolled again for serial addressed turns: the forward_to_worker description
    # names its peer addressees (your own parent or a sibling, delivered as a message from a
    # peer task naming the relation; relay refused there), the 8000-char body bound and the
    # await_messages companion (395 -> 698 bytes); the `message` parameter description states
    # the bound. Rolled again for the truthful owner-question work (PR1, owner 1D/2A): the
    # escalate description and its nine field descriptions were replaced (the card is written
    # for a reader outside the room, names the source of the fork, and the question has no
    # quiz-specific length cap); schema shape, types, defaults and required keys are unchanged,
    # and the entry's literal moved beside its validator in core_artifacts (byte-identical
    # serialization). Rolled again for TZ-2 B1 (zero-option questions) and owner V13: the
    # escalate description offers 0-6 alternatives (none for an open question answered in the
    # human's own words), states that a shared wait ends on any incoming message and that a
    # plain-text clarification ends the turn while a waited question keeps it alive; the
    # `options` description says optional 0-6 and `options` leaves the required keys. Rolled
    # again for TZ-1 V10: forward_to_worker also writes into a queued task's mailbox, so its
    # description and `task_id` description say "running or queued" and when each reads it.
    # Presence peer mail expands only forward_to_worker's description; the
    # catalog comparison preserves every parameter and handler owner. Rolled again
    # for same-tree mail: the forward_to_worker description names its peer addressees
    # as any other task in the caller's tree (parent, sibling, any task sharing the
    # root) and says Presence observation gaps are disclosed inside the tree too.
    # Rolled again for source-addressed delivery (owner Q4): read_file gains the
    # additive `max_chars` view budget (an exact piece of one window after start_char,
    # the header naming the next cursor) and start_char's description names the
    # code-point basis and the partial-view address; no parameter changed type,
    # default or required status. Rolled for the owner-approved edit/read package:
    # numbered read views (both cursors count source characters, never display
    # numbers), explicit omitted-root semantics and ordered same-file edit_text
    # replacements; editor calls run in call order and `force` confirms only an
    # intentional shrink. The composed catalog retains both independent changes:
    # public long-line search_code windows name the first match and read_file range;
    # #1660 escalate adds explicit close (action, quiz_id, question_task_id, reason),
    # registered materials and retention after task end. Only ask's validator requires
    # question. The exact hash below pins their union; parameter types/defaults and
    # required keys outside escalate, all other schemas and handler owners stay intact.
    # Published question lifecycle wording changes only escalate's description and
    # question_task_id description; the parameters and all other catalog entries remain identical.
    # Rolled for living messages (plugin-first): the catalog gains show_card after send_links, its
    # entry living beside its handler in tools/cards.py; every other entry is byte-identical (the
    # catalog without show_card still hashes to 6d10eac1...). Rolled again after review: show_card's
    # description says an app cannot fetch or load resources and that loading another page closes
    # it, and that a press after the task ended arrives as the owner's message replying to the card.
    # Rolled for the infrastructure-under-load PR: forward_to_worker also writes into a requested
    # child's mailbox (read when it starts, or kept as unread mail), so its description and `task_id`
    # description say "running, queued or requested"; nothing else in the catalog changed.
    # Rolled for the start ledger: show_card's description adds one sentence (on most devices an app
    # shares the owner's page thread, so heavy computation belongs in a blob: Worker); nothing else changed.
    # D3 adds the recorded reply_to address to forward_to_worker and escalate.
    # Target merge retains the contributor tool affordances and target review/mail contracts.
    # 2026-10-23: escalate gains request_id for private Main questions; its retry
    # description also explains that a new wait after timeout needs a new key.
    # Rolled for the decision-quality review fixes: escalate's description names a helper's
    # proposal as a fork source and makes a set-aside position one of the options; nothing else changed.
    # Rolled for #2577: the send_photo, send_video and send_file `file_path` descriptions now say the path
    # is relative to the active workspace or absolute; nothing else changed (c624c58e... before).
    # Rolled again for #2633: send_photo, send_video, send_file, send_links and show_card name this work's
    # room and say that for Presence-bound work it is local, not the place conversation.
    # Rolled for owner answer 3A (#2811): escalate's description says a card from Presence work goes privately to
    # Main and asks for one line in the conversation, sent in the asking tool batch, when the human is the
    # person talked with there.
    # Rolled for the pause/continue doors (audit 05.11): escalate's wait_for_answer description says waiting
    # keeps the work alive with what it holds, until when, and what the default does; nothing else changed
    # (8892c8af... before).
    # Presence clarification keeps the question notice private and names the requested wait's boundary.
    # Rolled for the one release of words (#3257): escalate's first sentence asks by authority (BIBLE P0),
    # its wait clause names work that cannot go on without the answer, and "with an explanation" leaves
    # the closing sentence; nothing else changed (76a2871b... before).
    # Rolled for card images: show_card's description says an image takes file (a PNG, JPEG, GIF or WebP the
    # host copies into the card) or, like audio and video, an inline data: URI; nothing else changed (4da8992f... before).
    # Rolled for the owner's decision on questions many works share (15.11): escalate's description adds
    # the asking side (a shared cause framed at its reach, no new card for an applicable answer already
    # in view, open cards kept consistent with it) and says the rest in fewer words, so its lead still fits
    # whole beside its bare structure on the direct-OpenAI custom route; nothing else changed (7a1e368b... before).
    # Rolled again after review: "A card stays answerable, from Main after the task ends too" stands as its own
    # sentence again, a fact of every card; nothing else changed (c54daa33... before).
    # forward_to_worker describes the next mailbox check for both initial admission and readmission.
    # Rolled for a skill's sign-in offered in a conversation (C11, owner vision 27.11): a send_links link may give
    # `place` (skill-sign-in/<skill>/<service>) instead of `url`, so `url` leaves the item's required keys and the
    # description says so; every other entry is byte-identical (d2e98c6b... before).
    # Rolled for #3769: show_card's description distinguishes submitted values from independently entered text.
    # Rolled for #4538 (lanes are shared folders only): escalate's wait_for_answer description says a waiting work
    # keeps its folder's lane, no longer its project's; nothing else changed (bc2d3c0e... before).
    # Rolled for #5201 (static-prefix prose trim across built-in core schemas; d5662d98... before).
    # Rolled for repeat-only deduplication in core file tools (read_file.root stays SSOT for sibling root descriptions;
    # top-level repeats of root/max_lines/start_line/skill_payload removed; 0 structure drift; 6193b54b... before).
    # Rolled for the escalate lead (2,472 -> 1,661 chars, first person): it opens with what the tool is for, then
    # whose fork it is (what whoever set the work asked, what is mine), and keeps each rule only this text carries:
    # the card for a reader who sees only it and who raised the fork (owner 1D/2A), options with my proposal and a
    # set-aside position at its strongest, when to wait, V13, one card for a shared cause and an applicable answer
    # already in view (owner 15.11), the closing duty and the Presence line (#2811); action gains what ask and close
    # do, wait_for_answer the wait mechanics and late answers; 0 structure drift (22e79504... before).
    # Rolled for #5761: only the escalate.request_id description changed (aa39f275... before).
    # The key deduplicates root cards. Check delivery before resending mail to a parent.
    # Rolled for an MCP server's card as a send_links place: only send_links's description changed, naming
    # `mcp-server/<server>` and its neutral label without a sign-in fact (bf875031... before).
    # Rolled for search_code's description alone: it promised context that it never returned, and repeated what its
    # max_results parameter says (74eb86a3... before).
    # send_links alone (#5956, #5963): the first sentence now names both HTTP(S) links and cards;
    # the full description identifies the owner's sign-in place (5ea89fc7... before).
    # Rolled for a person's former version: write_file says that it stays and where the copy is named; its force and
    # edit_text say in fewer words what they did, so the first request grows by nothing (ac4ea2f8... before).
    # Rolled for write_file alone: Python and JSON are checked on the repository roots only, and a person's former
    # version is kept by every file tool, not by this one (f67c17db... before).
    # Rolled for read_file, write_file and edit_text: each fact once, where it is in time; what left stands in SYSTEM.md
    # (artifact_store) or in the tool's own answer (the diff after an overwrite); 0 structure drift (a59299f1... before).
    # Rolled for write_file alone: that the folder of results appears with its first file is back, in plain words; it is
    # no repeat, for until then list_files finds no directory there (7e1727dd... before).
    # Rolled for escalate alone: its first paragraph names the whole call, since it is called from the map of tools, and each
    # field says its own fact once, in the first person; 0 structure drift (188089e1... before).
    # Rolled for escalate alone: the details of a step that my human's own words already allow are the mind's to settle, and
    # what breaks their premise or was not named is still asked; the fields of switch_model pay for it, so the first
    # request does not grow; 0 structure drift (41f213d1... before).
    # Only escalate.wait_for_answer changed. It now names which mail wakes the shared wait.
    assert hashlib.sha256(schema_bytes).hexdigest() == (
        "3ba111d033e87f1572b22fe342b72c60115305961837bafa316f74060893bf20"
    )
    assert {
        entry.name: (entry.handler.__module__, entry.handler.__name__)
        for entry in entries
    } == {
        "read_file": ("ouroboros.tools.core_file_tools", "_read_file"),
        "list_files": ("ouroboros.tools.core_file_tools", "_list_files"),
        "write_file": ("ouroboros.tools.core", "_write_file"),
        "edit_text": ("ouroboros.tools.core", "_edit_text"),
        "send_photo": ("ouroboros.tools.core_artifacts", "_send_photo"),
        "send_video": ("ouroboros.tools.core_artifacts", "_send_video"),
        "send_file": ("ouroboros.tools.core_artifacts", "_send_file"),
        "send_links": ("ouroboros.tools.core_artifacts", "_send_links"),
        "show_card": ("ouroboros.tools.cards", "_show_card"),
        "search_code": ("ouroboros.tools.core", "_code_search"),
        "escalate": ("ouroboros.tools.core_artifacts", "_escalate"),
        "forward_to_worker": ("ouroboros.tools.core_task_mail", "_forward_to_worker"),
    }
    # Each handler is the object its owner holds under that name. ``functools.wraps`` copies both names of the map, so
    # a reader reduced to its ``__wrapped__`` would pass it and lose the completed-read fact of its result.
    owners = {module.__name__: module for module in (core, *_LEAVES)}
    for entry in entries:
        assert vars(owners[entry.handler.__module__]).get(entry.handler.__name__) is entry.handler, entry.name
    artifact_names = {
        name for name in _MOVED_NAMES
        if name.startswith(("_MAX_", "_detect_", "_send_"))
    }
    assert artifact_names <= vars(core_artifacts).keys()
    assert (_MOVED_NAMES - artifact_names) <= vars(core_file_tools).keys()


def test_core_facade_reexports_every_moved_identity():
    """Under every name below ``tools/core.py`` holds the very object its leaf holds, no wrapper and no copy, so a
    caller may ask either. The facade re-exports more names than these; they are not checked here."""
    for name in sorted(_MOVED_NAMES):
        owner = core_artifacts if name.startswith(("_MAX_", "_detect_", "_send_")) else core_file_tools
        assert hasattr(core, name), name
        assert getattr(core, name) is getattr(owner, name), name
    assert core._forward_to_worker is core_task_mail._forward_to_worker
    # The browser tools, their policies and the subagent specs ask this rule through the facade.
    assert core.is_restricted_subagent_profile is core_secret_paths.is_restricted_subagent_profile
    # The shell's direct writes and the Safety gate take three path rules from it, the message bus two validators and the
    # refusals that it catches by class. Where a leaf only hands a name on, the module that defines it is compared too.
    assert core._binding_skill_control_plane_path is core_secret_paths._binding_skill_control_plane_path
    assert core._is_workspace_executor_control_state_path is core_secret_paths._is_workspace_executor_control_state_path
    assert core.is_skill_control_plane_path is core_secret_paths.is_skill_control_plane_path
    assert core.is_skill_control_plane_path is is_skill_control_plane_path
    assert core.QuizValidationError is core_artifacts.QuizValidationError
    assert core.validate_quiz_payload is core_artifacts.validate_quiz_payload
    assert core.LinkActionsValidationError is core_artifacts.LinkActionsValidationError is LinkActionsValidationError
    assert core.validate_link_actions is core_artifacts.validate_link_actions is validate_link_actions


def test_extracted_read_and_list_result_bytes_are_stable(tmp_path):
    repo = tmp_path / "repo"
    data = tmp_path / "data"
    (repo / "nested").mkdir(parents=True)
    data.mkdir()
    (repo / "sample.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    (repo / "nested" / "child.txt").write_text("inside\n", encoding="utf-8")
    ctx = ToolContext(repo_dir=repo, drive_root=data)
    body = b"     1\talpha\n     2\tbeta\n"
    listing = b'[\n  "nested/",\n  "sample.txt"\n]'

    assert repo_read(ctx, "sample.txt").encode() == b"# sample.txt \xe2\x80\x94 lines 1\xe2\x80\x932 of 2\n" + body
    assert repo_list(ctx, ".").encode() == listing

    # The same files under the names a model calls, as the registry answers them.
    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    read = registry.execute_result("read_file", {"path": "sample.txt"})
    assert isinstance(read, ToolResult)  # the executor takes the facts of a call from this type alone
    assert (read.status, read.code, read.meta.get("operation_outcome")) == ("ok", "OK", "completed_no_effect")
    assert read.text.encode() == b"# active_workspace:sample.txt \xe2\x80\x94 lines 1\xe2\x80\x932 of 2\n" + body
    # What this result records of the read at the default root: the file it opened and its extent.
    view = read.meta["read_view"]
    assert view["target"] == str((repo / "sample.txt").resolve())
    extent = [view[key] for key in ("opened_root", "source_start_char", "source_end_char", "complete_chars", "body_chars")]
    assert _canonical(extent) == '["active_workspace",0,11,11,11]'
    # The reader's own decoder finds that whole extent in the text of this result.
    assert core_file_tools.display_intervals_to_source(view, read.text, [(0, len(read.text))]) == [(0, 11)]
    listed = registry.execute_result("list_files", {"path": "."})
    assert isinstance(listed, ToolResult)
    assert (listed.status, listed.code, listed.meta.get("operation_outcome")) == ("ok", "OK", "completed_no_effect")
    # The same registry has just read a file, and delivery takes a result with a read's record for a page of that file.
    assert not listed.meta.get("read_view")
    assert listed.text.encode() == listing
