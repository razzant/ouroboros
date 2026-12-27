"""Structural contracts for the semantic-no-op git tool extraction.

The facade retains the paid-cycle gate family, deferred update entry points
and tool catalog. Its leaves are non-catalog owners without import-time
backedges, and the facade re-exports every moved identity.
"""

from __future__ import annotations

import builtins
import hashlib
import importlib.util
import json

from ouroboros.review_continuation import CONTINUE_SEATS_SCHEMA
from ouroboros.review_doctrine import AUTHOR_DISPOSITION_SCHEMA
from ouroboros.review_frames import FRAMES_MANIFEST_SCHEMA
from ouroboros.review_waiting import wake_on_schema
from ouroboros.test_selection import widening_properties
from ouroboros.tools import (
    git,
    git_evolution,
    git_managed_postcommit,
    git_plumbing,
    git_repo_edit,
    git_review_cycle,
    git_vcs_ops,
)


_MOVED_OWNERS = {
    "_BINARY_EXTENSIONS": git_plumbing,
    "_acquire_git_lock": git_plumbing,
    "_binding_repo_rel": git_plumbing,
    "_current_runtime_mode": git_plumbing,
    "_ensure_gitignore": git_plumbing,
    "_protected_paths_block_message": git_plumbing,
    "_release_git_lock": git_plumbing,
    "_sanitize_git_error": git_plumbing,
    "_finalize_blocked_review": git_review_cycle,
    "_finalize_pending_review": git_review_cycle,
    "_fingerprint_staged_diff": git_review_cycle,
    "_handle_revalidation_failure": git_review_cycle,
    "_review_binding_precondition_error": git_review_cycle,
    "_review_custody_pending": git_review_cycle,
    "_review_cycle_infra_failure": git_review_cycle,
    "_run_non_committing_review_cycle": git_review_cycle,
    "_run_reviewed_stage_cycle": git_review_cycle,
    "_stage_candidate_for_review": git_review_cycle,
    "_verify_reviewed_commit_binding": git_review_cycle,
    "_finish_managed_commit": git_managed_postcommit,
    "_managed_commit_paused": git_managed_postcommit,
    "_managed_post_commit_tests_gate": git_managed_postcommit,
    "_resume_managed_commit": git_managed_postcommit,
    "_check_evolution_commit_stage": git_evolution,
    "_evolution_commit_authority": git_evolution,
    "_evolution_publication_stopped_result": git_evolution,
    "_preserve_evolution_orphan": git_evolution,
    "_record_evolution_commit_receipt": git_evolution,
    "_repo_write": git_repo_edit,
    "_binding_relative_path": git_vcs_ops,
    "_ff_pull": git_vcs_ops,
    "_git_diff": git_vcs_ops,
    "_git_status": git_vcs_ops,
    "_limit_git_output": git_vcs_ops,
    "_pull_from_remote": git_vcs_ops,
    "_restore_to_head": git_vcs_ops,
    "_revert_commit": git_vcs_ops,
    "_vcs_binding": git_vcs_ops,
    "_vcs_result": git_vcs_ops,
}


def _load_again(leaf):
    """Observe imports during a fresh execution without replacing the module used by the suite."""
    spec, asked = leaf.__spec__, set()

    def recording_import(name, globals=None, locals=None, fromlist=(), level=0):
        module = importlib.util.resolve_name("." * level + name, spec.parent)
        asked.update((module, *(f"{module}.{member}" for member in fromlist or ())))
        return __import__(name, globals, locals, fromlist, level)

    again = importlib.util.module_from_spec(spec)
    again.__builtins__ = {**vars(builtins), "__import__": recording_import}
    spec.loader.exec_module(again)
    return again, asked


def test_git_leaves_are_non_catalog_owners_without_git_backedges(tmp_path):
    # First prove that the record can show such an import. A blind record would pass every leaf below.
    for form, source in enumerate(("from . import git_plumbing, git as early", "from .git import get_tools as early")):
        path = tmp_path / f"early_{form}.py"
        path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(f"{git.__package__}.{path.stem}", path)
        _, asked = _load_again(importlib.util.module_from_spec(spec))
        assert git.__name__ in asked, f"the record misses: {source}"
    for module in dict.fromkeys(_MOVED_OWNERS.values()):
        # The registry takes whatever a discovered module offers under this name, however it was bound.
        assert not hasattr(module, "get_tools"), f"{module.__name__} would register tools of its own"
        # Only import statements run by this load are recorded. An import_module() call is not, early or late. A late
        # one passes here, but test_module_handle_extraction.py and test_code_shape_facts.py expect a statement.
        again, asked = _load_again(module)
        assert git.__name__ not in asked, f"{module.__name__} imports its facade while it loads"
        assert again._git() is git, f"{module.__name__}._git() does not reach the facade"


def test_git_catalog_schema_bytes_and_handler_owners_are_stable():
    entries = git.get_tools()
    assert tuple(entry.name for entry in entries) == (
        "commit_reviewed",
        "vcs_commit_reviewed",
        "vcs_pull_ff",
        "vcs_restore",
        "vcs_revert",
    )
    # Both commit names carry these parts as their suppliers define them now. A copy kept in the assembly would leave
    # the digest below green while its supplier moves on.
    widening = widening_properties()
    assert {"extra_tests", "full_tests", "test_reason"} <= widening.keys()
    supplied = {
        "wake_on": wake_on_schema(),
        "author_disposition": AUTHOR_DISPOSITION_SCHEMA,
        "frames_manifest": FRAMES_MANIFEST_SCHEMA,
        **widening,
    }
    for entry in entries[:2]:
        carried = entry.schema["parameters"]["properties"]
        assert {name: carried.get(name) for name in supplied} == supplied, entry.name
        # The assembly introduces the condition before the colon. The full remainder belongs to the supplier.
        seats = dict(carried["continue_seats"])
        seats["description"] = seats["description"].partition(": ")[2]
        assert seats == CONTINUE_SEATS_SCHEMA, entry.name
    schema_bytes = json.dumps(
        [entry.schema for entry in entries],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    # Reviewed commit aliases disclose strictness-keyed panels; vcs_read diff keeps base/head;
    # full_tests distinguishes local adoption from full-only publication consumers;
    # S3 collection permits omitted commit_message; S5 adds author doctrine; D4 adds wake_on.
    # Target merge retains the contributor tool affordances and target review/mail contracts.
    # Mechanical revert names effective mode/task or managed-update authority, without fresh review.
    # wake_on (review_waiting, 8f35c1416): host-marked waking place arrivals bypass selectors; context-only
    # place arrivals stay unread until a genuine wake. That sentence is the only change from 6865d432….
    # vcs_restore (#2433) now says it restores index and files and deletes new files in scope,
    # staged or not; that description is the only change from 86389708….
    # Explicit continuation (#2677): both reviewed-commit aliases add continue_seats and say what review_reference
    # does with and without author_disposition; those two properties are the only change from 4bb35274….
    # #2680: both aliases' paths say omitted paths with author_disposition mean the reviewed paths, and their
    # author_disposition accepts the candidate the call stages (omitted paths: the reviewed ones), not the current
    # attributed candidate; those two descriptions are the only change from aa615be1….
    # 06.11: extra_tests says which entries the tests preflight runs and that it skips others with a note; that
    # description is the only change from a4ff0c92….
    # #3032: review_reference also takes the reference of the predecessor a recorded Continue continues, and without
    # author_disposition reads the outcome back when the index no longer holds the reviewed bytes. #3296 (Blocking
    # retired): the reviewed-commit description, author_disposition and its subagent_check, reason, reviewers and
    # review_rebuttal drop their Blocking branches and the identical-diff refusal. #3319: since_review says no PASS or
    # finding carries over. Descriptions only, in both aliases; the structure is unchanged from e7ad640f….
    # #2901: review_reference in both aliases says only the task's OWN reference with exactly staged reviewed bytes
    # resumes its paid gate; a predecessor's (or any with a different index) is read back without staging or
    # committing; author_disposition is the caller's own decision on the current bytes; continue_seats sends over
    # the original reviewed subject. That one property's text is the only change from f2341717….
    # #4275: both aliases' tool and preflight_reviewer descriptions reserve a new panel's wave
    # before buying an early look. Only those four strings changed from 263fd1d7….
    # #4511: the reviewed-commit contract both aliases share ends with one sentence naming code_review_allowance on
    # review outcomes and read-only readbacks. That sentence is the only change from a5f5cf95….
    # One review history per work (31f085d86): review_rebuttal, which both aliases share, adds that every later code
    # review of this task reads it, whichever copy or checkout it reviews. That description is the only change from
    # 5b923344….
    # The author's frames reach every reviewer: both aliases take frames_manifest, the JSON manifest of the frames the
    # author rendered of this change (ouroboros/review_frames.py). That one new property is the only change from
    # c3337f71….
    # One list of named tasks (#4536, #5166): wake_on in both aliases ends this wait on a selected task's letter or
    # terminal (an older senders is read as tasks). That description is the only change from 316562f9….
    # Both aliases explain skipped tests and describe conditional rollback of newer working files (#5180).
    # #5459 updates only review_reference on the two aliases: a linked record is required, and an unsent
    # start or the first Light reading may cost.
    # #5098 changes only the vcs_restore description and the help for confirm and paths.
    # Both aliases describe per-call tests and the paths of overridden index entries when paths are omitted.
    # A run may be accepted with red tests that are none of the change's (owner, 2026-12-22): skip_tests in both aliases
    # says reviewers are told an earlier run's result, not PASSED. That sentence is the only change from 6cb2ada7….
    # An official update's resolution no longer needs the full suite (owner, 2026-12-23): full_tests in both aliases says
    # what it tests instead. That description is the only change from 010e62d5….
    # R4 (2026-12-25): both aliases' opening says the two calls, what each takes and which paths, and leaves the panel rule
    # to reviewers and reason; preflight_reviewer, author_disposition and continue_seats say their own facts once. Words
    # only, the structure is unchanged from b43f96b9….
    # #5070: only preflight_reviewer in both aliases changed from e6f4bd3f…: stopping copy preparation ends the call.
    assert hashlib.sha256(schema_bytes).hexdigest() == (
        "143bba96f358e3b0a9080ece0431512cd99adc56ffb4543c4422b7a4b14a8442"
    )
    assert {
        entry.name: (entry.handler.__module__, entry.handler.__name__)
        for entry in entries
    } == {
        # The public handler names the call's review record in every outcome (DEVELOPMENT 05).
        "commit_reviewed": ("ouroboros.tools.git", "_commit_reviewed"),
        "vcs_commit_reviewed": ("ouroboros.tools.git", "_commit_reviewed"),
        "vcs_pull_ff": ("ouroboros.tools.git_vcs_ops", "_pull_from_remote"),
        "vcs_restore": ("ouroboros.tools.git_vcs_ops", "_restore_to_head"),
        "vcs_revert": ("ouroboros.tools.git_vcs_ops", "_revert_commit"),
    }


def test_git_facade_reexports_every_moved_identity():
    """Under every name listed the facade holds the leaf's own object. Most are read there: by the leaves themselves
    through ``_git()``, by other tools, ``scripts/run_external_review.py`` and tests, which also replace them there."""
    for name, owner in _MOVED_OWNERS.items():
        assert name in vars(owner), f"{owner.__name__} does not bind {name} itself"
        assert hasattr(git, name), f"the facade does not re-export {name}"
        assert getattr(git, name) is vars(owner)[name], f"the facade's {name} is not the object of {owner.__name__}"
