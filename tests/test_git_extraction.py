"""Structural contracts for the semantic-no-op git tool extraction.

The facade retains the paid-cycle gate family, deferred update entry points
and tool catalog. Its leaves are non-catalog owners without import-time
backedges, and the facade re-exports every moved identity.
"""

from __future__ import annotations

import ast
import hashlib
import json
import pathlib

from ouroboros.tools import (
    git,
    git_evolution,
    git_managed_postcommit,
    git_plumbing,
    git_repo_edit,
    git_review_cycle,
    git_vcs_ops,
)


REPO = pathlib.Path(__file__).parents[1]
TOOLS = REPO / "ouroboros" / "tools"

_LEAVES = (git_plumbing, git_review_cycle, git_managed_postcommit, git_evolution, git_repo_edit, git_vcs_ops)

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
    "_fingerprint_staged_diff": git_review_cycle,
    "_handle_revalidation_failure": git_review_cycle,
    "_review_binding_precondition_error": git_review_cycle,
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


def test_git_leaves_are_non_catalog_owners_without_git_backedges():
    for module in _LEAVES:
        source_path = pathlib.Path(module.__file__)
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        assert not any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "get_tools"
            for node in tree.body
        )
        # No import-time backedge onto the facade: the leaves reach parent-owned
        # helpers only at call time through their _git() handle.
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                assert node.module != "ouroboros.tools.git", module.__name__
            if isinstance(node, ast.Import):
                assert all(a.name != "ouroboros.tools.git" for a in node.names), module.__name__


def test_git_catalog_schema_bytes_and_handler_owners_are_stable():
    entries = git.get_tools()
    assert tuple(entry.name for entry in entries) == (
        "commit_reviewed",
        "vcs_commit_reviewed",
        "vcs_pull_ff",
        "vcs_restore",
        "vcs_revert",
    )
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
    assert hashlib.sha256(schema_bytes).hexdigest() == (
        "982b7de76a79d3331678792a8099b875dd200a322fb43c5763cb2c1ceeeaeca4"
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
    """``tools/git.py`` keeps the exact objects, so existing importers and
    ``inspect.getsource`` consumers see no identity change."""
    for name, owner in _MOVED_OWNERS.items():
        assert hasattr(git, name), name
        assert getattr(git, name) is getattr(owner, name), name
    owned = {name for module in _LEAVES for name in vars(module)}
    assert set(_MOVED_OWNERS) <= owned
