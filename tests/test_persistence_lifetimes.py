"""Every durable plane in docs/PERSISTENCE.md names its lifetime (owner decision 2026-10-17, 2A).

A row's Retention cell starts with its class:

- ``[record]``: kept as history or authority;
- ``[bounded]``: its size cannot grow with work (overwritten in place, capped, rotated);
- ``[disposable: package.module.qualname]``: a copy, cache or scratch that grows with work,
  and the production function that retires it.

A disposable plane that nothing retires yet says ``[disposable: none]`` and is listed in
``DISPOSABLE_WITHOUT_RETIRER``, which may only shrink except for the owner-approved shared
package-download cache (2026-10-21, quiz 44dd72): no homemade background cleaner; maintenance
uses package-manager commands, with no indefinite-retention or economy promise. Other new
growing planes name what ends them. Retirers resolve through source AST, never imports.
"""
from __future__ import annotations

import ast
import pathlib

from tests._persistence_rows import inventory_rows, lifetime

REPO = pathlib.Path(__file__).resolve().parent.parent
DOC = REPO / "docs" / "PERSISTENCE.md"

# Disposable planes nothing retires yet: only removals, except the cache decision named above.
DISPOSABLE_WITHOUT_RETIRER = frozenset({
    "state/presence_turn_gate/last-<sha256>.json",
    "state/betterleaks/",
    "state/skills/<name>/jobs/<job>/",
    "playwright-browsers/",
    # Owner choice A (quiz 44dd72, 2026-10-21): one shared download cache, no bespoke cleaner; it is
    # pruned only explicitly, with the package manager (uv cache prune, pip cache purge, npm cache clean).
    "package-downloads/<manager>/",
})


def resolves(dotted: str) -> bool:
    """A dotted path names a module of this repository and a def or class inside it."""
    parts = dotted.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        module = REPO.joinpath(*parts[:cut]).with_suffix(".py")
        if not module.is_file():
            continue
        scope = ast.parse(module.read_text(encoding="utf-8"))
        for name in parts[cut:]:
            scope = next((node for node in getattr(scope, "body", ()) if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name), None)
            if scope is None:
                return False
        return True
    return False


ROWS = inventory_rows(DOC.read_text(encoding="utf-8"))


def test_every_row_names_its_lifetime():
    from ouroboros.code_intelligence_architecture import _persistence_rows

    assert len(ROWS) == len(_persistence_rows(REPO)) > 100, "every inventory row is read, prose-led ones too"
    missing = [path for path, cell in ROWS if lifetime(cell) is None]
    assert not missing, ("start these rows' Retention cell with [record], [bounded] or "
                         f"[disposable: package.module.function]: {missing}")


def test_every_retirer_is_a_real_function():
    unresolved = [(path, retirer) for path, cell in ROWS
                  for kind, retirer in [lifetime(cell) or ("", None)]
                  if kind == "disposable" and retirer != "none" and not resolves(retirer)]
    assert not unresolved, f"retirers that name no function in this repository: {unresolved}"


# The server's retirers of disposable planes and the job row each writes (``maintenance_jobs.record_pass``): a name
# in a row is not proof the remover fires (#2710 passed the AST check with 0 of 288 copies removed), so every one is
# witnessed in ``tests/test_retirer_holds.py`` in both directions, releasing one fixture and holding another in the
# shared hold shape, and is a remover the Storage page lists (``storage_removers.PLACE_REMOVERS``).
SERVER_RETIRERS = {
    "ouroboros.task_custody.settle_child_drive": "drive_settlement",
    "ouroboros.subagent_worktrees.prune_orphans": "copy_retirement",
    "ouroboros.ready_copy.retire_ready_copies": "copy_retirement",  # a step of the same pass
    "ouroboros.review_checking_prune.prune_review_checkouts": "review_checkout_prune",
    "ouroboros.workspace_preflight.release_finished_scratch": "session_scratch_release",
    "ouroboros.claudexor_runtime_retention.prune_unpinned_runtimes": "engine_runtime_prune",
}


def test_every_server_retirer_is_named_witnessed_in_both_directions_and_listed_as_a_remover():
    from ouroboros.storage_removers import PASS_JOBS, PLACE_REMOVERS
    from tests import test_retirer_holds as witnesses

    named = {retirer for _path, cell in ROWS for kind, retirer in [lifetime(cell) or ("", None)] if kind == "disposable"}
    assert set(SERVER_RETIRERS) <= named, sorted(set(SERVER_RETIRERS) - named)
    assert set(witnesses.WITNESSES) == set(SERVER_RETIRERS), "each server retirer has exactly one witness"
    for dotted, job in SERVER_RETIRERS.items():
        test = witnesses.WITNESSES[dotted]
        assert test.startswith("test_") and callable(getattr(witnesses, test)), dotted
        assert any(job in removers for removers in PLACE_REMOVERS.values()), f"{job} is no place's remover"
    assert set(PASS_JOBS) == set(SERVER_RETIRERS.values())


def test_disposable_planes_without_a_retirer_only_shrink():
    debts = {path for path, cell in ROWS if lifetime(cell) == ("disposable", "none")}
    assert debts == DISPOSABLE_WITHOUT_RETIRER, (
        "a plane that grows with work names the function that ends it; when one gains a retirer, "
        f"drop it from DISPOSABLE_WITHOUT_RETIRER. Added: {sorted(debts - DISPOSABLE_WITHOUT_RETIRER)}; "
        f"retired: {sorted(DISPOSABLE_WITHOUT_RETIRER - debts)}")


def test_a_row_whose_first_cell_starts_with_prose_is_read():
    table = ("| Path | Writer | Retention | Reset |\n|---|---|---|---|\n"
             "| task documents: `tasks` rows | store | [record] kept | lost |\n| `a/b` | w | none | r |\n\n"
             "| Name | Notes |\n|---|---|\n| `x` | no retention column |\n")
    assert inventory_rows(table) == [("tasks", "[record] kept"), ("a/b", "none")]


def test_a_fabricated_row_is_caught_and_a_real_retirer_resolves():
    assert lifetime("kept indefinitely") is None
    kind, retirer = lifetime("[disposable: ouroboros.review_checking_prune.no_such_function] copies")
    assert kind == "disposable" and not resolves(retirer)
    assert resolves("ouroboros.review_checking_prune.prune_review_checkouts")
    assert resolves("ouroboros.review_checking.CheckingAreaUnavailable")
    assert not resolves("ouroboros.no_such_module.prune")
    assert lifetime("[record] chat history") == ("record", None)


def test_the_route_facts_namespace_is_named_in_its_stores_row():
    """``local_role_order``'s display facts live in the evidence store's row, which says how they stay bounded."""
    from ouroboros.local_role_order import _FACT_ROWS, ROUTE_FACTS

    cell = dict(ROWS)["state/capability_evidence.json"]
    assert lifetime(cell) == ("bounded", None) and f"`{ROUTE_FACTS}`" in cell and f"newest {_FACT_ROWS}" in cell


def test_the_told_rows_of_template_cautions_state_their_growth_and_what_removes_them():
    """Astra and Opus (S5 r1): the told-once rows of template cautions are not bounded like the facts they speak of,
    so the store's row states how they grow and what removes them."""
    from ouroboros.llm_ollama_guard import TOLD

    cell = dict(ROWS)["state/capability_evidence.json"]
    assert f"`{TOLD}`" in cell and "`template:` rows grow by one per route and served model told" in cell
    assert "never pruned" in cell and "go only with this file" in cell


def test_the_authors_frames_name_their_lifetimes():
    """The frozen frames are a task record (digest-named, write-once, with the task's artifacts); their project copies
    in a review checkout are the review view's disposable plane, released through the view's own retirer."""
    rows = {row[0]: row[1] for row in inventory_rows(DOC.read_text(encoding="utf-8"), whole=True)}
    [store] = [cell for path, cell in rows.items() if "source_handles/review_frames/frame-<sha256>.<ext>" in path]
    assert lifetime(store) == ("record", None)
    [view] = [(path, cell) for path, cell in rows.items() if ".review-drive/<task>/frames/<sha256>.<ext>" in path]
    assert lifetime(view[1]) == ("disposable", "ouroboros.review_evidence.release_commit_review_session_view")
    assert "review_frames.release_frames_session_view" in view[1]
    assert resolves("ouroboros.review_frames.release_frames_session_view")
    # The other places an attached frame's bytes are kept, each under its own row's lifetime, and what does not go.
    assert "state/review_checkouts/views/<digest>/<task>/frames/<sha256>.<ext>" in view[0]
    assert "`observability/{calls,blobs,salvaged}/**` row" in store and "one blob per distinct message" in store
    assert [path for path in rows if path.startswith("`observability/{calls,blobs,salvaged}/**`")], "the row it names"
    assert "never removes it" in store and "ouroboros-external-review-*" in store  # the script's default drive
    assert "review_frames.release_recorded_frames" in view[1] and resolves("ouroboros.review_frames.release_recorded_frames")
    assert "in a project read in place nothing else removes it" in view[1]
    # A read by reference that returns before the collection leaves the copy; a lost frozen frame is left out of a
    # continued seat's restored checkout (the store row's effect of loss), never that continuation's refusal.
    assert "`review_collection.settled_read`" in view[1] and resolves("ouroboros.tools.review_collection.settled_read")
    [whole] = [line for line in DOC.read_text(encoding="utf-8").splitlines() if "source_handles/review_frames/frame-" in line[:120]]
    assert "put back without that frame and the seat continues" in whole and resolves("ouroboros.tools.review_subject.released_subject")
