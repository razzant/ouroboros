"""CPL-3 architecture-fact suite (plan §7.3).

Pins the five pure queries of ``ouroboros/code_intelligence_architecture.py``
on the real repository sources — the domain manifest, facade syntax,
ARCHITECTURE §11.1, ``docs/PERSISTENCE.md`` and the
``runtime_mode_policy`` protected inventories — plus their completeness
against those carriers (a manifest row, facade row, persistence row or
frozen-contract row the queries cannot reach = red), and the model-facing
seam: the existing ``query_code`` tool's ``op=architecture``.
"""

from __future__ import annotations

import pathlib
import re

import pytest

from ouroboros.code_intelligence_architecture import (
    ARCHITECTURE_FACTS,
    PERSISTENCE_DOC_RELPATH,
    _frozen_contract_rows,
    _persistence_rows,
    architecture_fact_rows,
    domain_dependencies,
    facade_consumers,
    facade_reexports,
    load_domain_manifest,
    owner_of,
    paths_from_diff,
    persistence_entities_written_by,
    protected_contracts_affected,
)
from tests._workspace_git import git_repository

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def manifest():
    return load_domain_manifest(REPO)


@pytest.fixture(scope="module")
def reexports(manifest):
    return facade_reexports(REPO, manifest)


@pytest.fixture(scope="module")
def add_usage_rows(reexports):
    # The injected-map answer both add_usage tests read, computed once.
    return facade_consumers(REPO, "add_usage", reexports=reexports)


@pytest.fixture(scope="module")
def self_built_add_usage_rows():
    """Build the cold answer once for the equivalence proof; xdist workers own
    their immutable scan independently, while all tests in each worker reuse it."""
    return facade_consumers(REPO, "add_usage")


# ---------------------------------------------------------------------------
# owner_of
# ---------------------------------------------------------------------------

def test_owner_of_resolves_a_module_path_a_dotted_module_and_a_symbol():
    from ouroboros.code_intelligence import build_code_inventory

    (llm,) = owner_of(REPO, "ouroboros/llm.py")
    assert (llm.domain, llm.via) == ("D02", "module_path")
    assert llm.domain_title  # the human vocabulary rides along

    (state,) = owner_of(REPO, "supervisor.state")
    assert (state.module, state.domain, state.via) == (
        "supervisor/state.py", "D08", "dotted_module",
    )

    # This oracle asks about one real definition, not every repository language.
    # Keep the live carrier/parse witness without indexing tests, JS and fixtures;
    # the tiny repository below exercises owner_of's default inventory path.
    inventory = build_code_inventory(
        REPO, scope="ouroboros/runtime_mode_policy.py", persist=False,
    )
    assert not inventory.enumeration_limits
    owners = owner_of(REPO, "protected_path_category", inventory=inventory)
    assert any(
        (o.module, o.domain, o.via) == ("ouroboros/runtime_mode_policy.py", "D13", "symbol_definition")
        for o in owners
    ), owners


def test_owner_of_outside_the_population_is_ownerless_not_an_error():
    assert owner_of(REPO, "web/modules/chat.js") == ()
    assert owner_of(REPO, "docs/ARCHITECTURE.md") == ()


def test_owner_of_covers_every_manifest_module(manifest, monkeypatch):
    """Completeness against the manifest: every population row answers with
    exactly its pinned domain."""
    from ouroboros import code_intelligence_architecture

    assert len(manifest.modules) >= 400  # the whole runtime population, not a sample
    # Reuse this test's real manifest; other tests keep the default loader.
    monkeypatch.setattr(code_intelligence_architecture, "load_domain_manifest", lambda repo_root: manifest)
    for path, domain in manifest.modules.items():
        rows = owner_of(REPO, path)
        assert [(r.module, r.domain) for r in rows] == [(path, domain)], path


# ---------------------------------------------------------------------------
# domain_dependencies
# ---------------------------------------------------------------------------

def test_domain_dependencies_reports_the_manifest_baseline_edges(manifest):
    deps = domain_dependencies(REPO, "d02")  # case-normalized
    assert deps.domain == "D02" and deps.title == manifest.domains["D02"]
    assert set(deps.outgoing) == {
        d.split("->")[1] for d in manifest.graph_allowed if d.startswith("D02->")
    }
    assert set(deps.incoming) == {
        d.split("->")[0] for d in manifest.graph_allowed if d.endswith("->D02")
    }


def test_domain_dependencies_cover_the_whole_direction_matrix(manifest):
    """Completeness: the union of per-domain answers reproduces [graph].allowed
    and [graph].lazy_only exactly — both directions."""
    strict, lazy = set(), set()
    for domain in manifest.domains:
        deps = domain_dependencies(REPO, domain)
        strict.update(f"{domain}->{dst}" for dst in deps.outgoing)
        strict.update(f"{src}->{domain}" for src in deps.incoming)
        lazy.update(f"{domain}->{dst}" for dst in deps.lazy_outgoing)
        lazy.update(f"{src}->{domain}" for src in deps.lazy_incoming)
    assert strict == set(manifest.graph_allowed)
    assert lazy == set(manifest.lazy_only)


def test_domain_dependencies_unknown_domain_teaches_the_vocabulary():
    with pytest.raises(ValueError, match="unknown domain.*D01"):
        domain_dependencies(REPO, "D99")


# ---------------------------------------------------------------------------
# facade_consumers
# ---------------------------------------------------------------------------

def test_facade_module_query_lists_its_import_consumers(reexports):
    rows = facade_consumers(REPO, "ouroboros/llm.py", reexports=reexports)
    consumers = {r.consumer for r in rows}
    assert "ouroboros/agent.py" in consumers  # from ouroboros.llm import LLMClient
    assert all(r.facade == "ouroboros/llm.py" and r.line > 0 for r in rows)


def test_facade_symbol_query_narrows_to_the_reexported_name(reexports, add_usage_rows):
    rows = add_usage_rows
    assert rows, "add_usage is a re-exported facade binding with real consumers"
    for row in rows:
        assert row.name == "add_usage"
        assert "add_usage" in reexports[row.facade]
    assert "ouroboros/loop_llm_call.py" in {r.consumer for r in rows}


def test_injected_reexports_answer_exactly_as_the_self_built_map(add_usage_rows, self_built_add_usage_rows):
    """The kwarg is reuse, never a different question: an injected map answers with
    exactly the rows the query builds for itself. The two teaching refusals are pinned
    on the injected path by the test below."""
    assert add_usage_rows == self_built_add_usage_rows


def test_facade_query_on_a_non_facade_is_a_teaching_refusal(reexports):
    with pytest.raises(ValueError, match="not a facade module"):
        facade_consumers(REPO, "ouroboros/runtime_mode_policy.py", reexports=reexports)
    with pytest.raises(ValueError, match="no facade re-exports"):
        facade_consumers(REPO, "definitely_not_an_exported_name", reexports=reexports)


# ---------------------------------------------------------------------------
# persistence_entities_written_by
# ---------------------------------------------------------------------------

def test_writer_module_query_names_its_entities():
    entities = " | ".join(
        r.entity for r in persistence_entities_written_by(REPO, "supervisor/state.py")
    )
    assert "state/state.json" in entities
    store = persistence_entities_written_by(REPO, "ouroboros/usage_store.py")
    assert any("usage.sqlite" in r.entity for r in store)
    recovery = persistence_entities_written_by(REPO, "ouroboros/delegate_recovery.py")
    assert any("`state/delegate_recovery_transactions/`" in row.entity for row in recovery)
    assert persistence_entities_written_by(REPO, "ouroboros.delegate_recovery") == recovery
    # A dotted spelling of the same writer answers identically.
    assert persistence_entities_written_by(REPO, "supervisor.state") == \
        persistence_entities_written_by(REPO, "supervisor/state.py")


def test_writer_function_name_query_matches_writer_prose():
    rows = persistence_entities_written_by(REPO, "save_settings")
    assert [r.entity for r in rows] == ["`settings.json`"]


def test_persistence_parser_reaches_every_table_row(manifest):
    """Completeness against the carrier: the parser yields one row per
    Path|Writer table line of docs/PERSISTENCE.md (nothing silently dropped),
    and every exact .py writer span resolves against the tree."""
    rows = _persistence_rows(REPO)
    text = (REPO / PERSISTENCE_DOC_RELPATH).read_text(encoding="utf-8")
    raw_rows = 0
    in_table = False
    for line in text.splitlines():
        if line.startswith("| Path | Writer |"):
            in_table = True
            continue
        if not line.startswith("|"):
            in_table = False
            continue
        if in_table and not set(line.replace("|", "").strip()) <= {"-", " ", ":"}:
            raw_rows += 1
    assert raw_rows == len(rows) and raw_rows >= 50, (raw_rows, len(rows))

    span_re = re.compile(r"`([^`]+\.py)`")
    for _section, _entity, writer in rows:
        for span in span_re.findall(writer):
            if any(ch in span for ch in "*<>"):
                continue  # glob/placeholder spans are labels, not paths
            resolved = (REPO / span).is_file() or any(
                module.endswith("/" + span) for module in manifest.modules
            )  # the doc shortens sibling writers to bare filenames in listings
            assert resolved, f"PERSISTENCE.md names a missing writer: {span}"


# ---------------------------------------------------------------------------
# protected_contracts_affected
# ---------------------------------------------------------------------------

def test_protected_diff_names_categories_and_contracts():
    diff = (
        "diff --git a/ouroboros/gateway/contracts.py b/ouroboros/gateway/contracts.py\n"
        "--- a/ouroboros/gateway/contracts.py\n"
        "+++ b/ouroboros/gateway/contracts.py\n"
        "@@ -1 +1 @@\n-1\n+2\n"
        "diff --git a/BIBLE.md b/BIBLE.md\n"
        "--- a/BIBLE.md\n+++ b/BIBLE.md\n@@ -1 +1 @@\n-1\n+2\n"
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n-1\n+2\n"
    )
    impact = protected_contracts_affected(REPO, diff)
    assert set(impact.paths) == {"ouroboros/gateway/contracts.py", "BIBLE.md", "README.md"}
    categories = {(p.path, p.category) for p in impact.protected}
    assert ("BIBLE.md", "safety-critical") in categories
    assert ("ouroboros/gateway/contracts.py", "frozen-contract") in categories
    assert not any(p.path == "README.md" for p in impact.protected)
    labels = {c.contract for c in impact.contracts}
    assert "gateway/contracts.py" in labels  # the §11.1 row itself
    assert "ProviderTestRequest" in labels   # a contract owned by the touched file


def test_protected_path_list_form_and_release_invariants():
    impact = protected_contracts_affected(
        REPO, ["supervisor/git_ops_reset.py", "ouroboros/safety.py"],
    )
    categories = dict((p.path, p.category) for p in impact.protected)
    assert categories == {
        "supervisor/git_ops_reset.py": "release-invariant",
        "ouroboros/safety.py": "safety-critical",
    }


def test_every_frozen_contract_row_is_reachable_from_its_owner_file():
    """Feeding every owner and anchor from §11.1 into the query returns its row."""
    triples = _frozen_contract_rows(REPO)
    assert len({label for label, _f, _r in triples}) >= 20
    impact = protected_contracts_affected(REPO, {path for _, path, _ in triples})
    assert {(c.contract, c.path, c.role) for c in impact.contracts} == set(triples)


def test_chapter_11_names_every_contract_of_the_table():
    """A council on a body plan always reads chapter 11, but §11.1 only if the plan names a contract's file, so the short
    list there has to name every row."""
    from ouroboros.reference_books import load_reference_book

    book = load_reference_book(REPO, "architecture")
    chapter = next(source for source in book.chapters if source.source_path.endswith("/11-frozen-contracts-v1.md"))
    short_list = chapter.raw.decode("utf-8")
    missing = sorted({label for label, _path, _role in _frozen_contract_rows(REPO) if f"`{label}`" not in short_list})
    assert not missing, f"docs/architecture/11-frozen-contracts-v1.md does not name these contracts of §11.1: {missing}"


def test_protected_inventories_are_fully_categorized():
    from ouroboros.runtime_mode_policy import (
        FROZEN_CONTRACT_PATHS,
        RELEASE_INVARIANT_PATHS,
        SAFETY_CRITICAL_PATHS,
    )

    every = sorted(SAFETY_CRITICAL_PATHS | FROZEN_CONTRACT_PATHS | RELEASE_INVARIANT_PATHS)
    impact = protected_contracts_affected(REPO, every)
    assert {p.path for p in impact.protected} == set(every)


def test_paths_from_diff_accepts_lists_diffs_and_separated_strings():
    assert paths_from_diff("a.py, b.py  c.py") == ("a.py", "b.py", "c.py")
    assert paths_from_diff(["./x/y.py", "x/y.py"]) == ("x/y.py",)
    with pytest.raises(ValueError, match="no changed paths"):
        protected_contracts_affected(REPO, "   ")


# ---------------------------------------------------------------------------
# The model-facing seam: query_code op=architecture
# ---------------------------------------------------------------------------

def _ctx(tmp_path):
    from ouroboros.tools.registry import ToolContext

    return ToolContext(repo_dir=REPO, drive_root=tmp_path)


def test_query_code_architecture_op_serves_the_five_facts(tmp_path):
    from ouroboros.tools.query_code import _query_code

    ctx = _ctx(tmp_path)
    out = _query_code(ctx, op="architecture", query="owner_of ouroboros/llm.py")
    assert "D02" in out and "module_path" in out

    out = _query_code(ctx, op="architecture", query="domain_dependencies D02")
    assert "imports:" in out and "imported by:" in out

    out = _query_code(ctx, op="architecture", query="facade_consumers ouroboros/llm.py", limit=1)
    assert "from ouroboros/llm.py" in out and "next offset=1" in out

    out = _query_code(ctx, op="architecture", query="persistence_entities_written_by save_settings")
    assert "`settings.json`" in out

    out = _query_code(
        ctx, op="architecture",
        query="protected_contracts_affected BIBLE.md, ouroboros/gateway/contracts.py",
    )
    assert "safety-critical" in out and "frozen contract" in out


def test_query_code_architecture_op_refuses_bad_facts_and_foreign_roots(tmp_path):
    from ouroboros.tools.query_code import _query_code

    out = _query_code(_ctx(tmp_path), op="architecture", query="who_owns ouroboros/llm.py")
    assert "TOOL_ARG_ERROR" in out and "owner_of" in out  # the refusal teaches the facts

    out = _query_code(_ctx(tmp_path), op="architecture", query="owner_of")
    assert "TOOL_ARG_ERROR" in out and "argument" in out

    out = _query_code(
        _ctx(tmp_path), op="architecture", query="owner_of ouroboros/llm.py",
        root="user_files", path="/tmp",
    )
    # A non-code root never serves architecture facts: either the binding layer
    # or the op's own root guard refuses, typed.
    assert ("TOOL_ARG_ERROR" in out or "TOOL_ACCESS_BLOCKED" in out)
    assert "D02" not in out


def test_query_code_owner_of_qualifies_partial_symbol_coverage(tmp_path, monkeypatch):
    from ouroboros import code_intelligence
    from ouroboros.tools.registry import ToolRegistry

    repo = git_repository(tmp_path / "repo", unborn=True)
    (repo / "ouroboros").mkdir()
    (repo / "ouroboros" / "domains.toml").write_text(
        '[domains]\nD01 = "Synthetic"\n\n[modules]\n'
        '"ouroboros/a.py" = "D01"\n"ouroboros/z.py" = "D01"\n', encoding="utf-8")
    (repo / "ouroboros" / "a.py").write_text("def shared():\n    pass\n", encoding="utf-8")
    (repo / "ouroboros" / "z.py").write_text(
        "def shared():\n    pass\n\n\ndef late():\n    pass\n", encoding="utf-8")
    assert [(row.module, row.via) for row in owner_of(repo, "shared")] == [
        ("ouroboros/a.py", "symbol_definition"),
        ("ouroboros/z.py", "symbol_definition"),
    ]
    registry = ToolRegistry(repo_dir=repo, drive_root=tmp_path / "data")

    def owner(arg):
        return registry.execute("query_code", {"op": "architecture", "query": f"owner_of {arg}"})

    complete = owner("shared")
    assert "ouroboros/a.py -> D01" in complete and "ouroboros/z.py -> D01" in complete
    assert "QUERY_CODE_TRUNCATED" not in complete and "limits:" not in complete
    # Enumeration stops before z.py: its definitions are unread, not absent.
    monkeypatch.setattr(code_intelligence, "_MAX_ENUMERATION_PATHS", 2)
    missing = owner("late")
    assert "not in the runtime module population" not in missing, missing
    assert "QUERY_CODE_TRUNCATED" in missing and "absence not established" in missing
    assert "ouroboros/z.py" in missing  # the unread population module is named
    subset = owner("shared")
    assert "ouroboros/a.py -> D01" in subset and "ouroboros/z.py -> D01" not in subset
    assert "QUERY_CODE_TRUNCATED" in subset and "symbol owners may be missing" in subset
    # Manifest lookups never build an inventory and stay exact answers.
    monkeypatch.setattr(code_intelligence, "build_code_inventory",
                        lambda *args, **kwargs: pytest.fail("manifest lookup built an inventory"))
    path = owner("ouroboros/z.py")
    assert "ouroboros/z.py -> D01 (Synthetic) [module_path]" in path
    assert "QUERY_CODE_TRUNCATED" not in path
    dotted = owner("ouroboros.z")
    assert "[dotted_module]" in dotted and "QUERY_CODE_TRUNCATED" not in dotted
    outside = owner("web/chat.js")
    assert "no domain owner" in outside and "QUERY_CODE_TRUNCATED" not in outside


def test_architecture_fact_vocabulary_is_closed():
    assert ARCHITECTURE_FACTS == (
        "owner_of",
        "domain_dependencies",
        "facade_consumers",
        "persistence_entities_written_by",
        "protected_contracts_affected",
        "module_map",
    )
    with pytest.raises(ValueError, match="owner_of"):
        architecture_fact_rows(REPO, "unknown_fact x")


# --- module_map: live module addresses beside the hand-kept directory -----------------

def _tracked(prefix: str) -> list[str]:
    import subprocess
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", prefix], capture_output=True, check=True)
    return out.stdout.decode("utf-8").split()


def test_module_map_answers_through_the_real_registry_on_this_tree(tmp_path, monkeypatch):
    """The audited defect: through the registry ``module_map web/modules/`` once parsed the
    whole repository, hit the walk limit and printed a complete-looking "0 modules".
    The lookup now walks only the named prefix, path-only, and leads come from each file."""
    from ouroboros import code_intelligence
    from ouroboros.code_intelligence_module_map import header_comment_lead, python_lead
    from ouroboros.tools.registry import ToolRegistry

    scopes = []
    real_build = code_intelligence.build_code_inventory

    def recording_build(root, **kwargs):
        scopes.append((kwargs.get("scope"), kwargs.get("parse")))
        return real_build(root, **kwargs)

    monkeypatch.setattr(code_intelligence, "build_code_inventory", recording_build)
    registry = ToolRegistry(repo_dir=REPO, drive_root=tmp_path / "data")

    def module_map(arg: str, **extra) -> str:
        return registry.execute("query_code", {"op": "architecture", "query": f"module_map {arg}",
                                               "root": "system_repo", "limit": 500, **extra})

    web = module_map("web/modules/")
    shipped = [path for path in _tracked("web/modules/") if "/tests/" not in path]
    assert f"web/modules ({len(shipped)} file(s))" in web and "QUERY_CODE_TRUNCATED" not in web
    capture = (REPO / "web/modules/media_capture.js").read_text(encoding="utf-8")
    assert f"web/modules/media_capture.js — {header_comment_lead(capture)}" in web
    assert header_comment_lead(capture)
    assert scopes == [("web/modules", False)]  # only the prefix, never a parse of the world

    review = module_map("ouroboros/review.py")
    lead = python_lead((REPO / "ouroboros/review.py").read_text(encoding="utf-8"))
    assert lead and f"ouroboros/review.py (D06) — {lead}" in review
    assert "06-4-self-change-and-review.md" in review

    empty = module_map("web/no_such_dir/")
    assert "(0 file(s))" in empty and "no files under this prefix (enumeration complete)" in empty

    whole_web = module_map("web/")
    web_tracked = [path for path in _tracked("web/") if "tests" not in path.split("/")]
    assert f"web ({len(web_tracked)} file(s))" in whole_web and "under tests/ left out" in whole_web
    assert "web/tests/" not in whole_web.split("left out", 1)[1]
    assert "web/tests/" in module_map("web/tests/")

    domains = module_map("domains")
    assert "D06 — Review stack" in domains and "docs/architecture/06-4-self-change-and-review.md" in domains
    assert '"web/" | manuals:' not in domains and "web/ | manuals:" in domains
    d06 = module_map("D06")
    assert "ouroboros/review.py — " in d06 and "docs/CHECKLISTS.md" in d06


def test_a_files_manuals_are_the_same_for_every_reader_of_the_table():
    """One order for every reader: the ``[references]`` row that names the file, else its domain's, else the nearest
    folder's. The line under a body read and the diff pulse ask ``manuals_for``, ``query_code`` asks ``module_map``."""
    from ouroboros.code_intelligence_architecture import DomainManifest
    from ouroboros.code_intelligence_module_map import module_map_rows

    def head(manifest, prefix, files=None):
        return module_map_rows(REPO, prefix, manifest, list_prefix=lambda p: (files or [p], []), read_bytes=lambda p: b"")[0]

    manifest = DomainManifest(
        domains={"D01": "Core", "D02": "Web"}, modules={"ouroboros/a.py": "D01", "ouroboros/b.py": "D01", "ouroboros/c.py": "D01",
                                                        "web/host.py": "D01", "web/static.py": "D02", "mixed/a.py": "D01", "mixed/b.py": "D02"},
        graph_allowed=(), lazy_only=(),
        references={"D01": ("core.md",), "ouroboros/b.py": ("b.md",), "ouroboros/c.py": (), "web/": ("web.md",), "web/modules": ("modules.md",)})
    for path, manuals in {"ouroboros/a.py": ("core.md",), "ouroboros/b.py": ("b.md",), "ouroboros/c.py": (), "web/app.js": ("web.md",),
                          "web/host.py": ("core.md",), "web/static.py": ("web.md",),  # its domain has no row
                          "web/modules/chat.js": ("modules.md",), "website/index.js": (), "notes.md": ()}.items():
        assert manifest.manuals_for(path) == manuals, path
        assert head(manifest, path).endswith(f"| manuals: {', '.join(manuals) or '—'}"), path
    assert head(manifest, "ouroboros", ["ouroboros/a.py", "ouroboros/b.py"]).endswith("| manuals: core.md")  # a folder of one domain
    assert head(manifest, "mixed", ["mixed/a.py", "mixed/b.py"]).endswith("| manuals: per domain (module_map domains)")

    real = load_domain_manifest(REPO)
    named = [key for key in real.references if key in real.modules]
    assert all(real.manuals_for(p) == real.references[p] for p in named)
    for prefix in (*named, "ouroboros/review.py", "build.sh", "web", "web/modules", "scripts/check_domains.py"):
        assert real.manuals_for(prefix) and head(real, prefix).endswith(f"| manuals: {', '.join(real.manuals_for(prefix))}"), prefix


def test_module_map_cut_answers_are_typed_incomplete_never_a_complete_zero(tmp_path, monkeypatch):
    from ouroboros import code_intelligence
    from ouroboros.code_intelligence_architecture import ARCHITECTURE_LIMIT_MARKER, load_domain_manifest
    from ouroboros.code_intelligence_module_map import module_map_rows
    from ouroboros.tools.registry import ToolRegistry

    # A spent deadline keeps every address, path-only, and says which leads were not read.
    rows = module_map_rows(REPO, "ouroboros/tools/", load_domain_manifest(REPO), deadline=0.0)
    limit = [row for row in rows if row.startswith(ARCHITECTURE_LIMIT_MARKER)]
    assert len(limit) == 1 and "module_map_time_limit" in limit[0]
    assert any(row.startswith("ouroboros/tools/query_code.py") and " — " not in row for row in rows)

    monkeypatch.setattr(code_intelligence, "_MAX_ENUMERATION_PATHS", 2)
    registry = ToolRegistry(repo_dir=REPO, drive_root=tmp_path / "data")
    cut = registry.execute("query_code", {"op": "architecture", "query": "module_map web/modules/",
                                          "root": "system_repo"})
    assert "QUERY_CODE_TRUNCATED" in cut and "enumeration_entry_limit" in cut
    assert "enumeration complete" not in cut
    with pytest.raises(ValueError, match="repository-relative"):
        module_map_rows(REPO, "web/../..", load_domain_manifest(REPO))
    with pytest.raises(ValueError, match="repository-relative"):
        module_map_rows(REPO, "/etc", load_domain_manifest(REPO))


def test_module_leads_are_the_files_own_first_words():
    from ouroboros.code_intelligence_module_map import header_comment_lead, python_lead

    assert python_lead('#!/usr/bin/env python\n# c\n\n"""First line.\n\nMore."""\nx = 1\n') == "First line."
    # A wrapped first paragraph is the lead, whole: never cut mid-sentence or at a fixed width.
    long = "word " * 80
    assert python_lead(f'"""Starts here and\nends {long}there.\n\nSecond."""\n') == f"Starts here and ends {long.strip()} there."
    assert header_comment_lead("/*\n * One\n * two\n *\n * Later.\n */\n") == "One two"
    assert python_lead("import os\n") == "" and python_lead('x = """not a docstring"""\n') == ""
    assert header_comment_lead("// One\n// two\nexport const x = 1;\n") == "One two"
    assert header_comment_lead("/**\n * Block\n * header\n */\nlet y;\n") == "Block header"
    assert header_comment_lead("export const z = 1; // trailing\n") == ""


def test_a_wrong_shaped_manifest_is_a_named_error_and_a_refused_prefix_is_incomplete(tmp_path, monkeypatch):
    from ouroboros.code_intelligence_architecture import load_domain_manifest
    from ouroboros.tools import query_code
    from ouroboros.tools.registry import ToolRegistry

    (tmp_path / "ouroboros").mkdir()
    for wrong, named in (("modules = [1, 2]", r"section \[modules\] must be a table"),
                         ("modules = []", r"section \[modules\] must be a table"),
                         ("[graph]\nallowed = 7", r"\[graph\] allowed must be a list"),
                         ('[references]\nD01 = "docs/x.md"', r"\[references\] D01 must be a list")):
        (tmp_path / "ouroboros" / "domains.toml").write_text(wrong + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=named):
            load_domain_manifest(tmp_path)
    (tmp_path / "ouroboros" / "domains.toml").write_text("[modules]\n", encoding="utf-8")  # a valid empty table
    assert load_domain_manifest(tmp_path).modules == {}
    bad = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path / "bad-data")
    (tmp_path / "ouroboros" / "domains.toml").write_text("modules = []\n", encoding="utf-8")
    refused = bad.execute("query_code", {"op": "architecture", "query": "module_map D01", "root": "system_repo"})
    assert "must be a table" in refused and "0 of 0" not in refused

    real_visible = query_code._visible_file
    monkeypatch.setattr(query_code, "_visible_file", lambda ctx, root, rel, *rest: (
        not str(rel).replace("\\", "/").startswith("web/modules") and real_visible(ctx, root, rel, *rest)))
    registry = ToolRegistry(repo_dir=REPO, drive_root=tmp_path / "data")

    def module_map(arg):
        return registry.execute("query_code", {"op": "architecture", "query": f"module_map {arg}", "root": "system_repo"})

    refused = module_map("web/modules/")
    assert "module_map_scope_not_admitted" in refused and "QUERY_CODE_TRUNCATED" in refused
    assert "enumeration complete" not in refused
    skipped = module_map("web/node_modules/")  # present or not, the inventory never walks it
    assert "module_map_excluded_from_inventory" in skipped and "enumeration complete" not in skipped
    missing = module_map("web/no_such_dir/")
    assert "enumeration complete" in missing and "module_map_scope_not_admitted" not in missing


@pytest.mark.parametrize("files, protected, omits", [
    (("visible.py", "restricted.py"), (), False),                                  # wholly admitted: complete
    (("visible.py", "restricted.py"), ("pkg/restricted.py",), True),             # one sibling skipped
    (("restricted.py",), ("pkg/restricted.py",), True),                          # the only child skipped
    ((), ("pkg/never_created.py",), False),                                       # empty: nothing was skipped
])
def test_module_map_says_when_its_view_skipped_entries_of_the_prefix(tmp_path, files, protected, omits):
    """The enumeration reports one anonymous fact when it actually skips a visited entry (here a black-box reference
    artifact), and the lookup then calls its listing incomplete; a path a policy merely names (never created) is not
    an omission. Which entries were skipped is never said."""
    import subprocess

    from ouroboros.tools.query_code import _query_code
    from ouroboros.tools.registry import ToolContext

    repo = tmp_path / "work"
    (repo / "pkg").mkdir(parents=True)
    for name in files:
        (repo / "pkg" / name).write_text(f'"""Lead for {name}."""\n', encoding="utf-8")
    (repo / "ouroboros").mkdir()
    (repo / "ouroboros" / "domains.toml").write_text('[domains]\nD01 = "Example"\n[modules]\n', encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "data")
    if protected:
        ctx.task_contract = {"resource_policy": {"protected_artifacts": [{
            "id": "reference", "role": "black_box_reference", "paths": list(protected)}]}}
    out = _query_code(ctx, op="architecture", root="system_repo", query="module_map pkg/")
    assert ("QUERY_CODE_TRUNCATED" in out) == omits, out
    assert "restricted.py" not in out or not protected, out


def test_module_map_of_a_shipped_folder_with_an_inventory_excluded_file_is_incomplete(tmp_path):
    """On the shipped tree `skills/ui_design/` holds a file the code inventory excludes (`assets/`); the lookup through
    the real registry must not call its shorter list complete."""
    import subprocess

    from ouroboros.tools.query_code import _query_code
    from ouroboros.tools.registry import ToolContext

    tracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "skills/ui_design/"], capture_output=True, text=True,
                             check=True).stdout.split()
    out = _query_code(ToolContext(repo_dir=REPO, drive_root=tmp_path / "data"), op="architecture", root="system_repo",
                      query="module_map skills/ui_design/")
    listed = [path for path in tracked if f"{path}" in out]
    assert len(listed) < len(tracked), (tracked, out)
    assert "QUERY_CODE_TRUNCATED" in out, out
