#!/usr/bin/env python3
"""Measure the commit triad packet for one staged change — offline, $0.

Reports, for the checkout at ``--repo`` (its INDEX is the reviewed change; every
governance corpus it selects — BIBLE.md, the checklist section + archive, and
whatever ``tools/governance_context.py`` inlines or navigates for these touched
paths — is read from that one checkout):

* the triad touched-file pack BEFORE and AFTER the disclosed pack exclusions
  (``review_file_pack.triad_pack_exclusions``: span-only release carriers on a
  VERSION-staged commit, governance docs byte-identical to the inlined prefix);
* the governance context the triad packet carries, tier by tier: the byte-stable
  prefix (checklist section + archive + tier-1 inline rules), the change-class
  selection and the navigation maps that open the dynamic tail, and the
  constitutional head (preamble + BIBLE.md) each api row receives per round;
* the ZERO-DIFF message — everything an api row receives before the first pack
  or diff byte, serialized as ``_multi_model_review_async`` sends it: the
  constitutional head + the stable prefix + the governance tail and dynamic
  scaffolding rendered with an empty pack and diff + the fixed user turn — the
  quorum input limit and scoped density of the rows that RECEIVE the packet
  (the same frozen seats, reserves and vote rule as the gate; native and
  session rows retrieve with their own tools and have no packet budget), and the
  headroom that limit leaves for the pack + diff. A panel whose every row
  retrieves gets the explicit "no API pack is assembled for this panel" instead
  of a number.

Units: chars, the host's own ``utils.estimate_tokens`` (chars/4 — the unit
``review_admission.fit_triad_prompt`` compares against the quorum limit, so every
limit/headroom figure is in it) and tiktoken ``o200k_base`` (not Anthropic's
tokenizer) are printed side by side and never conflated.

One change, checked: every arm reads the checkout's INDEX as the reviewed change
while the packs read working-tree text. Those coincide only when the index IS
the working tree, so a checkout with an unstaged edit or an untracked file is
refused with the typed :class:`MeasuredCheckoutDirty` (exit 2) instead of
measured across two changes.

Offline by construction: the gate's resolver reads settings, retained capability
evidence and read-only owned-server facts without fetching remote metadata or
publishing observations. Unknown capacity uses the gate's layout assumption;
an unbound tokenizer stays cold. The o200k BPE is separately read from the local
tiktoken cache (``TIKTOKEN_CACHE_DIR``); a missing BPE is disclosed, never
downloaded. Nothing is dispatched.

Usage::

    python devtools/measure_review_pack.py --repo /path/to/checkout [--json]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# The fixed user turn `review._dispatch_unified_review` sends under the system
# packet (its `content=` argument): reviewer input the fit ladder never sees.
TRIAD_USER_TURN = "Review the staged diff and context provided in the instructions above."
FIT_UNITS = ("chars/4 (utils.estimate_tokens) — the unit review_admission.fit_triad_prompt "
             "compares against the quorum limit")
NO_API_PACK_NOTE = (
    "no API pack is assembled for this panel: every configured row retrieves the subject with its "
    "own tools (session and native API rows), so there is no quorum input "
    "limit and no headroom to report")


class TokenizerUnavailable(RuntimeError):
    """The o200k BPE is not in the local tiktoken cache; this measurer never downloads it."""


class MeasuredCheckoutDirty(RuntimeError):
    """The checkout's index is not its working tree: its arms would measure two different changes."""


def _o200k():
    """tiktoken ``o200k_base`` from the LOCAL BPE cache only.

    ``tiktoken.load.read_file_cached`` serves the cache and otherwise calls
    ``read_file`` (an HTTP GET) through its module namespace at call time, so
    binding that name to a typed refusal for the duration of the load turns the
    download path into :class:`TokenizerUnavailable` instead of a network call."""
    import tiktoken
    from tiktoken import load as tiktoken_load

    def _refuse(blobpath: str) -> bytes:
        raise TokenizerUnavailable(
            f"o200k_base BPE is not cached locally (would fetch {blobpath}); "
            "point TIKTOKEN_CACHE_DIR at a warmed cache — this measurer never downloads")

    fetch = tiktoken_load.read_file
    tiktoken_load.read_file = _refuse
    try:
        return tiktoken.get_encoding("o200k_base")
    finally:
        tiktoken_load.read_file = fetch


def _measure(text: str, enc) -> dict:
    from ouroboros.utils import estimate_tokens

    return {
        "chars": len(text),
        "chars_div_4": int(estimate_tokens(text)),
        "o200k": len(enc.encode(text, disallowed_special=())) if enc is not None else None,
    }


def _staged_entries(repo: pathlib.Path) -> list[tuple[str, str, str]]:
    """``(status, current_path, source_path)`` per staged entry, through the host's
    own ``parse_git_name_status`` — so a rename names both ends and a staged
    deletion stays a ``D`` entry instead of a current path that resolves to
    nothing."""
    from ouroboros.tools.review_file_pack import parse_git_name_status

    out = subprocess.run(
        ["git", "diff", "--cached", "--name-status"], cwd=str(repo),
        check=True, capture_output=True, text=True,
    ).stdout
    return parse_git_name_status(out)


def _porcelain(repo: pathlib.Path) -> str:
    """``git status --porcelain`` — the worktree state the one-change invariant reads."""
    return subprocess.run(
        ["git", "--no-optional-locks", "status", "--porcelain"], cwd=str(repo), check=True, capture_output=True, text=True).stdout


def _require_index_is_worktree(porcelain: str) -> None:
    """The one-change invariant every arm rests on (module docstring): an entry
    with a worktree-column status — an unstaged edit (``XM``), an untracked file
    (``??``) — means the packs would read text the index never staged. Typed
    refusal, never a silently cross-arm number."""
    dirty = [line for line in porcelain.splitlines() if len(line) > 1 and line[1] != " "]
    if dirty:
        raise MeasuredCheckoutDirty(
            "the checkout's index is not its working tree — stage or stash these before measuring: "
            + "; ".join(dirty))


def _panel_rows(plan: dict) -> list[dict]:
    """Use commit_triad_delivery's resolved delivery, including direct native
    API rows. Only packet recipients constrain the fit ladder and get a pack."""
    from ouroboros.reviewer_slot_config import row_plan_retrieves

    actors = list(plan.get("subagent_ids") or [])
    rows = []
    for i, (model, route) in enumerate(zip(plan["models"], plan["routes"])):
        actor = str(actors[i] if i < len(actors) else "")
        rows.append({"model": model, "route": str(getattr(route, "value", route)), "subagent_id": actor,
                     "receives_pack": not row_plan_retrieves(plan, i)})
    return rows


def _checklist_section(repo: pathlib.Path) -> str:
    """``review._load_checklist_section()`` (body layer) read from the TARGET checkout.

    The runtime reads the checklist from its own REPO_ROOT (a frozen contract);
    this measurer measures one checkout, so the same layered sections + archive
    come from ``repo`` (``review_helpers.load_checklist_layers`` pointed at it)."""
    from ouroboros.tools.review_helpers import load_checklist_layers

    section = load_checklist_layers("body", repo / "docs" / "CHECKLISTS.md")
    archive = (repo / "docs" / "CHECKLISTS_ARCHIVE.md").read_text(encoding="utf-8").strip()
    return f"{section}\n\n{archive}" if archive else section


def _governance_prefix(
    repo: pathlib.Path, touched_paths: list[str], usable_window: int | None,
) -> dict[str, str]:
    """The governance regions exactly as `_prepare_unified_review` assembles them.

    ``governance_context`` is the ONE decision about which rules a packet
    carries: tier 1 rides the cache-marked stable prefix, the change-class
    selection and the navigation maps open the dynamic tail. A panel with no api
    row assembles no packet, so it asks for no governance — the same branch the
    runtime takes. The principal checklist and repository documents are read
    from ``repo``; the shared ownership section follows the runtime loader and
    comes from the executing checkout. Cross-checkout measurements therefore
    retain that disclosed mixed-source boundary."""
    from ouroboros.tools import review
    from ouroboros.tools.governance_context import GovernanceContext, governance_context
    from ouroboros.tools.review_prompt_text import REPO_ANTI_PATTERN_LOCK_GUARD

    checklist = _checklist_section(repo)
    governance = governance_context(
        repo,
        surface="triad",
        touched_paths=touched_paths,
        usable_window_tokens=usable_window,
        delivery="packet",
        checklist_section_text=checklist,
        already_inline=("BIBLE.md", "docs/CHECKLISTS_ARCHIVE.md"),
    ) if usable_window is not None else GovernanceContext()
    stable = review._REVIEW_PROMPT_TEMPLATE_STABLE.format(
        preamble=review.review_preamble("body"),
        json_contract=review.REVIEW_JSON_ARRAY_CONTRACT,
        anti_pattern_lock_guard=REPO_ANTI_PATTERN_LOCK_GUARD,
        checklist_section=checklist,
    ) + (f"\n{governance.stable_inline}\n" if governance.stable_inline.strip() else "")
    tail = "\n\n".join(
        part for part in (governance.selected_inline, governance.navigation) if part.strip())
    return {
        "stable_prefix": stable,
        "checklist_section": checklist,
        "tier_1_inline_rules": governance.stable_inline,
        "change_class_selection": governance.selected_inline,
        "navigation_maps": governance.navigation,
        "governance_tail": tail,
        "manifest": governance.manifest,
        "inline_whole_documents": governance.inline_whole_documents,
    }


def _constitutional_head(repo: pathlib.Path) -> str:
    """`_multi_model_review_async`'s stable head: the preamble + BIBLE.md from ``repo``."""
    from ouroboros.tools import review_multi_model as mm
    from ouroboros.tools.review_helpers import load_governance_doc

    bible = load_governance_doc(repo, "BIBLE.md", on_missing="explicit")
    return mm._CONSTITUTIONAL_PREAMBLE + "### BIBLE.md (Full Text)\n\n" + bible + "\n\n---\n\n## REVIEW INSTRUCTIONS\n\n"


def _zero_diff_message(repo: pathlib.Path, prefix: dict[str, str], paths: list[str]) -> dict[str, str]:
    """Every byte an api row receives BEFORE the pack and the diff, part by part in
    wire order: the constitutional head (prepended to the system content), the
    stable prefix, the governance tail plus the dynamic scaffolding
    (`_REVIEW_PROMPT_TEMPLATE_DYNAMIC` with an empty pack and diff: the goal
    section of an empty commit message, no scope, no rebuttal, no history, the
    changed-files list) and the fixed user turn."""
    from ouroboros.tools import review
    from ouroboros.tools.review_helpers import build_goal_section, build_scope_section

    tail = prefix["governance_tail"]
    dynamic = (f"{tail}\n\n" if tail else "") + review._REVIEW_PROMPT_TEMPLATE_DYNAMIC.format(
        goal_section=build_goal_section("", "", ""),
        scope_section=build_scope_section(""),
        current_files_section="",
        rebuttal_section="",
        review_history_section="",
        diff_text="",
        changed_files="\n".join(paths),
        task_evidence_section="",  # No task trace is part of this zero-diff baseline.
    )
    return {
        "constitutional_head_preamble_plus_BIBLE": _constitutional_head(repo),
        "stable_prefix": prefix["stable_prefix"],
        # `_assemble_prompt` joins stable + "\n" + dynamic; the separator rides
        # with the tail, and the governance tail opens that dynamic half.
        "dynamic_scaffolding_empty_pack_and_diff": "\n" + dynamic,
        "user_turn": TRIAD_USER_TURN,
    }


def _cached_window(model: str, **binding) -> tuple[int, str]:
    """The gate's bound sizing window, without fetching or publishing evidence."""
    from ouroboros.reviewer_window import resolve_reviewer_window

    resolved = resolve_reviewer_window(model, allow_fetch=False, **binding)
    window = resolved.sizing_window()
    if resolved.window_tokens > 0 or (resolved.window_record and resolved.window_record.boundary is not None):
        locality = "read-only owned server" if resolved.use_local else "cache-only"
        return window, f"{resolved.status}{' stale' if resolved.stale else ''} ({locality})"
    note = "window unknown (cache-only)"
    return window, (f"{note}; sized at the ladder's {window:,} default" if window else
                    f"{note}; kept the ladder's input budget")


def _quorum_limit(seats: list, votes=None) -> tuple[int, dict[str, dict], int]:
    """Packet cap and governance share from the same cache-only recipient sizing."""
    from ouroboros.reviewer_window import reviewer_input_limit, reviewer_window_binding
    from ouroboros.tools.review_admission import packet_quorum_limit, packet_slot_reserves
    from ouroboros.tools.review_helpers import calibrated_input_token_limit, review_token_density

    slots, limits, usable = {}, {}, {}
    for seat in seats:
        model, sid, binding = seat.model, seat.slot_id, reviewer_window_binding(seat)
        window, evidence = _cached_window(model, **binding)
        reserve, margin = packet_slot_reserves(model, window, binding)
        density, source = review_token_density(model, window, binding=binding)
        limits[sid] = max(0, calibrated_input_token_limit(
            model, context_window=window, output_reserve=reserve, tokenizer_margin=margin,
            binding=binding, density=density))
        usable[sid] = max(0, reviewer_input_limit(window, reserve) - margin)
        slots[sid] = {"model": model, "window": int(window), "evidence": evidence, "density": density,
                      "density_source": source, "input_limit_chars_div_4": limits[sid]}
    keys = list(slots)
    return packet_quorum_limit(keys, limits, votes), slots, packet_quorum_limit(keys, usable, votes)


def measure(repo: pathlib.Path) -> dict:
    from ouroboros.reviewer_slot_config import commit_triad_delivery
    from ouroboros.tools.review_admission import packet_seats
    from ouroboros.tools.review_file_pack import build_touched_file_pack, triad_pack_exclusions

    try:
        enc, tokenizer = _o200k(), "o200k_base from the local tiktoken cache"
    except (ImportError, TokenizerUnavailable) as exc:
        enc, tokenizer = None, f"o200k unavailable (cache-only): {exc}"
    entries = _staged_entries(repo)
    paths = [ep[1] for ep in entries]  # the --name-only list the triad packs
    porcelain = _porcelain(repo)
    _require_index_is_worktree(porcelain)
    # The governance selection is change-relative and packet-only, so the panel
    # is resolved first: an all-retrieving panel assembles neither.
    plan = commit_triad_delivery()
    panel_rows = _panel_rows(plan)
    indices = [index for index, row in enumerate(panel_rows) if row["receives_pack"]]
    api_models = [panel_rows[index]["model"] for index in indices]
    limit, slots, usable = _quorum_limit(*packet_seats(plan, indices)) if indices else (None, {}, None)
    prefix = _governance_prefix(repo, paths, usable)

    def _pack(exclude: set[str], note: str) -> str:
        section, omitted = build_touched_file_pack(repo, paths, exclude_paths=exclude)
        if omitted:
            section += (f"\n\n⚠️ OMISSION NOTE: {len(omitted)} file(s) omitted from direct context: "
                        f"{', '.join(omitted)}")
        if note:
            section += f"\n\n{note}"
        return section

    excluded, note = triad_pack_exclusions(
        repo, paths, prefix_texts=dict(prefix["inline_whole_documents"]))
    before, after = _pack(set(), ""), _pack(excluded, note)
    per_file = {}
    for rel in paths:
        one, _ = build_touched_file_pack(repo, [rel])
        per_file[rel] = {**_measure(one, enc), "excluded": rel in excluded}
    zero_parts = _zero_diff_message(repo, prefix, paths)
    zero_tokens = _measure("".join(zero_parts.values()), enc)["chars_div_4"]
    fit: dict = {
        "units": FIT_UNITS,
        "panel_models": [row["model"] for row in panel_rows],
        "panel_rows": panel_rows,
        "api_pack_models": api_models,
        "zero_diff_message_chars_div_4": zero_tokens,
    }
    if limit is not None:
        headroom = limit - zero_tokens
        fit.update({
            "slots": slots,
            "quorum_input_limit_chars_div_4": limit,
            "headroom_after_zero_diff_message": headroom,
            "headroom_for_diff_before": headroom - _measure(before, enc)["chars_div_4"],
            "headroom_for_diff_after": headroom - _measure(after, enc)["chars_div_4"],
            # fit_triad_prompt sizes stable prefix + dynamic tail only: the head
            # and the user turn are billed input it never counts.
            "uncounted_by_fit_triad_prompt_chars_div_4": _measure(
                zero_parts["constitutional_head_preamble_plus_BIBLE"] + zero_parts["user_turn"], enc)["chars_div_4"],
        })
    else:
        fit["no_api_pack"] = NO_API_PACK_NOTE
    return {
        "repo": str(repo),
        "staged_paths": paths,
        "tokenizer": tokenizer,
        "touched_pack": {
            "before": _measure(before, enc),
            "after": _measure(after, enc),
            "excluded_paths": sorted(excluded),
            "exclusion_note": note,
            "per_file": per_file,
        },
        "governance_context": {
            "stable_prefix_total": _measure(prefix["stable_prefix"], enc),
            "governance_tail_total": _measure(prefix["governance_tail"], enc),
            "manifest": prefix["manifest"],
            "parts": {
                "checklist_section_plus_archive": _measure(prefix["checklist_section"], enc),
                "tier_1_inline_rules": _measure(prefix["tier_1_inline_rules"], enc),
                "change_class_selection": _measure(prefix["change_class_selection"], enc),
                "navigation_maps": _measure(prefix["navigation_maps"], enc),
                "constitutional_head_preamble_plus_BIBLE": _measure(
                    zero_parts["constitutional_head_preamble_plus_BIBLE"], enc),
            },
        },
        "zero_diff_message": {
            "components": list(zero_parts),
            "total": _measure("".join(zero_parts.values()), enc),
            "parts": {name: _measure(text, enc) for name, text in zero_parts.items()},
        },
        "fit": fit,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="checkout whose staged change is measured")
    parser.add_argument("--json", action="store_true", help="print the full JSON report only")
    args = parser.parse_args(argv)
    try:
        report = measure(pathlib.Path(args.repo).resolve())
    except MeasuredCheckoutDirty as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    pack, fit = report["touched_pack"], report["fit"]
    print(f"staged paths: {len(report['staged_paths'])}; excluded: {pack['excluded_paths']}")
    for arm in ("before", "after"):
        m = pack[arm]
        print(f"touched pack {arm:6}: {m['chars']:>10,} chars  {m['chars_div_4']:>9,} chars/4  {m['o200k']!s:>9} o200k")
    for rel, m in sorted(pack["per_file"].items(), key=lambda kv: -(kv[1]["o200k"] or kv[1]["chars"])):
        flag = "CUT " if m["excluded"] else "keep"
        print(f"  {flag} {rel:40} {m['chars']:>10,} chars {m['o200k']!s:>9} o200k")
    print(f"governance context (one checkout: {report['repo']}), per api row, per round:")
    for name, m in report["governance_context"]["parts"].items():
        print(f"  {name:42} {m['chars']:>10,} chars {m['o200k']!s:>9} o200k")
    total = report["governance_context"]["stable_prefix_total"]
    print(f"  stable prefix total (without BIBLE head) {total['chars']:>10,} chars {total['o200k']!s:>9} o200k")
    tail = report["governance_context"]["governance_tail_total"]
    print(f"  change-relative governance tail          {tail['chars']:>10,} chars {tail['o200k']!s:>9} o200k")
    for row in report["governance_context"]["manifest"]:
        print(f"  {str(row.get('path') or '?'):42} tier {row.get('tier')} {row.get('disposition')} "
              f"{int(row.get('chars') or 0):>9,} chars — {row.get('reason')}")
    zero = report["zero_diff_message"]
    print(f"zero-diff message ({' + '.join(zero['components'])}): "
          f"{zero['total']['chars']:,} chars  {zero['total']['chars_div_4']:,} chars/4  {zero['total']['o200k']!s} o200k")
    print("panel rows (delivery class as review.py decides it before fit_triad_prompt):")
    for row in fit["panel_rows"]:
        actor = f" via configured subagent {row['subagent_id']}" if row["subagent_id"] else ""
        print(f"  {row['model']:36} {row['route']}{actor}: "
              f"{'receives the api pack' if row['receives_pack'] else 'retrieves — no pack, outside the fit ladder'}")
    if "no_api_pack" in fit:
        print(fit["no_api_pack"])
    else:
        print(f"api pack rows {fit['api_pack_models']}: quorum input limit "
              f"{fit['quorum_input_limit_chars_div_4']:,} [{fit['units']}]")
        for sid, slot in fit["slots"].items():
            print(f"  {sid}: {slot['model']} — window {slot['window']:>9,} ({slot['evidence']}); "
                  f"density {slot['density']:.3f} ({slot['density_source']}); slot limit {slot['input_limit_chars_div_4']:,}")
        print(f"headroom after the zero-diff message: {fit['headroom_after_zero_diff_message']:,}; "
              f"for the pack + diff: before {fit['headroom_for_diff_before']:,} -> after {fit['headroom_for_diff_after']:,}")
        print(f"  (fit_triad_prompt sizes stable prefix + dynamic tail only; it does not count the "
              f"{fit['uncounted_by_fit_triad_prompt_chars_div_4']:,} chars/4 of constitutional head + user turn)")
    print(f"tokenizer: {report['tokenizer']}")
    print(pack["exclusion_note"] or "(no exclusion note)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
