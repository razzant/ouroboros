"""Search, ranking, typed zero-hit recovery, and passive Turn-0 index for connected skill sources.

Extracted from ``ouroboros/skill_source_catalog.py`` (size-ratchet split seam) so the agent's
``skill_search`` tool, Web ``Extensions › Browse`` search (``gateway/skill_sources.py``), and
Block C context rendering (``context_sections.py``) share one deterministic search and projection
owner with zero hardcoded stopwords or network side effects during passive reads.
"""

from __future__ import annotations

import math
import pathlib
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_NAME_BREAKS = re.compile(r"[\s_-]+")  # one break in a skill's title or name for the text search
_DEFAULT_MAX_SOURCE_BYTES = 3_600
_DEFAULT_MAX_TOTAL_BYTES = 8_192
_MAX_CATEGORY_OUTLINE = 25

# Field weights: identity/names > connected services & keys > when_to_use & pitch > general text.
_BUCKET_WEIGHTS = (6.0, 4.5, 3.0, 1.0)
_IDENTITY_WEIGHT_FLOOR = 4.5


def _name_form(text: Any) -> str:
    """Normalize whitespace, underscores and hyphens to single spaces (case-folded)."""
    return _NAME_BREAKS.sub(" ", str(text or "").lower()).strip()


def _compact_form(text: Any) -> str:
    """Collapse whitespace, underscores and hyphens so compound spellings match both ways."""
    return _NAME_BREAKS.sub("", str(text or "").lower()).strip()


def _names(item: Dict[str, Any]) -> List[str]:
    """The names an item is shown and found by: the title its card prints, its widget's title,
    the other full names it is known by (``search_names``) and its id."""
    return [str(name) for name in (item.get("title"), item.get("widget_title"), *(item.get("search_names") or []),
                                   item.get("name")) if name]


def _query_tokens(query: str) -> List[str]:
    """Whitespace tokens of ``query``, dropping lone separator tokens (``-`` between words) while
    preserving a query made of nothing else so ``-`` keeps its literal meaning."""
    words = str(query or "").lower().split()
    return [word for word in words if _name_form(word)] or words


def _item_buckets(item: Dict[str, Any]) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Four field buckets ordered by signal strength for ranking and word matching.

    ``item['id']`` (``<source_id>/<name>``) is matched by exact identity in ``matches_words`` /
    ``name_rank`` only — never as a substring, so punctuation in a source id (``ouroboros-community``)
    cannot make ``query='-'`` match every item of that source.
    """
    identity = [*_names(item), str(item.get("registry_slug") or "")]
    services = [*(str(v) for v in (item.get("connects") or []) if v),
                *(str(v) for v in (item.get("needs_keys") or []) if v)]
    intent = [str(item.get("when_to_use") or ""), str(item.get("pitch") or ""),
              str(item.get("mark") or ""), str(item.get("needs") or "")]
    general = [*(str(v) for v in (item.get("category") or []) if v),
               str(item.get("description") or ""), str(item.get("owner") or "")]
    return ([s for s in identity if s], [s for s in services if s],
            [s for s in intent if s], [s for s in general if s])


def _prepare_item(item: Dict[str, Any]) -> Dict[str, Any]:
    buckets = _item_buckets(item)
    prepared: List[Tuple[str, List[str], List[str]]] = []
    for fields in buckets:
        raw_joined = " ".join(fields).lower()
        forms = [f for f in map(_name_form, fields) if f]
        compacts = [c for c in map(_compact_form, fields) if c]
        prepared.append((raw_joined, forms, compacts))
    identity_compacts = set(prepared[0][2]) | set(prepared[1][2])
    return {"buckets": prepared, "identity_compacts": identity_compacts}


def _token_weight(prepared: Dict[str, Any], word: str) -> float:
    """Highest bucket weight matched by ``word`` (raw, separator-normalized, or compound-collapsed)."""
    form = _name_form(word)
    compact = _compact_form(word)
    allow_compact = len(compact) >= 3
    for idx, (raw_joined, forms, compacts) in enumerate(prepared["buckets"]):
        if word in raw_joined:
            return _BUCKET_WEIGHTS[idx]
        if form and any(form in candidate for candidate in forms):
            return _BUCKET_WEIGHTS[idx]
        if allow_compact and any(compact in candidate for candidate in compacts):
            return _BUCKET_WEIGHTS[idx]
    return 0.0


def _whole_compound_match(prepared: Dict[str, Any], query: str) -> bool:
    """Whether the whole query collapses to an identity/service name (``fresh desk`` ↔ ``freshdesk``,
    ``googleworkspace`` ↔ ``google-workspace``)."""
    compact = _compact_form(query)
    if len(compact) < 3:
        return False
    return compact in prepared["identity_compacts"]


def matches_words(item: Dict[str, Any], query: str) -> bool:
    """Strict all-words match over an item's names, services, ``when_to_use``, ``pitch``, ``needs``,
    ``mark``, category, owner and description. Space, ``_`` and ``-`` count as one break, compound
    spellings match both ways on identity/service names, and a lone ``-`` keeps its literal meaning."""
    typed = str(query or "").strip().lower()
    if not typed:
        return True
    if typed == str(item.get("id") or "").lower():
        return True
    prepared = _prepare_item(item)
    if _whole_compound_match(prepared, query):
        return True
    tokens = _query_tokens(query)
    return bool(tokens) and all(_token_weight(prepared, word) > 0.0 for word in tokens)


def name_rank(item: Dict[str, Any], query: str) -> int:
    """How wholly ``query`` names ``item``: 0 exact technical identity (``name``, ``id``,
    ``registry_slug``), 1 exact shown/service name (separator-normalized or compound-collapsed),
    2 neither."""
    typed = str(query or "").strip().lower()
    if typed and typed in {str(item.get(key) or "").lower() for key in ("name", "id", "registry_slug")}:
        return 0
    identity = (*_names(item), item.get("registry_slug"), *(item.get("connects") or []))
    wanted = _name_form(query)
    if wanted and wanted in {_name_form(name) for name in identity if name}:
        return 1
    compact = _compact_form(query)
    if len(compact) >= 3 and compact in {_compact_form(name) for name in identity if name}:
        return 1
    return 2


def rank_items(items: Sequence[Dict[str, Any]], query: str, *, allow_partial: bool = True
               ) -> Tuple[List[Dict[str, Any]], str]:
    """Filter and rank catalog items against ``query`` using zero-stopword field-weighted IDF scoring.

    Returns ``(ranked_items, match_mode)`` where ``match_mode`` is ``"browse"`` (empty query),
    ``"all"`` (exact/all-word hits), or ``"partial"`` (partial token coverage fallback when an
    all-word query yields no hits or misses a strong identity match on a multi-word query).
    Equal scores preserve source order.
    """
    typed = str(query or "").strip()
    if not typed:
        return list(items), "browse"
    tokens = _query_tokens(typed)
    if not tokens:
        return list(items), "browse"

    prepared_list = [_prepare_item(item) for item in items]
    n_docs = len(items)
    # Document frequency of each query token across the candidate pool (corpus rarity = natural IDF).
    doc_freq: Dict[str, int] = {tok: 0 for tok in tokens}
    token_weights_per_item: List[List[float]] = []
    for prepared in prepared_list:
        weights = [_token_weight(prepared, tok) for tok in tokens]
        token_weights_per_item.append(weights)
        for tok, w in zip(tokens, weights):
            if w > 0.0:
                doc_freq[tok] += 1

    idfs = {tok: math.log((n_docs + 1.0) / (doc_freq[tok] + 1.0)) + 1.0 for tok in tokens}
    exact_id = typed.lower()

    all_hits: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
    partial_hits: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
    identity_partials: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []

    for idx, (item, prepared, weights) in enumerate(zip(items, prepared_list, token_weights_per_item)):
        nr = name_rank(item, typed)
        is_exact_id = exact_id == str(item.get("id") or "").lower()
        whole_compound = _whole_compound_match(prepared, typed)
        matched_count = sum(1 for w in weights if w > 0.0)
        all_ok = is_exact_id or whole_compound or (matched_count == len(tokens))
        score = sum(w * idfs[tok] for tok, w in zip(tokens, weights) if w > 0.0)
        if all_ok:
            all_hits.append(((nr, -round(score, 6), idx), item))
        elif allow_partial and len(tokens) >= 2 and matched_count > 0:
            has_distinctive = any(w > 0.0 and len(_name_form(tok)) >= 2 for tok, w in zip(tokens, weights))
            if not has_distinctive:
                continue
            has_identity = any(w >= _IDENTITY_WEIGHT_FLOOR and len(_name_form(tok)) >= 2
                               for tok, w in zip(tokens, weights))
            key = (-round(score, 6), -matched_count, idx)
            partial_hits.append((key, item))
            if has_identity:
                identity_partials.append((key, item))

    if all_hits:
        all_hits.sort(key=lambda pair: pair[0])
        ordered = [item for _, item in all_hits]
        if allow_partial and identity_partials:
            identity_partials.sort(key=lambda pair: pair[0])
            ordered.extend(item for _, item in identity_partials)
        return ordered, "all"

    if allow_partial and partial_hits:
        partial_hits.sort(key=lambda pair: pair[0])
        return [item for _, item in partial_hits], "partial"

    return [], "all"


def typed_zero_hit_recovery(query: str, sources: Sequence[Dict[str, Any]], *,
                            network_allowed: bool = True) -> Dict[str, Any]:
    """Structured recovery facts when ``skill_search`` returns zero hits (unknown is not absent)."""
    searched = []
    unread: List[str] = []
    errored: List[str] = []
    registries: List[str] = []
    for row in sources:
        state = str(row.get("state") or "")
        entry: Dict[str, Any] = {
            "id": str(row.get("id") or ""),
            "name": str(row.get("name") or ""),
            "kind": str(row.get("kind") or ""),
            "state": state,
        }
        if row.get("error"):
            entry["error"] = str(row["error"])[:200]
            errored.append(entry["name"] or entry["id"])
        elif state in {"reading", "unread"}:
            unread.append(entry["name"] or entry["id"])
        if entry["kind"] == "registry":
            registries.append(entry["name"] or entry["id"])
        searched.append(entry)

    parts = ["Zero hits is not proof that no matching skill exists."]
    if not network_allowed:
        parts.append("Network is disabled (allowed_resources.network=false), so registries and remote refreshes were skipped.")
    if unread:
        parts.append(f"Sources still reading or unread: {', '.join(unread)}; retry shortly or query by source.")
    if errored:
        parts.append(f"Sources with fetch errors: {', '.join(errored)}.")
    if registries and network_allowed:
        parts.append(f"Search-only registries ({', '.join(registries)}) use lexical search and are not exhaustively listed.")
    parts.append("Catalog text is mostly English: try a single distinctive English service or tool word, or browse by source/category.")
    return {"searched_sources": searched, "recovery_note": " ".join(parts)}


def _clean_text(value: Any, limit: int = 80) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    text = text.replace("|", "\\|").replace("#", "＃")
    return text[:limit].rstrip() if len(text) > limit else text


def _compact_entry_label(item: Dict[str, Any]) -> str:
    """Compact uninstalled item label: ``name`` (plus ``(Title)`` only when distinct; plus
    ``[connects]`` only when a service token is not already in name/title)."""
    name = _clean_text(item.get("name"), 64)
    if not name:
        return ""
    title = _clean_text(item.get("title"), 64)
    label = name
    shown_forms = {_name_form(name), _compact_form(name)}
    if title and _name_form(title) not in shown_forms and _compact_form(title) not in shown_forms:
        label = f"{name} ({title})"
    basis = f"{_name_form(name)} {_name_form(title)} {_compact_form(name)} {_compact_form(title)}"
    extra_connects = []
    for svc in item.get("connects") or []:
        clean = _clean_text(svc, 40)
        if clean and _name_form(clean) not in basis and _compact_form(clean) not in basis:
            extra_connects.append(clean)
    if extra_connects:
        label = f"{label} [{', '.join(extra_connects[:2])}]"
    return label


def _category_outline(items: Sequence[Dict[str, Any]], snapshot: Dict[str, Any]) -> List[str]:
    """Distinct sorted category labels (no volatile counts) when a source has structured categories."""
    labels = {str(c.get("id") or ""): _clean_text(c.get("label") or c.get("id"), 40)
              for c in (snapshot.get("categories") or []) if isinstance(c, dict) and c.get("id")}
    seen: List[str] = []
    seen_set: set[str] = set()
    for item in items:
        for cat in item.get("category") or []:
            cid = str(cat or "").strip()
            if cid and cid not in seen_set:
                seen_set.add(cid)
                seen.append(labels.get(cid) or _clean_text(cid, 40))
    return sorted(seen)


def render_available_sources_index(
    drive_root: pathlib.Path,
    *,
    repo_dir: Optional[pathlib.Path] = None,
    installed_names: Iterable[str] = (),
    max_source_bytes: int = _DEFAULT_MAX_SOURCE_BYTES,
    max_total_bytes: int = _DEFAULT_MAX_TOTAL_BYTES,
) -> Tuple[str, str]:
    """Passive Turn-0 projection of uninstalled skills across connected sources (full, operative).

    Reads ONLY local cached snapshots (``cached_snapshots`` + ``read_meta``): never triggers
    network fetches or background threads, carries no timestamps or volatile counts, sits inside
    the Installed Skills section's untrusted-data framing, and bounds both per-source and total
    UTF-8 bytes so large or multi-repo installs step down cleanly.
    """
    from ouroboros.skill_source_catalog import cached_snapshots, items_for
    from ouroboros.skill_source_git import read_meta
    from ouroboros.skill_sources import load_sources

    rows = load_sources()
    if not rows:
        return "", ""
    installed = {str(name or "").strip() for name in installed_names if str(name or "").strip()}
    snapshots = cached_snapshots(pathlib.Path(drive_root), rows, repo_dir=repo_dir)

    full_header = (
        "Available from connected sources (not installed; cached local snapshots only — registries and "
        "unread sources are not listed, so absence here is not absence; skill_search(id='<source>/<name>') "
        "previews a skill, skill_search(query='...') searches all sources):"
    )
    op_header = (
        "Connected skill sources (skill_search(query='...') searches; skill_search(id='<source>/<name>') previews):"
    )
    full_lines = [full_header]
    op_lines = [op_header]
    used_bytes = 0
    has_full_rows = False

    for row in rows:
        sid = _clean_text(row.get("id"), 64)
        sname = _clean_text(row.get("name") or sid, 64)
        trust = _clean_text(row.get("trust") or "review", 24)
        kind = str(row.get("kind") or "")
        prefix = f"  * {sname} [{sid}, {trust}]"

        if kind == "registry":
            line = f"{prefix}: search-only registry (not listed here) — skill_search(source={sid!r}, query=...)"
            full_lines.append(line)
            op_lines.append(f"{prefix}: search-only registry")
            has_full_rows = True
            continue
        if kind == "local":
            line = f"{prefix}: local folder (scanned on search) — skill_search(source={sid!r})"
            full_lines.append(line)
            op_lines.append(f"{prefix}: local folder")
            has_full_rows = True
            continue

        _row, snapshot = snapshots.get(row["id"], (row, None))
        meta = read_meta(pathlib.Path(drive_root), row) if kind in {"hub", "git"} else {}
        if snapshot is None:
            if meta.get("error"):
                full_lines.append(f"{prefix}: catalog refresh failed — skill_search(source={sid!r}) retries")
                op_lines.append(f"{prefix}: refresh failed")
            else:
                full_lines.append(f"{prefix}: not fetched yet — skill_search(source={sid!r}) reads it")
                op_lines.append(f"{prefix}: not fetched yet")
            has_full_rows = True
            continue

        uninstalled = [item for item in items_for(row, snapshot)
                       if item.get("name") and item["name"] not in installed and not item.get("withdrawn")]
        stale_note = "; last refresh failed" if meta.get("error") else ""
        if not uninstalled:
            if stale_note:
                full_lines.append(f"{prefix}: cached snapshot (all installed{stale_note})")
                op_lines.append(f"{prefix}: cached (refresh failed)")
                has_full_rows = True
            continue

        labels = [lbl for lbl in (_compact_entry_label(item) for item in uninstalled) if lbl]
        joined = ", ".join(labels)
        candidate = f"{prefix}{(' (cached' + stale_note + ')') if stale_note else ''}: {joined}"
        cand_bytes = len(candidate.encode("utf-8"))
        remaining = max_total_bytes - used_bytes

        if cand_bytes <= max_source_bytes and cand_bytes <= remaining:
            full_lines.append(candidate)
            used_bytes += cand_bytes
        else:
            cats = _category_outline(uninstalled, snapshot)
            if cats and len(cats) <= _MAX_CATEGORY_OUTLINE:
                line = (f"{prefix}{(' (cached' + stale_note + ')') if stale_note else ''}: "
                        f"categories {', '.join(cats)} — skill_search(source={sid!r}, category=...)")
            else:
                line = (f"{prefix}{(' (cached' + stale_note + ')') if stale_note else ''}: "
                        f"large catalog — skill_search(source={sid!r}, query=...)")
            full_lines.append(line)
            used_bytes += len(line.encode("utf-8"))
        op_lines.append(f"{prefix}: available via skill_search{(' (refresh failed)' if stale_note else '')}")
        has_full_rows = True

    if not has_full_rows:
        return "", ""
    return "\n".join(full_lines), "\n".join(op_lines)


def manifest_setup_facts(manifest: Any) -> Tuple[List[str], List[str]]:
    """Public declared ``secret_fields`` ids and OAuth ``sign_in`` service labels (never values)."""
    if manifest is None:
        return [], []
    secret_ids: List[str] = []
    try:
        from ouroboros.secret_requests import declared_secret_fields

        secret_ids = sorted(declared_secret_fields(manifest))
    except Exception:
        secret_ids = []
    sign_ins: List[str] = []
    try:
        from ouroboros.service_sign_in_declaration import parse as parse_sign_ins

        services, _problems = parse_sign_ins((getattr(manifest, "raw_extra", None) or {}).get("sign_in"))
        sign_ins = [f"{svc.id} ({svc.label})" if svc.label else svc.id for svc in services.values()]
    except Exception:
        sign_ins = []
    return secret_ids, sign_ins


def registry_item_detail(drive_root: pathlib.Path, row: Dict[str, Any], slug: str, *,
                         max_about_chars: int = 20_000, network_allowed: bool = True) -> Dict[str, Any]:
    """Detail preview for a registry item (ClawHub ``<source>/<slug>``)."""
    from ouroboros.marketplace.clawhub import ClawHubNotFoundError, _detail_summary
    from ouroboros.skill_source_catalog import _join_installed, _registry_page_items, installed_index

    if not network_allowed:
        raise PermissionError(f"Reading {row['name']} details requires network access (allowed_resources.network=false).")
    try:
        summary = _detail_summary(slug, registry_url=row.get("url") or None, timeout_sec=15, merge_skill_detail=True)
    except ClawHubNotFoundError:
        raise LookupError(f"{slug!r} is not in {row['name']}") from None
    built = _registry_page_items(row, {"results": [summary]})
    if not built:
        raise LookupError(f"{slug!r} is not a skill in {row['name']}")
    item = built[0]
    _join_installed([item], installed_index(drive_root), {row["id"]: row}, {row["id"]: None}, drive_root=drive_root)
    raw = summary.raw if isinstance(summary.raw, dict) else {}
    full_about = str(raw.get("readme") or raw.get("markdown") or summary.description or summary.summary or "")
    about, truncated = full_about[:max_about_chars], len(full_about) > max_about_chars
    uses = [{"kind": "key", "id": key, "label": f"Uses your {key}"} for key in item.get("needs_keys") or []]
    versions = [{"version": v, "digest": "", "current": v == summary.latest_version}
                for v in (summary.versions or ([summary.latest_version] if summary.latest_version else []))]
    links = {k: v for k, v in {"homepage": summary.homepage}.items() if v}
    return {"item": item, "about": about, "about_error": "", **({"about_truncated": True} if truncated else {}),
            "uses": uses, "versions": versions, "links": links}


def append_available_sources(lines: List[str], operative: List[str], drive_root: pathlib.Path,
                             repo_dir: Optional[pathlib.Path], summary_rows: Sequence[Any]) -> None:
    """Append the passive connected-sources index to ``lines`` and ``operative`` (fail-soft with gap note)."""
    try:
        installed = {str(row.get("name") or "") for row in summary_rows if isinstance(row, dict) and row.get("name")}
        avail_full, avail_op = render_available_sources_index(
            pathlib.Path(drive_root), repo_dir=repo_dir, installed_names=installed)
        if avail_full:
            lines.append(avail_full)
        if avail_op:
            operative.append(avail_op)
    except Exception as exc:
        note = f"Available skill sources could not be read ({type(exc).__name__}); skill_search() reads them."
        lines.append(note)
        operative.append(note)


__all__ = [
    "_compact_form",
    "_name_form",
    "_names",
    "append_available_sources",
    "manifest_setup_facts",
    "matches_words",
    "name_rank",
    "rank_items",
    "registry_item_detail",
    "render_available_sources_index",
    "typed_zero_hit_recovery",
]
