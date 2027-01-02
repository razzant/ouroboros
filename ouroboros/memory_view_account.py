"""How my story shows an account I wrote, and the records it tells in their place.

An account (``chronicle_store.publish_account``) is my own text over exact source versions of
one room or many. It enters ``## My story`` only through my selection (``select_account``): the
acting selection says whether it is shown and which named records of the story it tells
instead (``told_by``). The resident block keeps its period, counts and one exact composition
reader instead of a row per source or replaced record; with a story, a replaced record leaves its
own room's page too (``memory_view._capture_room``; a story-less nanny keeps it), where one line
(``told_here``) names how many of the room's records accounts tell, and which ones; each stays one
``memory_read`` away. The verified quotes I chose to keep stand under the account's words, as a page's do.
New corrections and rejections stay whole beside the unchanged account until a newly authored account
cites their source versions; my acceptances of drafts, which change no word, are one count with their reader
(``counted_changes``). A record it tells whose version none of its sources cites (through nested
accounts and parts) keeps every signed correction and rejection of mine beside it (``told_fixes``); a
cited one's are inside the version cited or reported as later changes. Reporting them does not compare
the account with its cited versions for omissions; a later correction may still name an old omission,
and leaving out what a cited version says is my own choice. Mere correction or re-selection of an old
account does not update its frozen edges. The host reports these facts, draft decisions, folds and
gaps; it never rewrites meaning. On a window too tight for the whole view an account stands by its first
sentence, with my human's quotes, the changes of what it tells and of its own sources, a count of those further
below, what it tells in count and its address, and goes no lower (``memory_view_telling.keeps_lead``).

Only facts of the records, never a reason to read them. Nothing here reads a file.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from ouroboros.recorded_text import display_text
from ouroboros import chat_chain, memory_inventory
from ouroboros.chronicle_store import ChronicleStore, draft_signer, source_time_span
from ouroboros.deadline_utils import parse_deadline_ts
from ouroboros.memory_view_legacy import indented


def _date(value: Any) -> str:
    return str(value or "")[:10] or "date not recorded"


def _change_facts(change: Mapping[str, Any]) -> tuple:
    """``(kind, basis)`` of one nested change: its signed act and what its citing edge recorded."""
    event, revision = change["event"], change.get("revision")
    basis = (f"cited revision {revision}; later change not in that source account" if revision else
             "part member; member revision was not recorded")
    return event["kind"] if event["kind"] == "correction" else "acceptance" if event["accepted"] else "rejection", basis


def source_change_lines(src: Mapping[str, Any], of: str = "account") -> List[str]:
    """Signed changes below a cited source, as the exact account reader (``tools/chronicle``) prints them: each
    change with its full chain and both readers. The story prints the same facts once each (``story_change_lines``).
    ``of``: the record whose source it is (a telling's exact read prints its held and cited records the same way).

    These facts do not rewrite any narrative. A part has no recorded member revision, unlike an
    account's frozen source edge, so its member changes carry no invented incorporation claim.
    """
    lines = []
    for change in src.get("nested_changes") or ():
        event, ident, revision = change["event"], change["source_id"], change.get("revision")
        kind, basis = _change_facts(change)
        lines.append(f"- {kind} of nested source {change['kind']} {ident} (room {change['room_id']}) "
                     f"via {' -> '.join(change['via'])}; {basis}; original {of} text unchanged")
        lines.append(f"  {event['kind']} {event['id']} by mind ({draft_signer(event.get('author'))}) "
                     f"at {event.get('ts') or 'time not recorded'}; memory_read(node_id='{event['id']}')")
        lines.append(indented(str(event.get("text") if event["kind"] == "correction" else event.get("reason") or "")))
        args = f", revision='{revision}'" if revision else ""
        lines.append(f"  source: memory_read(node_id='{ident}'{args})")
    return lines


def story_change_lines(src: Mapping[str, Any], of: str = "account") -> List[str]:
    """The story's form of ``source_change_lines``: the changes ``counted_changes`` left to it, in the same order, every
    signed text, path, signer, time and revision fact kept, with each id printed once. The two readers and "original
    account text unchanged" are stated once for the source; a chain names the hops it shares with the chain before it
    by their count. ``memory_read`` of the account prints the full form. ``of``: the record whose source it is (a
    telling's held record changes beside the telling the same way)."""
    changes = src.get("nested_changes") or ()
    if not changes:
        return []
    lines = [f"- {len(changes)} later change{'' if len(changes) == 1 else 's'} inside its nested sources, original "
             f"{of} text unchanged; memory_read(node_id='<change id>') reads a change, memory_read(node_id='<nested "
             "source id>', revision='<cited revision>') its nested source as cited (a part member without revision); "
             "a chain's \"(first N as above)\" is the first N hops of the chain above it"]
    above: List[str] = []
    for change in changes:
        via, event = [str(hop) for hop in change["via"]], change["event"]
        shared = next((n for n, (mine, theirs) in enumerate(zip(via, above)) if mine != theirs), min(len(via), len(above)))
        chain = " -> ".join(([f"(first {shared} as above)"] if shared else []) + via[shared:])
        above = via
        kind, basis = _change_facts(change)
        lines.append(f"- {kind} of nested source {change['kind']} {change['source_id']} (room {change['room_id']}) "
                     f"via {chain}; {basis}; {event['id']} by mind ({draft_signer(event.get('author'))}) "
                     f"at {event.get('ts') or 'time not recorded'}")
        lines.append(indented(str(event.get("text") if event["kind"] == "correction" else event.get("reason") or "")))
    return lines


def _source_lines(entry: Mapping[str, Any], of: str = "account") -> List[str]:
    """Only changed or unavailable source facts; unchanged composition lives in the account reader. ``of``: the
    kind of the record that froze them (an account's sources, a telling's held records)."""
    lines = []
    for src in entry.get("sources") or ():
        where = src.get("room_label") or f"room {src.get('room_id')}"
        status = f", a {src['status']} then" if src.get("status") and src.get("status") != "final" else ""
        head = f"- source: {src.get('kind')} {src.get('id')} of {where}, revision {src.get('revision')}{status}"
        if src.get("missing"):
            lines.append(f"{head}; not in this chronicle: its words are not here")
            continue
        then, now = src.get("status"), src.get("status_now")
        if (not src.get("revision_known") or src.get("later_fixes") or then != now
                or src.get("folded_into") or src.get("nested_changes")):
            lines.append(f"{head}; memory_read(node_id='{src['id']}', revision='{src['revision']}')")
        if not src.get("revision_known"):
            lines.append(f"  that revision of {src['id']} is not in this chronicle; its current one is {src.get('current_revision')}")
        for fix in src.get("later_fixes") or ():
            lines.append(f"- later correction of its source {src['id']} (not in this {of}):\n{indented(fix)}")
        if now == "rejected" and then != "rejected":
            lines.append(f"- my later rejection of its source {src['id']} (not in this {of}):\n"
                         + indented(src.get("rejection") or "reason not read"))
        if src.get("folded_into"):
            lines.append(f"- its source {src['id']} has since been folded into part {src['folded_into']} (not in this {of})")
        lines.extend(story_change_lines(src, of))
    return lines


def kept_quotes(store: ChronicleStore, record: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """My human's whole quotes that stay beside a record from what it took out of view, never copied: its
    ``metadata.told.kept`` (``memory_coverage.owner_words``) names each by record and place. An account's are on the
    selection that shows it, for a telling over it too: that choice may be later than the telling's own list."""
    if record.get("kind") == "account":
        chosen = store.interpret([record], sources=False)[0]["selection"] or {}
        record = (store.get(chosen["id"]) if chosen.get("shown") else None) or {}
    told = (record.get("metadata") or {}).get("told") or {}
    refs = [*told.get("kept", ()), *(quote["kept"] for ref in (record.get("over") or {}).get("tellings", ()) if ref.get("kind") == "account"
                                     for quote in kept_quotes(store, store.get(ref["id"]) or {}))]
    found = {chat_chain.address_text(quote["address"]): {**quote, "speaker": "human", "kept": [ident, n]}  # Light's may be an object
             for ident, n in refs for quote in ((store.get(ident) or {}).get("quotes") or ())[n:n + 1]}  # none on a journal gap
    own = {(chat_chain.address_text(quote["address"]), quote["text"]) for quote in record.get("quotes") or ()}
    return [quote for address, quote in found.items() if address not in told.get("named", ()) and (address, quote["text"]) not in own]


def quote_line(quote: Mapping[str, Any]) -> str:
    """A verified quote under a page's, part's or account's words, or kept from a record below: who spoke, where and, for my
    human, what it answered (``memory_sealing.with_answered``), then the words."""
    to = f"; to {display_text(quote['answered'])}" if quote.get("answered") else ""
    return f"- {'kept ' if quote.get('kept') else ''}quote ({quote.get('speaker')}, {quote.get('address')}{to}): {display_text(quote.get('text') or '')}"


def page_quotes(entry, gone=(), *, short=False):
    """Selected (ordinal, quote) pairs. Short forms keep human quotes; None draws the fixed run without quotes."""
    if gone is not None:
        for n, quote in enumerate(entry.get("quotes") or ()):
            if (not short or quote.get("speaker") == "human") and (not gone or f"quote:{entry['id']}:{n}" not in gone):
                yield n, quote


def page_quote_lines(entry, gone=(), *, short=False):
    return [quote_line(quote) for _, quote in page_quotes(entry, gone, short=short)]


def said_at(quote):
    """When the row a quote names was said, by the time its address carries: UTC where that names no offset, as every
    period reads it, and "" where it cannot be read."""
    try:
        moment = parse_deadline_ts(chat_chain._normalized(quote.get("address"))["ts"])
    except ValueError:
        moment = None
    return moment.isoformat() if moment else ""


def quote_holder(ident):
    """The record a quote's own floor id (``story_quote_rows``) stands on."""
    return ident.removeprefix("quote:").rpartition(":")[0]


def story_quote_rows(snapshot):
    """Already-carried human words, individually addressable on the owner's stage of the floor, each at its own ``place``:
    when its row was said (``said_at``, unknown first), its record's sequence, its index there; never the age of the record
    that carries it. A rule that must outlast has its own places (a mark, a selected account, a telling across
    conversations), and only the row's own time guarantees that among them his later word never goes before his earlier one."""
    if "_story_quotes" not in snapshot.__dict__:
        from ouroboros.memory_view_telling import keeps_lead  # that module reads this one's source lines

        rows = {f"quote:{entry['id']}:{n}": {**q, "line": quote_line(q), "carried": True,
                                             "place": [said_at(q), entry.get("floor_order", (0, 0))[1], n]}
                for entry in snapshot.story if entry.get("kind") != "legacy" and not entry.get("told_by")
                for n, q in enumerate(entry.get("quotes") or ()) if q.get("speaker") == "human"
                # What an account or my telling across conversations quotes itself stays; what it only kept yields.
                and (q.get("kept") or not keeps_lead(entry))}
        snapshot.__dict__["_story_quotes"] = dict(sorted(rows.items(), key=lambda item: item[1]["place"]))
    return snapshot.__dict__["_story_quotes"]


def _told_fix_lines(entry: Mapping[str, Any]) -> List[str]:
    """My signed changes of the records the account tells whose version none of its sources cites."""
    fixes = entry.get("told_fixes") or ()
    if not fixes:
        return []
    lines = [f"- {len(fixes)} signed change{'' if len(fixes) == 1 else 's'} of mine to records it tells whose "
             "version none of its sources cites, oldest first:"]
    for fix in fixes:
        verb = "correction by me of" if fix["kind"] == "correction" else "my rejection of the draft"
        lines.append(f"- {verb} {fix['target_kind']} {fix['target']} (room {fix['room_id']}, {_date(fix.get('ts'))}):\n"
                     + indented(str(fix.get("text") or fix.get("reason") or "")))
    return lines


def counted_changes(entry: Mapping[str, Any], *, short: bool = False) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """``(the entry without the changes under it that stand as one count, how many of each kind)``: my acceptances of
    drafts, which change no word, beside every form; beside a first sentence (``short``) each change inside a nested
    source too, for the words it changes are not told there. A change of a source itself always stands whole."""
    sources, counted = [], {"correction": set(), "rejection": set(), "acceptance": set()}
    for src in entry.get("sources") or ():
        kept, direct = [], src.get("status") == "draft" and src.get("status_now") == "accepted"
        for change in src.get("nested_changes") or ():
            kind, _basis = _change_facts(change)
            if short or kind == "acceptance":
                counted[kind].add(change["event"]["id"])
            else:
                kept.append(change)
        counted["acceptance"] |= {src.get("acceptance_id") or src["id"]} if direct else set()
        sources.append({**src, "nested_changes": kept, **({"status_now": "draft"} if direct else {})})
    return {**entry, "sources": sources}, {kind: len(ids) for kind, ids in counted.items() if ids}


def change_lines(entry: Mapping[str, Any], *, short: bool = False) -> List[str]:
    """What changed under an account or a telling since it froze the records it stands on, beside its words, which are
    never rewritten: my changes of what an account tells, then of its sources (a telling's held records), then one count
    of the rest with their reader (``counted_changes``; ``short``: beside its first sentence). [] for any other entry
    and where nothing changed."""
    if entry.get("kind") not in ("account", "telling"):
        return []
    entry, counted = counted_changes(entry, short=short)
    counts = ", ".join(f"{n} later {kind}{'' if n == 1 else 's'}{' of drafts' * (kind == 'acceptance')}"
                       for kind, n in counted.items())
    return [*_told_fix_lines(entry), *_source_lines(entry, entry["kind"]), *([
        f"- {counts} under it, original {entry['kind']} text unchanged; memory_read(node_id='{entry['id']}') names each"]
        if counts else ())]


def account_lines(entry: Mapping[str, Any], gone=()) -> List[str]:
    """My words and quotes, a bounded composition pointer, then my changes of what it tells and of its sources."""
    count = len(entry.get("sources") or ())
    return [indented(entry["text"]), *page_quote_lines(entry, gone),
            f"- written {entry.get('written') or 'date not recorded'} by me ({entry.get('signer')}) from {count} "
            f"source{'' if count == 1 else 's'}; their rows span the period above, not every event in it",
            f"- exact composition, source versions and selections: memory_read(node_id='{entry['id']}'); "
            f"shown by selection {entry['selection']}", *change_lines(entry)]


def told_lines(account_id: str, children: Mapping[str, List[Dict[str, Any]]]) -> List[str]:
    """One count and period over the selected records, nested selections included; exact IDs stay in the reader.

    ``children``: the told records by their teller, indexed once per render (``render_story``)."""
    records, pending = [], [account_id]
    while pending:
        for item in children.get(pending.pop(), ()):
            records.append(item)
            pending.append(item["id"])
    if not records:
        return []
    spans = [item.get("source_period") or {} for item in records]
    span = source_time_span([s[key] for s in spans for key in ("start", "end") if s.get(key)],
                            incomplete=any(not s or s.get("incomplete") for s in spans))
    bases = {basis for item in records for basis in item.get("period_bases") or (item.get("period_basis"),)}
    named = [words for basis, words in (("block", "block periods"), ("stated", "periods their sources state")) if basis in bases]
    basis = f" (includes {' and '.join(named)})" if named else ""
    return [f"- {len(records)} story records told through this account (including nested selections); "
            f"{memory_inventory.period_text(span)}{basis}; exact records and selections in the composition reader"]


def accounts_line(status: Mapping[str, Any]) -> str:
    """The story's line about my accounts, present from the first one on (an install without any says nothing)."""
    shown = status.get("accounts_shown", 0)
    return (f"My accounts: {status.get('accounts', 0)} written, {shown} in the common view"
            f"{'' if shown == status.get('accounts', 0) else ' (the rest one memory_read away)'}.")


def account_entries(store: ChronicleStore, label: Callable[..., str], units: Mapping[str, memory_inventory.LegacyUnit],
                    fixes: Mapping[str, List[Dict[str, Any]]],
                    period_text: Callable[[memory_inventory.Period], str],
                    acceptances: Optional[Mapping[str, str]] = None) -> List[Dict[str, Any]]:
    """Every account shown by its acting selection, as a story entry placed like a part (``first``, sequence).

    ``fixes`` is the story's map of corrections and rejections by target (``memory_view._story_pages``);
    a source's later corrections are read from it by id, so the words shown are the correction's.
    ``period_text`` prints a ``Period`` the way the story prints every record's. An account no shown
    account tells carries ``told_fixes``: the fixes of what it tells (``told_records``) outside ``cited_records``.
    ``acceptances``: each draft's operative accepting decision id (``fix_map`` collects it in the same pass); a
    source that was a draft then and is accepted now carries it as ``acceptance_id``, by which one decision counts
    once (``counted_changes``).
    """
    entries = []
    for record in store.accounts():
        selection = record.get("selection") or {}
        if not selection.get("shown"):
            continue
        period = memory_inventory.record_period(store, record, units)
        sources = source_entries(record.get("sources"), label, fixes, acceptances)
        entries.append({"kind": "account", "id": record["id"], "room_id": str(record["room_id"]), "label": "My account",
                        "period": period_text(period), "source_period": period.span, "period_basis": period.source,
                        "period_bases": list(period.bases or (period.source,)),
                        "first": period.first, "floor_order": [period.last, record["sequence"]],
                        "revision": record["revision"], "text": str(record.get("current_text") or ""), "status": "",
                        **({"own_chars": len(str(record.get("text") or ""))} if record.get("corrections") else {}),
                        **{key: rule for key, rule in (record.get("metadata") or {}).items() if key == "lead_rule"},
                        "signer": draft_signer(record.get("author")), "stamp": "", "fixes": [],
                        "quotes": [*(record.get("quotes") or ()), *kept_quotes(store, record)],
                        "written": _date(record.get("ts")), "sources": sources, "replaces": list(selection.get("replaces") or ()),
                        "selection": selection.get("id"), "selection_sequence": selection["sequence"],
                        "sequence": record["sequence"]})
    told = told_map(entries)
    for entry in (entry for entry in entries if entry["id"] not in told):
        cited, entry["told_fixes"] = cited_records(store, entry["sources"], fixes), []
        for ident in told_records(store, entry["id"], told):
            found = None if ident in cited else store.get(ident)
            entry["told_fixes"] += [{**fix, "target": ident, "target_kind": found["kind"], "room_id": str(found["room_id"])}
                                    for fix in (fixes.get(ident, ()) if found else ())]
        entry["told_fixes"].sort(key=lambda fix: fix["sequence"])
    return entries


def source_entries(sources: Any, label: Callable[..., str], fixes: Mapping[str, List[Dict[str, Any]]],
                   acceptances: Optional[Mapping[str, str]] = None) -> List[Dict[str, Any]]:
    """Frozen source versions as interpreted (``ChronicleStore._source_state``), each with its room's label and the
    words of my changes since: an account's sources, a telling's held records (``account_entries`` names the maps)."""
    out = []
    for src in sources or ():
        later = set(src.get("later_corrections") or ())
        own = fixes.get(str(src.get("id")), ())
        rejection = next((f for f in own if f["kind"] == "rejection"), None)
        acceptance = ((acceptances or {}).get(str(src.get("id")))
                      if src.get("status") == "draft" and src.get("status_now") == "accepted" else None)
        out.append({**src, "room_label": label(src.get("room_id")),
                    "later_fixes": [f["text"] for f in own if f["kind"] == "correction" and f.get("id") in later],
                    "rejection": rejection["reason"] if rejection else "",
                    **({"rejection_id": rejection["id"]} if rejection else {}),  # their readers; none adds no bytes
                    **({"acceptance_id": acceptance} if acceptance else {})})
    return out


def fix_map(store: ChronicleStore, acceptances: Optional[Dict[str, str]] = None) -> Dict[str, List[Dict[str, Any]]]:
    """My corrections and rejections of drafts by target, oldest first: the story's ``fixes``.

    ``acceptances``, when a dict is passed, collects in the same decision pass each target's operative
    accepting decision id (``{target id: decision id}``, the latest wins). It stays out of ``fixes``,
    which renders corrections and rejections only.
    """
    fixes: Dict[str, List[Dict[str, Any]]] = {}
    for record in store.records(kinds=("correction", "decision")):
        if record["kind"] == "correction" or record.get("accepted") is False:
            fixes.setdefault(str(record.get("target_id") or ""), []).append(
                {"kind": "correction" if record["kind"] == "correction" else "rejection", "id": record["id"],
                 "text": record.get("text"), "reason": record.get("reason"), "ts": record.get("ts"),
                 "sequence": record["sequence"]})
        elif acceptances is not None and record.get("accepted") is True:
            acceptances[str(record.get("target_id") or "")] = record["id"]
    return fixes


def selection_facts(store: ChronicleStore, account_id: str) -> Dict[str, Any]:
    """What an account tells as one capture reads it: ``told_records`` over every shown account's acting selection
    (``named``: by its own; ``teller``: who tells the account), what of it no version its sources cite holds
    (``cited_records``, as ``told_fixes``) with my changes of those, and their rooms. These are teller relations
    as they stand when read, never what a write displaced nor what any view shows."""
    accounts = {record["id"]: record for record in store.interpreted(kinds=("account",), sources=False)}
    told = told_map([{"id": ident, "replaces": [str(r) for r in record["selection"].get("replaces") or ()],
                      "selection_sequence": record["selection"]["sequence"]}
                     for ident, record in accounts.items() if (record.get("selection") or {}).get("shown")])
    now, fixes = told_records(store, account_id, told), fix_map(store)
    cited = cited_records(store, accounts[account_id].get("sources"), fixes)
    return {"tells": now, "named": [ident for ident in now if told.get(ident) == account_id], "teller": told.get(account_id),
            "uncited": [ident for ident in now if ident not in cited],
            "uncited_changes": sum(len(fixes.get(ident, ())) for ident in now if ident not in cited),
            "rooms": {ident: str((store.get(ident) or {}).get("room_id")) for ident in now}}


def told_records(store: ChronicleStore, account_id: str, told: Mapping[str, str]) -> List[str]:
    """Every record an account tells in the common view: those its selection names, through a told account those
    it tells in turn, and a told part's folded members; each once."""
    children: Dict[str, List[str]] = {}
    for ident, teller in told.items():
        children.setdefault(teller, []).append(ident)
    out, todo = [], [account_id]
    while todo:
        for ident in children.get(todo.pop(0), ()):
            if ident not in out and ident != account_id:
                out.append(ident)
                todo.append(ident)
                out += [member for member in store.folded_members(ident) if member not in out]
    return out


def cited_records(store: ChronicleStore, sources: Any, fixes: Mapping[str, List[Dict[str, Any]]]) -> set:
    """The records an account's sources cite at a version this chronicle holds, through nested accounts' frozen
    edges and parts' members (``ChronicleStore._nested_source_changes`` walks the same graph). A correction of one
    is inside the version cited or reported beside the account as a later change; a member, whose revision a
    part does not record, has every change reported."""
    cited, todo, expanded = set(), [(str(src.get("id")), src.get("revision"), True) for src in sources or ()], set()
    while todo:
        ident, revision, edge = todo.pop()
        record = store.get(ident)
        if record is None:
            continue
        revisions = [ident, *(fix["id"] for fix in fixes.get(ident, ()) if fix["kind"] == "correction")]
        if not edge or revision in revisions:
            cited.add(ident)
        if ident not in expanded:
            expanded.add(ident)
            covers = record.get("covers") if isinstance(record.get("covers"), dict) else {}
            todo += ([(str(ref.get("id")), ref.get("revision"), True) for ref in record.get("sources") or ()]
                     if record["kind"] == "account" else
                     [(str(member), None, False) for member in covers.get("member_ids") or ()] if record["kind"] == "part" else [])
    return cited


def told_here(story: List[Mapping[str, Any]], rooms: Any) -> List[Dict[str, Any]]:
    """Per room of ``rooms``, the records of that room an account tells or a telling holds (``story`` entries with
    ``told_by``, and any record folded under a part the caller adds the same way): their count, combined span and the
    accounts standing in my story that tell them (through what those tell in turn), with the tellings that do named
    apart (``tellings``, only where there is one); the records stay at readers."""
    by_id, groups = {entry["id"]: entry for entry in story}, {}
    for entry in story:
        if not entry.get("told_by") or str(entry.get("room_id")) not in rooms:
            continue
        chain = [entry["told_by"]]
        while by_id.get(chain[-1], {}).get("told_by") and by_id[chain[-1]]["told_by"] not in chain:
            chain.append(by_id[chain[-1]]["told_by"])
        group = groups.setdefault(str(entry["room_id"]), {"room_id": str(entry["room_id"]), "accounts": [], "tellings": [],
                                                          "spans": []})
        tellers = group["tellings" if by_id.get(chain[-1], {}).get("kind") == "telling" else "accounts"]
        tellers += [] if chain[-1] in tellers else [chain[-1]]
        group["spans"].append(entry.get("source_period") or {})
    return [{"room_id": group["room_id"], "accounts": group["accounts"], "count": len(group["spans"]),
             "span": source_time_span([s[key] for s in group["spans"] for key in ("start", "end") if s.get(key)],
                                      incomplete=any(not s or s.get("incomplete") for s in group["spans"])),
             **({"tellings": group["tellings"]} if group["tellings"] else {})}
            for group in groups.values()]


def told_here_line(item: Mapping[str, Any]) -> str:
    """One ``told_here`` item as its room's line: where the room's records my accounts and tellings tell went, their
    count and span, who tells them and the room's reader."""
    tellers = " and ".join(f"my {word}{'s' if len(ids) > 1 else ''} {', '.join(ids)}" for word, ids in (
        ("account", item["accounts"]), ("telling", item.get("tellings") or ())) if ids)
    return (f"- {item['count']} record{'' if item['count'] == 1 else 's'}, {memory_inventory.period_text(item['span'])}: "
            f"told in my story by {tellers}; memory_read(room_id='{item['room_id']}') lists each with its words and teller")


def told_by(store: ChronicleStore, ids: List[str]) -> Dict[str, Optional[str]]:
    """``record id -> account`` that tells it in the common view: ``told_map``, the story's own precedence, over
    only the acting selections that bear on each record (``ChronicleStore.telling_selections``, indexed)."""
    return {ident: told_map(entries).get(ident) for ident, entries in store.telling_selections(ids).items()}


def told_map(entries: List[Dict[str, Any]]) -> Dict[str, str]:
    """``record id -> account id`` for every record a shown account tells in its place; the latest selection wins."""
    told: Dict[str, str] = {}
    # Re-selecting an older account is a new choice; its place in the story stays chronological.
    for entry in sorted(entries, key=lambda item: item["selection_sequence"]):
        told.pop(entry["id"], None)  # This later shown choice supersedes an older replacement of it.
        for ident in entry.get("replaces") or ():
            told[str(ident)] = entry["id"]
    return told
