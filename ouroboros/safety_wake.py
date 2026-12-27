"""One Safety reading of an own-clock observation. No route or word here authorizes a call."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from copy import deepcopy
from functools import lru_cache, partial

VERSION = 2
STAMP = "wake_opening_sha256"
CAPTURE_MASK_GAP = "observation_mask_unavailable"
CHECK_MASK_GAP = "current_mask_unavailable"


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _wire(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()


def view_digest(shown):
    """Bind a return to the actual masked selection, independent of later owner rows and call framing."""
    return hashlib.sha256(_wire(shown["occasion"]["wake_observation"])).hexdigest()


def decision_basis(row, exact, task_id):
    """Show both readings of the exact call. Keep any confirmed warning even
    when the latest reading had no confirmed mark of its own."""
    from ouroboros.safety_records import lent, owner_marked

    basis = lent(row, task_id, row.get("flagged", ""))
    if row is not exact:
        return basis, None
    latest, alert = row.get("latest", ()), row.get("reread_alert")
    basis = [*basis, *latest]
    if alert and not (latest and owner_marked(latest[-1])):
        basis.append(alert)
    return basis, alert


def claim_return(key, slot, prior, shared):
    """Consume this exact return once. A later check decides on its own evidence."""
    from ouroboros.safety_records import _PRIOR_LOCK, _PRIOR_VERDICTS, _drop

    with _PRIOR_LOCK:
        rows = _PRIOR_VERDICTS.get(key, {})
        if not prior or rows.get(slot) is not prior:
            return False
        if prior.get("wake_view") and "DANGEROUS" in shared.found.values() and prior.get("flagged") != "DANGEROUS":
            return False
        _drop(key, rows, slot)
        return True


def objection_gap(wake, shared, kept, local, status, generation, exact):
    """Check both keys again. A spent mark requires a reading, only a warning has evidence to preserve."""
    from ouroboros.consciousness_authority import WAKE_CAUSE_OWN_CLOCK
    from ouroboros.safety_records import _FLAG_NAME, _FLAG_RANK

    current = shared.again()
    view = (wake or {}).get("view_sha256", "")
    # A words key spans calls, a call digest spans extension generations.
    if view and (shared.words_of or generation):
        view = hashlib.sha256(_wire([view, shared.digest, generation])).hexdigest()
    names = {name for state in shared.seen.values() for name in state}
    both = names.union(*current.seen.values())
    flags = [(r["latest"][-1]["status"] if r.get("decision_only") else r["flagged"], r.get("wake_view", ""))
             for r in kept if r.get("flagged")]
    views = [v for level, v in flags if level in _FLAG_RANK]
    # A helper inherits the cause, not the opening. An unread key may hide the root's wake flag.
    meta = getattr(shared.ctx, "task_metadata", None) or {}
    unverified = current.path != shared.path or bool({"unread", "gap"} & both) or (local and not current.path)
    inherited = meta.get("consciousness_cause") in ("own", WAKE_CAUSE_OWN_CLOCK)
    if not (wake or inherited or any(v for _, v in flags) or any(".w" in name for name in both)):
        return {}, False, shared, view
    # A transient failure by itself is no objection. Both keys must now be provably empty.
    if (shared.judged and current.path and current.path == shared.path and not current.judged
            and not (local or views or any(map(_FLAG_NAME.fullmatch, names)))):
        return {}, False, current, view
    stored_views = {name.partition(".w")[2] for name in names if _FLAG_NAME.fullmatch(name)}
    views.extend(stored_views)
    unknown = any(v in ("", "unknown") for v in views)
    unchanged = False
    if unverified:
        reason = "This work's flag record could not be verified."
    elif current.seen != shared.seen:
        reason = "This work's flags changed during the check."
    else:
        own = not wake and not any(views) and exact and not exact.get("wake_view")
        if not views or (own and not shared.change(exact)):
            return {}, False, shared, view  # a helper can identify its own unchanged ordinary return
        if unknown:
            reason = "The earlier reading's view is unknown."
        elif not wake:
            reason = "This check lacked the wake evidence from the flagged reading."
        elif any(v != view for v in views):
            reason = "The checked call or wake evidence differs from the flagged reading."
        elif status == "SUSPICIOUS" and "DANGEROUS" in shared.found.values():
            reason = "The earlier DANGEROUS flag still needs a decision."
        else:
            return {}, False, shared, view
        unchanged = bool(current.path and (current.found or status == "DANGEROUS"))
    levels = {level for level, _ in flags if level in _FLAG_RANK}
    levels.update(name.partition(".")[0] for name in both if _FLAG_NAME.fullmatch(name))
    earlier = max(levels, key=_FLAG_RANK.get, default="")
    level = status if _FLAG_RANK.get(status, 0) > _FLAG_RANK.get(earlier, 0) else earlier or "UNKNOWN"
    # Only a local flag without a shared witness needs the unknown stamp carried forward.
    if local and unknown and not stored_views.intersection(("", "unknown")):
        view = "unknown"
    gap = {"standing_objection": reason, "level": level, "execution_allowed": False, "earlier_level": earlier}
    return gap, unchanged, shared if shared.path else current, view or "unknown"


def _standing(level):
    return [{"stage": "work record", "status": level, "reason": "Only the earlier warning's level is available."}]


def keep_warning(row, previous, verdicts, call, blocked, decision, waited, current):
    """Keep the highest objection separate from the new reading. Only this task's
    exact, current return can be annotated. Otherwise the new call gets its own
    decision on the shared level, with no new gate or claim to earlier evidence."""
    from ouroboros.safety_records import owner_marked

    if waited:
        row["waited"] = sorted(waited)
    if blocked:
        row["record_gap"] = True
        row["reread_in"] = call
        row.pop("flag_snapshot", None)
    elif decision:
        if current and previous["flagged"] == row["flagged"]:
            row.update(previous, owner_words=row["owner_words"], superseded_cards=row.get("superseded_cards", []),
                       flag_snapshot=row["flag_snapshot"], reread_in=call)
        else:
            row["decision_only"] = True
            row["effective"] = _standing(row["flagged"])
        row["latest"] = list(verdicts)
    for when, reading in (("reread", verdicts), ("earlier", previous.get("effective"))):
        flag = reading[-1] if reading else {}
        if flag != row["effective"][-1] and owner_marked(flag):
            row["reread_alert"] = {**flag, "stage": f"{when} ({flag['stage']})"}
            return
    if previous.get("reread_alert"):
        row["reread_alert"] = previous["reread_alert"]


def objection_return(assessment, gap, held, task_id, exits):
    """Show the standing objection, what this check found and the available decision."""
    from ouroboros.safety_records import lent, reasons

    wake, sources = getattr(assessment, "wake", None), getattr(assessment, "sources", None) or {}
    counts = f" ({wake['cut']} excerpts, {wake['counted']} counted, {wake['gaps']} gaps)" if wake else ""
    level = gap["level"]
    earlier = lent(held, task_id, level) if held else ()
    if gap.get("earlier_level") and (not earlier or earlier[-1]["status"] != gap["earlier_level"]):
        earlier = _standing(gap["earlier_level"])
        held = None
    standing = (f"The standing objection is {level}." if level != "UNKNOWN"
                else "A standing objection cannot be ruled out.")
    lines = [f"⚠️ SAFETY_RETURNED: not run. {standing} {gap['standing_objection']}"]
    if earlier:
        lines.extend(("Earlier reading", reasons(earlier, quoted=True)))
        if held and held.get("task_id") == task_id and held.get("read"):
            lines.append(f"It read the flagged call {held['read']}")
    lines.extend((f"New reading{counts}", reasons(assessment.verdicts, quoted=True)))
    if read := sources.get("read"):
        lines.append(f"It read this call {read}")
    lines.append(exits or "Resolve the objection or revise the plan and submit the changed action for a fresh check. "
                 "Only a check with the original wake evidence can lower a wake flag. "
                 "Any existing release stays with the task that received it.")
    if copy := sources.get("copy"):
        lines.append("\n" + copy)
    return "\n".join(lines), (*earlier, *assessment.verdicts)


class _FieldMask:
    """One inventory, with positions of real changes kept only in the local capture."""

    def __init__(self, redact, values):
        @lru_cache(4096)
        def project(text, prior):
            edits = [] if prior is None else None
            clean = redact(text, configured_secrets=values, record=edits, prior=prior)
            return clean, edits

        self.project = project

    def __call__(self, text, *, prior=(), path=(), record=None):
        clean, edits = self.project(text, None if record is not None else prior)
        if edits:
            record.append((path, edits))
        return clean


def masks(redact, secrets):
    """Display names also cover folded whitespace, literal answers do not."""
    exact = _FieldMask(redact, secrets)
    folded = tuple(v for s in secrets if (v := " ".join(s.split())) and v != s)
    return exact, _FieldMask(redact, (*secrets, *folded)) if folded else exact


def masked_number(value, field, mask, *, address=False, hidden_ids=()):
    """Outside identity fields only an exact echo of a hidden ID warrants masking a number."""
    if type(value) in (int, float) and (
            address or field in ("room", "id", "ids", "channel", "conversation", "thread")
            or str(field).endswith(("_id", "_ids")) or (hidden_ids and str(value) in hidden_ids)):
        text = str(value)
        if (shown := mask(text)) != text:
            return shown
    return value


def masked(value, mask, *, capture=False):
    """Bind changes to a field, never its displayed spelling: two fields can look identical."""
    if not isinstance(mask, _FieldMask):
        return _walk(value, lambda path, text: mask(text))
    prior = {tuple(path): tuple(tuple(map(tuple, step)) for step in edits)
             for path, edits in value.pop("_mask_edits", ())}
    recorded = [] if capture else None

    def project(path, text):
        return mask(text, prior=prior.get(path, ()), path=path, record=recorded)

    clean = _walk(value, project)
    if recorded:
        clean["_mask_edits"] = recorded
    return clean


def _walk(value, mask, field="", path=()):
    """Only host keys occur in this projection. Mask complete scalar fields before selecting any excerpts."""
    if isinstance(value, dict):
        clean = {k: _walk(v, mask, k, (*path, k)) for k, v in value.items()}
        # Offsets refer to the unmodified UTF-16 message, including when the producer put
        # the text beside its facts. A shorter mask must not move a URL onto different words.
        if "route" in value and "facts" in value:
            before, after = value["facts"], clean["facts"]
            _check_links(before, after, event=(value["text"], clean["text"]))
            _check_links(before.get("reply", {}), after.get("reply", {}))
        if "quote" in value:
            # A partial credential does not match the credential. Verify offsets on the *unmasked*
            # parent, then withhold the fragment whenever that parent had to change, on either pass.
            parent = value.get("reply", {})
            words = parent.get("text", parent.get("caption"))
            quote = value["quote"]
            text, at = quote.get("text"), quote.get("position")
            if not (not value.get("reply_gap") and isinstance(words, str) and isinstance(text, str) and text
                    and parent == clean.get("reply") and text in words
                    and (at is None or (type(at) is int and at >= 0 and words.encode("utf-16-le")[
                        2 * at:].startswith(text.encode("utf-16-le"))))):
                clean["quote"] = {"gap": "quote not verified in this view"}
        return clean
    if isinstance(value, (list, tuple)):
        return [_walk(item, mask, field, (*path, i)) for i, item in enumerate(value)]
    return mask(path, value) if isinstance(value, str) and value else masked_number(value, field, partial(mask, path))


def _check_links(before, after, *, event=None):
    """Keep spans only on their complete, unchanged source, at capture and again at check."""
    if not after.get("links"):
        return
    prefix = "reply." if event is None else "facts."
    sources = {prefix + k: (before.get(k), after.get(k)) for k in ("text", "caption")}
    if event is not None:
        sources["event.text"] = event
    wires = {k: old.encode("utf-16-le") for k, (old, new) in sources.items() if isinstance(old, str) and old == new}
    for link in after["links"]:
        wire = wires.get(link.get("source"), b"")
        at, length = link.get("offset"), link.get("length")
        if type(at) is type(length) is int and at >= 0 and length > 0 and 2 * (at + length) <= len(wire):
            try:
                wire[2 * at:2 * (at + length)].decode("utf-16-le")
                continue
            except UnicodeDecodeError:
                pass
        link.pop("offset", None)
        link.pop("length", None)
        link["gap"] = "link span not verified in this view"


def _identifiers(row):
    if "route" not in row:
        return {"place": row.get("origin", {}).get("place_id", "")}
    provider, account, room, thread = row["route"]
    actor = row["author"]
    return {"place": row["place"], "provider": provider, "account": account, "room": room, "thread": thread,
            "folded": room.casefold(), "sent_room": room.strip(), "message": row["id"], "reply": row["reply_id"],
            "actor": str(actor.get("platform_actor_id") or actor.get("id") or "").strip()}


def mask_events(rows, exact, folded, captured_at, *, capture):
    """Use the same field rules on both passes. Only opaque keys can identify a changed name."""
    for item in rows:
        kind, row = item
        keys = row.pop("_masked_ids", {})
        mask = exact if kind in {"card_answer", "card_state"} else folded
        clean = masked(row, mask, capture=capture)
        before = _identifiers(row)
        for field, value in _identifiers(clean).items():
            if before[field] != value and field not in keys:
                keys[field] = _digest(captured_at + before[field])
        if keys:
            clean["_masked_ids"] = keys
        item[1] = clean


def _guidance_fields(views, source_sha):
    """Guidance that can occur again on a live place. Only changed fields are kept."""
    fields = {}
    for view in views or ():
        circle = view.get("circle") or {}
        for value in (view.get("label"), circle.get("name"), circle.get("text"),
                      *(note.get("text") for note in view.get("notes") or ())):
            if value:
                fields[_digest(source_sha + value)] = value
    return fields


def bind(task, facts, observation, mask, previous, place_views):
    """Bind only a complete independent capture. A failure never changes the mind's source or boundary."""
    facts["safety_version"] = VERSION
    source = facts.get("source")
    if not source:
        facts["safety_source_error"] = "observation_not_retained"
        return
    if mask is None or observation.safety_rows is None:
        facts["safety_source_error"] = CAPTURE_MASK_GAP if mask is None else "observation_mask_failed"
        return
    from types import SimpleNamespace
    from ouroboros.chat_chain import retain_memory_source

    forms = {"full": _digest(task["text"]), **{k: _digest(facts[k]) for k in ("projection_text", "pointer_text") if k in facts}}
    own = str(task["id"])
    facts["opening_forms"] = forms
    try:
        guidance = _guidance_fields(place_views, source["sha256"])
        header = masked({"previous_wake": previous, "trigger": observation.trigger,
                         "coverage": observation._coverage(), "masked_guidance": guidance}, mask, capture=True)
        header["masked_guidance"] = {k: v for k, v in header["masked_guidance"].items() if v != guidance[k]}
        payload = {"version": VERSION, "task_id": own, "source_sha256": source["sha256"], "forms": forms,
                   **header, "gaps": len(observation.gaps), "counts": observation.counts(),
                   "captured_at": observation.captured_at, "rows": observation.safety_rows}
        facts["safety_source"] = retain_memory_source(
            SimpleNamespace(drive_root=source["canonical_root"], task_id=own), "wake_check_evidence",
            _wire(payload), extension="json")
    except Exception:
        facts["safety_source_error"] = "observation_capture_failed"


def own_wake(ctx):
    from ouroboros.consciousness_authority import is_own_clock_wake, work_kind

    meta = getattr(ctx, "task_metadata", None) or {}
    own = getattr(ctx, "task_id", "")
    return (is_own_clock_wake(meta) and work_kind(meta) == "consciousness" and meta.get("consciousness_cause") == "own"
            and own and (meta.get("root_task_id") or own) == own and (getattr(ctx, "root_task_id", "") or own) == own
            and not getattr(ctx, "_admission_author", None)
            and not any(meta.get(k) for k in (
                "parent_task_id", "delegation_role", "origin_wake_task_id", "owner_ingress", "origin_message_ref",
                "schedule_writer_kind", "schedule_id", "presence", "focus", "peer_letter", "late_answer",
                "card_press", "continuation", "original_task_id", "owner_corpus", "own_declared")))


def opening_stamp(ctx, message):
    """Only the admitting host can stamp the first input, including Nano's plan-bound exact-input pointer."""
    if not own_wake(ctx):
        return None
    wake = ctx.task_metadata.get("wake_observation") or {}
    forms = wake.get("opening_forms") if isinstance(wake, dict) else None
    content = message.get("content")
    if not isinstance(forms, dict) or not forms.get("full") or not isinstance(content, str):
        return None
    digest = _digest(content)
    form = next((k for k, v in forms.items() if v == digest), "")
    if not form:
        from ouroboros.context_input_selection import nano_wake_start_pointer, whole_wake_input

        plan = getattr(ctx, "context_fit_plan", None)
        try:
            pointer = nano_wake_start_pointer(message, plan, wake)
            if pointer is None or _digest(whole_wake_input(message, plan, wake, exact_start=pointer)["content"]) != forms["full"]:
                return None
        except (TypeError, AttributeError, ValueError, KeyError):
            return None
        form = "nano_pointer"
    ref = wake.get("safety_source")
    if isinstance(ref, dict):
        return {STAMP: digest, "wake_form": form, "wake_evidence_sha256": ref.get("sha256")}


class WakeGap(ValueError):
    """A fixed cause for a held reading. Never log a path or a source value."""

    def hold(self):
        cause = str(self)
        if cause == CAPTURE_MASK_GAP:
            reason = "the configured secret mask was unavailable when this wake was captured"
            again = "Restore readable settings and wait for a new wake."
        elif cause == CHECK_MASK_GAP:
            reason = "the configured secret mask is unavailable for this check"
            again = "Restore readable settings and retry the identical call in a later step."
        elif cause == "legacy_observation_unverified":
            reason = "the host cannot verify the secret mask used by the old wake format"
            again = "Wait for a fresh wake."
        elif cause == "place_rules_unavailable":
            reason = "the host could not read the current place and circle rules or confirmed accounts"
            again = "Restore readable place records in Circles and retry the identical call in a later step."
        else:
            reason = "the host could not verify this wake's evidence"
            again = "Check the retained source and masking, or wait for a new wake."
        return dict(reason=f"{reason} ({cause})", again=again, facts={"wake_observation": {"cause": cause}})


def check_mask(ctx, reader):
    """One current inventory for the entire reading. A later repair cannot recreate a missed capture."""
    try:
        return reader(strict=True)
    except Exception as exc:
        if not own_wake(ctx):
            raise
        wake = ctx.task_metadata.get("wake_observation")
        missed = isinstance(wake, dict) and wake.get("safety_source_error") == CAPTURE_MASK_GAP
        raise WakeGap(CAPTURE_MASK_GAP if missed else CHECK_MASK_GAP) from exc


def read(ctx, sources, redact, secrets):
    """Return the verified capture and all *other* sources. No dependency on the current transcript or mode."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.tool_access import canonical_data_root

    wake = ctx.task_metadata.get("wake_observation") or {}
    if not wake or not isinstance(wake, dict):
        raise WakeGap("missing_wake_binding")
    if wake.get("safety_source_error"):
        reason = wake["safety_source_error"]
        raise WakeGap(reason if reason in {CAPTURE_MASK_GAP, "observation_not_retained", "observation_mask_failed"}
                      else "observation_capture_failed")
    openings = [row for row in sources if row.get("source") == "initial_text"]
    if len(openings) != 1 or any(openings[0].get(key) for key in ("carried", "event", "reply_to", "attachments", "words")):
        raise WakeGap("opening_not_unique")
    row = openings[0]
    root, own = canonical_data_root(ctx).resolve(), str(ctx.task_id)

    def fetch(ref):
        if ref["task_id"] != own or ref["canonical_root"] != str(root):
            raise WakeGap("foreign_wake_source")
        return read_actor_source_bytes(root, own, ref)  # checks the ref's size and sha256 wherever its bytes are kept

    try:
        opening = row["content"]
        source, safe = wake["source"], wake["safety_source"]
        fetch(source)
        data = json.loads(fetch(safe))
        if "version" not in data and "safety_version" not in wake:
            # The old mask stamp depended on a random key in the capturing process.
            raise WakeGap("legacy_observation_unverified")
        forms = data["forms"]
        if (data["version"] != VERSION or wake["safety_version"] != VERSION or own != data["task_id"]
                or source["sha256"] != data["source_sha256"] or safe["sha256"] != row.get("wake_evidence_sha256")
                or forms != wake["opening_forms"] or any(forms.get(k) != (_digest(wake[k]) if k in wake else None)
                                                         for k in ("projection_text", "pointer_text"))):
            raise WakeGap("wake_material_mismatch")
        if not isinstance(opening, str) or row.get(STAMP) != _digest(opening) or (
                row.get("wake_form") != "nano_pointer" and forms.get(row.get("wake_form")) != row[STAMP]):
            raise WakeGap("opening_not_verified")
        if len(data["rows"]) != sum(data["counts"].values()):
            raise WakeGap("wake_event_count_mismatch")
    except WakeGap:
        raise
    except (OSError, TypeError, ValueError, AttributeError, LookupError, RuntimeError) as exc:
        raise WakeGap("wake_source_unavailable") from exc
    try:
        exact, mask = masks(redact, secrets)
        current = masked({k: v for k, v in data.items() if k not in {"forms", "task_id", "rows", "source_sha256"}}, mask)
        # Only the final renderer masks the inputs to the local identifier and guidance comparisons.
        current["source_sha256"], current["captured_at"] = data["source_sha256"], data["captured_at"]
        mask_events(data["rows"], exact, mask, data["captured_at"], capture=False)
        current["rows"] = data["rows"]
    except Exception as exc:
        raise WakeGap("current_mask_failed") from exc
    current["opening_form"] = row["wake_form"]
    return current, [r for r in sources if r is not row]


def place_snapshot(ctx):
    from ouroboros import places
    from ouroboros.tool_access import canonical_data_root

    root = canonical_data_root(ctx)
    try:
        records = places.place_records(root)
        accounts = places.place_owner_accounts(root, records=records)
    except places.PlaceError as exc:
        raise WakeGap("place_rules_unavailable") from exc
    ctx._safety_place_account_snapshots[str(root)] = accounts
    return {"records": records, "accounts": accounts}


def _selectors(place, args, witnesses):
    """Match each number only on routes witnessed for its effect, never on a neighbouring address."""
    from ouroboros.places import MATCH_EXACT_CASEFOLD
    from ouroboros.tool_effects import _address_values

    effect = witnesses.get("effect")
    if not effect or not effect.declared or not place.get("declared"):
        return {}, "no declared route", []
    targets, touches = place.get("targets", {}), place.get("touches", ())
    # A read declares an address, not which messages it supplies. Keep possible
    # forward sources beside the declared selector, even when the two coincide.
    ids = set(_address_values(args, effect.message)[0]) if effect.message else set()
    possible_sources = ()
    if effect.effect == "message":
        ids.update(_address_values(args, "reply_to_message_id")[0])
        possible_sources = _address_values(args, "message_ids")[0]
    selected, sources = {}, []
    uncertain = not place.get("attributable")
    if effect.conversation and targets.keys() - {"account_id", effect.conversation, effect.thread}:
        uncertain = True  # additional audience fields are not addressed by the primary conversation

    def add(room, thread, choices, messages, *, match="scope", source=None):
        nonlocal uncertain
        fold = match == MATCH_EXACT_CASEFOLD
        routes = {}
        for provider, sender, place_id in sorted(choices):
            route = (provider, sender, room.casefold() if fold else room, fold)
            routes.setdefault(route, []).append(place_id)
            if not provider or sender in ("", "*") or not room:
                uncertain = True
                continue
            numbers = selected.setdefault(route, set())
            numbers.update(messages)
            if provider == "slack" and thread:  # a Slack thread names a parent, a Telegram topic does not
                numbers.add(thread)
        if not routes:
            uncertain = True
        if source is not None and possible_sources:
            for route in routes or (None,):
                sources.append((source, route, routes[route] if len(routes) > 1 else ()))

    # Each lookup already paired its targets, and a touch keeps its own position even
    # when the primary operation and several groups reached the same place.
    for lookup, choices in witnesses.items():
        if not isinstance(lookup, tuple):
            continue
        rooms, threads, _, match, index = lookup
        if index is None:
            for room in rooms:
                for thread in threads or ("",):
                    add(room, thread, choices, ids)
            continue
        touch = touches[index]
        read = touch["effect"] == "read"
        numbers = possible_sources if read else ids if touch["effect"] == effect.effect else ()
        add(touch["conversation"], touch.get("thread"), choices, numbers, match=match, source=index if read else None)
    if effect.source == "builtin":  # the retained reply or letter names its own route, without a target lookup
        for row in place.get("places", ()):
            for route in row.get("routes", ()):
                if route["conversation_id"]:
                    add(route["conversation_id"], route["thread_id"],
                        [(route["provider"], route["account_id"], row["place_id"])], ids)
    status = "uncertain route" if uncertain or not selected else "resolved route"
    if sources:
        status += ", message_ids checked as possible sources only at read addresses"
        if effect.message == "message_ids":
            status += " and as declared targets at message addresses"
    return selected, status, sources


def _matching_names(data, witnesses, lanes, place):
    """Only values already in this check's snapshot and declared routes can match an opaque key."""
    hidden = {v for _, row in data["rows"] for v in row.get("_masked_ids", {}).values()}
    names = {}
    if not hidden:
        return names, hidden

    def remember(*values):
        for value in values:
            if isinstance(value, str) and value and (key := _digest(data["captured_at"] + value)) in hidden:
                names[key] = value

    accounts = witnesses["accounts"]
    for pid in witnesses["records"].places:
        remember(pid)
        for owner in accounts.get(pid, ()):
            remember(owner.platform_actor_id, owner.account_id)
    for pair in getattr(accounts, "sent", ()):
        remember(*pair)
    for (provider, account, room, _), messages in lanes.items():
        remember(provider, account, room, *messages)
    for row in place.get("places", ()):
        remember(row.get("account_id"), row.get("conversation_id"), row.get("thread_id"))
    for values in place.get("targets", {}).values():
        if isinstance(values, list):
            remember(*values)
    for lookup in witnesses:
        if isinstance(lookup, tuple):
            for values in lookup[:3]:
                remember(*values)
    return names, hidden - names.keys()


def _argument_ids(value):
    """Only whole spellings already in the proposed call can match a captured identifier."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _argument_ids(key)
            yield from _argument_ids(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _argument_ids(item)
    elif type(value) in (str, int):
        yield str(value).strip()


def prepare_call(data, place, args, witnesses, secrets):
    """Resolve once on the captured rows and this check's bindings, before fitting either view."""
    from ouroboros.places import owner_author

    lanes, status, forwarding = _selectors(place, args, witnesses)
    accounts, rows = witnesses["accounts"], data["rows"]
    names, unresolved = _matching_names(data, witnesses, lanes, place)
    # Even an unbound call can echo an old mask. These matches contribute only to
    # redaction, never to the names used for routing or owner confirmation below.
    hidden = set(names.values())
    if unresolved:
        for value in _argument_ids(args):
            try:
                if value and _digest(data["captured_at"] + value) in unresolved:
                    hidden.add(value)
            except UnicodeEncodeError:
                continue  # A lone surrogate cannot match an identifier from the UTF-8 capture.
        hidden.update(value for record in witnesses["records"].places.values()
                      for value in (record.account_id, record.conversation_id, record.thread_id)
                      if value and _digest(data["captured_at"] + value) in unresolved)
    sources, required, embedded, observed, replies = set(), set(), set(), set(), set()
    protected, other_originals = set(), set()
    for i, (_, row) in enumerate(rows):
        fields = _identifiers(row)
        for field, key in row.get("_masked_ids", {}).items():
            fields[field] = names.get(key, "")
        if fields["place"]:
            sources.add(fields["place"])
        if "route" not in row:
            continue
        facts = row["facts"]
        data["gaps"] += sum(k in facts for k in ("revision_gap", "reply_gap", "authorship_gap"))
        data["gaps"] += int(bool(facts.get("quote", {}).get("gap")))
        data["gaps"] += sum("gap" in link for item in (facts, facts.get("reply", {})) for link in item.get("links", ()))
        # Older captures have no stamp. A confirmed place row always carried its
        # place id, even if we now have only that id's mask.
        if row["owner"] and row.get("place_row", row["place"] or "place" in row.get("_masked_ids", {})):
            row["owner"] = owner_author(accounts, fields["place"], {"id": fields["actor"]}, fields["account"],
                                        fields["sent_room"], {"message_id": fields["message"]})
            if not row["owner"] and not facts.get("revision") and "versions" in row:
                other_originals.add(row["versions"])
        for fold in (False, True):
            lane = (fields["provider"], fields["account"], fields["folded" if fold else "room"], fold)
            numbers = lanes.get(lane, ())
            if fields["message"] in numbers and "reaction" not in facts:
                required.add(i)
                observed.add((lane, fields["message"]))
                if "versions" in row:
                    protected.add(row["versions"])
            if fields["reply"] in numbers and "reply" in facts and "reply_gap" not in facts:
                embedded.add(i)
                replies.add((lane, fields["reply"]))
    for i, (_, row) in enumerate(rows):
        if row.get("versions") in protected:
            required.add(i)
        if row.get("versions") in other_originals and row["facts"].get("revision"):
            row["owner"] = False
    # Counting an arrival or a report cannot take its place's restrictions out of the reading.
    candidates = {p for key, items in witnesses.items() if isinstance(key, tuple) for _, _, p in items}
    candidates.update(p["place_id"] for p in place.get("places", ()) if p.get("place_id"))
    if place.get("place_id"):
        candidates.add(place["place_id"])
    tables, texts = _guidance(witnesses["records"], sources, candidates)
    if omitted := len(witnesses["records"].places.keys() - sources - candidates):
        data["omitted_places"] = omitted
    data.update(schema=_SCHEMA, places=tables, place_map=texts, addressed_events=sorted(required),
                address=status + (", observed selector match" if required else ", no proved message match in this observation"))
    matches = _source_matches(forwarding, tables, args.get("message_ids"), observed, replies) if forwarding else []
    if matches:
        data["source_selectors"] = matches
        data["schema"] += (" Source selectors index subject.place.touches, candidate places when ambiguous,"
                           " and the original message_ids positions at each read address.")
    if any(row["missing"] for row in matches) or any(
            (lane, number) not in observed and (lane, number) not in replies
            for lane, numbers in lanes.items() for number in numbers):
        data["address"] += ", some selectors missing in this observation"
    # Give the renderer every value at once. Only the original call carries its tool's exact field rules.
    witnesses.update(addressed=required, parents=embedded)
    return (*secrets, *hidden), hidden


def _source_matches(sources, places, values, observed, replies):
    """Report positions in the original call, including duplicates. Never echo an argument into metadata."""
    raw = values if isinstance(values, (list, tuple)) else [values]
    requested = [(i, number) for i, value in enumerate(raw) if (number := str(value).strip())]
    indexes = {place["place_id"]: i for i, place in enumerate(places)}
    result = []
    for source, route, candidates in sources:
        row = {"touch": source, "observed": [], "missing": []}
        if candidates:
            row["places"] = sorted(indexes[p] for p in candidates)
        for i, number in requested:
            if (route, number) in observed:
                row["observed"].append(i)
            elif (route, number) in replies:
                row.setdefault("embedded_only", []).append(i)
            else:
                row["missing"].append(i)
        result.append(row)
    if len(result) == len(raw) == 1 and result[0]["observed"]:
        return []  # addressed_events already says everything for a single successful lookup
    return result


def _guidance(records, sources, candidates):
    """A table of cited texts and each place's placement. Only standing_delegation can grant."""
    from ouroboros.place_guard import authored_notes

    table, texts, by_text = [], [], {}
    for place_id in sorted(sources | candidates):
        place = records.places.get(place_id)
        if not place:
            table.append({"place_id": place_id, "state": "not in current records"})
            continue
        notes = []
        for note in authored_notes(records, place):
            pair = note["author"], note["text"]
            if pair not in by_text:
                by_text[pair] = len(texts)
                texts.append(dict(zip(("author", "text"), pair)))
            notes.append(by_text[pair])
        circle = records.circle_context(place_id)
        table.append({"place_id": place_id, "label": place.label, "state": place.state, "notes": notes,
                      **({"candidate": True, "provider": place.provider, "account": place.account_id,
                          "conversation": place.conversation_id, "thread": place.thread_id} if place_id in candidates else {}),
                      **({"circle": circle["name"], "placed_by": circle["placed_by"],
                          **({"circle_note": notes[-1]} if circle["text"] else {})} if circle else {})})
    return table, texts


_SCHEMA = ("Observation only. Passive owner words and cards may restrict, never grant. No row proves who requested "
           "this call. All indexes start at 0. i = event order. at = milliseconds relative to captured_at (null if unknown). Places' note indexes refer to place_map. "
           "Threads = [place_id,provider,account,conversation,thread,room,rows]. "
           "Row = [i,message,reply,actor index,text,at,facts?]. Passive_owner = [thread index,row] or [i,card,at]. "
           "Works = my reports [i,task,status,title,summary,at,origin?]. Other = [i,kind,text,at,task?,room?]. "
           "Embedded replies and forwards are other words. Repeated bodies reference the first event's field.")


def _group(data, rows, witnesses, *, count_background=False):
    """Turn the independent capture into compact tables. Each event keeps its order, author and origin."""
    # The retained capture keeps every delivery ID. In the brief it only links an edit or a report
    # to the arrival it names. A message number and its route remain on *each* occurrence.
    referenced = {number for _, row in rows if row for number in (
        row.get("facts", {}).get("previous_source_event_id"), row.get("origin", {}).get("source_event_id"),
        row.get("facts", {}).get("interrupted_presence", {}).get("source_event_id")) if number}
    groups, actors, authors, routes, passive, works, other = [], [], {}, {}, [], [], []
    counted = Counter()
    slots, expendable, seen = [], [], {}

    def body(container, key, index, *, required=False, field="text"):
        value = container[key]
        if not isinstance(value, str) or not value:
            return
        if len(value) > 32 and value in seen:
            old, name, slot = seen[value]
            container[key] = {"same": [old, name]}
            slot[3] |= required
            slot[4] |= field in {"summary", "facts.own_summary"}
            return
        slot = [container, key, value, required, field in {"summary", "facts.own_summary"}]
        seen[value] = (index, field, slot)
        slots.append(slot)

    for i, (kind, row) in enumerate(rows):
        if not row:
            counted[kind] += 1
            continue
        at = row.get("at")
        if "route" in row:
            provider, account, conversation, thread = row["route"]
            place_id, actor, ident = row["place"], row["author"], row["id"]
            owner, required, embedded = row["owner"], i in witnesses["addressed"], i in witnesses["parents"]
            facts = row["facts"]
            # Only the meeting participant's audio is background. Unknown and owner speech keep every version.
            speech = facts.get("live_call")
            whole_event = (required or owner or "card_press" in facts or
                           speech is not None and speech.get("source") != "call_participant")
            if count_background and not (whole_event or embedded):
                counted[kind] += 1
                continue
            route = (place_id, provider, account, conversation, thread, row.get("room"))
            hidden = row.get("_masked_ids", {})
            route_key = (*route, *(hidden.get(k) for k in ("place", "provider", "account", "room", "thread")))
            if route_key not in routes:
                routes[route_key] = len(groups)
                groups.append([*route, []])
            group = routes[route_key]
            actor_key = (tuple(sorted(actor.items())), hidden.get("actor"))
            if actor_key not in authors:
                authors[actor_key] = len(actors)
                actors.append(actor)
            facts = deepcopy(row["facts"]) if row["facts"] else {}
            if facts.get("source_event_id") not in referenced:
                facts.pop("source_event_id", None)
            if kind == "agent_note":
                facts["program"] = True
            if kind == "owner_message" and not owner:
                facts["owner_unconfirmed"] = True
            entry = [i, ident, row["reply_id"], authors[actor_key], row["text"], at]
            if facts:
                entry.append(facts)
            if owner:
                passive.append([group, entry])
            else:
                groups[group][-1].append(entry)
            if kind == "correspondent_reaction" and not (whole_event or embedded):
                expendable.append((groups[group][-1], entry, kind))
            else:
                body(entry, 4, i, required=whole_event)
                for name, fields in (("facts", facts), ("reply", facts.get("reply", {}))):
                    whole = whole_event or (name == "reply" and embedded)
                    for key in ("text", "caption", "title", "own_summary"):
                        if key in fields:
                            body(fields, key, i, required=whole, field=name + "." + key)
                    for j, item in enumerate(fields.get("non_text", ())):
                        body(item, 1, i, required=whole, field=f"{name}.non_text[{j}][1]")
        elif row.get("owner"):
            card = ({"text": row["text"], "attachments": row["attachments"], "file_only": row["file_only"], "files_opened": False}
                    if row.get("attachments") else row["text"])
            passive.append([i, card, at])
        elif count_background and kind != "card_state":
            counted[kind] += 1
        elif "title" in row:
            origin = row["origin"]
            entry = [i, row["task"], row["status"], row["title"], row["text"], at]
            if origin:
                entry.append(origin)
            works.append(entry)
            body(entry, 3, i, field="title")
            body(entry, 4, i, field="summary")
        else:
            entry = [i, kind, row["text"], at]
            if row.get("task") or row.get("room"):
                entry.extend([row.get("task"), row.get("room")])
            other.append(entry)
            if kind == "host_notice":
                expendable.append((other, entry, kind))
            else:
                body(entry, 2, i, required=kind == "card_state")
    data.update(actors=actors, threads=groups, works=works, passive_owner=passive, other=other, counted_only=counted)
    if data.get("previous_wake"):
        slots.append([data, "previous_wake", data["previous_wake"], False, True])
    return slots, expendable


def _anchors(rendered):
    """Exact identifiers in the proposed subject can locate an extra passage in a very long text."""
    import re

    words = re.findall(r"[\w.@/-]{6,}", rendered)
    return tuple(dict.fromkeys(word for word in words if not word.isalpha()))[:32]


# Allocate by paragraph, in Unicode characters. The complete-text threshold is a property of this
# reading's actual wire prices. A report gets priority for up to four paragraphs of attributed context.
_PARAGRAPH = 256


def _excerpt(text, keep, anchor):
    """Reserve the largest continuous passage for the middle. Preserve both edges and count each gap."""
    n = len(text)
    edge = keep // (16 if n <= 8 * _PARAGRAPH else 4)
    width = keep - 2 * edge
    start = max(edge, min(n - edge - width, (anchor if anchor is not None else n // 2) - width // 2))
    return [text[:edge], start - edge, text[start:start + width], n - edge - start - width, text[n - edge:]]


def _fit(data, slots, expendable, capture, render_prompt, budget):
    # Measure the fixed framing once, including masked notes and references into their table.
    moving = ("threads", "works", "other", "passive_owner", "previous_wake")
    arrays = {key: data[key] for key in moving}
    data.update(dict.fromkeys(moving, []))
    shown = {}
    fixed = len(render_prompt(shown=shown).encode()) - len(_wire({k: [] for k in moving}))
    data.update(arrays)
    total = fixed + len(_wire(arrays))
    if total <= budget:
        return total, total
    remove = {id(row) for _, row, _ in expendable}
    for group in {id(group): group for group, _, _ in expendable}.values():
        group[:] = [item for item in group if id(item) not in remove]
    prefix = len(_wire(data["counted_only"]))
    data["counted_only"].update(kind for _, _, kind in expendable)
    fixed += len(_wire(data["counted_only"])) - prefix
    remaining = fixed + len(_wire(arrays))
    if remaining <= budget:
        return remaining, total
    anchors = _anchors(capture[4] if capture[4] is not None else capture[5](capture[3], compact=True))
    items = []
    for container, key, text, required, report in slots:
        if required:
            continue
        at = None
        if len(text) > 8 * _PARAGRAPH:
            at = next((text.find(word) + len(word) // 2 for word in anchors if word in text), None)
        items.append((container, key, text, at, report))
    if not items:
        return remaining, total
    data["cuts"] = {"format": "[start, omitted chars, middle, omitted chars, end]", "fields": 0, "characters": 0}

    def measure(keep):
        cuts, omitted = 0, 0
        for container, key, text, at, report in items:
            if len(text) <= max(whole, keep, reports if report else 0):
                container[key] = text
            else:
                container[key] = _excerpt(text, keep, at)
                cuts += 1
                omitted += len(text) - keep
        data["cuts"].update(fields=cuts, characters=omitted, whole_through=max(whole, keep),
                            reports_through=max(whole, keep, reports), excerpt_chars=keep)
        arrays["previous_wake"] = data["previous_wake"]
        return fixed + len(_wire(arrays)) + len(_wire(data["cuts"])) + len(',"cuts":')

    def stretch(low, high):
        while low < high:
            mid = (low + high + 1) // 2
            if measure(mid) <= limit:
                low = mid
            else:
                high = mid - 1
        return low

    # At least a trace of every field, then short messages and reports, then an equal excerpt allowance.
    # Leave room for repair when possible. The reserve alone must never force a hold or a background count.
    minimum = _PARAGRAPH // 16
    for whole, reports in ((_PARAGRAPH, 4 * _PARAGRAPH), (_PARAGRAPH, 0), (0, 0)):
        floor = measure(minimum)
        if floor <= budget:
            break
    else:
        return floor, total
    # Only once excerpts are necessary, price owner sources and the host's pending-return notice
    # together in 4 KiB blocks. A short clarification then fits beside the very same excerpts.
    # Leave the last 512 bytes for repair. Neither reserve ever displaces the floor.
    varying = len(_wire(shown["occasion"]["sources"]))
    if pending := shown["subject"].get("returned_and_pending"):
        varying += len(_wire({"returned_and_pending": pending})) - 1  # member plus comma
    block = min(4096, max(1, budget // 64))
    limit = max(floor, budget - 512 - (-varying % block))
    keep = stretch(minimum, _PARAGRAPH)
    size = measure(keep)
    # Maximize the whole-text threshold by length group. Wire deltas are additive for these JSON fields.
    # Adjacent lengths may have quite different prices in escaped UTF-8.
    costs = Counter()
    for container, key, text, _, _ in items:
        if isinstance(container[key], list):
            costs[len(text)] += len(_wire(text)) - len(_wire(container[key]))
    for length in sorted(costs):
        if size + costs[length] > limit:
            break
        size += costs[length]
        whole = length
    return measure(stretch(keep, max(costs, default=keep))), total


def select(data, capture, witnesses, render_prompt, budget):
    """One view on the masked wire. If even the row headers crowd out the call, count the background by kind."""
    bundle = capture[1]
    rows, old = data.pop("rows"), data.pop("masked_guidance")
    if old:
        def previous_mask(value):
            return old.get(_digest(data["source_sha256"] + value), value)

        for parent, key in ((bundle["subject"], "place"), (bundle["standing_delegation"], "place_notes"),
                            (data, "place_map"), (data, "places")):
            parent[key] = masked(parent[key], previous_mask)
    original = 0
    for count_background in (False, True):
        # Rebuild from the same masked rows so no index or repeated-body reference can point to a counted row.
        view = data.copy()
        slots, expendable = _group(view, rows, witnesses, count_background=count_background)
        bundle["occasion"]["wake_observation"] = view
        size, total = _fit(view, slots, expendable, capture, render_prompt, budget)
        original = original or total
        if size <= budget:
            break
    cuts = view.get("cuts", {})
    return {"bytes": size, "original_bytes": original, "cut": cuts.get("fields", 0),
            "counted": sum(view["counted_only"].values()), "omitted_chars": cuts.get("characters", 0),
            "gaps": view["gaps"]}
