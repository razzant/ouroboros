"""Reuses the exact count of an accepted Nano start on the built-in model, then counts changed text only.

Local Nano start prices: reuse one accepted envelope, then count changed text only.

A whole wire count is authoritative. Section prices are vocabulary contributions, not exact
chat-template counts; their boundary error and everything outside the selected sections
stay in the envelope. We use them only to choose a start form before the final wire guard.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cache, partial
from typing import Callable

START_PARTS = ("body_map", "design_bible", "drive_state", "runtime", "always_on_skills")


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(b, dict) and b.get("type") == "text" for b in content):
        return "\n\n".join(b["text"] for b in content)
    return None


def text_content(encoded):
    """Decoded work text, without wire framing or attachment payloads."""
    return _work_text(json.loads(encoded))


def _work_text(content):
    if isinstance(content, list):
        content = [b for b in content if isinstance(b, dict) and b.get("type") == "text"
                   and isinstance(b.get("text"), str) and b.get("_evicted_image") is not True]
    return _text(content) or ""


def _schema_key(schemas):
    # The local projection removes just the cache marker; descriptions and parameter schemas matter too.
    return _sha(json.dumps([{k: v for k, v in row.items() if k != "cache_control"} for row in schemas or ()],
                           sort_keys=True, ensure_ascii=False))


def _calibration_key(identity, arguments):
    return _sha(json.dumps((identity, arguments), sort_keys=True)) if identity else ""


def _sections(parts, addressed):
    from ouroboros.section_floor import reserve_memory_section

    # These host observations can change even on the same installation with identical memory and work.
    return {p.section_id: addressed.get(p.section_id, p.full_text) for p in parts
            if p.section_id in START_PARTS or reserve_memory_section(p)
            or getattr(p, "report_family", "").startswith(("health", "recent_"))}


def _fragments(parts, addressed, texts):
    return {name: text for name, text in {**_sections(parts, addressed), **texts}.items() if text}


def _remainder(core, sections, addressed, priced, digest=_sha):
    """The captured, unpriced part of the comparison, not a hash of transient send-time facts."""
    return _sha(json.dumps([
        [getattr(core, "connections", ("", ""))[1], getattr(core, "supplementary_messages_json", "[]")],
        [digest(getattr(core, f"{part}_text", "")) for part in ("semi_stable", "dynamic_head", "dynamic")
         if not getattr(core, f"{part}_sections", ())],
        [(p.section_id, digest(addressed.get(p.section_id, p.full_text))) for p in sections if p.section_id not in priced],
    ], ensure_ascii=False))


@dataclass(frozen=True)
class DesignOffer:
    """One optional excerpt atop the already selected mandatory view; the two share everything else."""

    outline: tuple
    outline_price: StartPrice | None
    credits: tuple[str, ...]
    window: int
    reserve: int


@dataclass(frozen=True)
class StartPrice:
    """A candidate's comparable planner estimate and the prices it can prove against the wire."""

    schema_key: str
    estimate: int
    parts: dict  # section -> (text, digest, vocabulary tokens, estimator tokens); never persisted
    instance: str
    vocabulary: dict = field(default_factory=dict, repr=False, compare=False)
    calibration: str = ""
    remainder: str = ""
    supplementary: str = field(default="[]", repr=False)
    design: DesignOffer | None = field(default=None, repr=False, compare=False)
    next_index: Callable | None = field(default=None, repr=False, compare=False)

    def matched(self, payload, layout=None, *, source):
        """Only exact fragments actually present in this physical request may teach the next start."""
        from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
        from ouroboros.local_request_pages import gluable, notice_pieces
        from ouroboros.skill_context_snapshot import SNAPSHOT_KIND

        if _schema_key(payload.get("tools")) != self.schema_key:
            return None
        work = (self.parts.get("work") or ("",))[0]
        program = self.parts.get("program")
        expected = [("user", work)] + ([("user", program[0])] if program else [])
        expected.extend((r.get("role"), _text(r.get("content"))) for r in json.loads(self.supplementary) if not gluable(r))
        if [(r.get("role"), _text(r.get("content"))) for r in source[1:] if not gluable(r)] != expected:
            return None  # late dialogue is neither priced work nor a small typed opening fact
        rows = payload.get("messages") or ()
        visible = [_text(row.get("content")) for row in rows]
        if not visible or rows[0].get("role") != "system" or any(text is None for text in visible):
            return None
        host, start, task_text = visible[:1], 1, visible[1] if len(visible) > 1 else ""
        notice = (layout or {}).get("notice")
        if notice:
            if (placed := notice_pieces(rows, notice)) is None:
                return None
            host.append("\n".join(visible[i][low:high] for i, low, high in placed["pieces"]))
            if placed["task"]:
                start, offset = placed["task"]
                task_text = visible[start][offset:placed["glued"][0][1] if placed["glued"] else None]
            else:
                start = notice["message"] + 1
                task_text = visible[start] if len(visible) > start else ""
        if work and (len(visible) <= start or rows[start].get("role") != "user"
                     or not (task_text == work or task_text.startswith(work + "\n\n"))):
            return None
        if program and (len(visible) <= start + 1 or visible[start + 1] != program[0]):
            return None
        parts = Counter(text for key, (text, *_) in self.parts.items() if key not in ("work", "program"))
        if any(sum(("\n\n" + row + "\n\n").count("\n\n" + text + "\n\n") for row in host) != n
               for text, n in parts.items()):
            return None  # compare in the actual host placement, not a quote in the task or its history
        snapshots = any(r.get(HOST_CONTEXT_KIND_KEY) == SNAPSHOT_KIND and gluable(r) for r in source[1:])
        return self.witness(paged="pieces" in (notice or {}), fragments_only=snapshots)

    def witness(self, *, paged=False, fragments_only=False):
        return {"schema": self.schema_key, "estimate": self.estimate, "instance": self.instance,
                "calibration": self.calibration, "remainder": self.remainder,
                **({"paged": True} if paged else {}),
                **({"fragments_only": True} if fragments_only or any(p[2] is None for p in self.parts.values()) else {}),
                "parts": {name: list(data[1:]) for name, data in self.parts.items() if data[2] is not None}}

    def with_view(self, core, sections, addressed, texts, estimate, schemas):
        """Rebind already measured section prices to a recovery view, without another tokenizer call."""
        if _schema_key(schemas) != self.schema_key:
            return None
        parts = {}
        for name, text in _fragments(sections, addressed, texts).items():
            digest = _sha(text)
            if (count := self.vocabulary.get((name, digest))) is None:
                return None
            parts[name] = (text, digest, *count)
        return replace(self, estimate=estimate, parts=parts, remainder=_remainder(core, sections, addressed, parts),
                       design=None, next_index=None)


@dataclass
class _StartObservation:
    plan: Callable
    canonical: Callable
    found: dict = field(default_factory=dict)
    attachment_projection: tuple | None = None


# Ephemeral evidence for one unsent frame; only the usable response's exact digest and count teach.
_observer = contextvars.ContextVar("local_nano_start_observer", default=None)


@contextlib.contextmanager
def capture_start_price(plan, canonical=lambda: ()):
    observation = _StartObservation(plan, canonical)
    token = _observer.set(observation)
    try:
        yield observation.found
    finally:
        _observer.reset(token)


def observe_candidate(request, payload, layout=None, *, source, calibration=""):
    from ouroboros.local_model_server import template_arguments

    observer = _observer.get()
    if observer is None or not request.prompt_tokens_exact:
        return
    price = getattr(observer.plan(), "start_index_forms", None)
    instance = getattr(request.physical_context, "dispatch_account", "")
    if (isinstance(price, StartPrice) and instance == f"local-instance:{price.instance}" and price.calibration
            and _calibration_key(calibration, template_arguments(payload)) == price.calibration
            and (fact := price.matched(payload, layout, source=source)) is not None):
        observer.found[request.candidate_raw_sha256] = fact


def _first_user(rows):
    return next((row.get("content") for row in rows[1:] if row.get("role") == "user"), None)


def note_attachment_projection(original, prepared):
    """Bind the projector's source row to its text-only copy, before send normalization copies the rows."""
    if (observer := _observer.get()) is not None and getattr(observer.plan(), "start_index_forms", None) is not None:
        original, prepared = _first_user(original), _first_user(prepared)
        # The row may already contain the image floor's text without needing another projection.
        text = _text(prepared)
        observer.attachment_projection = (original, text) if text is not None else None


def start_price_for(source):
    """Bind the queued copy to the current unsent frame and its original assignment."""
    if (observer := _observer.get()) is None:
        return None
    plan = observer.plan()
    price = getattr(plan, "start_index_forms", None)
    if price is None or not source or source[0].get("content") != plan.projection("nano").system_message()["content"]:
        return None

    work, shown = (price.parts.get("work") or ("",))[0], _text(_first_user(source))
    if shown == work:
        return price
    pair = observer.attachment_projection
    # Projection text pays its own wire cost; it never becomes credited work or a warm-start witness.
    return price if (pair is not None and pair[1] == shown and pair[0] is _first_user(observer.canonical())
                     and _work_text(pair[0]) == work) else None


def offer_design(sections, receipts, outline, shown, price, capture, select, *, window, reserve, retain):
    """Offer full DESIGN beside the Map and memory that fitted without it. Both use the real renderer."""
    from ouroboros.context_layout import INDEX_STEPS
    from ouroboros.section_floor import NANO_RESERVES_ROOM, address_section, reserve_memory_section, section_views

    core = select.core
    indexes = {part.section_id: part for part in sections if part.section_id in INDEX_STEPS}

    def advance(rows, part):
        original, addressed = list(rows), section_views(sections, rows)
        if core.section_root and core.section_task_id and address_section(
                part, original, addressed, root=core.section_root, task_id=core.section_task_id, retain=retain):
            return choose(original, capture(original))
        return None  # cannot publish the reader for this rung; leave ordinary recovery intact

    def choose(rows, outline):
        addressed = section_views(sections, rows)
        short = price(addressed, shown, partial=True)
        upcoming = next((indexes[name] for name in INDEX_STEPS if name in indexes and name not in addressed
                         and (view := indexes[name].operative_view) is not None and len(view) < len(indexes[name])), None)
        if upcoming is not None:
            short = replace(short, next_index=partial(advance, rows, upcoming))
        if not any(r["section_id"] == "design_bible" and r.get("start_room") == NANO_RESERVES_ROOM for r in rows):
            return outline, short
        whole = [r for r in rows if r["section_id"] != "design_bible"]
        full = price(section_views(sections, whole), shown, partial=True)
        if select.chapter_exceeds(full, window, reserve, sections):
            return outline, short
        captured = {s.section_id: s for s in sections}
        credits = tuple(name for name in full.parts if name == "work" or reserve_memory_section(captured.get(name, name)))
        return capture(whole), replace(full, design=DesignOffer(outline, short, credits, window, reserve))

    return choose(receipts, outline)


def _frame_price(actual, witness):
    """Remove paired section contributions from one usable envelope, not from a newer density-only row."""
    parts, estimate = witness.get("parts"), witness.get("estimate")
    if not isinstance(parts, dict) or not parts or type(actual) is not int or type(estimate) is not int:
        return None
    if not all(isinstance(p, (list, tuple)) and len(p) == 3 and isinstance(p[0], str)
               and all(type(n) is int and n >= 0 for n in p[1:]) for p in parts.values()):
        return None
    rest = actual - sum(p[1] for p in parts.values())
    raw = estimate - sum(p[2] for p in parts.values())
    return (rest, raw, witness.get("remainder")) if min(rest, raw) > 0 else None


class StartIndexForms:
    """One batch for the mutable sections and the forms this fit may need; no per-trial vocabulary calls."""

    def __init__(self, core, route_fp, model, view_kind, instance, template, *, local_lead=None):
        self.core, self.route_fp, self.model, self.view_kind = core, route_fp, model, view_kind
        self.prices = None
        self.reference = None
        self.accepted = False
        self.schema = ""
        self.instance = instance
        self.template = template
        self.local_lead = local_lead
        self.calibration = ""
        self.unpriced_overflow = False
        self.refused_index_forms = set()
        self._digest = cache(_sha)  # one planning walk can try the same captured bytes in several forms

    @staticmethod
    def index_form(addressed):
        from ouroboros.context_layout import INDEX_STEPS

        return tuple(name for name in INDEX_STEPS if name in addressed)

    @staticmethod
    def index_outlines(sections):
        from ouroboros.context_layout import INDEX_STEPS

        return {p.section_id: p.operative_view for p in sections
                if p.section_id in INDEX_STEPS and p.operative_view is not None}

    @classmethod
    def for_start(cls, core, *, provider, known_window, kept, route_fp, model, view_kind, preferred, instance,
                  reasoning_effort="", model_role="main", local_lead=None):
        if (kept is None and provider == "local" and known_window and route_fp and preferred == "nano"
                and instance and view_kind != "own_wake" and not core.development_required and core.held_note_resume is None):
            from ouroboros.llm_local import carry_template_effort, work_of_the_mind
            from ouroboros.local_model_server import template_arguments

            payload = {}
            carry_template_effort(payload, reasoning_effort, keeps_reasoning=work_of_the_mind(model_role))
            return cls(core, route_fp, model, view_kind, instance, template_arguments(payload), local_lead=local_lead)
        return None

    def measure(self, parts, schemas, provisional, estimate, cold=None):
        from ouroboros.capability_evidence import canonical_evidence_root, comparable_main_density_witnesses
        from ouroboros.context_layout import INDEX_STEPS
        from ouroboros.llm_local import local_calibration_identity, local_text_token_counts
        from ouroboros.section_floor import NANO_RESERVES_ROOM, predicted_section, relocated_text, view_tokens

        if self.prices is not None:
            return
        self.prices, self.schema = {}, _schema_key(schemas)
        if self.local_lead is not None and self.local_lead[0] != self.model:
            return
        identity = local_calibration_identity(self.instance)
        if cold and _schema_key(cold[2]) != self.schema:
            cold = None
        if not identity and not cold:
            return  # no reusable witness, and no count of this start to calibrate against
        self.calibration = _calibration_key(identity, self.template)
        rows = comparable_main_density_witnesses(canonical_evidence_root(), self.route_fp, self.model, self.view_kind,
                                                  estimate_tokens=estimate, calibration=self.calibration) if identity else ()
        reuse = {}
        for row in rows:
            previous = row.get("local_start")
            if (isinstance(previous, dict)
                    and (previous.get("schema"), previous.get("calibration")) == (self.schema, self.calibration)
                    and (frame := _frame_price(row.get("prompt_tokens"), previous)) is not None):
                if not (previous.get("paged") or previous.get("fragments_only")):
                    self.reference, reuse = frame, previous["parts"]
                    self.accepted = True
                    break
                # Page framing and late skill snapshots aren't in the planner's remainder.
                if not reuse:
                    reuse = previous["parts"]
        variations = [_fragments(parts, forms, t) for forms, t in provisional]
        if cold:
            variations.append(_fragments(parts, {}, cold[3]))
        # The same retained pointer can be labelled for the window, memory/work reserves, or the mode's budget.
        candidates = _sections(parts, {})
        reasons = {**dict.fromkeys(INDEX_STEPS, (False,)), "body_map": (False, "nano"),
                   "design_bible": (False, "nano", NANO_RESERVES_ROOM)}
        fragments_only = bool(reuse) and self.reference is None and not cold
        for part in parts:
            if part.section_id in candidates and part.operative_view is not None and len(part.operative_view) < len(part.full_text):
                reader = predicted_section(part)["reader"] if self.core.section_root else part.reader
                for reason in reasons.get(part.section_id, (False,)):
                    short = relocated_text(part, reader, start_room=reason)
                    # A fragments-only witness can teach matching fragments, not decide a different frame's fit.
                    if not fragments_only or reuse.get(part.section_id, (None,))[0] == self._digest(short):
                        variations.append({part.section_id: short})
        pending = {}
        for variation in variations:
            for name, text in variation.items():
                if not text or (key := (name, self._digest(text))) in self.prices or key in pending:
                    continue
                old = reuse.get(name)
                if old is not None and old[0] == key[1]:
                    self.prices[key] = (text, key[1], old[1], view_tokens(text))
                else:
                    pending[key] = text
        values = local_text_token_counts(["\n\n" + text for text in pending.values()], instance=self.instance,
                                         calibration=identity, local_lead=self.local_lead) if pending else []
        if values is not None:
            self.prices.update((k, (text, k[1], n, view_tokens(text))) for (k, text), n in zip(pending.items(), values))
        if self.reference is None and cold:
            sample = self.price(parts, {}, cold[3], cold[1])
            if sample is not None:
                self.reference = _frame_price(cold[0], sample.witness())  # private, never a stored acceptance

    def price(self, sections, addressed, texts, estimate, *, partial=False):
        from ouroboros.section_floor import view_tokens

        if not self.prices and not partial:
            return None
        parts = _fragments(sections, addressed, texts)
        prices = self.prices or {}
        measured = {name: prices.get((name, self._digest(text))) for name, text in parts.items()}
        if not partial and not all(measured.values()):
            return None  # an unseen telling is not the text we priced
        if partial:
            measured = {name: measured[name] or (text, self._digest(text), None, view_tokens(text))
                        for name, text in parts.items()}
        return StartPrice(self.schema, estimate, measured, self.instance,
                          {key: part[2:] for key, part in prices.items()}, self.calibration,
                          _remainder(self.core, sections, addressed, measured, self._digest),
                          getattr(self.core, "supplementary_messages_json", "[]"))

    def total(self, price):
        if self.reference is None or price is None:
            return None
        rest, raw, _basis = self.reference
        current = price.estimate - sum(p[3] for p in price.parts.values())
        if current <= 0:
            return None
        return (rest * current + raw - 1) // raw + sum(p[2] for p in price.parts.values())

    def index_fits(self, price, bound):
        total = self.total(price)
        if total is None:
            return None
        # A predicted fit only keeps a richer view for the mandatory wire check. A prediction can shorten it
        # only when the unpriced frame matches; equal estimator lengths do not establish that match.
        if total <= bound:
            return True
        return False if price.remainder == self.reference[2] else None

    def chapter_exceeds(self, price, window, reply, sections):
        """Compare the actual full offer beside the selected mandatory view, using an accepted frame only.

        An equal-length unpriced replacement, missing fragment or cold calibration cannot take a chapter away.
        Compare both the accepted frame's price and the current walk's; a disagreement needs the wire to decide.
        """
        from ouroboros.context_budget import NANO_MEMORY_RESERVE_TOKENS, nano_work_reserve_tokens

        if not (self.accepted and price.remainder == self.reference[2]
                and all(part[2] is not None for part in price.parts.values())):
            return False
        rest = self.reference[0] + sum(part[2] for part in price.parts.values())
        reserves = window, reply, NANO_MEMORY_RESERVE_TOKENS, nano_work_reserve_tokens(window)
        return reserve_fits(price, min(rest, self.total(price) or 0), reserves, sections) is not True


def view_texts(shown, user, core):
    room, program = shown.model_parts(core.opening_program_address) if shown.level is not None else ("", "")
    if note := getattr(shown, "note", ""):
        # This is the walk's own price/omission receipt, not permanent room memory. It remains in the frame's
        # estimate. A different price in the receipt must not invalidate the count of the same room rows.
        room = "" if room == note else room.removesuffix("\n\n" + note)
    return {"story": shown.story, "room": room, "program": program, "work": text_content(user)}


def _reserve_total(total, reply, memory_room, work_room, memory, work):
    return total + reply + max(0, memory_room - memory) + max(0, work_room - work)


def reserve_fits(price, total, reserves, sections=()):
    from ouroboros.section_floor import NANO_RESERVES_ROOM, reserve_memory_section

    window, reply, memory_room, work_room = reserves[:4]
    if total + reply > window:
        return False
    captured = {s.section_id: s for s in sections}
    memory = sum(part[2] for name, part in price.parts.items() if reserve_memory_section(captured.get(name, name)))
    work = (price.parts.get("work") or (None, None, 0))[2]
    need = _reserve_total(total, reply, memory_room, work_room, memory, work)
    return True if need <= window else NANO_RESERVES_ROOM
