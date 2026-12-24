"""One received request refusal read into typed request-wire evidence, and the effort resend's own gate.

``read_wire_rejection`` is a pure reader: it turns an SDK exception or a returned error body into ``WireRejection``
(status, message, structured parameter/code, positively advertised values and the value the refusal says it
rejected). It holds no call state and decides nothing: ``request_wire_recovery`` judges the evidence against the
candidate this attempt actually sent and plans the repair. Before an effort resend it asks
``effort_resend_withheld`` of the received failure itself. The names a refusal may give an effort field are one
table (``EFFORT_VALUE_PATHS``, ``effort_aliases``) that the reader and the driver both read.

Each whitespace run has one consumer, a clause is read from its own position without copying the text before it,
and a quote chain shares one walk budget.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass
from typing import Any, Callable, Iterator, List, Mapping, Optional, Tuple

from ouroboros.request_wire_contract import (
    DROP_FIELDS, NESTED_REASONING_FIELD, NESTED_TEMPLATE_FIELD, OPTIONAL_REQUEST_FIELDS, PendingWireAction,
)
from ouroboros.request_wire_prework import _received_work, raised_retry_conflicts
from ouroboros.request_wire_temperature import structured_temperatures
from ouroboros.settings_scales import EFFORT_SCALE, effort_rank

# Each reasoning carrier's value path, the field a refusal names when it refuses that carrier's tier.
EFFORT_VALUE_PATHS = {
    "reasoning_effort": "reasoning_effort",
    "reasoning": "reasoning.effort",
    NESTED_REASONING_FIELD: "extra_body.reasoning.effort",
    "anthropic.adaptive": "output_config.effort",
    "anthropic.disabled": "thinking",
}


def effort_aliases(value_path: str) -> frozenset:
    """The sent carrier's tier path, its enclosing field, the unwrapped equivalents, and generic effort names."""
    if not value_path:
        return frozenset()
    bare = value_path.removeprefix("extra_body.")
    return frozenset({value_path, value_path.rsplit(".", 1)[0], bare, bare.split(".")[0], "reasoning", "effort"})


# Every carrier's names together: what the reader treats as an effort field, the same set the driver binds per carrier.
EFFORT_FIELDS = frozenset().union(*(effort_aliases(path) for path in EFFORT_VALUE_PATHS.values()))
# A quoted value next to a scalar path or its generic `effort` alias is the refused tier.
_TIER_PATHS = sorted({name for path in EFFORT_VALUE_PATHS.values() if path.endswith("effort")
                      for name in (path, path.removeprefix("extra_body."))} | {"effort"}, key=len, reverse=True)

# A Go or serde decoder's refusal of one field it does not know (``json: unknown field "x"``, ``unknown field `x```):
# it names that field, and serde then lists every field it expects, so the wording implicates the named field alone.
UNKNOWN_FIELD = re.compile(r"\bunknown field\W+([a-z_][a-z0-9_]*)")
# A value a refusal quotes right after an effort field (``reasoning_effort "medium"``, also ``"off"``): only a
# guard against a refusal of another value than the one sent; the quote alone prescribes nothing.
_ADJACENT_EFFORT = re.compile(r"(?<![\w.])(?:" + "|".join(re.escape(path) for path in _TIER_PATHS)
                              + r")\s+([\"'])([a-z][a-z0-9_-]*)\1")
# A statement of what the effort field accepts after a bare "expected", as a vLLM chat template's ``TemplateError``
# words it (#5765): unsupported <model> reasoning_effort "medium"; expected xhigh, high, low, or off
# The marker (``_bare_expected``) finds such a statement however it is worded, also under a nested path or beside
# other clauses, and takes the refusal away from every other reader; only ``_BARE_REFUSAL``, the whole statement,
# states values. The field, then an optional value (``: "medium"``, ``= low``) and then either "expected" or, after
# a value, the clause up to its first ";" or "," that ends in one of ";:,." before it.
_EFFORT_WORD = re.compile(r"\breasoning_effort\b")
_BARE_HEAD = re.compile(r"\breasoning_effort\b[\"'`]?\s*(?:(?:[:=]\s*)?(?P<value>([\"'`])[^\"'`]*\2|(?:"
                        + "|".join(EFFORT_SCALE) + r")\b))?")
_EXPECTED = r"\bexpected\b(?!\s+one\s+of\b)"
_EXPECTED_AT = re.compile(r"\s*" + _EXPECTED)
_SEPARATED_EXPECTED_AT = re.compile(r"(?:[;:,]\s*)?" + _EXPECTED)
_PUNCT_BEFORE_EXPECTED = re.compile(r"[;:,.](?=\s*" + _EXPECTED + ")")
_CLAUSE_END = re.compile(r"[;,]")
_BARE_REFUSAL = re.compile(
    r"(?:unsupported|invalid)\s+(?:(?:<model>|(?P<label>[a-z0-9](?:[a-z0-9._:/@+-]*[a-z0-9])?))\s+)?"
    r"reasoning_effort\s+([\"'])(?P<tier>[a-z]+)\2\s*(?:[;:,]\s*)?expected\s+(?P<listed>\S.*)", re.IGNORECASE)
_BARE_LIST_TOKEN = re.compile(r"[^\s,|]+|[,|]")
_REQUEST_NAMES = frozenset(part for field in DROP_FIELDS for part in field.split("."))
# A listed value as the server spells the values it compares with ours: lower case, each quoted like the first.
_ENUM_ITEM = re.compile(r"([\"']?)([a-z][a-z0-9_-]*)\1")
_SCALAR_ECHO = re.compile(r"\b(?:value|tier)\s+" + _ENUM_ITEM.pattern + r"(?![\w\"'-]|\.\w)")
# A vendor's unranked name can still contradict the send. Bind a bare name where the
# scalar ends, not the first word of prose like "invalid value for reasoning_effort".
_SCALAR_END = re.compile(r"\s*(?:[,;:)\]]|\.(?:\s|$)|\Z|for\s+[\"'`]?(?:"
                         + "|".join(map(re.escape, sorted(EFFORT_FIELDS))) + r")\b)")
_NON_COMPATIBILITY_TOKENS = ("quota", "rate_limit", "billing", "auth", "context", "policy")
# A positive statement of a field's values in words (``expected one of``, ``allowed values``, pydantic's wording).
_ENUM_CLAUSE = re.compile(r"\b(?:expected|must be) one of\b|\b(?:allowed|supported) values\b|\binput should be\b")
_NEGATION = re.compile(r"\b(?:not|no|unsupported|disallowed)\Z")
_CLAUSE_LEAD = re.compile(r"[ :\[=({]*(?:(?:are|is)\b[ :\[=({]*)?")
_LISTED_REFUSAL = re.compile(
    r"\s*(?:\(\s*)?(?:(?:is|are)\s+not\s+(?:supported|allowed|available|permitted)\b"
    r"|(?:isn't|aren't)\s+(?:supported|allowed|available|permitted)\b"
    r"|not\s+(?:supported|allowed|available|permitted)\b"
    r"|(?:(?:is|are)\s+)?(?:unsupported|disallowed|unavailable|requires?)\b)")
_CONTRAST = re.compile(r"\s*,\s*(?:but|though|whereas)\s+" + _ENUM_ITEM.pattern + _LISTED_REFUSAL.pattern)
_LIST_SEPARATOR = re.compile(r"\s*[,|]\s*")
_LIST_CONJUNCTION = re.compile(r"\s*(?:,\s*)?\b(?:or|and)\b\s*")
_PATH = re.compile(r"[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)*")
_SEGMENT_END = re.compile(r"[;,\n]|\.\s")
_RANK_QUALIFIER = re.compile(r"\s+or\s+(?:higher|lower)\b[\s.)\]}]*\Z")
_MAX_LISTED = 64  # values one clause can list; a longer list reads as unfinished
_UNSUPPORTED_FIELD = re.compile(r"\bunsupported\s+(?:request\s+)?(?:parameter|field)\b(?!\s+value\b)")
_UNSUPPORTED_VALUE = re.compile(r"\b(?:unsupported|invalid)\s+(?:(?:parameter|field)\s+)?value\b")
VALUE_REFUSAL_CODES = frozenset({"invalid_value", "unsupported_value", "invalid_enum_value", "invalid_option"})


def is_effort_repair(action: Mapping[str, Any], *, only: bool = False) -> bool:
    """An existing request-wire action that changes a tier or drops a carrier controlled by the effort gate."""
    fields = set(action.get("fields") or ())
    effort = {"reasoning_effort", "reasoning", "thinking", "output_config", NESTED_REASONING_FIELD, NESTED_TEMPLATE_FIELD}
    return action.get("kind") == "set_value" or bool(fields and (fields <= effort if only else fields & effort))


@dataclass(frozen=True)
class WireRejection:
    status: Optional[int]
    message: str
    param: str = ""
    code: str = ""
    allowed: Tuple[str, ...] = ()
    value_constraint: bool = False
    rejected_value: Optional[str] = None
    # OpenRouter's typed routing receipt (``error.metadata.failed_routing_step``): the step
    # of the endpoint funnel that emptied the roster, e.g. "filter by parameters".
    routing_step: str = ""
    # None: a structured list not readable whole, which can state no exclusion (``structured_temperatures``).
    allowed_numbers: Optional[Tuple[float, ...]] = ()
    # The refusal's own parameter; ``param`` may instead be read from an enum clause's prose.
    typed_param: str = ""
    # What the refusal says of an effort value is not one readable statement of this attempt: a bare "expected"
    # that is not the whole statement or not a complete list, two different rejected values, statuses that
    # disagree, an enum of another field than the typed one, or lists of an effort field (typed or in words) that
    # are not one complete list of names: empty, numeric, unfinished or different from each other. It states a
    # value constraint and prescribes no tier, no walk and no drop.
    enum_unread: bool = False
    # A complete, consistent bare "expected" statement (#5765); permits one call-local effort repair.
    bare_effort_enum: bool = False
    # A current access denial may sit beside a field diagnostic or in its nested metadata.
    current_codes: Tuple[str, ...] = ()
    denial_scan_complete: bool = True

    @property
    def non_compatibility(self) -> bool:
        """A typed non-compatibility refusal or insufficient evidence to rule one out before shape repair."""
        from ouroboros.route_health import _KEY_AUTH_CODES

        return (not self.denial_scan_complete
                or self.code in _KEY_AUTH_CODES or bool(_KEY_AUTH_CODES.intersection(self.current_codes))
                or any(token in self.code for token in _NON_COMPATIBILITY_TOKENS))


def _status_claims(transport: Tuple[Any, ...], *carriers: Any) -> set:
    """Each numeric status the received answer states (``_stated``). A 422 and a 400 both say the request was refused
    as invalid: a wrapper's generic input-error code beside the other is one claim, so only a status of another kind
    (a limit, an access answer, a server failure) disagrees."""
    return {400 if claim == 422 else claim for claim in _stated(transport, *carriers)}


def _stated(transport: Tuple[Any, ...], *carriers: Any) -> Iterator[int]:
    """The numeric statuses an answer states, in order: the transport's, then every carrier's ``status_code``,
    ``status`` and ``code``. A 2xx brought a returned error body or a stream's sentinel and states none of its own;
    a textual one (``INVALID_ARGUMENT``) or a null hides no other."""
    for carrier in (*({"status_code": value} for value in transport), *carriers):
        for key in ("status_code", "status", "code") if isinstance(carrier, Mapping) else ():
            value = carrier.get(key)
            value = int(value) if isinstance(value, str) and re.fullmatch(r"[1-5][0-9]{2}", value) else value
            if type(value) is int and 100 <= value <= 599 and not 200 <= value < 300:
                yield value


def _bare_expected(message: str) -> bool:
    """Whether the text holds a bare-"expected" statement of the effort field (``_BARE_HEAD``'s shape)."""
    ends = seps = None
    for found in _EFFORT_WORD.finditer(message):
        head = _BARE_HEAD.match(message, found.start())
        if head["value"] is None:
            if _SEPARATED_EXPECTED_AT.match(message, head.end()):
                return True
            continue
        if _EXPECTED_AT.match(message, head.end()):
            return True
        if ends is None:  # each punctuation followed by "expected", and each clause end, found once
            ends = [m.start() for m in _PUNCT_BEFORE_EXPECTED.finditer(message)]
            seps = [m.start() for m in _CLAUSE_END.finditer(message)]
        first, stop = bisect_left(ends, head.end()), bisect_left(seps, head.end())
        if first < len(ends) and (stop == len(seps) or ends[first] <= seps[stop]):
            return True
    return False


def _refusal_text(source: Any, received: Any, body: Mapping, node: Mapping) -> str:
    """Read provider prose from this answer; an SDK's stringification can include the whole response history."""
    for value in (node.get("message"), body.get("message"), body.get("error"), body.get("detail"), received):
        if isinstance(value, str) and value.strip():
            return value
    detail = body.get("detail")
    if isinstance(detail, list) and len(detail) == 1 and isinstance(detail[0], Mapping):
        if isinstance(message := detail[0].get("msg"), str):
            return message
    # A transport can supply only the refusal type/code beside a separate plain exception message.
    if (isinstance(source, BaseException) and getattr(source, "response", None) is None
            and (received is None or (set(body) <= {"error", "code", "type"} and set(node) <= {"code", "type"}))
            and len(source.args) == 1 and isinstance(source.args[0], str) and "{" not in source.args[0]):
        return source.args[0]
    return ""


def read_wire_rejection(error: Any, *, response_body: Any = None) -> WireRejection:
    """Keep structured constraints through exception/body projection alike.

    Only a positive enum clause supplies alternatives: quotes elsewhere can name rejected values, and a negated
    clause neither states nor erases a list. A structured parameter, when present, owns binding. For an effort
    field every declaration of this attempt (each typed list, each positive clause, the bare statement) must be
    one complete list of the same names, or the refusal reads as ``enum_unread``. A returned envelope
    supplies current denial codes without changing which error node owns the repair diagnostic.
    """
    from ouroboros._usage_response import provider_answer, provider_failure_payload, typed_values

    response = getattr(error, "response", None)
    received = provider_failure_payload(error) if isinstance(error, BaseException) else error
    body = received if isinstance(received, Mapping) else {}
    node = body.get("error") if isinstance(body.get("error"), Mapping) else body
    transport = (getattr(error, "status_code", None), getattr(response, "status_code", None))
    status = next(_stated(transport, body, node), None)
    status_conflict = len(_status_claims(transport, body, node)) > 1
    original = _refusal_text(error, received, body, node)
    message = original.lower()
    param = typed_param = str(node.get("param") or getattr(error, "param", "") or "").lower()
    if not param and isinstance(body.get("detail"), list):
        locs = [
            ".".join(str(p) for p in (d["loc"][1:] if str(d["loc"][0]).lower() == "body" else d["loc"])).lower()
            for d in body["detail"] if isinstance(d, Mapping) and isinstance(d.get("loc"), list) and d["loc"]
        ]
        locs = [loc for loc in locs if loc]
        if locs and len({loc.rsplit(".", 1)[-1] for loc in locs}) == 1:
            param = typed_param = locs[0]
    code = str(node.get("code") or getattr(error, "code", "") or "").strip().lower()
    error_type = str(node.get("type") or getattr(error, "type", "") or "").strip().lower()
    if not code or code.isdecimal():  # a numeric status does not replace the typed reason for refusal
        code = error_type or code
    metadata = node.get("metadata") if isinstance(node.get("metadata"), Mapping) else {}
    routing_step = str(metadata.get("failed_routing_step") or "").strip().lower()
    # Every list the refusal declares, read whole: ``allowed_values`` and ``enum`` together state one list of names
    # (or one list of numbers), and a null one hides nothing the other states.
    declared = [node[key] for key in ("allowed_values", "enum") if node.get(key) is not None]
    first = declared[0] if declared else None
    names = [tuple(value.lower() for value in values) for values in declared
             if isinstance(values, list) and all(isinstance(value, str) for value in values)]
    agreed = len(names) == len(declared) and len({tuple(sorted(values)) for values in names}) <= 1
    allowed = names[0] if declared and agreed else ()
    value_constraint = any(isinstance(values, list) for values in declared)
    numbers = structured_temperatures(first) if all(values == first for values in declared) else None
    list_unread = bool(declared) and not agreed and numbers is None
    rejected = node.get("value")
    echoed = [*(m[2] for m in _SCALAR_ECHO.finditer(message)
                if m[1] or m[2] in EFFORT_SCALE or _SCALAR_END.match(message, m.end())),
              *(quote.group(2) for quote in _ADJACENT_EFFORT.finditer(message))]  # a quote binds even off-scale
    if rejected is None:
        rejected = next(iter(echoed), None)
    enum_unread = list_unread or any(value != str(rejected).lower() for value in echoed)
    unknown = UNKNOWN_FIELD.search(message)
    unknown_field = bool(unknown and (not typed_param or typed_param == unknown.group(1)))
    bare_effort_enum = False
    if not unknown_field and _bare_expected(message):
        value_constraint, param = True, param or "reasoning_effort"
        allowed = () if (status_conflict or enum_unread) else _bare_enumeration(original, node, status, typed_param, declared)
        enum_unread, bare_effort_enum = not allowed, bool(allowed)
    # After a decoder's unknown-field refusal, "expected one of" lists fields, not tiers.
    elif not unknown_field and (found := list(_ENUM_CLAUSE.finditer(message))):
        value_constraint = True  # a negated clause states no list of its own and leaves a typed one as it is
        if clauses := [clause for clause in found if not _negated_before(message, clause.start())]:
            if not param:
                fields = {*OPTIONAL_REQUEST_FIELDS, *EFFORT_FIELDS, "thinking.type"}
                param = next((name for name in reversed(_PATH.findall(field_text(message[:clauses[0].start()])))
                              if name in fields), "")
            if param in EFFORT_FIELDS:
                stated = [_clause_values(message, clause.end()) for clause in clauses]
                lists = {tuple(sorted(values)) for values, _done in stated} | {tuple(sorted(values)) for values in names}
                if (enum_unread or len(names) != len(declared) or len(lists) != 1
                        or not all(done for _values, done in stated)
                        or any(_foreign_segment(segment) for segment in _clause_segments(message, clauses))):
                    allowed, enum_unread = (), True
                else:
                    allowed = allowed or stated[0][0]
            elif param and not allowed:
                allowed = _clause_values(message, clauses[0].end())[0]
    if declared and not allowed and (not param or param in EFFORT_FIELDS):
        enum_unread = True  # an empty, numeric or mixed list states no tier of the effort field it may bind
    answer = provider_answer(received if response_body is None else response_body, exclude_attempt_history=True)
    current = typed_values(error, answer) if isinstance(error, BaseException) else answer.own_codes()
    return WireRejection(status, message, param, code, allowed, value_constraint,
                         str(rejected).lower() if rejected is not None else None, routing_step, numbers, typed_param,
                         enum_unread or status_conflict, bare_effort_enum,
                         current_codes=tuple(value.lower() for value in current), denial_scan_complete=answer.walk_complete)


def field_text(message: str, model: Any = "") -> str:
    """The message without what names no setting of a request: the sent model's name, with or without its vendor and
    its ``:free`` or other tag; any name with a hyphen inside (``x-ai/grok-4-fast-reasoning``,
    ``claude-3.7-sonnet:thinking``), as no field is sent so; ``reasoning models``; and a path into the history
    (``messages[1].reasoning``)."""
    sent = str(model or "").lower().partition(":")[0]
    runs = r"\b(?:reasoning|thinking)\s+models?\b|\b(?:messages|input)(?:[.\[]+\w+\]?)+|[\w./:-]+"
    return re.sub(runs, lambda run: " " if re.search(r"\w-\w|\s|^(?:messages|input)[.\[]", run[0])
                  or run[0].strip(".:-").partition(":")[0] in (sent, sent.rsplit("/", 1)[-1]) else run[0], message)


def _negated_before(message: str, start: int) -> bool:
    """Whether the clause at ``start`` follows a negation (``not allowed values``), whitespace apart."""
    end = start
    while end and message[end - 1].isspace():
        end -= 1
    return bool(_NEGATION.search(message, max(0, end - 11), end))


def _clause_segments(message: str, clauses: list) -> List[str]:
    """The words of each clause's own phrase: from the last separator before it (or the previous clause) to it."""
    segments, start = [], 0
    for found in clauses:
        cut = start
        for boundary in _SEGMENT_END.finditer(message, start, found.start()):
            cut = boundary.end()
        segments.append(message[cut:found.start()])
        start = found.end()
    return segments


def _foreign_segment(segment: str) -> bool:
    """A clause whose own phrase names a known request field and no effort field: an enum of another field."""
    from ouroboros.local_role_order import _REPLY_BUDGET_PARAMS

    fields = {*OPTIONAL_REQUEST_FIELDS, *EFFORT_FIELDS, "thinking.type"}
    own = {name for name in _PATH.findall(field_text(segment))
           if name in fields or name.rsplit(".", 1)[-1] in (_REQUEST_NAMES | _REPLY_BUDGET_PARAMS)}
    return bool(own and not own & EFFORT_FIELDS)


def _clause_values(message: str, pos: int) -> Tuple[Tuple[str, ...], bool]:
    """The values an enum clause lists from ``pos`` up to prose (a negative clause included), and whether the list
    finished: an unfinished list ends the text on a separator or ends on an unquoted conjunction, or is empty or
    overlong.

    It accepts quoted JSON/Zod enums and plain comma lists. Each item is quoted like its predecessor: a quoted 'or'
    stays a value and bare prose ends the list. A conjunction ("a, b, or c") joins only the last item of a comma
    list; what follows is prose. A token an explicit refusal names after the positive list ("low, high and xhigh is
    unsupported") is not itself an advertised option, even after a comma or the first conjunction.
    """
    pos = _CLAUSE_LEAD.match(message, pos).end()
    tokens, quote, final, piped, comma_list, pending = [], None, False, False, False, False
    while match := _ENUM_ITEM.match(message, pos, min(len(message), pos + 128)):
        if _LISTED_REFUSAL.match(message, match.end()):
            pending = False
            break
        following = message[match.end():match.end() + 1]
        if (quote is not None and quote != match[1]) or (
                following and (following.isalnum() or following in "_-'\"")):
            return tuple(tokens), False  # an item continues or changes quoting; its prefix is not a list
        tokens.append(match[2])
        pending, pos, quote = False, match.end(), match[1]
        if len(tokens) > _MAX_LISTED:
            return tuple(tokens), False
        if quote and _RANK_QUALIFIER.match(message, pos):
            break  # e.g. 'low' or higher: the comparison is prose, not a second tier
        if contrast := _CONTRAST.match(message, pos):
            # "..., but 'medium' is not supported" starts a new clause, not a mixed-quote list item.
            return tuple(tokens), contrast[2] not in tokens
        conjunction = _LIST_CONJUNCTION.match(message, pos)
        separator = conjunction or _LIST_SEPARATOR.match(message, pos)
        if not separator:
            break
        if final or (piped and conjunction):
            tail = _ENUM_ITEM.match(message, separator.end())
            # The final joined item can be followed by a separate negative clause, never a second list tail.
            return tuple(tokens), bool(tail and _LISTED_REFUSAL.match(message, tail.end()))
        comma_list = comma_list or "," in separator.group()
        final, piped = bool(conjunction and comma_list), piped or "|" in separator.group()
        pending, pos = True, separator.end()
    clipped = bool(tokens) and not quote and tokens[-1] in ("or", "and")
    return tuple(tokens), bool(tokens) and not pending and not clipped


def _bare_enumeration(original: str, node: Mapping[str, Any], status: Optional[int], typed_param: str,
                      declared: list) -> Tuple[str, ...]:
    """The values a bare-"expected" effort refusal accepts, or () unless it is one whole statement of this attempt.

    The statement refuses one quoted tier of the top-level field, with at most one model label before it (including
    the reported redaction ``<model>``), then a complete list of at least two distinct values, each spelled in lower
    case and quoted like the first, joined by commas, pipes or "or", one of them a positive known tier. vLLM
    0.14 (``chat_utils.apply_hf_chat_template`` raises ``ValueError(str(e)) from e``; ``serving_chat`` answers
    ``f"{e} {e.__cause__}"``) sends that statement twice, joined by one space: only that exact repetition reads as
    the statement once. A single trailing " None" after a final "or" item is kept as the earlier synthetic cause-less
    form. The status is 400/422 (the caller establishes that every stated status agrees), and every typed field
    beside it (parameter, rejected value, each declared list) says the same.
    """
    text = original.strip()
    half = len(text) // 2
    if len(text) % 2 and text[half] == " " and text[:half] == text[half + 1:]:
        text = text[:half]
    elif text.endswith(" None") and _or_item_ends(text[:-5].rstrip()):
        text = text[:-5].rstrip()
    stated = _BARE_REFUSAL.fullmatch(text)
    if stated is None or stated["tier"].lower() not in EFFORT_SCALE:
        return ()
    if label := stated["label"]:
        from ouroboros.local_role_order import _REPLY_BUDGET_PARAMS

        fields = _REQUEST_NAMES | _REPLY_BUDGET_PARAMS | EFFORT_FIELDS | set(OPTIONAL_REQUEST_FIELDS)
        if fields.intersection(label.lower().split(".")):
            return ()  # a known request field is not a model label; snake_case by itself is fine
    if (status not in (400, 422) or typed_param not in ("", "reasoning_effort")
            or (node.get("value") is not None and str(node["value"]).lower() != stated["tier"].lower())):
        return ()
    listed = stated["listed"].removesuffix(".").rstrip()
    if "|" in listed and ("," in listed or re.search(r"\sor\s", listed)):
        return ()
    items = _bare_list_items(listed)
    matches = [_ENUM_ITEM.fullmatch(item) for item in items or ()]
    if not matches or not all(matches) or len({match.group(1) for match in matches}) != 1:
        return ()
    tokens = tuple(match.group(2) for match in matches)
    if (not matches[0].group(1) and {"or", "and"} & set(tokens)) or len(tokens) < 2 or len(set(tokens)) != len(
            tokens) or not any(effort_rank(token) >= effort_rank("minimal") for token in tokens):
        return ()  # a clipped list ("high, or") ends in its conjunction, which is no value unless quoted
    if any(not (isinstance(values, list) and all(isinstance(value, str) for value in values)
                and sorted(value.lower() for value in values) == sorted(tokens)) for values in declared):
        return ()
    return tokens


def _or_item_ends(text: str) -> bool:
    """Whether ``text`` ends in "or" and one item, the "or" after a comma or whitespace (``low, or off``)."""
    parts = text.rsplit(None, 1)
    if len(parts) != 2 or not _ENUM_ITEM.fullmatch(parts[1]) or not parts[0].endswith("or"):
        return False
    before = parts[0][:-2]
    return before.endswith(",") or before[-1:].isspace()


def _bare_list_items(listed: str) -> Optional[List[str]]:
    """The items of a bare list, separated by ",", "|", "or" or ", or"; None for an empty or a dangling item."""
    parts, items, index = _BARE_LIST_TOKEN.findall(listed), [], 0
    while index < len(parts) and parts[index] not in (",", "|"):
        items.append(parts[index])
        index += 1
        if index == len(parts):
            return items
        separator = parts[index]
        if separator not in (",", "|", "or"):
            return None
        index += 2 if separator == "," and parts[index + 1:index + 2] == ["or"] else 1
    return None


# Charge components a gateway reports beside (or instead of) the aggregate: a prompt or a completion charge alone
# says the attempt was billed, whatever the total.
_CHARGE_COMPONENTS = ("upstream_inference_prompt_cost", "upstream_inference_completions_cost")


def _resend_work(body: dict, raw: dict) -> bool:
    """Generated output, a charge or an unreadable count in one frame, as an effort resend reads it."""
    from ouroboros import _usage_response as usage

    reported = usage._reported_token_usage(raw)
    output = {key: reported[key] for key in ("completion_tokens", "output_tokens", "reasoning_tokens",
                                             *usage._OUTPUT_TOKEN_DETAIL_FIELDS) if key in reported}
    prompt = max(usage._valid_count(raw.get(key)) or 0 for key in ("prompt_tokens", "input_tokens"))
    details, total, message = raw.get("cost_details"), raw.get("total_tokens"), body.get("message")
    charges = [carrier.get(key) for carrier in (raw, details) if isinstance(carrier, dict) for key in _CHARGE_COMPONENTS]
    return bool(usage._content_or_usage_shows_work(body, {})  # content, a finish, a terminal state, a timeout
                or usage.malformed_token_counts(raw)
                or any(charge is not None and usage.provider_cost_value(charge) != 0 for charge in charges)
                or any(raw.get(key) is not None and not isinstance(raw[key], dict)
                       for key in ("cost_details", *usage._OUTPUT_TOKEN_DETAIL_FIELDS))
                or (raw.get("eval_count") is not None and usage._valid_count(raw["eval_count"]) != 0)
                or (total is not None and (usage._valid_count(total) is None or usage._valid_count(total) > prompt))
                or (isinstance(message, dict) and any(value for key, value in message.items() if key != "role"))
                or usage.provider_tool_work(raw) or not usage._reported_usage_empty(raw, output))


def _frame_shows_work(frame: dict, provider: str) -> bool:
    """A bill (the failure-price reader's, so a route's own spend field counts) or ``_resend_work`` in one frame."""
    from ouroboros import _usage_response as usage

    reports = usage._billing_reports(((frame, None),))
    bill = usage._reconcile_failure_price(reports, len(reports), provider=provider)
    return bool(bill.invalid or (bill.chosen and bill.chosen[0] > 0)) or any(
        _resend_work(node, counts) for node, _, raw in reports for counts in (raw, node))


def _quote_chain(payload: dict) -> Optional[Tuple[List[dict], List[dict], List[Any]]]:
    """The received answer's current objects and the replies quoted in them, or None when not read whole.

    Objects: the envelope, its error node, each metadata carrier, and every reply a carrier quotes in ``raw`` (JSON
    or SSE, ``quoted_replies``) with that reply's own error node and carriers, so a twice-forwarded refusal is read
    to its source. ``attempt``/``attempts`` may carry work on this send; they do not classify its refusal. History
    (``previous_errors``) and words are never descended, an identical quote is read once, and the whole chain
    shares one walk budget however many carriers quote. An apparent JSON quote mixed into
    prose in this explicit carrier, or an upstream frame that is not an error, leaves the chain unread.
    """
    from ouroboros import _usage_response as usage

    objects, quotes, attempts, pending, seen, left = [], [], [], [payload], set(), usage._ANSWER_WALK_LIMIT
    while pending:
        reply = pending.pop(0)
        node = reply.get("error")
        for item in (reply, *((node,) if isinstance(node, dict) and node is not reply else ())):
            objects.append(item)
            for carrier in usage._metadata_carriers(item):
                objects.append(carrier)
                attempts.extend(carrier[key] for key in ("attempt", "attempts") if carrier.get(key))
                raw = carrier.get("raw")
                key = raw if isinstance(raw, str) else id(raw)
                if not raw or key in seen:
                    continue
                seen.add(key)
                replies = usage.quoted_replies(raw, left)
                if replies is None or (not replies and isinstance(raw, str) and "{" in raw):
                    return None
                left -= len(replies) + 1
                for quoted in replies:
                    if quoted == {"type": "ping"}:
                        continue
                    if left < 0 or not (isinstance(quoted.get("error"), dict) and quoted.get("type") in (None, "error")):
                        return None
                    quotes.append(quoted)
                    pending.append(quoted)
    return objects, quotes, attempts


def _quote_contradicts(quoted: dict, outer: WireRejection, sent: str, aliases: frozenset, action: Mapping,
                       classify: Callable[[WireRejection], Optional[PendingWireAction]]) -> bool:
    """Whether a current upstream quote, read by the same reader, refuses another field, another value or another
    list than the outer refusal, states its list unreadably, or contradicts the type of repair. A whole-field
    refusal cannot confirm sending a different tier, and a value refusal cannot confirm removing the field.
    A neutral gateway message neither confirms nor contradicts. A quote with no status of its own is read under
    the outer status; its own disagreeing status is a separate veto."""
    inner = read_wire_rejection({"status": outer.status, **quoted})
    unknown = UNKNOWN_FIELD.search(inner.message)
    param = inner.param or (unknown.group(1) if unknown else "")
    if param and param not in aliases and param != outer.param:
        return True
    if planned := classify(inner):
        other = planned.action  # the very same classifier against the very same sent candidate
        if (other["kind"] != action["kind"]
                or set(other.get("fields", ())) - set(action.get("fields", ()))):
            return True
    dropping = action["kind"] == "drop_field"
    contradicts_kind = ((inner.value_constraint or inner.rejected_value is not None
                         or inner.code in VALUE_REFUSAL_CODES or _UNSUPPORTED_VALUE.search(inner.message)) if dropping
                        else (unknown or inner.code in {"unsupported_param", "unsupported_parameter"}
                              or _UNSUPPORTED_FIELD.search(inner.message)))
    return bool((contradicts_kind and (param or aliases.intersection(_PATH.findall(field_text(inner.message)))))
                or (inner.rejected_value is not None and inner.rejected_value != (outer.rejected_value or sent))
                or (inner.allowed and sorted(inner.allowed) != sorted(outer.allowed))
                or inner.enum_unread)


def _access_or_billing(codes: List[str], status: Optional[int], provider: str, qwencloud: bool) -> bool:
    """A typed access or billing denial among the current path's codes, by the owners that already classify them:
    the provider-code vocabulary (``failure_classification.provider_code_kind``: ``forbidden``, an invalid key,
    credits), the other causes a template refusal is not (``local_role_order``: ``permission_error``), and the key
    refusal (``route_health``), which also reads QwenCloud's own ``Arrearage`` and a typed key code at any status.
    FastAPI's ``extra_forbidden`` describes a request field, even though it contains the access marker ``forbidden``.
    """
    from ouroboros.failure_classification import provider_code_kind
    from ouroboros.local_role_order import _OTHER_CAUSE_TYPES
    from ouroboros.loop_llm_call import NON_RETRYABLE_PROVIDER_MARKERS
    from ouroboros.route_health import api_key_refusal_reason

    return bool(any(token in code for code in codes for token in _NON_COMPATIBILITY_TOKENS)
                or set(codes) & _OTHER_CAUSE_TYPES
                or any(provider_code_kind(code, NON_RETRYABLE_PROVIDER_MARKERS) in ("auth_error", "quota_exhausted")
                       for code in codes if code != "extra_forbidden")
                or api_key_refusal_reason(None, codes, provider=provider, qwencloud=qwencloud)
                or api_key_refusal_reason(status, codes, provider=provider, qwencloud=qwencloud))


def effort_resend_withheld(error: Any, envelope: Any = None, *, status: Optional[int] = None, provider: str = "",
                           qwencloud: bool = False, evidence: Optional[WireRejection] = None, sent: str = "",
                           value_path: str = "", action: Optional[Mapping] = None,
                           classify_quote: Optional[Callable[[WireRejection], Optional[PendingWireAction]]] = None,
                           response_body: Any = None) -> bool:
    """Whether this failure's received evidence disqualifies an effort resend of the tier ``sent``.

    Withhold when the attempt worked or was billed (content, a finish, output or reasoning counts, a charge
    component, an unreadable count), when access or billing is denied, when the statuses disagree, when the outcome
    is interrupted, unread or disputed by its stream receipt, or when a current upstream quote refuses another
    field, value or list than ``evidence`` or implies a different action. The bounded quote chain checks current
    shapes and agreement. ``provider_answer`` separately reads typed denial codes, including nested ones; it can
    decode a quote again within its own budget, but excludes historical diagnostics for this decision.

    Who answered (a routing or provider label) and an unbilled count of the prompt alone do not withhold: a template
    refuses after counting the prompt, and the resend changes one value on the same route. This differs on purpose
    from the size refusal's zero-price proof (``_usage_response.refusal_conflicts``), which must show that nothing
    was dispatched or billed before a price of zero is recorded, and from the role-order repair
    (``local_role_order``), which reads its own refusal kinds.
    """
    from ouroboros import _usage_response as usage

    aliases = effort_aliases(value_path)

    def reply_conflicts(source: Any, payload: Any, route_provider: str) -> bool:
        raised = isinstance(source, BaseException)
        response = getattr(source, "response", None) if raised else envelope
        capture = getattr(source, "physical_attempt_capture", None) if raised else None
        cost = getattr(response, "total_cost_usd", None)
        if cost is not None and usage.provider_cost_value(cost) != 0:
            return True
        if not raised and (usage.stream_attempt_receipt(response) or isinstance(payload, dict) and "_stream_receipt" in payload):
            from ouroboros.llm_attempt import last_physical_attempt_capture
            from ouroboros.transport_custody import returned_refusal_conflicts

            if returned_refusal_conflicts(last_physical_attempt_capture(), payload, status):
                return True  # the original assembly keeps its stricter pre-output gate
        if not isinstance(payload, dict):
            if not raised or (source is error and not (isinstance(payload, str) and payload.strip() and response is not None)):
                return True  # this refusal's plain text must match the actual SDK envelope (checked by the raised reader)
            if _received_work(payload, route_provider):
                return True  # a cause can carry work even when it supplied no structured refusal
        nodes = [*(getattr(source, "stream_prior_usage", None) or ()), {"usage": getattr(source, "stream_usage", None)}]
        transport = (status, getattr(source, "status_code", None), getattr(response, "status_code", None),
                     getattr(capture, "provider_status_code", None))
        objects, answer = [], usage.ProviderAnswer()
        if isinstance(payload, dict):
            chain = _quote_chain(payload)
            answer = usage.provider_answer(payload, exclude_attempt_history=True)
            if chain is None or not answer.walk_complete:
                return True
            objects, quotes, attempts = chain
            if (evidence is not None and action is not None and classify_quote is not None
                    and any(_quote_contradicts(quote, evidence, sent, aliases, action, classify_quote) for quote in quotes)):
                return True
            if attempts and _received_work(attempts, route_provider):
                return True
            nodes += objects
        codes = usage.typed_values(source, answer) if raised else answer.own_codes()
        codes.extend(str(item[key]) for item in objects for key in usage._ANSWER_CODE_KEYS if isinstance(item.get(key), (int, str)))
        return (len(_status_claims(transport, *objects)) > 1
                or _access_or_billing([code.lower() for code in codes], status, route_provider, qwencloud)
                or any(_frame_shows_work(frame, route_provider) for frame in nodes if isinstance(frame, dict)))

    if isinstance(error, BaseException):
        return raised_retry_conflicts(error, status, provider=provider, reply_conflicts=reply_conflicts)
    response = error if envelope is None else envelope
    return reply_conflicts(response, usage._plain(response) if response_body is None else response_body, provider)
